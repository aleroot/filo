#include <thread>
#include <CLI/CLI.hpp>
#include "core/config/ConfigManager.hpp"
#include "core/llm/ClaudeControlPlane.hpp"
#include "core/context/SteeringLoader.hpp"
#include "core/workspace/Workspace.hpp"
#include "core/workspace/SessionWorkspace.hpp"
#include "core/auth/AuthLogin.hpp"
#include "core/logging/Logger.hpp"
#include "core/budget/BudgetTracker.hpp"
#include "core/session/SessionReport.hpp"
#include "core/session/SessionStats.hpp"
#include "core/session/SessionStore.hpp"
#include "core/utils/DetachedWorkTracker.hpp"
#include "core/utils/StringUtils.hpp"
#include "core/cli/TrustFlagResolver.hpp"
#include "core/cli/ConfigTransfer.hpp"
#include "core/cli/OptionValueGuard.hpp"
#include "core/cli/WorkDirLayout.hpp"
#include "core/landrun/LandrunHelper.hpp"
#include "core/landrun/LandrunDriverFactory.hpp"
#include "core/landrun/LandrunPolicyCompiler.hpp"
#include "core/landrun/LandrunReadiness.hpp"
#include "core/landrun/LandrunRuntime.hpp"
#include "core/landrun/LandrunSettings.hpp"
#include "core/landrun/LandrunStatus.hpp"
#include "core/landrun/SandboxReport.hpp"
#include "core/llm/ReasoningEffortResolution.hpp"
#include "core/memory/MemoryLocation.hpp"
#include "core/policy/PolicyFamily.hpp"
#include "core/tools/SkillRegistry.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/tools/ToolSelection.hpp"
#include "core/workspace/FileAccessScope.hpp"
#include "core/version/Version.hpp"
#include "tui/MainApp.hpp"
#include "exec/Server.hpp"
#include "exec/Daemon.hpp"
#include "exec/Prompter.hpp"
#include "exec/acp/AcpServer.hpp"
#include <chrono>
#include <format>
#include <charconv>
#include <exception>
#include <filesystem>
#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <optional>
#include <string_view>
#include <signal.h>
#include <unistd.h>

namespace {

/// Token `--no-steering` substitutes, read from the mode table rather than
/// retyped. Namespace scope so the flag callback can use it without a capture.
constexpr auto kNoSteeringToken =
    core::context::steering_mode_token(core::context::SteeringMode::None);

[[nodiscard]] bool stdin_has_data() {
#if defined(_WIN32)
    return _isatty(_fileno(stdin)) == 0;
#else
    return isatty(STDIN_FILENO) == 0;
#endif
}

} // namespace

/**
 * @brief  **Filo** the C++ AI coding assistant.
 *
 * @author Alessio Pollero
 */
static int run_filo(int argc, char** argv) {
    if (core::landrun::is_landrun_helper_invocation(argc, argv)) {
        return core::landrun::run_landrun_helper(argc - 2, argv + 2);
    }
    ::signal(SIGPIPE, SIG_IGN);
    CLI::App app{"Filo - AI Coding Assistant"};
    app.set_version_flag(
        "--version",
        std::format("{} {}", core::version::product_name, core::version::value));

    std::string mcp_transport = "tcp";
    bool        daemon_mode_legacy = false;
    bool        headless    = false;
    bool        prompter_mode = false;
    bool        acp_mode = false;
    int         port        = 8080;
    std::string host        = "127.0.0.1";
    std::string login_provider;
    std::string credential_import_source;
    std::vector<std::string> auth_args;
    std::string auth_action;
    std::string auth_provider;
    std::string prompter_prompt;
    std::string output_format = "text";
    std::string input_format = "text";
    bool        include_partial_messages = false;
    bool        continue_last = false;
    bool        yolo_mode = false;
    bool        enable_api_gateway = false;
    std::string resume_session;      // --resume [id|index]; empty means most recent
    bool        list_sessions = false;  // --list-sessions
    std::string dump_session;           // --dump-session <id|index|name|file>
    std::vector<std::string> work_dirs;
    std::vector<std::string> trusted_tools;
    std::string startup_model;
    std::string startup_effort;
    std::string startup_advisor;
    bool startup_fast = false;
    std::string startup_tools;
    std::string sandbox_mode = "off";
    std::vector<std::string> policy_options;
    std::optional<std::string> requested_sandbox_mode;
    bool sandbox_status = false;
    std::vector<std::filesystem::path> sandbox_excluded_paths;
    std::unique_ptr<core::landrun::LandrunRuntime> landrun_runtime;
    // Spelled by the mode table, not retyped: a token written twice is a token
    // that keeps parsing after the table renames it.
    std::string steering_spec{
        core::context::steering_mode_token(core::context::SteeringMode::Default)};

    auto* mcp_opt = app.add_option(
        "--mcp",
        mcp_transport,
        "Run as an MCP server. Optional transport: tcp (default) or stdio.");
    mcp_opt->expected(0, 1);
    mcp_opt->capture_default_str();
    app.add_flag("--daemon",  daemon_mode_legacy,
                 "Deprecated alias for --mcp tcp");
    app.add_flag("--headless", headless,   "Suppress the Terminal UI (required for MCP-only usage)");
    app.add_flag("--prompter", prompter_mode, "Run a single non-interactive prompt (script/CI mode)");
    app.add_flag("--acp", acp_mode,
                 "Speak the Agent Client Protocol on stdin/stdout (Xcode, Zed, and other ACP clients)");
    auto* prompt_opt = app.add_option("-p,--prompt", prompter_prompt,
                   "Prompt text for prompter mode. Can be combined with piped stdin input.");
    auto* output_format_opt = app.add_option("-o,--output-format", output_format,
                   "Prompter output format: text, json, stream-json")->capture_default_str();
    auto* input_format_opt = app.add_option("--input-format", input_format,
                   "Prompter input format: text, stream-json")->capture_default_str();
    app.add_flag("--include-partial-messages", include_partial_messages,
                 "Include content-delta events in stream-json prompter output");
    app.add_flag("-c,--continue", continue_last,
                 "Continue the most recent session scoped to the current project "
                 "(TUI + prompter mode)");
    app.add_flag(
        "-y,--yolo",
        yolo_mode,
        "Enable YOLO mode (auto-approve sensitive tools).");
    app.add_option(
        "--trust-tools",
        trusted_tools,
        "Comma-separated list of sensitive tools to auto-approve at startup "
        "(prompter + TUI; e.g. run_terminal_command,write_file). Use '*' to trust all.")
        ->delimiter(',');
    app.add_option(
        "-w,--work-dir",
        work_dirs,
        "Workspace directory for the agent. The first -w is the primary working directory; "
        "later -w entries are additional workspace directories.")
        ->expected(1)
        ->take_all();
    app.add_option(
        "--port",
        port,
        "TCP port for the HTTP daemon used by --mcp tcp/--daemon and --api (default: 8080)")
        ->capture_default_str();
    app.add_option("--host",  host,
                   "Listen address for the HTTP daemon used by --mcp tcp/--daemon and --api "
                   "(default: 127.0.0.1 — localhost only). "
                   "Use 0.0.0.0 to accept connections from any network interface."
    )->capture_default_str();
    app.add_flag(
        "--api",
        enable_api_gateway,
        "Enable optional OpenAI/Anthropic-compatible proxy endpoints "
        "(/v1/models, /v1/chat/completions, /v1/messages). "
        "Starts the HTTP daemon even without --mcp.");
    auto* login_opt = app.add_option(
        "--login", login_provider,
        "Deprecated alias for --auth <provider> (authenticate and exit)");
    auto* auth_opt = app.add_option(
        "--auth", auth_args,
        "Authenticate or sign out and exit: --auth <provider> [login|logout]. "
        "The action defaults to login and may also precede the provider.");
    auth_opt->expected(1, 2)->excludes(login_opt);
    auto* from_opt = app.add_option(
        "--from", credential_import_source,
        "With --auth <provider>: adopt the sign-in the provider's own installed app already "
        "holds instead of signing in through a browser. 'auto' checks the OS keyring (macOS "
        "keychain, or the Secret Service via secret-tool on Linux), then the app's credential "
        "file; 'keyring' checks only the keyring; a path to the credential file, its directory, "
        "or the .app bundle also works. Supported: google (Antigravity IDE: ~/.gemini/"
        "jetski-standalone-oauth-token; renewing it needs a configured client_secret) and "
        "openai (ChatGPT app / Codex CLI: $CODEX_HOME/auth.json, else ~/.codex/auth.json). A "
        "one-time copy: Filo uses only its own token store afterwards.");
    auto* resume_opt = app.add_option(
        "-r,--resume", resume_session,
        "Resume a session by ID, 1-based index, or name (see --list-sessions and /rename). "
        "If no value is provided, resumes the most recent session.");
    resume_opt->expected(0, 1);
    app.add_flag("--list-sessions", list_sessions, "List available sessions and exit");
    app.add_option("--dump-session", dump_session,
        "Print a saved session as one JSON document and exit: an ID, 1-based index or name "
        "(see --list-sessions), or a session file (.filo bundle, or .json as older versions saved it).");
    auto* model_opt = app.add_option(
        "--model",
        startup_model,
        "Model for this process only: MODEL, PROVIDER, or PROVIDER/MODEL. "
        "Does not change saved defaults.");
    auto* effort_opt = app.add_option(
        "--effort",
        startup_effort,
        std::format(
            "Reasoning effort for this process only: {}. Models without a level use "
            "the nearest one they offer; ultra follows the provider's own ultra mode "
            "where it has one. Same as /effort; does not change saved defaults.",
            core::llm::selectable_effort_levels()))
        ->check([](const std::string& value) -> std::string {
            if (core::llm::parse_effort_selection(value)) return {};
            return std::format("unknown effort level '{}' (use one of: {})",
                               value, core::llm::selectable_effort_levels());
        });
    auto* advisor_opt = app.add_option(
        "--advisor",
        startup_advisor,
        "Advisor for this process only: MODEL or PROVIDER/MODEL (or 'off'). A "
        "provider that runs advisors itself runs it inside the turn; Filo runs "
        "any other as a tool the model consults. Same as /advisor; does not "
        "change saved defaults.");
    app.add_flag(
        "--fast",
        startup_fast,
        "Fast mode for this process only: the same model served faster at a "
        "higher price, where the provider has it (Claude, OpenAI, Codex, Grok). "
        "Same as /fast on; does not change saved defaults.");
    auto* tools_opt = app.add_option(
        "--tools",
        startup_tools,
        "Built-in tools for this process only: a preset (minimal, basic, advanced, full), "
        "'none', or a comma-separated list of tool names (e.g. 'shell' or 'shell,read'). "
        "Overrides the saved /settings Tools choice; does not change saved defaults.")
        ->check([](const std::string& value) -> std::string {
            if (core::tools::ToolSelection::parse(value)) return {};
            return std::format("unknown tool selection '{}' (use a preset: minimal, basic, "
                               "advanced, full; 'none'; or tool names)", value);
        });
    auto* sandbox_opt = app.add_option(
        "-s,--sandbox",
        requested_sandbox_mode,
        "OS process sandbox: bare -s/--sandbox enables workspace-write; "
        "otherwise off (default), read-only, or workspace-write.")
        ->expected(0, 1)
        ->check(CLI::IsMember(core::landrun::landrun_mode_names()));
    app.add_option(
        "--policy", policy_options,
        "Enforce a policy, as <kind>=<argument>. network=ask asks before a "
        "destination you did not configure; network=<file> loads a policy "
        "file. The network policy requires --sandbox.");
    app.add_option(
        "--sandbox-exclude",
        sandbox_excluded_paths,
        "Path to exclude from sandboxed child access; repeat for additional paths.")
        ->expected(1);
    app.add_flag(
        "--sandbox-status",
        sandbox_status,
        "Verify and print the effective sandbox guarantees, then exit.");
    // Help text is generated from the same table the settings panel and the
    // persisted `steering_mode` setting read, so --help can neither describe a
    // mode that no longer parses nor omit one that does.
    std::string steering_help =
        "Steering mode, or a custom file/folder path (e.g. /tmp/AGENTS.md or ~/data/). "
        "Overrides the saved steering_mode setting. Modes:";
    for (const auto& steering_option : core::context::steering_mode_options()) {
        steering_help += std::format("\n  {}: {}",
                                     steering_option.token,
                                     steering_option.description);
    }
    auto* steering_opt = app.add_option("--steering", steering_spec, steering_help)
        ->capture_default_str();
    auto* no_steering_opt = app.add_flag_callback(
        "--no-steering",
        [&steering_spec]() { steering_spec = std::string(kNoSteeringToken); },
        std::format("Disable loading project steering files (alias for --steering {})",
                    kNoSteeringToken));

    std::string memory_value;
    auto* memory_opt = app.add_option(
        "--memory", memory_value,
        "Where memory lives for this run: off (or none) for no memory at all, default for the "
        "standard store, or the path of a memory file, created on first save, to keep a "
        "separate one (a directory means memory.json inside it). Overrides FILO_MEMORY. "
        "Saved memory settings are left untouched.");

    core::cli::ConfigTransferRequest transfer;
    std::string config_source;
    auto* config_opt = app.add_option(
        "--config", config_source,
        "Overlay an exported config bundle (plain or gzip-compressed) or config directory "
        "on the default configuration. "
        "Missing values fall back to the normal setup; the source stays read-only and "
        "changes are saved in Filo's state directory, isolated per config.");
    auto* export_opt = app.add_option(
        "--export", transfer.export_target,
        "Export settings, providers, MCP servers, memories (and, with --include-secrets, "
        "OAuth logins and API keys) to a bundle file, or - for stdout, and exit. A file name "
        "ending in .gz is gzip-compressed. "
        "Without a value, use with --dry-run to list what would be exported.")
        ->expected(0, 1)
        ->excludes(config_opt);
    auto* import_opt = app.add_option(
        "--import", transfer.import_source,
        "Import a bundle written by --export, plain or gzip-compressed (- reads stdin), "
        "and exit. Replaced items "
        "are backed up first; memories are merged.")
        ->excludes(export_opt)
        ->excludes(config_opt);
    const std::string selector_help = core::cli::config_transfer_selector_help();
    auto* only_opt = app.add_option(
        "--only", transfer.only,
        "With --export/--import: only these items (comma-separated or repeated). "
        + selector_help)
        ->delimiter(',');
    auto* except_opt = app.add_option(
        "--except", transfer.except,
        "With --export/--import: skip these items (same selectors as --only).")
        ->delimiter(',');
    app.add_flag(
        "--include-secrets", transfer.include_secrets,
        "With --export: include OAuth logins, API keys and MCP headers/env.")
        ->needs(export_opt);
    app.add_flag(
        "--compress", transfer.compress,
        "With --export: gzip-compress the bundle whatever the file name "
        "(implied by a .gz file name).")
        ->needs(export_opt);
    auto* dry_run_opt = app.add_flag(
        "--dry-run", transfer.dry_run,
        "With --export/--import: report what would happen without writing anything.");
    app.add_option(
        "--map-path", transfer.map_paths,
        "With --import: rewrite memory project paths, FROM=TO (repeatable). "
        "Paths under the exporting home directory follow the home directory automatically.")
        ->needs(import_opt);

    try {
        // Checked before parsing: CLI11 would hand `-w --config x` the option
        // as the directory, and its callbacks would already have run.
        const std::vector<std::string> arguments(argv + 1, argv + argc);
        if (auto problem = core::cli::find_option_missing_value(app, arguments)) {
            throw CLI::ArgumentMismatch(std::move(*problem));
        }
        app.parse(argc, argv);
    } catch (const CLI::ParseError& error) {
        return app.exit(error);
    }

    // Chosen before anything opens a store, --export and --import included, and
    // resolved against the launch directory, before -w moves the process.
    auto memory_location = core::memory::resolve_memory_location(
        memory_opt->count() > 0 ? std::optional<std::string>(memory_value) : std::nullopt,
        std::getenv(core::memory::kMemoryEnvironmentVariable.data()),
        std::filesystem::current_path());
    if (!memory_location) {
        std::cerr << memory_location.error() << '\n';
        return 2;
    }
    core::memory::set_process_memory_location(std::move(*memory_location));

    const bool config_transfer = export_opt->count() > 0 || import_opt->count() > 0;
    if (!config_transfer
        && (only_opt->count() > 0 || except_opt->count() > 0 || dry_run_opt->count() > 0)) {
        std::cerr << "--only, --except and --dry-run apply to --export or --import.\n";
        return 2;
    }
    if (config_transfer) {
        // --export with no value parses as an empty target: listing only.
        if (export_opt->count() > 0 && !transfer.export_target) transfer.export_target.emplace();
        transfer.stdout_is_terminal = isatty(STDOUT_FILENO) != 0;
        return core::cli::run_config_transfer(
            transfer, core::portability::PortabilityPaths::current(),
            std::cin, std::cout, std::cerr);
    }

    if (config_opt->count() > 0) {
        try {
            core::config::ConfigManager::get_instance().set_config_override(config_source);
        } catch (const std::exception& error) {
            std::cerr << "--config: " << error.what() << '\n';
            return 2;
        }
    }

    if (sandbox_opt->count() > 0) {
        sandbox_mode = requested_sandbox_mode.has_value()
                && !requested_sandbox_mode->empty()
            ? *requested_sandbox_mode
            : "workspace-write";
    }

    const auto parsed_sandbox_mode = core::landrun::parse_landrun_mode(sandbox_mode);
    if (!parsed_sandbox_mode.has_value()) {
        std::cerr << "Unsupported sandbox mode: " << sandbox_mode << '\n';
        return 2;
    }

    // The policies are composed here, before any tool can run, and installed
    // one by one. A policy that cannot be loaded is a startup failure:
    // continuing unprotected would claim a guarantee that does not exist.
    std::vector<std::shared_ptr<const core::policy::IPolicy>> policies;
    for (const auto& option_text : policy_options) {
        auto option = core::policy::parse_policy_option(option_text);
        if (!option) {
            std::cerr << "Policy option could not be read: " << option.error() << '\n';
            return 2;
        }
        const auto family = core::policy::find_policy_family(option->family);
        if (!family) {
            std::cerr << "Unknown policy '" << option->family << "'. Known policies:";
            for (const auto& known : core::policy::policy_families())
                std::cerr << ' ' << known->name();
            std::cerr << '\n';
            return 2;
        }
        if ((*family)->requires_sandbox()
            && !core::landrun::landrun_enabled(*parsed_sandbox_mode)) {
            std::cerr << "--policy " << option->family
                      << " requires --sandbox read-only or --sandbox workspace-write.\n";
            return 2;
        }
        auto policy = (*family)->create(option->argument);
        if (!policy) {
            std::cerr << "Policy '" << option->family << "' could not be configured: "
                      << policy.error() << '\n';
            return 2;
        }
        if (!(*policy)->install()) {
            std::cerr << "Policy '" << option->family
                      << "' could not be installed before tool execution.\n";
            return 1;
        }
        policies.push_back(*policy);
    }

    auto& landrun_settings = core::landrun::LandrunSettings::instance();
    landrun_settings.configure_startup({
        .mode = *parsed_sandbox_mode,
        .excluded_paths = std::move(sandbox_excluded_paths),
    });
    landrun_settings.freeze_startup_configuration();

    if (!auth_args.empty()) {
        auth_action = "login";
        if (auth_args.size() == 1) {
            if (auth_args.front() == "login" || auth_args.front() == "logout") {
                std::cerr << "--auth requires a provider.\n";
                return 2;
            }
            auth_provider = auth_args.front();
        } else {
            const bool first_is_action = auth_args.front() == "login"
                || auth_args.front() == "logout";
            const bool second_is_action = auth_args.back() == "login"
                || auth_args.back() == "logout";
            if (first_is_action == second_is_action) {
                std::cerr << "--auth expects one provider and, optionally, "
                             "one action (login or logout).\n";
                return 2;
            }
            auth_action = first_is_action ? auth_args.front() : auth_args.back();
            auth_provider = first_is_action ? auth_args.back() : auth_args.front();
        }
    }

    if (from_opt->count() > 0) {
        if (auth_provider.empty() && login_provider.empty()) {
            std::cerr << "--from requires --auth <provider>.\n";
            return 2;
        }
        if (auth_action == "logout") {
            std::cerr << "--from cannot be combined with logout.\n";
            return 2;
        }
    }

    core::logging::Logger::get_instance().configure_from_env();
    if (core::landrun::LandrunSettings::instance().enabled()) {
        const auto driver = core::landrun::make_landrun_driver();
        const auto probe = driver->probe();
        if (!probe.available) {
            const auto message = std::format(
                "Requested sandbox backend '{}' is unavailable: {}. "
                "Use --sandbox off only if you explicitly accept unrestricted commands.",
                probe.backend,
                probe.detail);
            core::logging::error("{}", message);
            std::cerr << message << '\n';
            return 1;
        }
        core::logging::info("landrun enabled: {} ({})", probe.backend, probe.detail);
        try {
            landrun_runtime = std::make_unique<core::landrun::LandrunRuntime>();
        } catch (const std::exception& error) {
            const auto message = std::format(
                "Failed to initialize landrun: {}", error.what());
            core::logging::error("{}", message);
            std::cerr << message << '\n';
            return 1;
        }
    }

    // Composition root for the scratch scope: build it once, here, and let it
    // travel with the workspace snapshot into every session.
    //
    // The scope must mirror what this process's execution tools
    // (`run_terminal_command`, `python`) can actually reach, because those tools
    // bypass the workspace check entirely. Refusing the native path tools a
    // directory the shell can already read denies nothing and merely pushes the
    // model onto the unauditable path.
    //
    // Unsandboxed that is the host temp directories. Under landrun it is
    // whatever the compiled sandbox policy grants, taken from the same helper
    // the policy compiler uses so the kernel's view and the tools' view are
    // derived from one computation rather than two guesses.
    const auto scratch_scope = landrun_settings.enabled()
        ? core::landrun::landrun_temp_scope(
              core::landrun::current_landrun_environment(),
              landrun_settings.mode())
        : core::workspace::FileAccessScope::host_temp_directories();
    core::logging::info(
        "scratch scope: {} readable root(s), {} writable",
        scratch_scope.readable_roots().size(),
        scratch_scope.writable_roots().size());

    const auto trust_resolution = core::cli::resolve_trust_flags(yolo_mode, trusted_tools);

    std::string normalized_mcp_transport = core::utils::str::to_lower_ascii_copy(mcp_transport);
    const bool mcp_option_provided = mcp_opt->count() > 0;
    if (mcp_option_provided && normalized_mcp_transport.empty()) {
        normalized_mcp_transport = "tcp";
    }
    if (mcp_option_provided
        && normalized_mcp_transport != "stdio"
        && normalized_mcp_transport != "tcp") {
        core::logging::error(
            "Invalid --mcp transport '{}'. Supported transports: tcp, stdio.",
            mcp_transport);
        return 2;
    }

    if (daemon_mode_legacy) {
        if (mcp_option_provided && normalized_mcp_transport != "tcp") {
            core::logging::error(
                "--daemon is equivalent to --mcp tcp and cannot be combined with --mcp {}.",
                normalized_mcp_transport);
            return 2;
        }
        normalized_mcp_transport = "tcp";
        core::logging::warn("--daemon is deprecated; use --mcp tcp instead.");
    }

    const bool mcp_mode = mcp_option_provided || daemon_mode_legacy;
    const bool mcp_stdio_mode = mcp_mode && normalized_mcp_transport == "stdio";
    const bool mcp_tcp_mode = mcp_mode && normalized_mcp_transport == "tcp";
    const bool http_daemon_mode = mcp_tcp_mode || enable_api_gateway;

    // MCP stdio uses stdin/stdout exclusively and is strictly headless.
    if (mcp_stdio_mode) {
        headless = true;
    }

    // Every -w entry must be resolved against the directory Filo was launched
    // from *before* the process chdirs into the primary root. Doing it the
    // other way round reinterprets the later entries against the new cwd, so
    // `filo -w proj -w .` collapsed `.` onto the primary and silently lost the
    // enclosing workspace. See core::cli::resolve_work_dirs.
    const auto work_dir_layout = core::cli::resolve_work_dirs(
        work_dirs, std::filesystem::current_path());

    if (!work_dirs.empty()) {
        std::error_code ec;
        std::filesystem::current_path(work_dir_layout.primary, ec);
        if (ec) {
            core::logging::error(
                "Failed to change working directory to '{}': {}",
                work_dirs.front(),
                ec.message());
            return 1;
        }
    }

    // Nothing that was dropped may be dropped quietly: -w consumes trailing
    // arguments greedily, so a stray positional becomes a workspace root by
    // accident as easily as by intent. These go to stderr as well as the logger
    // because the default log sink is null — logging alone would be invisible.
    // stderr is safe under --mcp stdio, where only stdout carries JSON-RPC.
    for (const auto& dropped : work_dir_layout.rejected) {
        const auto message = std::format(
            "Ignoring workspace directory '{}': {}.",
            dropped.requested,
            dropped.reason);
        core::logging::warn("{}", message);
        std::cerr << message << '\n';
    }
    if (!work_dir_layout.additional.empty()) {
        std::string roots;
        for (const auto& dir : work_dir_layout.additional) {
            if (!roots.empty()) {
                roots += ", ";
            }
            roots += dir.string();
        }
        const auto message = std::format("Additional workspace roots: {}.", roots);
        core::logging::warn("{}", message);
        std::cerr << message << '\n';
    }

    core::workspace::Workspace::get_instance().initialize(
        std::filesystem::current_path(),
        work_dir_layout.additional,
        true,
        scratch_scope);
    // Skill and plugin bundles live outside the project (~/.config/filo/plugins,
    // a linked plugin checkout). Their files are what a loaded skill tells the
    // model to read, so they join the read-only scope; see package_read_roots.
    core::tools::SkillRegistry::grant_package_read_roots(core::workspace::Workspace::get_instance());

    if (core::landrun::LandrunSettings::instance().enabled()) {
        const char* home_value = std::getenv("HOME");
        if (home_value && *home_value) {
            const auto home = core::workspace::SessionWorkspace::normalize_path(home_value);
            const auto workspace_root = core::workspace::SessionWorkspace::normalize_path(
                std::filesystem::current_path());
            bool exposes_home = core::landrun::is_landrun_path_within(
                workspace_root, home);
            for (const auto& additional : work_dir_layout.additional) {
                exposes_home = exposes_home
                    || core::landrun::is_landrun_path_within(
                        core::workspace::SessionWorkspace::normalize_path(additional),
                        home);
            }
            if (exposes_home) {
                constexpr std::string_view message =
                    "Refusing secure mode with the entire home directory as the workspace. "
                    "Start Filo inside a project directory or explicitly use --sandbox off.";
                core::logging::error("{}", message);
                std::cerr << message << '\n';
                return 1;
            }
        }
    }

    // --dump-session: print one saved session as JSON and exit. Session files
    // are bundles a snapshot and its records make up, so this is how to read
    // one outside Filo.
    if (!dump_session.empty()) {
        const core::session::SessionStore store{
            core::session::SessionStore::default_sessions_dir()};
        std::optional<core::session::SessionData> data;
        std::error_code ec;
        int index = 0;
        const auto* end = dump_session.data() + dump_session.size();
        if (std::filesystem::is_regular_file(dump_session, ec)) {
            data = store.read_by_path(dump_session);
        } else if (const auto [ptr, error] = std::from_chars(dump_session.data(), end, index);
                   error == std::errc{} && ptr == end) {
            const auto infos = store.list();
            if (index >= 1 && static_cast<std::size_t>(index) <= infos.size())
                data = store.read_by_path(infos[static_cast<std::size_t>(index) - 1].path);
        } else {
            data = store.read_by_id(dump_session);
            if (!data) data = store.read_by_name(dump_session);
        }
        if (!data) {
            std::cerr << "No readable session matches '" << dump_session << "' (see --list-sessions).\n";
            return 1;
        }
        std::cout << core::session::SessionStore::to_json(*data) << '\n';
        return 0;
    }

    // --list-sessions: print available sessions and exit.
    if (list_sessions) {
        const auto store = core::session::SessionStore{
            core::session::SessionStore::default_sessions_dir()};
        const auto infos = store.list();
        if (infos.empty()) {
            std::cout << "No saved sessions found.\n";
        } else {
            std::cout << "Available sessions (most recent first):\n\n";
            for (std::size_t i = 0; i < infos.size(); ++i) {
                std::string ts = infos[i].last_active_at.empty()
                    ? infos[i].created_at : infos[i].last_active_at;
                if (ts.size() >= 16 && ts[10] == 'T') ts[10] = ' ';
                ts = ts.substr(0, 16);
                std::cout << std::format("  [{:2d}]  {}  {}  {}/{:20}  {:3d} turns  {}{}\n",
                    i + 1,
                    infos[i].session_id,
                    ts,
                    infos[i].provider,
                    infos[i].model,
                    infos[i].turn_count,
                    infos[i].mode,
                    infos[i].name.empty() ? std::string{} : std::format("  \"{}\"", infos[i].name));
            }
            std::cout << "\nResume with: filo --resume <id|name>  or  filo --resume\n";
        }
        return 0;
    }

    try {
        auto& config_manager = core::config::ConfigManager::get_instance();
        // Providers with an account control plane register their source here.
        config_manager.set_remote_config_sources(
            {core::llm::claude::make_control_plane_source()});
        config_manager.load();
    } catch (const std::exception& e) {
        if (config_opt->count() > 0) {
            std::cerr << "--config: " << e.what() << '\n';
            return 2;
        }
        core::logging::warn("Could not load configuration: {}", e.what());
    }

    // Resolved only now: the persisted `steering_mode` setting is a layer in the
    // precedence chain, and configuration is not loaded until this point. An
    // explicit --steering/--no-steering wins over it; a blank spec parses to
    // Default, which is exactly the "nothing expressed" case.
    const bool steering_from_cli =
        steering_opt->count() > 0 || no_steering_opt->count() > 0;
    const auto startup_steering_policy = core::context::parse_steering_policy(
        steering_from_cli
            ? steering_spec
            : core::config::ConfigManager::get_instance().get_config().steering_mode);

    if (auth_action == "logout") {
        try {
            const std::string config_dir =
                core::config::ConfigManager::get_instance().get_config_dir();
            auto manager = core::auth::AuthenticationManager::create_with_defaults(config_dir);
            std::cout << "Signed out of " << manager.logout(auth_provider, true,
                core::config::ConfigManager::get_instance().get_config_source().get()) << ".\n";
            return 0;
        } catch (const std::exception& e) {
            core::logging::error("Logout failed: {}", e.what());
            return 1;
        }
    }

    // --auth <provider> (or the deprecated --login alias): authenticate and exit.
    if (!auth_provider.empty() || !login_provider.empty()) {
        auto config_dir = core::config::ConfigManager::get_instance().get_config_dir();
        try {
            std::string selected_provider = auth_provider.empty()
                ? login_provider
                : auth_provider;

            const auto outcome = core::auth::login_and_persist(
                selected_provider, config_dir,
                from_opt->count() > 0
                    ? std::optional<std::string_view>(credential_import_source)
                    : std::nullopt);
            if (outcome.result.app_import.has_value()) {
                core::auth::print_app_import_report(
                    *outcome.result.app_import,
                    std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count(),
                    std::cout);
            }
            core::logging::info("Successfully authenticated with {}.", outcome.result.provider);
            if (!outcome.profile_persisted) {
                core::logging::warn(
                    "Authenticated, but could not persist login profile: {}",
                    outcome.profile_error);
            } else {
                core::logging::info(
                    "Updated default provider to '{}'.",
                    outcome.selected_provider);
            }
            for (const auto& hint : outcome.result.hints) {
                core::logging::info("{}", hint);
            }
        } catch (const core::auth::LoginCancelled&) {
            core::logging::info("Login cancelled.");
            return 1;
        } catch (const std::exception& e) {
            // --login exits before any log sink exists, so without this the
            // failure would be silent: a missing Google OAuth client pair, for
            // instance, would leave the command returning 1 with no explanation.
            std::cerr << "Authentication failed: " << e.what() << '\n';
            core::logging::error("Authentication failed: {}", e.what());
            return 1;
        }
        return 0;
    }

    if (core::landrun::LandrunSettings::instance().enabled()) {
        const core::workspace::SessionWorkspace workspace_view(
            core::workspace::Workspace::get_instance().snapshot());
        core::landrun::LandrunResult readiness;
        try {
            const auto policy = core::landrun::LandrunPolicyCompiler::compile(
                workspace_view,
                core::landrun::LandrunSettings::instance().mode());
            readiness = core::landrun::verify_landrun_readiness(policy);
        } catch (const std::exception& error) {
            readiness = {
                .success = false,
                .detail = std::format("policy compilation failed: {}", error.what()),
            };
        }
        if (!readiness.success) {
            const auto message = std::format(
                "Sandbox readiness check failed: {}. Filo will not start with a sandbox "
                "it cannot enforce. If Filo is already inside another sandbox, launch it "
                "outside that sandbox; use --sandbox off only if you explicitly accept "
                "unrestricted commands.", readiness.detail);
            core::logging::error("{}", message);
            std::cerr << message << '\n';
            return 1;
        }
    }
    if (sandbox_status) {
        std::cout << core::landrun::landrun_status_label() << '\n'
                  << core::landrun::landrun_status_detail() << '\n';
        if (!policies.empty()) {
            for (const auto& policy : policies) {
                std::cout << "policy: " << policy->describe() << '\n';
            }
        } else {
            std::cout << "policy: off\n";
        }
        return 0;
    }

    const bool has_stdin_input = stdin_has_data();

    if (acp_mode) {
        if (mcp_mode || enable_api_gateway || prompter_mode) {
            std::cerr << "--acp cannot be combined with --mcp, --api, or --prompter.\n";
            return 2;
        }
        exec::acp::HostOptions opts;
        opts.yolo = trust_resolution.trust_all_tools;
        opts.trusted_tools = trust_resolution.trusted_tool_names;
        if (model_opt->count() > 0) opts.startup_model = startup_model;
        if (effort_opt->count() > 0) {
            opts.startup_effort = core::llm::parse_effort_selection(startup_effort);
        }
        if (advisor_opt->count() > 0) {
            opts.startup_advisor = startup_advisor;
        }
        if (tools_opt->count() > 0) opts.startup_tools = startup_tools;
        opts.steering = startup_steering_policy;
        return exec::acp::run(opts);
    }

    const bool run_prompter_mode = !mcp_mode
        && !enable_api_gateway
        && exec::prompter::should_run(
            prompter_mode,
            prompt_opt->count() > 0,
            has_stdin_input,
            output_format_opt->count() > 0,
            input_format_opt->count() > 0,
            include_partial_messages,
            continue_last);

    if (run_prompter_mode) {
        exec::prompter::RunOptions opts;
        if (prompt_opt->count() > 0) {
            opts.prompt = prompter_prompt;
            opts.prompt_was_provided = true;
        }
        opts.output_format = output_format;
        opts.output_format_was_provided = output_format_opt->count() > 0;
        opts.input_format = input_format;
        opts.input_format_was_provided = input_format_opt->count() > 0;
        opts.include_partial_messages = include_partial_messages;
        opts.continue_last = continue_last;
        opts.yolo = trust_resolution.trust_all_tools;
        opts.trusted_tools = trust_resolution.trusted_tool_names;
        if (model_opt->count() > 0) {
            opts.startup_model = startup_model;
        }
        if (effort_opt->count() > 0) {
            opts.startup_effort = core::llm::parse_effort_selection(startup_effort);
        }
        if (advisor_opt->count() > 0) {
            opts.startup_advisor = startup_advisor;
        }
        if (startup_fast) opts.startup_speed = core::llm::Speed::Fast;
        if (tools_opt->count() > 0) {
            opts.startup_tools = startup_tools;
        }
        if (resume_opt->count() > 0) {
            opts.resume_session = resume_session;
        }
        opts.steering_policy = startup_steering_policy;
        return exec::prompter::run(opts);
    }

    // --mcp stdio uses stdin/stdout as the MCP transport. Never print anything
    // to stdout when this mode is active: every byte on stdout is part of the
    // JSON-RPC stream and extra text will corrupt it.
    std::thread mcp_stdio_thread;
    if (mcp_stdio_mode) {
        mcp_stdio_thread = std::thread([startup_steering_policy]() {
            exec::mcp::run_server(startup_steering_policy);
        });
    }

    std::thread http_daemon_thread;
    if (http_daemon_mode) {
        if (mcp_tcp_mode && enable_api_gateway) {
            core::logging::info("Starting Filo HTTP daemon (MCP + API gateway) on {}:{}...", host, port);
        } else if (mcp_tcp_mode) {
            core::logging::info("Starting Filo MCP daemon on {}:{}...", host, port);
        } else {
            core::logging::info("Starting Filo API gateway daemon on {}:{}...", host, port);
        }

        http_daemon_thread = std::thread(
            [port, host, enable_api_gateway, mcp_tcp_mode, startup_steering_policy]() {
                exec::daemon::run_server(
                    port, host, enable_api_gateway, mcp_tcp_mode, startup_steering_policy);
            });
    }

    if (!headless) {
        // Build resume options.
        tui::RunOptions run_opts;
        if (resume_opt->count() > 0) {
            // Empty value means "resume most recent".
            run_opts.resume_session_id = resume_session;
        }
        run_opts.startup_trust = {
            .trust_all_tools = trust_resolution.trust_all_tools,
            .session_allow_rules = trust_resolution.session_allow_rules,
        };
        run_opts.continue_last = continue_last;
        run_opts.landrun_mode = *parsed_sandbox_mode;
        run_opts.landrun_environment = {
            .excluded_paths = landrun_settings.excluded_paths(),
            .runtime_root = landrun_settings.runtime_root(),
            .host_tmpdir = landrun_settings.host_tmpdir(),
        };
        run_opts.remote_mcp_server_enabled = mcp_tcp_mode;
        run_opts.steering_policy = startup_steering_policy;
        run_opts.policies = std::move(policies);
        if (model_opt->count() > 0) {
            run_opts.startup_model = startup_model;
        }
        if (effort_opt->count() > 0) {
            run_opts.startup_effort = core::llm::parse_effort_selection(startup_effort);
        }
        if (advisor_opt->count() > 0) {
            run_opts.startup_advisor = startup_advisor;
        }
        if (startup_fast) run_opts.startup_speed = core::llm::Speed::Fast;
        if (tools_opt->count() > 0) {
            run_opts.startup_tools = startup_tools;
        }
        core::landrun::SandboxReportMonitor sandbox_monitor(landrun_settings.mode());
        const auto run_result = tui::run(run_opts);

        if (mcp_stdio_mode) exec::mcp::stop_server();
        if (http_daemon_mode) exec::daemon::stop_server();
        
        // Close stdin to unblock the MCP server's std::getline, then join
        if (mcp_stdio_thread.joinable()) {
            std::fclose(stdin);
            mcp_stdio_thread.join();
        }
        if (http_daemon_thread.joinable()) http_daemon_thread.join();

        // Print the end-of-session summary report.
        const auto snapshot = core::session::SessionStatsRegistry::get_instance().snapshot(
            run_result.session_id);
        std::optional<core::landrun::SandboxReport> sandbox_report;
        if (landrun_settings.enabled() && snapshot.turn_count > 0) {
            sandbox_report = sandbox_monitor.snapshot();
        }
        core::session::SessionReport::print(
            core::budget::BudgetTracker::get_instance(),
            snapshot,
            run_result.session_id,
            run_result.session_file_path,
            sandbox_report);
    } else {
        // Headless: block until all servers stop.
        if (mcp_stdio_thread.joinable()) mcp_stdio_thread.join();
        if (http_daemon_thread.joinable())   http_daemon_thread.join();
    }

    return 0;
}

int main(int argc, char** argv) {
    const int exit_code = run_filo(argc, argv);
    core::config::ConfigManager::get_instance().cancel_remote_refresh();
    // Detached threads (tool loops, review turns, python runs, MCP tasks)
    // can still be ending once the host has returned. They get a bounded
    // moment; one still running after it, such as python stuck in a call
    // nothing can cut short, ends the process without the static teardown
    // it would otherwise race.
    core::utils::DetachedWorkTracker::settle_or_exit_now(std::chrono::seconds(3), exit_code);
    return exit_code;
}
