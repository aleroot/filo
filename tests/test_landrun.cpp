#include <catch2/catch_test_macros.hpp>

#include "core/landrun/LandrunDriverFactory.hpp"
#include "core/landrun/LandrunEnvironment.hpp"
#include "core/landrun/LandrunLaunch.hpp"
#include "core/landrun/LandrunPath.hpp"
#include "core/landrun/LandrunPolicyCompiler.hpp"
#include "core/landrun/LandrunRuntime.hpp"
#include "core/landrun/LandrunSettings.hpp"
#include "core/landrun/LandrunStatus.hpp"
#include "core/landrun/SandboxReport.hpp"
#include "core/tools/LandrunToolPolicy.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/tools/ToolNames.hpp"
#include "core/goal/GoalVerifier.hpp"
#include "core/scm/EphemeralWorktree.hpp"
#include "core/workspace/SensitivePathPolicy.hpp"
#include "core/workspace/PathVisibility.hpp"

#include <algorithm>
#include <filesystem>
#include <format>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <unistd.h>

namespace {

class WorkspaceMutationProbeTool final : public core::tools::Tool {
public:
    core::tools::ToolDefinition get_definition() const override {
        return {.name = std::string(core::tools::names::kWriteFile)};
    }

    std::string execute(
        const std::string&,
        const core::context::SessionContext&) override
    {
        return R"({"executed":true})";
    }
};

} // namespace

TEST_CASE("landrun modes expose one authoritative capability contract",
          "[landrun]") {
    using core::landrun::LandrunMode;

    REQUIRE(core::landrun::parse_landrun_mode("off") == LandrunMode::off);
    REQUIRE(core::landrun::parse_landrun_mode("read-only") == LandrunMode::read_only);
    REQUIRE(core::landrun::parse_landrun_mode("workspace-write")
            == LandrunMode::workspace_write);
    REQUIRE_FALSE(core::landrun::parse_landrun_mode("workspace-read").has_value());

    REQUIRE_FALSE(core::landrun::landrun_enabled(LandrunMode::off));
    REQUIRE(core::landrun::landrun_enabled(LandrunMode::read_only));
    REQUIRE(core::landrun::landrun_workspace_writable(LandrunMode::off));
    REQUIRE_FALSE(core::landrun::landrun_workspace_writable(LandrunMode::read_only));
    REQUIRE(core::landrun::landrun_workspace_writable(LandrunMode::workspace_write));
}

TEST_CASE("sandboxed goals cannot use the unconfined legacy command runner", "[landrun][policy]") {
    const auto marker = std::filesystem::temp_directory_path()
        / ("filo-goal-runner-probe-" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::remove(marker, ec);
    const pid_t child = ::fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        core::landrun::LandrunSettings::instance().configure_startup({
            .mode = core::landrun::LandrunMode::workspace_write});
        const auto result = core::goal::make_popen_command_runner()(
            "touch '" + marker.string() + "'");
        ::_exit(result.exit_code == 126 && !std::filesystem::exists(marker) ? 0 : 1);
    }
    int status = 0;
    REQUIRE(::waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status));
    CHECK(WEXITSTATUS(status) == 0);
    CHECK_FALSE(std::filesystem::exists(marker));
    std::filesystem::remove(marker, ec);
}

TEST_CASE("sandbox mode refuses unconfined ephemeral worktree creation", "[landrun][policy]") {
    const pid_t child = ::fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        core::landrun::LandrunSettings::instance().configure_startup({
            .mode = core::landrun::LandrunMode::workspace_write});
        const auto result = core::scm::EphemeralWorktree::create(
            std::filesystem::current_path(), "security-test");
        ::_exit(result.has_value() ? 1 : 0);
    }
    int status = 0;
    REQUIRE(::waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status));
    CHECK(WEXITSTATUS(status) == 0);
}

TEST_CASE("read-only landrun mode blocks native mutation tools only",
          "[landrun]") {
    using core::landrun::LandrunMode;
    using core::tools::landrun_allows_tool;
    using namespace core::tools::names;

    REQUIRE_FALSE(landrun_allows_tool(LandrunMode::read_only, kWriteFile));
    REQUIRE_FALSE(landrun_allows_tool(LandrunMode::read_only, kApplyPatch));
    REQUIRE_FALSE(landrun_allows_tool(LandrunMode::read_only, kCreateDirectory));
    REQUIRE(landrun_allows_tool(LandrunMode::read_only, kRead));
    REQUIRE(landrun_allows_tool(LandrunMode::read_only, kRunTerminalCommand));
    REQUIRE(landrun_allows_tool(LandrunMode::workspace_write, kWriteFile));
    REQUIRE(landrun_allows_tool(LandrunMode::off, kWriteFile));
}

TEST_CASE("tool manager enforces read-only mode at advertise and execute boundaries",
          "[landrun]") {
    // Isolate the singleton registry and settings in a child so this test does
    // not alter tool registrations used by randomized sibling tests.
    const pid_t child = ::fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        auto& settings = core::landrun::LandrunSettings::instance();
        settings.configure_startup({
            .mode = core::landrun::LandrunMode::read_only,
        });
        auto& tools = core::tools::ToolManager::get_instance();
        tools.register_tool(std::make_shared<WorkspaceMutationProbeTool>());

        const auto advertised = tools.get_all_tools();
        if (std::ranges::any_of(advertised, [](const core::llm::Tool& tool) {
                return tool.function.name == core::tools::names::kWriteFile;
            })) {
            ::_exit(1);
        }
        const core::context::SessionContext context{
            "landrun-tool-policy-test",
            core::workspace::SessionWorkspace{
                core::workspace::WorkspaceSnapshot{
                    .primary = std::filesystem::current_path(),
                    .enforce = true,
                }},
        };
        const auto denied = tools.execute_tool(
            std::string(core::tools::names::kWriteFile),
            "{}",
            context);
        if (denied.find("unavailable while sandbox mode is read-only")
            == std::string::npos) {
            ::_exit(2);
        }

        settings.configure_startup({
            .mode = core::landrun::LandrunMode::workspace_write,
        });
        const auto allowed = tools.execute_tool(
            std::string(core::tools::names::kWriteFile),
            "{}",
            context);
        ::_exit(allowed.find("\"executed\":true") != std::string::npos ? 0 : 3);
    }

    int status = 0;
    REQUIRE(::waitpid(child, &status, 0) == child);
    REQUIRE(WIFEXITED(status));
    REQUIRE(WEXITSTATUS(status) == 0);
}

TEST_CASE("landrun path containment is component-safe and resolves symlink prefixes",
          "[landrun]") {
    namespace landrun = core::landrun;
    const auto base = std::filesystem::temp_directory_path()
        / ("filo-path-policy-" + std::to_string(::getpid()));
    const auto root = base / "workspace";
    const auto outside = base / "workspace-neighbor";
    struct RemoveFixture {
        std::filesystem::path root;
        ~RemoveFixture() {
            std::error_code ignored;
            std::filesystem::remove_all(root, ignored);
        }
    } remove_fixture{base};

    std::error_code ec;
    std::filesystem::create_directories(root / "src", ec);
    REQUIRE_FALSE(ec);
    std::filesystem::create_directories(outside, ec);
    REQUIRE_FALSE(ec);
    std::filesystem::create_directory_symlink(outside, root / "escape", ec);
    REQUIRE_FALSE(ec);

    REQUIRE(landrun::is_landrun_path_within(root, root));
    REQUIRE(landrun::is_landrun_path_within(root, root / "src" / "future.cpp"));
    REQUIRE(landrun::is_landrun_path_within(
        root, root / "src" / ".." / "generated"));
    REQUIRE_FALSE(landrun::is_landrun_path_within(root, outside));
    REQUIRE_FALSE(landrun::is_landrun_path_within(
        root, root / "escape" / "secret"));
    REQUIRE_FALSE(landrun::is_landrun_path_within({}, root));
}

TEST_CASE("landrun startup configuration cannot change after it is frozen",
          "[landrun]") {
    // Exercise the irreversible production lifecycle in a child so the
    // randomized unit-test process remains configurable for other cases.
    (void)core::landrun::LandrunSettings::instance();
    const pid_t child = ::fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        auto& settings = core::landrun::LandrunSettings::instance();
        settings.configure_startup({
            .mode = core::landrun::LandrunMode::workspace_write,
        });
        settings.freeze_startup_configuration();
        try {
            settings.configure_startup({.mode = core::landrun::LandrunMode::off});
        } catch (const std::logic_error&) {
            ::_exit(0);
        } catch (...) {
            ::_exit(2);
        }
        ::_exit(1);
    }
    int status = 0;
    REQUIRE(::waitpid(child, &status, 0) == child);
    REQUIRE(WIFEXITED(status));
    REQUIRE(WEXITSTATUS(status) == 0);
}

TEST_CASE("landrun policy compiler confines writes to workspace and scratch roots",
          "[landrun]") {
    namespace landrun = core::landrun;
    const auto primary = std::filesystem::current_path();
    const auto additional = primary / "tests";
    const core::workspace::SessionWorkspace workspace{
        core::workspace::WorkspaceSnapshot{
            .primary = primary,
            .additional = {additional},
            .enforce = true,
        }};

    const auto policy = landrun::LandrunPolicyCompiler::compile(
        workspace, landrun::LandrunMode::workspace_write);
    REQUIRE(policy.enabled());
    REQUIRE_FALSE(policy.allow_network);
    REQUIRE(std::ranges::find(policy.writable_roots,
                              landrun::normalize_landrun_path(primary))
            != policy.writable_roots.end());
    REQUIRE(std::ranges::find(policy.writable_roots,
                              landrun::normalize_landrun_path(additional))
            != policy.writable_roots.end());
    REQUIRE(std::ranges::find(policy.writable_roots,
                              landrun::normalize_landrun_path("/tmp"))
            != policy.writable_roots.end());
    const auto host_tmpdir = landrun::LandrunSettings::instance().host_tmpdir();
    if (!host_tmpdir.empty()) {
        REQUIRE(std::ranges::find(policy.writable_roots, host_tmpdir)
                != policy.writable_roots.end());
    }
}

TEST_CASE("landrun policy compiler accepts explicit immutable dependencies",
          "[landrun]") {
    namespace landrun = core::landrun;
    const auto primary = std::filesystem::current_path();
    const auto excluded = primary / "tests";
    const auto process_temp = std::filesystem::temp_directory_path();
    const auto runtime = process_temp / ".filo-explicit-runtime";
    const core::workspace::SessionWorkspace workspace{
        core::workspace::WorkspaceSnapshot{
            .primary = primary,
            .additional = {excluded},
            .enforce = true,
        }};

    const landrun::LandrunPolicyCompiler compiler({
        .excluded_paths = {excluded, process_temp},
        .runtime_root = runtime,
        .host_tmpdir = process_temp,
    });
    const auto policy = compiler.build(
        workspace, landrun::LandrunMode::workspace_write);

    CHECK(std::ranges::find(policy.writable_roots,
                            landrun::normalize_landrun_path(primary))
          != policy.writable_roots.end());
    CHECK(std::ranges::find(policy.writable_roots,
                            landrun::normalize_landrun_path(excluded))
          == policy.writable_roots.end());
    CHECK(std::ranges::find(policy.writable_roots,
                            landrun::normalize_landrun_path(runtime))
          != policy.writable_roots.end());
    CHECK(std::ranges::find(policy.writable_roots,
                            landrun::normalize_landrun_path(process_temp))
          == policy.writable_roots.end());
}

TEST_CASE("read-only policy keeps workspaces readable and private scratch writable",
          "[landrun]") {
    namespace landrun = core::landrun;
    auto& settings = landrun::LandrunSettings::instance();
    const auto previous = settings.startup_configuration();
    struct RestoreConfiguration {
        landrun::LandrunSettings& settings;
        landrun::LandrunStartupConfiguration configuration;
        ~RestoreConfiguration() {
            settings.configure_startup(std::move(configuration));
        }
    } restore{settings, previous};
    settings.configure_startup({
        .mode = landrun::LandrunMode::read_only,
        .excluded_paths = previous.excluded_paths,
    });
    landrun::LandrunRuntime runtime;
    const auto primary = std::filesystem::current_path();
    const auto additional = primary / "tests";
    const core::workspace::SessionWorkspace workspace{
        core::workspace::WorkspaceSnapshot{
            .primary = primary,
            .additional = {additional},
            .enforce = true,
        }};

    const auto policy = landrun::LandrunPolicyCompiler::compile(
        workspace, landrun::LandrunMode::read_only);
    const auto normalized_primary = landrun::normalize_landrun_path(primary);
    const auto normalized_additional = landrun::normalize_landrun_path(additional);

    REQUIRE(policy.enabled());
    REQUIRE_FALSE(policy.allow_network);
    REQUIRE(std::ranges::find(policy.readable_roots, normalized_primary)
            != policy.readable_roots.end());
    REQUIRE(std::ranges::find(policy.readable_roots, normalized_additional)
            != policy.readable_roots.end());
    REQUIRE(std::ranges::find(policy.writable_roots, normalized_primary)
            == policy.writable_roots.end());
    REQUIRE(std::ranges::find(policy.writable_roots, normalized_additional)
            == policy.writable_roots.end());
    REQUIRE(std::ranges::find(
                policy.writable_roots, landrun::normalize_landrun_path("/tmp"))
            == policy.writable_roots.end());
    REQUIRE(std::ranges::find(
                policy.writable_roots,
                landrun::normalize_landrun_path(runtime.root()))
            != policy.writable_roots.end());
    REQUIRE(settings.effective_tmpdir(landrun::LandrunMode::read_only)
            == runtime.root() / "tmp");
}

TEST_CASE("landrun status distinguishes read-only from workspace-write",
          "[landrun]") {
    namespace landrun = core::landrun;
    REQUIRE(landrun::landrun_status_label(landrun::LandrunMode::off)
            == "sandbox: off");
    REQUIRE(landrun::landrun_status_label(landrun::LandrunMode::read_only)
            .find("workspace read-only") != std::string::npos);
    REQUIRE(landrun::landrun_status_label(landrun::LandrunMode::workspace_write)
            .find("workspace/temp write") != std::string::npos);
    REQUIRE(landrun::landrun_status_detail(landrun::LandrunMode::read_only)
            .find("Workspace writes are denied") != std::string::npos);
}

TEST_CASE("secure landrun environment strips credentials and selects allowed temp",
          "[landrun]") {
    core::landrun::LandrunRuntime runtime;
    char path[] = "PATH=/usr/bin:/bin";
    char language[] = "LANG=C";
    char api_key[] = "OPENAI_API_KEY=must-not-leak";
    char ssh_socket[] = "SSH_AUTH_SOCK=/tmp/agent.sock";
    char* inherited[] = {path, language, api_key, ssh_socket, nullptr};
    const core::landrun::LandrunPolicy policy{
        .mode = core::landrun::LandrunMode::workspace_write,
    };
    const auto environment = core::landrun::build_landrun_environment(
        policy, inherited);

    REQUIRE(std::ranges::find(
                environment, std::string{"OPENAI_API_KEY=must-not-leak"})
            == environment.end());
    REQUIRE(std::ranges::find(
                environment, std::string{"SSH_AUTH_SOCK=/tmp/agent.sock"})
            == environment.end());
    REQUIRE(std::ranges::any_of(environment, [&](const std::string& entry) {
        return entry == "HOME=" + (runtime.root() / "home").string();
    }));
    // Scratch goes to the private root Filo deletes on exit, not the host
    // TMPDIR, even though the host TMPDIR stays writable in this mode.
    REQUIRE(std::ranges::any_of(environment, [&](const std::string& entry) {
        return entry == "TMPDIR=" + (runtime.root() / "tmp").string();
    }));
    REQUIRE(core::landrun::LandrunSettings::instance().effective_tmpdir(
                core::landrun::LandrunMode::workspace_write)
            == runtime.root() / "tmp");
}

TEST_CASE("landrun sweeps only the runtimes of processes that are gone",
          "[landrun]") {
    namespace fs = std::filesystem;
    const auto base = fs::temp_directory_path()
        / ("filo-sweep-test-" + std::to_string(::getpid()));
    fs::remove_all(base);
    fs::create_directories(base);
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{base};

    const pid_t child = ::fork();
    REQUIRE(child >= 0);
    if (child == 0) ::_exit(0);
    int status = 0;
    REQUIRE(::waitpid(child, &status, 0) == child);
    const auto dead = std::to_string(child);
    const auto alive = std::to_string(::getppid());

    const auto orphan = base / ("filo-sandbox-" + dead + "-abcdef");
    const auto live = base / ("filo-sandbox-" + alive + "-abcdef");
    const auto own = base / ("filo-sandbox-" + std::to_string(::getpid()) + "-abcdef");
    const auto unrelated = base / ("filo-" + dead);
    const auto malformed = base / ("filo-sandbox-" + dead + "-abc");
    for (const auto& dir : {orphan, live, own, unrelated, malformed}) {
        fs::create_directories(dir / "tmp");
        std::ofstream(dir / "tmp" / "scratch") << "x";
    }
    const auto target = base / "target";
    fs::create_directories(target);
    std::ofstream(target / "keep") << "x";
    fs::create_directory_symlink(target, base / ("filo-sandbox-" + dead + "-zzzzzz"));
    // A link planted inside an orphan is unlinked, never followed.
    fs::create_directory_symlink(target, orphan / "tmp" / "planted");
    // A dead pid whose directory is still locked belongs to a live owner the
    // pid cannot see, such as one in another pid namespace sharing /tmp.
    const auto locked = base / ("filo-sandbox-" + dead + "-locked");
    fs::create_directories(locked);
    const int lock = ::open(locked.c_str(), O_RDONLY | O_DIRECTORY);
    REQUIRE(lock >= 0);
    REQUIRE(::flock(lock, LOCK_EX | LOCK_NB) == 0);

    CHECK(core::landrun::remove_stale_landrun_runtimes(base) == 1);
    CHECK(fs::exists(locked));
    ::close(lock);
    CHECK(core::landrun::remove_stale_landrun_runtimes(base) == 1);
    CHECK_FALSE(fs::exists(locked));
    CHECK_FALSE(fs::exists(orphan));
    CHECK(fs::exists(live / "tmp" / "scratch"));
    CHECK(fs::exists(own / "tmp" / "scratch"));
    CHECK(fs::exists(unrelated));
    CHECK(fs::exists(malformed));
    CHECK(fs::exists(target / "keep"));
    CHECK(fs::is_symlink(base / ("filo-sandbox-" + dead + "-zzzzzz")));
    CHECK(core::landrun::remove_stale_landrun_runtimes(base / "missing") == 0);
}

/**
 * Protection without confinement -- the shape a withheld steering file needs.
 *
 * Nothing else about the host view is narrowed, so credentials stay inherited
 * and HOME stays HOME; the only difference is that one path becomes unreadable
 * to the child. Both failure directions matter: scrubbing the environment here
 * would break tooling the user never asked to sandbox, and skipping the helper
 * here would silently drop the protection entirely.
 */
TEST_CASE("protection-only policy engages the kernel without confining the child",
          "[landrun]") {
    namespace landrun = core::landrun;

    landrun::LandrunPolicy policy;
    CHECK_FALSE(policy.enabled());
    CHECK_FALSE(policy.confines());
    CHECK_FALSE(policy.protects_paths());

    landrun::add_protected_read_path(policy, "/workspace/AGENTS.md");
    CHECK_FALSE(policy.confines());
    CHECK(policy.protects_paths());
    CHECK(policy.enabled());

    // It still has to travel through the helper, or the deny never reaches a
    // kernel. `--mode off` is what says "confine nothing, subtract this".
    const auto launch = landrun::prepare_shell_launch(policy);
    REQUIRE(launch.arguments.size() >= 5);
    REQUIRE(launch.arguments[1] == "__landrun-exec");
    CHECK(launch.arguments[2] == "--mode");
    CHECK(launch.arguments[3] == "off");
    CHECK(std::ranges::find(launch.arguments, std::string{"--deny-read"})
          != launch.arguments.end());
    CHECK(std::ranges::find(launch.arguments, std::string{"/workspace/AGENTS.md"})
          != launch.arguments.end());

    // ...and it must not confiscate the environment on the way.
    char path[] = "PATH=/usr/bin:/bin";
    char api_key[] = "OPENAI_API_KEY=inherited";
    char home[] = "HOME=/Users/someone";
    char* inherited[] = {path, api_key, home, nullptr};
    const auto environment = landrun::build_landrun_environment(policy, inherited);
    CHECK(std::ranges::find(environment, std::string{"OPENAI_API_KEY=inherited"})
          != environment.end());
    CHECK(std::ranges::find(environment, std::string{"HOME=/Users/someone"})
          != environment.end());
    CHECK(std::ranges::find(environment, std::string{"FILO_SANDBOX_NETWORK_DISABLED=1"})
          == environment.end());
}

/**
 * Whether a subtraction is expressible is a backend property, and callers must
 * be able to ask before composing one: a policy an allow-list-only backend
 * cannot represent is refused outright, so guessing would turn "protect this
 * file" into "no commands run at all".
 *
 * Deliberately does not call apply() -- that would confine the test process
 * irreversibly. End-to-end enforcement lives in tests/test_landrun_native.cpp.
 */
TEST_CASE("backends state whether they can subtract a protected path", "[landrun]") {
    const auto driver = core::landrun::make_landrun_driver();
    REQUIRE(driver);
#if defined(__APPLE__)
    // SBPL is last-match-wins, so a deny after a broad allow carves exactly one
    // hierarchy out of the granted view.
    CHECK(driver->supports_protected_paths());
#else
    // Landlock rules only ever grant; there is no rule that removes a file from
    // an allowed directory.
    CHECK_FALSE(driver->supports_protected_paths());
#endif
}

TEST_CASE("landrun generic exclusions remove roots and protect nested paths", "[landrun]") {
    namespace landrun = core::landrun;
    auto& settings = landrun::LandrunSettings::instance();
    const auto previous = settings.startup_configuration();
    struct RestoreConfiguration {
        landrun::LandrunSettings& settings;
        landrun::LandrunStartupConfiguration configuration;
        ~RestoreConfiguration() {
            settings.configure_startup(std::move(configuration));
        }
    } restore{settings, previous};

    const auto root = std::filesystem::current_path();
    std::vector<std::filesystem::path> exclusions{"/tmp", root / "src"};
    const auto host_tmpdir = settings.host_tmpdir();
    if (!host_tmpdir.empty()) exclusions.push_back(host_tmpdir);
    settings.configure_startup({
        .mode = previous.mode,
        .excluded_paths = std::move(exclusions),
    });
    const core::workspace::SessionWorkspace workspace{
        core::workspace::WorkspaceSnapshot{.primary = root, .enforce = true}};
    const auto policy = landrun::LandrunPolicyCompiler::compile(
        workspace, landrun::LandrunMode::workspace_write);
    REQUIRE(std::ranges::find(policy.writable_roots,
                              landrun::normalize_landrun_path("/tmp"))
            == policy.writable_roots.end());
    if (!host_tmpdir.empty() && host_tmpdir != landrun::normalize_landrun_path("/tmp")) {
        REQUIRE(std::ranges::find(policy.writable_roots, host_tmpdir)
                == policy.writable_roots.end());
    }
    REQUIRE(std::ranges::find(
                policy.protected_read_paths,
                landrun::normalize_landrun_path(root / "src"))
            != policy.protected_read_paths.end());
    REQUIRE(std::ranges::find(
                policy.protected_write_paths,
                landrun::normalize_landrun_path(root / "src"))
            != policy.protected_write_paths.end());
}

TEST_CASE("automatic sensitive paths do not generate an unsupported Landlock subtraction",
          "[landrun]") {
    namespace landrun = core::landrun;
    const auto root = std::filesystem::temp_directory_path()
        / ("filo-policy-" + std::to_string(::getpid()));
    struct RemoveFixture {
        std::filesystem::path root;
        ~RemoveFixture() {
            std::error_code ignored;
            std::filesystem::remove_all(root, ignored);
        }
    } remove_fixture{root};
    std::error_code ec;
    std::filesystem::create_directories(root, ec);
    REQUIRE_FALSE(ec);
    {
        std::ofstream secret(root / ".env");
        secret << "TOKEN=fixture\n";
    }
    const core::workspace::SessionWorkspace workspace{
        core::workspace::WorkspaceSnapshot{.primary = root, .enforce = true}};
    const auto policy = landrun::LandrunPolicyCompiler::compile(
        workspace, landrun::LandrunMode::workspace_write);
    REQUIRE(std::ranges::find(
                policy.protected_read_paths,
                landrun::normalize_landrun_path(root / ".env"))
            == policy.protected_read_paths.end());
    REQUIRE(std::ranges::find(
                policy.protected_write_paths,
                landrun::normalize_landrun_path(root / ".git/hooks"))
            == policy.protected_write_paths.end());
}

TEST_CASE("secure data policy recognizes common credential paths", "[landrun]") {
    REQUIRE(core::workspace::is_sensitive_agent_path("project/.env.production"));
    REQUIRE(core::workspace::is_sensitive_agent_path("project/certs/client.pem"));
    REQUIRE(core::workspace::is_sensitive_agent_path("project/.ssh/id_ed25519"));
    REQUIRE_FALSE(core::workspace::is_sensitive_agent_path("project/src/main.cpp"));
}

TEST_CASE("secure path visibility cannot be weakened by workspace ignore rules",
          "[landrun]") {
    auto& settings = core::landrun::LandrunSettings::instance();
    const auto previous = settings.startup_configuration();
    struct RestoreConfiguration {
        core::landrun::LandrunSettings& settings;
        core::landrun::LandrunStartupConfiguration configuration;
        ~RestoreConfiguration() {
            settings.configure_startup(std::move(configuration));
        }
    } restore{settings, previous};
    settings.configure_startup({
        .mode = core::landrun::LandrunMode::workspace_write,
        .excluded_paths = previous.excluded_paths,
    });

    const core::workspace::AgentIgnorePathVisibilityFactory factory;
    const auto visibility = factory.for_root(std::filesystem::current_path());
    REQUIRE(visibility.is_hidden(std::filesystem::current_path() / ".env"));
    REQUIRE_FALSE(visibility.is_hidden(std::filesystem::current_path() / "README.md"));
}

TEST_CASE("disabled landrun policy prepares the shell directly", "[landrun]") {
    const auto launch = core::landrun::prepare_shell_launch({});
    REQUIRE((launch.executable == "/bin/bash" || launch.executable == "/bin/sh"));
    REQUIRE_FALSE(launch.arguments.empty());
    REQUIRE((launch.arguments.front() == "bash" || launch.arguments.front() == "sh"));
}

TEST_CASE("enabled landrun launch transports roots as exact argv entries", "[landrun]") {
    core::landrun::LandrunPolicy policy{
        .mode = core::landrun::LandrunMode::workspace_write,
        .writable_roots = {"/tmp/a root with spaces"},
    };
    const auto launch = core::landrun::prepare_shell_launch(policy);
    REQUIRE_FALSE(launch.executable.empty());
    REQUIRE(launch.arguments.size() >= 10);
    REQUIRE(launch.arguments[1] == "__landrun-exec");
    REQUIRE(launch.arguments[2] == "--mode");
    REQUIRE(launch.arguments[3] == "workspace-write");
    REQUIRE(launch.arguments[4] == "--rw");
    REQUIRE(launch.arguments[5] == "/tmp/a root with spaces");
    REQUIRE(std::ranges::find(launch.arguments, std::string{"--"})
            != launch.arguments.end());
}

TEST_CASE("landrun launch labels the denials with this Filo's pid", "[landrun]") {
    const auto launch = core::landrun::prepare_shell_launch(
        {.mode = core::landrun::LandrunMode::workspace_write});
    const auto label = std::ranges::find(launch.arguments, std::string{"--report-label"});
    REQUIRE(label != launch.arguments.end());
    REQUIRE(std::next(label) != launch.arguments.end());
    CHECK(*std::next(label) == "filo[" + std::to_string(::getpid()) + "]");
    CHECK(*std::next(label) == core::landrun::sandbox_report_label());
    // The label is a helper option: it must precede the target's argv.
    CHECK(label < std::ranges::find(launch.arguments, std::string{"--"}));
}

TEST_CASE("sandbox denial tally counts the kernel's reports by kind", "[landrun]") {
    core::landrun::SandboxDenialTally tally("/Users/me/");
    constexpr std::string_view kPrefix =
        "2026-12-23 16:50:34.798 E  kernel[0:34b75] [com.apple.sandbox.reporting:violation] ";
    const auto report = [&](std::string_view body) {
        tally.add_line(std::string(kPrefix) + std::string(body));
        tally.add_line("filo[4242]");  // the label line log prints after each report
    };
    tally.add_line("Timestamp               Ty Process[PID:TID]");
    report("Sandbox: xcodebuild(32942) deny(1) file-write-create /Users/me/Library/Caches/com.apple.DeveloperTools");
    report("2 duplicate reports for Sandbox: xcodebuild(32942) deny(1) file-write-create /Users/me/Library/Caches/com.apple.DeveloperTools/x/y");
    report("Sandbox: touch(1) deny(1) file-write-create /Users/me/a file with spaces");
    report("Sandbox: touch(1) deny(1) file-write-create /Users/meadow/x");
    report("Sandbox: mkdir(2) deny(1) file-write-data /dev/dtracehelper");
    report("Sandbox: cat(3) deny(1) file-read-data /Users/me/.ssh/id_ed25519");
    report("Sandbox: curl(4) deny(1) network-outbound /private/var/run/mDNSResponder");
    report("1 duplicate report for Sandbox: git(5) deny(1) mach-lookup com.apple.logd");
    report("Sandbox: git(5) deny(1) system-info vfs.disk-space");
    tally.add_line("not a report at all");

    const auto denials = tally.result(2);
    CHECK(denials.writes == 5);
    CHECK(denials.reads == 1);
    CHECK(denials.network == 1);
    CHECK(denials.system == 3);  // the device write, the folded lookup, the probe
    CHECK(denials.total() == 10);
    REQUIRE(denials.write_targets.size() == 2);
    // Grouped three directories below home, most frequent first; a sibling
    // whose name merely starts with the home path is not under it.
    CHECK(denials.write_targets[0]
          == std::pair<std::string, std::uint64_t>{"~/Library/Caches/com.apple.DeveloperTools", 3});
    CHECK(denials.write_targets[1].second == 1);
    CHECK(tally.result(5).write_targets.size() == 3);
    CHECK(std::ranges::count(tally.result(5).write_targets,
                             std::string{"/Users/meadow/x"},
                             &std::pair<std::string, std::uint64_t>::first) == 1);
    CHECK(std::ranges::count(tally.result(5).write_targets,
                             std::string{"~/a file with spaces"},
                             &std::pair<std::string, std::uint64_t>::first) == 1);
}

TEST_CASE("platform landrun driver reports an explicit backend", "[landrun]") {
    const auto driver = core::landrun::make_landrun_driver();
    REQUIRE(driver);
    const auto probe = driver->probe();
    REQUIRE_FALSE(probe.backend.empty());
    REQUIRE_FALSE(probe.detail.empty());
}

TEST_CASE("scratch scope matches the sandbox temp grants in every mode",
          "[landrun][scratch]") {
    // The invariant that makes the native tools and the confined shell agree:
    // whatever temp directory the compiled policy hands the process tree must
    // also be in the scope the native path tools consult. A previous revision
    // configured scratch from LandrunSettings::effective_tmpdir(), a strict
    // subset, so the shell could create /tmp/output while read denied it.
    namespace landrun = core::landrun;

    std::error_code ec;
    const auto base = std::filesystem::temp_directory_path(ec)
        / std::format("filo-scratch-invariant-{}", std::rand());
    // Keep the synthetic project outside every shared temp root. On Linux,
    // temp_directory_path() is /tmp, which is deliberately part of scratch.
    // The compiler only needs an absolute project root; it need not exist.
    const auto primary = base.root_path()
        / std::format("filo-project-invariant-{}", std::rand());
    const auto runtime = base / "runtime";
    const auto host_tmpdir = base / "hosttmp";
    std::filesystem::create_directories(runtime, ec);
    std::filesystem::create_directories(host_tmpdir, ec);

    const core::workspace::SessionWorkspace workspace{
        core::workspace::WorkspaceSnapshot{
            .primary = primary,
            .additional = {},
            .enforce = true,
        }};

    const landrun::LandrunPolicyEnvironment environment{
        .excluded_paths = {},
        .runtime_root = runtime,
        .host_tmpdir = host_tmpdir,
    };

    for (const auto mode : {landrun::LandrunMode::read_only,
                            landrun::LandrunMode::workspace_write}) {
        INFO("mode: " << landrun::landrun_mode_name(mode));

        const auto policy = landrun::LandrunPolicyCompiler(environment).build(workspace, mode);
        const auto scope = landrun::landrun_temp_scope(environment, mode);

        // Every temp root the sandbox grants must be reachable by native tools.
        for (const auto& root : scope.readable_roots()) {
            INFO("readable root: " << root.string());
            REQUIRE(std::ranges::find(policy.readable_roots,
                                      landrun::normalize_landrun_path(root))
                    != policy.readable_roots.end());
            REQUIRE(scope.allows_read(
                landrun::normalize_landrun_path(root / "probe.txt")));
        }
        for (const auto& root : scope.writable_roots()) {
            INFO("writable root: " << root.string());
            REQUIRE(std::ranges::find(policy.writable_roots,
                                      landrun::normalize_landrun_path(root))
                    != policy.writable_roots.end());
            REQUIRE(scope.allows_write(
                landrun::normalize_landrun_path(root / "probe.txt")));
        }

        // The shared temp directories the shell can reach are in scope. This is
        // the exact assertion the old effective_tmpdir() wiring failed.
        REQUIRE(scope.allows_read(landrun::normalize_landrun_path(host_tmpdir / "produced.txt")));
        REQUIRE(scope.allows_read(landrun::normalize_landrun_path(runtime / "tmp" / "produced.txt")));
        if (std::filesystem::is_directory("/tmp", ec)) {
            REQUIRE(scope.allows_read(landrun::normalize_landrun_path("/tmp/produced.txt")));
        }

        // Project roots are never part of scratch; they are admitted by the
        // workspace roots instead.
        REQUIRE_FALSE(scope.allows_read(primary / "src.cpp"));
    }

    // Writability tracks the mode: read-only shares temp read access but keeps
    // writes confined to the sandbox's private root.
    const auto read_only = landrun::landrun_temp_scope(
        environment, landrun::LandrunMode::read_only);
    const auto host_probe = landrun::normalize_landrun_path(host_tmpdir / "x.txt");
    const auto runtime_probe = landrun::normalize_landrun_path(runtime / "tmp" / "x.txt");
    REQUIRE(read_only.allows_read(host_probe));
    REQUIRE_FALSE(read_only.allows_write(host_probe));
    REQUIRE(read_only.allows_write(runtime_probe));

    const auto workspace_write = landrun::landrun_temp_scope(
        environment, landrun::LandrunMode::workspace_write);
    REQUIRE(workspace_write.allows_write(landrun::normalize_landrun_path(host_tmpdir / "x.txt")));

    // Disabled sandbox contributes no scratch; the composition root supplies
    // the unsandboxed posture instead.
    REQUIRE(landrun::landrun_temp_scope(environment, landrun::LandrunMode::off).empty());

    std::filesystem::remove_all(base, ec);
}

TEST_CASE("excluded paths are withheld from the scratch scope",
          "[landrun][scratch]") {
    namespace landrun = core::landrun;

    std::error_code ec;
    // Deliberately nest beneath the unconditional shared /tmp grant. This is
    // the Linux topology that exposed the regression; using
    // temp_directory_path() would place the fixture elsewhere on macOS and
    // leave the parent-grant/child-exclusion interaction untested.
    const auto base = landrun::normalize_landrun_path("/tmp")
        / std::format("filo-scratch-excluded-{}", std::rand());
    const auto runtime = base / "runtime";
    const auto host_tmpdir = base / "hosttmp";
    std::filesystem::create_directories(runtime, ec);
    std::filesystem::create_directories(host_tmpdir, ec);

    const auto scope = landrun::landrun_temp_scope(
        landrun::LandrunPolicyEnvironment{
            .excluded_paths = {host_tmpdir},
            .runtime_root = runtime,
            .host_tmpdir = host_tmpdir,
        },
        landrun::LandrunMode::workspace_write);

    REQUIRE_FALSE(scope.allows_read(landrun::normalize_landrun_path(host_tmpdir / "secret.txt")));
    REQUIRE(scope.allows_write(landrun::normalize_landrun_path(runtime / "tmp" / "ok.txt")));

    std::filesystem::remove_all(base, ec);
}
