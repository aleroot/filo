#include "ShellTool.hpp"
#include "SteeringEnforcement.hpp"
#include "ToolArgumentUtils.hpp"
#include "ToolNames.hpp"
#include "ToolPolicy.hpp"
#include "../context/SessionContext.hpp"
#include "../landrun/LandrunPolicyCompiler.hpp"
#include "../landrun/LandrunSettings.hpp"
#include "../permissions/CommandPolicy.hpp"
#include "../permissions/ShellCommandParser.hpp"
#include "../utils/JsonUtils.hpp"
#include "../utils/StringUtils.hpp"
#include "../changes/TurnChangeTracker.hpp"
#include <simdjson.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <format>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace core::tools {
namespace {

// The longest a command-session call may wait (codex-rs unified exec caps an
// empty poll at DEFAULT_MAX_BACKGROUND_TERMINAL_TIMEOUT_MS).
constexpr int64_t kMaxYieldMs = 300'000;

/// A hint for a command that failed because a program is not installed:
/// models trained on other harnesses reach for `rg` and `fd`, and some gave
/// up on the task after "command not found" instead of searching otherwise.
[[nodiscard]] std::optional<std::string> missing_program_note(std::string_view output, int exit_code) {
    if (exit_code != 127) return std::nullopt;
    constexpr std::string_view kNotFound = ": command not found";
    const auto at = output.find(kNotFound);
    if (at == std::string_view::npos) return std::nullopt;
    const auto space = output.find_last_of(" \n", at);
    const std::size_t begin = space == std::string_view::npos ? 0 : space + 1;
    const std::string_view program = output.substr(begin, at - begin);
    if (program.empty()) return std::nullopt;
    const bool search = program == "rg" || program == "fd" || program == "ag";
    return std::format("`{}` is not installed on this machine. {}", program,
                       search ? "Search with the grep_search and file_search tools, or with grep and "
                                "find in the shell."
                              : "Use another command or tool for this step.");
}

/// Appends @p output, escaped, and the note for a missing program after it:
/// in the output itself, since an exec script often prints only that.
void append_output(std::string& json, std::string_view output, std::optional<int> exit_code) {
    core::utils::append_escaped_utf8_safe(json, output);
    if (!exit_code) return;
    if (const auto note = missing_program_note(output, *exit_code)) {
        json += core::utils::escape_json_string("\n[Filo] " + *note);
    }
}

/// A command-session step as the script reads it before ExecTool shapes it:
/// the output, then the exit code once the command ended or the id that
/// continues it.
[[nodiscard]] std::string session_result(const shell::ShellSessions::CommandStep& step) {
    if (!step.error.empty()) {
        return std::format(R"({{"error":"{}"}})", core::utils::escape_json_string(step.error));
    }
    std::string json;
    json.reserve(step.output.size() + step.output.size() / 8 + 96);
    json += R"({"output":")";
    append_output(json, step.output, step.exit_code);
    json += '"';
    if (step.exit_code) std::format_to(std::back_inserter(json), R"(,"exit_code":{})", *step.exit_code);
    if (step.process_id) std::format_to(std::back_inserter(json), R"(,"process_id":{})", *step.process_id);
    std::format_to(std::back_inserter(json), R"(,"wall_time_seconds":{:.3f}}})",
                   step.wall_time.count());
    return json;
}

/// The command and URL policies' verdict on text a shell will run: the
/// error result when either blocks it.
[[nodiscard]] std::optional<std::string> policy_error(std::string_view text) {
    if (const auto blocked = policy::enforce_command_policy(names::kRunTerminalCommand, text)) {
        return std::format(R"({{"error":"Tool policy blocked command: {}"}})",
                           core::utils::escape_json_string(*blocked));
    }
    if (const auto blocked = policy::enforce_url_policy(names::kRunTerminalCommand, text)) {
        return std::format(R"({{"error":"Tool policy blocked URL: {}"}})",
                           core::utils::escape_json_string(*blocked));
    }
    return std::nullopt;
}

/// Why a read-only worker's shell refused @p command. A command that is not
/// complete (a dangling `&&`, an unterminated quote) is reported as such:
/// blaming read-only mode would send the model looking for another command
/// when the one it wrote only needs finishing.
[[nodiscard]] std::string read_only_refusal(std::string_view command) {
    constexpr std::string_view kReadOnly =
        "This worker is read-only: its shell runs only commands that change nothing "
        "(for example git diff/log/show, ls, cat, grep). Use one of those, or report what "
        "needs a writing worker.";
    if (const auto unfinished = core::permissions::incomplete_command_reason(command)) {
        return std::format(
            R"({{"error":"The command is incomplete: {}. Nothing ran; complete it and run it again."}})",
            core::utils::escape_json_string(*unfinished));
    }
    const auto parsed = core::permissions::parse_shell_commands(command);
    if (parsed) return std::format(R"({{"error":"{}"}})", kReadOnly);
    return std::format(R"({{"error":"{} This command was not checked because {}."}})", kReadOnly,
                       core::utils::escape_json_string(parsed.error()));
}

} // namespace
} // namespace core::tools

namespace core::tools {

ShellTool::ShellTool() : ShellTool(std::make_shared<shell::ShellSessions>()) {}
ShellTool::ShellTool(std::unique_ptr<shell::IShellExecutor> executor)
    : ShellTool(std::make_shared<shell::ShellSessions>(std::move(executor))) {}
ShellTool::ShellTool(std::shared_ptr<shell::ShellSessions> sessions) : sessions_(std::move(sessions)) {
    if (!sessions_) throw std::invalid_argument("ShellTool requires a session owner");
}
void ShellTool::clear_session_state(std::string_view session_id) { sessions_->clear(session_id); }
void ShellTool::move_session_state(std::string_view from, std::string_view to) { sessions_->move(from, to); }

ToolDefinition ShellTool::get_definition() const {
    return {
        .name  = std::string(names::kRunTerminalCommand),
        .title = "Run",
        .description =
            "Run a local command in persistent bash. stdout and stderr are merged; check exit_code. "
            "working_dir uses a per-call subshell. Timeout defaults to 600 seconds; a timeout "
            "stops only that command and keeps the session. Start servers in the background: "
            "cmd > out.log 2>&1 &. Run finite work that may take minutes (test suites, "
            "xcodebuild, CI waits) as (cmd; echo \"exit=$?\") > out.log 2>&1 & and poll with "
            "short calls (sleep 60; tail -5 out.log) until the exit line appears: the user "
            "sees no output until a call returns.",
        .parameters = {
            {"command",          "string", "Bash command.", true},
            {"working_dir",      "string",
             "Per-call directory; defaults to the persistent session directory.", false},
            {"timeout_seconds",  "integer",
             "Timeout in seconds, capped at 3600.", false},
        },
        .output_schema =
            R"({"type":"object","properties":{"output":{"type":"string","description":"Combined stdout and stderr from the command."},"exit_code":{"type":"integer","description":"The command's process exit status."}},"required":["output","exit_code"],"additionalProperties":false})",
        .annotations = {
            .destructive_hint = true,  // can modify filesystem, kill processes, etc.
            .open_world_hint  = true,  // can make network calls, spawn arbitrary processes
        },
    };
}

ToolDefinition ShellTool::execution_definition() const {
    auto definition = get_definition();
    for (auto& parameter : definition.parameters) {
        if (parameter.name == "command") parameter.required = false;
    }
    definition.parameters.push_back(
        {"yield_time_ms", "integer", "Return after this long, leaving the command running.", false});
    definition.parameters.push_back(
        {"tty", "boolean", "Run the command session on a pseudo-terminal.", false});
    definition.parameters.push_back(
        {"process_id", "integer", "The command session to write to or read.", false});
    definition.parameters.push_back(
        {"input", "string", "Text written to the command session's stdin.", false});
    return definition;
}

std::string ShellTool::execute(
    const std::string& json_args,
    const core::context::SessionContext& context)
{
    return execute_impl(json_args, context, {});
}

std::string ShellTool::execute(
    const std::string& json_args,
    const ToolInvocationContext& invocation)
{
    if (invocation.policy
        && !core::landrun::LandrunSettings::instance().enabled()) {
        return R"({"error":"Network policy: shell execution requires an active OS sandbox."})";
    }
    return execute_impl(
        json_args,
        invocation.session_context,
        invocation.tool_call_id,
        invocation.change_tracker,
        invocation.cancellation_requested);
}

std::string ShellTool::execute_impl(
    const std::string& json_args,
    const core::context::SessionContext& context,
    std::string_view tool_call_id,
    std::shared_ptr<core::changes::TurnChangeTracker> tracker,
    const std::function<bool()>& cancelled)
{
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (parser.parse(json_args).get(doc) != simdjson::SUCCESS) {
        return R"({"error":"Invalid JSON arguments provided to shell skill."})";
    }

    // Command sessions are reached only through an exec script's
    // exec_command and write_stdin, which ExecTool translates into these
    // fields; the schema a model sees for this tool declares none of them.
    if (int64_t process_id = 0; doc["process_id"].get(process_id) == simdjson::SUCCESS) {
        std::string_view input;
        std::ignore = doc["input"].get(input);
        int64_t yield_ms = 0;
        std::ignore = doc["yield_time_ms"].get(yield_ms);
        return continue_session(static_cast<int>(process_id), input, yield_ms, context,
                                tool_call_id);
    }
    std::optional<std::chrono::milliseconds> session_yield;
    if (int64_t yield_ms = 0; doc["yield_time_ms"].get(yield_ms) == simdjson::SUCCESS) {
        session_yield = std::chrono::milliseconds{std::clamp<int64_t>(yield_ms, 0, kMaxYieldMs)};
    }
    bool tty = false;
    std::ignore = doc["tty"].get(tty);

    std::string_view command_view;
    if (doc["command"].get(command_view) != simdjson::SUCCESS) {
        return R"({"error":"Missing 'command' argument."})";
    }
    // An empty command used to "succeed" with no output, and a model read
    // that as its work being done and ended the turn.
    if (core::utils::str::trim_ascii_view(command_view).empty()) {
        return R"({"error":"The command is empty, so nothing ran. Write the command to run in it."})";
    }

    std::string working_dir;
    std::string_view wd_view;
    if (doc["working_dir"].get(wd_view) == simdjson::SUCCESS && !wd_view.empty()) {
        std::filesystem::path resolved_path;
        if (const auto access_error = detail::check_workspace_access(
                std::filesystem::path(wd_view),
                std::string(wd_view),
                context,
                &resolved_path,
                names::kRunTerminalCommand)) {
            return *access_error;
        }
        std::error_code ec;
        if (!std::filesystem::is_directory(resolved_path, ec)) {
            return std::format(
                R"({{"error":"working_dir does not exist or is not a directory: '{}'"}})",
                core::utils::escape_json_string(std::string(wd_view)));
        }
        working_dir = resolved_path.string();
    }

    // Optional per-command timeout.
    std::chrono::milliseconds timeout = shell::IShellExecutor::kDefaultTimeout;
    int64_t timeout_secs = 0;
    if (doc["timeout_seconds"].get(timeout_secs) == simdjson::SUCCESS
            && timeout_secs > 0) {
        // Cap at 1 hour to prevent accidental infinite waits.
        timeout_secs = std::min(timeout_secs, static_cast<int64_t>(3600));
        timeout = std::chrono::milliseconds{timeout_secs * 1000};
    }

    if (auto blocked = policy_error(command_view)) return *std::move(blocked);

    // Enforced here: an autonomous permission profile never prompts.
    if (context.read_only_shell && !core::permissions::shell_call_is_allowed(json_args)) {
        return read_only_refusal(command_view);
    }

    // The shell is the escape hatch every path gate has: `cat AGENTS.md` reads
    // a file no path-taking tool would hand over. How that is prevented depends
    // on the host — the kernel subtracts the paths when it can, and only then is
    // the command text left alone — so the decision lives in one place.
    // Relative references resolve against the directory the command runs in,
    // which is where the persistent session shell starts.
    const auto steering = SteeringEnforcement::for_context(context);
    if (const auto steering_error = steering.command_error(
            command_view,
            working_dir.empty() ? context.workspace_view().primary()
                                : std::filesystem::path(working_dir))) {
        return *steering_error;
    }

    // Delegate to the platform executor.
    // Working-directory subshell logic is encapsulated inside the executor so
    // that ShellTool stays platform-agnostic.
    const auto landrun_policy = steering.child_policy(
        core::landrun::LandrunPolicyCompiler::compile(
            context.workspace_view(),
            core::landrun::LandrunSettings::instance().mode()));
    std::function<void(int)> before_dispatch;
    if (tracker) before_dispatch = [tracker](int group) { tracker->note_process_group(group); };
    if (session_yield) {
        return session_result(sessions_->start_command({
            .session_id = std::string(context.shell_session()),
            .command = std::string(command_view),
            .working_dir = working_dir,
            .tool_call_id = std::string(tool_call_id),
        }, context.workspace_view().primary(), landrun_policy, *session_yield, tty,
           before_dispatch));
    }
    const auto result = sessions_->run({
        .session_id = std::string(context.shell_session()),
        .command = std::string(command_view),
        .working_dir = working_dir,
        .tool_call_id = std::string(tool_call_id),
    }, context.workspace_view().primary(), landrun_policy, timeout, before_dispatch, cancelled);

    // Field is named "output" because both stdout and stderr are captured.
    // Escaped straight into the reply: output can be megabytes, and an
    // intermediate escaped copy would double the peak for nothing.
    std::string json;
    json.reserve(result.output.size() + result.output.size() / 8 + 40);
    json += R"({"output":")";
    append_output(json, result.output, result.exit_code);
    std::format_to(std::back_inserter(json), R"(","exit_code":{}}})", result.exit_code);
    return json;
}

std::string ShellTool::continue_session(int process_id,
                                        std::string_view input,
                                        std::int64_t yield_ms,
                                        const core::context::SessionContext& context,
                                        std::string_view tool_call_id) {
    if (!input.empty()) {
        // Text written to a session can be a command for the shell or REPL
        // reading it, so it passes the gates a command's text passes.
        if (context.read_only_shell) {
            return R"({"error":"This worker is read-only: it cannot write to a running command."})";
        }
        if (auto blocked = policy_error(input)) return *std::move(blocked);
        if (const auto steering_error = SteeringEnforcement::for_context(context).command_error(
                input, context.workspace_view().primary())) {
            return *steering_error;
        }
    }
    return session_result(sessions_->continue_command(
        context.shell_session(), process_id, input,
        std::chrono::milliseconds{std::clamp<int64_t>(yield_ms, 0, kMaxYieldMs)},
        std::string(tool_call_id)));
}

} // namespace core::tools
