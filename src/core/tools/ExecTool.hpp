#pragma once

#include "Tool.hpp"
#include "../llm/Models.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>


namespace core::tools {

// `exec` runs a JavaScript script whose `tools.<name>(input)` calls reach the
// tools a step offers, and whose `text(...)` calls make up the result. A script
// that is still running when its yield time elapses stays alive as a cell;
// `wait` resumes that cell. How either tool is put on the wire is the provider
// protocol's business.

/// Whether this build has the JavaScript runtime (CMake FILO_ENABLE_JAVASCRIPT).
/// Without it no model is offered `exec`.
[[nodiscard]] constexpr bool tool_script_available() noexcept {
#ifdef FILO_ENABLE_JAVASCRIPT
    return true;
#else
    return false;
#endif
}

/// How long `exec` runs before yielding a still-running script, unless the
/// script's `// @exec:` line asks for another. Codex's default.
inline constexpr std::uint64_t kDefaultExecYieldMs = 10'000;

/// Whether @p tool_name is `exec` or `wait`, whose result is a script's
/// output, already bounded by the script's own token budget.
[[nodiscard]] bool is_tool_script_result(std::string_view tool_name) noexcept;

/// How many bytes of a script result the conversation keeps: the 10,000-token
/// truncation policy of Codex's code-mode models plus its serialization
/// allowance (codex-rs context_manager history.rs record_item_with_metadata).
[[nodiscard]] std::size_t tool_script_history_bytes() noexcept;

/// @p result cut in the middle to @p budget bytes as plain text, under
/// Codex's warning (codex-rs utils/output-truncation formatted_truncate_text).
/// A result within budget is returned unchanged.
[[nodiscard]] std::string truncate_tool_script_result(std::string_view result,
                                                      std::size_t budget);

/// The argument contract of an `exec` call: the script, as `{"source": ...}`.
[[nodiscard]] ToolDefinition exec_argument_definition();
[[nodiscard]] std::string arguments_for_source(std::string_view source);
/// The script of an `exec` call, or nothing when @p arguments is not the
/// object arguments_for_source builds.
[[nodiscard]] std::optional<std::string> source_from_arguments(std::string_view arguments);

/// What the model reads about `exec`: how scripts run, the helpers, and a
/// TypeScript declaration of every tool in @p tools.
[[nodiscard]] std::string tool_script_description(const std::vector<core::llm::Tool>& tools);

/// One tool a script can call, as the `exec` description declares it.
struct ToolScriptEntry {
    /// Stable identity across catalogs: `Tool: tools.<identifier>` (codex-rs ExecDefinition).
    std::string key;
    /// The complete section: heading, description and TypeScript declaration.
    std::string description;
};

/// The tools of @p tools a script can call, in the order the `exec`
/// description declares them.
[[nodiscard]] std::vector<ToolScriptEntry> tool_script_entries(
    const std::vector<core::llm::Tool>& tools);

/// What the model reads about `wait`: resume a cell `exec` yielded.
[[nodiscard]] std::string wait_tool_description();

/// The JavaScript identifier a tool is reachable under: `tools.<identifier>`.
[[nodiscard]] std::string script_identifier(std::string_view tool_name);

/// Arguments a script passed to a nested tool, as the tool expects them. A
/// script may pass a bare string to a tool with exactly one required string
/// parameter (`tools.apply_patch(patch)`); it becomes that parameter.
[[nodiscard]] std::string nested_tool_arguments(const ToolDefinition& definition,
                                                std::string arguments);

// Code-mode models were trained to run commands with Codex's unified exec:
// `tools.exec_command({cmd, workdir, yield_time_ms, ...})` returns after its
// yield time, and a command still running keeps a session that
// `tools.write_stdin({session_id, chars})` writes to or polls. Scripts see
// those two tools in place of `run_terminal_command`, and each call is
// translated to it, so the permission, hook, and transcript paths stay those
// of a terminal command.

/// Codex's `exec_command` (codex-rs core/src/tools/handlers/shell_spec.rs).
[[nodiscard]] ToolDefinition exec_command_definition();
/// Codex's `write_stdin` (same file).
[[nodiscard]] ToolDefinition write_stdin_definition();

/// Whether a script model calls @p tool_name beside exec rather than from a
/// script (codex-rs ToolExposure::DirectModelOnly): the tools that talk to
/// the user, and the wait that their messages end.
[[nodiscard]] bool is_direct_only_tool(std::string_view tool_name) noexcept;

/// @p text cut to @p budget_bytes the way codex-rs truncate_text cuts to a
/// token budget: head and tail kept, the tokens cut between them counted.
[[nodiscard]] std::string codex_token_truncated(std::string_view text, std::size_t budget_bytes);

/// Codex's `view_image` (codex-rs core/src/tools/handlers/view_image_spec.rs):
/// a script loads an image file as a data URL, then shows it with `image()`.
/// Each call reads the file with `read`.
[[nodiscard]] ToolDefinition view_image_definition();

/// The tools a script reaches: @p offered, with `run_terminal_command`
/// presented as `exec_command` and `write_stdin`, `read` joined by
/// `view_image`, `select_tools` presented as `tool_search`, and without the
/// direct-only tools.
[[nodiscard]] std::vector<core::llm::Tool> script_tool_surface(
    const std::vector<core::llm::Tool>& offered);

/// Codex's `tool_search` as a script sees it (codex-rs code-mode-protocol
/// TOOL_SEARCH_GUIDANCE): a ranked search of the withheld tools, which a
/// script calls directly once it found them.
[[nodiscard]] ToolDefinition tool_search_definition();

/// The answer to a script's `tools.tool_search(arguments)`: the best matches
/// among @p withheld as `{tools: [{name, description}]}`, each named by its
/// script identifier and described by its TypeScript declaration.
[[nodiscard]] std::string script_tool_search(std::string_view arguments,
                                             std::span<const core::llm::Tool> withheld);

/// The definition a script call to an alias is validated against, or
/// nothing when @p tool_name is not an alias.
[[nodiscard]] std::optional<ToolDefinition> script_alias_definition(std::string_view tool_name);

/// A script call to a tool presented under another name, rewritten for the
/// tool that runs it.
struct ScriptToolAlias {
    /// The shape of the result the script reads.
    enum class Result {
        /// Codex's unified exec result (exec_command, write_stdin).
        UnifiedExec,
        /// `{image_url, detail}` (view_image).
        ImageUrl,
    };

    std::string tool_name;
    std::string arguments;
    std::uint64_t max_output_tokens = 0;
    /// A write to a session needs no approval of its own: the command that
    /// started it was approved.
    bool pre_approved = false;
    Result result = Result::UnifiedExec;
    /// The detail an ImageUrl result reports (`high` or `original`).
    std::string detail;
};

/// The Filo call behind a script's `exec_command`, `write_stdin` or
/// `view_image` call, or nothing when @p tool_name is not an alias. @p arguments are the validated
/// arguments of the alias. Without `workdir` a command runs in
/// @p default_workdir, as Codex runs it in the turn cwd. Yield times are
/// clamped the way codex-rs unified_exec clamps them.
[[nodiscard]] std::optional<ScriptToolAlias> resolve_script_alias(
    std::string_view tool_name,
    std::string_view arguments,
    std::string_view default_workdir);

/// The result the script reads. A command reads Codex's unified exec result:
/// `{wall_time_seconds, exit_code?, session_id?, original_token_count?,
/// output}`, with the output cut in the middle to the alias's token budget.
/// `view_image` reads `{image_url, detail}`, or an error when the file is not
/// an image. A result that is neither (an error) passes through.
[[nodiscard]] std::string script_alias_result(const ScriptToolAlias& alias,
                                              std::string_view result);

/// One `tools.<name>(input)` call. `arguments` is JSON: an object, or a
/// string when the script passed one.
struct ToolScriptCall {
    std::string tool_name;
    std::string arguments;
};

/// The answer to one call. A call that ran resolves with its result (parsed
/// when it is JSON); a call that could not run rejects with @c value as the
/// error message.
struct ToolScriptReply {
    bool ran = false;
    std::string value;
};

/// Runs the tools a script calls. The runtime hands over every call the
/// script issued before it next waited, so independent calls batched with
/// Promise.all arrive together and may run in parallel.
class ToolScriptHost {
public:
    virtual ~ToolScriptHost() = default;
    /// One reply per call, in call order.
    [[nodiscard]] virtual std::vector<ToolScriptReply> run(std::span<const ToolScriptCall> calls) = 0;
    [[nodiscard]] virtual bool cancelled() const { return false; }
};

/// What `store(key, value)` keeps for later scripts of the same conversation.
/// Values are JSON text; nothing (`std::nullopt`) removes the key.
class ToolScriptStore {
public:
    /// Keys and values together, so scripts cannot grow the session without bound.
    static constexpr std::size_t kMaxBytes = 16 * 1024 * 1024;

    /// False, and nothing changes, when the value would exceed kMaxBytes.
    [[nodiscard]] bool store(std::string key, std::optional<std::string> json);
    [[nodiscard]] std::optional<std::string> load(const std::string& key) const;
    /// Forgets every value: the conversation the scripts belonged to is gone.
    void clear();

private:
    mutable std::mutex mutex_;
    std::unordered_map<std::string, std::string> values_;
    std::size_t bytes_ = 0;
};

struct ToolScriptOutcome {
    bool completed = false;
    /// True when the script is still running and @c output names its cell.
    bool running = false;
    /// The `exec` or `wait` result the model reads: status, wall time, then
    /// the text the script reported, and the error when it failed.
    std::string output;
    /// The images the script attached since the previous result.
    std::vector<core::llm::ContentPart> images;
};

/// The exec cells of one conversation. A script that yields stays here until
/// `wait` finishes it, terminates it, or @c clear drops the conversation.
class ToolScriptSession {
public:
    ToolScriptSession();
    ~ToolScriptSession();
    ToolScriptSession(const ToolScriptSession&) = delete;
    ToolScriptSession& operator=(const ToolScriptSession&) = delete;

    void clear();
    [[nodiscard]] ToolScriptOutcome execute(std::string_view source,
                                            const std::vector<core::llm::Tool>& tools,
                                            ToolScriptHost& host);
    /// @p arguments is `wait`'s JSON object: cell_id, and optionally
    /// yield_time_ms, max_tokens, and terminate.
    [[nodiscard]] ToolScriptOutcome resume(std::string_view arguments, ToolScriptHost& host);

private:
    struct State;
    std::unique_ptr<State> state_;
};

/// Runs one script to completion. A script that would yield is not kept: this
/// is the one-shot path tests use. A conversation uses ToolScriptSession.
[[nodiscard]] ToolScriptOutcome run_tool_script(std::string_view source,
                                                const std::vector<core::llm::Tool>& tools,
                                                ToolScriptHost& host,
                                                ToolScriptStore& store);

} // namespace core::tools
