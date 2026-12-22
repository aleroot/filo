#pragma once

#include <array>
#include <string_view>

namespace core::tools::names {

inline constexpr std::string_view kRunTerminalCommand = "run_terminal_command";
inline constexpr std::string_view kRunVerification = "run_verification";
inline constexpr std::string_view kRead = "read";
inline constexpr std::string_view kReadFile = "read_file"; // legacy alias for kRead
inline constexpr std::string_view kWriteFile = "write_file";
inline constexpr std::string_view kListDirectory = "list_directory";
inline constexpr std::string_view kReplace = "replace";
inline constexpr std::string_view kReplaceInFile = "replace_in_file";
inline constexpr std::string_view kFileSearch = "file_search";
inline constexpr std::string_view kGrepSearch = "grep_search";
inline constexpr std::string_view kApplyPatch = "apply_patch";
inline constexpr std::string_view kSearchReplace = "search_replace";
inline constexpr std::string_view kDeleteFile = "delete_file";
inline constexpr std::string_view kMoveFile = "move_file";
inline constexpr std::string_view kCreateDirectory = "create_directory";
inline constexpr std::string_view kGetCurrentTime = "get_current_time";
inline constexpr std::string_view kGetWorkspaceConfig = "get_workspace_config";
inline constexpr std::string_view kAskUserQuestion = "AskUserQuestion";
inline constexpr std::string_view kPython = "python";
inline constexpr std::string_view kActivateSkill = "activate_skill";
inline constexpr std::string_view kWebSearch = "web_search";
inline constexpr std::string_view kFetchUrl = "fetch_url";
// Codex's standalone web search, `web.run` on the wire (CodexWebRun.hpp).
inline constexpr std::string_view kWebRun = "web_run";
inline constexpr std::string_view kMemory = "memory";
inline constexpr std::string_view kWriteTodos = "write_todos";
inline constexpr std::string_view kReadToolResult = "read_tool_result";
inline constexpr std::string_view kConversation = "conversation";
inline constexpr std::string_view kTask = "task";
inline constexpr std::string_view kDelegateTask = "delegate_task";
inline constexpr std::string_view kReview = "review";
// Consults the advisor Filo hosts for the conversation (AdvisorTool.hpp).
inline constexpr std::string_view kAdvisor = "advisor";
inline constexpr std::string_view kExec = "exec";
// Shows a file in the interactive host's document pane (OpenDocumentTool).
inline constexpr std::string_view kOpenDocument = "open_document";
// Forks the conversation into a thread of its own (ForkTool).
inline constexpr std::string_view kFork = "fork";
// Advertised beside exec by the wire that scripts its tools: resumes a script
// that yielded.
inline constexpr std::string_view kWait = "wait";
// The names an exec script calls run_terminal_command by (Codex's unified
// exec tools). Only scripts see them; each call runs as run_terminal_command.
inline constexpr std::string_view kExecCommand = "exec_command";
inline constexpr std::string_view kWriteStdin = "write_stdin";
// Codex's asynchronous user messaging tools (AsyncUserMessages.hpp).
inline constexpr std::string_view kRequestUserInputAsync = "request_user_input_async";
inline constexpr std::string_view kSendMessageToUserAsync = "send_message_to_user_async";
// Waits, ending early when the user sends a message (SleepTool.hpp).
inline constexpr std::string_view kSleep = "sleep";
// The name an exec script views an image file by: a `read` of the file whose
// result is the image as a data URL (ExecTool.hpp).
inline constexpr std::string_view kViewImage = "view_image";
// Loads deferred tools into the conversation (SelectTools.hpp).
inline constexpr std::string_view kSelectTools = "select_tools";
// Hand a turn between a planning and an execution model (agent/PlanHandoff.hpp).
inline constexpr std::string_view kExitPlanMode = "exit_plan_mode";
inline constexpr std::string_view kEnterPlanMode = "enter_plan_mode";
// The name an exec script searches the withheld tools by, as Codex's
// `tool_search` (ExecTool.hpp).
inline constexpr std::string_view kToolSearch = "tool_search";

// Display titles of the tools the Agent serves itself. They are never
// registered in ToolManager, so its title lookup falls back to
// agent_tool_title(); their definitions use the same constants.
inline constexpr std::string_view kWriteTodosTitle = "Plan";
inline constexpr std::string_view kReadToolResultTitle = "Read Tool Result";
inline constexpr std::string_view kTaskTitle = "Subagent";
inline constexpr std::string_view kReviewTitle = "Review";
inline constexpr std::string_view kAdvisorTitle = "Advisor";
inline constexpr std::string_view kSleepTitle = "Sleep";
inline constexpr std::string_view kSelectToolsTitle = "Load Tools";
inline constexpr std::string_view kExitPlanModeTitle = "Hand Off Plan";
inline constexpr std::string_view kEnterPlanModeTitle = "Return to Planning";
inline constexpr std::string_view kWebRunTitle = "Web";

[[nodiscard]] constexpr std::string_view
agent_tool_title(std::string_view tool_name) noexcept {
    if (tool_name == kWriteTodos) return kWriteTodosTitle;
    if (tool_name == kReadToolResult) return kReadToolResultTitle;
    if (tool_name == kTask) return kTaskTitle;
    if (tool_name == kReview) return kReviewTitle;
    if (tool_name == kAdvisor) return kAdvisorTitle;
    if (tool_name == kSleep) return kSleepTitle;
    if (tool_name == kSelectTools) return kSelectToolsTitle;
    if (tool_name == kExitPlanMode) return kExitPlanModeTitle;
    if (tool_name == kEnterPlanMode) return kEnterPlanModeTitle;
    if (tool_name == kWebRun) return kWebRunTitle;
    return {};
}

inline constexpr std::array<std::string_view, 9> kExploreAllowedTools{
    kRead,
    kConversation,
    kFileSearch,
    kGrepSearch,
    kListDirectory,
    kGetCurrentTime,
    kWebSearch,
    kFetchUrl,
    kRunTerminalCommand,
};

[[nodiscard]] constexpr bool is_web_access_tool(std::string_view tool_name) noexcept {
    return tool_name == kWebSearch || tool_name == kFetchUrl || tool_name == kWebRun;
}

[[nodiscard]] constexpr bool is_read_tool(std::string_view tool_name) noexcept {
    return tool_name == kRead || tool_name == kReadFile;
}

/// Canonical builtin name for a call alias. This is the single source of truth
/// for the alias table: `policy::canonical_tool_name` normalizes case and
/// whitespace and then delegates here, and the permission gate calls it
/// directly so an aliased call is classified exactly like its canonical name.
[[nodiscard]] constexpr std::string_view
canonical_alias(std::string_view tool_name) noexcept {
    if (tool_name == "shell" || tool_name == "terminal" || tool_name == "run_shell")
        return kRunTerminalCommand;
    if (tool_name == kReadFile) return kRead;
    if (tool_name == "write")   return kWriteFile;
    if (tool_name == "patch")   return kApplyPatch;
    if (tool_name == "grep")    return kGrepSearch;
    if (tool_name == "search")  return kFileSearch;
    if (tool_name == "ls")      return kListDirectory;
    if (tool_name == "mkdir")   return kCreateDirectory;
    return tool_name;
}

[[nodiscard]] constexpr bool is_subagent_tool(std::string_view tool_name) noexcept {
    return tool_name == kTask || tool_name == kDelegateTask;
}

[[nodiscard]] constexpr bool is_replace_tool(std::string_view tool_name) noexcept {
    return tool_name == kReplace || tool_name == kReplaceInFile;
}

[[nodiscard]] constexpr bool is_terminal_tool(std::string_view tool_name) noexcept {
    return tool_name == kRunTerminalCommand;
}

[[nodiscard]] constexpr bool
is_verification_tool(std::string_view tool_name) noexcept {
  return tool_name == kRunVerification;
}

[[nodiscard]] constexpr bool is_file_modification_tool(std::string_view tool_name) noexcept {
    return tool_name == kWriteFile
        || tool_name == kApplyPatch
        || tool_name == kSearchReplace
        || is_replace_tool(tool_name)
        || tool_name == kDeleteFile
        || tool_name == kMoveFile
        || tool_name == kCreateDirectory;
}

[[nodiscard]] constexpr bool is_write_destructive_tool(std::string_view tool_name) noexcept {
  return tool_name == kApplyPatch || tool_name == kWriteFile ||
         tool_name == kSearchReplace || is_replace_tool(tool_name) ||
         tool_name == kDeleteFile || tool_name == kMoveFile ||
         tool_name == kMemory || is_verification_tool(tool_name);
}

[[nodiscard]] constexpr bool is_read_search_list_tool(std::string_view tool_name) noexcept {
    return is_read_tool(tool_name)
        || tool_name == kFileSearch
        || tool_name == kGrepSearch
        || tool_name == kListDirectory;
}

[[nodiscard]] constexpr bool is_path_visibility_constrained_tool(
    std::string_view tool_name) noexcept {
    return is_read_search_list_tool(tool_name)
        || is_file_modification_tool(tool_name)
        || tool_name == kOpenDocument;
}

} // namespace core::tools::names
