#pragma once

#include <string>
#include <string_view>
#include <vector>
#include <chrono>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include "../context/SteeringLoader.hpp"
#include "../llm/DisplaySection.hpp"
#include "../../core/config/ConfigManager.hpp"
#include "../../core/history/PromptHistoryStore.hpp"
#include "../../core/memory/MemoryPolicy.hpp"
#include "../../core/memory/MemoryStore.hpp"
#include "../../core/review/Types.hpp"
#include "../../core/session/SessionData.hpp"
#include "../../core/session/SessionStats.hpp"

namespace core::agent {
class Agent;
}

namespace core::commands {

struct CommandOperationResult {
    bool ok = false;
    std::string message = {};
};

/// Which file changes a comparer opens: the most recent turn that changed
/// files (/changes, Ctrl+X) or the whole conversation netted per file
/// (/changes all, Ctrl+Shift+X).
enum class ChangesScope { LatestTurn, Conversation };

struct ActiveTerminalInfo {
    std::string session_id;
    std::string command;
    std::string working_dir;
    std::string tool_call_id;
    std::chrono::seconds elapsed{0};
};

struct ToolRuleCallbacks {
    std::function<std::vector<std::string>()> list = {};
    std::function<CommandOperationResult(std::string_view)> add = {};
    std::function<CommandOperationResult(std::string_view)> remove = {};
    std::function<CommandOperationResult()> clear = {};

    [[nodiscard]] bool available() const noexcept {
        return static_cast<bool>(list)
            && static_cast<bool>(add)
            && static_cast<bool>(remove)
            && static_cast<bool>(clear);
    }
};

/**
 * @brief Context passed to every command execution containing the UI state.
 */
/// WorkModeRequest::until for "until the end time setting".
inline constexpr std::string_view kWorkUntilEndTime = "end";

/// What `/note work` asks of work mode.
struct WorkModeRequest {
    /// On, off, or (unset) the other way round.
    std::optional<bool> on = std::nullopt;
    /// Until a time ("07:30") or for a while ("6h"); kWorkUntilEndTime means
    /// until the end time setting. Empty: until work mode is turned off.
    std::string until = {};
};

struct CommandContext {
    std::string text = {};
    std::function<void()> clear_input_fn = {};
    std::function<void(const std::string&)> append_history_fn;
    /// Optional assistant output the transcript lays out in sections, each
    /// with optional collapsed details. The string is the complete plain form.
    std::function<void(const std::string&,
                       std::vector<core::llm::DisplaySection>)> append_assistant_sections_fn = {};
    std::shared_ptr<core::agent::Agent> agent = {};
    /// Session metrics registry injected by the execution root; /usage reads
    /// the current thread's stats from here (never from a global singleton).
    std::shared_ptr<core::session::SessionStatsRegistry> session_stats_registry = {};
    std::function<void()> clear_screen_fn = {};
    std::function<void()> quit_fn = {};
    std::function<std::string()> model_status_fn = {};
    std::function<std::string(std::string_view)> switch_model_fn = {};
    // Rebuild live providers after /auth changes credentials on disk.
    std::function<std::string()> refresh_providers_fn = {};
    std::function<std::string()> profile_status_fn = {};
    std::function<std::string(std::string_view)> switch_profile_fn = {};
    std::function<std::string()> effort_status_fn = {};
    std::function<std::string(std::string_view)> switch_effort_fn = {};
    /// The advisor this session runs, who hosts it, and the ones the active
    /// provider runs itself.
    std::function<std::string()> advisor_status_fn = {};
    std::function<std::string(std::string_view)> switch_advisor_fn = {};
    /// Fast mode: what the session asks for, whether the active model can run
    /// fast, and what the last response ran at.
    std::function<std::string()> fast_mode_status_fn = {};
    /// Sets fast mode: `on`, `off`, or empty to toggle it.
    std::function<CommandOperationResult(std::string_view)> switch_fast_mode_fn = {};
    std::function<std::string()> compression_status_fn = {};
    std::function<std::string(std::string_view)> switch_compression_fn = {};
    std::function<bool()> open_model_picker_fn = {};
    std::function<bool(std::string_view)> open_command_option_picker_fn = {};
    /// Browse the filesystem for a directory instead of demanding a typed path.
    /// @p action is the verb the chosen folder should be applied to
    /// ("add" | "change"). Returns false when no browser is available.
    std::function<bool(std::string_view)> open_directory_picker_fn = {};
    std::function<bool()> open_settings_picker_fn = {};
    /// Open the settings panel on one category ("effort", "ui"), named
    /// without regard to case. False when there is no such category.
    std::function<bool(std::string_view)> open_settings_category_fn = {};
    /// Browse runtimes currently loaded in this process.
    std::function<bool()> open_threads_picker_fn = {};
    /// Browse persisted conversation sessions (legacy /sessions behavior).
    std::function<bool()> open_sessions_picker_fn = {};
    /// Archive the current conversation and open a blank thread (Ctrl+N / /new).
    std::function<void()> start_new_thread_fn = {};
    std::function<bool()> open_prompts_picker_fn = {};
    std::function<void(std::string_view)> resume_session_fn = {};
    // Renames the current thread and its session (empty = automatic name).
    // Returns outcome message.
    std::function<CommandOperationResult(std::string_view)> rename_session_fn = {};
    /// `/rename` without a name: opens the interactive name editor. False
    /// when there is none, and the current name is printed instead.
    std::function<bool()> begin_rename_fn = {};
    // Current session name (for /rename display).
    std::function<std::string()> session_name_fn = {};
    /// Bookmarks the current conversation with a label (empty keeps the one
    /// it has). Returns the outcome message.
    std::function<CommandOperationResult(std::string_view)> bookmark_conversation_fn = {};
    /// Removes the current conversation's bookmark (its replies' stay).
    std::function<CommandOperationResult()> remove_conversation_bookmark_fn = {};
    /// Lists the current conversation's replies to bookmark one.
    std::function<bool()> open_reply_bookmarks_fn = {};
    /// Lists every bookmark (/bookmarks).
    std::function<bool()> open_bookmarks_panel_fn = {};
    std::function<void(std::vector<std::string>, std::function<void(std::optional<std::string>)>)> open_provider_picker_fn = {};
    std::function<void(std::function<void(std::optional<std::string>)>)> open_review_picker_fn = {};
    std::function<void(std::function<void()>)> dispatch_async_fn = {};
    std::function<std::string()> settings_status_fn = {};
    std::function<bool()> yolo_mode_enabled_fn = {};
    /// Returns the effective value. A command-line policy may force YOLO on
    /// even when an interactive caller requests off.
    std::function<bool(bool)> set_yolo_mode_enabled_fn = {};
    ToolRuleCallbacks tool_rules = {};
    std::function<CommandOperationResult()> fork_session_fn = {};
    std::function<bool()> open_rewind_picker_fn = {};
    std::function<void(std::function<void()>)> suspend_tui_fn = {};
    std::function<std::string()> latest_assistant_output_fn = {};
    std::function<std::optional<std::string>(std::string_view)> copy_to_clipboard_fn = {};
    std::shared_ptr<core::history::PromptHistoryStore> history_store_fn = {};
    std::function<void()> clear_history_fn = {};
    std::function<void(const std::string&)> send_user_message_fn = {};
    // Toggle and describe long-running /review activity in the TUI.
    std::function<void(bool, const std::string&)> set_review_activity_fn = {};
    /// Structured per-file review progress. Hosts that supply this render a
    /// live review card; hosts that do not (tests, prompter, daemon) still get
    /// the plain-text progress lines through append_history_fn.
    std::function<void(const core::review::Progress&)> review_progress_fn = {};
    std::function<void(const std::string&,
                       const std::string&,
                       const std::vector<std::string>&)> send_user_skill_message_fn = {};
    std::function<std::vector<core::session::SessionTodoItem>()> list_todos_fn = {};
    std::function<CommandOperationResult(std::string_view)> add_todo_fn = {};
    std::function<CommandOperationResult(std::string_view, bool)> set_todo_completed_fn = {};
    std::function<CommandOperationResult(std::string_view)> remove_todo_fn = {};
    std::function<CommandOperationResult()> clear_completed_todos_fn = {};
    std::function<std::optional<core::session::SessionGoal>()> current_goal_fn = {};
    std::function<CommandOperationResult(std::string_view)> set_goal_fn = {};
    std::function<CommandOperationResult(std::string_view, std::string_view)> set_goal_status_fn = {};
    std::function<CommandOperationResult()> clear_goal_fn = {};
    /// Session-scoped goal-graph engine (core::goal::GoalEngine), type-erased
    /// so the command layer keeps no compile-time dependency on the engine.
    /// Returns nullptr when the graph feature is unavailable.
    std::function<std::shared_ptr<void>()> goal_engine_fn = {};
    /// Persists the current goal-graph snapshot into the session file.
    std::function<void()> save_goal_graph_fn = {};
    std::function<core::memory::MemoryState()> memory_state_fn = {};
    std::function<std::string(const core::memory::MemorySettings&)> audit_insights_fn = {};
    std::function<CommandOperationResult(core::memory::MemorySettings)> set_memory_settings_fn = {};
    std::function<core::memory::MemoryThreadPolicy()> memory_thread_policy_fn = {};
    std::function<CommandOperationResult(core::memory::MemoryThreadPolicy)> set_memory_thread_policy_fn = {};
    std::function<CommandOperationResult()> run_memory_review_fn = {};
    std::function<CommandOperationResult()> run_memory_maintenance_fn = {};
    std::function<CommandOperationResult(std::string_view)> add_memory_fn = {};
    std::function<CommandOperationResult(std::string_view)> forget_memory_fn = {};
    std::function<CommandOperationResult()> clean_memory_fn = {};
    std::function<CommandOperationResult()> clear_memory_fn = {};
    std::function<CommandOperationResult(std::filesystem::path)> save_memory_markdown_fn = {};
    std::function<CommandOperationResult(std::filesystem::path)> load_memory_markdown_fn = {};
    std::function<std::vector<core::config::McpServerConfig>()> list_mcp_servers_fn = {};
    std::function<CommandOperationResult(const core::config::McpServerConfig&,
                                         core::config::SettingsScope)> add_mcp_server_fn = {};
    std::function<CommandOperationResult(std::string_view,
                                         core::config::SettingsScope)> remove_mcp_server_fn = {};
    std::function<CommandOperationResult(std::string_view)> login_mcp_server_fn = {};
    std::function<CommandOperationResult(std::string_view)> logout_mcp_server_fn = {};
    std::function<std::vector<ActiveTerminalInfo>()> list_active_terminals_fn = {};
    std::function<CommandOperationResult()> stop_active_terminal_fn = {};
    std::function<void(std::string)> direct_shell_command_fn = {};
    std::function<CommandOperationResult(std::optional<std::size_t>)> open_code_block_runner_fn = {};
    /// Opens file changes in the configured diff comparer (/changes, Ctrl+X;
    /// /changes all, Ctrl+Shift+X). The host owns the comparison: which turns,
    /// which backend, and what the user is told when there is nothing to show.
    std::function<CommandOperationResult(ChangesScope)> open_diff_comparer_fn = {};
    /// Shows a file in the document pane (/open). The argument is the path as
    /// typed, possibly with a line (`src/a.cpp:12`); empty reopens the pane.
    std::function<CommandOperationResult(std::string_view)> open_document_fn = {};
    /// Puts back the files the most recent turn changed (/revert). The host
    /// owns the revert: which turn, whether the workspace still matches it, and
    /// what the user is told. The conversation is left alone — /rewind and
    /// /undo own that, and a revert that also rewrote history would hide the
    /// turn whose work it just undid.
    std::function<CommandOperationResult()> revert_turn_files_fn = {};
    // Replaces the primary working directory: chdirs the process, updates
    // the process-wide default workspace, and rebases the active session's
    // roots. Implemented by the composition root because it coordinates OS
    // state and global defaults that the agent alone must not own; adding an
    // *additional* directory needs no such coordination and goes straight
    // through ctx.agent->grant_workspace_paths.
    std::function<CommandOperationResult(std::string_view)> change_workspace_root_fn = {};
    // Drops an added directory from the session and refreshes what the host
    // derived from the roots (steering files, @mention index).
    std::function<CommandOperationResult(std::string_view)> remove_workspace_directory_fn = {};
    std::function<core::context::SteeringPolicy()> steering_policy_fn = {};
    std::function<CommandOperationResult(core::context::SteeringPolicy)> set_steering_policy_fn = {};
    std::function<bool()> open_steering_picker_fn = {};
    /// Opens the notes panel (/note, Ctrl+Q). False when there is none.
    std::function<bool()> open_notes_panel_fn = {};
    /// Turns work mode on or off (see WorkModeRequest).
    std::function<CommandOperationResult(WorkModeRequest)> set_work_mode_fn = {};
};

struct CommandDescriptor {
    std::string name;
    std::vector<std::string> aliases = {};
    std::string description;
    bool accepts_arguments = false;
};

struct ActiveCommandToken {
    std::size_t replace_begin = 0;
    std::size_t replace_end = 0;
    std::string token;
};

struct CommandCompletion {
    std::string text;
    std::size_t cursor = 0;
};

/// Copies @p text to the system clipboard.
/// Returns std::nullopt on success, or an error message string on failure.
/// Supports macOS (pbcopy), Linux/Wayland (wl-copy), Linux/X11 (xclip/xsel),
/// and falls back to OSC 52 for remote/SSH sessions.
std::optional<std::string> copy_text_to_clipboard(std::string_view text);

std::optional<ActiveCommandToken> find_active_command(std::string_view input,
                                                      std::size_t cursor);

CommandCompletion apply_command_completion(std::string_view input,
                                           const ActiveCommandToken& active,
                                           std::string_view replacement);

/**
 * @brief Base class for executable CLI slash commands.
 */
class Command {
public:
    virtual ~Command() = default;
    virtual std::string get_name() const = 0;
    virtual std::vector<std::string> get_aliases() const { return {}; }
    virtual std::string get_description() const = 0;
    virtual bool accepts_arguments() const { return false; }
    virtual void execute(const CommandContext& ctx) = 0;
};

/**
 * @brief Registry and Executor for slash commands.
 */
class CommandExecutor {
public:
    CommandExecutor();
    
    void register_command(std::unique_ptr<Command> cmd);
    std::vector<CommandDescriptor> describe_commands() const;
    
    /**
     * @brief Parses and executes a command if the input string starts with a mapped trigger.
     * @return true if a command was successfully executed, false if it's normal text.
     */
    bool try_execute(const std::string& input, const CommandContext& ctx);

private:
    std::vector<std::unique_ptr<Command>> commands_;
};

} // namespace core::commands
