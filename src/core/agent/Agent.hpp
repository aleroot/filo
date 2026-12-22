#pragma once

#include "../changes/TurnChangeTracker.hpp"
#include "../context/ContextBuilder.hpp"
#include "../context/PromptFraming.hpp"
#include "../context/ContextWindowTracker.hpp"
#include "../context/SessionContext.hpp"
#include "SessionUpdate.hpp"
#include "../hooks/HookManager.hpp"
#include "../llm/Advisor.hpp"
#include "../llm/advisor/ConversationAdvisor.hpp"
#include "../llm/ProviderManager.hpp"
#include "../memory/MemoryPolicy.hpp"
#include "../permissions/ManagedPermissionPolicy.hpp"
#include "../power/SleepInhibitor.hpp"
#include "../power/WakeHold.hpp"
#include "../session/GoalManager.hpp"
#include "../session/RecurringPrompts.hpp"
#include "../session/SessionData.hpp"
#include "../session/ExecutionJournal.hpp"
#include "../session/SessionEfficiencyController.hpp"
#include "../session/TodoManager.hpp"
#include "../tools/ExecTool.hpp"
#include "../tools/AskUserQuestionTool.hpp"
#include "ScriptToolHost.hpp"
#include "../tools/ReadToolResultTool.hpp"
#include "../tools/TodoTool.hpp"
#include "../tools/ToolManager.hpp"
#include "../tools/ToolSelection.hpp"
#include "../verification/Verification.hpp"
#include "AgentMode.hpp"
#include "AutoTurnCoordinator.hpp"
#include "CompactionFiles.hpp"
#include "HistoryCompactionPlanner.hpp"
#include "HistoryCompactor.hpp"
#include "IdleSummary.hpp"
#include "PermissionGate.hpp"
#include "PlanHandoff.hpp"
#include "PromptCacheGuard.hpp"
#include "PromptCacheTracker.hpp"
#include "RequestFingerprint.hpp"
#include "SubagentEvents.hpp"
#include "SubagentOrchestrator.hpp"
#include "ToolApproval.hpp"
#include "ToolCallDeduplicator.hpp"
#include "ToolResultStore.hpp"
#include "TurnCacheKeeper.hpp"
#include "TurnRateLimitMark.hpp"

namespace core::budget {
class BudgetTracker;
}

namespace core::session {
class SessionStatsRegistry;
}

#include <filesystem>
#include <memory>
#include <unordered_map>
#include <vector>
#include <string>
#include <functional>
#include <mutex>
#include <atomic>
#include <optional>
#include <chrono>
#include <cstdint>

namespace core::config {
struct AppConfig;
}

namespace core::memory {
class MemorySystem;
}

namespace core::agent {

class Agent : public std::enable_shared_from_this<Agent> {
public:
    struct LoopLimits {
        static constexpr int kDefaultMaxStepsPerTurn = 0;
        static constexpr int kMinMaxStepsPerTurn = 0;
        static constexpr int kMaxMaxStepsPerTurn = 4096;

        int max_steps_per_turn = kDefaultMaxStepsPerTurn;
    };

    enum class StepBudgetEvent { Handoff, Exhausted };

    /// Who sends a message to the running turn (steer()).
    enum class SteeringSender {
        /// The user: taken only when the model's prompt describes messages
        /// that arrive mid-turn (PromptFraming::describes_mid_turn_messages).
        User,
        /// Filo, with a message that says itself what it is and where it
        /// comes from (a fork's report): taken by any running turn.
        Filo,
    };

    struct TurnCallbacks {
        std::function<void()> on_step_begin = {};
        /// Present a question without waiting for the user to answer.
        std::function<void(core::tools::QuestionRequest)> on_async_question = {};
        // A call is announced by on_tool_start before approval and scheduling;
        // on_tool_running follows once it actually executes. A call that
        // conflicts with a running sibling waits in between, and one that is
        // denied or skipped never runs.
        std::function<void(const core::llm::ToolCall&)> on_tool_start = {};
        std::function<void(const core::llm::ToolCall&)> on_tool_running = {};
        std::function<void(const core::llm::ToolCall&, const core::llm::Message&)> on_tool_finish =
            {};
        std::function<void(const SubagentEvent&)> on_subagent_event = {};
        // Raised once when a turn that changed files ends, just before the
        // done callback, with the same net changes stamped on the turn's last
        // assistant message in history.
        std::function<void(const core::changes::TurnChanges&)> on_turn_changes = {};
        // Live reasoning/thinking deltas, streamed separately from the assistant
        // answer body. Display-only: routing reasoning here keeps chain-of-thought
        // out of the visible response text while still allowing the UI to show it
        // in a disclosure. Upstream replay is governed independently by the
        // serializer (Message::reasoning_content / continuation_items).
        std::function<void(const std::string&)> on_reasoning = {};
        // Out-of-band status/log sink for lifecycle messages (e.g. auto-compaction
        // progress). Must NOT be the streaming assistant-message chunk callback:
        // routing status here keeps it out of the assistant response body and
        // avoids re-marking a finalized assistant message as pending.
        std::function<void(const std::string&)> on_status_log = {};
        // Raised when RetryController discards an in-progress generation and
        // restarts the request. The TUI retracts the live assistant card so
        // the retry does not concatenate with the aborted attempt.
        std::function<void()> on_attempt_reset = {};
        // Raised only when an OAuth refresh credential was definitively
        // rejected and interactive sign-in can recover the provider.
        std::function<void(const core::llm::AuthenticationRecoveryRequest&)>
            on_authentication_required = {};
        std::shared_ptr<core::llm::LLMProvider> provider_override = {};
        std::string provider_name_override{};
        std::string model_override{};
        std::string effort_override{};
        // Raises the turn to at least this effort, judged against the session
        // effort at each step and never lowering it (`ultrathink`). Ignored
        // when effort_override is set.
        std::string effort_floor{};
        std::optional<int> max_tokens_override{};
        // Optional per-turn cap for bounded workflows such as code review.
        // An unset value preserves the session's configured default; zero is
        // the existing explicit value for an unlimited turn.
        std::optional<int> max_steps_override{};
        std::optional<core::llm::ResponseFormat> response_format_override{};
        std::vector<std::string> allowed_tools{};
        /// Built-in tools the user switched off (/settings → Tools). The
        /// Agent fills it from its tool selection for a turn that names no
        /// allow-list: a workflow that names one (a review, memory upkeep)
        /// chose its tools itself.
        std::vector<std::string> withheld_tools{};
        std::string ledger_actor = "agent";
        bool allow_efficiency_rotation = true;
        bool allow_background_memory_review = true;
        /// Recheck memories in the background after the final reply. Only a
        /// host that stays alive and stops it on exit (the TUI, see
        /// core::agent::stop_memory_maintenance) turns it on.
        bool allow_background_memory_maintenance = false;
        /// Where a background memory check reports what it did. It may run
        /// after the turn ended, so the host must keep it callable until it
        /// stops maintenance on exit.
        std::function<void(const std::string&)> on_memory_maintenance = {};
        // Rotate only when current context usage reaches this fraction [0.0, 1.0].
        double min_context_utilization_for_rotation = 0.0;
        // Bounded workers reserve their last model step for a useful handoff.
        bool reserve_final_step = false;
        // What that last step is asked for; empty asks for a handoff summary.
        std::string final_step_instruction{};
        std::function<void(StepBudgetEvent)> on_step_budget_event = {};
        // Explicit capability switch; an empty allowlist still means unrestricted.
        bool allow_tool_calls = true;
        // Raised only for an accepted final answer, after completion hooks pass.
        std::function<void(const std::string&)> on_final_response = {};
        /// The advisor this turn should consult: a model ("opus") or a model on
        /// a named provider ("openai/gpt-6.2-sol"); empty = none. The agent
        /// lets the provider host it when the provider can, hosts it itself
        /// otherwise, and keeps the advisor a conversation started with.
        std::string advisor_override{};
        /// A provider-hosted advisor reported progress. The event is
        /// provider-neutral: it says what happened, not who happened to do it.
        /// An advisor Filo hosts is a tool call, reported like any other.
        std::function<void(const core::llm::AdvisorEvent&)> on_advisor_event = {};
        std::function<bool()> cancellation_requested = {};
    };

    /// Dependency-injection constructor. Execution roots that run concurrent
    /// sessions (the threads TUI) inject a shared SessionStatsRegistry so
    /// every thread's accounting stays isolated; when no registry is supplied
    /// the process-shared compatibility registry is used. A budget tracker can
    /// likewise be injected for testability (defaults to the process tracker).
    Agent(std::shared_ptr<core::llm::LLMProvider> provider,
          core::tools::ToolManager& skill_manager,
          core::context::SessionContext session_context,
          std::filesystem::path tool_result_root = ToolResultStore::default_root(),
          std::shared_ptr<core::power::SleepInhibitor> sleep_inhibitor = {},
          std::shared_ptr<core::session::SessionStatsRegistry> session_stats_registry = {},
          core::budget::BudgetTracker* budget_tracker = nullptr,
          std::shared_ptr<core::memory::MemorySystem> memory_system = {},
          std::shared_ptr<core::scm::WorkspaceLeaseRegistry>
              workspace_leases = {},
          // Parent turn's file-change tracker. A delegated worker records into
          // the tracker of the turn that spawned it and publishes nothing of
          // its own, so its edits land in that turn's summary. Agents that own
          // their turns leave this empty and track per turn.
          std::shared_ptr<core::changes::TurnChangeTracker> inherited_change_tracker = {});
    ~Agent();

    // -----------------------------------------------------------------------
    // Cancellation support — stop the current LLM response generation.
    // -----------------------------------------------------------------------

    /// Request cancellation of the current streaming response.
    void request_stop();

    /// Check if a stop has been requested.
    [[nodiscard]] bool is_stop_requested() const;

    /// Clear the stop flag (call before starting a new turn).
    void clear_stop_request();

    /// Interrupt the tool calls executing right now without stopping the turn.
    /// Each interrupted call sees its cancellation predicate turn true (a
    /// running shell command is killed), its result tells the model the user
    /// interrupted it, and the agentic loop then continues. Returns false and
    /// does nothing when no tool call is executing.
    bool interrupt_running_tools();

    /// True while at least one approved tool call is executing.
    [[nodiscard]] bool tools_running() const;

    /// True while the running turn only waits for work it handed off (a
    /// subagent, forks it waits for), so a front end can show it waiting
    /// rather than working. False between turns.
    [[nodiscard]] bool waiting_on_delegates() const;

    /// Check if the current/last turn ended with an error (provider, transport, or configuration failure). Reset when a new turn starts.
    [[nodiscard]] bool last_turn_failed() const;

    /// What the provider reported about rate limits during the current/last
    /// turn; nullopt when it reported nothing since the turn began (the turn
    /// failed before reaching it, or the provider was switched since). Read
    /// this, not get_provider()->get_last_rate_limit_info(), to tell why a
    /// turn failed: an older 429 must not explain a later, unrelated failure.
    [[nodiscard]] std::optional<core::llm::protocols::RateLimitInfo> last_turn_rate_limit() const;

    /// Names of the tools offered by the latest model request that offered
    /// any, in request order. Empty until a request offers tools.
    [[nodiscard]] std::vector<std::string> offered_tool_names() const;

    /// True from user-message admission until the turn's single completion
    /// callback wins. Session/history replacement must not run while this is
    /// true.
    [[nodiscard]] bool turn_in_progress() const noexcept;
    [[nodiscard]] std::string session_id() const;

    void set_mode(const std::string& mode);
    void set_session_id(std::string session_id);

    // Atomically extends the session workspace and refreshes prompt state that
    // describes or depends on its roots. Returns the number of paths
    // actually granted (existing files/directories not already in scope).
    // A running turn keeps the prompt it froze at its first step: its tools
    // reach the new paths from its next step, where a new directory also
    // reaches the model as a [Session Update] message (step_scope_unlocked).
    std::size_t grant_workspace_paths(
        const std::vector<std::filesystem::path>& paths);
    bool remove_workspace_directory(const std::filesystem::path& directory);
    // Atomically replaces the session's primary workspace root and refreshes
    // prompt state that describes or depends on it; a running turn learns of
    // it as for grant_workspace_paths. Unlike
    // grant_workspace_paths, this swaps the root rather than extending it;
    // callers that also need the OS process and any global workspace
    // defaults updated (e.g. the /workspace change command) must do so
    // themselves. Returns false when new_primary is not an existing
    // directory or is already the current primary.
    bool change_workspace_root(const std::filesystem::path& new_primary);
    [[nodiscard]] core::workspace::SessionWorkspace workspace_snapshot() const;
    void set_session_goal(std::optional<core::session::SessionGoal> goal);
    /// Supplies the live goal-graph context for the dynamic prompt suffix.
    /// Injected as a callable rather than a GoalEngine handle so the agent
    /// keeps no dependency on core::goal, and so ownership stays acyclic:
    /// the engine's hooks already hold a strong reference to this agent, so
    /// the callable must hold only a weak one.
    void set_goal_graph_context_fn(std::function<std::string()> fn);
    void restore_todos(std::vector<core::session::SessionTodoItem> todos);
    [[nodiscard]] std::vector<core::session::SessionTodoItem> get_todos() const;
    [[nodiscard]] std::expected<core::session::SessionTodoItem, std::string>
    add_todo(std::string_view text);
    [[nodiscard]] std::expected<core::session::SessionTodoItem, std::string>
    set_todo_status(std::string_view selector, core::session::TodoStatus status);
    [[nodiscard]] std::expected<core::session::SessionTodoItem, std::string>
    remove_todo(std::string_view selector);
    [[nodiscard]] std::size_t clear_completed_todos();
    void clear_todos();
    void set_memory_thread_policy(core::memory::MemoryThreadPolicy policy);
    [[nodiscard]] core::memory::MemoryThreadPolicy memory_thread_policy() const;
    /// What a saved session records about memory: this conversation's
    /// switches and the store this agent uses.
    [[nodiscard]] core::session::SessionMemory session_memory() const;
    /// Puts back a saved session's switches (a paused session stays paused).
    /// The store is never changed: it is this run's (see
    /// SessionStore::memory_store_mismatch_notice). Nothing happens for a
    /// session saved before memory was recorded.
    void restore_session_memory(const std::optional<core::session::SessionMemory>& saved);
    void run_memory_review_async(std::function<void(std::string)> status_callback = {});
    /// Rechecks a batch of this project's memories in the background (see
    /// core::agent::run_memory_maintenance). Without @p force it respects the
    /// maintenance setting and interval, and only a top-level conversation runs it.
    void run_memory_maintenance_async(bool force,
                                      std::function<void(std::string)> status_callback = {});
    [[nodiscard]] std::shared_ptr<core::memory::MemorySystem> memory_system() const;
    void refresh_system_prompt();

    /// What this conversation's prompt is built from: the frozen stable
    /// prompt (memory block included) and the session settings and task state
    /// it told the model. A fork that inherits the whole conversation in the
    /// same directory adopts it, so its first request starts with the bytes
    /// this conversation's prompt cache holds instead of a prompt rebuilt
    /// from a memory store that has changed since.
    struct PromptSeed {
        /// How the plan is written for the model; a fork on another model
        /// writes its own prompt.
        std::shared_ptr<const core::context::PromptFraming> framing;
        core::context::PromptPlan plan;
        std::string prefix;
        std::vector<std::string> memory_entry_ids;
        core::session::WorkflowHints workflows;
        SessionSettings settings;
        std::optional<SessionSettings> announced_settings;
        std::optional<std::string> task_state;
        std::string announced_task_state;
    };
    [[nodiscard]] PromptSeed prompt_seed();
    /// Takes @p seed as this conversation's prompt until something changes
    /// it (mode, model framing, workspace...). Call it after load_history,
    /// which rebuilds the prompt. A later change of the task state or the
    /// settings reaches the model as an update message, as it would have
    /// reached the parent.
    void adopt_prompt_seed(PromptSeed seed);
    [[nodiscard]] core::context::SessionContext session_context_snapshot() const;
    void update_session_context(std::function<void(core::context::SessionContext&)> modifier);

    // Set the permission profile (Interactive, Standard, Autonomous).
    void set_permission_profile(PermissionProfile profile) {
        std::lock_guard lock(history_mutex_);
        permission_profile_ = profile;
    }

    /// Hands @p message to the turn that is running; it joins the
    /// conversation before the turn's next model request, and a turn about to
    /// end takes another step to answer it. False, with nothing taken, when no
    /// turn runs, or when @p sender is the user and the model's prompt does
    /// not describe messages that arrive mid-turn: the caller then waits for
    /// the turn, as for any other model.
    [[nodiscard]] bool steer(core::llm::Message message,
                             SteeringSender sender = SteeringSender::User);

    void send_message(const std::string& user_message,
                      std::function<void(const std::string&)> text_callback,
                      std::function<void(const std::string&, const std::string&)> tool_callback,
                      std::function<void()> done_callback);

    void send_message(const std::string& user_message,
                      std::function<void(const std::string&)> text_callback,
                      std::function<void(const std::string&, const std::string&)> tool_callback,
                      std::function<void()> done_callback,
                      TurnCallbacks turn_callbacks);

    void send_message(core::llm::Message user_message,
                      std::function<void(const std::string&)> text_callback,
                      std::function<void(const std::string&, const std::string&)> tool_callback,
                      std::function<void()> done_callback);

    void send_message(core::llm::Message user_message,
                      std::function<void(const std::string&)> text_callback,
                      std::function<void(const std::string&, const std::string&)> tool_callback,
                      std::function<void()> done_callback,
                      TurnCallbacks turn_callbacks);

    void clear_history();
    void compact_history(std::string summary);
    void compact_history_async(
        std::function<void(const std::string&)> text_callback,
        std::function<void()> done_callback = {},
        HistoryCompactionReason reason = HistoryCompactionReason::Manual);
    /// Manual compaction whose continuation always runs, with whether the
    /// summary replaced the history. Callers that must proceed either way
    /// ("compact, then send") use this instead of compact_history_async,
    /// whose done callback fires only on success.
    void compact_history_then(
        std::function<void(const std::string&)> status_callback,
        std::function<void(bool compacted)> finished_callback);

    /// What compact_before_send() did.
    enum class SendCompaction {
        Compacted,
        NotCompacted,
        Stopped,
    };

    /// Compacts the conversation ahead of a prompt the caller is about to
    /// send, and waits for it. Stopped when request_stop() came while it ran
    /// (Esc, or a newer prompt queued behind this one): the prompt must not
    /// be sent then, and send_message() would clear that stop. A stop left
    /// over from an earlier turn does not count.
    [[nodiscard]] SendCompaction compact_before_send(
        std::function<void(const std::string&)> status_callback);

    /// Records in the execution journal the answer to a question asked when
    /// a prompt met an expired prompt cache (@p question names it, @p choice
    /// the answer, e.g. "compact_then_send") and how long it took, so what
    /// the choice cost can be audited later.
    void record_cold_cache_decision(const PromptCacheAssessment& assessment,
                                    std::string_view question,
                                    std::string_view choice,
                                    std::chrono::milliseconds decided_after);

    // -----------------------------------------------------------------------
    // Prompt cache — what the provider still holds of this conversation.
    // -----------------------------------------------------------------------

    /// The cache this conversation's next request would read: when it was
    /// last used and what the provider promises about it. Untracked when the
    /// next request goes to another provider or model than the last one.
    [[nodiscard]] PromptCacheState prompt_cache_state() const;

    /// What switching this conversation to @p provider_name / @p model would
    /// do to its prompt cache, for the model picker.
    [[nodiscard]] SwitchCacheEstimate switch_cache_estimate(std::string_view provider_name,
                                                            std::string_view model) const;

    /// Seeds the last exchange of a resumed session, whose requests an
    /// earlier process made with @p provider_name / @p model. Ignored unless
    /// this agent still talks to that provider and model: any other one
    /// starts from an empty cache, whatever the session's age.
    void restore_prompt_cache_activity(std::chrono::system_clock::time_point last_exchange_at,
                                       std::string_view provider_name,
                                       std::string_view model);

    struct PromptCacheRefresh {
        bool refreshed = false;
        core::llm::TokenUsage usage = {};
        std::string error = {};
    };

    /// Re-sends the last request on an isolated provider instance and stops
    /// it at the first output, which renews the provider's cache lifetime
    /// for the price of a cache read. Only possible when the provider's
    /// profile says a replay renews the cache (PromptCacheGuard::can_keep_warm).
    /// `still_wanted`, when set, is asked on the worker right before the
    /// request goes out; false sends nothing and reports an error.
    /// `done` runs on a worker thread.
    void refresh_prompt_cache_async(std::function<void(PromptCacheRefresh)> done,
                                    std::function<bool()> still_wanted = {});

    /// Writes a compaction summary as a continuation of the last request,
    /// so it re-reads the warm prompt cache, and keeps it aside without
    /// touching the history: use_idle_summary() applies it later, and any
    /// change to the conversation makes it stale. The request renews the
    /// cache the way a keep-warm replay does. Needs a replayable cache
    /// (PromptCacheGuard::can_keep_warm); `finished` runs once, on a worker
    /// thread unless nothing could start, with whether a summary is now kept.
    void summarize_idle_async(std::function<void(const std::string&)> status_callback,
                              std::function<void(bool kept)> finished_callback);
    /// True while a summary from summarize_idle_async still describes the
    /// conversation.
    [[nodiscard]] bool has_idle_summary() const;
    /// Replaces the history with the kept summary, as a compaction would,
    /// when it still describes the conversation; true when it did. The kept
    /// summary is gone afterwards either way.
    bool use_idle_summary();
    /// Drops the kept summary, if any.
    void drop_idle_summary();
    void undo_last();
    std::string last_user_message();
    [[nodiscard]] bool has_user_turn() const;
    [[nodiscard]] std::optional<core::llm::Message> last_user_turn() const;

    /// Marks the most recent turn that recorded file changes as reverted, so
    /// the transcript — and a resumed session — says its summary no longer
    /// describes the workspace. Returns false when there is nothing left to
    /// mark, which is also the answer for a turn already reverted.
    bool mark_latest_turn_changes_reverted();

    /// Keeps `annotations` as the review comments of the turn with `turn_id`,
    /// so a resumed session finds them with the changes they are about.
    /// Returns false when this conversation no longer has that turn.
    bool set_turn_annotations(std::string_view turn_id,
                              std::vector<core::review::Annotation> annotations);

    // -----------------------------------------------------------------------
    // Session persistence helpers.
    // -----------------------------------------------------------------------

    /// Execution roots opt into local durable history; tests/embedders can inject
    /// a temporary journal or leave it disabled. Attach only while idle.
    void set_execution_journal(std::shared_ptr<core::session::ExecutionJournal> journal,
                               std::string actor = "agent",
                               std::string parent_tool_call_id = {});
    [[nodiscard]] std::shared_ptr<core::session::ExecutionJournal> execution_journal() const;

    /// Return a snapshot of the conversation history (system message excluded).
    [[nodiscard]] std::vector<core::llm::Message> get_history() const;

    /// Append a message to conversation history without starting a model turn.
    /// False, with nothing appended, while a turn is active: the turn owns
    /// the history until it ends.
    bool append_history_message(core::llm::Message message);

    /// How load_history records the replacement in the execution journal.
    enum class HistoryLoad {
        /// The messages come from outside this agent (resume, rewind, handoff):
        /// journal a full snapshot so the journal can be read without the session.
        Resume,
        /// Set the conversation aside (pass no messages) for an independent
        /// request such as a review unit. The set-aside messages are already
        /// journaled, so only a marker is.
        Detach,
        /// Bring back the conversation a Detach set aside. The caller passes the
        /// same messages; they are already journaled, so only a marker is.
        Reattach,
    };

    /// Restore history from a saved session.  Regenerates the system prompt.
    void load_history(std::vector<core::llm::Message> messages,
                      const std::string& context_summary,
                      const std::string& mode,
                      HistoryLoad kind = HistoryLoad::Resume);

    [[nodiscard]] std::string get_mode() const;
    [[nodiscard]] std::string get_context_summary() const;
    [[nodiscard]] core::context::ContextWindowSnapshot context_window_snapshot() const;
    [[nodiscard]] std::string get_active_model_name() const;
    void set_effort_level(std::string effort);
    [[nodiscard]] std::string get_effort_level() const;

    /// The built-in tools this conversation offers from its next request
    /// on; the prompt then speaks only of those.
    void set_tool_selection(core::tools::ToolSelection selection);
    /// set_tool_selection() with the configured `builtin_tools`.
    void apply_tool_setting(const core::config::AppConfig& app_config);
    [[nodiscard]] core::tools::ToolSelection tool_selection() const;

    /// The advisor this conversation runs and who hosts it, once one has
    /// been declared. Empty before the first turn that asks for one.
    [[nodiscard]] std::optional<core::llm::AdvisorBinding> advisor_in_use() const;

    /// Execute one repository-owned verification recipe outside the normal
    /// conversation loop. Used by the goal engine so it shares AUTO's trusted
    /// receipt path instead of executing model-authored shell strings.
    [[nodiscard]] std::expected<core::verification::Receipt, std::string>
    run_verification_recipe(std::string_view recipe_id,
                            const std::filesystem::path& root = {});

    /// Execute a graph exploration node in an isolated read-only subagent.
    /// This bypasses the parent conversation loop, so a scheduler may safely
    /// run independent exploration nodes concurrently.
    [[nodiscard]] std::expected<std::string, std::string>
    run_read_only_goal_task(std::string_view description,
                            std::string_view prompt);

    /// Run a general (read_only false) or explore subagent whose workspace
    /// primary is `workspace`. Used by the issue queue so a fix lands in a
    /// worktree instead of the session checkout. A workspace that is already
    /// the primary is accepted.
    [[nodiscard]] std::expected<std::string, std::string>
    run_workspace_task(std::string_view description,
                       std::string_view prompt,
                       const std::filesystem::path& workspace,
                       bool read_only);

    /// Asks the session permission gate the same way a tool call would.
    /// True when the call may proceed. A headless session with no gate allows it.
    [[nodiscard]] bool confirm_tool_call(std::string_view tool_name,
                                         std::string_view arguments);

    // -----------------------------------------------------------------------
    // Permission gate — set by the TUI to approve/deny dangerous tool calls.
    // When null, all tool calls are executed without approval (headless mode).
    // -----------------------------------------------------------------------
    void set_permission_fn(std::function<bool(std::string_view, std::string_view)> fn) {
        std::lock_guard lock(history_mutex_);
        permission_fn_ = std::move(fn);
    }

    // Called by TUI when the loop breaker fires (agent stuck).
    void set_loop_break_fn(std::function<void(int)> fn) {
        std::lock_guard lock(history_mutex_);
        on_loop_break_ = std::move(fn);
    }

    void set_auto_compact_threshold(int threshold) {
        set_auto_compact_threshold(
            threshold,
            threshold == core::context::CompactionTriggerPolicy::kDefaultFixedTokenThreshold);
    }

    void set_auto_compact_threshold(int threshold,
                                    bool use_model_aware_default_threshold) {
        set_auto_compact_policy(core::context::CompactionTriggerPolicy{
            .configured_token_threshold = threshold,
            .use_model_aware_default_threshold = use_model_aware_default_threshold,
        });
    }

    void set_auto_compact_policy(core::context::CompactionTriggerPolicy policy) {
        std::lock_guard lock(history_mutex_);
        auto_compact_policy_ = policy;
        // Only the threshold changes: the history and its revision stay.
        context_window_snapshot_.auto_compact_tokens = auto_compact_tokens_unlocked();
    }

    /// Applies the `auto_compact_threshold` setting @p app_config holds.
    void apply_auto_compact_setting(const core::config::AppConfig& app_config);

    void set_loop_limits(LoopLimits limits) {
        std::lock_guard lock(history_mutex_);
        loop_limits_.max_steps_per_turn = sanitize_max_steps_per_turn(limits.max_steps_per_turn);
    }

    [[nodiscard]] LoopLimits get_loop_limits() const {
        std::lock_guard lock(history_mutex_);
        return loop_limits_;
    }

    // The active model name used for cost estimation.
    void set_active_model(std::string model) {
        std::lock_guard lock(history_mutex_);
        active_model_ = std::move(model);
        calibration_restore_pending_ = true;
        retarget_prompt_unlocked(active_model_);
        refresh_context_window_snapshot_unlocked();
    }

    void set_provider(std::shared_ptr<core::llm::LLMProvider> provider) {
        std::lock_guard lock(history_mutex_);
        provider_ = std::move(provider);
        calibration_restore_pending_ = true;
        refresh_context_window_snapshot_unlocked();
    }

    /// Active provider, for out-of-band one-shot completions that must NOT
    /// touch conversation history (goal planning, verification judging,
    /// reflection). Callers own the returned handle for the call's duration.
    [[nodiscard]] std::shared_ptr<core::llm::LLMProvider> get_provider() const {
        std::lock_guard lock(history_mutex_);
        return provider_;
    }

    /// Build a clean agent that shares this session's read-only execution
    /// substrate but owns its own conversation and provider turn. Review and
    /// exploration callers use this when independent requests can overlap;
    /// the provider must already be an isolated/forked instance.
    [[nodiscard]] std::shared_ptr<Agent> make_isolated_agent(
        std::shared_ptr<core::llm::LLMProvider> provider) const;

    void set_active_provider_name(std::string provider_name) {
        std::lock_guard lock(history_mutex_);
        active_provider_name_ = std::move(provider_name);
    }

    [[nodiscard]] std::string get_active_provider_name() const {
        std::lock_guard lock(history_mutex_);
        return active_provider_name_;
    }

    /// Name the delegated worker this agent runs as, so the provider can
    /// attribute the requests it sends (codex-rs `x-openai-subagent`). A
    /// conversation's own agent leaves it empty.
    void set_subagent_label(std::string label) {
        std::lock_guard lock(history_mutex_);
        subagent_label_ = std::move(label);
    }

    /// The conversation this agent runs as. Empty for the conversation the
    /// user talks to; a delegated worker owns its own conversation and never
    /// continues the one that spawned it.
    void set_conversation_scope(std::string scope) {
        std::lock_guard lock(history_mutex_);
        conversation_scope_ = std::move(scope);
    }

    /// The conversation this agent runs as, empty when it runs as the
    /// conversation the user talks to.
    [[nodiscard]] std::string conversation_scope() const {
        std::lock_guard lock(history_mutex_);
        return conversation_scope_;
    }

    /// The prompt-cache key this conversation's requests carry. Empty, the
    /// default, lets the provider key the cache by conversation; a fork whose
    /// prompt starts like its parent's sets the parent's key, so a provider
    /// that routes by key finds the prefix they share.
    void set_prompt_cache_key(std::string key) {
        std::lock_guard lock(history_mutex_);
        prompt_cache_key_ = std::move(key);
    }

    /// The thread that spawned this conversation, empty for the conversation
    /// the user started. The endpoint is told which thread owns a worker.
    void set_parent_thread_id(std::string thread_id) {
        std::lock_guard lock(history_mutex_);
        parent_thread_id_ = std::move(thread_id);
    }

    /// The first turn of the tree this conversation belongs to.
    [[nodiscard]] std::string root_turn_id() const {
        std::lock_guard lock(history_mutex_);
        return root_turn_id_;
    }

    /// The turn that spawned this conversation and the first turn of the tree
    /// it belongs to, empty for the conversation the user started. The
    /// endpoint is told which turn owns a worker.
    void set_turn_ancestry(std::string parent_turn_id, std::string root_turn_id) {
        std::lock_guard lock(history_mutex_);
        parent_turn_id_ = std::move(parent_turn_id);
        root_turn_id_ = std::move(root_turn_id);
    }

    void reload_subagent_profiles(const core::config::AppConfig& app_config);

    void set_efficiency_decision_fn(
        std::function<void(const core::session::SessionEfficiencyDecision&)> fn) {
        std::lock_guard lock(history_mutex_);
        efficiency_decision_fn_ = std::move(fn);
    }

private:
    // In-flight tool-recovery observation for one tool of the current turn.
    struct PendingValidationRecovery {
        core::tools::schema::ArgumentIssue issue;
        std::string failed_arguments;
        int step = 0;
        bool ambiguous = false;
    };
    struct PendingRuntimeRecovery {
        std::string failed_arguments;
        int step = 0;
        // Two same-step failures for one tool, or a same-step success, cannot
        // identify which call a later correction belongs to.
        bool ambiguous = false;
    };

    struct TurnState {
        int steps_taken = 0;
        int max_steps = LoopLimits::kDefaultMaxStepsPerTurn;
        int max_output_recovery_count = 0;
        // How many times this turn resumed an answer the transport cut.
        int transport_cut_recovery_count = 0;
        // How many times this turn continued after the provider left it open.
        int turn_continuation_count = 0;
        // How many times this turn asked again after a content filter.
        int content_filter_retry_count = 0;
        // How many times this turn went on from before a reply loop.
        int reply_loop_recovery_count = 0;
        // How many times this turn asked again after a reply with no answer
        // and no tool call.
        int empty_stop_retry_count = 0;
        // How many times this turn asked again after a reply that announced
        // its next action and then ended.
        int unexpected_stop_retry_count = 0;
        // How many times this turn compacted and sent again after the
        // provider refused the request as larger than its context window.
        int context_overflow_recovery_count = 0;
        std::string transport_turn_id;
        std::optional<core::context::PromptPlan> prompt_plan;
        ToolCallDeduplicator deduplicator;
        // Tool-recovery observations, keyed by tool name. Guarded by
        // recovery_mutex because outcomes are recorded from scheduler threads.
        std::unordered_map<std::string, PendingValidationRecovery>
            pending_validation_recoveries;
        std::unordered_map<std::string, PendingRuntimeRecovery>
            pending_runtime_recoveries;
        std::mutex recovery_mutex;
        bool final_response_after_repeat_stop_requested = false;
        // The final handoff called a tool and is asked once more, offered none.
        bool final_handoff_without_tools = false;
        // A failed optional memory write gets one correction attempt per turn.
        int memory_write_failure_rounds = 0;
        bool memory_disabled_for_turn = false;
        // Counts at most one memory recall per user turn; guarded by
        // history_mutex alongside the stable prompt projection.
        bool memory_recall_recorded = false;
        // IDs match the frozen prompt plan for this turn, even if memory is
        // refreshed while tool calls are in flight.
        std::vector<std::string> memory_entry_ids;
        std::string workflow_hint;
        // Destructive history replacement invalidates callbacks from every
        // older turn. Ordinary appends and in-turn compaction keep this stable.
        std::uint64_t conversation_generation = 0;
        // Freeze provider selection for a complete agentic turn. A live model
        // switch applies to the next user turn, not halfway through a
        // tool-use/result exchange.
        std::shared_ptr<core::llm::LLMProvider> provider;
        std::string provider_name;
        std::string model;
        // Set when the turn's model plans for a cheaper one; `model` follows it
        // at the start of every step.
        std::unique_ptr<PlanHandoff> plan_handoff;
        std::unique_ptr<AutoTurnState> auto_turn;
        core::hooks::CompletionGateState completion_hooks;
        // Net file changes made during this turn. Shared rather than owned so
        // a delegated worker can record into its parent's tracker; a worker
        // that borrows one never publishes it (see inherit_change_tracker).
        std::shared_ptr<core::changes::TurnChangeTracker> change_tracker;
        // The workspace version change_tracker follows (follow_step_workspace).
        std::uint64_t tracked_workspace_version = 0;
        // How many times this turn resumed a paused server-side advisor call.
        int advisor_resumes = 0;
        // The advisor this turn runs. A delegated worker inherits it and
        // resolves it again against its own model.
        std::optional<core::llm::AdvisorBinding> advisor = {};
        // Consultations of an advisor Filo hosts, this turn. Tool calls run
        // in parallel, so the count is atomic.
        std::atomic<int> advisor_consultations{0};
        // Why the turn runs without the advisor the session asked for.
        std::string advisor_refusal = {};
        // Keeps the computer awake while the turn works; owned by the turn's
        // completion, so it ends with the turn.
        std::weak_ptr<core::power::WakeHold> wake = {};
    };

    void step(std::function<void(const std::string&)> text_callback,
              std::function<void(const std::string&, const std::string&)> tool_callback,
              std::function<void()> done_callback,
              TurnCallbacks turn_callbacks,
              std::shared_ptr<TurnState> turn_state);
    /// Takes the next step of a turn that goes on, compacting the history
    /// first when it has grown past the threshold and the provider can
    /// compact mid-turn (codex-rs checks after every follow-up sampling).
    void take_next_step(std::function<void(const std::string&)> text_callback,
                        std::function<void(const std::string&, const std::string&)> tool_callback,
                        std::function<void()> done_callback,
                        TurnCallbacks turn_callbacks,
                        std::shared_ptr<TurnState> turn_state);
    /// A prompt waiting for its turn to open, once any pre-turn compaction ends.
    struct PendingPrompt {
        core::llm::Message message;
        core::llm::Message hook_message;
        std::string objective;
        bool boost_requested = false;
        core::context::SessionContext session_context;
        std::optional<core::context::ProjectFactsSnapshot> project_facts;
        std::string auto_repository_context;
        std::shared_ptr<TurnState> turn_state;
        TurnCallbacks turn_callbacks;
        std::function<void(const std::string&)> text_callback;
        std::function<void(const std::string&, const std::string&)> tool_callback;
        std::function<void()> finish_turn;
    };
    /// Appends the prompt to the conversation and takes the turn's first
    /// step. A turn @p stopped while compacting keeps its prompt, as any
    /// stopped turn does, but ends there.
    void open_turn(PendingPrompt prompt, bool stopped);
    /// Announces what changed since the last request: the repository, the
    /// session settings and the task state. Repeating it changes nothing.
    void append_context_updates_unlocked(
        std::optional<core::context::ProjectFactsSnapshot> project_facts);
    /// The conversation already holds a prompt of the user's.
    [[nodiscard]] bool continues_conversation_unlocked() const;
    /// When a compaction may start.
    enum class CompactionTrigger {
        /// Once the history has grown past the auto-compact threshold.
        WhenDue,
        /// Right away, whatever the threshold or auto-compact setting: the
        /// provider refused the request as larger than its context window.
        Now,
    };
    /// Compacts the history, then takes the turn's next step. When the
    /// compaction ends without compacting, @p not_compacted runs instead; an
    /// empty one steps anyway. Returns false, and does nothing, when no
    /// compaction starts.
    bool compact_then_step(CompactionTrigger trigger,
                           std::function<void(const std::string&)> text_callback,
                           std::function<void(const std::string&, const std::string&)> tool_callback,
                           std::function<void()> done_callback,
                           TurnCallbacks turn_callbacks,
                           std::shared_ptr<TurnState> turn_state,
                           std::function<void()> not_compacted = {});

    // True while the turn identified by `turn_state` still owns the current
    // conversation. Destructive history replacement bumps conversation_generation_
    // and makes every older turn stale.
    [[nodiscard]] bool is_turn_current(
        const std::shared_ptr<TurnState>& turn_state) const;

    // Stamps the turn's net file changes on its last assistant message and
    // returns them. Empty when the turn changed nothing or is no longer current.
    core::changes::TurnChanges publish_turn_changes(
        const std::shared_ptr<TurnState>& turn_state);

    // The tracker a turn records into: the inherited one when this agent is a
    // delegated worker, otherwise a fresh one rooted at the workspace.
    [[nodiscard]] std::shared_ptr<core::changes::TurnChangeTracker> make_change_tracker(
        const core::context::SessionContext& session_context) const;

    // What one step of a running turn works in: one snapshot of the session
    // context and the mode, taken together.
    struct StepScope {
        core::context::SessionContext session;
        AgentMode mode;
    };

    // The scope one step of a running turn works in, taken under the lock
    // that builds its request. The user may change the workspace or the mode
    // while the turn runs; this is where the turn catches up: the model is
    // told what changed (append_session_update_unlocked), in the same request
    // whose tools follow the new mode.
    [[nodiscard]] StepScope step_scope_unlocked();
    // Lets the turn's change tracker follow roots the step's workspace
    // gained. Outside the history lock: it may inventory the new roots.
    void follow_step_workspace(TurnState& turn_state,
                               const core::context::SessionContext& session);

    // Tool-recovery hooks. note_argument_validation_failure runs on the agent
    // thread while a batch is being gated; it recalls a proven lesson or
    // derives deterministic guidance. apply_tool_recovery_outcome runs on
    // scheduler threads once an executed call finished: failures record a
    // pending runtime observation (and surface proven runtime hints),
    // successes close the fail→success loop and persist any inferred lesson.
    [[nodiscard]] std::optional<std::string> note_argument_validation_failure(
        const std::string& tool_name,
        const core::tools::ToolDefinition& definition,
        const core::tools::schema::ArgumentIssue& issue,
        const std::string& failed_arguments,
        TurnState& turn_state);

    void apply_tool_recovery_outcome(const core::llm::ToolCall& call,
                                     const core::tools::ToolDefinition& definition,
                                     TurnState& turn_state,
                                     bool executed_ok,
                                     std::string& result);

    /// Everything an approved tool call needs to run, besides itself.
    struct ToolCallScope {
        core::context::SessionContext session_context;
        std::shared_ptr<core::llm::LLMProvider> provider;
        std::string provider_name;
        std::string model;
        std::string parent_mode;
        std::string effort;
        std::shared_ptr<const std::vector<core::llm::Message>> parent_history;
        std::string parent_summary;
        TurnState* turn_state = nullptr;
        const TurnCallbacks* turn_callbacks = nullptr;
        /// The request this step answered: its tools are all a script may call.
        std::shared_ptr<const core::llm::ChatRequest> request;
        std::function<void(const std::string&, const std::string&)> tool_trace;
        std::function<bool()> cancelled;
        /// Shows the user text in the turn's transcript.
        std::function<void(const std::string&)> show_user;
    };

    /// The argument contract of @p tool_name, wherever the tool is served.
    [[nodiscard]] std::optional<core::tools::ToolDefinition>
    resolve_tool_definition(const std::string& tool_name);
    /// `exec`, and `wait` when no real tool has that name: the harness a
    /// script model is shown instead of the tools its script calls.
    [[nodiscard]] bool is_script_harness_call(const std::string& tool_name) const;
    /// Runs one call that already cleared every gate.
    /// Runs @p call and notes the files it used when it succeeded.
    [[nodiscard]] std::string dispatch_tool(const core::llm::ToolCall& call,
                                            const ToolCallScope& scope);
    [[nodiscard]] std::string execute_tool_call(const core::llm::ToolCall& call,
                                                const ToolCallScope& scope);
    /// One consultation of the advisor Filo hosts for this turn: the
    /// conversation as it stands, briefed to the advisor's model.
    /// What a tool @p call made in @p scope runs with.
    [[nodiscard]] core::tools::ToolInvocationContext invocation_context(
        const core::llm::ToolCall& call, const ToolCallScope& scope) const;
    /// Codex's web.run (CodexWebRun.hpp), with the conversation tail it sends.
    [[nodiscard]] std::string run_web_run(const core::llm::ToolCall& call,
                                          const ToolCallScope& scope);
    [[nodiscard]] std::string consult_advisor(const core::llm::ToolCall& call,
                                              const ToolCallScope& scope);
    /// AUTO's observation of a finished call, direct or nested in a script,
    /// and the prompt refresh after a memory write. Reads the raw result.
    void note_tool_result(const core::llm::ToolCall& call,
                          const std::optional<core::tools::ToolDefinition>& definition,
                          const std::string& result,
                          TurnState& turn_state);
    /// The PostToolUse hooks of a finished call, given the result as the
    /// model will read it.
    void run_post_tool_hooks(const core::llm::ToolCall& call,
                             const core::llm::Message& message,
                             const core::context::SessionContext& session_context,
                             const std::shared_ptr<core::changes::TurnChangeTracker>& change_tracker);
    /// The PreToolUse hook, then the permission check: the gates a direct
    /// call and a call from an `exec` script both pass.
    [[nodiscard]] ToolApproval approve_tool_call(
        const core::llm::ToolCall& call,
        std::string_view permission_mode,
        const core::context::SessionContext& session_context,
        const std::shared_ptr<core::changes::TurnChangeTracker>& change_tracker,
        bool script_preapproved = false);
    /// Runs an `exec` script through a ScriptToolHost wired to the members
    /// above, so its nested calls take the same path as direct ones.
    [[nodiscard]] std::string run_tool_script(const core::llm::ToolCall& call,
                                              const ToolCallScope& scope);
    /// Resumes a yielded exec cell. `wait`'s arguments name the cell.
    [[nodiscard]] std::string resume_tool_script(const core::llm::ToolCall& call,
                                                 const ToolCallScope& scope);
    /// The result text of an exec or wait call; the images its script
    /// attached wait for the call's result message (take_script_media).
    [[nodiscard]] std::string keep_script_media(const core::llm::ToolCall& call,
                                                core::tools::ToolScriptOutcome outcome);
    [[nodiscard]] ScriptToolHost script_host(const core::llm::ToolCall& call,
                                             const ToolCallScope& scope);

    // Freeze provider selection (and the conversation generation) into the turn
    // state so a live model switch applies to the next user turn, not halfway
    // through a tool-use/result exchange. Caller must hold history_mutex_.
    /// Has the turn's provider load its live card for the turn's model, so
    /// the prompt framed at turn start reads it (LLMProvider::prepare_model_metadata).
    void prepare_turn_model_metadata(const TurnCallbacks& turn_callbacks);
    void capture_turn_provider_snapshot_unlocked(
        TurnState& turn_state, const TurnCallbacks& turn_callbacks);

    /// Resolves the advisor for this turn and keeps the conversation's
    /// declaration in step with it (ConversationAdvisor).
    void resolve_turn_advisor(
        TurnState& turn_state,
        const TurnCallbacks& turn_callbacks,
        std::span<const core::llm::Message> conversation);

    /// Records the conversation control items the provider asked for, and
    /// rides them on the message where the change happened. The provider
    /// owns the items' wire shape; this only remembers where they belong.
    /// Returns false when the conversation was replaced under the turn, which
    /// ends the turn.
    bool record_conversation_control_items(
        const std::shared_ptr<TurnState>& turn_state,
        core::llm::ChatRequest& request,
        const std::shared_ptr<core::llm::LLMProvider>& provider);

    /// Records how the tools @p request offers differ from the ones the
    /// conversation declared, on the last of its first @p history_size
    /// messages, in the history and in the request alike, when the provider
    /// keeps its prompt cache that way (PromptCacheProfile::
    /// tool_changes_in_conversation, core/llm/ToolDeclarations.hpp).
    /// Returns false when the conversation was replaced under the turn.
    bool record_tool_declarations(
        const std::shared_ptr<TurnState>& turn_state,
        core::llm::ChatRequest& request,
        std::size_t history_size,
        const std::shared_ptr<core::llm::LLMProvider>& provider);

    [[nodiscard]] AutoGraphOrchestrator::Hooks make_auto_graph_hooks(
        std::shared_ptr<core::llm::LLMProvider> provider,
        std::string provider_name,
        std::string model,
        core::context::SessionContext session_context,
        std::function<void(const SubagentEvent&)> on_subagent_event,
        bool boost, std::vector<std::string> allowed_tools, std::string effort);

    // Run `mutator` against the live history under history_mutex_, but only if
    // the turn's conversation generation is still current. Returns false (doing
    // nothing) when the conversation was replaced after the turn began — callers
    // must abort the turn in that case. Refreshes the context snapshot when
    // current. Used to make every in-turn history append generation-safe with a
    // single, uniform control-flow pattern.
    template <typename Mutator>
    bool apply_to_history_if_turn_current(
        const std::shared_ptr<TurnState>& turn_state,
        Mutator&& mutator) {
        std::lock_guard lock(history_mutex_);
        if (turn_state->conversation_generation != conversation_generation_) {
            return false;
        }
        const auto previous_size = history_.size();
        std::forward<Mutator>(mutator)(history_);
        for (auto i = previous_size; i < history_.size(); ++i)
            journal_message_unlocked(history_[i]);
        history_changed_unlocked();
        return true;
    }

    // status_log_callback receives out-of-band lifecycle status (compaction
    // progress). It must be distinct from the streaming assistant chunk
    // callback so status text never lands in the assistant response body.
    // @p incoming_tokens is a prompt about to join the history: it counts
    // toward the threshold but is not summarized.
    bool check_auto_compact(std::function<void(const std::string&)> status_log_callback,
                            std::function<void(bool)> finished_callback = {},
                            CompactionTrigger trigger = CompactionTrigger::WhenDue,
                            std::size_t incoming_tokens = 0);
    void run_memory_background_review(
        core::llm::protocols::RateLimitInfo rate_limit,
        std::function<void(const std::string&)> status_log_callback);

    /// @p parent_tool_call_id names the call an event belongs to; empty means
    /// this agent's own parent (the `task` call that spawned it, if any).
    void journal_unlocked(std::string_view event,
                          std::string_view payload,
                          std::string_view parent_tool_call_id = {}) const noexcept;
    /// A tool call or result, journaled under its own lock. A call made by an
    /// `exec` script names that script's call as its parent.
    void journal_tool_event(std::string_view event,
                            const core::llm::Message& message,
                            std::string_view parent_tool_call_id = {}) const noexcept;
    void journal_message_unlocked(const core::llm::Message& message) const noexcept;
    /// One compaction attempt: how it ended and what its summary cost.
    void journal_compaction_attempt(const HistoryCompactionReport& report) const noexcept;
    std::shared_ptr<core::session::ExecutionJournal> execution_journal_;
    std::string journal_actor_ = "agent";
    std::string journal_parent_tool_call_id_;
    std::string journal_request_context_;
    /// The tool list the last `request_context` record carried; a record
    /// whose tools are the same says so instead of repeating ~20 KB of schema.
    std::string journal_request_tools_;
    std::string journal_context_session_id_;
    /// What offered_tool_names() returns; guarded by history_mutex_.
    std::vector<std::string> offered_tool_names_;
    /// Raw tool output journaled as `tool_result`, by call, until its history
    /// message is journaled: when that message carries the same text, it
    /// refers to the result instead of writing the output a second time.
    mutable std::unordered_map<std::string, std::string> journal_tool_results_;
    /// Arguments of the tool calls in journaled assistant messages, by call:
    /// a `tool_start` with the same arguments refers to the message.
    mutable std::unordered_map<std::string, std::string> journal_tool_arguments_;
    /// The last journaled request, for the next one's `request_prefix` record.
    std::optional<RequestFingerprint> journal_request_fingerprint_;

    void ensure_system_prompt();
    void refresh_stable_prompt_state_unlocked();
    /// Write the stable prompt for @p model: rebuilt only when the model's
    /// guidance profile differs from the one the prompt was written for.
    void retarget_prompt_unlocked(std::string_view model);

    /// Rarely changing conversation state (the compaction summary): part of
    /// the prompt prefix every wire can cache.
    [[nodiscard]] std::string build_session_state_prompt() const;
    /// The summary block a request to @p provider and @p model carries.
    [[nodiscard]] std::string build_session_state_prompt(
        const std::shared_ptr<core::llm::LLMProvider>& provider, std::string_view model) const;
    /// Whether the history carries a provider checkpoint (native compaction)
    /// that @p provider and @p model read back in place of the summary.
    [[nodiscard]] bool native_checkpoint_replayed_unlocked(
        const std::shared_ptr<core::llm::LLMProvider>& provider, std::string_view model) const;
    /// Live task state (goal, DAG, todos), rendered for the prompt.
    [[nodiscard]] std::string build_task_state_prompt() const;
    /// The task state the conversation's prompt carries: the live state when
    /// its first request is built, then frozen until the conversation is
    /// replaced, compacted or rewound. The prompt is cached ahead of the whole
    /// conversation, so re-rendering it on every change would re-write the
    /// entire conversation to the provider's cache; later changes arrive as
    /// [Task State Update] messages instead.
    [[nodiscard]] const std::string& prompt_task_state_unlocked();
    void append_project_facts_update_unlocked(
        std::optional<core::context::ProjectFactsSnapshot> current);
    /// Tells the model, in a [Session Update] message, how the session
    /// settings differ from the ones it was last told about. Nothing before
    /// the conversation's first request: its system prompt tells it.
    void append_session_update_unlocked();
    /// Tells the model, in a [Task State Update] message, the task state that
    /// replaced the one it was last told about. Nothing before the
    /// conversation's first request: its system prompt tells it.
    void append_task_state_update_unlocked();
    [[nodiscard]] SessionSettings session_settings_unlocked() const;
    /// What the model was told about the repository and the session belongs
    /// to the conversation that told it; a replaced one is told afresh.
    void forget_announced_context_unlocked() noexcept;
    void refresh_stable_prompt_prefix_unlocked();
    void mark_stable_prompt_prefix_dirty() noexcept { stable_prompt_prefix_dirty_ = true; }
    void refresh_context_window_snapshot_unlocked() noexcept;
    /// The body of send_message once the turn is claimed. A turn that waited
    /// for a compaction and was stopped meanwhile finishes without running.
    void run_claimed_turn(core::llm::Message user_message,
                          std::function<void(const std::string&)> text_callback,
                          std::function<void(const std::string&, const std::string&)> tool_callback,
                          std::function<void()> done_callback,
                          TurnCallbacks turn_callbacks,
                          bool waited_for_compaction);
    /// Records that the conversation's messages changed: a summary written
    /// from the earlier messages is stale. Prompt, goal, model and provider
    /// changes leave the messages alone and must not call it.
    void history_changed_unlocked() noexcept;
    /// Steering messages that reached the conversation, journaled and kept.
    void append_steering_unlocked(std::vector<core::llm::Message> messages);
    /// Where auto-compaction starts for the snapshot's window; 0 when off.
    [[nodiscard]] int32_t auto_compact_tokens_unlocked() const noexcept;
    /// Records what a provider measured for the request @p measurement
    /// describes, on the last message that request carried as well.
    void record_prompt_measurement_unlocked(
        std::string target, const core::context::ContextMeasurement& measurement);
    /// The calibration for the current target, first restored from the
    /// measurement the history carries after a resume or a target change.
    [[nodiscard]] const core::context::ContextCalibration* context_calibration_unlocked() noexcept;
    void apply_compaction_unlocked(
        std::string summary,
        HistoryCompactionPlan plan,
        std::string active_skill_context,
        std::optional<core::llm::ContinuationItem> checkpoint = std::nullopt);
    /// Clears stale tool results (and, after a long idle, stale media) from
    /// the history before a request is built, so a long tool loop does not
    /// re-send every old output on every step. No-op below the triggers.
    void microcompact_history_unlocked(
        const std::function<void(const std::string&)>& status_log = {});
    /// The conversation as the active provider last read it plus what has
    /// answered it since, for a native compaction; null when the provider
    /// cannot compact natively or did not serve the last request.
    [[nodiscard]] std::shared_ptr<const core::llm::ChatRequest>
    native_compaction_request_unlocked() const;
    /// The keeper of the conversation's cache while its turn waits, made on
    /// first use (it holds the agent weakly, which a constructor cannot).
    [[nodiscard]] TurnCacheKeeper& turn_cache_keeper();
    /// A summary written as a continuation of the conversation's last
    /// request, so the provider reads the conversation from its warm cache:
    /// that request, and the final answer that followed it.
    struct CachedCompaction {
        std::shared_ptr<const core::llm::ChatRequest> request;
        std::vector<core::llm::Message> answer;
        /// Whether the provider still holds request's prefix.
        bool warm = false;
    };
    /// The last request, when this provider and model sent it.
    [[nodiscard]] std::optional<PromptCacheTracker::Replay> current_replay_unlocked() const;
    /// The cached continuation a compaction can take now, or nullopt when
    /// the last request is not this provider and model's, or more than its
    /// final answer followed it.
    [[nodiscard]] std::optional<CachedCompaction> cached_compaction_unlocked() const;
    /// The same for an automatic compaction, which also runs between a
    /// turn's steps: tool calls may follow the last request once each has its
    /// result. nullopt unless the cache is warm.
    [[nodiscard]] std::optional<CachedCompaction> cached_auto_compaction_unlocked() const;
    /// The cache the next request would read, without the turn count.
    [[nodiscard]] PromptCacheState prompt_cache_state_unlocked() const;
    void launch_compaction_transaction(
        HistoryCompactionPlan plan,
        std::uint64_t base_revision,
        std::string active_skill_context,
        std::shared_ptr<core::llm::LLMProvider> provider,
        std::string model,
        HistoryCompactionReason reason,
        std::function<void(const std::string&)> status_log_callback,
        std::function<void()> done_callback = {},
        std::function<void(bool compacted)> finished_callback = {},
        std::shared_ptr<const core::llm::ChatRequest> native_request = {},
        std::optional<CachedCompaction> cached = std::nullopt);
    void start_manual_compaction(
        std::function<void(const std::string&)> status_callback,
        std::function<void()> done_callback,
        std::function<void(bool compacted)> finished_callback,
        HistoryCompactionReason reason);

    void record_prompt_cache_exchange(PromptCacheTracker::Exchange exchange);

    // Returns true if the tool call was approved (or doesn't need permission).
    [[nodiscard]] bool check_permission(
        const std::string& tool_name,
        const std::string& args,
        const core::context::SessionContext* session_context = nullptr,
        const core::permissions::ManagedPermissionResult* evaluated = nullptr);
    [[nodiscard]] core::session::SessionEfficiencyDecision current_efficiency_decision_unlocked() const;
    void reset_efficiency_tracking_unlocked();
    void run_efficiency_rotation_if_needed(double min_context_utilization_for_rotation);

    [[nodiscard]] static int sanitize_max_steps_per_turn(int value) noexcept;

    std::shared_ptr<core::llm::LLMProvider> provider_;
    // Guarded by history_mutex_. The current turn keeps its provider even if
    // provider_ changes; cancellation must reach that same frozen instance.
    std::weak_ptr<core::llm::LLMProvider> turn_provider_;
    std::shared_ptr<core::power::SleepInhibitor> sleep_inhibitor_;
    core::tools::ToolManager& skill_manager_;
    core::context::SessionContext session_context_;
    /// Injected/shared session metrics registry; declared before the
    /// orchestrator so subagents can share it.
    std::shared_ptr<core::session::SessionStatsRegistry> session_stats_registry_;
    /// Explicit execution-root synchronization scope shared with subagents.
    std::shared_ptr<core::scm::WorkspaceLeaseRegistry> workspace_leases_;
    core::budget::BudgetTracker* budget_tracker_ = nullptr;
    SubagentOrchestrator orchestrator_;
    core::session::TodoManager todo_manager_;
    core::tools::TodoTool todo_tool_;
    ToolResultStore tool_result_store_;
    core::tools::ReadToolResultTool read_tool_result_tool_;
    // Running exec cells and what `store()` keeps between this conversation's scripts.
    core::tools::ToolScriptSession tool_scripts_;
    std::shared_ptr<core::memory::MemorySystem> memory_system_;
    // Parent's tracker when this agent runs as a delegated worker; null for an
    // agent that owns its turns. Fixed at construction: it is read from the
    // agent thread without a lock.
    const std::shared_ptr<core::changes::TurnChangeTracker> inherited_change_tracker_;
    std::vector<core::llm::Message> history_;
    mutable std::mutex history_mutex_;
    // The advisor this conversation declares in its requests, and who runs
    // it (core/llm/advisor/ConversationAdvisor.hpp).
    core::llm::advisor::ConversationAdvisor advisor_;
    std::uint64_t history_revision_ = 0;
    std::uint64_t conversation_generation_ = 0;
    bool compaction_in_progress_ = false;
    /// Turns claimed while a compaction ran; they start once it finishes.
    std::vector<std::function<void()>> after_compaction_;
    // Guarded by history_mutex_.
    IdleSummary idle_summary_;
    // Guarded by history_mutex_.
    PromptCacheTracker prompt_cache_;
    std::once_flag turn_cache_keeper_once_;
    std::shared_ptr<TurnCacheKeeper> turn_cache_keeper_;
    AgentMode current_mode_ = AgentMode::Build;
    AutoTurnCoordinator auto_turn_coordinator_;
    PermissionProfile permission_profile_ = PermissionProfile::Interactive;

    // Loop-breaker state
    static constexpr int kLoopBreakerThreshold = 3;
    int consecutive_failure_rounds_ = 0;
    core::context::CompactionTriggerPolicy auto_compact_policy_{
        .configured_token_threshold = 0,
        .use_model_aware_default_threshold = false,
    };
    LoopLimits loop_limits_{};

    // Callbacks set by the TUI
    std::mutex permission_check_mutex_;
    std::function<bool(std::string_view, std::string_view)> permission_fn_;
    /// The files this conversation's tool calls used, for compaction.
    RecentFiles recent_files_;
    // The running turn's wake hold, which a permission prompt sets aside.
    // Expired between turns. Its own mutex: the UI reads it every frame.
    mutable std::mutex turn_wake_mutex_;
    std::weak_ptr<core::power::WakeHold> turn_wake_;
    std::function<void(int)> on_loop_break_;

    // Model name for budget tracking
    std::string active_provider_name_;
    std::string active_model_;
    std::string effort_level_;
    /// The delegated worker this agent runs as, empty for a conversation's
    /// own agent. Travels on the request so the provider's wire can name it.
    std::string subagent_label_;
    /// The conversation this agent runs as, empty for the conversation the
    /// user talks to. A delegated worker owns its own conversation.
    std::string conversation_scope_;
    /// See set_prompt_cache_key.
    std::string prompt_cache_key_;
    /// The thread that spawned this conversation, empty for the conversation
    /// the user started.
    std::string parent_thread_id_;
    /// The turn that spawned this conversation, empty for the conversation
    /// the user started.
    std::string parent_turn_id_;
    /// The first turn of the tree this conversation belongs to. A delegated
    /// worker keeps the root of the tree it belongs to.
    std::string root_turn_id_;
    /// Whether this agent holds the user's conversation, whose prompt prefix
    /// is worth the longest cache retention; false for an isolated (review or
    /// exploration) agent. Delegated workers are recognised by their depth.
    bool holds_user_conversation_ = true;
    std::string context_summary_;
    std::optional<core::session::SessionGoal> session_goal_;
    std::function<std::string()> goal_graph_context_fn_;
    std::optional<core::context::ProjectFactsSnapshot> project_facts_snapshot_;
    /// The session settings the model was last told about: by the system
    /// prompt of the first request it saw, then by [Session Update]
    /// messages. Unset until that request, and again once the conversation is
    /// replaced, compacted or rewound, when the next frozen prompt tells it.
    std::optional<SessionSettings> announced_settings_;
    /// prompt_task_state_unlocked's frozen state; unset like announced_settings_.
    std::optional<std::string> prompt_task_state_;
    /// The task state the model was last told about, by the prompt or by the
    /// latest [Task State Update].
    std::string announced_task_state_;
    /// The session settings stable_prompt_plan_ describes.
    SessionSettings prompt_settings_;
    core::context::PromptPlan stable_prompt_plan_;
    std::string stable_prompt_prefix_;
    std::vector<std::string> stable_memory_entry_ids_;
    bool stable_prompt_prefix_dirty_ = true;
    /// Rebuild once at a turn boundary when a cold Insights scan finishes.
    bool awaiting_insights_ = false;
    core::session::WorkflowHints workflow_hints_;
    /// Guarded by history_mutex_.
    core::tools::ToolSelection tool_selection_;
    /// How the stable prompt is written for the current model and mode
    /// (context::prompt_framing_for).
    std::shared_ptr<const core::context::PromptFraming> prompt_framing_;
    /// Messages sent while a turn runs (steer()), whether a turn takes any,
    /// and whether it takes the user's too. Guarded by steering_mutex_.
    std::mutex steering_mutex_;
    std::vector<core::llm::Message> steering_;
    bool steering_open_ = false;
    bool user_steering_ = false;
    /// Images an exec or wait call's script attached, until the call's
    /// result message takes them. Guarded by script_media_mutex_.
    std::mutex script_media_mutex_;
    std::unordered_map<std::string, std::vector<core::llm::ContentPart>> script_media_;
    [[nodiscard]] std::vector<core::llm::ContentPart> take_script_media(const std::string& call_id);
    /// Drops images no result took: the conversation they belonged to is gone.
    void clear_script_media();
    /// Opens the running turn to Filo's messages, and to the user's when
    /// @p user_messages.
    void open_steering(bool user_messages);
    /// Closes the turn to every message.
    void close_steering();
    /// The steering messages not read yet.
    [[nodiscard]] std::vector<core::llm::Message> take_steering();
    /// Whether a steering message waits to be read.
    [[nodiscard]] bool steering_pending();
    /// True, keeping the turn open, when a message waits to be read; false,
    /// closing it, otherwise. Decided under one lock so a message is never
    /// accepted by a turn that has already decided to end.
    [[nodiscard]] bool steering_pending_or_close();
    core::context::ContextWindowSnapshot context_window_snapshot_;
    /// Prompt sizes each target (provider, endpoint, model) reported for this
    /// conversation; calibrates the context gauge and compaction per target,
    /// so a switch or a turn served elsewhere never borrows another
    /// tokenizer's numbers. Guarded by history_mutex_.
    core::context::ContextCalibration context_calibration_;
    /// The history or its target changed since the calibration was restored.
    bool calibration_restore_pending_ = true;
    core::session::SessionEfficiencyController efficiency_controller_;
    HistoryCompactor history_compactor_;
    std::function<void(const core::session::SessionEfficiencyDecision&)> efficiency_decision_fn_;

    // Cancellation support
    std::atomic<bool> stop_requested_{false};
    // One entry per executing tool call; interrupt_running_tools() flags them
    // all. Registration and flagging share the mutex, so a call is either
    // interrupted or started after the interrupt — never missed in between.
    struct RunningToolCall {
        std::atomic<bool> interrupted{false};
    };
    mutable std::mutex running_tools_mutex_;
    std::vector<std::shared_ptr<RunningToolCall>> running_tools_;
    std::atomic<bool> turn_in_progress_{false};
    // Turn outcome: set when a turn ends through an error path.
    std::atomic<bool> turn_failed_{false};
    // What the provider said about rate limits during the turn.
    TurnRateLimitMark turn_rate_limit_;
    std::atomic<std::uint64_t> next_transport_turn_id_{1};
};

} // namespace core::agent
