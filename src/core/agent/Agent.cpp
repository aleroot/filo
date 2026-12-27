#include "../tools/shell/ShellSessions.hpp"
#include "Agent.hpp"
#include "../llm/advisor/AdvisorHosts.hpp"
#include "../changes/TurnRecovery.hpp"
#include "AgentCapabilities.hpp"
#include "../budget/BudgetTracker.hpp"
#include "../changes/FileChangeJson.hpp"
#include "../config/ConfigManager.hpp"
#include "../context/ContextBuilder.hpp"
#include "../context/PromptFramingFactory.hpp"
#include "../context/ModelGuidance.hpp"
#include "../hooks/HookManager.hpp"
#include "../llm/ModelRegistry.hpp"
#include "../llm/TokenDensity.hpp"
#include "../llm/ToolCallAssembly.hpp"
#include "../llm/ToolDeclarations.hpp"
#include "../tools/SelectTools.hpp"
#include "../llm/ToolTranscript.hpp"
#include "../llm/OneShotCompletion.hpp"
#include "../llm/ReasoningEffortResolution.hpp"
#include "../llm/ReplyLoopGuard.hpp"
#include "StepBudget.hpp"
#include "UnfinishedReply.hpp"
#include "../logging/Logger.hpp"
#include "../memory/MemorySystem.hpp"
#include "../scm/EphemeralWorktree.hpp"
#include "../session/SessionId.hpp"
#include "../session/SessionStats.hpp"
#include "../session/SessionStore.hpp"
#include "../memory/MemoryRelevance.hpp"
#include "../permissions/ManagedPermissionPolicy.hpp"
#include "../tools/CodexWebRun.hpp"
#include "../tools/ToolNames.hpp"
#include "../tools/AsyncUserMessages.hpp"
#include "../tools/SleepTool.hpp"
#include "../tools/AdvisorTool.hpp"
#include "../tools/ReviewTool.hpp"
#include "../tools/ToolArgumentUtils.hpp"
#include "../tools/ToolPolicy.hpp"
#include "../tools/read/ReadTypes.hpp"
#include "../tools/ToolSchema.hpp"
#include "../utils/DeadlineScheduler.hpp"
#include "../utils/DetachedWorkTracker.hpp"
#include "MemoryMaintenance.hpp"
#include "../utils/JsonUtils.hpp"
#include "../utils/JsonWriter.hpp"
#include "../utils/StringUtils.hpp"
#include "../utils/Uuid.hpp"
#include "PermissionGate.hpp"
#include "RepositoryContextMessage.hpp"
#include "SemanticHistoryEditor.hpp"
#include "ScriptToolHost.hpp"
#include "ReplyStream.hpp"
#include "ToolBatchRunner.hpp"
#include "HookPayloads.hpp"
#include "CompactionSummary.hpp"
#include "CacheContinuation.hpp"
#include "CompactionCoordinator.hpp"
#include "ToolOutputHistory.hpp"
#include "HistoryMicrocompaction.hpp"
#include "ToolRecovery.hpp"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <format>
#include <future>
#include <iostream>
#include <iterator>
#include <mutex>
#include <ranges>
#include <thread>
#include <utility>

namespace core::agent {

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

namespace {

// The effort one turn runs at: an explicit override wins, else the session
// effort raised to the turn's floor.
[[nodiscard]] std::string turn_effort(const std::string& session_effort,
                                      const Agent::TurnCallbacks& callbacks) {
    if (!callbacks.effort_override.empty()) return callbacks.effort_override;
    if (!callbacks.effort_floor.empty()) {
        if (auto raised = core::llm::raised_effort(session_effort, callbacks.effort_floor)) {
            return std::move(*raised);
        }
    }
    return session_effort;
}

class TurnCompletionState final {
public:
    explicit TurnCompletionState(std::shared_ptr<core::power::WakeHold> wake) noexcept
        : wake_(std::move(wake)) {}

    [[nodiscard]] std::optional<std::shared_ptr<core::power::WakeHold>>
    claim_completion() noexcept {
        if (completed_.exchange(true, std::memory_order_acq_rel)) {
            return std::nullopt;
        }
        return std::move(wake_);
    }

private:
    std::atomic_bool completed_{false};
    std::shared_ptr<core::power::WakeHold> wake_;
};

[[nodiscard]] std::string_view compaction_reason_name(HistoryCompactionReason reason) {
    switch (reason) {
    case HistoryCompactionReason::Manual: return "manual";
    case HistoryCompactionReason::Idle: return "idle";
    case HistoryCompactionReason::Auto: break;
    }
    return "auto";
}

[[nodiscard]] std::string_view compaction_outcome_name(HistoryCompactionOutcome outcome) {
    switch (outcome) {
    case HistoryCompactionOutcome::Applied: return "applied";
    case HistoryCompactionOutcome::Stale: return "stale";
    case HistoryCompactionOutcome::Failed: break;
    }
    return "failed";
}

using core::tools::is_tool_error;

void sanitize_tool_arguments(core::llm::Message& message) {
    if (message.role != "assistant") return;
    for (auto& call : message.tool_calls) {
        if (!core::utils::json::is_object(call.function.arguments)) {
            call.function.arguments = "{}";
        }
    }
}

[[nodiscard]] double sanitize_context_utilization_threshold(double value) noexcept {
    if (!std::isfinite(value)) {
        return 0.0;
    }
    return std::clamp(value, 0.0, 1.0);
}

[[nodiscard]] HistoryCompactionPolicy compaction_policy(
    const std::shared_ptr<core::llm::LLMProvider>& provider,
    std::string_view model) noexcept {
    return HistoryCompactionPlanner::policy_for_context_window(
        core::context::ContextWindowTracker::resolve_max_context_tokens(
            provider,
            model));
}

} // namespace

bool Agent::TurnCallbacks::allows_tool(std::string_view tool_name) const {
    if (!allow_tool_calls) return false;
    // The persistent MCP interface has a different identity/lifecycle contract.
    // A shared registry must not expose it as a second internal delegation API.
    if (tool_name == core::tools::names::kDelegateTask) return false;
    // The advisor is the session's choice (/advisor), not a tool a profile or
    // the tool selection offers: like a provider-hosted advisor, it reaches
    // every turn that runs one, a delegated worker's included.
    if (tool_name == core::tools::names::kAdvisor) return true;
    // Codex's web.run stands in for web_search and is allowed where it is.
    if (tool_name == core::tools::names::kWebRun) tool_name = core::tools::names::kWebSearch;
    if (!withheld_tools.empty()
        && core::tools::policy::is_tool_allowed(tool_name, withheld_tools)) {
        return false;
    }
    if (allowed_tools.empty()) {
        return true;
    }
    return core::tools::policy::is_tool_allowed(tool_name, allowed_tools);
}

/// What the tool dispatcher reads of this conversation, each read under the
/// lock that guards it.
class Agent::ToolConversationView final : public ToolConversation {
public:
    explicit ToolConversationView(Agent& agent) noexcept : agent_(agent) {}

    [[nodiscard]] core::context::SessionContext session_context() const override {
        return agent_.session_context_snapshot();
    }
    [[nodiscard]] ConversationSnapshot snapshot() const override {
        std::lock_guard lock(agent_.conversation_mutex_);
        return {
            .history = std::make_shared<const std::vector<core::llm::Message>>(agent_.conversation_.messages()),
            .summary = agent_.conversation_.summary(),
        };
    }
    [[nodiscard]] std::string conversation_scope() const override {
        return agent_.conversation_scope();
    }
    [[nodiscard]] std::string prompt_cache_key() const override {
        return agent_.identity_.with_lock(
            [](const ConversationIdentity& id) { return id.prompt_cache_key; });
    }
    [[nodiscard]] std::string root_turn_id() const override { return agent_.root_turn_id(); }
    [[nodiscard]] std::optional<WebRunOffer> web_run_offer() const override {
        std::lock_guard lock(agent_.conversation_mutex_);
        const auto web = agent_.prompt_framing_ ? agent_.prompt_framing_->standalone_web_search()
                                                : std::nullopt;
        if (!web) return std::nullopt;
        return WebRunOffer{.model = agent_.active_model_, .literature_search = web->literature_search};
    }
    [[nodiscard]] std::string web_run_input() const override {
        std::lock_guard lock(agent_.conversation_mutex_);
        return core::tools::web_run_recent_input(agent_.conversation_.messages());
    }
    [[nodiscard]] bool sleep_interrupted() const override {
        return agent_.steering_pending() || agent_.is_stop_requested();
    }
    [[nodiscard]] std::shared_ptr<core::memory::MemorySystem> memory_system() const override {
        return agent_.memory_system_;
    }
    [[nodiscard]] std::shared_ptr<core::session::ExecutionJournal> execution_journal() const override {
        return agent_.execution_journal();
    }
    [[nodiscard]] std::string review(std::string_view arguments,
                                     const std::function<bool()>& cancelled) override {
        return core::tools::execute_review_tool(agent_, arguments, cancelled);
    }

private:
    Agent& agent_;
};

/// The conversation a compaction drafts from and applies to, each call under
/// the history lock.
class Agent::CompactionHostView final : public CompactionHost {
public:
    explicit CompactionHostView(Agent& agent) noexcept : agent_(agent) {}

    [[nodiscard]] CompactionDraft draft_manual() override {
        std::lock_guard lock(agent_.conversation_mutex_);
        auto draft = agent_.draft_compaction_unlocked();
        draft.cached = agent_.cached_compaction_unlocked();
        return draft;
    }

    [[nodiscard]] std::optional<CompactionDraft> draft_automatic(
        CompactionTrigger trigger, std::size_t incoming_tokens) override {
        std::lock_guard lock(agent_.conversation_mutex_);
        // A refused request cannot go out until the conversation is smaller,
        // whatever the trigger setting.
        const int threshold = trigger == CompactionTrigger::Now
            ? std::max(agent_.auto_compact_policy_.configured_token_threshold, 1)
            : agent_.auto_compact_policy_.configured_token_threshold;
        if (threshold <= 0) return std::nullopt;
        const auto* calibration = agent_.context_calibration_unlocked();
        const bool due = trigger == CompactionTrigger::Now
            || core::context::ContextWindowTracker::compaction_decision(
                   agent_.conversation_.messages(), agent_.provider_, agent_.active_model_,
                   agent_.auto_compact_policy_, calibration, incoming_tokens,
                   agent_.offered_tool_tokens_unlocked(agent_.active_model_))
                   .should_compact;
        if (!due) return std::nullopt;
        auto draft = agent_.draft_compaction_unlocked();
        // A refused request does not fit; its continuation would not either.
        if (trigger == CompactionTrigger::WhenDue) draft.cached = agent_.cached_auto_compaction_unlocked();
        return draft;
    }

    [[nodiscard]] std::optional<CompactionDraft> draft_ahead() override {
        std::lock_guard lock(agent_.conversation_mutex_);
        if (agent_.turn_in_progress_.load(std::memory_order_acquire)) return std::nullopt;
        auto replay = agent_.prompt_cache_.replay();
        if (!replay) return std::nullopt;
        auto answer = final_answer_after(agent_.conversation_.messages(), replay->history_size);
        if (!answer) return std::nullopt;
        auto draft = agent_.draft_compaction_unlocked();
        draft.provider = replay->provider;
        draft.model = replay->model;
        draft.cached = CachedCompaction{
            .request = replay->request, .answer = std::move(*answer), .warm = true};
        return draft;
    }

    [[nodiscard]] bool apply(CompactionDraft draft,
                             std::string summary,
                             std::optional<core::llm::ContinuationItem> checkpoint) override {
        std::shared_ptr<core::llm::LLMProvider> provider;
        {
            std::lock_guard lock(agent_.conversation_mutex_);
            if (agent_.conversation_.revision() != draft.revision) return false;
            agent_.apply_compaction_unlocked(std::move(summary), std::move(draft.plan),
                                             std::move(draft.active_skill_context),
                                             std::move(checkpoint));
            provider = agent_.provider_;
        }
        // Every provider discards transport continuation handles after a
        // history rewrite, outside the history lock so transport locks are
        // never taken under it.
        if (provider) provider->reset_conversation_state();
        return true;
    }

    [[nodiscard]] std::uint64_t revision() const override {
        std::lock_guard lock(agent_.conversation_mutex_);
        return agent_.conversation_.revision();
    }

    void cache_renewed(const std::shared_ptr<const core::llm::ChatRequest>& request,
                       std::chrono::system_clock::time_point started_at) override {
        std::lock_guard lock(agent_.conversation_mutex_);
        agent_.prompt_cache_.renewed(request, started_at);
    }

    void record(const HistoryCompactionReport& report) override {
        agent_.journal_compaction_attempt(report);
    }

private:
    Agent& agent_;
};

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

Agent::Agent(std::shared_ptr<core::llm::LLMProvider> provider,
             core::tools::ToolManager& skill_manager,
             core::context::SessionContext session_context,
             std::filesystem::path tool_result_root,
             std::shared_ptr<core::power::SleepInhibitor> sleep_inhibitor,
             std::shared_ptr<core::session::SessionStatsRegistry> session_stats_registry,
             core::budget::BudgetTracker* budget_tracker,
             std::shared_ptr<core::memory::MemorySystem> memory_system,
             std::shared_ptr<core::scm::WorkspaceLeaseRegistry>
                 workspace_leases,
             std::shared_ptr<core::changes::TurnChangeTracker> inherited_change_tracker)
    : provider_(std::move(provider))
    , sleep_inhibitor_(sleep_inhibitor
          ? std::move(sleep_inhibitor)
          : core::power::make_sleep_inhibitor())
    , skill_manager_(skill_manager)
    , session_context_(std::move(session_context))
    // Dependency injection: the execution root shares one registry across all
    // of its agents; the process-shared registry preserves legacy callers.
    , session_stats_registry_(session_stats_registry
          ? std::move(session_stats_registry)
          : core::session::SessionStatsRegistry::shared_instance())
    , workspace_leases_(workspace_leases
          ? std::move(workspace_leases)
          : std::make_shared<core::scm::WorkspaceLeaseRegistry>())
    , budget_tracker_(budget_tracker
          ? budget_tracker
          : &core::budget::BudgetTracker::get_instance())
    , orchestrator_(skill_manager_,
                    &core::config::ConfigManager::get_instance().get_config(),
                    session_stats_registry_,
                    workspace_leases_)
    , todo_manager_(&core::session::SessionStore::now_iso8601)
    , todo_tool_(todo_manager_)
    , tool_result_store_(std::move(tool_result_root))
    , read_tool_result_tool_(tool_result_store_)
    // Memory is optional: execution roots inject the MemorySystem they own.
    // Tests and embedders that omit it get a private inert system (null
    // recovery, default semantic store) — never a process-global instance.
    , memory_system_(memory_system
          ? std::move(memory_system)
          : std::make_shared<core::memory::MemorySystem>())
    , inherited_change_tracker_(std::move(inherited_change_tracker))
    , auto_turn_coordinator_(workspace_leases_)
    , permissions_(skill_manager_,
                   [this] {
                       std::lock_guard lock(turn_wake_mutex_);
                       return turn_wake_;
                   })
    , tool_conversation_(std::make_unique<ToolConversationView>(*this))
    , tool_dispatcher_(ToolDispatcher::Services{
                           .registry = skill_manager_,
                           .orchestrator = orchestrator_,
                           .todos = todo_tool_,
                           .stored_results = read_tool_result_tool_,
                           .permissions = permissions_,
                           .recent_files = recent_files_,
                           .session_stats = session_stats_registry_,
                           .budget_tracker = budget_tracker_,
                       },
                       *tool_conversation_)
    , compaction_host_(std::make_unique<CompactionHostView>(*this))
    , compaction_(*compaction_host_, [this] { return std::shared_ptr<void>(weak_from_this().lock()); }) {
    loop_limits_.max_steps_per_turn = sanitize_max_steps_per_turn(loop_limits_.max_steps_per_turn);
    ensure_system_prompt();
    refresh_context_window_snapshot_unlocked();
}

void Agent::set_execution_journal(
    std::shared_ptr<core::session::ExecutionJournal> journal,
    std::string actor, std::string parent_tool_call_id) {
    std::lock_guard lock(conversation_mutex_);
    if (turn_in_progress_.load(std::memory_order_acquire)) return;
    execution_journal_ = std::move(journal);
    journal_request_context_.clear();
    journal_request_tools_.clear();
    journal_context_session_id_.clear();
    journal_tool_results_.clear();
    journal_tool_arguments_.clear();
    journal_request_fingerprint_.reset();
    journal_actor_ = std::move(actor);
    journal_parent_tool_call_id_ = std::move(parent_tool_call_id);
}

std::shared_ptr<core::session::ExecutionJournal> Agent::execution_journal() const {
    std::lock_guard lock(conversation_mutex_);
    return execution_journal_;
}

void Agent::journal_unlocked(std::string_view event,
                             std::string_view payload,
                             std::string_view parent_tool_call_id) const noexcept {
    if (!execution_journal_) return;
    try {
        std::string error;
        if (!execution_journal_->append(session_context_.session_id, journal_actor_,
                parent_tool_call_id.empty() ? std::string_view(journal_parent_tool_call_id_)
                                            : parent_tool_call_id,
                event, payload, &error))
            core::logging::warn("Execution history could not be saved: {}", error);
    } catch (const std::exception& error) {
        core::logging::warn("Execution history could not be saved: {}", error.what());
    } catch (...) {
        core::logging::warn("Execution history could not be saved: unknown error");
    }
}

void Agent::journal_tool_event(std::string_view event,
                               const core::llm::Message& message,
                               std::string_view parent_tool_call_id) const noexcept {
    std::lock_guard lock(conversation_mutex_);
    if (!execution_journal_) return;
    try {
        // Only this agent's own calls reach history; an `exec` script's
        // nested calls (a parent id) are journaled here alone.
        if (parent_tool_call_id.empty() && event == "tool_start" && message.tool_calls.size() == 1) {
            const auto& call = message.tool_calls.front();
            const auto known = journal_tool_arguments_.find(call.id);
            if (known != journal_tool_arguments_.end()) {
                const bool same = known->second == call.function.arguments;
                journal_tool_arguments_.erase(known);
                if (same) {
                    auto stub = message;
                    stub.tool_calls.front().function.arguments.clear();
                    auto payload = core::session::ExecutionJournal::message_payload(stub);
                    core::session::ExecutionJournal::add_member(payload, R"("arguments_in":"message")");
                    journal_unlocked(event, payload);
                    return;
                }
            }
        }
        if (parent_tool_call_id.empty() && event == "tool_result" && !message.tool_call_id.empty())
            journal_tool_results_.insert_or_assign(message.tool_call_id, message.content);
        journal_unlocked(event, core::session::ExecutionJournal::message_payload(message),
                         parent_tool_call_id);
    } catch (...) {
        core::logging::warn("Execution history tool event could not be encoded.");
    }
}

void Agent::journal_message_unlocked(const core::llm::Message& message) const noexcept {
    if (!execution_journal_ || message.role == "system") return;
    try {
        for (const auto& call : message.tool_calls)
            journal_tool_arguments_.insert_or_assign(call.id, call.function.arguments);
        if (message.role == "tool") {
            const auto raw = journal_tool_results_.find(message.tool_call_id);
            if (raw != journal_tool_results_.end()) {
                const bool same = raw->second == message.content;
                journal_tool_results_.erase(raw);
                if (same) {
                    auto stub = message;
                    stub.content.clear();
                    auto payload = core::session::ExecutionJournal::message_payload(stub);
                    core::session::ExecutionJournal::add_member(payload, R"("content_in":"tool_result")");
                    journal_unlocked("message", payload);
                    return;
                }
            }
        }
        journal_unlocked("message", core::session::ExecutionJournal::message_payload(message));
    } catch (...) {
        core::logging::warn("Execution history message could not be encoded.");
    }
}

Agent::~Agent() = default;

std::shared_ptr<Agent> Agent::make_isolated_agent(
    std::shared_ptr<core::llm::LLMProvider> provider) const {
    if (!provider) {
        return {};
    }

    auto session_context = session_context_snapshot();
    std::string provider_name;
    std::string model;
    std::string mode;
    std::string prompt_cache_key;
    {
        std::lock_guard lock(conversation_mutex_);
        provider_name = active_provider_name_;
        model = active_model_;
        mode = std::string(to_string(current_mode_));
        prompt_cache_key = identity_.copy().cache_key_or(session_context.session_id);
    }

    const std::string id = core::session::SessionStore::generate_id();
    auto isolated = std::make_shared<Agent>(
        std::move(provider),
        skill_manager_,
        std::move(session_context),
        ToolResultStore::default_root(),
        sleep_inhibitor_,
        session_stats_registry_,
        budget_tracker_,
        memory_system_,
        workspace_leases_);
    isolated->set_execution_journal(execution_journal(), "isolated_" + id);
    // Isolated agents run side by side in one session, so each owns its
    // conversation: sharing the session's would let one continue a response
    // a sibling holds on another socket ("Invalid previous_response_id").
    // They keep the session's cache key: their prompts share a prefix.
    isolated->set_conversation_scope("isolated:" + id);
    isolated->set_prompt_cache_key(std::move(prompt_cache_key));
    isolated->set_active_provider_name(std::move(provider_name));
    isolated->set_active_model(std::move(model));
    isolated->set_mode(mode);
    isolated->holds_user_conversation_ = false;
    return isolated;
}

// ---------------------------------------------------------------------------
// Cancellation support
// ---------------------------------------------------------------------------

void Agent::request_stop() {
    stop_requested_.store(true, std::memory_order_release);
    std::shared_ptr<core::llm::LLMProvider> provider;
    {
        std::lock_guard lock(conversation_mutex_);
        provider = turn_provider_.lock();
        if (!provider) {
            provider = provider_;
        }
    }
    if (provider) {
        provider->cancel();
    }
    const auto context = session_context_snapshot();
    if (const auto shell = context.shell_session(); !shell.empty()) {
        skill_manager_.shell_sessions()->interrupt(shell);
    }
}

bool Agent::is_stop_requested() const {
    return stop_requested_.load(std::memory_order_acquire);
}

void Agent::clear_stop_request() {
    stop_requested_.store(false, std::memory_order_release);
}

bool Agent::interrupt_running_tools() {
    {
        std::lock_guard lock(running_tools_mutex_);
        if (running_tools_.empty()) {
            return false;
        }
        for (const auto& call : running_tools_) {
            call->interrupted.store(true, std::memory_order_release);
        }
    }
    // A shell command does not poll its predicate: kill it. Only when one is
    // actually running, so an idle session keeps its shell (cwd, env).
    const auto context = session_context_snapshot();
    if (const auto shell = context.shell_session(); !shell.empty()) {
        const auto shells = skill_manager_.shell_sessions();
        const auto commands = shells->active_commands();
        if (std::ranges::any_of(commands, [&](const auto& command) {
                return command.session_id == shell;
            })) {
            shells->interrupt(shell);
        }
    }
    return true;
}

bool Agent::tools_running() const {
    std::lock_guard lock(running_tools_mutex_);
    return !running_tools_.empty();
}

bool Agent::waiting_on_delegates() const {
    std::shared_ptr<core::power::WakeHold> wake;
    {
        std::lock_guard lock(turn_wake_mutex_);
        wake = turn_wake_.lock();
    }
    return wake && wake->waiting_on_delegates();
}

bool Agent::last_turn_failed() const {
    return turn_failed_.load(std::memory_order_acquire);
}

std::optional<core::llm::protocols::RateLimitInfo> Agent::last_turn_rate_limit() const {
    return turn_rate_limit_.heard(get_provider());
}

std::vector<std::string> Agent::offered_tool_names() const {
    std::lock_guard lock(conversation_mutex_);
    return offered_tool_names_;
}

bool Agent::turn_in_progress() const noexcept {
    return turn_in_progress_.load(std::memory_order_acquire);
}

std::string Agent::session_id() const {
    return session_context_snapshot().session_id;
}

std::expected<core::verification::Receipt, std::string>
Agent::run_verification_recipe(std::string_view recipe_id,
                               const std::filesystem::path &root) {
  std::shared_ptr<core::llm::LLMProvider> provider;
  std::string provider_name;
  std::string model_name;
  {
    std::lock_guard lock(conversation_mutex_);
    provider = provider_;
    provider_name = active_provider_name_;
    model_name = active_model_;
  }
  // An explicit root runs the same recipe inside an isolated copy of the
  // workspace (Boost baseline attribution). Rebinding the primary keeps every
  // path check and tool resolution scoped to that copy.
  auto context = session_context_snapshot();
  if (!root.empty() && !context.set_workspace_primary(root)) {
    return std::unexpected(
        "Could not scope verification to " + root.string());
  }
  return capabilities::execute_verification(
      skill_manager_,
      capabilities::VerificationRequest{
          .recipe_id = std::string(recipe_id),
          .session_context = std::move(context),
          .tool_call_id = std::format(
              "goal-verification-{}",
              next_transport_turn_id_.fetch_add(1, std::memory_order_relaxed)),
          .provider_name = std::move(provider_name),
          .model_name = std::move(model_name),
          .provider = std::move(provider),
          .permission_check =
              [this](const std::string &tool,
                     const std::string &arguments) {
                return check_permission(tool, arguments);
              },
      });
}

std::expected<std::string, std::string>
Agent::run_read_only_goal_task(std::string_view description,
                               std::string_view prompt) {
  return run_workspace_task(
      description, prompt, session_context_snapshot().workspace_view().primary(), true);
}

std::expected<std::string, std::string>
Agent::run_workspace_task(std::string_view description,
                          std::string_view prompt,
                          const std::filesystem::path& workspace,
                          bool read_only) {
  std::error_code directory_error;
  if (workspace.empty() || !std::filesystem::is_directory(workspace, directory_error)) {
    return std::unexpected("worker workspace is not a directory");
  }
  auto context = session_context_snapshot();
  if (!context.set_workspace_primary(workspace)) {
    std::error_code equivalent_error;
    if (!std::filesystem::equivalent(
            context.workspace_view().primary(), workspace, equivalent_error)
        || equivalent_error) {
      return std::unexpected("could not point the worker at its workspace");
    }
  }

  std::shared_ptr<core::llm::LLMProvider> provider;
  std::shared_ptr<core::memory::MemorySystem> memory_system;
  std::string provider_name;
  std::string model_name;
  std::string parent_mode;
  {
    std::lock_guard lock(conversation_mutex_);
    provider = provider_;
    memory_system = memory_system_;
    provider_name = active_provider_name_;
    model_name = active_model_;
    parent_mode = std::string(to_string(current_mode_));
  }
  return capabilities::execute_exploration(
      orchestrator_,
      capabilities::ExplorationRequest{
          .description = std::string(description),
          .prompt = std::string(prompt),
          .provider = std::move(provider),
          .provider_name = std::move(provider_name),
          .model_name = std::move(model_name),
          .parent_mode = std::move(parent_mode),
          .session_context = std::move(context),
          .tool_call_id = std::format(
              "goal-explore-{}",
              next_transport_turn_id_.fetch_add(1, std::memory_order_relaxed)),
          .permission_check =
              [this](const std::string &tool, const std::string &arguments) {
                return check_permission(tool, arguments);
              },
          .cancellation_requested = [this] { return is_stop_requested(); },
          .memory_system = std::move(memory_system),
          .execution_journal = execution_journal(),
          .read_only = read_only,
      });
}

bool Agent::confirm_tool_call(std::string_view tool_name, std::string_view arguments) {
  return check_permission(std::string(tool_name), std::string(arguments));
}

bool Agent::is_turn_current(const std::shared_ptr<TurnState>& turn_state) const {
    std::lock_guard lock(conversation_mutex_);
    return turn_state->conversation_generation == conversation_.generation();
}

namespace {

/// What a turn's change tracker may observe: what the session's tools may
/// reach.
[[nodiscard]] core::changes::TurnChangeTracker::ObservationFilter change_observation_filter(
    core::context::SessionContext session_context) {
    return [session_context = std::move(session_context)](
               const std::filesystem::path& path, bool canonical) {
        return !core::tools::detail::check_workspace_access(
            path, path.string(), session_context, nullptr, {}, canonical);
    };
}

} // namespace

std::shared_ptr<core::changes::TurnChangeTracker> Agent::make_change_tracker(
    const core::context::SessionContext& session_context) const {
    if (inherited_change_tracker_) {
        return inherited_change_tracker_;
    }
    auto tracker = std::make_shared<core::changes::TurnChangeTracker>(
        session_context.workspace_view().primary(), skill_manager_.mutation_observations());
    tracker->set_workspace_roots(session_context.workspace_view().ordered_roots());
    tracker->set_observation_filter(change_observation_filter(session_context));
    if (execution_journal_) {
        const auto root = core::changes::RecoveryStore::session_root(
            execution_journal_->path_for(session_context.session_id), session_context.session_id);
        if (!root.empty()) tracker->set_recovery(std::make_shared<core::changes::TurnRecovery>(
            core::changes::RecoveryStore::new_directory(root), session_context.workspace_view().primary()));
    }
    return tracker;
}

core::changes::TurnChanges Agent::publish_turn_changes(
    const std::shared_ptr<TurnState>& turn_state) {
    // A delegated worker records into its owner's tracker and stays quiet: the
    // owner publishes the whole turn's summary once, at its own turn end.
    if (!turn_state || !turn_state->change_tracker || inherited_change_tracker_) {
        return {};
    }
    // A detached hook may still have been writing when the last tool returned.
    bool recovery_incomplete = false;
    try {
        turn_state->change_tracker->settle();
        turn_state->change_tracker->finish_recovery();
    } catch (const std::exception& error) {
        recovery_incomplete = true;
        core::logging::warn("Could not finalize turn recovery: {}", error.what());
    }
    auto changes = turn_state->change_tracker->changes();
    changes.partial_enumeration |= recovery_incomplete;
    if (changes.empty()) {
        return {};
    }
    changes.id = core::utils::random_uuid_v4();

    std::lock_guard lock(conversation_mutex_);
    if (turn_state->conversation_generation != conversation_.generation()) {
        return {};
    }
    const bool carried = conversation_.annotate([&](Conversation::Messages& messages) {
        for (auto& message : messages | std::views::reverse) {
            if (message.role == "user" && !message.synthetic) {
                return false;  // The turn produced no assistant message to carry them.
            }
            if (message.role == "assistant") {
                message.turn_changes = changes;
                return true;
            }
        }
        return false;
    });
    if (!carried) return {};
    std::string event;
    core::changes::append_turn_changes_json(event, changes);
    journal_unlocked("turn_changes", event);
    return changes;
}

bool Agent::mark_latest_turn_changes_reverted() {
    std::lock_guard lock(conversation_mutex_);
    // The same walk `publish_turn_changes` made, backwards: the newest summary
    // is the one a revert just put back.
    const bool marked = conversation_.annotate([](Conversation::Messages& messages) {
        for (auto& message : messages | std::views::reverse) {
            if (message.turn_changes.empty()) continue;
            if (message.turn_changes.reverted) return false;
            message.turn_changes.reverted = true;
            return true;
        }
        return false;
    });
    if (marked) journal_unlocked("revert", "{}");
    return marked;
}

bool Agent::set_turn_annotations(std::string_view turn_id,
                                 std::vector<core::review::Annotation> annotations) {
    if (turn_id.empty()) return false;
    std::lock_guard lock(conversation_mutex_);
    const auto event = conversation_.annotate([&](Conversation::Messages& messages)
                                                  -> std::optional<std::string> {
        const auto annotated = std::ranges::find(messages, turn_id,
            [](const core::llm::Message& message) -> std::string_view { return message.turn_changes.id; });
        if (annotated == messages.end()) return std::nullopt;
        annotated->turn_changes.annotations = std::move(annotations);
        std::string json;
        core::changes::append_turn_changes_json(json, annotated->turn_changes);
        return json;
    });
    if (event) journal_unlocked("turn_changes", *event);
    return event.has_value();
}

void Agent::prepare_turn_model_metadata(const TurnCallbacks& turn_callbacks) {
    std::shared_ptr<core::llm::LLMProvider> provider;
    std::string model;
    {
        std::lock_guard lock(conversation_mutex_);
        provider = turn_callbacks.provider_override ? turn_callbacks.provider_override : provider_;
        model = turn_callbacks.model_override.empty() ? active_model_ : turn_callbacks.model_override;
    }
    // Outside the lock: it may wait for the endpoint's catalog, which the
    // turn's first request would wait for anyway.
    if (provider && !model.empty()) provider->prepare_model_metadata(model);
}

void Agent::capture_turn_provider_snapshot_unlocked(
    TurnState& turn_state, const TurnCallbacks& turn_callbacks) {
    turn_state.conversation_generation = conversation_.generation();
    turn_state.provider = turn_callbacks.provider_override
        ? turn_callbacks.provider_override
        : provider_;
    turn_provider_ = turn_state.provider;
    turn_state.provider_name = turn_callbacks.provider_name_override.empty()
        ? active_provider_name_
        : turn_callbacks.provider_name_override;
    turn_state.model = turn_callbacks.model_override.empty()
        ? active_model_
        : turn_callbacks.model_override;
    if (const auto card = turn_state.provider ? turn_state.provider->catalog_card(turn_state.model)
                                              : std::nullopt;
        card && !card->execution_model.empty()) {
        turn_state.plan_handoff =
            std::make_unique<PlanHandoff>(turn_state.model, card->execution_model);
    }
    retarget_prompt_unlocked(turn_state.model);
}

AutoGraphOrchestrator::Hooks Agent::make_auto_graph_hooks(
    std::shared_ptr<core::llm::LLMProvider> provider,
    std::string provider_name,
    std::string model,
    core::context::SessionContext session_context,
    std::function<void(const SubagentEvent&)> on_subagent_event,
    bool boost, std::vector<std::string> allowed_tools, std::string effort) {
  AutoGraphOrchestrator::Hooks hooks;
  hooks.cancellation_requested = [this] { return is_stop_requested(); };
  if (!provider) {
    return hooks;
  }

  const std::string boost_effort(BoostPipeline::reasoning_effort(effort));
  hooks.complete = [provider, model, boost, boost_effort, this](std::string_view prompt) {
    return core::llm::complete_once(
        provider, model, prompt,
        [this] { return is_stop_requested(); }, boost ? boost_effort : "");
  };
  if (!provider->capabilities().supports_tool_calls ||
      (!allowed_tools.empty() && !core::tools::policy::is_tool_allowed(
          SubagentOrchestrator::kTaskToolName, allowed_tools)) ||
      // A turn without an allow-list offers what the user selected.
      (allowed_tools.empty() && !tool_selection().offers(SubagentOrchestrator::kTaskToolName)))
    return hooks;
  auto memory_system = memory_system_;
  // Implementation workstreams inherit the user's selected mode; they are only
  // enabled when that mode permits writes at all, and when the workspace has
  // opted in (they cost two cold gate runs, which large compiled projects
  // should not pay by surprise).
  std::string worker_mode = get_mode();
  const bool writable_workers =
      boost && !is_read_only_mode(agent_mode_from_string(worker_mode)) &&
      BoostPipeline::candidates_enabled(
          session_context.workspace_view().primary());
  hooks.explore =
      [this, provider, provider_name, model, session_context, memory_system,
       on_subagent_event, boost, boost_effort, allowed_tools](
          const core::goal::Node &node,
          std::string_view retry_context) {
        std::string prompt =
            node.directive.empty() ? node.name : node.directive;
        prompt += retry_context;
        const auto evidence = capabilities::execute_exploration(
            orchestrator_,
            capabilities::ExplorationRequest{
                .description = node.name,
                .prompt = std::move(prompt),
                .provider = provider,
                .provider_name = provider_name,
                .model_name = model,
                .parent_mode = std::string(to_string(AgentMode::Research)),
                .session_context = session_context,
                .tool_call_id = std::format("auto-graph:{}", node.name),
                .permission_check =
                    [this, allowed_tools](const std::string &tool,
                           const std::string &arguments) {
                      return (allowed_tools.empty() || core::tools::policy::is_tool_allowed(tool, allowed_tools)) &&
                             check_permission(tool, arguments);
                    },
                .on_subagent_event = on_subagent_event,
                .cancellation_requested =
                    [this] { return is_stop_requested(); },
                .memory_system = memory_system,
                .execution_journal = execution_journal(),
                .effort = boost || node.name.starts_with("BOOST") ? boost_effort : "",
            });
        if (!evidence.has_value()) {
          return core::goal::WorkOutcome{
              .ok = false,
              .output = evidence.error(),
          };
        }
        return core::goal::WorkOutcome{
            .ok = true,
            .output = *evidence,
        };
      };

  // Phase 2 implementation workstreams. Each candidate gets its own throwaway
  // Git worktree and is a writer only *there*; the user's checkout keeps a
  // single writer. Without Git, or in a read-only mode, Boost simply runs with
  // investigations alone rather than degrading the isolation guarantee.
  if (writable_workers) {
    hooks.implement =
        [this, provider = std::move(provider),
         provider_name = std::move(provider_name), model = std::move(model),
         session_context = std::move(session_context),
         memory_system = std::move(memory_system),
         on_subagent_event = std::move(on_subagent_event), boost_effort,
         worker_mode = std::move(worker_mode),
         allowed_tools = std::move(allowed_tools)](
            const core::goal::Node &node,
            std::string_view label) -> std::optional<BoostCandidate> {
          if (is_stop_requested()) {
            return std::nullopt;
          }
          auto worktree = core::scm::EphemeralWorktree::create(
              session_context.workspace_view().primary(), label);
          if (!worktree.has_value()) {
            return std::nullopt;
          }
          auto isolated = session_context;
          if (!isolated.set_workspace_primary(worktree->root())) {
            return std::nullopt;
          }

          BoostCandidate candidate;
          candidate.name = node.name;
          const auto evidence = capabilities::execute_exploration(
              orchestrator_,
              capabilities::ExplorationRequest{
                  .description = node.name,
                  .prompt = node.directive,
                  .provider = provider,
                  .provider_name = provider_name,
                  .model_name = model,
                  .parent_mode = worker_mode,
                  .session_context = isolated,
                  .tool_call_id = std::format("boost-candidate:{}", node.name),
                  .permission_check =
                      [this, allowed_tools](const std::string &tool,
                                            const std::string &arguments) {
                        return (allowed_tools.empty() ||
                                core::tools::policy::is_tool_allowed(
                                    tool, allowed_tools)) &&
                               check_permission(tool, arguments);
                      },
                  .on_subagent_event = on_subagent_event,
                  .cancellation_requested =
                      [this] { return is_stop_requested(); },
                  .memory_system = memory_system,
                  .execution_journal = execution_journal(),
                  .effort = boost_effort,
                  .read_only = false,
              });
          candidate.ok = evidence.has_value();
          candidate.evidence =
              candidate.ok ? *evidence : "Worker failed: " + evidence.error();
          if (const auto patch = worktree->patch()) {
            candidate.patch = *patch;
          }

          // The harness re-runs the repository gate inside the candidate's own
          // worktree. A candidate is "verified" only on receipts Filo produced
          // itself: a worker asserting success in prose proves nothing.
          if (candidate.ok && !candidate.patch.empty() && !is_stop_requested()) {
            const core::verification::Catalog catalog;
            const auto discovered = catalog.discover(worktree->root());
            const auto gate = core::verification::Catalog::default_quality_gate(
                discovered.recipes);
            bool all_passed = !gate.empty();
            for (const auto &recipe_id : gate) {
              if (is_stop_requested()) {
                all_passed = false;
                break;
              }
              const auto receipt =
                  run_verification_recipe(recipe_id, worktree->root());
              if (!receipt.has_value()) {
                all_passed = false;
                candidate.evidence += std::format(
                    "\n[candidate check] {}: {}", recipe_id, receipt.error());
                continue;
              }
              all_passed = all_passed && receipt->passed();
              candidate.evidence += std::format(
                  "\n[candidate check] {} (exit {}): {}\n{}", receipt->recipe_id,
                  receipt->exit_code, receipt->command,
                  receipt->evidence.substr(0, 2048));
            }
            candidate.verified = all_passed;
          }
          return candidate;
        };
  }
  return hooks;
}

// ---------------------------------------------------------------------------
// Mode management
// ---------------------------------------------------------------------------

void Agent::set_mode(const std::string &mode) {
  const AgentMode parsed = agent_mode_from_string(mode);

  std::lock_guard lock(conversation_mutex_);
  if (current_mode_ != parsed) {
    current_mode_ = parsed;
    // The prompt states the mode whatever its framing, so it is rebuilt even
    // when the framing stays the same (retarget then leaves it alone).
    mark_stable_prompt_prefix_dirty();
    retarget_prompt_unlocked(active_model_);
    refresh_stable_prompt_state_unlocked();
  }
}

void Agent::set_session_id(std::string session_id) {
    std::lock_guard lock(conversation_mutex_);
    if (session_context_.session_id != session_id) {
        session_context_.session_id = std::move(session_id);
        mark_stable_prompt_prefix_dirty();
        // The new session cannot read the previous session's stored results.
        conversation_.edit([](Conversation::Messages& messages) {
            for (auto& message : messages) message.tool_preview = {};
        });
    }
}

std::size_t Agent::grant_workspace_paths(
    const std::vector<std::filesystem::path>& paths) {
    std::lock_guard lock(conversation_mutex_);
    const auto directories_before =
        session_context_.workspace_view().additional_directories();
    const auto added = session_context_.extend_workspace(paths);
    // Attached files widen path scope but never reach the system prompt, so
    // attaching one must not rebuild the stable prefix (a rebuild also
    // re-projects memory, whose recall order moves between turns).
    if (added > 0
        && session_context_.workspace_view().additional_directories()
            != directories_before) {
        refresh_stable_prompt_state_unlocked();
    }
    return added;
}

bool Agent::remove_workspace_directory(const std::filesystem::path& directory) {
    std::lock_guard lock(conversation_mutex_);
    if (!session_context_.remove_workspace_directory(directory)) {
        return false;
    }
    refresh_stable_prompt_state_unlocked();
    return true;
}

bool Agent::change_workspace_root(const std::filesystem::path& new_primary) {
    std::lock_guard lock(conversation_mutex_);
    const bool changed = session_context_.set_workspace_primary(new_primary);
    if (changed) {
        refresh_stable_prompt_state_unlocked();
    }
    return changed;
}

SessionSettings Agent::session_settings_unlocked() const {
    return SessionSettings{
        .workspace = core::context::workspace_scope(session_context_.workspace_view()),
        .mode = current_mode_,
    };
}

void Agent::append_session_update_unlocked() {
    if (!announced_settings_.has_value()) {
        return;
    }
    auto now = session_settings_unlocked();
    if (now == *announced_settings_) {
        return;
    }
    auto content = render_session_update(*announced_settings_, now);
    announced_settings_ = std::move(now);
    if (content.empty()) {
        return;
    }
    append_unlocked(core::llm::Message{
        .role = "user",
        .content = std::move(content),
        .synthetic = true,
    });
}

void Agent::forget_announced_context_unlocked() noexcept {
    project_facts_snapshot_.reset();
    announced_settings_.reset();
    prompt_task_state_.reset();
    announced_task_state_.clear();
}

Agent::StepScope Agent::step_scope_unlocked() {
    append_session_update_unlocked();
    return StepScope{.session = session_context_, .mode = current_mode_};
}

void Agent::follow_step_workspace(TurnState& turn_state,
                                  const core::context::SessionContext& session) {
    const auto version = session.workspace_view().version();
    if (version == turn_state.tracked_workspace_version) {
        return;
    }
    turn_state.tracked_workspace_version = version;
    if (turn_state.change_tracker) {
        turn_state.change_tracker->widen_scope(session.workspace_view().ordered_roots(),
                                               change_observation_filter(session));
    }
}

core::workspace::SessionWorkspace Agent::workspace_snapshot() const {
    return session_context_snapshot().workspace_view();
}

void Agent::set_session_goal(std::optional<core::session::SessionGoal> goal) {
    std::lock_guard lock(conversation_mutex_);
    session_goal_ = std::move(goal);
    ensure_system_prompt();
    refresh_context_window_snapshot_unlocked();
}

void Agent::set_goal_graph_context_fn(std::function<std::string()> fn) {
    std::lock_guard lock(conversation_mutex_);
    goal_graph_context_fn_ = std::move(fn);
    ensure_system_prompt();
    refresh_context_window_snapshot_unlocked();
}

void Agent::restore_todos(std::vector<core::session::SessionTodoItem> todos) {
    todo_manager_.restore(std::move(todos));
}

std::vector<core::session::SessionTodoItem> Agent::get_todos() const {
    return todo_manager_.current();
}

std::expected<core::session::SessionTodoItem, std::string>
Agent::add_todo(std::string_view text) {
    return todo_manager_.add(text);
}

std::expected<core::session::SessionTodoItem, std::string>
Agent::set_todo_status(std::string_view selector, core::session::TodoStatus status) {
    return todo_manager_.set_status(selector, status);
}

std::expected<core::session::SessionTodoItem, std::string>
Agent::remove_todo(std::string_view selector) {
    return todo_manager_.remove(selector);
}

std::size_t Agent::clear_completed_todos() {
    return todo_manager_.clear_completed();
}

void Agent::clear_todos() {
    todo_manager_.clear();
}

void Agent::set_memory_thread_policy(core::memory::MemoryThreadPolicy policy) {
    std::lock_guard lock(conversation_mutex_);
    session_context_.memory_policy = policy;
    refresh_stable_prompt_state_unlocked();
}

core::memory::MemoryThreadPolicy Agent::memory_thread_policy() const {
    std::lock_guard lock(conversation_mutex_);
    return session_context_.memory_policy;
}

core::session::SessionMemory Agent::session_memory() const {
    const auto& store = memory_system_->semantic();
    return {
        .policy = memory_thread_policy(),
        .store = store.is_off() ? std::string(core::session::kSessionMemoryOff)
                                : store.path().string(),
    };
}

void Agent::restore_session_memory(const std::optional<core::session::SessionMemory>& saved) {
    if (saved) set_memory_thread_policy(saved->policy);
}

std::shared_ptr<core::memory::MemorySystem> Agent::memory_system() const {
    return memory_system_;
}

void Agent::run_memory_review_async(std::function<void(std::string)> status_callback) {
    auto input = [&]() {
        std::lock_guard lock(conversation_mutex_);
        auto history = conversation_.messages();
        std::erase_if(history, [](const core::llm::Message& msg) {
            return msg.role == "system";
        });
        return core::memory::MemoryReviewInput{
            .history = std::move(history),
            .session_context = session_context_,
            .thread_policy = session_context_.memory_policy,
            .rate_limit = {},
        };
    }();
    if (provider_) {
        input.rate_limit = provider_->get_last_rate_limit_info();
    }
    // What the review stores comes from this conversation, so the cached
    // prompt prefix is left alone: rebuilding it would re-write the whole
    // conversation to the provider's cache at the next turn. The next
    // conversation picks the new memories up.
    memory_system_->background().review_async(
        std::move(input),
        [status_callback = std::move(status_callback)](
            core::memory::MemoryReviewResult result) {
            if (status_callback && !result.message.empty()) {
                status_callback(std::move(result.message));
            }
        });
}

void Agent::run_memory_maintenance_async(bool force,
                                         std::function<void(std::string)> status_callback) {
    if (!memory_system_) return;
    std::optional<MaintenanceRequest> request;
    {
        std::lock_guard lock(conversation_mutex_);
        // Workers and side conversations are not where a project is looked
        // after; the conversation the user is in is.
        if (!force && (session_context_.delegation_depth > 0 || journal_actor_ != "agent")) return;
        request.emplace(MaintenanceRequest{
            .tool_manager = skill_manager_,
            .session_context = session_context_,
            .memory_system = memory_system_,
            .conversation_provider = provider_,
            .conversation_provider_name = active_provider_name_,
            .conversation_model = active_model_,
            .force = force,
        });
    }
    if (!force) {
        // Cheap checks first, so an idle turn end does not start a thread:
        // one look per process every few minutes is enough to notice that
        // the interval has passed.
        std::string error;
        const auto settings = memory_system_->semantic().settings(&error);
        if (!error.empty() || !settings.enabled || !settings.maintenance) return;
        static std::atomic<std::int64_t> last_look{0};
        const auto now = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        auto previous = last_look.load();
        if (previous != 0 && now - previous < 600) return;
        if (!last_look.compare_exchange_strong(previous, now)) return;
    }
    // The lease is taken here, before the thread exists, so a host shutting
    // down either refuses it or waits for the thread and its report.
    auto lease = MaintenanceLease::acquire();
    if (!lease) return;
    std::thread(core::utils::DetachedWorkTracker::track(
        [request = std::move(*request), lease = std::move(*lease), force,
         status_callback = std::move(status_callback)]() mutable {
        const auto outcome = run_memory_maintenance(std::move(request));
        // A background run reports only what it did; an explicit one also why
        // it did nothing.
        if (status_callback && (outcome.ran || force)) status_callback(outcome.summary());
    })).detach();
}

void Agent::run_memory_background_review(
    core::llm::protocols::RateLimitInfo rate_limit,
    std::function<void(const std::string&)> status_log_callback) {
    auto input = [&]() {
        std::lock_guard lock(conversation_mutex_);
        auto history = conversation_.messages();
        std::erase_if(history, [](const core::llm::Message& msg) {
            return msg.role == "system";
        });
        return core::memory::MemoryReviewInput{
            .history = std::move(history),
            .session_context = session_context_,
            .thread_policy = session_context_.memory_policy,
            .rate_limit = {},
        };
    }();
    input.rate_limit = std::move(rate_limit);
    // Leaves the cached prompt prefix alone, like run_memory_review_async.
    memory_system_->background().review_async(
        std::move(input),
        [status_log_callback = std::move(status_log_callback)](
            core::memory::MemoryReviewResult result) {
            if (status_log_callback && !result.message.empty()) {
                status_log_callback("\n[" + result.message + "]\n");
            }
        });
}

void Agent::refresh_system_prompt() {
    std::lock_guard lock(conversation_mutex_);
    refresh_stable_prompt_state_unlocked();
}

Agent::PromptSeed Agent::prompt_seed() {
    std::lock_guard lock(conversation_mutex_);
    // The plan last built is the one the conversation's requests carry; a
    // rebuild here would re-rank the memory block and describe a prompt the
    // provider never saw. Only a conversation without one builds it.
    if (stable_prompt_prefix_.empty()) refresh_stable_prompt_prefix_unlocked();
    return PromptSeed{
        .framing = prompt_framing_,
        .plan = stable_prompt_plan_,
        .prefix = stable_prompt_prefix_,
        .memory_entry_ids = stable_memory_entry_ids_,
        .workflows = workflow_hints_,
        .settings = prompt_settings_,
        .announced_settings = announced_settings_,
        .task_state = prompt_task_state_,
        .announced_task_state = announced_task_state_,
    };
}

void Agent::adopt_prompt_seed(PromptSeed seed) {
    std::lock_guard lock(conversation_mutex_);
    prompt_framing_ = std::move(seed.framing);
    stable_prompt_plan_ = std::move(seed.plan);
    stable_prompt_prefix_ = std::move(seed.prefix);
    stable_memory_entry_ids_ = std::move(seed.memory_entry_ids);
    workflow_hints_ = std::move(seed.workflows);
    prompt_settings_ = std::move(seed.settings);
    announced_settings_ = std::move(seed.announced_settings);
    prompt_task_state_ = std::move(seed.task_state);
    announced_task_state_ = std::move(seed.announced_task_state);
    stable_prompt_prefix_dirty_ = false;
    awaiting_insights_ = false;
    ensure_system_prompt();
    refresh_context_window_snapshot_unlocked();
}

void Agent::refresh_stable_prompt_state_unlocked() {
    mark_stable_prompt_prefix_dirty();
    ensure_system_prompt();
    refresh_context_window_snapshot_unlocked();
}

bool Agent::steer(core::llm::Message message, SteeringSender sender) {
    std::shared_ptr<ReplyStream> stream;
    {
        std::lock_guard lock(steering_mutex_);
        if (!steering_open_ || (sender == SteeringSender::User && !user_steering_)) return false;
        message.role = "user";
        steering_.push_back(std::move(message));
        // The user is redirecting the model: what it is still writing may
        // already be moot. A report from Filo waits for the response to end.
        if (sender == SteeringSender::User) stream = active_stream_.lock();
    }
    if (stream) stream->end_response_early();
    return true;
}

void Agent::open_steering(bool user_messages) {
    std::lock_guard lock(steering_mutex_);
    steering_open_ = true;
    user_steering_ = user_messages;
}

void Agent::close_steering() {
    std::lock_guard lock(steering_mutex_);
    steering_open_ = false;
    user_steering_ = false;
}

std::vector<core::llm::Message> Agent::take_steering() {
    std::lock_guard lock(steering_mutex_);
    return std::exchange(steering_, {});
}

bool Agent::steering_pending() {
    std::lock_guard lock(steering_mutex_);
    return !steering_.empty();
}

bool Agent::steering_pending_or_close() {
    std::lock_guard lock(steering_mutex_);
    if (!steering_.empty()) return true;
    steering_open_ = false;
    user_steering_ = false;
    return false;
}

void Agent::retarget_prompt_unlocked(std::string_view model) {
    const auto card = provider_ ? provider_->catalog_card(model) : std::nullopt;
    auto framing = core::context::prompt_framing_for(
        model, to_string(current_mode_), card ? &*card : nullptr);
    if (prompt_framing_ && prompt_framing_->same_as(*framing)) return;
    prompt_framing_ = std::move(framing);
    refresh_stable_prompt_state_unlocked();
}

core::context::SessionContext Agent::session_context_snapshot() const {
    std::lock_guard lock(conversation_mutex_);
    return session_context_;
}

void Agent::apply_auto_compact_setting(const core::config::AppConfig& app_config) {
    set_auto_compact_policy(core::context::CompactionTriggerPolicy::from_setting(
        app_config.auto_compact_threshold,
        app_config.auto_compact_threshold_explicit,
        app_config.auto_compact_percent));
}

void Agent::reload_subagent_profiles(const core::config::AppConfig& app_config) {
    std::lock_guard lock(conversation_mutex_);
    orchestrator_.reload_profiles(app_config);
}

int Agent::sanitize_max_steps_per_turn(int value) noexcept {
    return std::clamp(
        value,
        LoopLimits::kMinMaxStepsPerTurn,
        LoopLimits::kMaxMaxStepsPerTurn);
}

std::string Agent::build_session_state_prompt() const {
    return build_session_state_prompt(provider_, active_model_);
}

std::string Agent::build_session_state_prompt(
    const std::shared_ptr<core::llm::LLMProvider>& provider, std::string_view model) const {
    // Rarely changing: the summary is frozen at compaction, and compaction
    // rewrites the history anyway, so it can ride the cached prompt prefix.
    if (conversation_.summary().empty()) return {};
    if (native_checkpoint_replayed_unlocked(provider, model)) {
        const std::string companion = checkpoint_companion_sections(conversation_.summary());
        if (companion.empty()) return {};
        return "\n\nPreserved from earlier conversation context:\n" + companion;
    }
    return "\n\nSummary of earlier conversation context:\n" + conversation_.summary();
}

bool Agent::native_checkpoint_replayed_unlocked(
    const std::shared_ptr<core::llm::LLMProvider>& provider, std::string_view model) const {
    if (!provider) return false;
    for (const auto& message : conversation_.messages()) {
        for (const auto& item : message.continuation_items) {
            if (item.kind == core::llm::kCheckpointContinuationKind) {
                return provider->replays(item, model);
            }
        }
    }
    return false;
}

std::string Agent::build_task_state_prompt() const {
    std::string block = core::session::GoalManager::prompt_context(session_goal_);
    // The graph engine renders its own (empty when no goal is active) block,
    // so a plain session goal and a running DAG compose without duplication.
    if (goal_graph_context_fn_) {
        block += goal_graph_context_fn_();
    }
    block += todo_manager_.prompt_context();
    return block;
}

const std::string& Agent::prompt_task_state_unlocked() {
    if (!prompt_task_state_.has_value()) {
        prompt_task_state_ = build_task_state_prompt();
        announced_task_state_ = *prompt_task_state_;
    }
    return *prompt_task_state_;
}

void Agent::append_task_state_update_unlocked() {
    if (!prompt_task_state_.has_value()) {
        return;
    }
    auto now = build_task_state_prompt();
    if (now == announced_task_state_) {
        return;
    }
    const auto state = core::utils::str::trim_ascii_view(now);
    std::string content(kTaskStateUpdateHeader);
    content +=
        "The session's goal or task plan changed. This is information, not a new "
        "instruction. It supersedes the task state in the system prompt and in "
        "earlier updates.\n";
    content += state.empty() ? std::string_view("No goal or task plan is active.") : state;
    announced_task_state_ = std::move(now);
    append_unlocked(core::llm::Message{
        .role = "user",
        .content = std::move(content),
        .synthetic = true,
    });
}

void Agent::append_project_facts_update_unlocked(
    std::optional<core::context::ProjectFactsSnapshot> current) {
    if (!current.has_value()) {
        return;
    }

    std::string content;
    if (!project_facts_snapshot_.has_value()) {
        content = core::context::render_project_facts(*current);
        if (!content.empty()) {
            content.insert(
                0,
                "Repository snapshot captured at the start of this turn. Later "
                "[Project Context Update] messages supersede only the sections they include.");
        }
    } else {
        content = core::context::render_project_facts_update(
            *project_facts_snapshot_, *current);
    }
    project_facts_snapshot_ = std::move(current);

    if (!content.empty()) {
        // Only the latest snapshot carries the state a resumed session
        // restores.
        conversation_.edit([](Conversation::Messages& messages) {
            const auto latest = std::ranges::find_if(messages | std::views::reverse,
                                                     is_repository_context_message);
            if (latest != messages.rend()) latest->input_text.clear();
        });
        append_unlocked(core::llm::Message{
            .role = "user",
            .content = std::move(content),
            .name = std::string(kRepositoryContextMessageName),
            .input_text = encode_repository_context_state(
                project_facts_snapshot_->status,
                project_facts_snapshot_->tree),
            .synthetic = true,
        });
    }
}

void Agent::refresh_stable_prompt_prefix_unlocked() {
    if (!stable_prompt_prefix_dirty_ && !stable_prompt_prefix_.empty()) {
        return;
    }
    // The memory layer owns what its block is ranked against; the Agent only
    // hands over the conversation it owns.
    auto memory_projection = memory_system_->semantic_prompt_projection(
        session_context_,
        core::memory::PromptProjection{
            .relevance_query = core::memory::conversation_relevance_query(conversation_.messages()),
            .tools = {
                .memory = tool_selection_.offers(core::tools::names::kMemory),
                .conversation = tool_selection_.offers(core::tools::names::kConversation),
            },
        });
    awaiting_insights_ = memory_projection.awaiting_insights;
    workflow_hints_ = std::move(memory_projection.workflows);
    stable_prompt_plan_ =
        core::context::ContextBuilder(session_context_)
            .with_mode(to_string(current_mode_))
            .with_framing(prompt_framing_)
            .with_tool_selection(tool_selection_)
            .with_memory_prompt(std::move(memory_projection.block))
            .include_project_context(session_context_.include_project_context)
            .include_project_facts(false)
            .build_plan();
    const bool memory_layer_included = std::ranges::any_of(
        stable_prompt_plan_.layers(), [](const auto& layer) {
            return layer.kind == core::context::ContextLayerKind::Memory
                && !layer.content.empty();
        });
    stable_memory_entry_ids_ = memory_layer_included
        ? std::move(memory_projection.recalled_entry_ids)
        : std::vector<std::string>{};
    stable_prompt_prefix_ = stable_prompt_plan_.render();
    prompt_settings_ = session_settings_unlocked();
    stable_prompt_prefix_dirty_ = false;
}

void Agent::ensure_system_prompt() {
    refresh_stable_prompt_prefix_unlocked();
    std::string prompt = stable_prompt_prefix_;
    prompt += build_session_state_prompt();
    prompt += build_task_state_prompt();

    conversation_.set_system_prompt(std::move(prompt));
}

void Agent::refresh_context_window_snapshot_unlocked() noexcept {
    // The whole prompt counts: the system prompt and tools take the same
    // window the conversation does.
    const auto* calibration = context_calibration_unlocked();
    context_window_snapshot_ = core::context::ContextWindowTracker::snapshot(
        conversation_.messages(),
        provider_,
        active_model_,
        calibration,
        offered_tool_tokens_unlocked(active_model_));
    context_window_snapshot_.auto_compact_tokens = auto_compact_tokens_unlocked();
}

void Agent::append_unlocked(core::llm::Message message) {
    journal_message_unlocked(message);
    conversation_.append(std::move(message));
}

void Agent::append_steering_unlocked(std::vector<core::llm::Message> messages) {
    if (messages.empty()) return;
    for (auto& message : messages) append_unlocked(std::move(message));
    refresh_context_window_snapshot_unlocked();
}

int32_t Agent::auto_compact_tokens_unlocked() const noexcept {
    return std::max(core::context::ContextWindowTracker::compaction_threshold(
                        auto_compact_policy_, provider_, active_model_,
                        context_window_snapshot_.max_context_tokens),
                    0);
}

void Agent::record_prompt_measurement_unlocked(
    std::string target, const core::context::ContextMeasurement& measurement) {
    conversation_.annotate([&](Conversation::Messages& messages) {
        context_calibration_.record_on_history(std::move(target), measurement, messages);
    });
}

const core::context::ContextCalibration* Agent::context_calibration_unlocked() noexcept {
    if (!calibration_restore_pending_ || !provider_) return &context_calibration_;
    calibration_restore_pending_ = false;
    try {
        context_calibration_.restore_from_history(
            provider_->context_key(active_model_), conversation_.messages(),
            [this](std::span<const core::llm::Message> measured) {
                return core::context::ContextWindowTracker::estimate_for(
                    std::vector(measured.begin(), measured.end()), provider_, active_model_);
            });
        if (!offered_tool_chars_) {
            offered_tool_chars_ = context_calibration_
                .tool_tokens(provider_->context_key(active_model_), conversation_.messages())
                .transform([&](std::size_t tokens) {
                    return core::llm::token_density(active_model_).chars(tokens);
                });
        }
    } catch (...) {
        // Restoring is best effort: the estimate stands until the next reply.
    }
    return &context_calibration_;
}

std::size_t Agent::offered_tool_tokens_unlocked(std::string_view model) const noexcept {
    return core::llm::token_density(model).tokens(offered_tool_chars_.value_or(0));
}

// ---------------------------------------------------------------------------
// History manipulation
// ---------------------------------------------------------------------------

void Agent::offer_tools(core::llm::ChatRequest& request, const TurnState& turn_state,
                        const TurnCallbacks& turn_callbacks, const StepScope& scope) {
    if (!turn_state.provider || !turn_state.provider->capabilities().supports_tool_calls) return;
    request.tools = skill_manager_.get_all_tools(scope.session.transport);
    // The turn's advisor, in the shape its host runs it: one for all of the
    // turn's steps, so its tool list does not change under it. A tool it adds
    // goes through the turn's tool filter like every other.
    advisor_.declare(request, turn_state.advisor);
    std::erase_if(request.tools, [&](const core::llm::Tool& tool) {
        return !turn_callbacks.allows_tool(tool.function.name)
            || (turn_state.memory_disabled_for_turn
                && tool.function.name == core::tools::names::kMemory);
    });
    if (turn_callbacks.allows_tool(SubagentOrchestrator::kTaskToolName)) {
        request.tools.push_back(orchestrator_.task_tool_definition(
            scope.session.workspace_view().ordered_roots()));
    }
    if (turn_callbacks.allows_tool(core::tools::names::kWriteTodos)) {
        request.tools.push_back(core::llm::Tool{
            .function = todo_tool_.get_definition(),
        });
    }
    if (turn_callbacks.allows_tool(core::tools::names::kReadToolResult)) {
        request.tools.push_back(core::llm::Tool{
            .function = read_tool_result_tool_.get_definition(),
        });
    }
    if (turn_callbacks.allows_tool(core::tools::names::kReview)) {
        request.tools.push_back(core::llm::Tool{
            .function = core::tools::review_tool_definition(),
        });
    }
    if (turn_state.plan_handoff
        && turn_callbacks.allows_tool(core::tools::names::kExitPlanMode)
        && turn_callbacks.allows_tool(core::tools::names::kEnterPlanMode)) {
        request.tools.push_back(core::llm::Tool{.function = PlanHandoff::exit_definition()});
        request.tools.push_back(core::llm::Tool{.function = PlanHandoff::enter_definition()});
    }
    std::shared_ptr<const core::context::PromptFraming> framing;
    {
        std::lock_guard lock(conversation_mutex_);
        framing = prompt_framing_;
    }
    // The framing decides which of these its prompt makes sense of.
    const auto harness_tools = framing ? framing->harness_tools() : std::vector<std::string>{};
    for (const auto& name : harness_tools) {
        if (!turn_callbacks.allows_tool(name)) continue;
        if (auto definition = tool_dispatcher_.definition(name)) {
            request.tools.push_back(core::llm::Tool{.function = std::move(*definition)});
        }
    }
    // Codex's web.run takes web_search's place where the model was
    // trained on it; turning web_search off turns it off too.
    if (const auto web = framing ? framing->standalone_web_search() : std::nullopt) {
        for (auto& tool : request.tools) {
            if (tool.function.name != core::tools::names::kWebSearch) continue;
            tool.function = core::tools::web_run_definition(turn_state.model, web->literature_search);
        }
    }

    // In PLAN/RESEARCH mode strip write-destructive tools, and the handoff to a
    // model that would use them.
    if (is_read_only_mode(scope.mode)) {
      std::erase_if(request.tools, [](const core::llm::Tool &t) {
        return is_withheld_when_read_only(t.function.name);
      });
    }
    // After every filter, so select_tools lists only tools this request may offer.
    core::tools::offer_deferred_tools(
        request,
        turn_callbacks.allows_tool(core::tools::names::kSelectTools),
        static_cast<std::size_t>(std::max(
            0, core::context::ContextWindowTracker::resolve_max_context_tokens(
                   turn_state.provider, request.model))));
}

void Agent::weigh_unknown_tools(const TurnCallbacks& turn_callbacks) {
    core::llm::ChatRequest request;
    TurnState turn_state;
    std::optional<StepScope> scope;
    {
        std::lock_guard lock(conversation_mutex_);
        // A measurement the history carries may say what they take.
        (void)context_calibration_unlocked();
        if (offered_tool_chars_) return;
        turn_state.provider = provider_;
        turn_state.model = active_model_;
        request.model = active_model_;
        request.messages = conversation_.messages();
        scope = StepScope{.session = session_context_, .mode = current_mode_};
    }
    offer_tools(request, turn_state, turn_callbacks, *scope);
    std::lock_guard lock(conversation_mutex_);
    offered_tool_chars_ = core::context::ContextWindowTracker::tool_chars(request.tools);
    refresh_context_window_snapshot_unlocked();
}

void Agent::resolve_turn_advisor(
    TurnState& turn_state,
    const TurnCallbacks& turn_callbacks,
    std::span<const core::llm::Message> conversation) {
    if (!turn_state.provider) return;
    const auto plan = advisor_.plan_turn(
        {.provider = *turn_state.provider,
         .provider_name = turn_state.provider_name,
         .model = turn_state.model},
        turn_callbacks.advisor_override, conversation);
    turn_state.advisor = plan.binding;
    turn_state.advisor_refusal = plan.refusal;
}

std::optional<core::llm::AdvisorBinding> Agent::advisor_in_use() const {
    return advisor_.in_use();
}

void Agent::clear_history() {
    std::shared_ptr<core::llm::LLMProvider> provider;
    {
        std::lock_guard lock(conversation_mutex_);
        journal_unlocked("clear", "{}");
        conversation_.replace();
        tool_dispatcher_.clear_scripts();
        recent_files_.clear();
        forget_announced_context_unlocked();
        loop_breaker_.reset();
        orchestrator_.clear_sessions();
        reset_efficiency_tracking_unlocked();
        prompt_cache_.reset();
        provider = provider_;
        // A cleared history is a new conversation: the advisor it pinned is
        // released with it.
        advisor_.reset();
        ensure_system_prompt();
        refresh_context_window_snapshot_unlocked();
    }
    if (provider) {
        provider->reset_conversation_state();
    }
}

void Agent::compact_history(std::string summary) {
    std::shared_ptr<core::llm::LLMProvider> provider;
    {
        std::lock_guard lock(conversation_mutex_);
        auto draft = draft_compaction_unlocked();
        apply_compaction_unlocked(std::move(summary), std::move(draft.plan),
                                  std::move(draft.active_skill_context));
        provider = provider_;
    }
    if (provider) {
        provider->reset_conversation_state();
    }
}

CompactionDraft Agent::draft_compaction_unlocked() const {
    return CompactionDraft{
        .plan = HistoryCompactionPlanner::plan(
            conversation_.messages(), conversation_.summary(), compaction_policy(provider_, active_model_)),
        .active_skill_context = collect_active_skill_context(conversation_.messages()),
        .provider = provider_,
        .model = active_model_,
        .native_request = native_compaction_request_unlocked(),
        .revision = conversation_.revision(),
    };
}

void Agent::apply_compaction_unlocked(
    std::string summary,
    HistoryCompactionPlan plan,
    std::string active_skill_context,
    std::optional<core::llm::ContinuationItem> checkpoint) {
    if (execution_journal_) {
        core::utils::JsonWriter event;
        {
            auto object = event.object();
            event.kv_str("summary", summary).comma();
            event.kv_num("messages_before", conversation_.messages().size()).comma();
            event.kv_num("messages_retained", plan.retained_history.size());
        }
        journal_unlocked("compaction", event.view());
    }
    // Read now, so a summary written while idle shows the files as they are
    // when it is applied.
    const auto policy = compaction_policy(provider_, active_model_);
    const auto current_files = current_files_section(
        recent_files_.by_modification(session_context_),
        policy.restored_files, policy.restored_file_tokens,
        session_context_.workspace_view().primary());
    const bool journal_keeps_turns = execution_journal_ && journal_actor_ == "agent"
        && core::session::is_session_id(session_context_.session_id);
    conversation_.compact(compose_compacted_summary({
        .summary = summary,
        .execution_record = plan.execution_checkpoint,
        .skill_context = active_skill_context,
        .journal_session_id = journal_keeps_turns ? std::string_view(session_context_.session_id)
                                                  : std::string_view{},
        .current_files = current_files,
    }));
    forget_announced_context_unlocked();
    // Efficiency samples describe the old prompt shape and must start a fresh
    // baseline. Execution-owned state (loop breaker, todos, goals, resumable
    // subagents, and tool-result storage) deliberately survives compaction.
    reset_efficiency_tracking_unlocked();
    // The summary starts a new prefix: nothing cached for the old one can be
    // read again, so there is nothing left to keep warm or warn about.
    prompt_cache_.reset();
    // The compacted conversation starts a new one for the advisor: the
    // request's tool list can change again, and a refused advisor may be
    // asked for once more.
    advisor_.reset();
    ensure_system_prompt();
    // The provider's own checkpoint rides on the last retained user message:
    // the model and endpoint that produced it read it there in place of the
    // condensed history; any other provider drops it and reads the summary.
    const bool carries_checkpoint = conversation_.edit([&](Conversation::Messages& messages) {
        messages.insert(messages.end(),
                        std::make_move_iterator(plan.retained_history.begin()),
                        std::make_move_iterator(plan.retained_history.end()));
        if (!checkpoint) return false;
        const auto last_user = std::ranges::find_if(messages | std::views::reverse,
            [](const core::llm::Message& message) { return message.role == "user"; });
        if (last_user == messages.rend()) return false;
        last_user->continuation_items.push_back(std::move(*checkpoint));
        return true;
    });
    if (carries_checkpoint) {
        // The system prompt now carries only what the checkpoint lacks.
        ensure_system_prompt();
    } else if (checkpoint) {
        core::logging::warn("[compaction] No retained user message to carry the native checkpoint; "
                            "keeping the summary only");
    }
    refresh_context_window_snapshot_unlocked();
}

void Agent::microcompact_history_unlocked(
    bool can_read_saved_results,
    const std::function<void(const std::string&)>& status_log) {
    std::optional<std::chrono::system_clock::time_point> last_exchange;
    if (const auto visit = prompt_cache_.visit(active_provider_name_, active_model_)) {
        last_exchange = visit->last_used;
    }
    const auto report = conversation_.edit([&](Conversation::Messages& messages) {
        return history_microcompaction::microcompact(
            messages, last_exchange, std::chrono::system_clock::now(),
            {.can_read_saved_results = can_read_saved_results});
    });
    if (!report.changed()) return;
    // A full re-read of a file whose earlier read was just cleared must
    // return the content, not a stub claiming it is still in context.
    if (report.reads_cleared > 0) {
        tool_output_history::forget_cached_reads(session_context_.session_id);
    }
    if (execution_journal_) {
        core::utils::JsonWriter event;
        {
            auto object = event.object();
            event.kv_str("trigger", report.trigger).comma();
            event.kv_num("tools_cleared", report.tools_cleared).comma();
            event.kv_num("reads_cleared", report.reads_cleared).comma();
            event.kv_num("media_cleared", report.media_cleared).comma();
            event.kv_num("tool_chars_before", report.tool_chars_before).comma();
            event.kv_num("tool_chars_after", report.tool_chars_after).comma();
            event.kv_num("tokens_saved", report.tokens_saved);
        }
        journal_unlocked("microcompaction", event.view());
    }
    // The rewritten prefix invalidates what the cache held for the old one,
    // and the efficiency samples describe the old prompt shape.
    prompt_cache_.reset();
    reset_efficiency_tracking_unlocked();
    refresh_context_window_snapshot_unlocked();
    if (status_log) {
        status_log(std::format(
            "Microcompaction ({}): cleared {} old tool result(s){} (~{} tokens).",
            report.trigger, report.tools_cleared,
            report.media_cleared > 0
                ? std::format(" and {} media part(s)", report.media_cleared)
                : std::string{},
            report.tokens_saved));
    }
}

std::shared_ptr<const core::llm::ChatRequest> Agent::native_compaction_request_unlocked() const {
    if (!provider_ || !provider_->capabilities().supports_native_compaction) return {};
    const auto replay = current_replay_unlocked();
    if (!replay.has_value() || replay->history_size > conversation_.messages().size()) return {};
    auto request = std::make_shared<core::llm::ChatRequest>(*replay->request);
    request->messages.insert(request->messages.end(),
        conversation_.messages().begin() + static_cast<std::ptrdiff_t>(replay->history_size), conversation_.messages().end());
    return request;
}

void Agent::compact_history_async(
    std::function<void(const std::string&)> text_callback,
    std::function<void()> done_callback,
    HistoryCompactionReason reason) {
    compaction_.compact(reason, {.on_status = std::move(text_callback),
                                 .on_applied = std::move(done_callback)});
}

void Agent::compact_history_then(
    std::function<void(const std::string&)> status_callback,
    std::function<void(bool compacted)> finished_callback) {
    compaction_.compact(HistoryCompactionReason::Manual,
                        {.on_status = std::move(status_callback),
                         .on_finished = std::move(finished_callback)});
}

Agent::SendCompaction Agent::compact_before_send(
    std::function<void(const std::string&)> status_callback) {
    // No turn runs here, so a stop still set belongs to the last one.
    clear_stop_request();
    // Shared: the compaction thread may still hold its callback once the
    // answer has woken this one.
    auto finished = std::make_shared<std::promise<bool>>();
    auto applied = finished->get_future();
    compact_history_then(std::move(status_callback),
                         [finished](bool compacted) { finished->set_value(compacted); });
    const bool compacted = applied.get();
    // The summary runs on its own request, which a stop does not cancel: it
    // is paid for by now and kept. The prompt is what the stop withholds.
    if (is_stop_requested()) return SendCompaction::Stopped;
    return compacted ? SendCompaction::Compacted : SendCompaction::NotCompacted;
}

void Agent::record_cold_cache_decision(const PromptCacheAssessment& assessment,
                                       std::string_view question,
                                       std::string_view choice,
                                       std::chrono::milliseconds decided_after) {
    std::lock_guard lock(conversation_mutex_);
    if (!execution_journal_) return;
    core::utils::JsonWriter event;
    {
        auto object = event.object();
        event.kv_str("question", question).comma();
        event.kv_str("choice", choice).comma();
        event.kv_num("context_tokens", assessment.context_tokens).comma();
        event.kv_num("idle_seconds", assessment.idle.count()).comma();
        event.kv_num("decided_after_ms", decided_after.count());
    }
    journal_unlocked("cold_cache_decision", event.view());
}

void Agent::journal_compaction_attempt(const HistoryCompactionReport& report) const noexcept {
    try {
        std::lock_guard lock(conversation_mutex_);
        if (!execution_journal_) return;
        core::utils::JsonWriter event;
        {
            auto object = event.object();
            event.kv_str("reason", compaction_reason_name(report.reason)).comma();
            event.kv_str("outcome", compaction_outcome_name(report.outcome)).comma();
            event.kv_str("error", report.error).comma();
            event.kv_bool("continued_cached_request", report.continued_cached_request).comma();
            core::session::ExecutionJournal::write_token_usage(event, report.usage);
        }
        journal_unlocked("compaction_attempt", event.view());
    } catch (...) {
        // The record is best-effort.
    }
}

// ---------------------------------------------------------------------------
// Prompt cache
// ---------------------------------------------------------------------------

void Agent::record_prompt_cache_exchange(PromptCacheTracker::Exchange exchange) {
    std::lock_guard lock(conversation_mutex_);
    prompt_cache_.record(std::move(exchange));
}

PromptCacheState Agent::prompt_cache_state_unlocked() const {
    return prompt_cache_.state(
        provider_,
        active_model_,
        static_cast<std::int64_t>(context_window_snapshot_.estimated_context_tokens));
}

PromptCacheState Agent::prompt_cache_state() const {
    std::lock_guard lock(conversation_mutex_);
    auto state = prompt_cache_state_unlocked();
    state.conversation_turns = static_cast<int>(std::ranges::count_if(
        conversation_.messages(), [](const core::llm::Message& message) {
            return message.role == "user" && !message.synthetic;
        }));
    return state;
}

SwitchCacheEstimate Agent::switch_cache_estimate(std::string_view provider_name,
                                                 std::string_view model) const {
    const auto now = std::chrono::system_clock::now();
    const auto current = PromptCacheGuard::assess(prompt_cache_state(), now);
    std::lock_guard lock(conversation_mutex_);
    return estimate_switch(current,
                           prompt_cache_.visit(provider_name, model),
                           static_cast<std::int64_t>(context_window_snapshot_.estimated_context_tokens),
                           now);
}

void Agent::restore_prompt_cache_activity(
    std::chrono::system_clock::time_point last_exchange_at,
    std::string_view provider_name,
    std::string_view model) {
    std::lock_guard lock(conversation_mutex_);
    // Any other provider or model starts from an empty cache.
    if (provider_name != active_provider_name_ || model != active_model_) {
        return;
    }
    prompt_cache_.restore(last_exchange_at, provider_, active_provider_name_, active_model_);
}

namespace {

/// One timer thread for every agent's turn cache keeper. Never destroyed: an
/// agent may be released on it, so it must outlive them all, and process
/// exit has no renewal worth waiting for.
[[nodiscard]] core::utils::DeadlineScheduler& turn_cache_scheduler() {
    static auto* const scheduler = new core::utils::DeadlineScheduler();
    return *scheduler;
}

} // namespace

TurnCacheKeeper& Agent::turn_cache_keeper() {
    std::call_once(turn_cache_keeper_once_, [this] {
        static std::atomic<std::uint64_t> next_keeper{1};
        auto key = std::format("turn-cache-keeper:{}", next_keeper.fetch_add(1));
        // Weak: a timer may fire after the agent is gone.
        const std::weak_ptr<Agent> weak = weak_from_this();
        turn_cache_keeper_ = std::make_shared<TurnCacheKeeper>(TurnCacheKeeper::Dependencies{
            .state = [weak] {
                const auto agent = weak.lock();
                // Between turns the front end's idle watch decides; a wait
                // opened by a late answer after its turn ended stays inert.
                return agent && agent->turn_in_progress() ? agent->prompt_cache_state()
                                                          : PromptCacheState{};
            },
            .settings = [] {
                return prompt_cache_guard_settings(
                    core::config::ConfigManager::get_instance().get_config());
            },
            .renew = [weak](std::function<bool()> still_wanted,
                            std::function<void(TurnCacheKeeper::Renewal)> done) {
                const auto agent = weak.lock();
                if (!agent) {
                    done({.error = "the conversation is gone"});
                    return;
                }
                agent->refresh_prompt_cache_async(
                    [done = std::move(done)](PromptCacheRefresh refresh) {
                        done({.refreshed = refresh.refreshed,
                              .usage = refresh.usage,
                              .error = std::move(refresh.error)});
                    },
                    std::move(still_wanted));
            },
            .schedule = [key](TurnCacheKeeper::Clock::time_point when, std::function<void()> task) {
                turn_cache_scheduler().schedule(key, when, std::move(task));
            },
            .cancel = [key] { turn_cache_scheduler().cancel(key); },
            .now = [] { return std::chrono::system_clock::now(); },
        });
    });
    return *turn_cache_keeper_;
}

void Agent::refresh_prompt_cache_async(std::function<void(PromptCacheRefresh)> done,
                                       std::function<bool()> still_wanted) {
    std::optional<PromptCacheTracker::Replay> replay;
    std::string session_id;
    {
        std::lock_guard lock(conversation_mutex_);
        replay = prompt_cache_.replay();
        session_id = session_context_.session_id;
    }
    if (!replay.has_value()
        || !PromptCacheGuard::can_keep_warm(replay->provider->prompt_cache_profile(replay->model))) {
        done({.error = "this conversation has no cached request to renew"});
        return;
    }
    // An isolated instance keeps the replay away from the conversation's
    // provider state: a prompt sent meanwhile is neither blocked nor cancelled.
    auto worker = replay->provider->fork_for_parallel_request();
    if (!worker) {
        done({.error = "the provider cannot run a request beside the conversation"});
        return;
    }

    auto self = shared_from_this();
    auto task = [self, request = std::move(replay->request), worker,
                 model = std::move(replay->model), session_id, done,
                 still_wanted = std::move(still_wanted)]() {
        // Checked on this thread, the last moment before anything is paid.
        if (still_wanted && !still_wanted()) {
            done({.error = "no longer wanted"});
            return;
        }
        const auto started_at = std::chrono::system_clock::now();
        auto result = replay_to_first_output(*worker, *request);
        if (result.refreshed) {
            if (result.usage.has_data()) {
                self->budget_tracker_->record_event({
                    .kind = core::budget::TokenLedgerEventKind::Actual,
                    .source = core::budget::TokenLedgerSource::ModelCall,
                    .session_id = session_id,
                    .actor = "prompt-cache",
                    .model = model,
                    .usage = result.usage,
                    .should_estimate_cost = worker->should_estimate_cost(),
                    .billable = worker->should_estimate_cost(),
                });
            }
            std::lock_guard lock(self->conversation_mutex_);
            self->prompt_cache_.renewed(request, started_at);
        }
        done(std::move(result));
    };
    try {
        std::thread(core::utils::DetachedWorkTracker::track(std::move(task))).detach();
    } catch (const std::exception& e) {
        done({.error = e.what()});
    }
}

namespace {

/// The latest recorded control item with the same provider, kind, model and
/// endpoint. Only the last one is in effect, so it is the one a new item is
/// compared against.
[[nodiscard]] const core::llm::ContinuationItem* latest_control_item(
    const std::vector<core::llm::Message>& history,
    const core::llm::ContinuationItem& item) {
    for (auto message = history.rbegin(); message != history.rend(); ++message) {
        for (auto recorded = message->continuation_items.rbegin();
             recorded != message->continuation_items.rend(); ++recorded) {
            if (recorded->kind != item.kind) continue;
            if (recorded->provider != item.provider) continue;
            if (recorded->origin_model != item.origin_model) continue;
            if (recorded->origin_service != item.origin_service) continue;
            return &*recorded;
        }
    }
    return nullptr;
}

} // namespace

std::optional<PromptCacheTracker::Replay> Agent::current_replay_unlocked() const {
    auto replay = prompt_cache_.replay();
    if (replay.has_value()
        && (replay->provider != provider_ || replay->model != active_model_)) {
        replay.reset();
    }
    return replay;
}

std::optional<CachedCompaction> Agent::cached_compaction_unlocked() const {
    if (turn_in_progress_.load(std::memory_order_acquire)) return std::nullopt;
    const auto replay = current_replay_unlocked();
    if (!replay.has_value()) return std::nullopt;
    auto answer = final_answer_after(conversation_.messages(), replay->history_size);
    if (!answer.has_value()) return std::nullopt;
    // Expired: the summary still continues this request, which shows the
    // model the conversation exactly as it ran, but nothing can be read
    // from the cache and nothing written to it would be read again.
    const bool warm = PromptCacheGuard::assess(prompt_cache_state_unlocked(),
                                               std::chrono::system_clock::now())
                          .warmth != PromptCacheWarmth::Expired;
    return CachedCompaction{.request = replay->request, .answer = std::move(*answer), .warm = warm};
}

std::optional<CachedCompaction> Agent::cached_auto_compaction_unlocked() const {
    const auto replay = current_replay_unlocked();
    if (!replay.has_value()) return std::nullopt;
    // A turn's own output contract would shape or cut the summary.
    if (replay->request->response_format.type != core::llm::ResponseFormat::Type::Text
        || replay->request->max_tokens) {
        return std::nullopt;
    }
    if (PromptCacheGuard::assess(prompt_cache_state_unlocked(), std::chrono::system_clock::now())
            .warmth != PromptCacheWarmth::Warm) {
        return std::nullopt;
    }
    auto settled = settled_messages_after(conversation_.messages(), replay->history_size);
    if (!settled.has_value()) return std::nullopt;
    return CachedCompaction{.request = replay->request, .answer = std::move(*settled), .warm = true};
}

void Agent::summarize_idle_async(std::function<void(const std::string&)> status_callback,
                                 std::function<void(bool kept)> finished_callback) {
    compaction_.summarize_ahead(std::move(status_callback), std::move(finished_callback));
}

bool Agent::has_idle_summary() const {
    return compaction_.holds_summary_ahead();
}

bool Agent::use_idle_summary() {
    return compaction_.use_summary_ahead();
}

void Agent::drop_idle_summary() {
    compaction_.drop_summary_ahead();
}

void Agent::undo_last() {
    std::lock_guard lock(conversation_mutex_);
    if (turn_in_progress_.load(std::memory_order_acquire)) {
        return;
    }
    const auto& messages = conversation_.messages();
    const auto last_user = std::find_if(
        messages.rbegin(),
        messages.rend(),
        [](const core::llm::Message& message) {
            return message.role == "user" && !message.synthetic;
        });
    if (last_user == messages.rend()) {
        return;
    }
    const auto erase_from = std::prev(last_user.base());
    core::utils::JsonWriter event;
    {
        auto object = event.object();
        event.kv_num("messages_removed", std::distance(erase_from, messages.end()));
    }
    journal_unlocked("rewind", event.view());
    conversation_.rewind_to(static_cast<std::size_t>(std::distance(messages.begin(), erase_from)));
    // The rewound turn may have carried a session update; the next frozen
    // prompt describes the settings instead.
    announced_settings_.reset();
    refresh_context_window_snapshot_unlocked();
}

std::string Agent::last_user_message() {
    if (const auto last = last_user_turn(); last.has_value()) {
        return core::llm::message_text_for_display(*last);
    }
    return {};
}

bool Agent::has_user_turn() const {
    return last_user_turn().has_value();
}

std::optional<core::llm::Message> Agent::last_user_turn() const {
    std::lock_guard lock(conversation_mutex_);
    for (auto it = conversation_.messages().rbegin(); it != conversation_.messages().rend(); ++it) {
        if (it->role == "user" && !it->synthetic) {
            return *it;
        }
    }
    return std::nullopt;
}

// ---------------------------------------------------------------------------
// Tool dispatch
// ---------------------------------------------------------------------------

void Agent::note_tool_result(const core::llm::ToolCall& call,
                             const std::optional<core::tools::ToolDefinition>& definition,
                             const std::string& result,
                             TurnState& turn_state) {
    if (turn_state.auto_turn) {
        // A script declares itself destructive so the batch takes the writer
        // lease, but whether it wrote anything is what its nested calls,
        // observed one by one, report.
        const bool script = call.function.name == core::tools::names::kExec;
        auto_turn_coordinator_.observe_tool(
            *turn_state.auto_turn,
            AutoToolObservation{
                .name = call.function.name,
                .arguments = call.function.arguments,
                .result = result,
                .succeeded = !recovery::result_indicates_error(result),
                .mutation_hint = !script && definition.has_value()
                    && definition->annotations.destructive_hint,
                .trusted_verification_receipts =
                    definition.has_value() && definition->trusted_verification_receipts,
            });
    }
    // A committed memory write deliberately leaves the cached prompt prefix
    // alone: the call and its result are already in this conversation, and a
    // rebuilt memory block would re-write the whole conversation to the
    // provider's cache at the next turn.
}

void Agent::run_post_tool_hooks(
    const core::llm::ToolCall& call,
    const core::llm::Message& message,
    const core::context::SessionContext& session_context,
    const std::shared_ptr<core::changes::TurnChangeTracker>& change_tracker) {
    // A hook is a shell command Filo did not scope, and it runs detached: it
    // can rewrite what the tool just wrote, or create files no scope names.
    // The turn says so, and takes one more look before it reports.
    if (core::hooks::dispatch(
            core::hooks::HookEvent::PostToolUse,
            build_tool_hook_payload(call, &message),
            session_context, {}, change_tracker) > 0
        && change_tracker) {
        change_tracker->note_unscoped_mutation("a post-tool hook");
    }
}

ToolApproval Agent::approve_tool_call(
    const core::llm::ToolCall& call,
    std::string_view permission_mode,
    const core::context::SessionContext& session_context,
    const std::shared_ptr<core::changes::TurnChangeTracker>& change_tracker,
    bool script_preapproved) {
    const auto hook = core::hooks::run_pre_tool_use(
        build_tool_hook_payload(call), session_context, {}, change_tracker);
    if (!hook.allowed) return ToolApproval{.hook_block = hook.reason};
    const bool read_only_task = call.function.name == SubagentOrchestrator::kTaskToolName
        && orchestrator_.task_is_read_only(
            call.function.arguments,
            std::string(permission_mode),
            session_context.workspace_view().ordered_roots());
    const bool preapproved = hook.approved || read_only_task || script_preapproved;
    const auto remote = core::config::ConfigManager::get_instance().get_remote_config();
    const auto managed = core::permissions::evaluate_managed_permission(
        remote->permission_policy.get(), call.function.name, call.function.arguments,
        session_context.workspace_view().ordered_roots());
    const bool unmanaged_preapproval = preapproved
        && managed.decision == core::permissions::ManagedPermissionDecision::None
        && !remote->force_read_only;
    return ToolApproval{
        .approved = unmanaged_preapproval
            || check_permission(call.function.name, call.function.arguments,
                                &session_context, &managed),
        .read_only_task = read_only_task,
    };
}

// ---------------------------------------------------------------------------
// Permission helper
// ---------------------------------------------------------------------------


bool Agent::check_permission(const std::string& tool_name, const std::string& args,
                             const core::context::SessionContext* session_context,
                             const core::permissions::ManagedPermissionResult* evaluated) {
    return permissions_.check(tool_name, args,
                              session_context ? *session_context : session_context_snapshot(),
                              evaluated);
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

void Agent::send_message(const std::string& user_message,
                         std::function<void(const std::string&)> text_callback,
                         std::function<void(const std::string&, const std::string&)> tool_callback,
                         std::function<void()> done_callback) {
    send_message(
        user_message,
        std::move(text_callback),
        std::move(tool_callback),
        std::move(done_callback),
        TurnCallbacks{});
}

void Agent::send_message(const std::string& user_message,
                         std::function<void(const std::string&)> text_callback,
                         std::function<void(const std::string&, const std::string&)> tool_callback,
                         std::function<void()> done_callback,
                         TurnCallbacks turn_callbacks) {
    send_message(
        core::llm::Message{
            .role = "user",
            .content = user_message,
        },
        std::move(text_callback),
        std::move(tool_callback),
        std::move(done_callback),
        std::move(turn_callbacks));
}

void Agent::append_context_updates_unlocked(
    std::optional<core::context::ProjectFactsSnapshot> project_facts) {
    append_project_facts_update_unlocked(std::move(project_facts));
    append_session_update_unlocked();
    append_task_state_update_unlocked();
}

bool Agent::continues_conversation_unlocked() const {
    return std::ranges::any_of(conversation_.messages(), [](const core::llm::Message& message) {
        return message.role == "user" && !message.synthetic;
    });
}

void Agent::send_message(core::llm::Message user_message,
                         std::function<void(const std::string&)> text_callback,
                         std::function<void(const std::string&, const std::string&)> tool_callback,
                         std::function<void()> done_callback) {
    send_message(
        std::move(user_message),
        std::move(text_callback),
        std::move(tool_callback),
        std::move(done_callback),
        TurnCallbacks{});
}

void Agent::send_message(core::llm::Message user_message,
                         std::function<void(const std::string&)> text_callback,
                         std::function<void(const std::string&, const std::string&)> tool_callback,
                         std::function<void()> done_callback,
                         TurnCallbacks turn_callbacks) {
    const core::logging::LogSessionScope log_session(session_id());
    bool expected_idle = false;
    if (!turn_in_progress_.compare_exchange_strong(
            expected_idle,
            true,
            std::memory_order_acq_rel,
            std::memory_order_acquire)) {
        text_callback("\n[Error: another agent turn is already running. Wait for it to finish or stop it before sending a new message.]\n");
        turn_failed_.store(true, std::memory_order_release);
        done_callback();
        return;
    }
    // A summary being written covers the conversation as it stands; a prompt
    // joining it now would make the summary stale and its cost wasted. The
    // turn is claimed already, so it waits for the compaction and then runs.
    const auto status_log = turn_callbacks.on_status_log;
    auto run = [self = shared_from_this(),
                user_message = std::move(user_message),
                text_callback = std::move(text_callback),
                tool_callback = std::move(tool_callback),
                done_callback = std::move(done_callback),
                turn_callbacks = std::move(turn_callbacks)](bool waited_for_compaction) mutable {
        self->run_claimed_turn(std::move(user_message), std::move(text_callback),
                               std::move(tool_callback), std::move(done_callback),
                               std::move(turn_callbacks), waited_for_compaction);
    };
    // A stop from here on is meant for this turn.
    clear_stop_request();
    if (compaction_.defer([run]() mutable { run(/*waited_for_compaction=*/true); })) {
        if (status_log) {
            status_log("\n\xe2\x84\xb9  Waiting for the history compaction to finish before sending.\n");
        }
        return;
    }
    run(/*waited_for_compaction=*/false);
}

void Agent::run_claimed_turn(core::llm::Message user_message,
                             std::function<void(const std::string&)> text_callback,
                             std::function<void(const std::string&, const std::string&)> tool_callback,
                             std::function<void()> done_callback,
                             TurnCallbacks turn_callbacks,
                             bool waited_for_compaction) {
    const core::logging::LogSessionScope log_session(session_id());
    // Awake while the turn works; set aside while it waits for the user.
    auto wake = std::make_shared<core::power::WakeHold>(
        sleep_inhibitor_, "Filo is working on an agent turn");

    auto turn_state = std::make_shared<TurnState>();
    turn_state->wake = wake;
    {
        std::lock_guard lock(turn_wake_mutex_);
        turn_wake_ = wake;
    }
    auto completion = std::make_shared<TurnCompletionState>(std::move(wake));
    auto finish_turn = [this,
                        done_callback = std::move(done_callback),
                        completion = std::move(completion),
                        turn_state,
                        on_turn_changes = turn_callbacks.on_turn_changes]() mutable {
        auto wake = completion->claim_completion();
        if (!wake.has_value()) {
            return;
        }

        const auto turn_changes = publish_turn_changes(turn_state);
        // A message that reached a turn which then stopped or failed stays in
        // the conversation, so the next turn reads it.
        close_steering();
        auto unread_steering = take_steering();
        {
            std::lock_guard lock(conversation_mutex_);
            append_steering_unlocked(std::move(unread_steering));
            core::utils::JsonWriter event;
            {
                auto object = event.object();
                event.kv_bool("failed", last_turn_failed()).comma();
                event.kv_bool("cancelled", is_stop_requested());
            }
            journal_unlocked("turn_end", event.view());
            turn_provider_.reset();
        }
        turn_state.reset();
        if (!turn_changes.empty() && on_turn_changes) {
            on_turn_changes(turn_changes);
        }

        // The winning callback now owns the assertion through completion.
        // Any callback copies that outlive the turn retain only empty state.
        turn_cache_keeper().wait_ended();
        turn_in_progress_.store(false, std::memory_order_release);
        done_callback();
    };

    // Reset cancellation flag for new turn. A turn that waited for a
    // compaction cleared it when it started waiting: a stop since then is
    // meant for it.
    if (!waited_for_compaction) clear_stop_request();
    turn_failed_.store(false, std::memory_order_release);  // Reset outcome for new turn
    turn_rate_limit_.begin(get_provider());
    if (turn_callbacks.allowed_tools.empty()) {
        turn_callbacks.withheld_tools = tool_selection().withheld();
    }
    if ((waited_for_compaction && is_stop_requested())
        || (turn_callbacks.cancellation_requested && turn_callbacks.cancellation_requested())) {
        request_stop();
        finish_turn();
        return;
    }
    if (user_message.role.empty()) {
        user_message.role = "user";
    }
    const core::llm::Message hook_message = user_message;
    const std::string submitted_text = !user_message.input_text.empty()
        ? user_message.input_text : core::llm::message_text_for_display(user_message);
    const auto boost_task = BoostPipeline::command_task(submitted_text);
    if (boost_task && boost_task->empty()) {
      text_callback("Usage: /boost <task> — deep reasoning and independent verification for one turn.");
      finish_turn();
      return;
    }
    const std::string objective = boost_task ? std::string(*boost_task)
        : core::llm::message_text_for_display(user_message);
    const auto session_context = session_context_snapshot();
    turn_state->change_tracker = make_change_tracker(session_context);
    turn_state->tracked_workspace_version = session_context.workspace_view().version();
    auto project_facts = session_context.include_project_facts
        ? core::context::capture_project_facts(session_context)
        : std::nullopt;
    const std::string auto_repository_context =
        project_facts.has_value()
            ? core::context::render_project_facts(*project_facts)
            : std::string{};
    prepare_turn_model_metadata(turn_callbacks);

    PendingPrompt prompt{
        .message = std::move(user_message),
        .hook_message = hook_message,
        .objective = objective,
        .boost_requested = boost_task.has_value(),
        .session_context = session_context,
        .project_facts = project_facts,
        .auto_repository_context = auto_repository_context,
        .turn_state = turn_state,
        .turn_callbacks = turn_callbacks,
        .text_callback = std::move(text_callback),
        .tool_callback = std::move(tool_callback),
        .finish_turn = std::move(finish_turn),
    };
    // What the next request carries besides the history counts toward
    // compaction: the context updates join first, the prompt is weighed but
    // not summarized. A first prompt has nothing to compact.
    std::size_t incoming_tokens = 0;
    {
        std::lock_guard lock(conversation_mutex_);
        if (continues_conversation_unlocked()) {
            append_context_updates_unlocked(std::move(project_facts));
            incoming_tokens = core::context::ContextWindowTracker::estimate_for(
                {prompt.message}, provider_, active_model_);
        }
    }
    if (incoming_tokens > 0) {
        weigh_unknown_tools(turn_callbacks);
        auto pending = std::make_shared<PendingPrompt>(std::move(prompt));
        // Lifecycle status, never the answer the turn is about to stream.
        const bool compacting = check_auto_compact(
            turn_callbacks.on_status_log,
            [this, pending](bool) { open_turn(std::move(*pending), is_stop_requested()); },
            CompactionTrigger::WhenDue, incoming_tokens);
        if (compacting) return;
        prompt = std::move(*pending);
    }
    open_turn(std::move(prompt), /*stopped=*/false);
}

void Agent::open_turn(PendingPrompt prompt, bool stopped) {
    std::string mode_snapshot;
    std::optional<AutoModeContext> auto_context;
    bool steerable = false;
    {
        std::lock_guard lock(conversation_mutex_);
        // Again after a compaction, which forgets what was announced.
        append_context_updates_unlocked(std::move(prompt.project_facts));
        mode_snapshot = std::string(to_string(current_mode_));
        capture_turn_provider_snapshot_unlocked(*prompt.turn_state, prompt.turn_callbacks);
        // The advisor this turn declares, decided once: a turn keeps one tool
        // list for every step it takes.
        resolve_turn_advisor(*prompt.turn_state, prompt.turn_callbacks, conversation_.messages());
        if (is_auto_mode(current_mode_) || prompt.boost_requested) {
          const auto user_count = std::ranges::count_if(
              conversation_.messages(), [](const core::llm::Message &message) {
                return message.role == "user" && !message.synthetic;
              });
          const bool has_tool_history = std::ranges::any_of(
              conversation_.messages(), [](const core::llm::Message &message) {
                return message.role == "tool";
              });
          auto_context = AutoModeContext{
              .history_tokens = context_window_snapshot_.estimated_context_tokens,
              .turn_count = static_cast<int>(user_count),
              .has_tool_history = has_tool_history,
              .boost_requested = prompt.boost_requested,
          };
        }
        // The cached prefix ranks memories against the prompt that opens the
        // conversation, so that prompt invalidates it exactly once. Later prompts
        // must not: re-ranking every turn would rewrite the prefix and cost the
        // provider's prompt cache.
        const bool opens_conversation = !continues_conversation_unlocked();
        if (execution_journal_) {
            core::utils::JsonWriter context;
            {
                auto object = context.object();
                context.kv_str("working_dir", session_context_.workspace_view().primary().string()).comma();
                context.kv_str("provider", prompt.turn_state->provider_name).comma();
                context.kv_str("model", prompt.turn_state->model).comma();
                context.kv_str("mode", mode_snapshot);
            }
            journal_unlocked("turn_start", context.view());
            journal_tool_results_.clear();
            journal_tool_arguments_.clear();
        }
        append_unlocked(std::move(prompt.message));
        steerable = prompt_framing_ && prompt_framing_->describes_mid_turn_messages();
        // After the prompt joins history: the memory block in the stable prefix
        // is ranked against the conversation, and this prompt is the one that
        // opens it. Everything above reads history as it stood before the turn.
        if (opens_conversation || (awaiting_insights_ && memory_system_->insights_ready())) {
            mark_stable_prompt_prefix_dirty();
        }
        ensure_system_prompt();
        if (!workflow_hints_.empty() && !conversation_.messages().back().synthetic
            && core::context::allows_memory_prompt(session_context_)) {
            // Beside the prompt it applies to: in the system prompt it would
            // cost the cached conversation each time it came or went.
            const auto hint = workflow_hints_.for_turn(conversation_.messages().back().content);
            if (!hint.empty()) {
                append_unlocked(core::llm::Message{
                    .role = "user",
                    .content = core::utils::str::trim_ascii_copy(hint),
                    .synthetic = true,
                });
            }
        }
        refresh_context_window_snapshot_unlocked();
        loop_breaker_.reset();  // new user input
        prompt.turn_state->max_steps = sanitize_max_steps_per_turn(
            prompt.turn_callbacks.max_steps_override.value_or(loop_limits_.max_steps_per_turn));
    }
    if (stopped) {
        prompt.finish_turn();
        return;
    }
    open_steering(steerable);
    // Until its first request the turn re-reads the cache the previous turn
    // left, and planning, hooks and an auto graph may take a while. Only the
    // user's own conversation is kept warm: a delegated worker's requests
    // ask for the short auxiliary lifetime, which its profile does not
    // describe.
    if (holds_user_conversation_ && prompt.session_context.delegation_depth == 0) {
        turn_cache_keeper().wait_began(prompt.turn_callbacks.on_status_log);
    }
    if (auto_context.has_value()) {
      prompt.turn_state->auto_turn = auto_turn_coordinator_.start(
          prompt.objective,
          *auto_context,
          prompt.session_context.workspace_view().primary());
    }
    core::hooks::dispatch(
        core::hooks::HookEvent::UserPromptSubmit,
        build_user_prompt_hook_payload(prompt.hook_message, mode_snapshot),
        prompt.session_context, {}, prompt.turn_state->change_tracker);
    if (prompt.turn_state->auto_turn &&
        prompt.turn_callbacks.on_status_log) {
      prompt.turn_callbacks.on_status_log(std::format(
          "\n[AUTO · {}]\n",
          auto_turn_coordinator_.decision(*prompt.turn_state->auto_turn).reason));
    }
    if (prompt.turn_state->auto_turn) {
      const bool orchestrated =
          auto_turn_coordinator_.decision(*prompt.turn_state->auto_turn).path ==
          AutoExecutionPath::Orchestrated;
      if (orchestrated && prompt.turn_state->provider &&
          prompt.turn_callbacks.on_status_log) {
        prompt.turn_callbacks.on_status_log(
            "\n[AUTO · compiling goal graph and running read-only frontier]\n");
      }
      auto provider = prompt.turn_state->provider;
      const std::string provider_name = prompt.turn_state->provider_name;
      const std::string model = prompt.turn_state->model;

      const auto findings = auto_turn_coordinator_.prepare(
          *prompt.turn_state->auto_turn,
          prompt.objective,
          prompt.auto_repository_context,
          prompt.session_context.workspace_view().primary(),
          make_auto_graph_hooks(
              std::move(provider), provider_name, model, prompt.session_context,
              prompt.turn_callbacks.on_subagent_event,
              auto_turn_coordinator_.decision(*prompt.turn_state->auto_turn).boost,
              prompt.turn_callbacks.allowed_tools,
              turn_effort(get_effort_level(), prompt.turn_callbacks)));
      if (orchestrated && prompt.turn_state->provider &&
          prompt.turn_callbacks.on_status_log) {
        const auto &decision =
            auto_turn_coordinator_.decision(*prompt.turn_state->auto_turn);
        prompt.turn_callbacks.on_status_log(
            decision.boost
                ? std::format("\n[BOOST · {} · {} investigation(s) and {} isolated "
                              "candidate(s) completed]\n",
                              decision.reason, findings,
                              auto_turn_coordinator_.candidate_count(
                                  *prompt.turn_state->auto_turn))
                : std::format(
                      "\n[AUTO · graph ready; {} read-only node(s) completed]\n",
                      findings));
      }
    }
    step(
        std::move(prompt.text_callback),
        std::move(prompt.tool_callback),
        std::move(prompt.finish_turn),
        std::move(prompt.turn_callbacks),
        std::move(prompt.turn_state));
}

// ---------------------------------------------------------------------------
// Core agentic loop step
// ---------------------------------------------------------------------------

bool Agent::record_conversation_control_items(
    const std::shared_ptr<TurnState>& turn_state,
    core::llm::ChatRequest& request,
    const std::shared_ptr<core::llm::LLMProvider>& provider) {
    if (!provider) return true;

    std::vector<core::llm::ContinuationItem> items;
    try {
        items = provider->conversation_control_items(request);
    } catch (const std::exception& e) {
        // A control item is an addition to the request parameters, never a
        // requirement: a provider that cannot build one still sends the
        // request it always sent.
        core::logging::warn(
            "[conversation] Control items unavailable: {}", e.what());
        return true;
    } catch (...) {
        core::logging::warn("[conversation] Control items unavailable");
        return true;
    }
    if (items.empty()) return true;

    std::vector<core::llm::ContinuationItem> pending;
    const bool current = apply_to_history_if_turn_current(
        turn_state, [&](std::vector<core::llm::Message>& history) {
            // Before the first reply, the request's own parameters are the
            // conversation's starting settings.
            const bool unanswered = std::ranges::none_of(
                history, [](const core::llm::Message& message) {
                    return message.role == "assistant";
                });
            for (const auto& item : items) {
                const auto* recorded = latest_control_item(history, item);
                if (recorded && recorded->payload == item.payload) continue;
                // Nothing to retire.
                if (item.retraction && !recorded) continue;
                auto& added = pending.emplace_back(item);
                added.baseline = item.restates_request && !recorded && unanswered;
                added.restates_request = false;
            }
            if (pending.empty()) return;
            // The change rides on the message the selection was made for,
            // after the accepted input.
            auto last_user = std::ranges::find_if(
                history.rbegin(), history.rend(),
                [](const core::llm::Message& message) { return message.role == "user"; });
            if (last_user == history.rend()) {
                core::logging::warn(
                    "[conversation] No user message to carry the provider's control "
                    "items; keeping the request parameters only");
                pending.clear();
                return;
            }
            for (const auto& item : pending) {
                last_user->continuation_items.push_back(item);
            }
        });
    if (!current) return false;
    if (pending.empty()) return true;

    // The request carries a copy of the history: it needs the same items.
    auto last_user = std::ranges::find_if(
        request.messages.rbegin(), request.messages.rend(),
        [](const core::llm::Message& message) { return message.role == "user"; });
    if (last_user != request.messages.rend()) {
        for (const auto& item : pending) {
            last_user->continuation_items.push_back(item);
        }
    }
    return true;
}

bool Agent::record_tool_declarations(
    const std::shared_ptr<TurnState>& turn_state,
    core::llm::ChatRequest& request,
    std::size_t history_size,
    const std::shared_ptr<core::llm::LLMProvider>& provider) {
    // A request that offers no tools (a final handoff) changes nothing the
    // conversation declares.
    if (!provider || request.tools.empty() || history_size == 0
        || history_size > request.messages.size()) {
        return true;
    }
    if (!provider->prompt_cache_profile(request.model).tool_changes_in_conversation) return true;
    const bool current = apply_to_history_if_turn_current(
        turn_state, [&](std::vector<core::llm::Message>& history) {
            if (history_size > history.size()) return;
            core::llm::record_tool_declarations(
                std::span(history).first(history_size), request.tools);
        });
    if (!current) return false;
    // The request carries a copy of the history: it gets the same record.
    core::llm::record_tool_declarations(
        std::span(request.messages).first(history_size), request.tools);
    return true;
}

void Agent::step(std::function<void(const std::string&)> text_callback,
                 std::function<void(const std::string&, const std::string&)> tool_callback,
                 std::function<void()> done_callback,
                 TurnCallbacks turn_callbacks,
                 std::shared_ptr<TurnState> turn_state) {

    if (!turn_state) {
        turn_state = std::make_shared<TurnState>();
        // A turn entered without state still records what it changes: making
        // the summary depend on which caller built the state would silently
        // drop it.
        const auto session_context = session_context_snapshot();
        turn_state->change_tracker = make_change_tracker(session_context);
        turn_state->tracked_workspace_version = session_context.workspace_view().version();
        prepare_turn_model_metadata(turn_callbacks);
        std::lock_guard lock(conversation_mutex_);
        turn_state->max_steps = sanitize_max_steps_per_turn(
            turn_callbacks.max_steps_override.value_or(loop_limits_.max_steps_per_turn));
        capture_turn_provider_snapshot_unlocked(*turn_state, turn_callbacks);
        resolve_turn_advisor(*turn_state, turn_callbacks, conversation_.messages());
    }

    if (turn_callbacks.cancellation_requested && turn_callbacks.cancellation_requested()) {
        request_stop();
    }
    if (!is_turn_current(turn_state) || is_stop_requested()) {
        done_callback();
        return;
    }
    // What the user sent since the last request joins the conversation now,
    // after the previous step's tool results.
    if (auto steering = take_steering(); !steering.empty()) {
        std::lock_guard lock(conversation_mutex_);
        append_steering_unlocked(std::move(steering));
        if (turn_state->plan_handoff) turn_state->plan_handoff->plan_again();
    }

    if (turn_state->transport_turn_id.empty()) {
        const auto sequence = next_transport_turn_id_.fetch_add(1, std::memory_order_relaxed);
        // The turn is scoped to its conversation: a delegated worker numbers
        // its turns apart from the conversation that spawned it.
        const auto session_id = session_context_snapshot().session_id;
        // The first turn of a conversation is the root of its tree. A
        // delegated worker inherits the root of the tree it belongs to, so
        // the whole tree is attributed to one turn.
        identity_.with_lock([&](ConversationIdentity& id) {
            turn_state->transport_turn_id = std::format("{}:{}", id.scope_or(session_id), sequence);
            id.adopt_root_turn(turn_state->transport_turn_id);
        });
    }

    if (turn_state->auto_turn &&
        auto_turn_coordinator_.decision(*turn_state->auto_turn).boost) {
      turn_state->max_steps = turn_state->max_steps > 0
          ? std::min(turn_state->max_steps, BoostPipeline::kMaxSteps)
          : BoostPipeline::kMaxSteps;
    }
    // A final handoff that called a tool is asked once more, offered none.
    const bool final_handoff_retry = turn_state->final_handoff_without_tools
        && turn_state->steps_taken == turn_state->max_steps;
    if (turn_state->max_steps > 0 && turn_state->steps_taken >= turn_state->max_steps
        && !final_handoff_retry) {
        if (turn_callbacks.on_step_budget_event) turn_callbacks.on_step_budget_event(StepBudgetEvent::Exhausted);
        turn_failed_.store(true, std::memory_order_release);
        const std::string message = std::format(
            "Stopped after reaching the per-turn step limit ({} model steps) without a final response.",
            turn_state->max_steps);
        {
            std::lock_guard lock(conversation_mutex_);
            append_unlocked({.role = "assistant", .content = message});
            refresh_context_window_snapshot_unlocked();
        }
        text_callback(message);
        check_auto_compact(turn_callbacks.on_status_log
                               ? turn_callbacks.on_status_log
                               : text_callback);
        done_callback();
        return;
    }
    ++turn_state->steps_taken;
    auto budget_notice = turn_callbacks.reserve_final_step
        ? step_budget::notice(turn_state->steps_taken, turn_state->max_steps,
                              turn_callbacks.final_step_instruction)
        : std::nullopt;
    const bool final_handoff = budget_notice && budget_notice->final_handoff;
    const bool supports_tools = turn_state->provider
        && turn_state->provider->capabilities().supports_tool_calls;
    const bool offer_result_reader = supports_tools
        && turn_callbacks.allows_tool(core::tools::names::kReadToolResult);

    auto self = shared_from_this();
    // Taken with the request, under one lock: the update the model reads,
    // the prompt this step freezes and the tools it is offered describe the
    // same settings.
    std::optional<StepScope> step;
    core::llm::ChatRequest request;
    std::shared_ptr<core::llm::LLMProvider> provider;
    std::string mode_snapshot;
    std::string provider_name_snapshot;
    std::string session_state_prompt;
    std::string task_state_prompt;
    std::vector<std::string> request_memory_entry_ids;
    std::size_t request_history_size = 0;
    std::string advisor_refusal;
    bool stale_turn = false;
    {
        std::lock_guard lock(conversation_mutex_);
        if (turn_state->conversation_generation != conversation_.generation()) {
            stale_turn = true;
        } else {
            // Stale tool results leave the history before the request freezes
            // it, so every later step of the loop reads the smaller prefix.
            microcompact_history_unlocked(offer_result_reader && !final_handoff, turn_callbacks.on_status_log);
            step = step_scope_unlocked();
            request.messages = conversation_.messages();
            request_history_size = conversation_.messages().size();
            if (turn_state->plan_handoff) turn_state->model = turn_state->plan_handoff->model();
            request.model = turn_state->model;
            request.effort = turn_effort(effort_level_, turn_callbacks);
            request.speed = speed_;
            if (turn_state->auto_turn &&
                auto_turn_coordinator_.decision(*turn_state->auto_turn).boost) {
              // Copy first: the returned view can reference request.effort's
              // own buffer when the selected effort already exceeds "high".
              request.effort =
                  std::string(BoostPipeline::reasoning_effort(request.effort));
            }
            if (turn_callbacks.max_tokens_override.has_value()) {
                request.max_tokens = turn_callbacks.max_tokens_override;
            }
            if (turn_callbacks.response_format_override.has_value()) {
                request.response_format = *turn_callbacks.response_format_override;
            }
            request.session_id = step->session.session_id;
            request.transport_turn_id = turn_state->transport_turn_id;
            {
                const auto identity = identity_.copy();
                request.subagent_label = identity.subagent_label;
                request.parent_thread_id = identity.parent_thread_id;
                request.parent_turn_id = identity.parent_turn_id;
                request.root_turn_id = identity.root_turn_id;
                // A delegated worker owns its conversation: it continues its
                // own thread and keeps its own prompt cache, never the ones of
                // the conversation that spawned it.
                request.conversation_scope = identity.scope_or(step->session.session_id);
                request.prompt_cache_key = identity.prompt_cache_key;
            }
            request.continuation_scope = request.conversation_scope;
            request.continue_open_turns = true;
            request.prompt_cache_scope =
                holds_user_conversation_ && step->session.delegation_depth == 0
                ? core::llm::PromptCacheScope::Conversation
                : core::llm::PromptCacheScope::Auxiliary;
            provider = turn_state->provider;
            advisor_refusal = turn_state->advisor_refusal;
            mode_snapshot = std::string(to_string(step->mode));
            // The turn's own provider and model decide whether the
            // checkpoint stands in for the summary.
            session_state_prompt = build_session_state_prompt(turn_state->provider, turn_state->model);
            task_state_prompt = prompt_task_state_unlocked();
            if (turn_state->auto_turn) {
              task_state_prompt +=
                  self->auto_turn_coordinator_.prompt_suffix(
                      *turn_state->auto_turn);
            }
            if (!turn_state->prompt_plan.has_value()) {
                auto plan = stable_prompt_plan_;
                turn_state->memory_entry_ids = stable_memory_entry_ids_;
                // Ordered stable -> dynamic (PromptPlan::append enforces it).
                // The summary precedes live task state so each protocol can
                // place its cache boundary without changing the plan itself.
                plan.append(core::context::ContextLayer{
                    .kind = core::context::ContextLayerKind::ConversationSummary,
                    .stability = core::context::PromptStability::Session,
                    .name = "conversation_summary",
                    .content = std::move(session_state_prompt),
                });
                plan.append(core::context::ContextLayer{
                    .kind = core::context::ContextLayerKind::ConversationState,
                    .stability = core::context::PromptStability::Dynamic,
                    .name = "conversation_state",
                    .content = std::move(task_state_prompt),
                });
                turn_state->prompt_plan = std::move(plan);
                // A conversation not told about its settings yet is told by
                // this prompt; later changes arrive as session updates.
                if (!announced_settings_.has_value()) {
                    announced_settings_ = prompt_settings_;
                }
            }
            request_memory_entry_ids = turn_state->memory_entry_ids;
            request.prompt_plan = *turn_state->prompt_plan;
            provider_name_snapshot = turn_state->provider_name;
        }
    }
    if (stale_turn) {
        done_callback();
        return;
    }
    const auto& step_session_context = step->session;
    follow_step_workspace(*turn_state, step_session_context);
    // A provider that records how the next answer is produced in the
    // conversation needs those items recorded where the change happened,
    // before the request goes out.
    if (!record_conversation_control_items(turn_state, request, provider)) {
        done_callback();
        return;
    }
    // The advisor a turn asked for and did not get: say so once, in the
    // conversation that asked. A delegated worker stays quiet.
    if (!advisor_refusal.empty() && step_session_context.delegation_depth == 0) {
        if (advisor_.first_report_of(advisor_refusal)) {
            const auto status = std::format("\n[Advisor: {}]\n", advisor_refusal);
            if (turn_callbacks.on_status_log) {
                turn_callbacks.on_status_log(status);
            } else {
                text_callback(status);
            }
        }
    }
    if (const auto invalid = core::llm::validate_tool_transcript(request.messages);
        invalid.has_value()) {
        text_callback(std::format(
            "\n[Internal history error: Filo blocked a malformed tool transcript before it reached the provider: {}]\n",
            invalid->reason));
        turn_failed_.store(true, std::memory_order_release);
        done_callback();
        return;
    }
    if (!provider) {
        text_callback("\n[Error: no active provider configured]\n");
        turn_failed_.store(true, std::memory_order_release);
        done_callback();
        return;
    }
    const auto context_before_edit = core::context::ContextWindowTracker::snapshot(
        request.messages, provider, request.model);
    // What this request carries, so the prompt size its response reports
    // calibrates later estimates for the same target.
    core::context::ContextMeasurement request_measurement{
        .estimated_tokens = context_before_edit.estimated_context_tokens,
        .anchor = core::llm::conversation::Anchor::of(request.messages),
    };
    if (SemanticHistoryEditor::should_edit(
            context_before_edit.estimated_context_tokens,
            static_cast<std::size_t>(std::max(0, context_before_edit.max_context_tokens)),
            !provider->capabilities().is_local
                && provider->prompt_cache_profile(request.model).remote(),
            static_cast<std::size_t>(std::max(0, request.max_tokens.value_or(0))))) {
        auto edited = SemanticHistoryEditor::edit(std::move(request.messages));
        if (edited.superseded_results > 0) {
            core::logging::debug(
                "[Agent] Semantic context edit removed {} chars from {} superseded tool results",
                edited.characters_removed,
                edited.superseded_results);
        }
        request.messages = std::move(edited.messages);
    }
    offer_tools(request, *turn_state, turn_callbacks, *step);

    // Messages from here on are this request's alone (ChatRequest::request_local_messages).
    const std::size_t conversation_messages = request.messages.size();
    if (turn_state->memory_disabled_for_turn) {
        request.messages.push_back(core::llm::Message{
            .role = "user",
            .content = "Memory writes failed repeatedly and memory is unavailable for the rest of this turn. "
                       "Continue the user's task using other tools if needed. Do not claim that a failed "
                       "memory update was saved; if the user explicitly requested it, report the failure.",
            .synthetic = true,
        });
    }

    if (budget_notice) {
        request.messages.push_back(core::llm::Message{
            .role = "user", .content = std::move(budget_notice->text), .synthetic = true});
        if (final_handoff && turn_callbacks.on_step_budget_event) {
            turn_callbacks.on_step_budget_event(StepBudgetEvent::Handoff);
        }
    }
    request.request_local_messages = request.messages.size() - conversation_messages;

    if (turn_callbacks.on_step_begin) {
        turn_callbacks.on_step_begin();
    }

    // The final handoff keeps the tools earlier steps offered, so the prompt
    // cache still holds, and rejects any call it makes instead.
    if (final_handoff) turn_callbacks.allow_tool_calls = false;
    if (!record_tool_declarations(turn_state, request, request_history_size, provider)) {
        done_callback();
        return;
    }

    {
        std::lock_guard lock(conversation_mutex_);
        // A final step that withholds tools does not take back what earlier
        // steps offered.
        if (!request.tools.empty()) {
            offered_tool_names_.clear();
            for (const auto& tool : request.tools) offered_tool_names_.push_back(tool.function.name);
        }
        // The gauge counts the tools from the request that offers them, not
        // from the first reply on.
        offered_tool_chars_ = core::context::ContextWindowTracker::tool_chars(request.tools);
        request_measurement.tool_tokens = offered_tool_tokens_unlocked(request.model);
        refresh_context_window_snapshot_unlocked();
        if (execution_journal_) {
            core::llm::ChatRequest context;
            context.model = request.model;
            context.effort = request.effort;
            context.max_tokens = request.max_tokens;
            for (const auto& message : request.messages)
                if (message.role == "system") context.messages.push_back(message);
            const bool new_session = journal_context_session_id_ != session_context_.session_id;
            // The system prompt changes far more often than the tool list,
            // so a record repeats the tools only when they changed.
            auto system = core::llm::Serializer::serialize(context);
            core::llm::ChatRequest tools_only;
            tools_only.tools = request.tools;
            auto tools = core::llm::Serializer::serialize(tools_only);
            // Which part of the prompt changed since the last request: the
            // evidence a prompt-cache miss is traced with.
            auto current = fingerprint(request, tools);
            const bool tools_changed = new_session || tools != journal_request_tools_;
            if (tools_changed || system != journal_request_context_) {
                std::string record;
                if (tools_changed) {
                    context.tools = request.tools;
                    record = core::llm::Serializer::serialize(context);
                } else {
                    record = system;
                    core::session::ExecutionJournal::add_member(record, R"("tools_unchanged":true)");
                }
                journal_unlocked("request_context", record);
                journal_request_context_ = std::move(system);
                journal_request_tools_ = std::move(tools);
                journal_context_session_id_ = session_context_.session_id;
            }
            journal_unlocked("request_prefix",
                             describe_prefix_change(
                                 new_session || !journal_request_fingerprint_
                                     ? nullptr : &*journal_request_fingerprint_,
                                 current));
            journal_request_fingerprint_ = std::move(current);
        }
    }

    // Shared so a provider whose cache a replay renews can keep the exact
    // request for refresh_prompt_cache_async without another copy.
    const auto shared_request =
        std::make_shared<const core::llm::ChatRequest>(std::move(request));
    // This request reads the cache itself, so the turn stops waiting.
    turn_cache_keeper().wait_ended();
    const auto stream = std::make_shared<ReplyStream>(self, ReplyStream::Step{
        .provider = provider,
        .provider_name = provider_name_snapshot,
        .request = shared_request,
        .started_at = std::chrono::system_clock::now(),
        .history_size = request_history_size,
        .measurement = request_measurement,
        .session_context = step_session_context,
        .turn_callbacks = turn_callbacks,
        .turn_state = turn_state,
        .text_callback = text_callback,
        .tool_callback = tool_callback,
        .done_callback = done_callback,
    });
    {
        std::lock_guard lock(steering_mutex_);
        active_stream_ = stream;
    }

    std::vector<std::string> recalled_memory_entry_ids;
    {
        std::lock_guard lock(conversation_mutex_);
        if (!turn_state->memory_recall_recorded
            && !request_memory_entry_ids.empty()) {
            turn_state->memory_recall_recorded = true;
            recalled_memory_entry_ids = std::move(request_memory_entry_ids);
        }
    }
    if (!recalled_memory_entry_ids.empty()) {
        std::string recall_error;
        if (!memory_system_->record_prompt_recall(
                step_session_context, recalled_memory_entry_ids, &recall_error)) {
            core::logging::warn(
                "[Memory] Could not record prompt recall metadata: {}", recall_error);
        }
    }

    try {
        provider->stream_response(*shared_request, [stream](const core::llm::StreamChunk& chunk) {
            stream->on_chunk(chunk);
        });
    } catch (const std::exception& e) {
        core::logging::error("Provider threw before streaming started: {}", e.what());
        stream->on_chunk(core::llm::StreamChunk::make_error(
            std::string("\n[Provider startup error: ") + e.what() + "]"));
    } catch (...) {
        core::logging::error("Provider threw before streaming started: unknown exception");
        stream->on_chunk(core::llm::StreamChunk::make_error(
            "\n[Provider startup error: unknown exception]"));
    }
    // No provider lock is held any more: a continuation the reply asked for
    // may re-enter the provider.
    stream->stream_returned();
}

// ---------------------------------------------------------------------------
// Session persistence helpers
// ---------------------------------------------------------------------------

std::vector<core::llm::Message> Agent::get_history() const {
    std::lock_guard lock(conversation_mutex_);
    std::vector<core::llm::Message> result;
    result.reserve(conversation_.messages().size());
    for (const auto& msg : conversation_.messages()) {
        if (msg.role != "system") result.push_back(msg);
    }
    // Keep snapshots safe even when a caller supplied legacy history through
    // an out-of-band path. Normal streamed turns are normalized before their
    // assistant message enters history.
    static_cast<void>(core::llm::repair_tool_transcript(result));
    // Session snapshots must always be replayable. While tools are running,
    // the live history temporarily ends at an assistant tool-use message; save
    // only the last complete prefix. The same rule prevents legacy corruption
    // from being persisted again.
    if (const auto invalid = core::llm::validate_tool_transcript(result);
        invalid.has_value()) {
        result.resize(invalid->message_index);
    }
    return result;
}

bool Agent::append_history_message(core::llm::Message message) {
    message.tool_preview = {};
    sanitize_tool_arguments(message);
    if (message.role == "assistant") {
        const auto discarded = core::llm::discard_non_replayable_tool_calls(
            message.tool_calls);
        if (discarded > 0) {
            core::logging::warn(
                "Discarded {} non-replayable tool call(s) appended outside an agent turn.",
                discarded);
        }
    }
    std::lock_guard lock(conversation_mutex_);
    if (turn_in_progress_.load(std::memory_order_acquire)) {
        core::logging::warn(
            "Ignored out-of-band history append while an agent turn was active.");
        return false;
    }
    ensure_system_prompt();
    if (message.role.empty()) {
        message.role = "user";
    }
    append_unlocked(std::move(message));
    mark_stable_prompt_prefix_dirty();
    refresh_context_window_snapshot_unlocked();
    return true;
}

void Agent::load_history(std::vector<core::llm::Message> messages,
                         const std::string &context_summary,
                         const std::string &mode,
                         HistoryLoad kind) {
  if (kind == HistoryLoad::Resume && execution_journal_) {
    const auto context = session_context_snapshot();
    const auto root = core::changes::RecoveryStore::session_root(
        execution_journal_->path_for(context.session_id), context.session_id);
    std::vector<std::string> attached;
    for (const auto& message : messages) if (!message.turn_changes.recovery_path.empty())
        attached.push_back(message.turn_changes.recovery_path);
    auto recovered = core::changes::TurnRecovery::pending(root, context.workspace_view().primary(), *skill_manager_.mutation_gate(), attached,
        [context](const std::filesystem::path& path) {
            return !core::tools::detail::check_workspace_access(path, path.string(), context);
        });
    if (!recovered) {
      messages.push_back({.role = "assistant", .content = "Interrupted workspace recovery requires attention: " + recovered.error()});
    } else for (auto& changes : *recovered) {
      changes.id = core::utils::random_uuid_v4();
      messages.push_back({.role = "assistant",
          .content = "Recovered the file inventory of an interrupted turn. Review /changes before using /revert. "
                     "These are observed changes; any earlier verification must be run again.",
          .turn_changes = std::move(changes)});
    }
  }
  // Normalize the caller-owned snapshot before taking the history lock. The
  // input is local to this call, so JSON parsing does not need shared state.
  for (auto& message : messages) {
    sanitize_tool_arguments(message);
    // A fork can inherit the parent's messages but not its result store.
    if (kind == HistoryLoad::Resume) message.tool_preview = {};
  }
  const auto repair = core::llm::repair_tool_transcript(messages);
  if (repair.removed_calls > 0) {
    core::logging::warn(
        "Repaired saved tool transcript by removing {} non-replayable tool call(s), {} paired result(s), and {} empty assistant message(s).",
        repair.removed_calls,
        repair.removed_results,
        repair.removed_empty_messages);
  }

  std::shared_ptr<core::llm::LLMProvider> provider_to_reset;
  {
    std::lock_guard lock(conversation_mutex_);
    // A set-aside conversation comes back with the values its scripts stored.
    if (kind == HistoryLoad::Resume) tool_dispatcher_.clear_scripts();
    current_mode_ = agent_mode_from_string(mode);
    recent_files_.reset(messages, session_context_);
    forget_announced_context_unlocked();
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
      if (!is_repository_context_message(*it))
        continue;
      if (const auto state = decode_repository_context_state(it->input_text)) {
        project_facts_snapshot_ = core::context::ProjectFactsSnapshot{
            .status = state->first,
            .tree = state->second,
        };
      }
      break;
    }
    loop_breaker_.reset();
    orchestrator_.clear_sessions();
    reset_efficiency_tracking_unlocked();
    // A replaced conversation has its own cache; a resumed one is re-seeded by
    // restore_prompt_cache_activity once its last activity is known.
    prompt_cache_.reset();
    provider_to_reset = provider_;

    // Remove any stale system message — ensure_system_prompt() inserts a fresh
    // one.
    std::erase_if(messages,
                  [](const core::llm::Message &m) { return m.role == "system"; });
    if (const auto invalid = core::llm::validate_tool_transcript(messages);
        invalid.has_value()) {
      core::logging::warn(
          "Truncated malformed saved tool transcript at history index {}: {}",
          invalid->message_index, invalid->reason);
      messages.resize(invalid->message_index);
    }
    if (execution_journal_ && kind != HistoryLoad::Resume) {
      // A review unit swaps the conversation out and back once per group. The
      // swapped messages are already in the journal, so copying them on every
      // swap only multiplied its size; markers keep the sequence readable.
      core::utils::JsonWriter event;
      {
        auto object = event.object();
        event.kv_num("messages_before", std::ranges::count_if(conversation_.messages(),
            [](const core::llm::Message& m) { return m.role != "system"; })).comma();
        event.kv_num("messages_after", messages.size());
      }
      journal_unlocked(kind == HistoryLoad::Detach ? "detach" : "reattach", event.view());
    } else if (execution_journal_) {
      // A journal that already holds this session recorded its messages as
      // they were made, so a resume names how many it restored instead of
      // copying the whole conversation again (measured ~600 KB a resume).
      const bool recorded = execution_journal_->has_records(session_context_.session_id);
      core::utils::JsonWriter event;
      {
        auto object = event.object();
        event.kv_str("context_summary", context_summary).comma();
        event.kv_str("working_dir", session_context_.workspace_view().primary().string()).comma();
        event.kv_str("origin", "resume_snapshot").comma();
        if (recorded) {
          event.kv_num("message_count", messages.size()).comma();
          event.kv_str("messages_in", "journal");
        } else {
          event.key("messages");
          auto array = event.array();
          bool first = true;
          for (const auto& message : messages) {
            if (!first) event.comma();
            first = false;
            event.raw(core::session::ExecutionJournal::message_payload(message));
          }
        }
      }
      journal_unlocked("resume", event.view());
    }
    conversation_.replace(std::move(messages), context_summary);
    calibration_restore_pending_ = true;
    offered_tool_chars_.reset();
    refresh_stable_prompt_state_unlocked();
  }
  if (provider_to_reset) {
    provider_to_reset->reset_conversation_state();
  }
}

std::string Agent::get_mode() const {
    std::lock_guard lock(conversation_mutex_);
    return std::string(to_string(current_mode_));
}

std::string Agent::get_context_summary() const {
    std::lock_guard lock(conversation_mutex_);
    return conversation_.summary();
}

core::context::ContextWindowSnapshot Agent::context_window_snapshot() const {
    std::lock_guard lock(conversation_mutex_);
    return context_window_snapshot_;
}

std::string Agent::get_active_model_name() const {
    std::lock_guard lock(conversation_mutex_);
    return active_model_;
}

void Agent::set_tool_selection(core::tools::ToolSelection selection) {
    std::lock_guard lock(conversation_mutex_);
    if (selection == tool_selection_) return;
    tool_selection_ = std::move(selection);
    // The prompt names tools (subagents, memory, the shell rule).
    stable_prompt_prefix_dirty_ = true;
}

void Agent::apply_tool_setting(const core::config::AppConfig& app_config) {
    set_tool_selection(core::tools::ToolSelection::from_setting(app_config.builtin_tools));
}

core::tools::ToolSelection Agent::tool_selection() const {
    std::lock_guard lock(conversation_mutex_);
    return tool_selection_;
}

void Agent::set_effort_level(std::string effort) {
    std::lock_guard lock(conversation_mutex_);
    std::erase_if(effort, [](unsigned char ch) {
        return std::isspace(ch);
    });
    std::ranges::transform(effort, effort.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    effort_level_ = std::move(effort);
}

std::string Agent::get_effort_level() const {
    std::lock_guard lock(conversation_mutex_);
    return effort_level_;
}

void Agent::set_speed(std::optional<core::llm::Speed> speed) {
    std::lock_guard lock(conversation_mutex_);
    if (speed != speed_) last_speed_.reset();
    speed_ = speed;
}

std::optional<core::llm::Speed> Agent::speed() const {
    std::lock_guard lock(conversation_mutex_);
    return speed_;
}

Agent::SpeedStatus Agent::speed_status() const {
    std::lock_guard lock(conversation_mutex_);
    return {.requested = speed_, .last = last_speed_};
}

core::session::SessionEfficiencyDecision Agent::current_efficiency_decision_unlocked() const {
    return efficiency_controller_.current_decision();
}

void Agent::reset_efficiency_tracking_unlocked() {
    efficiency_controller_.reset();
}

void Agent::run_efficiency_rotation_if_needed(double min_context_utilization_for_rotation) {
    std::function<void(const core::session::SessionEfficiencyDecision&)> efficiency_fn;
    core::session::SessionEfficiencyDecision efficiency_decision;
    {
        std::lock_guard lock(conversation_mutex_);
        efficiency_decision = current_efficiency_decision_unlocked();
        efficiency_fn = efficiency_decision_fn_;
    }
    const double min_context_utilization = sanitize_context_utilization_threshold(
        min_context_utilization_for_rotation);
    if (efficiency_decision.context_utilization < min_context_utilization) {
        return;
    }
    if (efficiency_decision.action == core::session::SessionEfficiencyDecision::Action::Rotate
        && efficiency_fn) {
        efficiency_fn(efficiency_decision);
    }
}

std::optional<std::string> Agent::note_argument_validation_failure(
    const std::string& tool_name,
    const core::tools::ToolDefinition& definition,
    const core::tools::schema::ArgumentIssue& issue,
    const std::string& failed_arguments,
    TurnState& turn_state) {
    // Bookkeeping first: a second distinct failure for the same tool within
    // one step makes the correction ambiguous and suppresses learning.
    {
        std::lock_guard lock(turn_state.recovery_mutex);
        auto& pending = turn_state.pending_validation_recoveries;
        const auto it = pending.find(tool_name);
        if (it != pending.end() && it->second.step == turn_state.steps_taken) {
            it->second.ambiguous = true;
        } else {
            pending.insert_or_assign(tool_name, PendingValidationRecovery{
                .issue = issue,
                .failed_arguments = failed_arguments,
                .step = turn_state.steps_taken,
                .ambiguous = false,
            });
        }
    }

    // A proven cross-session lesson outranks on-the-spot deduction.
    const auto key = recovery::make_key(tool_name, definition, issue);
    if (auto remembered = memory_system_->tool_recovery().recall(key)) {
        return remembered;
    }
    if (auto deduced = recovery::advise(issue, definition)) {
        return deduced->instruction;
    }
    return std::nullopt;
}

void Agent::apply_tool_recovery_outcome(const core::llm::ToolCall& call,
                                        const core::tools::ToolDefinition& definition,
                                        TurnState& turn_state,
                                        bool executed_ok,
                                        std::string& result) {
    if (!executed_ok) {
        // Surface lessons already proven for this tool contract so the model
        // gets them with the failing result itself.
        const std::vector<std::string> hints =
            memory_system_->tool_recovery().recall_runtime_hints(
                call.function.name,
                recovery::schema_fingerprint(definition));
        if (!hints.empty()) {
            std::string joined;
            for (std::size_t i = 0; i < hints.size(); ++i) {
                if (i > 0) joined += ' ';
                joined += hints[i];
            }
            result = recovery::augment_error_payload(result, joined);
        }
        std::lock_guard lock(turn_state.recovery_mutex);
        auto& pending = turn_state.pending_runtime_recoveries;
        const auto it = pending.find(call.function.name);
        if (it != pending.end() && it->second.step == turn_state.steps_taken) {
            // Another call to this tool already failed in this model step.
            // The last finisher is not a privileged candidate.
            it->second.ambiguous = true;
        } else {
            pending.insert_or_assign(
                call.function.name,
                PendingRuntimeRecovery{
                    .failed_arguments = call.function.arguments,
                    .step = turn_state.steps_taken,
                    .ambiguous = false,
                });
        }
        return;
    }

    // Success closes the fail→success observation loop for this tool. An
    // observation only counts while it is recent: pairing a failure with a
    // success many steps later would attribute an unrelated call's arguments
    // to the earlier mistake and manufacture a bogus lesson.
    const int current_step = turn_state.steps_taken;
    const auto is_fresh = [current_step](int observed_step) {
        return current_step - observed_step
            <= recovery::kMaxObservationStepDistance;
    };

    std::optional<PendingValidationRecovery> pending_validation;
    std::optional<PendingRuntimeRecovery> pending_runtime;
    {
        std::lock_guard lock(turn_state.recovery_mutex);
        if (const auto it =
                turn_state.pending_validation_recoveries.find(call.function.name);
            it != turn_state.pending_validation_recoveries.end()) {
            if (is_fresh(it->second.step)) {
                pending_validation = it->second;
            }
            turn_state.pending_validation_recoveries.erase(it);
        }
        if (const auto it =
                turn_state.pending_runtime_recoveries.find(call.function.name);
            it != turn_state.pending_runtime_recoveries.end()) {
            // A same-step success is a sibling, not a correction. Leave the
            // failure so a later model step can close the loop; drop only
            // stale observations.
            if (is_fresh(it->second.step) && current_step > it->second.step) {
                pending_runtime = it->second;
                turn_state.pending_runtime_recoveries.erase(it);
            } else if (!is_fresh(it->second.step)) {
                turn_state.pending_runtime_recoveries.erase(it);
            }
        }
    }

    if (pending_validation.has_value() && !pending_validation->ambiguous) {
        if (auto lesson = recovery::derive_validation_lesson(
                call.function.name,
                definition,
                pending_validation->issue,
                pending_validation->failed_arguments,
                call.function.arguments)) {
            memory_system_->tool_recovery().record(*lesson);
        }
    }
    if (pending_runtime.has_value() && !pending_runtime->ambiguous) {
        if (auto lesson = recovery::derive_runtime_lesson(
                call.function.name,
                definition,
                pending_runtime->failed_arguments,
                call.function.arguments)) {
            memory_system_->tool_recovery().record(*lesson);
        }
    }
}

void Agent::take_next_step(std::function<void(const std::string&)> text_callback,
                           std::function<void(const std::string&, const std::string&)> tool_callback,
                           std::function<void()> done_callback,
                           TurnCallbacks turn_callbacks,
                           std::shared_ptr<TurnState> turn_state) {
    if (turn_state->provider && turn_state->provider->capabilities().supports_mid_turn_compaction
        && compact_then_step(CompactionTrigger::WhenDue, text_callback, tool_callback,
                             done_callback, turn_callbacks, turn_state)) {
        return;
    }
    step(std::move(text_callback), std::move(tool_callback), std::move(done_callback),
         std::move(turn_callbacks), std::move(turn_state));
}

bool Agent::compact_then_step(CompactionTrigger trigger,
                              std::function<void(const std::string&)> text_callback,
                              std::function<void(const std::string&, const std::string&)> tool_callback,
                              std::function<void()> done_callback,
                              TurnCallbacks turn_callbacks,
                              std::shared_ptr<TurnState> turn_state,
                              std::function<void()> not_compacted) {
    auto self = shared_from_this();
    return check_auto_compact(
        turn_callbacks.on_status_log,
        [self, text_callback, tool_callback, done_callback, turn_callbacks, turn_state,
         not_compacted](bool compacted) {
            if (!self->is_turn_current(turn_state) || self->is_stop_requested()) {
                done_callback();
                return;
            }
            if (!compacted && not_compacted) {
                not_compacted();
                return;
            }
            if (compacted) turn_state->prompt_plan.reset();
            self->step(text_callback, tool_callback, done_callback, turn_callbacks, turn_state);
        },
        trigger);
}

bool Agent::check_auto_compact(std::function<void(const std::string&)> status_log_callback,
                               std::function<void(bool)> finished_callback,
                               CompactionTrigger trigger,
                               std::size_t incoming_tokens) {
    return compaction_.compact_if_due(trigger, incoming_tokens,
                                      {.on_status = std::move(status_log_callback),
                                       .on_finished = std::move(finished_callback)});
}

void Agent::update_session_context(std::function<void(core::context::SessionContext&)> modifier) {
    if (!modifier) {
        return;
    }
    std::lock_guard lock(conversation_mutex_);
    modifier(session_context_);
    mark_stable_prompt_prefix_dirty();
}

} // namespace core::agent
