#pragma once

/**
 * @file ToolDispatcher.hpp
 * @brief Runs a tool call that cleared every gate, wherever the tool lives.
 *
 * Most tools live in the ToolManager's registry. The rest belong to the
 * conversation: delegated tasks, todos, stored results, `exec` scripts, the
 * advisor Filo hosts, Codex's web.run, sleeping, messages to the user, the
 * plan handoff and review. The dispatcher knows each one's contract and how
 * to run it. What it needs of the conversation comes through
 * ToolConversation, and what a call needs of its turn through ToolCallScope,
 * so it never depends on the Agent.
 */

#include "ToolApproval.hpp"
#include "SubagentEvents.hpp"
#include "../context/SessionContext.hpp"
#include "../llm/Advisor.hpp"
#include "../llm/Models.hpp"
#include "../tools/AskUserQuestionTool.hpp"
#include "../tools/ExecTool.hpp"
#include "../tools/Tool.hpp"

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace core::budget {
class BudgetTracker;
}
namespace core::changes {
class TurnChangeTracker;
}
namespace core::memory {
class MemorySystem;
}
namespace core::power {
class WakeHold;
}
namespace core::session {
class ExecutionJournal;
class SessionStatsRegistry;
}
namespace core::tools {
class ToolManager;
class TodoTool;
class ReadToolResultTool;
}

namespace core::agent {

class PlanHandoff;
class RecentFiles;
class ScriptToolHost;
class SubagentOrchestrator;
class ToolPermissions;

/// The conversation as it stands: what a worker forks and an advisor reads.
struct ConversationSnapshot {
    std::shared_ptr<const std::vector<core::llm::Message>> history;
    std::string summary;
};

/// Codex's web.run, as this conversation's model is offered it.
struct WebRunOffer {
    std::string model;
    /// The model may send `literature_search_query`.
    bool literature_search = false;
};

/// What running a tool needs of the conversation it runs in.
class ToolConversation {
public:
    virtual ~ToolConversation() = default;

    [[nodiscard]] virtual core::context::SessionContext session_context() const = 0;
    [[nodiscard]] virtual ConversationSnapshot snapshot() const = 0;
    /// The scope the provider keeps this conversation's threads and cache
    /// under; empty when the session id serves.
    [[nodiscard]] virtual std::string conversation_scope() const = 0;
    [[nodiscard]] virtual std::string prompt_cache_key() const = 0;
    /// The turn at the root of the tree of delegated work this one belongs to.
    [[nodiscard]] virtual std::string root_turn_id() const = 0;
    /// Empty when the model is not offered web.run.
    [[nodiscard]] virtual std::optional<WebRunOffer> web_run_offer() const = 0;
    /// The conversation tail web.run sends beside the commands.
    [[nodiscard]] virtual std::string web_run_input() const = 0;
    /// A message for the turn arrived, or the turn stopped: a sleep ends.
    [[nodiscard]] virtual bool sleep_interrupted() const = 0;
    /// What delegated workers share with this conversation.
    [[nodiscard]] virtual std::shared_ptr<core::memory::MemorySystem> memory_system() const = 0;
    [[nodiscard]] virtual std::shared_ptr<core::session::ExecutionJournal> execution_journal() const = 0;
    /// Reviews the workspace: the `review` tool.
    [[nodiscard]] virtual std::string review(std::string_view arguments,
                                             const std::function<bool()>& cancelled) = 0;
};

/// The turn's gates, which a script's nested calls pass as a direct call does.
struct NestedCallGates {
    std::function<ToolApproval(const core::llm::ToolCall&, bool preapproved)> approve;
    std::function<void(const core::llm::ToolCall&)> on_start;
    std::function<void(const core::llm::ToolCall&)> on_running;
    /// The call ran: the turn observes the result and runs PostToolUse hooks.
    std::function<void(const core::llm::ToolCall&,
                       const std::optional<core::tools::ToolDefinition>&,
                       const core::llm::Message&)> on_result;
    std::function<void(const core::llm::ToolCall&, const core::llm::Message&)> on_finish;
};

/// Everything an approved tool call needs to run, besides itself.
struct ToolCallScope {
    core::context::SessionContext session_context;
    std::shared_ptr<core::llm::LLMProvider> provider;
    std::string provider_name;
    std::string model;
    std::string parent_mode;
    std::string effort;
    /// The conversation before the batch, when a call of it forks or reads
    /// it; a script's call reads it when it runs.
    std::shared_ptr<const std::vector<core::llm::Message>> parent_history;
    std::string parent_summary;
    /// The turn the call belongs to, as the provider knows it.
    std::string turn_id;
    /// Where the turn records the files it changes.
    std::shared_ptr<core::changes::TurnChangeTracker> change_tracker;
    /// Keeps the computer awake while the call runs.
    std::weak_ptr<core::power::WakeHold> wake;
    /// The turn's advisor, and its consultations so far, shared by parallel calls.
    std::optional<core::llm::AdvisorBinding> advisor;
    std::atomic<int>* advisor_consultations = nullptr;
    /// Set when the turn's model plans for a cheaper one.
    PlanHandoff* plan_handoff = nullptr;
    std::function<void(const SubagentEvent&)> on_subagent_event;
    std::function<void(core::tools::QuestionRequest)> on_async_question;
    /// The request the step answered: its tools are all a script may call.
    std::shared_ptr<const core::llm::ChatRequest> request;
    NestedCallGates nested;
    std::function<bool()> cancelled;
    /// Shows the user text in the turn's transcript.
    std::function<void(const std::string&)> show_user;
};

class ToolDispatcher {
public:
    /// The tools the conversation serves besides the registry, and the
    /// services they report to.
    struct Services {
        core::tools::ToolManager& registry;
        SubagentOrchestrator& orchestrator;
        core::tools::TodoTool& todos;
        core::tools::ReadToolResultTool& stored_results;
        ToolPermissions& permissions;
        /// Notes the files successful calls used, for compaction.
        RecentFiles& recent_files;
        std::shared_ptr<core::session::SessionStatsRegistry> session_stats;
        core::budget::BudgetTracker* budget_tracker = nullptr;
    };

    ToolDispatcher(Services services, ToolConversation& conversation);
    ~ToolDispatcher();
    ToolDispatcher(const ToolDispatcher&) = delete;
    ToolDispatcher& operator=(const ToolDispatcher&) = delete;

    /// The argument contract of @p name, wherever the tool is served.
    [[nodiscard]] std::optional<core::tools::ToolDefinition> definition(const std::string& name) const;
    /// `exec`, and `wait` when no real tool has that name: the harness a
    /// script model is shown instead of the tools its script calls.
    [[nodiscard]] bool is_script_harness(const std::string& name) const;

    /// Runs @p call and notes the files it used when it succeeded. Every call
    /// passes here, a script's own calls included.
    [[nodiscard]] std::string dispatch(const core::llm::ToolCall& call, const ToolCallScope& scope);

    /// The images @p call_id's script attached, handed over once.
    [[nodiscard]] std::vector<core::llm::ContentPart> take_script_media(const std::string& call_id);
    /// The conversation was replaced: images no result took are dropped and,
    /// with @p forget_script_values, what its scripts stored.
    void conversation_replaced(bool forget_script_values);

private:
    [[nodiscard]] std::string execute(const core::llm::ToolCall& call, const ToolCallScope& scope);
    [[nodiscard]] std::string delegate(const core::llm::ToolCall& call, const ToolCallScope& scope);
    [[nodiscard]] std::string sleep(std::string_view arguments, const ToolCallScope& scope);
    [[nodiscard]] std::string message_user(const core::llm::ToolCall& call, const ToolCallScope& scope);
    [[nodiscard]] std::string consult_advisor(const core::llm::ToolCall& call, const ToolCallScope& scope);
    [[nodiscard]] std::string run_web_run(const core::llm::ToolCall& call, const ToolCallScope& scope);
    [[nodiscard]] std::string run_script(const core::llm::ToolCall& call, const ToolCallScope& scope);
    [[nodiscard]] std::string resume_script(const core::llm::ToolCall& call, const ToolCallScope& scope);
    [[nodiscard]] ScriptToolHost script_host(const ToolCallScope& scope);
    [[nodiscard]] std::string keep_script_media(const core::llm::ToolCall& call,
                                                core::tools::ToolScriptOutcome outcome);
    [[nodiscard]] core::tools::ToolInvocationContext invocation_context(
        const core::llm::ToolCall& call, const ToolCallScope& scope) const;

    Services services_;
    ToolConversation& conversation_;
    /// Running exec cells, and what `store()` keeps between this
    /// conversation's scripts.
    core::tools::ToolScriptSession scripts_;
    /// Images a script attached, until its call's result message takes them.
    std::mutex script_media_mutex_;
    std::unordered_map<std::string, std::vector<core::llm::ContentPart>> script_media_;
};

} // namespace core::agent
