#pragma once

#include "Agent.hpp"
#include "SubagentEvents.hpp"

#include <chrono>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::tools {
class ToolManager;
}

namespace core::session {
class SessionStatsRegistry;
}

namespace core::memory {
class MemorySystem;
}

namespace core::scm {
class WorkspaceLeaseRegistry;
}

namespace core::agent {

class DelegatedAgentRunner {
public:
    using PermissionCheck = std::function<bool(std::string_view, std::string_view)>;
    using EventCallback = std::function<void(const SubagentEvent&)>;

    struct ResumeState {
        std::vector<core::llm::Message> messages;
        std::string context_summary;
        std::string mode;
    };

    struct Request {
        std::shared_ptr<core::llm::LLMProvider> provider;
        std::string provider_name = {};
        core::tools::ToolManager& tool_manager;
        core::context::SessionContext session_context;
        std::string mode = "BUILD";
        std::string model;
        std::optional<core::llm::ResponseFormat> response_format = {};
        std::vector<std::string> allowed_tools = {};
        int max_steps = 0;
        std::string prompt;
        std::string worker_name = {};
        std::string worker_description = {};
        std::string worker_prompt = {};
        /// The conversation the worker is spawned from. The endpoint is told
        /// which thread owns it.
        std::string parent_conversation_scope = {};
        /// The turn that spawns the worker, and the first turn of the tree it
        /// belongs to. The endpoint is told which turn owns it.
        std::string parent_turn_id = {};
        std::string root_turn_id = {};
        std::string task_id = {};
        std::string task_description = {};
        std::string parent_tool_call_id = {};
        std::optional<ResumeState> resume_state = {};
        /// Shared metrics registry of the parent execution root; subagent
        /// accounting flows into it instead of a private registry.
        std::shared_ptr<core::session::SessionStatsRegistry> session_stats_registry = {};
        /// Repository lease scope shared with the parent agent.
        std::shared_ptr<core::scm::WorkspaceLeaseRegistry> workspace_leases = {};
        /// Parent memory substrate. When empty the runner builds one from
        /// config so standalone TaskService callers keep working.
        std::shared_ptr<core::memory::MemorySystem> memory_system = {};
        /// Parent turn's file-change tracker. When set the worker records into
        /// it and publishes nothing of its own, so its edits appear in the
        /// summary of the turn that spawned it.
        std::shared_ptr<core::changes::TurnChangeTracker> change_tracker = {};
        std::chrono::milliseconds timeout = std::chrono::minutes(30);
        std::function<void(const std::shared_ptr<core::agent::Agent>&)> on_agent_ready = {};
        std::function<bool()> cancellation_requested = {};
        PermissionCheck permission_check = {};
        EventCallback on_event = {};
        std::string effort = {};
        /// The advisor the worker consults. A worker inherits the parent's
        /// advisor and applies the same pairing check against its own model.
        std::string advisor = {};
        std::shared_ptr<core::session::ExecutionJournal> execution_journal = {};
        // Resources such as fan-out slots belong to the invocation, including
        // the time a cancelled provider takes to actually return.
        std::shared_ptr<void> execution_lease = {};
        /// Fresh-context worker: the parent's project instructions (AGENTS.md
        /// and friends), skill catalog and memories are left out of its
        /// prompt, and it neither recalls nor records memories. Files stay
        /// readable through tools; only what is put in front of it changes.
        bool isolated_context = false;
        /// resume_state holds the spawning agent's conversation, not this worker's.
        bool forked_context = false;
        /// A task worker: its prompt carries worker_completion::rules(), and
        /// when it answers with steps to spare it is asked once to check its
        /// report against the task before the report goes back.
        bool completion_check = false;
    };

    struct Result {
        enum class StopReason { Completed, StepLimit, Interrupted, Failed, Cancelled, TimedOut };
        StopReason stop_reason = StopReason::Interrupted;
        std::string final_text;
        std::string streamed_text;
        std::string context_summary;
        std::vector<core::llm::Message> history;
        /// What the provider reported about rate limits on the worker's last
        /// turn, once the run has settled: nullopt when it reported nothing
        /// (a transport failure), so an older report or a quota read is never
        /// taken for this run's.
        std::optional<core::llm::protocols::RateLimitInfo> rate_limit;
        int steps = 0;
        int tool_calls_total = 0;
        int tool_calls_success = 0;
        /// The tools the worker's requests offered it (Agent::offered_tool_names).
        std::vector<std::string> offered_tools;
        /// The worker called a tool in this run or in an earlier one it resumed.
        bool called_tools = false;
        /// A worker stopped by its step budget said its handoff answers the
        /// whole task (worker_completion::read_handoff).
        bool covered = false;
        // A cancelled/non-cooperative provider can outlive the result. Callers
        // must not resume that mutable worker until its invocation has settled.
        std::shared_future<void> settled;

        /// The invocation has ended: its provider no longer runs for it.
        [[nodiscard]] bool has_settled() const {
            return !settled.valid()
                || settled.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready;
        }
        [[nodiscard]] bool timed_out() const noexcept { return stop_reason == StopReason::TimedOut; }
        [[nodiscard]] bool cancelled() const noexcept { return stop_reason == StopReason::Cancelled; }
        [[nodiscard]] std::string_view status() const noexcept {
            switch (stop_reason) {
                case StopReason::Completed: return "completed";
                case StopReason::StepLimit: return covered ? "completed" : "partial";
                case StopReason::Interrupted: return "partial";
                case StopReason::Cancelled: return "cancelled";
                case StopReason::Failed:
                case StopReason::TimedOut: return "failed";
            }
            return "failed";
        }
        [[nodiscard]] std::string_view reason() const noexcept {
            switch (stop_reason) {
                case StopReason::Completed: return "completed";
                case StopReason::StepLimit: return "step_limit";
                case StopReason::Interrupted: return "interrupted";
                case StopReason::Cancelled: return "cancelled";
                case StopReason::Failed: return "error";
                case StopReason::TimedOut: return "timeout";
            }
            return "error";
        }
    };

    [[nodiscard]] static Result run(Request request);
};

} // namespace core::agent
