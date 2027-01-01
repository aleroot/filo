#pragma once

#include "../config/ModelChain.hpp"
#include "../context/SessionContext.hpp"
#include "../llm/LLMProvider.hpp"
#include "../llm/Models.hpp"
#include "../tools/ToolManager.hpp"
#include "SubagentEvents.hpp"

#include <atomic>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <semaphore>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace core::config {
struct AppConfig;
}

namespace core::session {
class ExecutionJournal;
class SessionStatsRegistry;
}

namespace core::changes {
class TurnChangeTracker;
}

namespace core::scm {
class WorkspaceLeaseRegistry;
}

namespace core::memory {
class MemorySystem;
}

namespace core::agent {

struct AgentDefinition;

class SubagentOrchestrator {
public:
    static constexpr std::string_view kTaskToolName = "task";
    /// Workers one agent runs at once (codex-rs DEFAULT_AGENT_MAX_THREADS).
    static constexpr std::ptrdiff_t kMaxParallelSubagents = 6;
    /// Subagent levels below the top-level agent. A worker at this depth is
    /// refused the task tool, which bounds profiles that may delegate
    /// (allow_task_tool) from recursing without end.
    static constexpr int kMaxDelegationDepth = 3;

    struct RunContext {
        std::string active_provider_name = {};
        std::string active_model;
        std::string parent_mode;
        /// The conversation the worker is spawned from. The endpoint is told
        /// which thread owns the worker it serves.
        std::string parent_conversation_scope = {};
        /// The turn that spawns the worker, and the first turn of the tree it
        /// belongs to. The endpoint is told which turn owns the worker.
        std::string parent_turn_id = {};
        std::string root_turn_id = {};
        const core::context::SessionContext& session_context;
        std::function<bool(const std::string&, const std::string&)> permission_check;
        std::string parent_tool_call_id = {};
        std::function<void(const SubagentEvent&)> on_subagent_event = {};
        /// Polled by DelegatedAgentRunner while the worker runs; returning
        /// true cancels the delegated task (e.g. parent agent stop request).
        std::function<bool()> cancellation_requested = {};
        /// Shared memory substrate of the parent agent. Subagents learn into
        /// the same stores rather than constructing a second copy.
        std::shared_ptr<core::memory::MemorySystem> memory_system = {};
        std::shared_ptr<core::session::ExecutionJournal> execution_journal = {};
        /// Parent turn's file-change tracker. A worker records into it so its
        /// edits land in the summary of the turn that spawned it; when empty
        /// the worker tracks only itself and reports nothing.
        std::shared_ptr<core::changes::TurnChangeTracker> change_tracker = {};
        std::string effort = {};
        /// The advisor the parent conversation runs. A worker inherits it and
        /// applies the same pairing check against its own model.
        std::string advisor = {};
        /// The spawning conversation; a new worker forks it (fork_parent_history).
        std::shared_ptr<const std::vector<core::llm::Message>> parent_history = {};
        std::string parent_context_summary = {};
    };

    struct ExecutionRequest {
        std::string_view worker;
        std::string_view worker_label = "worker";
        std::string_view parent_mode;
        std::shared_ptr<core::llm::LLMProvider> inherited_provider = {};
        std::string_view inherited_provider_name = {};
        std::string_view inherited_model;
        bool prefer_inherited_provider = false;
        std::string_view provider_override = {};
        std::string_view model_override = {};
        /// Replaces the profile's `reasoning_effort` when set (a chain
        /// candidate's own).
        std::optional<std::string> effort_override = std::nullopt;
        std::optional<int> max_steps_override = std::nullopt;
        /// Workspace whose agent definition files (agents/*.md) are offered
        /// as profiles, i.e. the session's ordered roots; empty = only the
        /// user's own definitions.
        std::vector<std::filesystem::path> workspace_roots = {};
    };

    struct ExecutionPlan {
        std::string worker_name;
        std::string worker_description;
        std::string worker_prompt;
        std::shared_ptr<core::llm::LLMProvider> provider;
        std::string provider_name;
        std::string model_name;
        /// The profile's `reasoning_effort` ("" = the model's default); unset
        /// runs the worker at the parent turn's effort.
        std::optional<std::string> effort;
        std::optional<core::llm::ResponseFormat> response_format;
        std::vector<core::llm::Tool> tools;
        bool allow_task_tool = false;
        bool read_only = false;
        bool read_only_shell = false;
        int max_steps = 0;
        /// Agent-served tools (review) the profile may call. They are not in
        /// ToolManager, so the allow-list built from that registry misses them.
        std::vector<std::string> supplemental_tools;
        /// Run without the parent's project instructions, skill catalog and
        /// memories (see DelegatedAgentRunner::Request::isolated_context).
        bool isolated = false;
        /// The profile's `fork_turns` default (Profile::inherit_conversation).
        bool inherit_conversation = true;

        [[nodiscard]] std::vector<std::string> allowed_tool_names() const;
    };

    explicit SubagentOrchestrator(
        core::tools::ToolManager& tool_manager,
        const core::config::AppConfig* app_config = nullptr,
        std::shared_ptr<core::session::SessionStatsRegistry> session_stats_registry = {},
        std::shared_ptr<core::scm::WorkspaceLeaseRegistry> workspace_leases = {});

    /// The `task` tool, listing the profiles the session with
    /// @p workspace_roots can run (see ExecutionRequest::workspace_roots).
    [[nodiscard]] core::llm::Tool task_tool_definition(
        const std::vector<std::filesystem::path>& workspace_roots = {}) const;
    [[nodiscard]] std::expected<ExecutionPlan, std::string> build_execution_plan(
        const ExecutionRequest& request) const;
    /// The models @p worker runs on, in order (core::config::ModelChain): its
    /// own, its alternatives, then the conversation's. Empty for a worker
    /// that does not exist.
    [[nodiscard]] core::config::ModelChain worker_model_chain(
        std::string_view worker,
        const std::vector<std::filesystem::path>& workspace_roots,
        core::config::ConversationModel conversation) const;
    [[nodiscard]] std::string available_worker_names(
        const std::vector<std::filesystem::path>& workspace_roots = {}) const;
    [[nodiscard]] bool task_is_read_only(
        std::string_view json_args,
        std::string_view parent_mode,
        const std::vector<std::filesystem::path>& workspace_roots = {}) const;

    [[nodiscard]] std::string execute_task(
        std::string_view json_args,
        const std::shared_ptr<core::llm::LLMProvider>& provider,
        const RunContext& context);

    void clear_sessions();
    void reload_profiles(const core::config::AppConfig& app_config);

private:
    struct Profile {
        std::string name;
        std::string description;
        std::string prompt;
        std::string provider_override;
        std::string model_override;
        std::optional<std::string> effort = {};
        /// `subagents.<name>.alternatives` and `.avoid_conversation`.
        std::vector<core::config::ModelChoice> alternatives = {};
        core::config::AvoidConversation avoid_conversation = core::config::AvoidConversation::None;
        std::optional<core::llm::ResponseFormat> response_format = {};
        std::unordered_set<std::string> allowed_tools;
        bool use_allow_list = false;
        bool allow_task_tool = false;
        int max_steps = 8;
        bool enabled = true;
        bool isolated = false;
        /// Only tools whose annotations declare them read-only.
        bool read_only_tools = false;
        /// A new worker inherits the delegating conversation when the task
        /// call omits `fork_turns`.
        bool inherit_conversation = true;

        [[nodiscard]] core::config::ModelPreference model_preference() const;
    };

    /// The configuration the orchestrator was given, else the loaded one.
    [[nodiscard]] const core::config::AppConfig& active_config() const;

    struct TaskSession {
        std::string id;
        std::string profile_name;
        std::string description;
        std::string model;
        /// What task calls asked for in place of the profile's model and
        /// effort (empty = the profile's); a resume keeps it.
        core::config::ModelChoice requested;
        std::string context_summary;
        std::vector<core::llm::Message> history;
        std::mutex mutex;
        std::timed_mutex run_mutex;
        std::shared_future<void> pending_run;
        int max_steps = 0;
    };

    /// Built-in and configured profiles plus the workspace's agent definition
    /// files. Precedence: built-ins < agent files < `subagents.<name>` config;
    /// an agent file never replaces a built-in profile.
    [[nodiscard]] std::vector<Profile> effective_profiles(
        const std::vector<std::filesystem::path>& workspace_roots) const;
    [[nodiscard]] std::optional<Profile> find_profile(
        std::string_view name,
        const std::vector<std::filesystem::path>& workspace_roots = {}) const;
    [[nodiscard]] std::string build_task_description(
        const std::vector<std::filesystem::path>& workspace_roots) const;
    [[nodiscard]] std::string create_task_id();
    [[nodiscard]] static std::vector<Profile> make_default_profiles();
    /// Built-ins, then @p definitions that do not reuse a reserved name, then
    /// @p app_config's `subagents.<name>` overrides on top of both.
    [[nodiscard]] static std::vector<Profile> compose_profiles(
        std::span<const AgentDefinition> definitions,
        const core::config::AppConfig* app_config);
    [[nodiscard]] static Profile profile_from(const AgentDefinition& definition);
    static void apply_config_overrides(std::vector<Profile>& profiles,
                                       const core::config::AppConfig& app_config);
    /// TaskSession::requested of @p task_id; empty for a new task.
    [[nodiscard]] core::config::ModelChoice requested_choice_of(const std::string& task_id);
    [[nodiscard]] std::shared_ptr<TaskSession> get_or_create_session(
        const std::string& description,
        const Profile& profile,
        std::string_view requested_task_id,
        std::string_view initial_model,
        std::string& error_out);

    [[nodiscard]] static bool runs_read_only(const Profile& profile,
                                             const std::vector<core::llm::Tool>& tools);
    [[nodiscard]] std::vector<core::llm::Tool> build_tools_for_profile(
        const Profile& profile,
        std::string_view parent_mode) const;

    [[nodiscard]] std::string render_success_json(
        const TaskSession& session,
        const ExecutionPlan& plan,
        std::string_view result_text,
        std::string_view status,
        std::string_view stop_reason,
        bool resumable,
        int steps,
        int tool_calls,
        int failed_tool_calls,
        std::string_view note) const;

    [[nodiscard]] static std::string render_error_json(std::string_view error);
    [[nodiscard]] static std::string normalize_agent_name(std::string_view name);
    [[nodiscard]] static std::string normalize_mode(std::string_view mode);

    core::tools::ToolManager& tool_manager_;
    std::shared_ptr<core::session::SessionStatsRegistry> session_stats_registry_;
    std::shared_ptr<core::scm::WorkspaceLeaseRegistry> workspace_leases_;
    std::vector<Profile> profiles_;
    mutable std::mutex profiles_mutex_;
    const core::config::AppConfig* app_config_ = nullptr;

    mutable std::mutex sessions_mutex_;
    std::unordered_map<std::string, std::shared_ptr<TaskSession>> sessions_;
    using SubagentSlots = std::counting_semaphore<kMaxParallelSubagents>;
    std::shared_ptr<SubagentSlots> subagent_slots_ =
        std::make_shared<SubagentSlots>(kMaxParallelSubagents);
    std::timed_mutex serial_provider_mutex_;
    std::shared_future<void> pending_serial_run_;
};

} // namespace core::agent
