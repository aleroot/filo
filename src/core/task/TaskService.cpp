#include "TaskService.hpp"

#include "../agent/DelegatedAgentRunner.hpp"
#include "../agent/DelegationBudget.hpp"
#include "../agent/SubagentOrchestrator.hpp"
#include "../agent/WorkerChain.hpp"
#include "../config/ConfigManager.hpp"
#include "../session/SessionHandoff.hpp"
#include "../session/SessionStore.hpp"
#include "../tools/PatchTargets.hpp"
#include "../tools/ToolManager.hpp"
#include "../tools/ToolNames.hpp"
#include "../utils/JsonWriter.hpp"
#include "../utils/JsonUtils.hpp"
#include "../utils/StringUtils.hpp"
#include "WorkStore.hpp"

#include <simdjson.h>

#include <algorithm>
#include <chrono>
#include <expected>
#include <filesystem>
#include <format>
#include <future>
#include <initializer_list>
#include <optional>
#include <mutex>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace core::task {

namespace {

struct ParsedRequest {
    std::string action;
    std::string work_id;
    std::string title;
    std::string instructions;
    std::string worker;
    std::string mode;
    std::string provider;
    std::string model;
    std::string status_filter;
    std::string worker_filter;
    std::string cwd;
    int max_steps = 0;
};

struct RunEvidence {
    std::vector<std::string> files_touched;
    std::vector<std::string> commands_run;
};

struct WorkRunGate {
    std::timed_mutex mutex;
    std::shared_future<void> pending_run;
};

[[nodiscard]] std::shared_ptr<WorkRunGate> work_run_gate(const std::filesystem::path& path) {
    static std::mutex registry_mutex;
    static std::unordered_map<std::string, std::weak_ptr<WorkRunGate>> gates;
    std::lock_guard lock(registry_mutex);
    std::erase_if(gates, [](const auto& entry) { return entry.second.expired(); });
    auto& entry = gates[path.lexically_normal().string()];
    auto gate = entry.lock();
    if (!gate) entry = gate = std::make_shared<WorkRunGate>();
    return gate;
}

[[nodiscard]] std::string normalize_mode(std::string_view input) {
    std::string mode = core::utils::str::to_lower_ascii_copy(
        core::utils::str::trim_ascii_copy(input));
    if (mode.empty()) return "BUILD";
    if (mode == "plan") return "PLAN";
    if (mode == "research") return "RESEARCH";
    if (mode == "debug") return "DEBUG";
    if (mode == "execute") return "EXECUTE";
    return "BUILD";
}

[[nodiscard]] std::string clamp_line(std::string_view input, std::size_t max_chars = 240) {
    std::string out = core::utils::str::trim_ascii_copy(input);
    if (out.size() <= max_chars) return out;
    out.resize(max_chars);
    out += "...";
    return out;
}

void append_unique(std::vector<std::string>& values,
                   std::string value,
                   std::size_t max_items = 16) {
    value = core::utils::str::trim_ascii_copy(value);
    if (value.empty()) return;
    if (std::ranges::find(values, value) != values.end()) return;
    if (values.size() >= max_items) return;
    values.push_back(std::move(value));
}

[[nodiscard]] std::string escape_json(std::string_view value) {
    return core::utils::escape_json_string(std::string(value));
}

[[nodiscard]] std::string error_json(std::string_view message) {
    return std::format(R"({{"error":"{}"}})", escape_json(message));
}

[[nodiscard]] std::optional<ParsedRequest> parse_request(std::string_view json_args,
                                                         std::string& error_out) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded{std::string(json_args)};
    simdjson::dom::element doc;
    if (parser.parse(padded).get(doc) != simdjson::SUCCESS) {
        error_out = "Invalid JSON arguments for task.";
        return std::nullopt;
    }

    simdjson::dom::object obj;
    if (doc.get(obj) != simdjson::SUCCESS) {
        error_out = "Task arguments must be a JSON object.";
        return std::nullopt;
    }

    ParsedRequest parsed;
    std::string_view text;
    if (obj["action"].get(text) == simdjson::SUCCESS) parsed.action = core::utils::str::to_lower_ascii_copy(text);
    if (obj["work_id"].get(text) == simdjson::SUCCESS) parsed.work_id = std::string(text);
    if (obj["title"].get(text) == simdjson::SUCCESS) parsed.title = std::string(text);
    if (obj["instructions"].get(text) == simdjson::SUCCESS) parsed.instructions = std::string(text);
    if (obj["worker"].get(text) == simdjson::SUCCESS) parsed.worker = std::string(text);
    if (obj["mode"].get(text) == simdjson::SUCCESS) parsed.mode = std::string(text);
    if (obj["provider"].get(text) == simdjson::SUCCESS) parsed.provider = std::string(text);
    if (obj["model"].get(text) == simdjson::SUCCESS) parsed.model = std::string(text);
    if (obj["status"].get(text) == simdjson::SUCCESS) parsed.status_filter = core::utils::str::to_lower_ascii_copy(text);
    if (obj["cwd"].get(text) == simdjson::SUCCESS) parsed.cwd = std::string(text);

    const auto max_steps = core::agent::DelegationBudget::parse(obj);
    if (!max_steps) { error_out = max_steps.error(); return std::nullopt; }
    parsed.max_steps = max_steps->value_or(0);

    if (parsed.action.empty()) {
        error_out = "Missing required 'action' for task.";
        return std::nullopt;
    }
    if (parsed.action != "start" && parsed.action != "resume" && parsed.action != "list") {
        error_out = "Invalid task action. Supported values: start, resume, list.";
        return std::nullopt;
    }
    if (parsed.action == "start") {
        if (core::utils::str::trim_ascii_copy(parsed.title).empty()) {
            error_out = "Missing required 'title' for task start.";
            return std::nullopt;
        }
        if (core::utils::str::trim_ascii_copy(parsed.instructions).empty()) {
            error_out = "Missing required 'instructions' for task start.";
            return std::nullopt;
        }
    }
    if (parsed.action == "resume" && core::utils::str::trim_ascii_copy(parsed.work_id).empty()) {
        error_out = "Missing required 'work_id' for task resume.";
        return std::nullopt;
    }
    if (parsed.action == "resume" && !WorkStore::is_valid_work_id(parsed.work_id)) {
        error_out = parsed.work_id.starts_with("task_")
            ? "Invalid work_id for task resume. This is a subagent task_id: resume it with "
              "the task tool, passing task_id, the same subagent_type, description and a "
              "follow-up prompt; optionally increase max_steps (1-64)."
            : "Invalid work_id for task resume. Use the exact work_id returned by delegate_task.";
        return std::nullopt;
    }
    return parsed;
}

[[nodiscard]] std::string summary_from_text(std::string_view text) {
    const auto trimmed = core::utils::str::trim_ascii_copy(text);
    if (trimmed.empty()) return "No final summary was produced.";
    const auto newline = trimmed.find('\n');
    if (newline == std::string::npos) return clamp_line(trimmed, 220);
    return clamp_line(trimmed.substr(0, newline), 220);
}

[[nodiscard]] std::string resolved_path_string(const core::context::SessionContext& context,
                                               std::string_view raw_path) {
    if (raw_path.empty()) return {};
    const std::filesystem::path path(raw_path);
    if (path.is_absolute()) return path.lexically_normal().string();
    return context.resolve_path(path).string();
}

void capture_apply_patch_paths(std::vector<std::string>& files,
                               const core::context::SessionContext& context,
                               std::string_view patch_text) {
    for (const auto& candidate : core::tools::patch_target_paths(patch_text)) {
        append_unique(files, resolved_path_string(context, candidate));
    }
}

[[nodiscard]] RunEvidence collect_run_evidence(const std::vector<core::llm::Message>& history,
                                               const core::context::SessionContext& context) {
    RunEvidence outcome;

    std::unordered_map<std::string, core::llm::ToolCall> tool_calls_by_id;
    for (const auto& message : history) {
        if (message.role == "assistant") {
            for (const auto& tool_call : message.tool_calls) {
                if (!tool_call.id.empty()) {
                    tool_calls_by_id[tool_call.id] = tool_call;
                }
            }
        }
    }

    for (const auto& message : history) {
        if (message.role != "tool") continue;

        std::string tool_name = message.name;
        std::string tool_args;
        if (const auto it = tool_calls_by_id.find(message.tool_call_id); it != tool_calls_by_id.end()) {
            tool_name = it->second.function.name;
            tool_args = it->second.function.arguments;
        }

        if (tool_name == core::tools::names::kRunTerminalCommand) {
            append_unique(outcome.commands_run, core::utils::json::first_string_field_or_empty(tool_args, {"command"}), 12);
            continue;
        }

        if (tool_name == core::tools::names::kWriteFile
            || tool_name == core::tools::names::kReplace
            || tool_name == core::tools::names::kSearchReplace
            || tool_name == core::tools::names::kDeleteFile) {
            append_unique(
                outcome.files_touched,
                resolved_path_string(context, core::utils::json::first_string_field_or_empty(tool_args, {"file_path", "path"})),
                24);
            continue;
        }

        if (tool_name == core::tools::names::kMoveFile) {
            append_unique(
                outcome.files_touched,
                resolved_path_string(context, core::utils::json::first_string_field_or_empty(tool_args, {"source", "from"})),
                24);
            append_unique(
                outcome.files_touched,
                resolved_path_string(context, core::utils::json::first_string_field_or_empty(tool_args, {"destination", "to"})),
                24);
            continue;
        }

        if (tool_name == core::tools::names::kApplyPatch) {
            capture_apply_patch_paths(
                outcome.files_touched,
                context,
                core::utils::json::first_string_field_or_empty(tool_args, {"patch"}));
        }
    }

    return outcome;
}

[[nodiscard]] std::optional<core::context::SessionContext> build_worker_context(
    const core::context::SessionContext& parent_context,
    std::string_view session_id,
    std::string_view requested_cwd,
    std::string& error_out)
{
    auto snapshot = parent_context.effective_workspace();
    if (!requested_cwd.empty()) {
        const auto resolved = parent_context.resolve_path(std::filesystem::path(requested_cwd));
        if (!parent_context.allows_read(resolved)) {
            error_out = std::format(
                "cwd '{}' is outside the allowed workspace.",
                std::string(requested_cwd));
            return std::nullopt;
        }
        std::error_code ec;
        if (!std::filesystem::is_directory(resolved, ec)) {
            error_out = std::format(
                "cwd '{}' does not exist or is not a directory.",
                std::string(requested_cwd));
            return std::nullopt;
        }
        snapshot.primary = resolved;
        snapshot.enforce = true;
    }
    auto worker_context = core::context::make_session_context(
        snapshot,
        parent_context.transport,
        std::string(session_id));
    // A worker inherits the session's steering policy rather than the process
    // default: delegating a task must not be the way around `--no-steering`,
    // either for the worker's own prompt or for the tool-side denial that
    // SteeringGuard derives from it.
    worker_context.steering_policy = parent_context.steering_policy;
    // A nested worker keeps the conversation that launched the outer one.
    worker_context.launched_from(parent_context.conversation_provider, parent_context.conversation_model);
    // A worker shares the conversation's Python namespace, so it can use what
    // the parent computed and hand results back through it.
    worker_context.root_session_id = std::string(parent_context.root_session());
    return worker_context;
}

[[nodiscard]] std::string build_result_json(const ParsedRequest& request,
                                            const WorkItem& item, bool resumable) {
    core::utils::JsonWriter writer(2048 + item.result.size() + item.summary.size());
    {
        auto root = writer.object();
        writer.kv_str("action", request.action).comma();
        writer.kv_str("work_id", item.work_id).comma();
        writer.kv_str("status", item.status).comma();
        writer.kv_str("stop_reason", item.stop_reason).comma();
        writer.kv_num("max_steps", item.max_steps).comma();
        writer.kv_bool("resumable", resumable).comma();
        writer.kv_str("title", item.title).comma();
        writer.kv_str("worker", item.worker).comma();
        writer.kv_str("mode", item.mode).comma();
        writer.kv_str("provider", item.provider).comma();
        writer.kv_str("model", item.model).comma();
        writer.kv_str("summary", item.summary).comma();
        writer.kv_str("result", item.result).comma();
        writer.kv_num("steps", item.steps).comma();
        writer.kv_num("tool_calls", item.tool_calls).comma();
        writer.kv_num("failed_tool_calls", item.failed_tool_calls).comma();
        writer.key("files_touched");
        {
            auto files = writer.array();
            bool first = true;
            for (const auto& file : item.files_touched) {
                if (!first) writer.comma();
                first = false;
                writer.str(file);
            }
        }
        writer.comma().key("commands_run");
        {
            auto commands = writer.array();
            bool first = true;
            for (const auto& command : item.commands_run) {
                if (!first) writer.comma();
                first = false;
                writer.str(command);
            }
        }
        writer.comma().kv_str("handoff_summary", item.handoff_summary);
    }
    return std::move(writer).take();
}

[[nodiscard]] std::string build_list_json(const ParsedRequest& request,
                                          const std::vector<WorkInfo>& items) {
    core::utils::JsonWriter writer(2048 + items.size() * 256);
    {
        auto root = writer.object();
        writer.kv_str("action", request.action).comma().key("items");
        {
            auto array = writer.array();
            bool first_item = true;
            for (const auto& item : items) {
                if (!first_item) writer.comma();
                first_item = false;
                auto object = writer.object();
                writer.kv_str("work_id", item.work_id).comma();
                writer.kv_str("title", item.title).comma();
                writer.kv_str("status", item.status).comma();
                writer.kv_str("worker", item.worker).comma();
                writer.kv_str("provider", item.provider).comma();
                writer.kv_str("model", item.model).comma();
                writer.kv_str("working_dir", item.working_dir).comma();
                writer.kv_str("updated_at", item.updated_at);
            }
        }
    }
    return std::move(writer).take();
}

} // namespace

void TaskService::ExecutionControl::attach_agent(
    const std::shared_ptr<core::agent::Agent>& agent) {
    std::lock_guard lock(agent_mutex_);
    active_agent_ = agent;
    if (cancel_requested()) {
        if (auto shared = active_agent_.lock()) {
            shared->request_stop();
        }
    }
}

void TaskService::ExecutionControl::request_cancel() {
    cancel_requested_.store(true, std::memory_order_release);
    std::lock_guard lock(agent_mutex_);
    if (auto agent = active_agent_.lock()) {
        agent->request_stop();
    }
}

TaskService& TaskService::get_instance() {
    static TaskService instance;
    return instance;
}

std::string TaskService::execute(std::string_view json_args,
                                 const core::context::SessionContext& context,
                                 std::shared_ptr<ExecutionControl> control,
                                 const Conversation& conversation) {
    std::string parse_error;
    const auto request = parse_request(json_args, parse_error);
    if (!request.has_value()) {
        return error_json(parse_error);
    }
    if (control && control->cancel_requested()) {
        return error_json("Delegated task was cancelled before it started; no saved work was changed.");
    }

    const auto config = core::config::ConfigManager::get_instance().get_config();
    WorkStore work_store(WorkStore::default_work_dir(context));

    if (request->action == "list") {
        auto items = work_store.list();
        if (!request->status_filter.empty()) {
            std::erase_if(items, [&](const WorkInfo& item) {
                return core::utils::str::to_lower_ascii_copy(item.status) != request->status_filter;
            });
        }
        if (!request->worker.empty()) {
            std::erase_if(items, [&](const WorkInfo& item) {
                return core::utils::str::to_lower_ascii_copy(item.worker) != core::utils::str::to_lower_ascii_copy(request->worker);
            });
        }
        if (!request->cwd.empty()) {
            const auto resolved = context.resolve_path(std::filesystem::path(request->cwd)).string();
            std::erase_if(items, [&](const WorkInfo& item) {
                return item.working_dir != resolved;
            });
        }
        return build_list_json(*request, items);
    }

    WorkItem item;
    core::session::SessionStore session_store(core::session::SessionStore::default_sessions_dir());
    std::optional<core::session::SessionData> existing_session;
    const std::string work_id = request->action == "resume" ? request->work_id : WorkStore::generate_work_id();
    const auto gate = work_run_gate(work_store.compute_path(work_id));
    std::unique_lock run_lock(gate->mutex, std::defer_lock);
    do {
        if (control && control->cancel_requested()) return error_json("Delegated task was cancelled while waiting to resume.");
    } while (!run_lock.try_lock_for(std::chrono::milliseconds(25)));
    if (gate->pending_run.valid()
        && gate->pending_run.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) {
        return error_json("This work item's previous worker is still stopping. Retry the same work_id after it has stopped.");
    }

    if (request->action == "resume") {
        const auto loaded = work_store.load(request->work_id);
        if (!loaded.has_value()) {
            return error_json(std::format("Unknown work_id '{}'.", request->work_id));
        }
        item = *loaded;
        existing_session = session_store.load_by_id(item.session_id);
        if (!existing_session.has_value()) {
            return error_json(std::format(
                "Work item '{}' could not load its saved session '{}'.",
                item.work_id,
                item.session_id));
        }
    } else {
        item.work_id = work_id;
        item.session_id = item.work_id;
        item.title = core::utils::str::trim_ascii_copy(request->title);
        item.created_at = core::session::SessionStore::now_iso8601();
    }

    item.mode = request->mode.empty()
        ? (item.mode.empty() ? (config.default_mode.empty() ? "BUILD" : normalize_mode(config.default_mode))
                             : normalize_mode(item.mode))
        : normalize_mode(request->mode);

    std::string requested_cwd = request->cwd;
    if (requested_cwd.empty()) requested_cwd = item.working_dir;

    std::string context_error;
    auto worker_context = build_worker_context(context, item.work_id, requested_cwd, context_error);
    if (!worker_context.has_value()) {
        return error_json(context_error);
    }
    item.working_dir = worker_context->effective_workspace().primary.string();
    worker_context->launched_from(conversation.provider_name, conversation.model);

    auto& tool_manager = core::tools::ToolManager::get_instance();
    core::agent::SubagentOrchestrator orchestrator(tool_manager, &config);
    core::agent::SubagentOrchestrator::ExecutionRequest plan_request{
        .worker = request->worker.empty() ? std::string_view(item.worker) : std::string_view(request->worker),
        .worker_label = "worker",
        .parent_mode = item.mode,
        .inherited_provider = conversation.provider,
        .inherited_provider_name = conversation.provider_name,
        .inherited_model = conversation.provider ? std::string_view(conversation.model) : std::string_view(item.model),
        .prefer_inherited_provider = conversation.provider != nullptr,
        .provider_override = request->provider.empty() ? std::string_view(item.provider) : std::string_view(request->provider),
        .model_override = request->model.empty() ? std::string_view(item.model) : std::string_view(request->model),
        .max_steps_override = request->max_steps > 0 ? std::optional<int>{request->max_steps}
            : item.max_steps > 0 ? std::optional<int>{item.max_steps} : std::nullopt,
        .workspace_roots = worker_context->workspace_view().ordered_roots(),
    };
    // Work nobody pinned to a model runs along its worker's chain
    // (alternatives, avoid_conversation, then the conversation's model), and
    // keeps the model it ended on once saved.
    auto chain = plan_request.provider_override.empty() && plan_request.model_override.empty()
            && conversation.provider
        ? orchestrator.worker_model_chain(plan_request.worker, plan_request.workspace_roots,
                                          {.provider = conversation.provider_name, .model = conversation.model})
        : core::config::ModelChain{};
    core::agent::WorkerChain worker_chain(orchestrator, plan_request, std::move(chain));
    auto first_plan = worker_chain.first_plan();
    if (!first_plan) {
        return error_json(first_plan.error());
    }

    const std::string prompt = request->action == "resume"
        ? (core::utils::str::trim_ascii_copy(request->instructions).empty()
            ? "Continue from the saved state, complete the task if possible, and return a concise architect-facing result."
            : request->instructions)
        : request->instructions;

    const auto cancelled = control
        ? std::function<bool()>{[control]() { return control->cancel_requested(); }}
        : std::function<bool()>{};
    const auto run_plan = [&](const core::agent::WorkerChain::Plan& plan, core::agent::WorkerStart start)
        -> std::expected<core::agent::DelegatedAgentRunner::Result, std::string> {
        auto result = core::agent::DelegatedAgentRunner::run({
            .provider = plan.provider,
            .provider_name = plan.provider_name,
            .tool_manager = tool_manager,
            .session_context = *worker_context,
            .mode = item.mode,
            .model = plan.model_name,
            .response_format = plan.response_format,
            .allowed_tools = plan.allowed_tool_names(),
            .max_steps = plan.max_steps,
            .prompt = std::move(start.prompt),
            .worker_name = plan.worker_name,
            .worker_description = plan.worker_description,
            .worker_prompt = plan.worker_prompt,
            .task_id = item.work_id,
            .task_description = item.title,
            .resume_state = std::move(start.resume),
            .timeout = std::chrono::minutes(30),
            .on_agent_ready = control
                ? std::function<void(const std::shared_ptr<core::agent::Agent>&)>{
                      [control](const std::shared_ptr<core::agent::Agent>& agent) {
                          control->attach_agent(agent);
                      }}
                : std::function<void(const std::shared_ptr<core::agent::Agent>&)>{},
            .cancellation_requested = cancelled,
            // The profile's or the chosen alternative's; unset = the model's default.
            .effort = plan.effort.value_or(""),
            .execution_journal = std::make_shared<core::session::ExecutionJournal>(),
            .execution_lease = gate,
            .isolated_context = plan.isolated,
            .completion_check = true,
        });
        gate->pending_run = result.settled;
        return result;
    };
    const int budget = first_plan->max_steps;
    auto outcome = worker_chain.run(
        std::move(*first_plan),
        core::agent::WorkerStart{
            .resume = existing_session.has_value()
                ? std::optional<core::agent::DelegatedAgentRunner::ResumeState>{{
                      .messages = existing_session->messages,
                      .context_summary = existing_session->context_summary,
                      .mode = existing_session->mode,
                  }}
                : std::nullopt,
            .prompt = prompt,
        },
        run_plan,
        [&](const core::agent::WorkerChain::Plan&) { return item.mode; },
        cancelled);
    if (!outcome) {
        return error_json(outcome.error());
    }
    const auto& plan = outcome->plan;
    const auto& run_result = outcome->result;
    item.worker = plan.worker_name;
    item.provider = plan.provider_name;
    item.model = plan.model_name;
    item.max_steps = budget;

    const auto evidence = collect_run_evidence(run_result.history, *worker_context);

    core::session::SessionData session_data;
    session_data.session_id = item.session_id;
    session_data.created_at = existing_session.has_value()
        ? existing_session->created_at
        : item.created_at;
    session_data.last_active_at = core::session::SessionStore::now_iso8601();
    session_data.working_dir = item.working_dir;
    session_data.provider = plan.provider_name;
    session_data.model = plan.model_name;
    session_data.mode = item.mode;
    session_data.context_summary = run_result.context_summary;
    session_data.messages = run_result.history;
    const auto& earlier = outcome->earlier;
    session_data.stats.turn_count = earlier.steps + run_result.steps;
    session_data.stats.tool_calls_total = earlier.tool_calls + run_result.tool_calls_total;
    session_data.stats.tool_calls_success = earlier.tool_calls - earlier.failed_tool_calls
        + run_result.tool_calls_success;
    session_data.handoff_summary = core::session::build_handoff_summary(session_data);

    item.updated_at = session_data.last_active_at;
    item.summary = summary_from_text(run_result.final_text);
    item.result = outcome->note + run_result.final_text;
    item.handoff_summary = session_data.handoff_summary;
    item.steps = session_data.stats.turn_count;
    item.tool_calls = session_data.stats.tool_calls_total;
    item.failed_tool_calls =
        session_data.stats.tool_calls_total - session_data.stats.tool_calls_success;
    item.files_touched = evidence.files_touched;
    item.commands_run = evidence.commands_run;
    item.status = run_result.cancelled() ? "paused" : std::string(run_result.status());
    item.stop_reason = run_result.reason();

    std::string save_error;
    if (!session_store.save(session_data, &save_error)) {
        return error_json(save_error.empty()
            ? "Failed to persist delegated task session."
            : save_error);
    }
    if (!work_store.save(item, &save_error)) {
        return error_json(save_error.empty()
            ? "Failed to persist delegated work item."
            : save_error);
    }

    return build_result_json(*request, item,
        run_result.has_settled());
}

} // namespace core::task
