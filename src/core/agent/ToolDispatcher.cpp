#include "ToolDispatcher.hpp"

#include "CompactionFiles.hpp"
#include "PlanHandoff.hpp"
#include "ScriptToolHost.hpp"
#include "SubagentOrchestrator.hpp"
#include "ToolPermissions.hpp"
#include "../llm/advisor/AdvisorHosts.hpp"
#include "../power/WakeHold.hpp"
#include "../tools/AdvisorTool.hpp"
#include "../tools/AsyncUserMessages.hpp"
#include "../tools/CodexWebRun.hpp"
#include "../tools/ReadToolResultTool.hpp"
#include "../tools/ReviewTool.hpp"
#include "../tools/SelectTools.hpp"
#include "../tools/SleepTool.hpp"
#include "../tools/TodoTool.hpp"
#include "../tools/ToolManager.hpp"
#include "../tools/ToolNames.hpp"
#include "../utils/JsonUtils.hpp"

#include <chrono>
#include <format>
#include <future>
#include <utility>

namespace core::agent {

namespace names = core::tools::names;

namespace {

[[nodiscard]] std::string tool_error(std::string_view message) {
    return std::format(R"({{"error":"{}"}})", core::utils::escape_json_string(message));
}

} // namespace

ToolDispatcher::ToolDispatcher(Services services, ToolConversation& conversation)
    : services_(std::move(services)), conversation_(conversation) {}

ToolDispatcher::~ToolDispatcher() = default;

std::optional<core::tools::ToolDefinition> ToolDispatcher::definition(const std::string& name) const {
    auto& registry = services_.registry;
    if (name == names::kExec) return core::tools::exec_argument_definition();
    if (name == names::kWait && !registry.get_tool_definition(name)) {
        return core::tools::ToolDefinition{
            .name = std::string(names::kWait),
            .description = core::tools::wait_tool_description(),
        };
    }
    if (name == SubagentOrchestrator::kTaskToolName) {
        return services_.orchestrator.task_tool_definition(
            conversation_.session_context().workspace_view().ordered_roots()).function;
    }
    if (name == names::kWriteTodos) return services_.todos.get_definition();
    if (name == names::kReadToolResult) return services_.stored_results.get_definition();
    if (name == names::kSelectTools) {
        auto tools = registry.get_all_tools(conversation_.session_context().transport);
        std::erase_if(tools, [](const core::llm::Tool& tool) {
            return tool.function.loading == core::tools::ToolLoading::loaded;
        });
        return core::tools::select_tools_definition(tools);
    }
    if (name == names::kExitPlanMode) return PlanHandoff::exit_definition();
    if (name == names::kEnterPlanMode) return PlanHandoff::enter_definition();
    if (name == names::kReview) return core::tools::review_tool_definition();
    if (name == names::kAdvisor) return core::llm::advisor::FiloAdvisorHost::tool_definition();
    if (name == names::kRequestUserInputAsync) return core::tools::request_user_input_async_definition();
    if (name == names::kSendMessageToUserAsync) return core::tools::send_message_to_user_async_definition();
    if (name == names::kSleep) return core::tools::sleep_definition();
    if (name == names::kWebRun) {
        const auto offer = conversation_.web_run_offer();
        if (!offer) return std::nullopt;
        return core::tools::web_run_definition(offer->model, offer->literature_search);
    }
    return registry.get_tool_definition(name);
}

bool ToolDispatcher::is_script_harness(const std::string& name) const {
    if (name == names::kExec) return true;
    return name == names::kWait && !services_.registry.get_tool_definition(name);
}

std::string ToolDispatcher::dispatch(const core::llm::ToolCall& call, const ToolCallScope& scope) {
    auto result = execute(call, scope);
    if (!core::tools::is_tool_error(result)) services_.recent_files.note(call, scope.session_context);
    return result;
}

std::vector<core::llm::ContentPart> ToolDispatcher::take_script_media(const std::string& call_id) {
    std::lock_guard lock(script_media_mutex_);
    const auto found = script_media_.find(call_id);
    if (found == script_media_.end()) return {};
    auto media = std::move(found->second);
    script_media_.erase(found);
    return media;
}

void ToolDispatcher::conversation_replaced(bool forget_script_values) {
    if (forget_script_values) scripts_.clear();
    std::lock_guard lock(script_media_mutex_);
    script_media_.clear();
}

std::string ToolDispatcher::execute(const core::llm::ToolCall& call, const ToolCallScope& scope) {
    const std::string& name = call.function.name;
    const std::string& arguments = call.function.arguments;
    // A running tool keeps the computer awake for its turn unless it blocks on
    // the user (AskUserQuestion). A subagent works under a hold of its own, so
    // the thread that waits for one, an exec script's included, waits too:
    // when the subagent asks the user, the turn behind it stands down with it.
    const core::power::WorkingFor working(scope.wake);
    if (name == names::kExec) return run_script(call, scope);
    if (name == names::kWait && is_script_harness(name)) return resume_script(call, scope);
    if (name == SubagentOrchestrator::kTaskToolName) {
        const core::power::Waiting delegating(core::power::WaitingOn::Delegates);
        return delegate(call, scope);
    }
    if (name == names::kWriteTodos) return services_.todos.execute(arguments, scope.session_context);
    if (name == names::kSleep) return sleep(arguments, scope);
    if (core::tools::is_async_user_message_tool(name)) return message_user(call, scope);
    if (name == names::kReadToolResult) {
        return services_.stored_results.execute(arguments, scope.session_context);
    }
    if (name == names::kSelectTools) {
        // Loads from what the step withheld; the step's request decided that.
        if (!scope.request) return R"({"error":"select_tools runs only inside a turn."})";
        return core::tools::execute_select_tools(
            arguments, scope.request->tools, scope.request->withheld_tools);
    }
    if (is_plan_handoff_tool(name)) {
        if (!scope.plan_handoff) {
            return R"({"error":"This model works without a separate execution model."})";
        }
        return name == names::kExitPlanMode ? scope.plan_handoff->hand_off(arguments)
                                            : scope.plan_handoff->hand_back(arguments);
    }
    if (name == names::kReview) return conversation_.review(arguments, scope.cancelled);
    if (name == names::kAdvisor) return consult_advisor(call, scope);
    if (name == names::kWebRun) return run_web_run(call, scope);
    return services_.registry.execute_tool(name, arguments, invocation_context(call, scope));
}

std::string ToolDispatcher::delegate(const core::llm::ToolCall& call, const ToolCallScope& scope) {
    // A direct call forks the conversation as it stood before the batch. A
    // script decides to delegate only while it runs, so it forks it then.
    auto parent = ConversationSnapshot{scope.parent_history, scope.parent_summary};
    if (!parent.history) parent = conversation_.snapshot();
    const auto conversation_scope = conversation_.conversation_scope();
    SubagentOrchestrator::RunContext run_context{
        .active_provider_name = scope.provider_name,
        .active_model = scope.model,
        .parent_mode = scope.parent_mode,
        // The conversation the worker is spawned from: the endpoint is told
        // which thread owns it.
        .parent_conversation_scope = conversation_scope.empty()
            ? scope.session_context.session_id
            : conversation_scope,
        // The turn that spawns the worker, and the root of the tree it
        // belongs to: the endpoint is told which turn owns the worker.
        .parent_turn_id = scope.turn_id,
        .root_turn_id = conversation_.root_turn_id(),
        .session_context = scope.session_context,
        .permission_check = [this](const std::string& tool, const std::string& arguments) {
            return services_.permissions.check(tool, arguments, conversation_.session_context());
        },
        .parent_tool_call_id = call.id,
        .on_subagent_event = scope.on_subagent_event,
        // A stop (Esc, /stop) or an interrupt of this call (Ctrl+C) reaches
        // the worker too.
        .cancellation_requested = scope.cancelled,
        .memory_system = conversation_.memory_system(),
        .execution_journal = conversation_.execution_journal(),
        // The worker's edits belong to this turn's summary.
        .change_tracker = scope.change_tracker,
        .effort = scope.effort,
        // The worker inherits the advisor and resolves it again against its
        // own model.
        .advisor = scope.advisor ? scope.advisor->selection() : std::string{},
        .parent_history = std::move(parent.history),
        .parent_context_summary = std::move(parent.summary),
    };
    return services_.orchestrator.execute_task(call.function.arguments, scope.provider, run_context);
}

std::string ToolDispatcher::sleep(std::string_view arguments, const ToolCallScope& scope) {
    const auto duration = core::tools::sleep_duration(arguments);
    if (!duration) return tool_error(duration.error());
    // The computer stays awake: the model waits on work that runs on.
    const auto started = std::chrono::steady_clock::now();
    const auto end = core::tools::sleep_until_woken(*duration, [&] {
        return conversation_.sleep_interrupted() || (scope.cancelled && scope.cancelled());
    });
    return core::tools::sleep_result(std::chrono::steady_clock::now() - started, end);
}

std::string ToolDispatcher::message_user(const core::llm::ToolCall& call, const ToolCallScope& scope) {
    const std::string& arguments = call.function.arguments;
    if (call.function.name != names::kRequestUserInputAsync) {
        auto message = core::tools::async_user_message(call.function.name, arguments);
        if (!message) return tool_error(message.error());
        if (scope.show_user) scope.show_user("\n\n" + *message + "\n\n");
        return std::string(core::tools::kAsyncUserMessageAccepted);
    }
    auto questions = core::tools::async_user_questions(arguments);
    if (!questions) return tool_error(questions.error());
    if (scope.show_user) {
        scope.show_user("\n\n" + core::tools::format_async_user_questions(*questions) + "\n\n");
    }
    if (scope.on_async_question) {
        core::tools::QuestionRequest request;
        request.tool_call_id = call.id;
        request.session_id = scope.session_context.session_id;
        request.questions = std::move(*questions);
        request.asynchronous = true;
        request.promise = std::make_shared<
            std::promise<std::optional<std::vector<std::pair<std::string, std::string>>>>>();
        scope.on_async_question(std::move(request));
    }
    return std::string(core::tools::kAsyncUserMessageAccepted);
}

std::string ToolDispatcher::consult_advisor(const core::llm::ToolCall& call, const ToolCallScope& scope) {
    // A call from a script decides to consult only while it runs, so it reads
    // the conversation then.
    auto conversation = ConversationSnapshot{scope.parent_history, scope.parent_summary};
    if (!conversation.history) conversation = conversation_.snapshot();
    const auto conversation_scope = conversation_.conversation_scope();
    return core::tools::execute_advisor_tool(
        call.function.arguments,
        core::tools::AdvisorConsultationContext{
            .binding = scope.advisor,
            .consultations = scope.advisor_consultations,
            .executor_provider = scope.provider,
            .executor_provider_name = scope.provider_name,
            .conversation = std::move(conversation.history),
            .summary = std::move(conversation.summary),
            .prompt_plan = scope.request ? &scope.request->prompt_plan : nullptr,
            .call_id = call.id,
            .session_id = scope.session_context.session_id,
            .turn_id = scope.turn_id,
            .conversation_scope = conversation_scope.empty() ? scope.session_context.session_id
                                                             : conversation_scope,
            .prompt_cache_key = conversation_.prompt_cache_key(),
            .cancelled = scope.cancelled,
            .session_stats = services_.session_stats,
            .budget_tracker = services_.budget_tracker,
        });
}

std::string ToolDispatcher::run_web_run(const core::llm::ToolCall& call, const ToolCallScope& scope) {
    const auto offer = conversation_.web_run_offer();
    if (!offer) return R"({"error":"web_run is not offered to this model"})";
    return core::tools::execute_web_run(call.function.arguments, invocation_context(call, scope),
                                        conversation_.web_run_input(), offer->literature_search);
}

std::string ToolDispatcher::run_script(const core::llm::ToolCall& call, const ToolCallScope& scope) {
    const auto source = core::tools::source_from_arguments(call.function.arguments);
    if (!source) return R"({"error":"exec needs a script."})";
    auto host = script_host(scope);
    // A script may call the tools the step withheld: they are listed in
    // ALL_TOOLS, though the exec description leaves them out.
    auto tools = scope.request->tools;
    tools.insert(tools.end(), scope.request->withheld_tools.begin(), scope.request->withheld_tools.end());
    return keep_script_media(call, scripts_.execute(*source, tools, host));
}

std::string ToolDispatcher::resume_script(const core::llm::ToolCall& call, const ToolCallScope& scope) {
    auto host = script_host(scope);
    return keep_script_media(call, scripts_.resume(call.function.arguments, host));
}

ScriptToolHost ToolDispatcher::script_host(const ToolCallScope& scope) {
    const auto& gates = scope.nested;
    return ScriptToolHost(NestedToolServices{
        .offered = scope.request->tools,
        .withheld = scope.request->withheld_tools,
        .session_context = scope.session_context,
        .resolve = [this](const std::string& name) { return definition(name); },
        .approve = gates.approve,
        .execute = [this, &scope](const core::llm::ToolCall& nested,
                                  const std::optional<core::tools::ToolDefinition>& contract) {
            if (scope.nested.on_running) scope.nested.on_running(nested);
            core::llm::Message message{
                .role = "tool",
                .content = dispatch(nested, scope),
                .name = nested.function.name,
                .tool_call_id = nested.id,
            };
            if (scope.nested.on_result) scope.nested.on_result(nested, contract, message);
            return message;
        },
        .on_start = gates.on_start,
        .on_finish = gates.on_finish,
        .cancelled = scope.cancelled,
    });
}

std::string ToolDispatcher::keep_script_media(const core::llm::ToolCall& call,
                                              core::tools::ToolScriptOutcome outcome) {
    if (!outcome.images.empty()) {
        std::lock_guard lock(script_media_mutex_);
        script_media_[call.id] = std::move(outcome.images);
    }
    return std::move(outcome.output);
}

core::tools::ToolInvocationContext ToolDispatcher::invocation_context(
    const core::llm::ToolCall& call, const ToolCallScope& scope) const {
    return core::tools::ToolInvocationContext{
        .session_context = scope.session_context,
        .tool_call_id = call.id,
        .provider_name = scope.provider_name,
        .model_name = scope.model,
        .provider = scope.provider,
        .cancellation_requested = scope.cancelled,
        .session_stats = services_.session_stats,
        .change_tracker = scope.change_tracker,
    };
}

} // namespace core::agent
