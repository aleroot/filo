#include "ScriptToolHost.hpp"

#include "ToolCallPlanner.hpp"
#include "ToolCallScheduler.hpp"
#include "../tools/ToolNames.hpp"
#include "../tools/ToolSchema.hpp"
#include "../utils/JsonUtils.hpp"
#include "../utils/Uuid.hpp"

#include <algorithm>
#include <expected>
#include <format>
#include <utility>

namespace core::agent {

struct ScriptToolHost::Admitted {
    core::llm::ToolCall call;
    ScheduledToolTask<core::llm::Message> task;
};

ScriptToolHost::ScriptToolHost(NestedToolServices services)
    : services_(std::move(services)) {}

bool ScriptToolHost::cancelled() const {
    return services_.cancelled && services_.cancelled();
}

std::vector<core::tools::ToolScriptReply>
ScriptToolHost::run(std::span<const core::tools::ToolScriptCall> calls) {
    std::vector<core::tools::ToolScriptReply> replies(calls.size());
    std::vector<ScheduledToolTask<core::llm::Message>> tasks;
    std::vector<core::llm::ToolCall> task_calls;
    std::vector<std::size_t> task_replies;
    for (std::size_t i = 0; i < calls.size(); ++i) {
        if (calls[i].tool_name == core::tools::names::kToolSearch) {
            replies[i] = search(calls[i]);
            continue;
        }
        auto admitted = admit(calls[i], replies[i]);
        if (!admitted) continue;
        task_calls.push_back(std::move(admitted->call));
        task_replies.push_back(i);
        tasks.push_back(std::move(admitted->task));
    }

    ToolCallScheduler<core::llm::Message> scheduler;
    auto messages = scheduler.run(
        std::move(tasks),
        [&](std::size_t index, const core::llm::Message& message) {
            if (services_.on_finish) services_.on_finish(task_calls[index], message);
        });
    for (std::size_t t = 0; t < messages.size(); ++t) {
        replies[task_replies[t]] = {.ran = true, .value = std::move(messages[t].content)};
    }
    return replies;
}

core::tools::ToolScriptReply ScriptToolHost::refuse(const core::llm::ToolCall& call,
                                                    std::string reason) const {
    // Closes the transcript row the call opened.
    if (services_.on_finish) {
        services_.on_finish(call, core::llm::Message{
            .role = "tool",
            .content = std::format(R"({{"error":"{}"}})", core::utils::escape_json_string(reason)),
            .name = call.function.name,
            .tool_call_id = call.id,
        });
    }
    return {.ran = false, .value = std::move(reason)};
}

namespace {

[[nodiscard]] bool names_tool(std::span<const core::llm::Tool> tools, std::string_view name) {
    return std::ranges::any_of(tools, [&](const core::llm::Tool& tool) {
        return tool.function.name == name;
    });
}

/// The script's arguments checked against @p contract, as the tool will check
/// them, or why they are refused.
[[nodiscard]] std::expected<std::string, std::string> validated_arguments(
    const core::tools::ToolDefinition& contract, const core::tools::ToolScriptCall& requested) {
    return core::tools::schema::validate_arguments(
               contract, core::tools::nested_tool_arguments(contract, requested.arguments))
        .transform_error([&](const auto& issue) {
            return std::format("invalid arguments for {}: {}", requested.tool_name, issue.message);
        });
}

} // namespace

core::tools::ToolScriptReply ScriptToolHost::search(const core::tools::ToolScriptCall& requested) {
    if (cancelled()) return {.ran = false, .value = "the turn was stopped"};
    // The step withholds tools only where it offers select_tools.
    if (!names_tool(services_.offered, core::tools::names::kSelectTools)) {
        return {.ran = false, .value = requested.tool_name + " is not available in this step"};
    }
    auto arguments = validated_arguments(core::tools::tool_search_definition(), requested);
    if (!arguments) return {.ran = false, .value = std::move(arguments.error())};
    core::llm::ToolCall call;
    call.id = "call_" + core::utils::random_uuid_v4();
    call.function.name = requested.tool_name;
    call.function.arguments = std::move(*arguments);
    if (services_.on_start) services_.on_start(call);
    core::llm::Message result{
        .role = "tool",
        .content = core::tools::script_tool_search(call.function.arguments, services_.withheld),
        .name = call.function.name,
        .tool_call_id = call.id,
    };
    if (services_.on_finish) services_.on_finish(call, result);
    return {.ran = true, .value = std::move(result.content)};
}

std::optional<ScriptToolHost::Admitted>
ScriptToolHost::admit(const core::tools::ToolScriptCall& requested,
                      core::tools::ToolScriptReply& refusal) {
    const auto refuse_unstarted = [&](std::string reason) {
        refusal = {.ran = false, .value = std::move(reason)};
        return std::nullopt;
    };
    if (cancelled()) return refuse_unstarted("the turn was stopped");

    // A script reaches run_terminal_command as Codex's exec_command and
    // write_stdin. The call is checked against the contract the script sees,
    // then becomes the Filo tool's, so every gate and row treats it as one.
    std::optional<core::tools::ScriptToolAlias> alias;
    if (const auto contract = core::tools::script_alias_definition(requested.tool_name)) {
        auto validated = validated_arguments(*contract, requested);
        if (!validated) return refuse_unstarted(std::move(validated.error()));
        alias = core::tools::resolve_script_alias(
            requested.tool_name, *validated,
            services_.session_context.workspace_view().primary().string());
    }
    const std::string& name = alias ? alias->tool_name : requested.tool_name;
    if (!names_tool(services_.offered, name) && !names_tool(services_.withheld, name)) {
        return refuse_unstarted(requested.tool_name + " is not available in this step");
    }
    auto definition = services_.resolve(name);
    if (!definition) return refuse_unstarted(requested.tool_name + " is not available");
    // A translated call carries fields only the alias declares, so it was
    // validated against the alias instead.
    auto arguments = alias ? std::expected<std::string, std::string>(alias->arguments)
                           : validated_arguments(*definition, requested);
    if (!arguments) return refuse_unstarted(std::move(arguments.error()));

    core::llm::ToolCall call;
    call.id = "call_" + core::utils::random_uuid_v4();
    call.function.name = name;
    call.function.arguments = std::move(*arguments);
    if (services_.on_start) services_.on_start(call);

    if (denied_) {
        refusal = refuse(call, "skipped after an earlier denial in this script");
        return std::nullopt;
    }
    // A pre-approved alias (write_stdin) skips the interactive prompt, but
    // still passes through the gate so account-managed deny/ask/read-only
    // policy and PreToolUse hooks cannot be bypassed.
    const ToolApproval approval = services_.approve(
        call, alias && alias->pre_approved);
    if (approval.hook_block) {
        denied_ = true;
        refusal = refuse(call, approval.hook_block->empty()
            ? std::string("blocked by PreToolUse hook")
            : "blocked by PreToolUse hook: " + *approval.hook_block);
        return std::nullopt;
    }
    if (!approval.approved) {
        denied_ = true;
        refusal = refuse(call, "denied by the user");
        return std::nullopt;
    }

    auto planned = plan_tool_call(call, services_.session_context);
    if (approval.read_only_task) planned.accesses = read_all_tool_access();
    return Admitted{
        .call = call,
        .task = {
            .accesses = std::move(planned.accesses),
            .run = [this, call, definition = std::move(definition), alias] {
                auto message = services_.execute(call, definition);
                if (alias) message.content = core::tools::script_alias_result(*alias, message.content);
                return message;
            },
        },
    };
}

} // namespace core::agent
