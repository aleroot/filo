#include "ToolBatch.hpp"

#include "PlanHandoff.hpp"
#include "../tools/ToolNames.hpp"
#include "../utils/JsonUtils.hpp"
#include "../utils/JsonWriter.hpp"
#include "../utils/Uuid.hpp"

#include <format>
#include <utility>

namespace core::agent {

namespace {

using core::tools::schema::ArgumentIssue;
using core::tools::schema::ArgumentIssueCode;

/// Runs the gates in order; the first that says no names the denial.
void run_gates(ToolCallVerdict& verdict,
               const core::llm::ToolCall& call,
               const std::optional<ArgumentIssue>& issue,
               const ToolGates& gates,
               bool after_pause) {
    const auto& name = call.function.name;
    if (gates.memory_disabled && name == core::tools::names::kMemory) {
        verdict.denial = ToolDenial::MemoryDisabled;
        return;
    }
    if (!gates.offered(name)) {
        verdict.denial = ToolDenial::NotOffered;
        return;
    }
    if (gates.withheld_by_mode(name)) {
        verdict.denial = ToolDenial::ReadOnlyMode;
        return;
    }
    if (gates.left_to_execution_model(name)) {
        verdict.denial = ToolDenial::LeftToExecutionModel;
        return;
    }
    if (after_pause) {
        verdict.denial = ToolDenial::SkippedAfterEarlierDenial;
        return;
    }
    const auto approval = gates.approve(call);
    if (approval.hook_block) {
        verdict.denial = ToolDenial::BlockedByHook;
        verdict.reason = *approval.hook_block;
        return;
    }
    verdict.read_only_task = approval.read_only_task;
    if (!approval.approved) {
        verdict.denial = ToolDenial::DeniedByUser;
        return;
    }
    if (!verdict.definition) {
        verdict.denial = ToolDenial::InvalidArguments;
        verdict.reason = "tool not found";
        return;
    }
    if (issue) {
        verdict.denial = ToolDenial::InvalidArguments;
        verdict.reason = issue->message;
        verdict.parameter = issue->parameter;
        if (auto hint = gates.recovery_hint(call, *verdict.definition, *issue)) {
            verdict.recovery_hint = std::move(*hint);
        }
    }
}

} // namespace

ToolCallVerdict judge_tool_call(core::llm::ToolCall& call,
                                const ToolGates& gates,
                                bool after_pause) {
    // OpenAI-compatible streams may omit the id on every delta, and an empty
    // tool_call_id is invalid on that wire.
    if (call.id.empty()) {
        call.id = "call_" + core::utils::random_uuid_v4();
    }

    // Validation cannot deny here: gating must not depend on tool
    // registration, so an argument failure waits for every other gate.
    ToolCallVerdict verdict{.definition = gates.contract(call.function.name)};
    std::optional<ArgumentIssue> issue;
    if (verdict.definition) {
        auto normalized = core::tools::schema::validate_arguments(
            *verdict.definition, call.function.arguments);
        if (normalized) {
            call.function.arguments = std::move(*normalized);
        } else {
            issue = std::move(normalized.error());
            verdict.replay_empty_arguments = issue->code == ArgumentIssueCode::InvalidJson
                || issue->code == ArgumentIssueCode::NotAnObject;
        }
    } else {
        // No schema can classify the arguments of an unknown tool; history
        // keeps them only when they are an object.
        verdict.replay_empty_arguments = !core::utils::json::is_object(call.function.arguments);
    }

    gates.announce(call);
    run_gates(verdict, call, issue, gates, after_pause);
    return verdict;
}

std::string denial_trace(const ToolCallVerdict& verdict, std::string_view mode) {
    switch (verdict.denial) {
    case ToolDenial::None: return {};
    case ToolDenial::MemoryDisabled: return "[memory unavailable for this turn]";
    case ToolDenial::NotOffered: return "[blocked by turn tool allow-list]";
    case ToolDenial::ReadOnlyMode: return std::format("[blocked in {} mode]", mode);
    case ToolDenial::LeftToExecutionModel: return "[left to the execution model]";
    case ToolDenial::SkippedAfterEarlierDenial: return "[skipped after earlier denial]";
    case ToolDenial::BlockedByHook:
        return verdict.reason.empty()
            ? std::string("[blocked by PreToolUse hook]")
            : std::format("[blocked by PreToolUse hook: {}]", verdict.reason);
    case ToolDenial::DeniedByUser: return "[denied by user]";
    case ToolDenial::TurnStopped: return "[not run: the turn was stopped]";
    case ToolDenial::InvalidArguments:
        return verdict.definition
            ? std::format("[invalid tool arguments: {}]", verdict.reason)
            : std::format("[invalid tool call: {}]", verdict.reason);
    }
    return {};
}

std::string denial_result(const ToolCallVerdict& verdict) {
    switch (verdict.denial) {
    case ToolDenial::InvalidArguments: {
        // The parameter at fault and a hint give the model a correction path.
        core::utils::JsonWriter writer(96);
        {
            auto object = writer.object();
            writer.kv_str("error", "Invalid tool arguments: " + verdict.reason);
            if (!verdict.parameter.empty()) {
                writer.comma().kv_str("parameter", verdict.parameter);
            }
            if (!verdict.recovery_hint.empty()) {
                writer.comma().kv_str("recovery_hint", verdict.recovery_hint);
            }
        }
        return std::move(writer).take();
    }
    case ToolDenial::SkippedAfterEarlierDenial:
        return R"({"error":"Tool call skipped after a previous denial in this step."})";
    case ToolDenial::MemoryDisabled:
        return R"({"error":"Memory is unavailable for the rest of this turn after repeated write failures. Continue the user's task without memory."})";
    case ToolDenial::NotOffered:
        return R"({"error":"Tool call blocked by the turn tool allow-list."})";
    case ToolDenial::ReadOnlyMode:
        return R"({"error":"This mode is read-only: the tool is not available."})";
    case ToolDenial::LeftToExecutionModel:
        return R"({"error":"Plan mode is on: the execution model makes the edits. Call exit_plan_mode with the plan."})";
    case ToolDenial::BlockedByHook:
        return std::format(R"({{"error":"Tool call blocked by PreToolUse hook: {}"}})",
                           core::utils::escape_json_string(verdict.reason));
    case ToolDenial::TurnStopped:
        return R"({"error":"Tool call not run: the user stopped the turn before it started."})";
    case ToolDenial::DeniedByUser:
    case ToolDenial::None:
        break;
    }
    return R"({"error":"Tool call denied by user."})";
}

void stop_unrun_calls(std::vector<ToolCallVerdict>& verdicts,
                      std::span<core::llm::ToolCall> calls) {
    for (auto& verdict : verdicts) {
        if (verdict.approved()) verdict.denial = ToolDenial::TurnStopped;
    }
    for (std::size_t i = verdicts.size(); i < calls.size(); ++i) {
        if (calls[i].id.empty()) calls[i].id = "call_" + core::utils::random_uuid_v4();
        // Never judged: history replays its arguments only when they are an
        // object, as for any call no schema classified.
        verdicts.push_back(ToolCallVerdict{
            .denial = ToolDenial::TurnStopped,
            .replay_empty_arguments = !core::utils::json::is_object(calls[i].function.arguments),
        });
    }
}

bool is_withheld_when_read_only(std::string_view tool_name) noexcept {
    return core::tools::names::is_write_destructive_tool(tool_name)
        || is_plan_handoff_tool(tool_name);
}

bool reconcile_tool_calls(std::vector<core::llm::Message>& history,
                          std::span<const core::llm::ToolCall> calls,
                          std::span<const ToolCallVerdict> verdicts) {
    if (history.empty() || history.back().role != "assistant"
        || history.back().tool_calls.size() != calls.size()
        || calls.size() != verdicts.size()) {
        return false;
    }

    auto& persisted_calls = history.back().tool_calls;
    for (std::size_t i = 0; i < persisted_calls.size(); ++i) {
        const auto& persisted = persisted_calls[i];
        if (persisted.function.name != calls[i].function.name
            || (!persisted.id.empty() && persisted.id != calls[i].id)) {
            return false;
        }
    }

    for (std::size_t i = 0; i < persisted_calls.size(); ++i) {
        auto& persisted = persisted_calls[i];
        const auto& call = calls[i];
        if (persisted.id != call.id) persisted.id = call.id;
        if (persisted.type != call.type) persisted.type = call.type;
        const std::string_view replay_arguments = verdicts[i].replay_empty_arguments
            ? "{}"
            : std::string_view(call.function.arguments);
        if (persisted.function.arguments != replay_arguments) {
            persisted.function.arguments.assign(replay_arguments);
        }
    }
    return true;
}

ToolBatchTally tally_tool_batch(std::span<const core::llm::ToolCall> calls,
                                std::span<const ToolCallVerdict> verdicts,
                                std::span<const core::llm::Message> results) {
    ToolBatchTally tally;
    for (std::size_t i = 0; i < results.size(); ++i) {
        const bool ok = !core::tools::is_tool_error(results[i].content);
        const auto& call = calls[i];
        const auto denial = verdicts[i].denial;
        bool memory_failure = false;
        if (denial == ToolDenial::MemoryDisabled) {
            tally.rejected_disabled_memory = true;
            memory_failure = !ok;
        } else if ((denial == ToolDenial::None || denial == ToolDenial::InvalidArguments)
                   && call.function.name == core::tools::names::kMemory) {
            const auto action =
                core::utils::json::string_field(call.function.arguments, "action");
            if (action == "remember" || action == "update" || action == "merge") {
                if (ok) {
                    tally.memory_write_succeeded = true;
                } else {
                    ++tally.failed_memory_writes;
                    memory_failure = true;
                }
            }
        }
        if (memory_failure) continue;
        ++tally.counted;
        if (!ok) ++tally.counted_failures;
    }
    return tally;
}

AfterToolBatch after_tool_batch(const ToolBatchEnding& ending) noexcept {
    if (ending.stop_requested) return AfterToolBatch::End;
    if (ending.final_handoff) {
        return ending.handoff_asked_again ? AfterToolBatch::End
                                          : AfterToolBatch::AskForHandoffWithoutTools;
    }
    // A denial always pauses, even when another call of the batch used
    // disabled memory.
    if (ending.paused) return AfterToolBatch::End;
    if (ending.rejected_disabled_memory) {
        return !ending.tools_allowed || ending.final_answer_asked
            ? AfterToolBatch::End
            : AfterToolBatch::AskForFinalAnswer;
    }
    if (ending.repeating) {
        return ending.final_answer_asked ? AfterToolBatch::End
                                         : AfterToolBatch::AskForFinalAnswer;
    }
    return AfterToolBatch::Continue;
}

} // namespace core::agent
