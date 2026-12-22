#pragma once

/**
 * @file ToolBatch.hpp
 * @brief What the agent decides about the tool calls of one step.
 *
 * A step's calls pass through gates (judge_tool_call), the history keeps a
 * replay-safe copy of them (reconcile_tool_calls), a call that did not run is
 * answered with why (denial_result), and once the batch ran its results decide
 * how the turn goes on (tally_tool_batch, after_tool_batch). The Agent runs the
 * batch; the decisions are made here, apart from its state, so each can be
 * tested on its own.
 */

#include "ToolApproval.hpp"
#include "../llm/Models.hpp"
#include "../tools/Tool.hpp"
#include "../tools/ToolSchema.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace core::agent {

/// Why a call of a tool batch did not run, in the order the gates are tried.
enum class ToolDenial : std::uint8_t {
    None,
    /// Memory is off for the rest of the turn after repeated write failures.
    MemoryDisabled,
    /// The step did not offer the tool.
    NotOffered,
    /// The mode is read-only and withholds the tool.
    ReadOnlyMode,
    /// Plan mode: the execution model makes the edits.
    LeftToExecutionModel,
    /// An earlier call of the batch was denied.
    SkippedAfterEarlierDenial,
    BlockedByHook,
    DeniedByUser,
    /// No tool has the name, or the arguments break the tool's contract.
    InvalidArguments,
    /// The user stopped the turn before the call ran.
    TurnStopped,
};

/// What the gates decided about one call of a batch.
struct ToolCallVerdict {
    ToolDenial denial = ToolDenial::None;
    /// An approved delegated task that only reads: scheduled as a reader.
    bool read_only_task = false;
    /// The arguments are not a JSON object, so history replays `{}` instead.
    bool replay_empty_arguments = false;
    /// The tool's argument contract; empty when no tool has the name.
    std::optional<core::tools::ToolDefinition> definition;
    /// The hook's reason (BlockedByHook) or the argument error (InvalidArguments).
    std::string reason;
    /// The parameter at fault and how to fix it (InvalidArguments).
    std::string parameter;
    std::string recovery_hint;

    [[nodiscard]] bool approved() const noexcept { return denial == ToolDenial::None; }
    /// A hook or the user said no: the rest of the batch is skipped and the
    /// turn pauses once the batch is answered.
    [[nodiscard]] bool pauses_turn() const noexcept {
        return denial == ToolDenial::BlockedByHook || denial == ToolDenial::DeniedByUser;
    }
};

/// What judging a call consults besides the call itself.
struct ToolGates {
    /// The argument contract of a tool; empty when no tool has that name.
    std::function<std::optional<core::tools::ToolDefinition>(const std::string& name)> contract;
    /// Told about the call once its id and arguments are settled, before any
    /// gate runs, so the hook, the prompt, the transcript and the executor all
    /// see the same bytes.
    std::function<void(const core::llm::ToolCall&)> announce;
    bool memory_disabled = false;
    std::function<bool(const std::string& name)> offered;
    std::function<bool(const std::string& name)> withheld_by_mode;
    std::function<bool(const std::string& name)> left_to_execution_model;
    /// The PreToolUse hook, then the permission check.
    std::function<ToolApproval(const core::llm::ToolCall&)> approve;
    /// A hint for arguments the contract refused, when one is known.
    std::function<std::optional<std::string>(const core::llm::ToolCall&,
                                             const core::tools::ToolDefinition&,
                                             const core::tools::schema::ArgumentIssue&)>
        recovery_hint;
};

/// Settles @p call (gives it an id when the stream sent none, normalises its
/// arguments against the tool's contract) and runs it through @p gates.
/// @p after_pause: an earlier call of the batch paused the turn. An argument
/// failure is reported only for a call that cleared every other gate, so an
/// unknown or mis-shaped call never hides a denial.
[[nodiscard]] ToolCallVerdict judge_tool_call(core::llm::ToolCall& call,
                                              const ToolGates& gates,
                                              bool after_pause);

/// The transcript line for a call that did not run; @p mode names a
/// read-only mode.
[[nodiscard]] std::string denial_trace(const ToolCallVerdict& verdict, std::string_view mode);

/// The tool result that tells the model why its call did not run.
[[nodiscard]] std::string denial_result(const ToolCallVerdict& verdict);

/// Whether a read-only mode (PLAN, RESEARCH) withholds @p tool_name: it
/// writes, or hands the turn to a model that would.
[[nodiscard]] bool is_withheld_when_read_only(std::string_view tool_name) noexcept;

/// Settles a batch the user stopped before any call ran: each approved or
/// unjudged call becomes TurnStopped, and an unjudged call without an id gets
/// one, so every call can be answered. @p verdicts holds the calls judged so
/// far, in call order.
void stop_unrun_calls(std::vector<ToolCallVerdict>& verdicts, std::span<core::llm::ToolCall> calls);

/// Makes the assistant message that closes @p history carry @p calls as they
/// ran: the ids given while judging, and `{}` for arguments that are not an
/// object. False, changing nothing, when that message is not the one that
/// made these calls.
[[nodiscard]] bool reconcile_tool_calls(std::vector<core::llm::Message>& history,
                                        std::span<const core::llm::ToolCall> calls,
                                        std::span<const ToolCallVerdict> verdicts);

/// How a batch's calls fared, as the loop breaker and the memory gate count.
struct ToolBatchTally {
    /// Calls the loop breaker counts: memory failures are left out, as memory
    /// has its own bounded recovery.
    int counted = 0;
    int counted_failures = 0;
    int failed_memory_writes = 0;
    bool memory_write_succeeded = false;
    /// The model called memory after it was turned off for the turn.
    bool rejected_disabled_memory = false;

    [[nodiscard]] bool all_failed() const noexcept {
        return counted > 0 && counted_failures == counted;
    }
};

[[nodiscard]] ToolBatchTally tally_tool_batch(std::span<const core::llm::ToolCall> calls,
                                              std::span<const ToolCallVerdict> verdicts,
                                              std::span<const core::llm::Message> results);

/// How a turn goes on once a batch is answered.
enum class AfterToolBatch : std::uint8_t {
    End,
    /// Take the next step.
    Continue,
    /// A worker's final handoff called a tool: ask for the handoff again,
    /// offered no tools.
    AskForHandoffWithoutTools,
    /// Ask for a final answer, offered no tools.
    AskForFinalAnswer,
};

/// What decides how a turn goes on after a batch.
struct ToolBatchEnding {
    bool stop_requested = false;
    /// The step was a worker's final handoff, and whether it was already asked
    /// again without tools.
    bool final_handoff = false;
    bool handoff_asked_again = false;
    /// A hook or the user denied a call.
    bool paused = false;
    bool rejected_disabled_memory = false;
    /// The deduplicator saw the model repeat itself.
    bool repeating = false;
    bool tools_allowed = true;
    bool final_answer_asked = false;
};

[[nodiscard]] AfterToolBatch after_tool_batch(const ToolBatchEnding& ending) noexcept;

} // namespace core::agent
