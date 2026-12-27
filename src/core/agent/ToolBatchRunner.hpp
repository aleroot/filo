#pragma once

/**
 * @file ToolBatchRunner.hpp
 * @brief Runs the tool calls one step of a turn ended with.
 *
 * Internal to the Agent: only Agent.cpp and ToolBatchRunner.cpp include it.
 * The runner judges every call (ToolBatch.hpp holds the policy), runs the
 * approved ones through the scheduler, records the results and goes on with
 * the turn, or ends it. It is nested in Agent because running a call still
 * needs the Agent's tool dispatch, history and accounting; those move out as
 * they get owners of their own.
 */

#include "Agent.hpp"
#include "ToolBatch.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace core::agent {

class Agent::ToolBatchRunner {
public:
    /// The calls, and the step they ended.
    struct Batch {
        std::vector<core::llm::ToolCall> calls;
        /// The step's completion tokens and cost attributed to each call.
        std::vector<std::pair<int32_t, int64_t>> cost_attribution;
        std::function<void(const std::string&)> text_callback;
        std::function<void(const std::string&, const std::string&)> tool_callback;
        std::function<void()> done_callback;
        TurnCallbacks turn_callbacks;
        std::shared_ptr<TurnState> turn_state;
        core::context::SessionContext session_context;
        std::string provider_name;
        /// The request the step answered: its tools are all a call may use.
        std::shared_ptr<const core::llm::ChatRequest> request;
    };

    ToolBatchRunner(std::shared_ptr<Agent> agent, Batch batch);

    /// Runs the batch and goes on with the turn. Ends the turn, never
    /// throws, when anything fails.
    void run() noexcept;

private:
    struct Results {
        std::vector<core::llm::Message> messages;
        /// The deduplicator saw the model repeat itself.
        bool repeating = false;
    };

    /// Whether the turn still stands once the calls are judged.
    enum class Judged : std::uint8_t {
        Ready,
        /// The user stopped the turn: no call runs, each is answered.
        Stopped,
        /// The conversation was replaced: it no longer holds the calls.
        Replaced,
    };
    [[nodiscard]] Judged judge();
    /// Answers every call of a batch stopped while it was judged, so the
    /// history pairs each call with a result, and ends the turn.
    void answer_stopped_batch();
    /// The assistant message persisted with the calls takes the ids and the
    /// replay-safe arguments judging settled. False ends the turn.
    [[nodiscard]] bool reconcile_history();
    /// An AUTO turn takes the repository writer lease a mutating batch needs.
    void prepare_auto_turn();
    [[nodiscard]] Results execute();
    /// Runs one approved call; its result as history keeps it, before
    /// deduplication. @p task is the user's latest prompt.
    [[nodiscard]] core::llm::Message run_approved(const core::llm::ToolCall& call,
                                                  const ToolCallVerdict& verdict,
                                                  const ToolCallScope& scope,
                                                  std::string_view task);
    /// The turn's gates for the nested calls of @p parent_call_id's script.
    [[nodiscard]] NestedCallGates nested_gates(std::string parent_call_id, std::string mode);
    /// A result fit for history: condensed, and kept whole in the tool result
    /// store when condensing lost what the model may need.
    [[nodiscard]] core::llm::Message condense(const core::llm::ToolCall& call,
                                              std::string result,
                                              std::string_view task,
                                              bool completed_script);
    /// Records what each result cost and appends them to history; empty when
    /// the turn moved on.
    [[nodiscard]] std::optional<ToolBatchTally> record(std::vector<core::llm::Message> results);
    void go_on(const ToolBatchTally& tally, bool repeating, bool stop_requested);
    void finish();

    std::shared_ptr<Agent> agent_;
    Batch batch_;
    std::vector<ToolCallVerdict> verdicts_;
};

} // namespace core::agent
