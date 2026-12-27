#pragma once

/**
 * @file ReplyStream.hpp
 * @brief Takes the reply to one step's request as the provider streams it.
 *
 * Internal to the Agent: only Agent.cpp and ReplyStream.cpp include it. The
 * stream collects the reply (text, reasoning, tool calls, continuation
 * state), cuts it when it loops, and once it ends records what it cost and
 * decides how the turn goes on: a recovery (ReplyRecovery.hpp), the tool
 * batch (ToolBatchRunner.hpp), or the end of the turn once completion hooks
 * accept the answer.
 */

#include "Agent.hpp"
#include "ReplyRecovery.hpp"

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace core::agent {

class Agent::ReplyStream {
public:
    /// The step whose request the reply answers.
    struct Step {
        std::shared_ptr<core::llm::LLMProvider> provider;
        std::string provider_name;
        std::shared_ptr<const core::llm::ChatRequest> request;
        std::chrono::system_clock::time_point started_at;
        /// How much history the request was built from.
        std::size_t history_size = 0;
        /// What the request carries, so the prompt size its response
        /// reports calibrates the estimate.
        core::context::ContextMeasurement measurement;
        core::context::SessionContext session_context;
        TurnCallbacks turn_callbacks;
        std::shared_ptr<TurnState> turn_state;
        std::function<void(const std::string&)> text_callback;
        std::function<void(const std::string&, const std::string&)> tool_callback;
        std::function<void()> done_callback;
    };

    ReplyStream(std::shared_ptr<Agent> agent, Step step);

    /// Takes one chunk of the reply. A reply stuck in a loop is cut here:
    /// the looped output leaves the reply, so the next request does not show
    /// the model its own loop, and the turn goes on from before it.
    void on_chunk(const core::llm::StreamChunk& chunk);

    /// The provider's stream_response() returned. A continuation the reply
    /// asked for while it was on the stack runs now.
    void stream_returned();

    /// Asks the provider to end this step's response while it is still being
    /// written, keeping what it finished. Nothing is asked once it ended.
    void end_response_early();

    /// The first terminal event ends the reply.
    [[nodiscard]] bool end_reply();

private:
    void take(const core::llm::StreamChunk& chunk);
    void cut_loop(core::llm::ReplyLoopTrip trip);
    /// The user stopped the turn: what arrived is kept.
    void stop_turn();
    /// The provider restarts the request; what arrived is dropped.
    void reset_attempt(const core::llm::StreamChunk& chunk);
    /// Compacts and sends again when the provider refused the request as
    /// larger than its context window, before any output.
    [[nodiscard]] bool recover_context_overflow(const core::llm::StreamChunk& chunk);
    void accumulate(const core::llm::StreamChunk& chunk);
    void finish(const core::llm::StreamChunk& chunk);
    /// Records the speed the response ran at, and tells the user when fast
    /// mode fell back to standard speed or came back.
    void observe_speed(const core::llm::SpeedOutcome& outcome);
    void record_usage(const core::llm::StreamChunk& chunk);
    /// The reply as history keeps it.
    [[nodiscard]] core::llm::Message reply_message(const ReplyEnd& end) const;
    /// A provider-side advisor call paused the turn: the provider finishes
    /// it when the same turn is sent again.
    [[nodiscard]] bool resume_advisor(const core::llm::StreamChunk& chunk,
                                      const core::llm::Message& reply);
    /// Keeps the partial @p reply, asks the model to go on with @p prompt
    /// (or sends the request again when it is empty), and takes a new step.
    void resume(const std::string& status,
                std::string_view prompt,
                const std::optional<core::llm::ContinuationItem>& native_prompt,
                const core::llm::Message& reply);
    /// A reply without tool calls: the turn ends once completion hooks accept
    /// it, or goes on when they or the user ask for more.
    void complete(const core::llm::Message& reply);
    /// Asks the model to go on with @p message.
    void continue_with(std::string_view status, std::string message);
    void fail_with(const std::string& message);
    void run_tool_batch();

    void show_status(const std::string& status) const;
    /// Persists @p message; false when the turn moved on.
    [[nodiscard]] bool append_to_history(core::llm::Message message);
    void mark_failed();
    /// Runs @p continuation once stream_response() returned: a provider may
    /// hold its own locks across the callback (llama.cpp serializes
    /// inference), so re-entering it from inside would deadlock. One asked
    /// for after it returned runs straight away.
    void later(std::function<void()> continuation);
    void take_next_step_later();
    void done() const;

    std::shared_ptr<Agent> agent_;
    Step step_;
    std::string subject_;

    // The reply so far.
    std::string text_;
    std::string reasoning_;
    std::string reasoning_protocol_;
    std::vector<core::llm::ToolCall> calls_;
    std::vector<core::llm::ContinuationItem> continuation_;
    /// The request's completion tokens and cost attributed to each call.
    std::vector<std::pair<int32_t, int64_t>> cost_attribution_;

    /// A transport must have exactly one terminal event; only the first may
    /// persist history or launch tools.
    std::atomic<bool> ended_{false};
    /// Held while the reply ends and while a request to end the response
    /// early reaches the provider: the two must not interleave.
    std::mutex ended_mutex_;

    core::llm::ReplyLoopGuard loop_guard_;
    bool loop_tripped_ = false;
    std::optional<core::llm::ReplyLoopTrip> loop_;

    std::mutex continuation_mutex_;
    bool stream_returned_ = false;
    std::function<void()> pending_continuation_;
};

} // namespace core::agent
