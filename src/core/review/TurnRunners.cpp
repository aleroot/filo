#include "TurnRunner.hpp"

#include "Prompt.hpp"

#include "../llm/Models.hpp"
#include "../logging/Logger.hpp"
#include "../utils/DetachedWorkTracker.hpp"
#include "../utils/StringUtils.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <format>
#include <mutex>
#include <ranges>
#include <thread>
#include <utility>

namespace core::review {
namespace {

using core::utils::str::trim_ascii_copy;

[[nodiscard]] bool contains_stop_marker(std::string_view text) noexcept {
    return text.find(kStopMarker) != std::string_view::npos;
}

[[nodiscard]] bool cancelled(const std::function<bool()>& cancellation_requested) {
    return cancellation_requested && cancellation_requested();
}

// Collapses an agent notice into a single reportable line. Status text can run
// to several lines; the review card and the transcript both want one.
[[nodiscard]] std::string first_line(std::string_view text,
                                     std::string_view fallback) {
    for (const auto line : std::views::split(text, '\n')) {
        const auto trimmed = trim_ascii_copy(std::string_view(line.begin(), line.end()));
        if (!trimmed.empty()) {
            return trimmed;
        }
    }
    return std::string(fallback);
}

// Shared sink for one agent turn.
//
// Agent::send_message is only synchronous while the model answers with plain
// text: as soon as a step produces tool calls the agent hands the rest of the
// turn to a detached thread and returns. A review turn that is allowed to use
// read-only tools therefore used to come back instantly with no text ("the
// model returned an empty review response") while the real turn kept writing
// into the caller's stack. The state lives on the heap and the caller blocks
// until the agent's done callback fires, so a late callback can never touch a
// destroyed frame.
struct TurnSink {
    std::mutex mutex;
    std::condition_variable cv;
    bool done = false;
    std::string text;
    std::string status;
    bool interrupted = false;
    int tools_run = 0;
    bool thread_exited = false;
    /// Set when the turn threw instead of completing.
    std::string exception;
    /// Last sign of life (answer or reasoning text, a step, a tool call). The
    /// review only gives up on a turn that has gone quiet: a unit that is
    /// still reading code is working, not hung.
    std::chrono::steady_clock::time_point last_activity = std::chrono::steady_clock::now();

    void touch() {
        std::lock_guard lock(mutex);
        last_activity = std::chrono::steady_clock::now();
    }

    [[nodiscard]] std::chrono::steady_clock::time_point last_active() {
        std::lock_guard lock(mutex);
        return last_activity;
    }

    void append_text(const std::string& chunk) {
        std::lock_guard lock(mutex);
        last_activity = std::chrono::steady_clock::now();
        text += chunk;
        if (chunk.find(kStopMarker) != std::string_view::npos) {
            interrupted = true;
        }
    }

    /// The turn threw before it could report completion.
    template <typename Restore>
    void fail(std::string message, Restore& restore) {
        bool already_done = false;
        {
            std::lock_guard lock(mutex);
            already_done = done;
            if (!already_done) exception = std::move(message);
        }
        if (already_done) return;
        restore();
        finish();
    }

    void mark_thread_exited() {
        {
            std::lock_guard lock(mutex);
            thread_exited = true;
        }
        cv.notify_all();
    }

    bool wait_for_thread_exit(std::chrono::milliseconds timeout) {
        std::unique_lock lock(mutex);
        return cv.wait_for(lock, timeout, [this] { return thread_exited; });
    }

    /// The turn reported its end (the agent has released turn_in_progress)
    /// and the thread that ran send_message has exited, dropping its agent
    /// reference. A turn that went on to use tools leaves send_message, and
    /// its thread, long before it ends: that exit alone does not free the
    /// agent for another turn.
    bool wait_for_turn_end(std::chrono::milliseconds timeout) {
        std::unique_lock lock(mutex);
        return cv.wait_for(lock, timeout, [this] { return done && thread_exited; });
    }

    void append_status(const std::string& chunk) {
        std::lock_guard lock(mutex);
        last_activity = std::chrono::steady_clock::now();
        status += chunk;
    }

    void finish() {
        {
            std::lock_guard lock(mutex);
            done = true;
        }
        cv.notify_all();
    }

    void wait() {
        std::unique_lock lock(mutex);
        cv.wait(lock, [this] { return done; });
    }

    bool wait_for(std::chrono::milliseconds timeout) {
        std::unique_lock lock(mutex);
        return cv.wait_for(lock, timeout, [this] { return done; });
    }
};

} // namespace

namespace {

// The outcome of a turn whose sink reports it ended: its answer, or why it
// has none.
[[nodiscard]] TurnRunner::Response finished_response(TurnSink& sink,
                                                     core::agent::Agent& agent) {
    TurnRunner::Response response;
    std::string collected;
    std::string status;
    std::string exception;
    bool interrupted = false;
    {
        std::lock_guard lock(sink.mutex);
        collected = sink.text;
        status = sink.status;
        exception = sink.exception;
        interrupted = sink.interrupted;
        response.tools_run = sink.tools_run;
    }
    if (!exception.empty()) {
        response.error = std::move(exception);
        response.failed_at_provider = true;
        return response;
    }

    response.text = trim_ascii_copy(collected);
    response.interrupted = interrupted
        || agent.is_stop_requested()
        || contains_stop_marker(response.text);
    if (response.interrupted) {
        return response;
    }

    // A provider/transport failure arrives as ordinary streamed text. Without
    // this the error body would be parsed as a review and reported as a
    // review finding.
    if (agent.last_turn_failed()) {
        response.error = response.text.empty()
            ? first_line(trim_ascii_copy(status), "the model turn failed")
            : response.text;
        response.failed_at_provider = true;
        response.text.clear();
        return response;
    }
    if (response.text.empty()) {
        response.error = first_line(
            trim_ascii_copy(status),
            "the model returned an empty review response");
    }
    return response;
}

inline constexpr std::string_view kNothingToContinue = "there is no earlier review turn to continue";

[[nodiscard]] std::string hard_cap_error(const TurnTimeouts& timeouts) {
    return std::format("the reviewer was still working after {} minutes",
                       std::chrono::duration_cast<std::chrono::minutes>(timeouts.hard_cap).count());
}

// Gives a stopped turn a moment to report that it ended, so its completion
// callback (which restores the agent's history) is not raced. A broken
// transport must not hold the review worker forever.
void wait_for_cancellation_grace(TurnSink& sink) {
    static constexpr auto kCancellationGrace = std::chrono::seconds(2);
    static_cast<void>(sink.wait_for(
        std::chrono::duration_cast<std::chrono::milliseconds>(kCancellationGrace)));
}

// A turn that went quiet past the idle limit. It keeps running until it
// answers, reaches the hard cap, the user stops the review, or the engine
// abandons it because another reviewer answered first.
class PendingAgentTurn final : public PendingTurn {
public:
    PendingAgentTurn(std::shared_ptr<core::agent::Agent> agent,
                     std::shared_ptr<TurnSink> sink,
                     std::function<bool()> cancellation_requested,
                     std::chrono::steady_clock::time_point deadline,
                     TurnTimeouts timeouts)
        : agent_(std::move(agent)),
          sink_(std::move(sink)),
          cancellation_requested_(std::move(cancellation_requested)),
          deadline_(deadline),
          timeouts_(timeouts) {}

    ~PendingAgentTurn() override { abandon(); }

    PendingAgentTurn(const PendingAgentTurn&) = delete;
    PendingAgentTurn& operator=(const PendingAgentTurn&) = delete;

    std::optional<TurnRunner::Response> wait_for(std::chrono::milliseconds timeout) override {
        if (outcome_.has_value()) return outcome_;
        const auto until = std::chrono::steady_clock::now() + timeout;
        for (;;) {
            const auto now = std::chrono::steady_clock::now();
            const auto slice = std::min<std::chrono::steady_clock::duration>(
                std::chrono::milliseconds(100),
                std::max<std::chrono::steady_clock::duration>(until - now, std::chrono::milliseconds(0)));
            if (sink_->wait_for(std::chrono::duration_cast<std::chrono::milliseconds>(slice))) {
                outcome_ = finished_response(*sink_, *agent_);
                return outcome_;
            }
            if (cancelled(cancellation_requested_)) {
                abandon();
                wait_for_cancellation_grace(*sink_);
                TurnRunner::Response stopped;
                stopped.interrupted = true;
                outcome_ = std::move(stopped);
                return outcome_;
            }
            if (std::chrono::steady_clock::now() >= deadline_) {
                abandon();
                wait_for_cancellation_grace(*sink_);
                TurnRunner::Response capped;
                capped.timed_out = true;
                capped.error = hard_cap_error(timeouts_);
                outcome_ = std::move(capped);
                return outcome_;
            }
            if (std::chrono::steady_clock::now() >= until) return std::nullopt;
        }
    }

    void abandon() override {
        {
            std::lock_guard lock(sink_->mutex);
            if (sink_->done) return;
        }
        if (!abandoned_.exchange(true)) agent_->request_stop();
    }

private:
    std::shared_ptr<core::agent::Agent> agent_;
    std::shared_ptr<TurnSink> sink_;
    std::function<bool()> cancellation_requested_;
    std::chrono::steady_clock::time_point deadline_;
    TurnTimeouts timeouts_;
    std::atomic_bool abandoned_{false};
    std::optional<TurnRunner::Response> outcome_;
};

} // namespace

AgentTurnRunner::AgentTurnRunner(
    std::shared_ptr<core::agent::Agent> agent,
    std::function<bool()> cancellation_requested,
    TurnTimeouts timeouts,
    TurnObserver on_turn_end)
    : agent_(std::move(agent)),
      cancellation_requested_(std::move(cancellation_requested)),
      timeouts_(timeouts),
      on_turn_end_(std::move(on_turn_end)) {}

AgentTurnRunner::~AgentTurnRunner() {
    if (!previous_turn_ended_ || previous_turn_ended_(std::chrono::milliseconds(0))) return;
    // A turn this runner handed back is still running, and nobody is left to
    // collect it. Stopped and given a bounded wait, it releases the agent here
    // instead of later, from a thread nobody joins, possibly while the
    // process is already tearing down what the agent uses.
    agent_->request_stop();
    static constexpr auto kStoppedTurnGrace = std::chrono::seconds(2);
    if (!previous_turn_ended_(kStoppedTurnGrace)) {
        core::logging::warn("A stopped review turn was still running when its runner was "
                            "discarded; it is left to end on its own");
    }
}

std::unique_ptr<TurnRunner> AgentTurnRunner::fork_for_parallel_request() const {
    if (!agent_) {
        return {};
    }

    const auto provider = agent_->get_provider();
    if (!provider || !provider->capabilities().supports_parallel_requests) {
        return {};
    }

    auto isolated_provider = provider->fork_for_parallel_request();
    if (!isolated_provider) {
        return {};
    }

    auto isolated_agent = agent_->make_isolated_agent(std::move(isolated_provider));
    if (!isolated_agent) {
        return {};
    }
    return std::make_unique<AgentTurnRunner>(
        std::move(isolated_agent),
        cancellation_requested_,
        timeouts_,
        on_turn_end_);
}

TurnRunner::Response AgentTurnRunner::run(const Request& request) {
    Response response;
    if (!agent_) {
        response.error = "Review requires an active agent session.";
        return response;
    }

    if (previous_turn_ended_) {
        if (!previous_turn_ended_(timeouts_.idle)) {
            response.timed_out = true;
            response.error = "the reviewer's previous turn never returned";
            return response;
        }
        previous_turn_ended_ = {};
    }

    std::vector<core::llm::Message> start;
    {
        std::lock_guard lock(conversation_->mutex);
        if (request.continue_conversation) {
            if (!conversation_->complete) {
                response.error = std::string(kNothingToContinue);
                return response;
            }
            start = conversation_->messages;
        }
        // Until this turn completes, there is nothing to continue.
        conversation_->complete = false;
        conversation_->messages.clear();
    }

    const auto history = agent_->get_history();
    const auto mode = agent_->get_mode();
    const auto summary = agent_->get_context_summary();

    auto sink = std::make_shared<TurnSink>();
    core::agent::Agent::TurnCallbacks callbacks{
        .allow_efficiency_rotation = false,
        .allow_background_memory_review = false,
        .min_context_utilization_for_rotation = kReviewRotationMinContextUtilization,
    };
    // Agent notices ("hit an output limit; continuing automatically") are not
    // part of the model's answer. Routing them to their own sink keeps the JSON
    // the parser sees clean.
    callbacks.on_status_log = [sink](const std::string& chunk) {
        sink->append_status(chunk);
    };
    callbacks.on_tool_finish = [sink](const core::llm::ToolCall&, const core::llm::Message&) {
        std::lock_guard lock(sink->mutex);
        sink->last_activity = std::chrono::steady_clock::now();
        ++sink->tools_run;
    };
    callbacks.on_tool_start = [sink](const core::llm::ToolCall&) { sink->touch(); };
    callbacks.on_step_begin = [sink] { sink->touch(); };
    callbacks.on_reasoning = [sink](const std::string&) { sink->touch(); };
    callbacks.effort_override = request.effort;
    callbacks.max_tokens_override = request.max_tokens;
    callbacks.max_steps_override = request.max_steps;
    // A unit still reading code at its step limit answers with what it has
    // instead of ending with no answer at all.
    callbacks.reserve_final_step = true;
    callbacks.final_step_instruction =
        "This is your final step: no more tools. Answer now with the JSON this conversation "
        "asks for, from what you have already read. Leave out any finding you could not confirm.";
    // json_object + tool calls is rejected by several providers. Turns that
    // may use tools emit JSON as the final assistant message instead.
    if (request.json_object && request.allowed_tools.empty()) {
        callbacks.response_format_override = core::llm::ResponseFormat{
            .type = core::llm::ResponseFormat::Type::JsonObject,
        };
    }
    if (request.allowed_tools.empty()) {
        callbacks.allowed_tools = {"__filo_no_tools__"};
    } else {
        callbacks.allowed_tools = request.allowed_tools;
    }

    // A review unit is an independent request. Sending the live conversation
    // history with every group turns a 20-group review into repeated large
    // prompts and makes latency grow with unrelated chat state. Keep the
    // session's system/tool configuration, but give the unit its own history
    // (empty, or the conversation it continues); the original transcript is
    // restored after the turn below.
    agent_->load_history(std::move(start), "", mode, core::agent::Agent::HistoryLoad::Detach);
    // Restore the host transcript from the completion callback itself. The
    // callback runs after Agent releases turn_in_progress, so a timeout can
    // safely return without racing a late provider/tool completion. The
    // unit's own conversation is kept first, for a turn that continues it.
    auto restore_history = [agent = agent_, history, summary, mode,
                            conversation = conversation_,
                            on_turn_end = on_turn_end_]() mutable {
        if (on_turn_end) on_turn_end(*agent);
        auto unit = agent->get_history();
        {
            std::lock_guard lock(conversation->mutex);
            conversation->messages = std::move(unit);
            conversation->complete = !agent->last_turn_failed();
        }
        agent->load_history(std::move(history), summary, mode,
                            core::agent::Agent::HistoryLoad::Reattach);
    };
    // The turn runs on its own thread. Agent::send_message streams the first
    // model step on the calling thread, so calling it here would leave a
    // transport that never answers out of reach of both the timeout and the
    // user's stop below until the step ended on its own.
    std::thread turn(core::utils::DetachedWorkTracker::track([captured_agent = agent_,
                      captured_prompt = request.prompt,
                      captured_sink = sink,
                      captured_restore = std::move(restore_history),
                      captured_callbacks = std::move(callbacks)]() mutable {
        const auto sink = std::move(captured_sink);
        {
            // A lambda's captures die only after it returns, which is after
            // the exit below is reported. Moved here, the agent reference
            // and the history copies are released before it: a waiter told
            // the thread exited may drop the last other reference to the
            // agent.
            const auto agent = std::move(captured_agent);
            const auto prompt = std::move(captured_prompt);
            auto restore_history = std::move(captured_restore);
            try {
                agent->send_message(
                    prompt,
                    [sink](const std::string& chunk) { sink->append_text(chunk); },
                    [](const std::string&, const std::string&) {},
                    [sink, restore_history]() mutable {
                        restore_history();
                        sink->finish();
                    },
                    std::move(captured_callbacks));
            } catch (const std::exception& error) {
                // An exception must not leave this thread: it would terminate
                // the process. It fails this unit instead.
                sink->fail(error.what(), restore_history);
            } catch (...) {
                sink->fail("the review turn failed", restore_history);
            }
        }
        sink->mark_thread_exited();
    }));

    // Blocks until the agent reports the turn finished, including turns that
    // continue on the agent's own tool thread. A provider that never emits a
    // final callback must still be given a cancellation path; otherwise this
    // review worker can spin forever with a live footer pill.
    //
    // The limit is on silence, not on length. A flat 90 s once abandoned a
    // unit that was still reading code and had its JSON (with a P1 finding)
    // ready at 96 s, and that one timeout used to end the whole campaign. A
    // unit that keeps streaming, stepping or calling tools is working; only
    // the hard cap bounds it. A unit that goes quiet is handed back still
    // running, so the engine can race it instead of throwing its answer away.
    const auto started = std::chrono::steady_clock::now();
    bool went_quiet = false;
    bool hit_hard_cap = false;
    for (;;) {
        if (sink->wait_for(std::chrono::milliseconds(100))) {
            break;
        }
        if ((cancellation_requested_ && cancellation_requested_())
            || agent_->is_stop_requested()) {
            agent_->request_stop();
            wait_for_cancellation_grace(*sink);
            break;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now - started >= timeouts_.hard_cap) {
            agent_->request_stop();
            hit_hard_cap = true;
            wait_for_cancellation_grace(*sink);
            break;
        }
        if (now - sink->last_active() >= timeouts_.idle) {
            went_quiet = true;
            break;
        }
    }

    // Join a finished turn once it has left send_message; a provider may
    // report completion and still be returning from its stream call, so the
    // wait is bounded. Otherwise the thread keeps running on its own (it owns
    // its agent reference), and the next run() and the destructor wait for
    // the turn to end first.
    bool turn_done = false;
    {
        std::lock_guard lock(sink->mutex);
        turn_done = sink->done;
    }
    if (turn_done && sink->wait_for_thread_exit(std::chrono::seconds(2))) {
        turn.join();
    } else {
        turn.detach();
        // The next turn on this agent must not start until this one has
        // ended and left send_message; run() checks before it begins.
        previous_turn_ended_ = [sink](std::chrono::milliseconds timeout) {
            return sink->wait_for_turn_end(timeout);
        };
    }

    const bool user_stopped = cancellation_requested_ && cancellation_requested_();
    if (went_quiet && !turn_done && !user_stopped) {
        // Not the user's stop: the unit is failed for now so the campaign
        // carries on, and the turn is left running in case it answers.
        response.timed_out = true;
        response.error = std::format(
            "the reviewer stopped responding for {} s",
            std::chrono::duration_cast<std::chrono::seconds>(timeouts_.idle).count());
        response.pending = std::make_shared<PendingAgentTurn>(
            agent_, sink, cancellation_requested_, started + timeouts_.hard_cap, timeouts_);
        return response;
    }
    if (hit_hard_cap && !user_stopped) {
        response.timed_out = true;
        response.error = hard_cap_error(timeouts_);
        return response;
    }
    if (!turn_done) {
        // Stopped (by the user, or the agent was stopped from elsewhere) and
        // not yet ended; its completion callback still restores history.
        if (went_quiet) agent_->request_stop();
        response.interrupted = true;
        return response;
    }
    return finished_response(*sink, *agent_);
}

ProviderTurnRunner::ProviderTurnRunner(std::shared_ptr<core::llm::LLMProvider> provider,
                                       std::string model,
                                       std::function<bool()> cancellation_requested)
    : provider_(std::move(provider)),
      model_(std::move(model)),
      cancellation_requested_(std::move(cancellation_requested)) {}

std::unique_ptr<TurnRunner> ProviderTurnRunner::fork_for_parallel_request() const {
    if (!provider_ || !provider_->capabilities().supports_parallel_requests) {
        return {};
    }
    auto isolated = provider_->fork_for_parallel_request();
    if (!isolated) {
        return {};
    }
    return std::make_unique<ProviderTurnRunner>(
        std::move(isolated),
        model_,
        cancellation_requested_);
}

TurnRunner::Response ProviderTurnRunner::run(const Request& request) {
    Response response;
    if (!provider_) {
        response.error = "no active provider";
        return response;
    }
    if (cancelled(cancellation_requested_)) {
        response.interrupted = true;
        return response;
    }

    auto execution_provider = provider_;
    if (auto isolated = provider_->fork_for_parallel_request()) {
        execution_provider = std::move(isolated);
    }

    core::llm::ChatRequest chat;
    chat.model = model_;
    chat.effort = request.effort;
    chat.max_tokens = request.max_tokens;
    if (request.json_object) {
        chat.response_format.type = core::llm::ResponseFormat::Type::JsonObject;
    }
    if (request.continue_conversation) {
        if (conversation_.empty()) {
            response.error = std::string(kNothingToContinue);
            return response;
        }
        chat.messages = conversation_;
    } else {
        chat.messages.push_back(core::llm::Message{
            .role = "system",
            .content = std::string(review_system_prompt()),
        });
    }
    conversation_.clear();
    chat.messages.push_back(core::llm::Message{
        .role = "user",
        .content = request.prompt,
    });

    std::mutex output_mutex;
    std::string output;
    std::atomic_bool completed{false};
    std::atomic_bool failed{false};
    std::atomic_bool stop_watch{false};
    std::thread watcher;
    if (cancellation_requested_) {
        watcher = std::thread([&] {
            while (!stop_watch.load(std::memory_order_acquire)) {
                if (cancelled(cancellation_requested_)) {
                    execution_provider->cancel();
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        });
    }

    const auto stop_watcher = [&] {
        stop_watch.store(true, std::memory_order_release);
        if (watcher.joinable()) {
            watcher.join();
        }
    };

    try {
        execution_provider->stream_response(chat, [&](const core::llm::StreamChunk& chunk) {
            if (!chunk.content.empty()) {
                std::lock_guard lock(output_mutex);
                output += chunk.content;
            }
            if (chunk.is_final) {
                failed.store(chunk.is_error, std::memory_order_release);
                completed.store(true, std::memory_order_release);
            }
        });
    } catch (const std::exception& error) {
        stop_watcher();
        if (cancelled(cancellation_requested_)) {
            response.interrupted = true;
            return response;
        }
        response.error = error.what();
        response.failed_at_provider = true;
        return response;
    } catch (...) {
        stop_watcher();
        if (cancelled(cancellation_requested_)) {
            response.interrupted = true;
            return response;
        }
        response.error = "unknown provider error";
        response.failed_at_provider = true;
        return response;
    }
    stop_watcher();

    if (cancelled(cancellation_requested_)) {
        response.interrupted = true;
        return response;
    }
    if (failed.load(std::memory_order_acquire)) {
        response.error = "provider returned an error";
        response.failed_at_provider = true;
        return response;
    }
    if (!completed.load(std::memory_order_acquire)) {
        response.error = "stream ended without a final response";
        response.failed_at_provider = true;
        return response;
    }

    {
        std::lock_guard lock(output_mutex);
        response.text = trim_ascii_copy(output);
    }
    response.interrupted = contains_stop_marker(response.text);
    if (!response.interrupted) {
        conversation_ = std::move(chat.messages);
        conversation_.push_back(core::llm::Message{
            .role = "assistant",
            .content = response.text,
        });
    }
    return response;
}

} // namespace core::review
