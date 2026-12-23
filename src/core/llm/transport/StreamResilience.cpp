#include "StreamResilience.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <thread>

namespace core::llm::transport {

void AttemptTiming::observe(TimePoint now) noexcept {
    if (!first_) first_ = now;
    last_ = now;
}

void AttemptTiming::measure(FailureInfo& info, TimePoint now) const noexcept {
    using namespace std::chrono;
    info.elapsed = duration_cast<milliseconds>(now - start_);
    if (first_) info.first_response = duration_cast<milliseconds>(*first_ - start_);
    if (last_) info.idle = duration_cast<milliseconds>(now - *last_);
}

StreamWatchdog::StreamWatchdog(
    StreamTimeoutPolicy policy,
    TimePoint started_at) noexcept
    : policy_(policy)
    , timing_(started_at) {}

bool StreamWatchdog::poll(TimePoint now) noexcept {
    return !expire_if_needed(now);
}

bool StreamWatchdog::observe_activity(TimePoint now) noexcept {
    if (expire_if_needed(now)) return false;
    timing_.observe(now);
    return true;
}

bool StreamWatchdog::expire_if_needed(TimePoint now) noexcept {
    if (timeout_kind_ != StreamTimeoutKind::None) return true;

    if (!timing_.last()) {
        if (policy_.response_start.count() > 0
            && now - timing_.start() >= policy_.response_start) {
            timeout_kind_ = StreamTimeoutKind::ResponseStart;
            return true;
        }
    } else if (policy_.inactivity.count() > 0
               && now - *timing_.last() >= policy_.inactivity) {
        timeout_kind_ = StreamTimeoutKind::Inactivity;
        return true;
    }

    // The wall-clock bound. The idle deadline above is reset by every chunk,
    // so a stream that trickles keeps it alive forever; this one does not
    // move.
    if (policy_.max_lifetime.count() > 0
        && now - timing_.start() >= policy_.max_lifetime) {
        timeout_kind_ = StreamTimeoutKind::MaxLifetime;
        return true;
    }
    return false;
}

std::string_view timeout_log_label(StreamTimeoutKind kind) noexcept {
    switch (kind) {
        case StreamTimeoutKind::ResponseStart:
            return "response start timeout";
        case StreamTimeoutKind::Inactivity:
            return "stream inactivity timeout";
        case StreamTimeoutKind::MaxLifetime:
            return "stream lifetime timeout";
        case StreamTimeoutKind::None:
            return {};
    }
    return {};
}

std::string_view timeout_user_message(StreamTimeoutKind kind) noexcept {
    switch (kind) {
        case StreamTimeoutKind::ResponseStart:
            return "response did not start before the request timeout";
        case StreamTimeoutKind::Inactivity:
            return "stream was inactive past the idle timeout";
        case StreamTimeoutKind::MaxLifetime:
            return "stream ran past the maximum lifetime of one response";
        case StreamTimeoutKind::None:
            return {};
    }
    return {};
}

RetryController::RetryController(RetryPolicy policy, TimePoint started_at) noexcept
    : policy_(policy)
    , started_at_(started_at) {
    policy_.max_retries = std::max(0, policy_.max_retries);
    policy_.jitter_ratio = std::clamp(policy_.jitter_ratio, 0.0, 1.0);
    policy_.initial_backoff = std::max(
        std::chrono::milliseconds{}, policy_.initial_backoff);
    policy_.maximum_backoff = std::max(
        policy_.initial_backoff, policy_.maximum_backoff);
    policy_.minimum_delay = std::max(
        std::chrono::milliseconds{}, policy_.minimum_delay);
    policy_.server_delay_padding = std::max(
        std::chrono::milliseconds{}, policy_.server_delay_padding);
}

std::optional<std::chrono::milliseconds> UnreachableRetry::next(TimePoint now) {
    if (!since_) since_ = now;
    auto delay = kFirstDelay;
    for (int i = 0; i < attempts_ && delay < kMaximumDelay; ++i) delay *= 2;
    delay = std::min(delay, kMaximumDelay);
    if (now - *since_ + delay > kBudget) return std::nullopt;
    ++attempts_;
    return delay;
}

std::optional<RetrySchedule> RetryController::schedule(
    bool classified_retryable,
    StreamOutputState output,
    std::chrono::seconds server_delay,
    TimePoint now) {
    // Thinking-only output is retractable: the attempt reset drops it, so a
    // replay cannot duplicate anything the caller kept. Visible output cannot
    // be taken back, so it stays terminal under the generic policy.
    const bool visible_output = output == StreamOutputState::Visible;
    if (!classified_retryable
        || (policy_.retry_only_before_output && visible_output)
        || retries_completed_ >= policy_.max_retries
        || exceeds_server_delay_limit(server_delay)) {
        return std::nullopt;
    }

    const int retry_number = retries_completed_ + 1;
    const auto delay = calculate_delay(server_delay, retry_number);
    // The budget covers the wait as well: the reference aborts a backoff at
    // its deadline, so a retry that would start an attempt past the budget
    // is refused here instead.
    if (policy_.max_elapsed.count() > 0
        && now - started_at_ + delay >= policy_.max_elapsed) {
        return std::nullopt;
    }

    retries_completed_ = retry_number;
    return RetrySchedule{
        .attempt = retry_number,
        .max_retries = policy_.max_retries,
        .delay = delay,
    };
}

std::chrono::milliseconds RetryController::calculate_delay(
    std::chrono::seconds server_delay, int retry_number) const {
    std::chrono::milliseconds delay;
    if (server_delay.count() > 0) {
        delay = std::chrono::duration_cast<std::chrono::milliseconds>(
                    server_delay)
            + policy_.server_delay_padding;
    } else {
        delay = policy_.initial_backoff;
        for (int retry = 1; retry < retry_number; ++retry) {
            if (delay >= policy_.maximum_backoff / 2) {
                delay = policy_.maximum_backoff;
                break;
            }
            delay *= 2;
        }
        delay = std::min(delay, policy_.maximum_backoff);
    }

    if (policy_.jitter_ratio > 0.0 && delay.count() > 0) {
        static thread_local std::mt19937 rng(std::random_device{}());
        std::uniform_real_distribution<double> distribution(
            -policy_.jitter_ratio, policy_.jitter_ratio);
        delay = std::chrono::milliseconds(static_cast<std::int64_t>(
            std::llround(static_cast<double>(delay.count())
                         * (1.0 + distribution(rng)))));
    }
    // Retry-After is a lower bound, not a jitter target. Negative jitter must
    // never put another request into the provider's closed rate-limit window.
    return std::max({delay, policy_.minimum_delay,
        std::chrono::duration_cast<std::chrono::milliseconds>(server_delay)});
}

bool wait_for_retry(
    std::chrono::milliseconds delay,
    const std::atomic_bool& cancel_requested) {
    constexpr auto kPollInterval = std::chrono::milliseconds(100);
    while (delay.count() > 0) {
        if (cancel_requested.load(std::memory_order_acquire)) return false;
        const auto slice = std::min(delay, kPollInterval);
        std::this_thread::sleep_for(slice);
        delay -= slice;
    }
    return !cancel_requested.load(std::memory_order_acquire);
}

} // namespace core::llm::transport
