#pragma once

#include <atomic>
#include <chrono>
#include <optional>
#include <string>
#include <string_view>

namespace core::llm::transport {

// Only local labels and measurements belong here. Never copy a URL, header,
// request, provider message or other remote text into the diagnostic.
struct FailureInfo {
    std::string transport;
    std::string cause;
    std::string action;
    long status = 0;
    long code = 0;
    std::string code_domain;
    std::optional<bool> reused;
    bool output = false;
    std::chrono::milliseconds elapsed{};
    std::optional<std::chrono::milliseconds> first_response;
    std::optional<std::chrono::milliseconds> idle;
};

class AttemptTiming {
public:
    using Clock = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;
    explicit AttemptTiming(TimePoint start = Clock::now()) : start_(start) {}
    void observe(TimePoint now = Clock::now()) noexcept;
    void measure(FailureInfo& info, TimePoint now = Clock::now()) const noexcept;
    [[nodiscard]] TimePoint start() const noexcept { return start_; }
    [[nodiscard]] std::optional<TimePoint> last() const noexcept { return last_; }
private:
    TimePoint start_;
    std::optional<TimePoint> first_;
    std::optional<TimePoint> last_;
};

enum class StreamTimeoutKind {
    None,
    ResponseStart,
    Inactivity,
    MaxLifetime,
};

struct StreamTimeoutPolicy {
    std::chrono::milliseconds response_start = std::chrono::seconds(120);
    std::chrono::milliseconds inactivity = std::chrono::seconds(240);
    // The wall-clock bound on one stream attempt. The idle deadline cannot
    // see a drip-fed stream: an upstream that sends one small chunk per
    // window keeps resetting it while the message never completes. qwen-code
    // caps a response at 15 minutes for the same reason.
    std::chrono::milliseconds max_lifetime = std::chrono::seconds(900);
    bool operator==(const StreamTimeoutPolicy&) const = default;
};

/** Tracks response-start and inter-activity deadlines for one stream attempt. */
class StreamWatchdog {
public:
    using Clock = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;

    explicit StreamWatchdog(
        StreamTimeoutPolicy policy,
        TimePoint started_at = Clock::now()) noexcept;

    /** Check the current deadline without recording transport activity. */
    [[nodiscard]] bool poll(TimePoint now = Clock::now()) noexcept;

    /** Check the deadline, then record a header/body activity timestamp. */
    [[nodiscard]] bool observe_activity(TimePoint now = Clock::now()) noexcept;

    [[nodiscard]] const AttemptTiming& timing() const noexcept { return timing_; }
    [[nodiscard]] StreamTimeoutKind timeout_kind() const noexcept {
        return timeout_kind_;
    }

private:
    [[nodiscard]] bool expire_if_needed(TimePoint now) noexcept;

    StreamTimeoutPolicy policy_;
    AttemptTiming timing_;
    StreamTimeoutKind timeout_kind_ = StreamTimeoutKind::None;
};

[[nodiscard]] std::string_view timeout_log_label(
    StreamTimeoutKind kind) noexcept;
[[nodiscard]] std::string_view timeout_user_message(
    StreamTimeoutKind kind) noexcept;

/**
 * What a stream attempt has delivered so far.
 *
 * Visible output (answer text, tool calls) cannot be retracted: the caller
 * already shows it, so a retry would duplicate it. The model's thinking can
 * be retracted — the agent drops the partial reasoning when the attempt
 * resets and the TUI clears the thinking box — so a stream cut during the
 * thinking phase can be replayed.
 *
 * Qwen Code applies the same rule to its OpenAI-compatible routes: a gateway
 * that closes a long-lived SSE connection mid-thinking costs the whole turn
 * unless the client replays it, because a thinking-only attempt persists
 * nothing that a replay could duplicate.
 */
enum class StreamOutputState {
    None,
    ThinkingOnly,
    Visible,
};

struct RetryPolicy {
    int max_retries = 3;
    std::chrono::milliseconds initial_backoff = std::chrono::milliseconds(500);
    std::chrono::milliseconds maximum_backoff = std::chrono::seconds(30);
    std::chrono::milliseconds minimum_delay = std::chrono::milliseconds(100);
    std::chrono::milliseconds server_delay_padding =
        std::chrono::milliseconds(100);
    double jitter_ratio = 0.25;
    // When true (Filo's generic default), a retryable failure after visible
    // output is terminal: the caller cannot retract text already shown.
    // Thinking-only output stays replayable (see StreamOutputState).
    // grok-build defaults this to false so a mid-generation
    // `response.failed` restarts the request.
    bool retry_only_before_output = true;
    // The longest server-advised wait (Retry-After and equivalents) worth
    // sleeping through. A longer one is an exhausted quota or plan window,
    // not a transient limit: sleeping on it stalled every session for the
    // whole window, so the request fails at once with the provider's error.
    std::chrono::milliseconds max_server_delay = std::chrono::seconds(60);
    // The wall-clock budget of the whole retry sequence, measured from the
    // controller's construction. It covers the backoff waits too: a retry
    // whose delay would carry it past the budget does not start, and an
    // attempt already in flight keeps its own watchdog. Zero (the generic
    // default) leaves the sequence bounded by count and backoff alone.
    // MiniMax Code's `maxRetryElapsedMs` bounds its retries the same way.
    std::chrono::milliseconds max_elapsed = std::chrono::milliseconds::zero();
    bool operator==(const RetryPolicy&) const = default;
};

struct RetrySchedule {
    int attempt = 0;
    int max_retries = 0;
    std::chrono::milliseconds delay{};
};

/** Owns retry accounting and backoff calculation for one logical request. */
class RetryController {
public:
    using Clock = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;

    explicit RetryController(RetryPolicy policy = {},
                             TimePoint started_at = Clock::now()) noexcept;

    [[nodiscard]] std::optional<RetrySchedule> schedule(
        bool classified_retryable,
        StreamOutputState output,
        std::chrono::seconds server_delay = {},
        TimePoint now = Clock::now());

    [[nodiscard]] int retries_completed() const noexcept {
        return retries_completed_;
    }

    /// Whether @p server_delay is longer than the policy will sleep through.
    [[nodiscard]] bool exceeds_server_delay_limit(
        std::chrono::seconds server_delay) const noexcept {
        return server_delay > policy_.max_server_delay;
    }

private:
    [[nodiscard]] std::chrono::milliseconds calculate_delay(
        std::chrono::seconds server_delay, int retry_number) const;

    RetryPolicy policy_;
    TimePoint started_at_;
    int retries_completed_ = 0;
};

/**
 * Retries a request whose connection was never established (host not
 * resolved, connection refused) until the network comes back. Nothing
 * reached the provider, so waiting out a network change costs nothing, while
 * the general retry budget lasts a few seconds: a Wi-Fi switch or a laptop
 * waking up failed the whole turn.
 */
class UnreachableRetry {
public:
    using Clock = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;

    static constexpr std::chrono::milliseconds kBudget = std::chrono::minutes(2);
    static constexpr std::chrono::milliseconds kFirstDelay = std::chrono::seconds(1);
    static constexpr std::chrono::milliseconds kMaximumDelay = std::chrono::seconds(15);

    /// The wait before the next attempt, or nullopt once the network has
    /// been unreachable for the whole budget.
    [[nodiscard]] std::optional<std::chrono::milliseconds> next(TimePoint now = Clock::now());
    [[nodiscard]] int attempts() const noexcept { return attempts_; }

private:
    std::optional<TimePoint> since_;
    int attempts_ = 0;
};

[[nodiscard]] bool wait_for_retry(
    std::chrono::milliseconds delay,
    const std::atomic_bool& cancel_requested);

struct HttpStreamResiliencePolicy {
    StreamTimeoutPolicy timeouts;
    RetryPolicy retries;
};

} // namespace core::llm::transport
