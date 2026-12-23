#include <catch2/catch_test_macros.hpp>

#include "core/llm/protocols/ClaudeProtocol.hpp"
#include "core/llm/protocols/OpenAIProtocol.hpp"
#include "core/llm/transport/CurlWebSocketTransport.hpp"
#include "core/llm/transport/StreamResilience.hpp"

#include <vector>

using namespace std::chrono_literals;
using core::llm::transport::RetryController;
using core::llm::transport::RetryPolicy;
using core::llm::transport::StreamOutputState;
using core::llm::transport::StreamTimeoutKind;
using core::llm::transport::StreamTimeoutPolicy;
using core::llm::transport::StreamWatchdog;
using core::llm::transport::timeout_user_message;

TEST_CASE("WebSocket probes respect the original idle deadline", "[transport][websocket]") {
    using core::llm::transport::WebSocketWatchdog;
    using Action = WebSocketWatchdog::Action;
    const auto start = WebSocketWatchdog::Clock::time_point{};
    WebSocketWatchdog watch({}, 90s, start);
    CHECK(watch.next_wake(start) == start + 30s);
    CHECK(watch.next_wake(start + 76s) == start + 90s);
    watch.pong(start + 20s); // An unsolicited pong must not defer the probe.
    CHECK(watch.poll(start + 29s) == Action::Wait);
    CHECK(watch.poll(start + 30s) == Action::Ping);
    watch.sent(start + 30s);
    CHECK(watch.next_wake(start + 31s) == start + 45s);
    CHECK(watch.poll(start + 44s) == Action::Wait);
    SECTION("missed pong") {
        CHECK(watch.poll(start + 45s) == Action::PongTimeout);
    }
    SECTION("healthy but silent peer") {
        watch.pong(start + 40s);
        CHECK(watch.poll(start + 70s) == Action::Ping);
        watch.sent(start + 70s);
        watch.pong(start + 71s);
        CHECK(watch.poll(start + 90s) == Action::IdleTimeout);
    }
    SECTION("no room for a full probe") {
        WebSocketWatchdog short_wait({}, 45s, start);
        CHECK(short_wait.next_wake(start) == start + 45s);
        CHECK(short_wait.poll(start + 30s) == Action::Wait);
        CHECK(short_wait.poll(start + 45s) == Action::IdleTimeout);
    }
}

TEST_CASE("Retry jitter never shortens the server retry deadline", "[http][resilience][retry]") {
    for (int i = 0; i < 100; ++i) {
        RetryController retries(RetryPolicy{.server_delay_padding = 0ms, .jitter_ratio = 0.99});
        const auto retry = retries.schedule(true, StreamOutputState::None, 10s);
        REQUIRE(retry);
        CHECK(retry->delay >= 10s);
    }
}

TEST_CASE("A server delay past the ceiling is not slept through", "[http][resilience][retry]") {
    RetryController retries(RetryPolicy{.server_delay_padding = 0ms, .jitter_ratio = 0.0});
    CHECK_FALSE(retries.schedule(true, StreamOutputState::None, 61s));
    CHECK_FALSE(retries.schedule(true, StreamOutputState::None, 520s));
    // Refused waits spend no retry.
    CHECK(retries.retries_completed() == 0);
    const auto at_ceiling = retries.schedule(true, StreamOutputState::None, 60s);
    REQUIRE(at_ceiling);
    CHECK(at_ceiling->delay == 60s);

    RetryController patient(RetryPolicy{.max_server_delay = 600s});
    CHECK(patient.schedule(true, StreamOutputState::None, 520s));
}

TEST_CASE("StreamWatchdog distinguishes response-start and inactivity deadlines",
          "[http][resilience][timeout]") {
    const StreamWatchdog::TimePoint started{};

    SECTION("late first activity is rejected as a response-start timeout") {
        StreamWatchdog watchdog(
            StreamTimeoutPolicy{.response_start = 100ms, .inactivity = 250ms},
            started);

        CHECK(watchdog.poll(started + 99ms));
        CHECK_FALSE(watchdog.observe_activity(started + 100ms));
        CHECK(watchdog.timeout_kind() == StreamTimeoutKind::ResponseStart);
    }

    SECTION("activity starts the independent inactivity deadline") {
        StreamWatchdog watchdog(
            StreamTimeoutPolicy{.response_start = 100ms, .inactivity = 250ms},
            started);

        REQUIRE(watchdog.observe_activity(started + 50ms));
        CHECK(watchdog.poll(started + 299ms));
        CHECK_FALSE(watchdog.poll(started + 300ms));
        CHECK(watchdog.timeout_kind() == StreamTimeoutKind::Inactivity);
    }

    SECTION("new activity advances the inactivity deadline") {
        StreamWatchdog watchdog(
            StreamTimeoutPolicy{.response_start = 100ms, .inactivity = 250ms},
            started);

        REQUIRE(watchdog.observe_activity(started + 50ms));
        REQUIRE(watchdog.observe_activity(started + 250ms));
        CHECK(watchdog.poll(started + 499ms));
    }
}

TEST_CASE("RetryController centralizes retry safety and exponential backoff",
          "[http][resilience][retry]") {
    RetryController retries(RetryPolicy{
        .max_retries = 3,
        .initial_backoff = 500ms,
        .maximum_backoff = 30s,
        .minimum_delay = 0ms,
        .server_delay_padding = 100ms,
        .jitter_ratio = 0.0,
    });

    CHECK_FALSE(retries.schedule(false, StreamOutputState::None).has_value());
    CHECK_FALSE(retries.schedule(true, StreamOutputState::Visible).has_value());

    const auto first = retries.schedule(true, StreamOutputState::None);
    REQUIRE(first.has_value());
    CHECK(first->attempt == 1);
    CHECK(first->delay == 500ms);

    const auto second = retries.schedule(true, StreamOutputState::None);
    REQUIRE(second.has_value());
    CHECK(second->attempt == 2);
    CHECK(second->delay == 1000ms);

    const auto third = retries.schedule(true, StreamOutputState::None, 3s);
    REQUIRE(third.has_value());
    CHECK(third->attempt == 3);
    CHECK(third->delay == 3100ms);
    CHECK_FALSE(retries.schedule(true, StreamOutputState::None).has_value());
}

TEST_CASE("RetryController stops retrying once the elapsed budget is spent",
          "[http][resilience][retry]") {
    const RetryController::TimePoint started{};
    RetryController retries(RetryPolicy{
        .max_retries = 10,
        .initial_backoff = 5s,
        .maximum_backoff = 30s,
        .minimum_delay = 0ms,
        .server_delay_padding = 100ms,
        .jitter_ratio = 0.0,
        .max_elapsed = 300s,
    }, started);

    // Slow failing attempts spend the budget even though the backoff alone
    // would fit inside it (MiniMax Code's maxRetryElapsedMs).
    const auto first = retries.schedule(true, StreamOutputState::None, {}, started + 60s);
    REQUIRE(first.has_value());
    CHECK(first->attempt == 1);
    // The wait counts too: a 10 s backoff at 295 s would start the attempt
    // past the 300 s budget, so it is refused; at 289 s it still fits.
    CHECK_FALSE(retries.schedule(true, StreamOutputState::None, {}, started + 295s).has_value());
    const auto second = retries.schedule(true, StreamOutputState::None, {}, started + 289s);
    REQUIRE(second.has_value());
    CHECK(second->attempt == 2);
    CHECK_FALSE(retries.schedule(true, StreamOutputState::None, {}, started + 299s).has_value());
    CHECK_FALSE(retries.schedule(true, StreamOutputState::None, {}, started + 900s).has_value());

    // Zero keeps the generic policy bounded by count alone.
    RetryController unlimited(RetryPolicy{
        .max_retries = 2,
        .initial_backoff = 500ms,
        .maximum_backoff = 30s,
        .minimum_delay = 0ms,
        .server_delay_padding = 100ms,
        .jitter_ratio = 0.0,
    }, started);
    CHECK(unlimited.schedule(true, StreamOutputState::None, {}, started + 3600s).has_value());
    CHECK(unlimited.schedule(true, StreamOutputState::None, {}, started + 7200s).has_value());
    CHECK_FALSE(unlimited.schedule(true, StreamOutputState::None, {}, started + 7200s).has_value());
}

TEST_CASE("RetryController replays a stream cut during the thinking phase",
          "[http][resilience][retry]") {
    RetryController retries(RetryPolicy{
        .max_retries = 2,
        .initial_backoff = 500ms,
        .maximum_backoff = 30s,
        .minimum_delay = 0ms,
        .server_delay_padding = 100ms,
        .jitter_ratio = 0.0,
    });

    // The model's thinking is retractable: the attempt reset drops it, so a
    // replay cannot duplicate anything the caller kept. A gateway that closes
    // a long-lived SSE connection mid-thinking costs the turn otherwise.
    const auto first = retries.schedule(true, StreamOutputState::ThinkingOnly);
    REQUIRE(first.has_value());
    CHECK(first->attempt == 1);
    const auto second = retries.schedule(true, StreamOutputState::ThinkingOnly);
    REQUIRE(second.has_value());
    CHECK(second->attempt == 2);
    CHECK_FALSE(retries.schedule(true, StreamOutputState::ThinkingOnly).has_value());
}

TEST_CASE("RetryController can restart after streamed output",
          "[http][resilience][retry]") {
    RetryController after_output(RetryPolicy{
        .max_retries = 2,
        .initial_backoff = 500ms,
        .maximum_backoff = 30s,
        .minimum_delay = 0ms,
        .server_delay_padding = 100ms,
        .jitter_ratio = 0.0,
        .retry_only_before_output = false,
    });
    const auto first = after_output.schedule(true, StreamOutputState::Visible);
    REQUIRE(first.has_value());
    CHECK(first->attempt == 1);
    CHECK(after_output.schedule(true, StreamOutputState::Visible).has_value());
    CHECK_FALSE(after_output.schedule(true, StreamOutputState::Visible).has_value());
}

TEST_CASE("StreamWatchdog bounds one attempt by its lifetime",
          "[http][resilience][timeout]") {
    const StreamWatchdog::TimePoint started{};

    // Activity keeps the idle deadline alive, but it cannot keep the attempt
    // alive forever: a stream that trickles would otherwise hold the turn
    // open without end.
    StreamWatchdog watchdog(
        StreamTimeoutPolicy{.response_start = 1s, .inactivity = 10s, .max_lifetime = 500ms},
        started);

    REQUIRE(watchdog.observe_activity(started + 100ms));
    CHECK(watchdog.poll(started + 400ms));
    CHECK_FALSE(watchdog.observe_activity(started + 500ms));
    CHECK(watchdog.timeout_kind() == StreamTimeoutKind::MaxLifetime);
    CHECK(std::string_view(timeout_user_message(StreamTimeoutKind::MaxLifetime))
          == "stream ran past the maximum lifetime of one response");
}

TEST_CASE("Terminal-event requirements are protocol capabilities",
          "[http][resilience][protocol]") {
    CHECK_FALSE(core::llm::protocols::OpenAIProtocol{}
                    .requires_terminal_event());
    CHECK(core::llm::protocols::ClaudeProtocol{}
              .requires_terminal_event());
}

TEST_CASE("An unreachable provider is retried with growing waits for two minutes",
          "[http][resilience][retry]") {
    using core::llm::transport::UnreachableRetry;
    UnreachableRetry retry;
    const auto start = UnreachableRetry::Clock::now();
    auto now = start;
    std::vector<std::chrono::milliseconds> delays;
    while (const auto delay = retry.next(now)) {
        delays.push_back(*delay);
        now += *delay;
    }
    REQUIRE(delays.size() >= 5);
    CHECK(delays[0] == 1s);
    CHECK(delays[1] == 2s);
    CHECK(delays[2] == 4s);
    CHECK(delays.back() <= 15s);
    // The waits fill the budget without overrunning it.
    CHECK(now - start <= UnreachableRetry::kBudget);
    CHECK(now - start > UnreachableRetry::kBudget - 15s);
    CHECK(retry.attempts() == static_cast<int>(delays.size()));
}
