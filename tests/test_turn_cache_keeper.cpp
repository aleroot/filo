#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "TestSessionContext.hpp"
#include "core/agent/Agent.hpp"
#include "core/agent/PromptCacheGuard.hpp"
#include "core/agent/TurnCacheKeeper.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/llm/PromptCacheProfile.hpp"
#include "core/tools/ToolManager.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using namespace std::chrono_literals;
using core::agent::PromptCacheGuard;
using core::agent::PromptCacheGuardSettings;
using core::agent::PromptCacheKeepWarm;
using core::agent::PromptCacheState;
using core::agent::TurnCacheKeeper;
using core::llm::PromptCacheProfile;

namespace {

using Clock = std::chrono::system_clock;

const Clock::time_point kT0 = Clock::time_point{} + std::chrono::hours{24 * 365 * 50};

/// Anthropic's 5-minute cache at the long-standing prices: 0.1x read,
/// 1.25x write, so 11 renewals break even.
PromptCacheProfile claude_5m() {
    return PromptCacheProfile::documented(5min, true).with_costs(10, 125);
}

PromptCacheState heavy_state(PromptCacheProfile profile = claude_5m()) {
    return PromptCacheState{
        .last_exchange_at = kT0,
        .context_tokens = 486'000,
        .conversation_turns = 1,
        .profile = profile,
    };
}

/// Drives a keeper with a hand-turned clock, timer and provider.
struct Harness {
    PromptCacheState state = heavy_state();
    PromptCacheGuardSettings settings;
    Clock::time_point now = kT0;
    std::optional<Clock::time_point> scheduled_at;
    std::function<void()> scheduled;
    int cancels = 0;
    std::vector<std::function<void(TurnCacheKeeper::Renewal)>> renewals;
    std::vector<std::function<bool()>> still_wanted;
    std::vector<std::string> notes;
    std::shared_ptr<TurnCacheKeeper> keeper;

    Harness() {
        keeper = std::make_shared<TurnCacheKeeper>(TurnCacheKeeper::Dependencies{
            .state = [this] { return state; },
            .settings = [this] { return settings; },
            .renew = [this](std::function<bool()> wanted,
                            std::function<void(TurnCacheKeeper::Renewal)> done) {
                still_wanted.push_back(std::move(wanted));
                renewals.push_back(std::move(done));
            },
            .schedule = [this](Clock::time_point when, std::function<void()> task) {
                scheduled_at = when;
                scheduled = std::move(task);
            },
            .cancel = [this] {
                ++cancels;
                scheduled_at.reset();
                scheduled = nullptr;
            },
            .now = [this] { return now; },
        });
    }

    void begin() {
        keeper->wait_began([this](const std::string& note) { notes.push_back(note); });
    }

    /// Advances the clock to the scheduled instant and runs the timer.
    void fire() {
        REQUIRE(scheduled);
        now = *scheduled_at;
        auto task = std::move(scheduled);
        scheduled = nullptr;
        scheduled_at.reset();
        task();
    }

    /// Answers the oldest pending renewal the way the agent does: a success
    /// moves the cache's last read to the renewal's start.
    void answer(bool refreshed, std::int32_t cached = 480'000) {
        REQUIRE_FALSE(renewals.empty());
        auto done = std::move(renewals.front());
        renewals.erase(renewals.begin());
        if (refreshed) state.last_exchange_at = now;
        done({.refreshed = refreshed,
              .usage = {.prompt_tokens = 486'000, .cached_prompt_tokens = cached},
              .error = refreshed ? std::string{} : std::string{"overloaded"}});
    }
};

} // namespace

// ── Policy ──────────────────────────────────────────────────────────────────

TEST_CASE("In-turn renewal comes a minute before a 5-minute cache expires",
          "[prompt-cache][turn-keeper]") {
    const PromptCacheGuard guard{PromptCacheGuardSettings{}};
    CHECK(guard.in_turn_renewal_at(heavy_state()) == kT0 + 4min);
    // A 1-hour cache gets a tenth of its lifetime.
    CHECK(guard.in_turn_renewal_at(heavy_state(
              PromptCacheProfile::documented(1h, true).with_costs(10, 200)))
          == kT0 + 54min);
    CHECK(PromptCacheGuard::in_turn_renewal_budget(claude_5m()) == 11);
}

TEST_CASE("In-turn renewal ignores the idle notice settings but not the guard",
          "[prompt-cache][turn-keeper]") {
    // The notice lead and keep-warm mode shape the question asked between
    // turns; a turn resumes on its own, so neither applies.
    const PromptCacheGuard quiet{PromptCacheGuardSettings{
        .notice_lead = 0s, .keep_warm = PromptCacheKeepWarm::Ask}};
    CHECK(quiet.in_turn_renewal_at(heavy_state()) == kT0 + 4min);

    // The guard itself, the size threshold, and a replayable priced cache do.
    const PromptCacheGuard off{PromptCacheGuardSettings{.min_context_tokens = 0}};
    CHECK_FALSE(off.in_turn_renewal_at(heavy_state()).has_value());

    const PromptCacheGuard guard{PromptCacheGuardSettings{}};
    auto light = heavy_state();
    light.context_tokens = 20'000;
    CHECK_FALSE(guard.in_turn_renewal_at(light).has_value());
    CHECK_FALSE(guard.in_turn_renewal_at(heavy_state(
                    PromptCacheProfile::documented(5min, false).with_costs(10, 125)))
                    .has_value());
    CHECK_FALSE(guard.in_turn_renewal_at(heavy_state(PromptCacheProfile::documented(5min, true)))
                    .has_value());
    CHECK_FALSE(guard.in_turn_renewal_at(PromptCacheState{.context_tokens = 486'000,
                                                          .profile = claude_5m()})
                    .has_value());
    // A lifetime the automatic lead does not fit in.
    CHECK_FALSE(guard.in_turn_renewal_at(heavy_state(
                    PromptCacheProfile::documented(60s, true).with_costs(10, 125)))
                    .has_value());
}

// ── Keeper ──────────────────────────────────────────────────────────────────

TEST_CASE("A waiting turn renews its cache before it expires and follows the renewal",
          "[prompt-cache][turn-keeper]") {
    Harness h;
    h.begin();
    REQUIRE(h.scheduled_at == kT0 + 4min);

    h.fire();
    REQUIRE(h.renewals.size() == 1);
    h.answer(true);
    REQUIRE(h.notes.size() == 1);
    CHECK_THAT(h.notes[0], Catch::Matchers::ContainsSubstring("kept warm while the turn waits"));
    CHECK_THAT(h.notes[0], Catch::Matchers::ContainsSubstring("5 min"));
    CHECK_THAT(h.notes[0], Catch::Matchers::ContainsSubstring("1 of 11"));
    // Re-armed from the renewal's start.
    CHECK(h.scheduled_at == kT0 + 8min);
}

TEST_CASE("A waiting turn spends at most the break-even number of renewals",
          "[prompt-cache][turn-keeper]") {
    Harness h;
    h.begin();
    for (int i = 0; i < 11; ++i) {
        h.fire();
        h.answer(true);
    }
    CHECK(h.notes.size() == 11);
    CHECK_THAT(h.notes.back(), Catch::Matchers::ContainsSubstring("11 of 11; no more"));
    CHECK_FALSE(h.scheduled);

    // The next wait starts a fresh budget.
    h.keeper->wait_ended();
    h.begin();
    CHECK(h.scheduled);
}

TEST_CASE("A request or the end of the turn stops the wait, even mid-renewal",
          "[prompt-cache][turn-keeper]") {
    Harness h;
    h.begin();
    auto stale_timer = h.scheduled;
    h.keeper->wait_ended();
    CHECK(h.cancels == 1);
    CHECK_FALSE(h.scheduled);
    // A timer the scheduler had already started is recognised as stale.
    stale_timer();
    CHECK(h.renewals.empty());

    // A renewal not yet sent when the wait closes is dropped; one answered
    // after it closed neither reports nor re-arms.
    h.begin();
    h.fire();
    REQUIRE(h.renewals.size() == 1);
    CHECK(h.still_wanted.back()());
    h.keeper->wait_ended();
    CHECK_FALSE(h.still_wanted.back()());
    h.answer(true);
    CHECK(h.notes.empty());
    CHECK_FALSE(h.scheduled);
}

TEST_CASE("A waiting turn leaves expired caches and failed renewals alone",
          "[prompt-cache][turn-keeper]") {
    SECTION("expired by the time the timer runs") {
        Harness h;
        h.begin();
        h.scheduled_at = kT0 + 6min;  // the machine slept through it
        h.fire();
        CHECK(h.renewals.empty());
        CHECK_FALSE(h.scheduled);
    }
    SECTION("a failed renewal is reported once and not retried") {
        Harness h;
        h.begin();
        h.fire();
        h.answer(false);
        REQUIRE(h.notes.size() == 1);
        CHECK_THAT(h.notes[0], Catch::Matchers::ContainsSubstring("Could not keep the prompt cache warm"));
        CHECK_THAT(h.notes[0], Catch::Matchers::ContainsSubstring("overloaded"));
        CHECK_FALSE(h.scheduled);
    }
    SECTION("a renewal that found the cache gone says so") {
        Harness h;
        h.begin();
        h.fire();
        h.answer(true, /*cached=*/0);
        REQUIRE(h.notes.size() == 1);
        CHECK_THAT(h.notes[0], Catch::Matchers::ContainsSubstring("had already expired"));
    }
}

TEST_CASE("A waiting turn whose cache was read meanwhile follows the new lifetime",
          "[prompt-cache][turn-keeper]") {
    Harness h;
    h.begin();
    h.state.last_exchange_at = kT0 + 2min;  // e.g. the idle watch renewed it
    h.fire();
    CHECK(h.renewals.empty());
    CHECK(h.scheduled_at == kT0 + 6min);
}

// ── Agent ───────────────────────────────────────────────────────────────────

namespace {

/// A cache that lives 61 s, so the automatic one-minute lead puts the renewal
/// one second after a request starts. The first request asks for the slow
/// tool; every request reports a heavy, mostly cached prompt.
class SlowTurnProvider final : public core::llm::LLMProvider {
public:
    struct Log {
        std::mutex mutex;
        std::condition_variable renewed;
        std::vector<core::llm::ChatRequest> requests;
        int renewals = 0;
    };

    explicit SlowTurnProvider(std::shared_ptr<Log> log = std::make_shared<Log>(), bool fork = false)
        : log_(std::move(log)), fork_(fork) {}

    void stream_response(const core::llm::ChatRequest& request,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        std::size_t count = 0;
        {
            std::lock_guard lock(log_->mutex);
            log_->requests.push_back(request);
            count = log_->requests.size();
            if (fork_) ++log_->renewals;
        }
        if (fork_) log_->renewed.notify_all();
        set_last_usage(core::llm::TokenUsage{
            .prompt_tokens = 200'000,
            .completion_tokens = 1,
            .total_tokens = 200'001,
            .cached_prompt_tokens = 190'000,
        });
        if (!fork_ && count == 1) {
            core::llm::ToolCall call;
            call.id = "call_slow";
            call.type = "function";
            call.function.name = kToolName;
            call.function.arguments = "{}";
            callback(core::llm::StreamChunk::make_tools({std::move(call)}));
        } else {
            callback(core::llm::StreamChunk::make_content("ok"));
        }
        callback(core::llm::StreamChunk::make_final());
    }

    [[nodiscard]] core::llm::PromptCacheProfile prompt_cache_profile(
        std::string_view) const noexcept override {
        return PromptCacheProfile::documented(61s, true).with_costs(10, 125);
    }

    [[nodiscard]] std::shared_ptr<core::llm::LLMProvider>
    fork_for_parallel_request() const override {
        return std::make_shared<SlowTurnProvider>(log_, true);
    }

    [[nodiscard]] std::vector<core::llm::ChatRequest> requests() const {
        std::lock_guard lock(log_->mutex);
        return log_->requests;
    }

    [[nodiscard]] const std::shared_ptr<Log>& log() const noexcept { return log_; }

    static constexpr const char* kToolName = "turn_cache_slow_tool";

private:
    std::shared_ptr<Log> log_;
    bool fork_;
};

/// Runs until the cache has been renewed twice (or a generous timeout), so
/// the test does not depend on how fast the timer thread gets scheduled.
class SlowTool final : public core::tools::Tool {
public:
    explicit SlowTool(std::shared_ptr<SlowTurnProvider::Log> log) : log_(std::move(log)) {}

    core::tools::ToolDefinition get_definition() const override {
        return {
            .name = SlowTurnProvider::kToolName,
            .description = "Takes a while, like a build.",
            .parameters = {},
            .annotations = {.read_only_hint = true},
        };
    }

    std::string execute(const std::string&, const core::context::SessionContext&) override {
        std::unique_lock lock(log_->mutex);
        log_->renewed.wait_for(lock, 20s, [this] { return log_->renewals >= 2; });
        return R"({"success":true})";
    }

private:
    std::shared_ptr<SlowTurnProvider::Log> log_;
};

} // namespace

TEST_CASE("An agent keeps its conversation's cache warm while a tool runs, and only then",
          "[prompt-cache][turn-keeper][agent]") {
    auto provider = std::make_shared<SlowTurnProvider>();
    core::tools::ToolManager tools;
    tools.register_tool(std::make_shared<SlowTool>(provider->log()));
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tools,
        test_support::make_workspace_session_context(
            core::context::SessionTransport::cli, "turn-cache-session"));
    agent->set_active_provider_name("slow");
    agent->set_active_model("slow-model");
    agent->set_permission_fn([](std::string_view, std::string_view) { return true; });

    // Shared with the callbacks, which may outlive a failed wait below.
    struct Turn {
        std::mutex mutex;
        std::condition_variable cv;
        bool done = false;
        std::vector<std::string> status;
    };
    const auto turn = std::make_shared<Turn>();
    core::agent::Agent::TurnCallbacks callbacks;
    callbacks.on_status_log = [turn](const std::string& line) {
        std::lock_guard lock(turn->mutex);
        turn->status.push_back(line);
    };
    agent->send_message(
        "Build it.", [](const std::string&) {}, [](const std::string&, const std::string&) {},
        [turn] {
            std::lock_guard lock(turn->mutex);
            turn->done = true;
            turn->cv.notify_all();
        },
        std::move(callbacks));
    {
        std::unique_lock lock(turn->mutex);
        REQUIRE(turn->cv.wait_for(lock, 30s, [&] { return turn->done; }));
    }

    const auto during = provider->requests();
    // The tool call, the renewals while the tool ran, the answer.
    REQUIRE(during.size() >= 4);
    const auto& first = during.front();
    const auto& last = during.back();
    for (std::size_t i = 1; i + 1 < during.size(); ++i) {
        // A renewal replays the request the turn is waiting to continue,
        // outside the conversation's server-side thread.
        CHECK(during[i].messages.size() == first.messages.size());
        CHECK(during[i].continuation_scope.empty());
    }
    CHECK(last.messages.size() > first.messages.size());
    {
        std::lock_guard lock(turn->mutex);
        // The last renewal may be answered after the turn moved on, unreported.
        REQUIRE_FALSE(turn->status.empty());
        CHECK_THAT(turn->status.front(), Catch::Matchers::ContainsSubstring("kept warm while the turn waits"));
    }

    // Between turns the front end decides: the ended turn renews nothing more.
    std::this_thread::sleep_for(2500ms);
    CHECK(provider->requests().size() == during.size());
}
