#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "tui/ForkTabCloser.hpp"
#include "tui/ForkTabSweeper.hpp"
#include "tui/ThreadRuntime.hpp"

#include <chrono>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using Catch::Matchers::ContainsSubstring;
using namespace std::chrono_literals;

namespace {

using Clock = std::chrono::system_clock;

/// A tab the model opened for a fork that delivered and went quiet at @p quiet.
tui::ForkTabFacts finished_fork(Clock::time_point quiet) {
    return tui::ForkTabFacts{
        .opened_by_model = true,
        .delivered_done = true,
        .on_screen = false,
        .busy = false,
        .quiet_since = quiet,
    };
}

tui::ThreadRuntime::Ptr make_runtime(std::string id) {
    return std::make_shared<tui::ThreadRuntime>(
        tui::ThreadRuntimeMetadata{.session_id = std::move(id), .created_at = "2026-12-19T08:00:00Z"},
        nullptr, std::make_shared<tui::ThreadRuntime::Messages>(), nullptr);
}

/// A fork of "parent11" the model opened, delivered with @p outcome.
tui::ThreadRuntime::Ptr model_fork(std::string id, std::string title,
                                   core::fork::Outcome outcome = core::fork::Outcome::done) {
    auto runtime = std::make_shared<tui::ThreadRuntime>(
        tui::ThreadRuntimeMetadata{
            .session_id = std::move(id),
            .created_at = "2026-12-19T08:00:00Z",
            .forks = core::fork::Lineage{.origin = core::fork::Origin{
                .parent_id = "parent11",
                .title = std::move(title),
                .group = {},
                .delivery = core::fork::Delivery{.outcome = outcome},
            }},
        },
        nullptr, std::make_shared<tui::ThreadRuntime::Messages>(), nullptr);
    runtime->entrust_tab_to_model();
    return runtime;
}

/// A sweeper over @p threads whose clock reads @p now, recording what it did.
struct SweepWorld {
    tui::ThreadRuntimeRegistry threads;
    Clock::time_point now = Clock::now();
    std::vector<std::string> closed;
    std::vector<std::pair<std::string, std::string>> lines;
    std::vector<std::string> busy;
    int repaints = 0;
    tui::ForkTabSweeper sweeper{threads, tui::ForkTabSweeper::Port{
        .delay = [] { return std::optional(std::chrono::seconds(180)); },
        .busy = [this](const tui::ThreadRuntime::Ptr& thread) {
            return std::ranges::contains(busy, thread->session_id());
        },
        .close = [this](std::string_view id) -> std::optional<std::string> {
            closed.emplace_back(id);
            static_cast<void>(threads.erase(id));
            return std::nullopt;
        },
        .notify = [this](const tui::ThreadRuntime::Ptr& thread, std::string line) {
            lines.emplace_back(thread->session_id(), std::move(line));
        },
        .repaint = [this] { ++repaints; },
        .post = [](std::function<void()> task) { task(); return true; },
        .now = [this] { return now; },
    }};
};

} // namespace

TEST_CASE("The fork tab setting reads a delay, never, or the default",
          "[fork][fork_tabs][settings]") {
    CHECK(tui::fork_tab_close_delay("") == tui::kDefaultForkTabCloseDelay);
    CHECK(tui::fork_tab_close_delay("600") == 600s);
    CHECK(tui::fork_tab_close_delay("off") == std::nullopt);
    CHECK(tui::fork_tab_close_delay("0") == std::nullopt);
    // A value Filo cannot read keeps the default rather than closing at once
    // or never.
    CHECK(tui::fork_tab_close_delay("soon") == tui::kDefaultForkTabCloseDelay);
    CHECK(tui::fork_tab_close_delay("-5") == tui::kDefaultForkTabCloseDelay);
    CHECK(tui::fork_tab_close_delay("90s") == tui::kDefaultForkTabCloseDelay);
    // A huge value waits the longest, and cannot overflow the clock.
    CHECK(tui::fork_tab_close_delay("10000000000") == tui::kMaxForkTabCloseDelay);

    // The panel shows the effective value as one of its tokens.
    CHECK(tui::fork_tab_close_token(tui::fork_tab_close_delay("")) == "180");
    CHECK(tui::fork_tab_close_token(tui::fork_tab_close_delay("0")) == "off");
    CHECK(tui::fork_tab_close_token(600s) == "600");
}

TEST_CASE("Only a finished, untouched tab the model opened closes by itself",
          "[fork][fork_tabs]") {
    const auto quiet = Clock::now();
    CHECK(tui::fork_tab_closes_at(finished_fork(quiet), 180s) == quiet + 180s);

    SECTION("a tab the user opened or took over stays") {
        auto facts = finished_fork(quiet);
        facts.opened_by_model = false;
        CHECK_FALSE(tui::fork_tab_closes_at(facts, 180s).has_value());
    }
    SECTION("a fork that has not delivered, or reported itself blocked, stays") {
        auto facts = finished_fork(quiet);
        facts.delivered_done = false;
        CHECK_FALSE(tui::fork_tab_closes_at(facts, 180s).has_value());
    }
    SECTION("the tab on screen stays") {
        auto facts = finished_fork(quiet);
        facts.on_screen = true;
        CHECK_FALSE(tui::fork_tab_closes_at(facts, 180s).has_value());
    }
    SECTION("a tab still holding work, a question or a draft stays") {
        auto facts = finished_fork(quiet);
        facts.busy = true;
        CHECK_FALSE(tui::fork_tab_closes_at(facts, 180s).has_value());
    }
    SECTION("nothing closes when the setting is off") {
        CHECK_FALSE(tui::fork_tab_closes_at(finished_fork(quiet), std::nullopt).has_value());
    }
}

TEST_CASE("A closing tab's dot empties as its wait runs out", "[fork][fork_tabs][tui]") {
    const auto start = Clock::now();
    const auto closes_at = start + 180s;
    CHECK(tui::fork_tab_time_left(closes_at, 180s, start) == 1.0);
    CHECK(tui::fork_tab_time_left(closes_at, 180s, start + 90s) == 0.5);
    CHECK(tui::fork_tab_time_left(closes_at, 180s, start + 400s) == 0.0);
    // A clock that went back reads as a full wait, never more.
    CHECK(tui::fork_tab_time_left(closes_at, 180s, start - 60s) == 1.0);

    CHECK(tui::fork_tab_closing_glyph(1.0) == "●");
    CHECK(tui::fork_tab_closing_glyph(0.7) == "◕");
    CHECK(tui::fork_tab_closing_glyph(0.4) == "◑");
    CHECK(tui::fork_tab_closing_glyph(0.1) == "◔");
    CHECK(tui::fork_tab_closing_glyph(0.0) == "○");
}

TEST_CASE("The parent hears which fork tabs closed and how to reopen them",
          "[fork][fork_tabs][messages]") {
    CHECK(tui::describe_fork_tab_delay(180s) == "3 min");
    CHECK(tui::describe_fork_tab_delay(90s) == "90 s");
    CHECK(tui::describe_fork_tab_delay(3600s) == "1 h");

    const auto one = tui::fork_tabs_closed_notice({"backend"}, 180s);
    CHECK_THAT(one, ContainsSubstring("Closed the tab of fork “backend”: it delivered and sat "
                                      "untouched for 3 min."));
    CHECK_THAT(one, ContainsSubstring("Its conversation is saved; /resume reopens it."));

    const auto three = tui::fork_tabs_closed_notice({"a", "b", "c"}, 600s);
    CHECK_THAT(three, ContainsSubstring("Closed the tabs of forks “a”, “b” and “c”: they "
                                        "delivered and sat untouched for 10 min."));
    CHECK_THAT(three, ContainsSubstring("Their conversations are saved; /resume reopens them."));
}

TEST_CASE("A tab is the user's unless the model opened it, until the user takes it over",
          "[fork][fork_tabs][thread_runtime]") {
    auto runtime = make_runtime("fork1111");
    CHECK_FALSE(runtime->tab_kept_by_model());
    runtime->entrust_tab_to_model();
    CHECK(runtime->tab_kept_by_model());
    runtime->claim_tab();
    CHECK_FALSE(runtime->tab_kept_by_model());
}

TEST_CASE("Switching threads stamps when both left or came on screen",
          "[fork][fork_tabs][thread_runtime]") {
    tui::ThreadRuntimeRegistry registry;
    auto parent = make_runtime("parent11");
    auto fork = make_runtime("fork1111");
    REQUIRE(registry.insert(parent));
    REQUIRE(registry.insert(fork));
    REQUIRE(registry.select(parent->session_id()));
    CHECK(fork->last_seen() == Clock::time_point{});

    const auto before = Clock::now();
    REQUIRE(registry.select(fork->session_id()));
    CHECK(fork->last_seen() >= before);
    const auto shown = fork->last_seen();

    // Leaving the fork restarts its quiet time from that moment.
    REQUIRE(registry.select(parent->session_id()));
    CHECK(fork->last_seen() >= shown);
    CHECK(parent->last_seen() >= before);
}

TEST_CASE("The sweeper closes finished model forks and tells their parent once",
          "[fork][fork_tabs][sweeper]") {
    SweepWorld world;
    const auto parent = make_runtime("parent11");
    const auto done_a = model_fork("forka111", "backend");
    const auto done_b = model_fork("forkb222", "frontend");
    const auto blocked = model_fork("forkc333", "docs", core::fork::Outcome::blocked);
    const auto drafting = model_fork("forkd444", "tests");
    const auto mine = model_fork("forke555", "mine");
    mine->claim_tab();
    for (const auto& thread : {parent, done_a, done_b, blocked, drafting, mine}) {
        REQUIRE(world.threads.insert(thread));
    }
    REQUIRE(world.threads.select(parent->session_id()));
    world.busy = {"forkd444"};

    // Counting down: the tabs show their wait, nothing closes yet.
    world.now += std::chrono::seconds(90);
    CHECK(world.sweeper.closing(done_a) > 0.4);
    CHECK_FALSE(world.sweeper.closing(blocked).has_value());
    CHECK_FALSE(world.sweeper.closing(mine).has_value());
    CHECK_FALSE(world.sweeper.closing(parent).has_value());
    world.sweeper.sweep();
    CHECK(world.closed.empty());
    CHECK(world.repaints == 1);

    // Time is up: both finished forks go, in one line to their parent.
    world.now += std::chrono::seconds(120);
    world.sweeper.sweep();
    CHECK(world.closed == std::vector<std::string>{"forka111", "forkb222"});
    REQUIRE(world.lines.size() == 1);
    CHECK(world.lines[0].first == "parent11");
    CHECK_THAT(world.lines[0].second, ContainsSubstring("“backend” and “frontend”"));

    // What stays: a blocked fork, one still holding a draft, one the user took.
    CHECK(world.threads.find("forkc333") != nullptr);
    CHECK(world.threads.find("forkd444") != nullptr);
    CHECK(world.threads.find("forke555") != nullptr);
}

TEST_CASE("A tab that cannot close is left to the user, not retried",
          "[fork][fork_tabs][sweeper]") {
    SweepWorld world;
    const auto parent = make_runtime("parent11");
    const auto fork = model_fork("forka111", "backend");
    REQUIRE(world.threads.insert(parent));
    REQUIRE(world.threads.insert(fork));
    REQUIRE(world.threads.select(parent->session_id()));
    int attempts = 0;
    tui::ForkTabSweeper refusing{world.threads, tui::ForkTabSweeper::Port{
        .delay = [] { return std::optional(std::chrono::seconds(180)); },
        .busy = [](const tui::ThreadRuntime::Ptr&) { return false; },
        .close = [&](std::string_view) -> std::optional<std::string> {
            ++attempts;
            return "it could not be saved";
        },
        .notify = [](const tui::ThreadRuntime::Ptr&, std::string) {},
        .repaint = [] {},
        .post = [](std::function<void()> task) { task(); return true; },
        .now = [&] { return world.now + std::chrono::seconds(600); },
    }};
    refusing.sweep();
    refusing.sweep();
    CHECK(attempts == 1);
    CHECK_FALSE(fork->tab_kept_by_model());
}
