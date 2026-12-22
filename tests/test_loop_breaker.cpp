#include <catch2/catch_test_macros.hpp>

#include "core/agent/ConversationIdentity.hpp"
#include "core/agent/LoopBreaker.hpp"
#include "core/utils/Synchronized.hpp"

#include <string>
#include <thread>
#include <vector>

using namespace core::agent;

TEST_CASE("A synchronized value is reached only under its lock", "[synchronized]") {
    core::utils::Synchronized<std::vector<int>> values;
    std::vector<std::thread> writers;
    for (int t = 0; t < 4; ++t) {
        writers.emplace_back([&values] {
            for (int i = 0; i < 1'000; ++i) {
                values.with_lock([i](std::vector<int>& v) { v.push_back(i); });
            }
        });
    }
    for (auto& writer : writers) writer.join();
    CHECK(values.with_lock([](const std::vector<int>& v) { return v.size(); }) == 4'000);
    CHECK(values.copy().size() == 4'000);

    const core::utils::Synchronized<std::string> named(std::in_place, "filo");
    CHECK(named.copy() == "filo");
}

TEST_CASE("A conversation names itself by its scope, else its session", "[conversation-identity]") {
    ConversationIdentity identity;
    CHECK(identity.scope_or("s-1") == "s-1");
    CHECK(identity.cache_key_or("s-1") == "s-1");

    identity.conversation_scope = "worker-7";
    CHECK(identity.scope_or("s-1") == "worker-7");
    CHECK(identity.cache_key_or("s-1") == "worker-7");
    identity.prompt_cache_key = "parent-key";
    CHECK(identity.cache_key_or("s-1") == "parent-key");

    // The first turn roots the tree; an inherited root is kept.
    identity.adopt_root_turn("worker-7:1");
    identity.adopt_root_turn("worker-7:2");
    CHECK(identity.root_turn_id == "worker-7:1");
}

TEST_CASE("The loop breaker trips on consecutive failed batches only", "[loop-breaker]") {
    LoopBreaker breaker;
    std::vector<int> told;
    breaker.set_on_break([&](int rounds) { told.push_back(rounds); });
    const ToolBatchTally failed{.counted = 2, .counted_failures = 2};
    const ToolBatchTally worked{.counted = 2, .counted_failures = 1};
    const ToolBatchTally only_memory{};

    CHECK_FALSE(breaker.trips(failed));
    CHECK_FALSE(breaker.trips(failed));
    // A batch of memory failures alone neither counts nor resets.
    CHECK_FALSE(breaker.trips(only_memory));
    CHECK(breaker.trips(failed));
    CHECK(told == std::vector<int>{LoopBreaker::kThreshold});

    // It starts over after tripping, after a call that worked, and on reset.
    CHECK_FALSE(breaker.trips(failed));
    CHECK_FALSE(breaker.trips(worked));
    CHECK_FALSE(breaker.trips(failed));
    CHECK_FALSE(breaker.trips(failed));
    breaker.reset();
    CHECK_FALSE(breaker.trips(failed));
    CHECK(told.size() == 1);
}

TEST_CASE("The host is told outside the breaker's lock", "[loop-breaker]") {
    LoopBreaker breaker;
    // Resetting in reply would deadlock if the host were told under the lock.
    breaker.set_on_break([&](int) { breaker.reset(); });
    const ToolBatchTally failed{.counted = 1, .counted_failures = 1};
    for (int i = 1; i < LoopBreaker::kThreshold; ++i) CHECK_FALSE(breaker.trips(failed));
    CHECK(breaker.trips(failed));
}
