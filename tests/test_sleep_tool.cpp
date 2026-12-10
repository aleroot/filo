#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/tools/SleepTool.hpp"

#include <atomic>
#include <chrono>

using namespace std::chrono_literals;
using core::tools::SleepEnd;

TEST_CASE("Sleep reads its duration and refuses one out of range", "[sleep]") {
    CHECK(core::tools::sleep_duration(R"({"duration_ms":1500})").value() == 1500ms);
    CHECK(core::tools::sleep_duration(R"({"duration_ms":43200000})").value() == core::tools::kMaxSleep);
    for (const auto* arguments : {R"({"duration_ms":0})", R"({"duration_ms":43200001})", R"({})",
                                  R"({"duration_ms":"5"})", "not json"}) {
        CAPTURE(arguments);
        CHECK_FALSE(core::tools::sleep_duration(arguments).has_value());
    }
    CHECK_THAT(core::tools::sleep_duration(R"({"duration_ms":0})").error(),
               Catch::Matchers::ContainsSubstring("between 1 and 43200000"));
}

TEST_CASE("Sleep waits its duration unless something wakes it", "[sleep]") {
    const auto started = std::chrono::steady_clock::now();
    CHECK(core::tools::sleep_until_woken(60ms, [] { return false; }) == SleepEnd::Completed);
    CHECK(std::chrono::steady_clock::now() - started >= 60ms);

    // Woken long before its hour is up.
    std::atomic<int> checks{0};
    const auto woken_at = std::chrono::steady_clock::now();
    CHECK(core::tools::sleep_until_woken(1h, [&] { return ++checks >= 3; }) == SleepEnd::Interrupted);
    CHECK(std::chrono::steady_clock::now() - woken_at < 5s);
}

TEST_CASE("Sleep reports its wall time the way Codex does", "[sleep]") {
    CHECK(core::tools::sleep_result(std::chrono::duration<double>(1.5), SleepEnd::Completed)
          == "Wall time: 1.5000 seconds\nSleep completed.");
    CHECK(core::tools::sleep_result(std::chrono::duration<double>(0.25), SleepEnd::Interrupted)
          == "Wall time: 0.2500 seconds\nSleep interrupted by new input.");
}
