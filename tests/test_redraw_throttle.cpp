#include <catch2/catch_test_macros.hpp>

#include "tui/Constants.hpp"
#include "tui/RedrawThrottle.hpp"

#include <atomic>
#include <chrono>
#include <thread>

using namespace std::chrono_literals;

namespace {

/// Waits up to @p limit for @p count to reach @p expected.
bool eventually(const std::atomic<int>& count, int expected,
                std::chrono::milliseconds limit = 2s) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (std::chrono::steady_clock::now() < deadline) {
        if (count.load() >= expected) return true;
        std::this_thread::sleep_for(1ms);
    }
    return count.load() >= expected;
}

} // namespace

TEST_CASE("A lone redraw request is posted at once", "[redraw_throttle]") {
    std::atomic<int> posts{0};
    tui::RedrawThrottle throttle(40ms, [&] { ++posts; });

    throttle.request();
    // Synchronous: no interval has passed since a previous redraw.
    REQUIRE(posts.load() == 1);
}

TEST_CASE("A burst of redraw requests becomes one redraw at the end of the interval",
          "[redraw_throttle]") {
    std::atomic<int> posts{0};
    std::atomic<std::chrono::steady_clock::time_point::rep> last_post{0};
    tui::RedrawThrottle throttle(60ms, [&] {
        last_post = std::chrono::steady_clock::now().time_since_epoch().count();
        ++posts;
    });

    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 200; ++i) {
        throttle.request();
    }
    REQUIRE(posts.load() == 1);

    // The trailing redraw is never dropped: it shows the last change.
    REQUIRE(eventually(posts, 2));
    const auto trailing = std::chrono::steady_clock::time_point(
        std::chrono::steady_clock::duration(last_post.load()));
    CHECK(trailing - start >= 60ms);

    std::this_thread::sleep_for(150ms);
    CHECK(posts.load() == 2);
}

TEST_CASE("Redraws keep flowing at the capped rate while requests keep coming",
          "[redraw_throttle]") {
    std::atomic<int> posts{0};
    tui::RedrawThrottle throttle(20ms, [&] { ++posts; });

    const auto end = std::chrono::steady_clock::now() + 300ms;
    while (std::chrono::steady_clock::now() < end) {
        throttle.request();
        std::this_thread::sleep_for(1ms);
    }
    std::this_thread::sleep_for(50ms);
    // ~15 at 20 ms over 300 ms; far fewer than the ~250 requests, and not
    // starved either.
    CHECK(posts.load() >= 6);
    CHECK(posts.load() <= 17);
}

TEST_CASE("A stopped throttle drops its pending redraw and ignores requests",
          "[redraw_throttle]") {
    std::atomic<int> posts{0};
    tui::RedrawThrottle throttle(80ms, [&] { ++posts; });

    throttle.request();
    throttle.request();  // deferred
    throttle.stop();
    throttle.request();
    std::this_thread::sleep_for(150ms);
    CHECK(posts.load() == 1);
    throttle.stop();  // idempotent
}
