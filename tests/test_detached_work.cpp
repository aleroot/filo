#include <catch2/catch_test_macros.hpp>

#include "core/utils/DetachedWorkTracker.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using core::utils::DetachedWorkTracker;

namespace {

// Records, when destroyed, how much tracked work was still counted then.
struct CountOnDestruction {
    std::shared_ptr<std::size_t> seen;
    ~CountOnDestruction() {
        if (seen) *seen = DetachedWorkTracker::instance().active();
    }
};

[[nodiscard]] std::size_t occurrences(const std::string& text, const std::string& needle) {
    std::size_t count = 0;
    for (auto at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1)) {
        ++count;
    }
    return count;
}

} // namespace

TEST_CASE("Tracked work is counted until what it captured is destroyed", "[detached]") {
    auto& tracker = DetachedWorkTracker::instance();
    REQUIRE(tracker.wait_for_idle(std::chrono::seconds(5)));

    auto seen = std::make_shared<std::size_t>(0);
    {
        auto work = DetachedWorkTracker::track(
            [probe = std::make_shared<CountOnDestruction>(seen)] {});
        // Counted from creation, before any thread runs it.
        CHECK(tracker.active() == 1);
        // A move hands the count over; it is not counted twice.
        auto moved = std::move(work);
        CHECK(tracker.active() == 1);
        moved();
    }
    // The capture died while the work was still counted, then the count dropped.
    CHECK(*seen == 1);
    CHECK(tracker.active() == 0);
}

TEST_CASE("Waiting for detached work waits for its captures too", "[detached]") {
    auto& tracker = DetachedWorkTracker::instance();
    REQUIRE(tracker.wait_for_idle(std::chrono::seconds(5)));

    // Its destructor is the last thing the thread does, after the body returned:
    // a count dropped by the body would report idle before it runs.
    struct SlowToRelease {
        std::shared_ptr<std::atomic_bool> released;
        ~SlowToRelease() {
            if (!released) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            released->store(true);
        }
    };
    auto released = std::make_shared<std::atomic_bool>(false);
    std::thread(DetachedWorkTracker::track(
        [held = std::make_shared<SlowToRelease>(released)] {})).detach();

    REQUIRE(tracker.wait_for_idle(std::chrono::seconds(5)));
    CHECK(released->load());
}

TEST_CASE("Settling returns at once when no detached work is left", "[detached]") {
    auto& tracker = DetachedWorkTracker::instance();
    std::thread(DetachedWorkTracker::track([] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    })).detach();

    // Returns (rather than ending the process) because the work ends in time.
    DetachedWorkTracker::settle_or_exit_now(std::chrono::seconds(5), 3);
    CHECK(tracker.active() == 0);
}

TEST_CASE("Every detached thread in Filo is started through track()", "[detached]") {
    // A detached thread that is not counted can outlive what it uses: the
    // process's shutdown cannot wait for it, and it crashed CI once, after
    // every assertion had passed.
    const auto src = std::filesystem::path(__FILE__).parent_path().parent_path() / "src";
    REQUIRE(std::filesystem::is_directory(src));

    std::vector<std::string> untracked;
    std::size_t detached = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(src)) {
        const auto extension = entry.path().extension();
        if (!entry.is_regular_file() || (extension != ".cpp" && extension != ".hpp")) continue;
        std::ifstream file(entry.path());
        const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
        const auto detaches = occurrences(text, ".detach()");
        detached += detaches;
        if (detaches > occurrences(text, "DetachedWorkTracker::track(")) {
            untracked.push_back(std::filesystem::relative(entry.path(), src).string());
        }
    }

    INFO("Files that detach more threads than they track: " << [&] {
        std::ostringstream out;
        for (const auto& path : untracked) out << path << ' ';
        return out.str();
    }());
    CHECK(untracked.empty());
    // The scan found the code it guards.
    CHECK(detached > 0);
}
