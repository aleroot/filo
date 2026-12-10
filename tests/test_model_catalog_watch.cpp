#include <catch2/catch_test_macros.hpp>

#include "core/llm/ModelCatalogDiscovery.hpp"
#include "tui/ModelCatalogWatch.hpp"

#include <atomic>
#include <chrono>
#include <future>
#include <string>
#include <thread>

using core::llm::ModelCatalogAvailability;
using core::llm::ModelCatalogDiscoveryResult;

namespace {

void begin_fetch(std::string_view catalog) {
    REQUIRE(ModelCatalogAvailability::instance().try_mark_refreshing(catalog));
}

void finish_fetch(std::string_view catalog) {
    ModelCatalogDiscoveryResult result;
    result.attempted = true;
    ModelCatalogAvailability::instance().record_result(catalog, result, {});
}

constexpr auto kSettleWait = std::chrono::seconds{5};
constexpr auto kQuietWait = std::chrono::milliseconds{100};

} // namespace

TEST_CASE("A catalog watch reports once every catalog it waits for has settled",
          "[tui][model-catalog][watch]") {
    begin_fetch("watch-first");
    begin_fetch("watch-second");

    std::promise<void> settled;
    auto reported = settled.get_future();
    tui::ModelCatalogWatch watch;
    watch.watch({"watch-first", "watch-second"}, [&] { settled.set_value(); });

    finish_fetch("watch-first");
    CHECK(reported.wait_for(kQuietWait) == std::future_status::timeout);

    finish_fetch("watch-second");
    CHECK(reported.wait_for(kSettleWait) == std::future_status::ready);
}

TEST_CASE("A new catalog watch replaces the previous one without running it",
          "[tui][model-catalog][watch]") {
    begin_fetch("watch-replaced");
    begin_fetch("watch-current");

    std::atomic_int replaced_runs{0};
    std::promise<void> settled;
    auto reported = settled.get_future();
    tui::ModelCatalogWatch watch;
    watch.watch({"watch-replaced"}, [&] { ++replaced_runs; });

    const auto replaced_at = std::chrono::steady_clock::now();
    watch.watch({"watch-current"}, [&] { settled.set_value(); });
    // Replacing joins the old wait on the caller's (UI) thread: it must not
    // sit out the fetch it was waiting for.
    CHECK(std::chrono::steady_clock::now() - replaced_at < std::chrono::seconds{1});

    finish_fetch("watch-replaced");
    finish_fetch("watch-current");
    CHECK(reported.wait_for(kSettleWait) == std::future_status::ready);
    CHECK(replaced_runs.load() == 0);
}

TEST_CASE("An empty catalog watch only stops the previous one",
          "[tui][model-catalog][watch]") {
    begin_fetch("watch-abandoned");

    std::atomic_int runs{0};
    tui::ModelCatalogWatch watch;
    watch.watch({"watch-abandoned"}, [&] { ++runs; });
    watch.watch({}, [&] { ++runs; });

    finish_fetch("watch-abandoned");
    std::this_thread::sleep_for(kQuietWait);
    CHECK(runs.load() == 0);
}

TEST_CASE("Destroying a catalog watch does not wait for the fetch",
          "[tui][model-catalog][watch]") {
    begin_fetch("watch-destroyed");

    std::atomic_int runs{0};
    const auto destroyed_at = [&] {
        tui::ModelCatalogWatch watch;
        watch.watch({"watch-destroyed"}, [&] { ++runs; });
        return std::chrono::steady_clock::now();
    }();
    CHECK(std::chrono::steady_clock::now() - destroyed_at < std::chrono::seconds{1});
    CHECK(runs.load() == 0);

    finish_fetch("watch-destroyed");
}
