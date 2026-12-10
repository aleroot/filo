#pragma once

#include <chrono>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace tui {

/// Waits, off the UI thread, for provider model catalogs that are still being
/// fetched, then reports once they have all settled.
///
/// A picker never waits for the network: it opens on what is already known
/// and hands the catalogs it opened without to a watch, whose callback
/// rebuilds the page. Only the latest watch matters, so starting one stops the
/// previous at once (its callback never runs); destroying the watch stops it
/// too. Stopping never waits for a fetch, so it is safe on the UI thread.
class ModelCatalogWatch {
public:
    /// Runs `on_settled` on the watch thread once every catalog in `catalogs`
    /// has settled or `timeout_per_catalog` ran out for it. The callback must
    /// hand its work to the UI thread itself. An empty list only stops the
    /// previous watch.
    void watch(std::vector<std::string> catalogs,
               std::function<void()> on_settled,
               std::chrono::milliseconds timeout_per_catalog = std::chrono::seconds{30});

    /// Stops the current watch, if any, without running its callback.
    void stop();

private:
    std::jthread worker_;
};

} // namespace tui
