#include "ModelCatalogWatch.hpp"

#include "core/llm/ModelCatalogDiscovery.hpp"

#include <utility>

namespace tui {

void ModelCatalogWatch::watch(std::vector<std::string> catalogs,
                              std::function<void()> on_settled,
                              std::chrono::milliseconds timeout_per_catalog) {
    stop();
    if (catalogs.empty()) {
        return;
    }
    worker_ = std::jthread([catalogs = std::move(catalogs),
                            on_settled = std::move(on_settled),
                            timeout_per_catalog](std::stop_token stop_token) {
        const auto& availability = core::llm::ModelCatalogAvailability::instance();
        for (const auto& catalog : catalogs) {
            (void)availability.wait_for_snapshot(catalog, timeout_per_catalog, stop_token);
            if (stop_token.stop_requested()) {
                return;
            }
        }
        on_settled();
    });
}

void ModelCatalogWatch::stop() {
    if (worker_.joinable()) {
        worker_.request_stop();
        worker_.join();
    }
}

} // namespace tui
