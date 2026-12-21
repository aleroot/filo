#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace core::llm {

/// One wire id a serving endpoint sells, with the request values its live
/// catalog fixes for that id. Antigravity's `fetchAvailableModels` lists a
/// family once per thinking level (`claude-opus-5-5-low`, `-high`, ...), each
/// with its own telemetry enum, output cap and thinking level; Filo folds the
/// family into one model and keeps the SKUs here, so the serializer sends what
/// the endpoint's own client sends even for a SKU no snapshot knows.
struct CatalogSku {
    std::string id;
    /// The enum the endpoint's client labels requests with (Antigravity
    /// `model`, e.g. `MODEL_PLACEHOLDER_M525`). Empty when the catalog gave none.
    std::string wire_label = {};
    /// `maxOutputTokens` the catalog sets for this id; 0 when it gave none.
    std::int32_t max_output_tokens = 0;
    /// The catalog's `thinkingLevel` number for this id, when it gave one.
    std::optional<std::int64_t> thinking_level = {};
    /// Retired ids the catalog moves to this one (Antigravity
    /// `deprecatedModelIds[old].newModelId`): the endpoint's client never
    /// sends them, it sends this id instead.
    std::vector<std::string> replaces = {};
};

/// The SKU named `id` in `skus`, or nullptr.
[[nodiscard]] inline const CatalogSku* find_catalog_sku(std::span<const CatalogSku> skus,
                                                        std::string_view id) noexcept {
    for (const auto& sku : skus) {
        if (sku.id == id) return &sku;
    }
    return nullptr;
}

/// The SKU that replaces the retired id `id` in `skus`, or nullptr.
[[nodiscard]] inline const CatalogSku* find_catalog_successor(std::span<const CatalogSku> skus,
                                                              std::string_view id) noexcept {
    for (const auto& sku : skus) {
        for (const auto& retired : sku.replaces) {
            if (retired == id) return &sku;
        }
    }
    return nullptr;
}

} // namespace core::llm
