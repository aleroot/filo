#include "AntigravityModelCatalogSelector.hpp"

#include <string>

namespace core::llm::providers {
namespace {

class AntigravityModelCatalogSelector final : public IModelCatalogSelector {
public:
    [[nodiscard]] ModelCatalogSelection select(
        std::span<const ModelInfo> models) const override {
        if (!models.empty() && !models.front().catalog_skus.empty()) {
            return {.model = models.front().canonical_id};
        }
        return {.model = std::string(kAntigravityFallbackModel)};
    }
};

} // namespace

std::shared_ptr<const IModelCatalogSelector>
make_antigravity_model_catalog_selector() {
    return std::make_shared<AntigravityModelCatalogSelector>();
}

} // namespace core::llm::providers
