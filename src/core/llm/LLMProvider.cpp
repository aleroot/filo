#include "LLMProvider.hpp"

#include "ModelRegistry.hpp"

namespace core::llm {

std::optional<ModelInfo> LLMProvider::catalog_card([[maybe_unused]] std::string_view model) const {
    return std::nullopt;
}

} // namespace core::llm
