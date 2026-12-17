#pragma once

#include "../ModelCatalogSelector.hpp"

#include <memory>
#include <string_view>

namespace core::llm::providers {

/// The model an Antigravity session runs when the catalog cannot say.
inline constexpr std::string_view kAntigravityFallbackModel = "gemini-4-hydrogen";

/**
 * Selects the account's default agent model the way the hub does: the
 * catalog's `defaultAgentModelId`, which CodeAssistModelCatalogProvider lists
 * first. Only a live Code Assist catalog counts (its models carry SKUs; the
 * registry's public Gemini cards do not); without one the session runs
 * kAntigravityFallbackModel.
 */
[[nodiscard]] std::shared_ptr<const IModelCatalogSelector>
make_antigravity_model_catalog_selector();

} // namespace core::llm::providers
