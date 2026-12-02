#pragma once

#include "CodexRateCard.hpp"

#include <optional>
#include <string_view>

namespace core::llm {

struct ProviderMetadata;

/// What @p model's tokens cost the subscription plan the @p endpoint bills,
/// in plan credits per million, at the speed tier its requests are sent at
/// (@p configured_tier is the provider's `service_tier` setting). The tier
/// is checked against the endpoint's catalog snapshot as it is currently
/// known (ModelCatalogAvailability), so a card not yet fetched falls back to
/// the bundled deployment. Only the ChatGPT Codex backend bills published
/// plan credits; every other endpoint, and any model or tier OpenAI's card
/// does not list, gives nullopt.
[[nodiscard]] std::optional<PlanCreditRates> plan_credit_rates(
    const ProviderMetadata& endpoint,
    std::string_view configured_tier,
    std::string_view model);

} // namespace core::llm
