#include "PlanCreditPricing.hpp"

#include "LLMProvider.hpp"
#include "ModelCatalogDiscovery.hpp"
#include "ModelMetadata.hpp"
#include "OpenAIEndpointUtils.hpp"
#include "protocols/OpenAIResponsesProtocol.hpp"
#include "../utils/StringUtils.hpp"

namespace core::llm {

std::optional<PlanCreditRates> plan_credit_rates(const ProviderMetadata& endpoint,
                                                 std::string_view configured_tier,
                                                 std::string_view model) {
    const auto base_url = core::utils::str::to_lower_ascii_copy(
        core::utils::str::trim_trailing_slashes(endpoint.base_url));
    if (base_url != openai_endpoint::kChatGptCodexBaseUrl) return std::nullopt;

    // The endpoint's live catalog card decides which tiers the model offers,
    // as it does for the requests themselves.
    const auto snapshot = ModelCatalogAvailability::instance().snapshot(
        endpoint.service_id.empty() ? endpoint.provider_name : endpoint.service_id);
    const auto card = resolve_model_metadata(model, snapshot.models, nullptr).model;
    const auto rates = codex_credit_rates(
        model, protocols::codex_service_tier(
            model, configured_tier, card.has_value() ? &*card : nullptr));
    // Every published rate must be a positive price to be shown.
    if (!rates || rates->input <= 0.0 || rates->cached_input <= 0.0 || rates->output <= 0.0) {
        return std::nullopt;
    }
    return rates;
}

} // namespace core::llm
