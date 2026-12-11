#include "CodexRateCard.hpp"

#include <array>

namespace core::llm {

namespace {

struct RateRow {
    std::string_view model;
    PlanCreditRates rates;
    /// Fast (`priority`) multiplier on included usage; 0 = not published.
    double fast_included = 0.0;
};

// learn.chatgpt.com/docs/pricing, read 2026-12-02 (GPT-6.3 Astra 2026-12-11): "Token rates" (credits
// per 1M input / cached input / output tokens, Standard speed) and "Speed
// multipliers" (Fast, included usage column).
constexpr std::array kRateCard{
    RateRow{"gpt-6.3-astra", {200.0, 10.0, 1000.0}, 2.0},
    RateRow{"gpt-6.2-astra", {200.0, 10.0, 1000.0}, 2.0},
    RateRow{"gpt-6.2-sol", {50.0, 2.5, 250.0}, 2.0},
    RateRow{"gpt-6.1-sol", {50.0, 2.5, 250.0}, 2.5},
    RateRow{"gpt-6.1-terra", {25.0, 1.25, 125.0}, 2.5},
    RateRow{"gpt-6-astra", {250.0, 25.0, 1250.0}, 2.5},
    RateRow{"gpt-6-sol", {50.0, 5.0, 250.0}, 2.5},
    RateRow{"gpt-6-luna", {2.5, 0.25, 12.5}, 2.5},
    RateRow{"gpt-5.6-sol", {100.0, 10.0, 500.0}, 0.0},
    RateRow{"gpt-5.6-terra", {50.0, 5.0, 300.0}, 0.0},
    RateRow{"gpt-5.6-luna", {5.0, 0.5, 30.0}, 0.0},
};

[[nodiscard]] const RateRow* find_row(std::string_view model) noexcept {
    for (const auto& row : kRateCard) {
        if (row.model == model) return &row;
    }
    return nullptr;
}

} // namespace

std::optional<PlanCreditRates> codex_standard_credit_rates(std::string_view model) noexcept {
    const auto* row = find_row(model);
    if (row == nullptr) return std::nullopt;
    return row->rates;
}

std::optional<double> codex_included_usage_multiplier(
    std::string_view model, std::string_view service_tier) noexcept {
    const auto* row = find_row(model);
    if (row == nullptr) return std::nullopt;
    if (service_tier.empty()) return 1.0;
    if (service_tier == "priority" && row->fast_included > 0.0) return row->fast_included;
    return std::nullopt;
}

std::optional<PlanCreditRates> codex_credit_rates(
    std::string_view model, std::string_view service_tier) noexcept {
    const auto rates = codex_standard_credit_rates(model);
    const auto multiplier = codex_included_usage_multiplier(model, service_tier);
    if (!rates || !multiplier) return std::nullopt;
    return PlanCreditRates{
        .input = rates->input * *multiplier,
        .cached_input = rates->cached_input * *multiplier,
        .output = rates->output * *multiplier,
    };
}

} // namespace core::llm
