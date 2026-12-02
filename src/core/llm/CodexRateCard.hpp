#pragma once

#include <optional>
#include <string_view>

namespace core::llm {

/// What a ChatGPT plan charges a model's tokens against its usage allowance,
/// in credits per million tokens. Codex credit billing has no cache-write
/// charge: a token is either input, cached input, or output.
struct PlanCreditRates {
    double input = 0.0;
    double cached_input = 0.0;
    double output = 0.0;

    bool operator==(const PlanCreditRates&) const = default;
};

/// The Standard-speed rates of OpenAI's Codex rate card
/// (learn.chatgpt.com/docs/pricing, "Token rates", read 2026-12-02), for the
/// exact model ids the ChatGPT Codex backend serves. nullopt for any model
/// the card does not list: a guessed rate would be worse than none.
[[nodiscard]] std::optional<PlanCreditRates> codex_standard_credit_rates(
    std::string_view model) noexcept;

/// How many times the Standard rate @p model costs the plan's included usage
/// at @p service_tier (the request's `service_tier`; empty = Standard). Only
/// `priority` (Fast) is published per model, in the same card's "Speed
/// multipliers"; nullopt for any other tier or an unlisted model.
[[nodiscard]] std::optional<double> codex_included_usage_multiplier(
    std::string_view model, std::string_view service_tier) noexcept;

/// The rates @p model costs at @p service_tier, or nullopt when either half
/// is unpublished.
[[nodiscard]] std::optional<PlanCreditRates> codex_credit_rates(
    std::string_view model, std::string_view service_tier) noexcept;

} // namespace core::llm
