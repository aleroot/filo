#include "ResponseSpeed.hpp"

#include <algorithm>

namespace core::llm::routing {

namespace {

// Weight of the newest sample: recent behaviour matters more than old.
constexpr double kEmaAlpha = 0.25;

} // namespace

void ResponseSpeed::Ema::add(double sample) {
    value = seeded ? value * (1.0 - kEmaAlpha) + sample * kEmaAlpha : sample;
    seeded = true;
}

void ResponseSpeed::observe(const ResponseTiming& timing) {
    if (timing.total.count() <= 0) return;

    const auto first_output = std::clamp(timing.first_output, decltype(timing.total){0}, timing.total);
    first_output_ms_.add(static_cast<double>(first_output.count()));

    // A reply that arrived in one piece shows no rate.
    const auto generation = timing.total - first_output;
    if (timing.output_tokens <= 0 || generation.count() <= 0) return;
    generation_ms_.add(static_cast<double>(generation.count()));
    generated_tokens_.add(static_cast<double>(timing.output_tokens));
}

std::optional<double> ResponseSpeed::predicted_ms() const {
    if (!generation_ms_.seeded) return std::nullopt;
    const double ms_per_token = generation_ms_.value / generated_tokens_.value;
    return first_output_ms_.value + kTypicalOutputTokens * ms_per_token;
}

} // namespace core::llm::routing
