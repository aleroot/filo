#include "ContextCalibration.hpp"

#include <algorithm>

namespace core::context {

void ContextCalibration::record(std::string key, ContextMeasurement measurement) {
    std::erase_if(targets_, [&](const auto& entry) { return entry.first == key; });
    targets_.insert(targets_.begin(), {std::move(key), measurement});
    if (targets_.size() > kMaxTargets) targets_.resize(kMaxTargets);
}

std::optional<std::size_t> ContextCalibration::calibrated(
    std::string_view key,
    const std::vector<core::llm::Message>& history,
    std::size_t estimate,
    std::size_t tool_tokens) const {
    const auto found = std::ranges::find_if(
        targets_, [&](const auto& entry) { return entry.first == key; });
    if (found == targets_.end() || found->second.prompt_tokens == 0) return std::nullopt;
    const auto& measured = found->second;
    // Tools nobody recorded are taken as unchanged: the reported size holds them.
    const std::size_t measured_estimate =
        measured.estimated_tokens + measured.tool_tokens.value_or(tool_tokens);
    estimate += tool_tokens;
    if (!measured.anchor.extended_by(history)) {
        // The size no longer applies, but how this target tokenizes does.
        // Small prompts, and ones whose tools are unknown, say too little.
        if (!measured.tool_tokens || measured.prompt_tokens < kMinScalingTokens
            || measured_estimate == 0) {
            return std::nullopt;
        }
        const double scale = std::clamp(
            static_cast<double>(measured.prompt_tokens) / static_cast<double>(measured_estimate),
            0.5, 2.0);
        return static_cast<std::size_t>(static_cast<double>(estimate) * scale);
    }
    // The measured part is exact; what changed since (turns any target
    // added, a system prompt that grew or shrank) is estimated.
    if (estimate >= measured_estimate) {
        return measured.prompt_tokens + (estimate - measured_estimate);
    }
    const std::size_t removed = measured_estimate - estimate;
    return measured.prompt_tokens > removed ? measured.prompt_tokens - removed : 0;
}

std::optional<std::size_t> ContextCalibration::tool_tokens(std::string_view key) const {
    const auto found = std::ranges::find_if(
        targets_, [&](const auto& entry) { return entry.first == key; });
    return found == targets_.end() ? std::nullopt : found->second.tool_tokens;
}

void ContextCalibration::record_on_history(std::string key, ContextMeasurement measurement,
                                           std::vector<core::llm::Message>& history) {
    if (measurement.anchor.turns > 0
        && measurement.anchor.turns == core::llm::conversation::turn_count(history)
        && measurement.anchor.extended_by(history)) {
        if (auto* last = core::llm::conversation::last_message(history)) {
            last->reported_prompt = {
                .target = key,
                .prompt_tokens = measurement.prompt_tokens,
                .digest = measurement.anchor.digest,
                .tool_tokens = measurement.tool_tokens,
            };
        }
    }
    record(std::move(key), std::move(measurement));
}

void ContextCalibration::restore_from_history(
    std::string_view key, std::span<const core::llm::Message> history,
    const std::function<std::size_t(std::span<const core::llm::Message>)>& estimate_of) {
    const std::size_t measured_turns = this->measured_turns(key, history);
    for (auto end = history.size(); end > 0; --end) {
        const auto& reported = history[end - 1].reported_prompt;
        if (reported.prompt_tokens == 0 || reported.target != key) continue;
        const auto measured = history.first(end);
        const auto anchor = core::llm::conversation::Anchor::of(measured);
        // A compaction can keep a message whose earlier history changed.
        if (anchor.digest != reported.digest) continue;
        if (anchor.turns <= measured_turns) break;
        record(std::string(key), {
            .prompt_tokens = reported.prompt_tokens,
            .estimated_tokens = estimate_of(measured),
            .tool_tokens = reported.tool_tokens,
            .anchor = anchor,
        });
        break;
    }
}

std::size_t ContextCalibration::measured_turns(
    std::string_view key, std::span<const core::llm::Message> history) const {
    const auto found = std::ranges::find_if(
        targets_, [&](const auto& entry) { return entry.first == key; });
    if (found == targets_.end()) return 0;
    const auto& measured = found->second;
    return measured.prompt_tokens > 0 && measured.anchor.extended_by(history)
        ? measured.anchor.turns : 0;
}

} // namespace core::context
