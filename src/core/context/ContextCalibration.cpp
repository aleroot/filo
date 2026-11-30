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
    std::size_t estimate) const {
    const auto found = std::ranges::find_if(
        targets_, [&](const auto& entry) { return entry.first == key; });
    if (found == targets_.end()) return std::nullopt;
    const auto& measured = found->second;
    if (measured.prompt_tokens == 0 || !measured.anchor.extended_by(history)) return std::nullopt;
    // The measured part is exact; what changed since (turns any target
    // added, a system prompt that grew or shrank) is estimated.
    if (estimate >= measured.estimated_tokens) {
        return measured.prompt_tokens + (estimate - measured.estimated_tokens);
    }
    const std::size_t removed = measured.estimated_tokens - estimate;
    return measured.prompt_tokens > removed ? measured.prompt_tokens - removed : 0;
}

} // namespace core::context
