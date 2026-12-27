#include "ContextGauge.hpp"

#include "../llm/TokenDensity.hpp"

#include <algorithm>
#include <utility>

namespace core::context {

void ContextGauge::refresh(const Messages& history, ContextTarget target) noexcept {
    restore(history, target);
    snapshot_ = measure(history, target);
    refresh_compaction_start(target);
}

ContextWindowSnapshot ContextGauge::measure(
    const Messages& history, ContextTarget target) const noexcept {
    return ContextWindowTracker::snapshot(history, target.provider, target.model,
                                          &calibration_, tool_tokens(target.model));
}

void ContextGauge::conversation_replaced() noexcept {
    restore_pending_ = true;
    tool_chars_.reset();
}

void ContextGauge::set_offered_tools(std::span<const core::llm::Tool> tools) {
    tool_chars_ = ContextWindowTracker::tool_chars(tools);
}

bool ContextGauge::knows_offered_tools(const Messages& history, ContextTarget target) noexcept {
    restore(history, target);
    return tool_chars_.has_value();
}

std::size_t ContextGauge::tool_tokens(std::string_view model) const noexcept {
    return core::llm::token_density(model).tokens(tool_chars_.value_or(0));
}

void ContextGauge::record(
    std::string key, const ContextMeasurement& measurement, Messages& history) {
    calibration_.record_on_history(std::move(key), measurement, history);
}

void ContextGauge::set_compaction_policy(
    CompactionTriggerPolicy policy, ContextTarget target) noexcept {
    compaction_policy_ = policy;
    refresh_compaction_start(target);
}

bool ContextGauge::compaction_due(
    const Messages& history, ContextTarget target, std::size_t incoming_tokens) noexcept {
    if (compaction_policy_.configured_token_threshold <= 0) return false;
    restore(history, target);
    return ContextWindowTracker::compaction_decision(
               history, target.provider, target.model, compaction_policy_, &calibration_,
               incoming_tokens, tool_tokens(target.model))
        .should_compact;
}

void ContextGauge::restore(const Messages& history, ContextTarget target) noexcept {
    if (!restore_pending_ || !target.provider) return;
    restore_pending_ = false;
    try {
        const auto key = target.provider->context_key(target.model);
        calibration_.restore_from_history(
            key, history, [&](std::span<const core::llm::Message> measured) {
                return ContextWindowTracker::estimate_for(
                    Messages(measured.begin(), measured.end()), target.provider, target.model);
            });
        if (!tool_chars_) {
            tool_chars_ = calibration_.tool_tokens(key, history).transform([&](std::size_t tokens) {
                return core::llm::token_density(target.model).chars(tokens);
            });
        }
    } catch (...) {
        // Restoring is best effort: the estimate stands until the next reply.
    }
}

void ContextGauge::refresh_compaction_start(ContextTarget target) noexcept {
    snapshot_.auto_compact_tokens = std::max(
        ContextWindowTracker::compaction_threshold(
            compaction_policy_, target.provider, target.model, snapshot_.max_context_tokens),
        0);
}

} // namespace core::context
