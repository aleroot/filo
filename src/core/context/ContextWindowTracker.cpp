#include "ContextWindowTracker.hpp"

#include "../llm/ModelRegistry.hpp"
#include "../llm/ContextTokenEstimator.hpp"

#include <algorithm>
#include <cmath>

namespace core::context {
namespace {
std::size_t generic_estimate(
    const std::vector<core::llm::Message>& history,
    const core::llm::LLMProvider* provider,
    std::string_view model) noexcept {
    std::size_t total_chars = 0;
    // A recording costs tokens by its length, not by any text it carries.
    std::size_t audio_tokens = 0;
    // Where the latest user message starts the current turn: some models
    // drop opaque state from before it (LLMProvider::context_chars).
    std::size_t turn_start = 0;
    for (std::size_t index = history.size(); index > 0; --index) {
        if (history[index - 1].role == "user") {
            turn_start = index - 1;
            break;
        }
    }
    for (std::size_t index = 0; index < history.size(); ++index) {
        const auto& msg = history[index];
        for (const auto& part : msg.content_parts) {
            if (part.type == core::llm::ContentPartType::Audio) {
                audio_tokens += core::llm::estimated_audio_tokens(part);
            }
        }
        total_chars += msg.content.size();
        total_chars += msg.reasoning_content.size();
        for (const auto& item : msg.continuation_items) {
            // Native block snapshots duplicate text, tools, and signed reasoning.
            if (item.kind == "assistant_content") continue;
            if (!provider) {
                total_chars += item.payload.size();
                continue;
            }
            // Another provider's or model's opaque state is not sent.
            if (!provider->replays(item, model)) continue;
            total_chars += provider->context_chars(item, model, index < turn_start);
        }
        for (const auto& tc : msg.tool_calls) {
            total_chars += tc.function.name.size() + tc.function.arguments.size();
        }
    }
    return total_chars / 4 + 1 + audio_tokens;
}
} // namespace

std::size_t ContextWindowTracker::estimate_tokens(
    const std::vector<core::llm::Message>& history) noexcept {
    return generic_estimate(history, nullptr, {});
}

std::size_t ContextWindowTracker::estimate_for(
    const std::vector<core::llm::Message>& history,
    const std::shared_ptr<core::llm::LLMProvider>& provider,
    std::string_view model) noexcept {
    if (const auto* estimator = dynamic_cast<const core::llm::ContextTokenEstimator*>(provider.get())) {
        return estimator->estimate_context_tokens(history, model);
    }
    return generic_estimate(history, provider.get(), model);
}

std::size_t ContextWindowTracker::context_tokens(
    const std::vector<core::llm::Message>& history,
    const std::shared_ptr<core::llm::LLMProvider>& provider,
    std::string_view model,
    const ContextCalibration* calibration) noexcept {
    const std::size_t estimate = estimate_for(history, provider, model);
    if (!calibration || calibration->empty() || !provider) return estimate;
    try {
        return calibration->calibrated(provider->context_key(model), history, estimate)
            .value_or(estimate);
    } catch (...) {
        return estimate;
    }
}

int32_t ContextWindowTracker::resolve_max_context_tokens(
    const std::shared_ptr<core::llm::LLMProvider>& provider,
    std::string_view model) noexcept {
    int32_t max_context_tokens = 0;
    if (provider) {
        max_context_tokens = model.empty()
            ? provider->max_context_size()
            : provider->max_context_size_for(model);
    }
    if (max_context_tokens == 0 && !model.empty()) {
        max_context_tokens = core::llm::get_max_context_size(model);
    }
    if (max_context_tokens == 0 && provider) {
        const std::string last_model = provider->get_last_model();
        if (!last_model.empty() && last_model != model) {
            max_context_tokens = core::llm::get_max_context_size(last_model);
        }
    }
    return max_context_tokens;
}

ContextWindowSnapshot ContextWindowTracker::snapshot(
    const std::vector<core::llm::Message>& history,
    const std::shared_ptr<core::llm::LLMProvider>& provider,
    std::string_view model,
    const ContextCalibration* calibration) noexcept {
    const int32_t max_context_tokens =
        resolve_max_context_tokens(provider, model);
    const std::size_t estimated_context_tokens =
        context_tokens(history, provider, model, calibration);
    const int percent = provider ? std::clamp(provider->usable_context_percent(model), 1, 100) : 100;
    const auto usable_context_tokens = static_cast<int32_t>(
        static_cast<std::int64_t>(max_context_tokens) * percent / 100);

    int32_t remaining_pct = -1;
    if (usable_context_tokens > 0) {
        const double remaining = static_cast<double>(usable_context_tokens)
            - static_cast<double>(estimated_context_tokens);
        remaining_pct = remaining <= 0.0
            ? 0
            : static_cast<int32_t>(std::ceil(
                (remaining / static_cast<double>(usable_context_tokens)) * 100.0));
    }

    return ContextWindowSnapshot{
        .estimated_context_tokens = estimated_context_tokens,
        .max_context_tokens = max_context_tokens,
        .usable_context_tokens = usable_context_tokens,
        .remaining_pct = remaining_pct,
    };
}

int ContextWindowTracker::effective_compaction_threshold(
    const CompactionTriggerPolicy& policy,
    int32_t max_context_tokens) noexcept {
    if (policy.configured_token_threshold <= 0) {
        return policy.configured_token_threshold;
    }
    if (max_context_tokens <= 0) {
        return policy.configured_token_threshold;
    }

    const double ratio = std::clamp(policy.context_usage_ratio, 0.0, 1.0);
    const int ratio_threshold =
        static_cast<int>(std::floor(static_cast<double>(max_context_tokens) * ratio));
    if (policy.use_model_aware_default_threshold
        && policy.configured_token_threshold
            == CompactionTriggerPolicy::kDefaultFixedTokenThreshold) {
        return ratio_threshold;
    }
    return std::min(policy.configured_token_threshold, ratio_threshold);
}

CompactionDecision ContextWindowTracker::compaction_decision(
    const std::vector<core::llm::Message>& history,
    const std::shared_ptr<core::llm::LLMProvider>& provider,
    std::string_view model,
    const CompactionTriggerPolicy& policy,
    const ContextCalibration* calibration,
    std::size_t incoming_tokens) noexcept {
    const int32_t max_context_tokens =
        resolve_max_context_tokens(provider, model);
    const std::size_t estimated_context_tokens =
        context_tokens(history, provider, model, calibration);
    int effective_threshold =
        effective_compaction_threshold(policy, max_context_tokens);
    if (effective_threshold > 0 && provider) {
        if (const auto limit = provider->auto_compaction_limit(model); limit && *limit > 0) {
            effective_threshold = policy.is_default() ? *limit : std::min(effective_threshold, *limit);
        }
    }

    const auto threshold = static_cast<std::size_t>(std::max(effective_threshold, 0));
    const std::size_t counted = incoming_tokens < threshold
        ? estimated_context_tokens + incoming_tokens
        : estimated_context_tokens;
    return CompactionDecision{
        .should_compact = effective_threshold > 0 && counted >= threshold,
        .estimated_context_tokens = estimated_context_tokens,
        .effective_token_threshold = effective_threshold,
        .max_context_tokens = max_context_tokens,
    };
}

} // namespace core::context
