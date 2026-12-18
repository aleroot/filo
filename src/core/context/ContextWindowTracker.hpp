#pragma once

#include "../llm/LLMProvider.hpp"
#include "ContextCalibration.hpp"

#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>

namespace core::context {

struct ContextWindowSnapshot {
    std::size_t estimated_context_tokens = 0;
    int32_t     max_context_tokens = 0;
    /// The part of the window a prompt can fill: the window less the
    /// provider's headroom (LLMProvider::usable_context_percent).
    int32_t     usable_context_tokens = 0;
    /// Share of the usable window still free, ceiled; -1 when the window
    /// is unknown.
    int32_t     remaining_pct = -1;
};

struct CompactionTriggerPolicy {
    static constexpr int kDefaultFixedTokenThreshold = 25'000;
    static constexpr double kDefaultContextUsageRatio = 0.75;

    int configured_token_threshold = kDefaultFixedTokenThreshold;
    double context_usage_ratio = kDefaultContextUsageRatio;
    bool use_model_aware_default_threshold = true;
    /// No share was configured: a provider's own limit for the model
    /// (LLMProvider::auto_compaction_limit) replaces the default share
    /// instead of only capping it.
    bool default_share = true;

    /// Nothing was configured: the model-aware default share applies.
    [[nodiscard]] constexpr bool is_default() const noexcept {
        return default_share && use_model_aware_default_threshold
            && configured_token_threshold == kDefaultFixedTokenThreshold;
    }

    /// The policy an `auto_compact_threshold` setting describes: @p percent
    /// (1-100) is a share of the model's window, else @p tokens is a fixed
    /// count (capped by the default share) unless it was never set
    /// explicitly, which selects the model-aware default. 0 tokens disables.
    [[nodiscard]] static constexpr CompactionTriggerPolicy from_setting(
        int tokens, bool explicit_tokens, int percent) noexcept {
        if (percent > 0) {
            return {
                .configured_token_threshold = kDefaultFixedTokenThreshold,
                .context_usage_ratio = static_cast<double>(percent) / 100.0,
                .use_model_aware_default_threshold = true,
                .default_share = false,
            };
        }
        return {
            .configured_token_threshold = tokens,
            .use_model_aware_default_threshold = !explicit_tokens,
        };
    }
};

struct CompactionDecision {
    bool        should_compact = false;
    std::size_t estimated_context_tokens = 0;
    int         effective_token_threshold = 0;
    int32_t     max_context_tokens = 0;
};

class ContextWindowTracker {
public:
    [[nodiscard]] static std::size_t estimate_tokens(
        const std::vector<core::llm::Message>& history) noexcept;

    /// Tokens @p history would take in a request for @p model on
    /// @p provider: the provider's own estimator when it has one, else a
    /// generic estimate that skips opaque state the request would not carry.
    /// Uncalibrated.
    [[nodiscard]] static std::size_t estimate_for(
        const std::vector<core::llm::Message>& history,
        const std::shared_ptr<core::llm::LLMProvider>& provider,
        std::string_view model) noexcept;

    /// estimate_for, calibrated by what the same target reported
    /// when @p calibration covers the history.
    [[nodiscard]] static std::size_t context_tokens(
        const std::vector<core::llm::Message>& history,
        const std::shared_ptr<core::llm::LLMProvider>& provider,
        std::string_view model,
        const ContextCalibration* calibration) noexcept;

    [[nodiscard]] static int32_t resolve_max_context_tokens(
        const std::shared_ptr<core::llm::LLMProvider>& provider,
        std::string_view model) noexcept;

    [[nodiscard]] static ContextWindowSnapshot snapshot(
        const std::vector<core::llm::Message>& history,
        const std::shared_ptr<core::llm::LLMProvider>& provider,
        std::string_view model,
        const ContextCalibration* calibration = nullptr) noexcept;

    [[nodiscard]] static int effective_compaction_threshold(
        const CompactionTriggerPolicy& policy,
        int32_t max_context_tokens) noexcept;

    /// Whether @p history is due for compaction. @p incoming_tokens is a
    /// prompt about to join it: it counts toward the threshold unless it alone
    /// reaches it, since summarizing the rest could not make room for it.
    [[nodiscard]] static CompactionDecision compaction_decision(
        const std::vector<core::llm::Message>& history,
        const std::shared_ptr<core::llm::LLMProvider>& provider,
        std::string_view model,
        const CompactionTriggerPolicy& policy,
        const ContextCalibration* calibration = nullptr,
        std::size_t incoming_tokens = 0) noexcept;
};

} // namespace core::context
