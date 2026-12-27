#pragma once

#include "../llm/LLMProvider.hpp"
#include "ContextCalibration.hpp"

#include <cstddef>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace core::context {

/// Where the counted context goes: the estimate shared out by the kind of
/// text each message carries, so the parts add up to the whole.
struct ContextComposition {
    std::size_t instructions = 0;  ///< system prompt and context records
    std::size_t tools = 0;         ///< declarations of the tools offered
    std::size_t prompts = 0;       ///< the user's messages
    std::size_t replies = 0;       ///< assistant text, reasoning, provider state
    std::size_t tool_calls = 0;    ///< tool call names and arguments
    std::size_t tool_results = 0;  ///< what the tools returned
};

struct ContextWindowSnapshot {
    std::size_t estimated_context_tokens = 0;
    int32_t     max_context_tokens = 0;
    /// The part of the window a prompt can fill: the window less the
    /// provider's headroom (LLMProvider::usable_context_percent).
    int32_t     usable_context_tokens = 0;
    /// Share of the usable window still free, ceiled; -1 when the window
    /// is unknown.
    int32_t     remaining_pct = -1;
    ContextComposition composition;
    /// Where auto-compaction starts, in tokens; 0 when it is off. Filled by
    /// the agent, which owns the policy.
    int32_t     auto_compact_tokens = 0;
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
    /// Characters of text one token of @p model holds, on average.
    [[nodiscard]] static double chars_per_token(std::string_view model) noexcept;

    /// Characters the declarations of @p tools take: names, descriptions and
    /// input schemas.
    [[nodiscard]] static std::size_t tool_chars(std::span<const core::llm::Tool> tools);

    [[nodiscard]] static std::size_t estimate_tokens(
        const std::vector<core::llm::Message>& history) noexcept;

    /// Tokens @p history would take in a request for @p model on
    /// @p provider: the provider's own estimator when it has one, else a
    /// generic estimate that skips opaque state the request would not carry.
    /// Uncalibrated, and without the tools the request offers.
    [[nodiscard]] static std::size_t estimate_for(
        const std::vector<core::llm::Message>& history,
        const std::shared_ptr<core::llm::LLMProvider>& provider,
        std::string_view model) noexcept;

    /// estimate_for plus @p tool_tokens, what the offered tools take,
    /// calibrated by what the same target reported.
    [[nodiscard]] static std::size_t context_tokens(
        const std::vector<core::llm::Message>& history,
        const std::shared_ptr<core::llm::LLMProvider>& provider,
        std::string_view model,
        const ContextCalibration* calibration,
        std::size_t tool_tokens = 0) noexcept;

    [[nodiscard]] static int32_t resolve_max_context_tokens(
        const std::shared_ptr<core::llm::LLMProvider>& provider,
        std::string_view model) noexcept;

    [[nodiscard]] static ContextWindowSnapshot snapshot(
        const std::vector<core::llm::Message>& history,
        const std::shared_ptr<core::llm::LLMProvider>& provider,
        std::string_view model,
        const ContextCalibration* calibration = nullptr,
        std::size_t tool_tokens = 0) noexcept;

    [[nodiscard]] static int effective_compaction_threshold(
        const CompactionTriggerPolicy& policy,
        int32_t max_context_tokens) noexcept;

    /// The token count at which @p policy compacts for @p model on
    /// @p provider, the provider's own limit included; 0 or less when off.
    [[nodiscard]] static int compaction_threshold(
        const CompactionTriggerPolicy& policy,
        const std::shared_ptr<core::llm::LLMProvider>& provider,
        std::string_view model,
        int32_t max_context_tokens) noexcept;

    /// @p total_tokens shared out over @p history by the kind of text,
    /// counting what a request for @p model on @p provider would carry (as
    /// estimate_for does) so the parts add up to the same context the gauge
    /// reports. Without a provider, every opaque state item weighs its
    /// payload, matching estimate_tokens.
    [[nodiscard]] static ContextComposition composition(
        const std::vector<core::llm::Message>& history,
        std::size_t total_tokens,
        const core::llm::LLMProvider* provider = nullptr,
        std::string_view model = {},
        std::size_t tool_tokens = 0) noexcept;

    /// Whether @p history is due for compaction. @p incoming_tokens is a
    /// prompt about to join it: it counts toward the threshold unless it alone
    /// reaches it, since summarizing the rest could not make room for it.
    [[nodiscard]] static CompactionDecision compaction_decision(
        const std::vector<core::llm::Message>& history,
        const std::shared_ptr<core::llm::LLMProvider>& provider,
        std::string_view model,
        const CompactionTriggerPolicy& policy,
        const ContextCalibration* calibration = nullptr,
        std::size_t incoming_tokens = 0,
        std::size_t tool_tokens = 0) noexcept;
};

} // namespace core::context
