#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace core::llm::protocols {

// ─────────────────────────────────────────────────────────────────────────────
// UsageWindow — one subscription utilization window
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief A single subscription quota window reported by an OAuth/subscription API.
 *
 * Providers may expose one or more windows: Anthropic returns independent
 * 5-hour and 7-day limits, while Grok Build reports one weekly or monthly
 * coding-credit period through its billing endpoint.
 * Adding a new provider window requires no struct changes; its protocol simply
 * parses the provider's headers or usage endpoint into another entry.
 */
struct UsageWindow {
    std::string label;            ///< Window identifier shown in the status bar, e.g. "5h", "7d"
    float       utilization = 0.0f; ///< Consumed fraction: 0.0 = nothing used, 1.0+ = over limit
    int64_t     resets_at   = 0;    ///< Unix timestamp in seconds when this window resets (0 = unknown)
};

struct SupplementalCredits {
    bool available = false;
    bool unlimited = false;
    std::string balance = {};
};

/// Whether a request may draw on the account's SupplementalCredits once the
/// plan's own quota is spent. Only a wire that asks per request needs telling;
/// everywhere else the account setting decides.
enum class CreditSpending : bool { PlanOnly, AllowCredits };

/** Provider-neutral subscription details suitable for status presentation. */
struct SubscriptionUsage {
    std::string tier_label;
    std::optional<SupplementalCredits> supplemental_credits;
    std::string notice;
    std::string limit_reached_reason;

    [[nodiscard]] bool has_data() const noexcept {
        return !tier_label.empty()
            || supplemental_credits.has_value()
            || !notice.empty()
            || !limit_reached_reason.empty();
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// RateLimitInfo — populated from HTTP response headers
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief Rate limit information extracted from API response headers.
 *
 * All providers:
 *   - requests_limit/remaining : RPM limits (OpenAI, Grok, Kimi)
 *   - tokens_limit/remaining   : TPM limits (OpenAI, Grok, Kimi)
 *   - retry_after              : Seconds to wait on 429 errors
 *
 * Anthropic-specific (API key users):
 *   - anthropic-ratelimit-requests-* / tokens-*
 *
 * Anthropic-specific (OAuth/claude.ai subscription users only):
 *   - usage_windows            : 5-hour and 7-day utilization (0.0–1.0)
 *   - unified_status           : "allowed" or "rate_limited"
 *   - unified_representative_claim : which window is currently authoritative
 *   - unified_overage_status   : overage state ("allowed", "allowed_warning", "rejected")
 *   - unified_overage_reset    : unix timestamp when overage window resets
 *   - unified_overage_disabled_reason : provider-specific disable reason string
 *   - unified_fallback_available      : whether provider-side model fallback is available
 *
 * Gemini does not return rate-limit response headers.
 */
struct RateLimitInfo {
    // Request-based limits (RPM)
    int32_t requests_limit     = 0;     ///< Maximum requests per minute allowed
    int32_t requests_remaining = 0;     ///< Requests remaining in current window
    int64_t requests_reset     = 0;     ///< Unix timestamp when request limit resets

    // Token-based limits (TPM)
    int32_t tokens_limit       = 0;     ///< Maximum tokens per minute allowed
    int32_t tokens_remaining   = 0;     ///< Tokens remaining in current window
    int64_t tokens_reset       = 0;     ///< Unix timestamp when token limit resets

    // Retry handling
    int32_t retry_after        = 0;     ///< Seconds to wait before retry (from 429 errors)
    bool    is_rate_limited    = false; ///< True if this response is a 429 rate limit

    // Subscription window utilizations (zero or more, populated by on_response()).
    // Each entry is a named window reported by the provider.  The set is open-ended
    // so new windows can be parsed without changing this struct.
    std::vector<UsageWindow> usage_windows;
    std::string unified_status;               ///< "allowed" or "rate_limited"
    std::string unified_representative_claim; ///< Provider hint, e.g. "five_hour"
    std::string unified_overage_status;       ///< "allowed", "allowed_warning", "rejected"
    int64_t     unified_overage_reset = 0;    ///< Unix timestamp when overage resets
    std::string unified_overage_disabled_reason; ///< Overage disable reason from provider
    bool        unified_fallback_available = false; ///< Provider fallback availability flag

    /// Unix timestamp (seconds) when the current subscription/billing period
    /// ends or renews, as reported by the provider's API (0 = unknown).
    /// Only some providers expose this: Grok Build via its billing endpoint
    /// (currentPeriod.endTime) and Z.ai via its subscription endpoint.
    int64_t subscription_ends_at = 0;

    SubscriptionUsage subscription;

    /// Returns the highest utilization across all subscription windows, or 0 if none.
    [[nodiscard]] float max_window_utilization() const noexcept {
        float best = 0.0f;
        for (const auto& w : usage_windows) best = std::max(best, w.utilization);
        return best;
    }

    /// What is left of a subscription quota: the fraction of the tightest
    /// window, and when that window resets (unix seconds, 0 = unknown).
    struct QuotaStanding {
        float remaining = 1.0f;
        int64_t resets_at = 0;
    };

    /// The standing of the tightest subscription window; nullopt when the
    /// provider reports none. Per-minute request and token limits are rate
    /// limits, not quota: they refill within a minute and say nothing about
    /// what a subscription has left, so they do not count.
    [[nodiscard]] std::optional<QuotaStanding> quota_standing() const noexcept {
        std::optional<QuotaStanding> tightest;
        for (const auto& window : usage_windows) {
            const float remaining = std::clamp(1.0f - window.utilization, 0.0f, 1.0f);
            if (!tightest || remaining < tightest->remaining) {
                tightest = QuotaStanding{.remaining = remaining, .resets_at = window.resets_at};
            }
        }
        return tightest;
    }

    [[nodiscard]] bool has_data() const noexcept {
        return requests_limit > 0
            || tokens_limit > 0
            || retry_after > 0
            || !usage_windows.empty()
            || !unified_status.empty()
            || !unified_overage_status.empty()
            || unified_overage_reset > 0
            || !unified_overage_disabled_reason.empty()
            || unified_fallback_available
            || subscription_ends_at > 0
            || subscription.has_data();
    }

    /// Returns true if quota is below 10% remaining
    [[nodiscard]] bool is_quota_critical() const noexcept {
        if (requests_limit > 0 && requests_remaining < requests_limit * 0.1f) return true;
        if (tokens_limit > 0 && tokens_remaining < tokens_limit * 0.1f) return true;
        return false;
    }

    /// Returns true if quota is below 25% remaining
    [[nodiscard]] bool is_quota_low() const noexcept {
        if (requests_limit > 0 && requests_remaining < requests_limit * 0.25f) return true;
        if (tokens_limit > 0 && tokens_remaining < tokens_limit * 0.25f) return true;
        return false;
    }
};

/// The outcome of reading the account's quota without a model request.
enum class QuotaReading : std::uint8_t {
    Unavailable, ///< No usage endpoint for this protocol, host or credential.
    Read,        ///< `last_rate_limit()` now carries the reading.
    Failed,      ///< The endpoint exists but gave no reading.
};

} // namespace core::llm::protocols
