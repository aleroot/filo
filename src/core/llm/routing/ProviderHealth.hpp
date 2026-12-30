#pragma once

#include "../protocols/RateLimitInfo.hpp"
#include "PolicyConfig.hpp"

#include <chrono>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace core::llm::routing {

// ─────────────────────────────────────────────────────────────────────────────
// Provider health — cross-request memory of provider availability.
//
// Rate-limit knowledge used to evaporate after each request: a provider that
// answered 429 with "retry in one hour" was re-selected seconds later by the
// next request.  The registry keeps a small per-provider state machine fed by
// structured RateLimitInfo (parsed from real response headers — no terminal
// scraping) plus a lightweight circuit breaker for generic failures.
//
// All mutating methods take an explicit `now` so behaviour is deterministic
// under test.  Thread-safe: providers stream on worker threads while the
// render thread reads snapshots.
// ─────────────────────────────────────────────────────────────────────────────

enum class CooldownKind {
    None,       ///< Provider considered available.
    RateLimit,  ///< Provider reported a rate limit; usable again at `cooldown_until`.
    Breaker,    ///< Consecutive generic failures tripped the circuit breaker.
};

struct ProviderHealthSnapshot {
    CooldownKind kind = CooldownKind::None;
    std::chrono::system_clock::time_point cooldown_until{};
    std::string reason;
    int consecutive_failures = 0;
    /// The subscription windows the provider last reported; empty when it
    /// never reported any. A response without windows keeps the last ones.
    std::vector<protocols::UsageWindow> quota_windows;

    /// What is left of the quota at @p now, as RateLimitInfo::quota_standing
    /// reads it, except that a window whose reset has passed counts as full:
    /// the tightest window that has not reset binds. Nullopt when unknown.
    [[nodiscard]] std::optional<protocols::RateLimitInfo::QuotaStanding> quota_at(
        std::chrono::system_clock::time_point now) const {
        protocols::RateLimitInfo info;
        info.usage_windows = quota_windows;
        const auto unix_now = std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch()).count();
        for (auto& window : info.usage_windows) {
            if (window.resets_at > 0 && window.resets_at <= unix_now) {
                window.utilization = 0.0f;
                window.resets_at = 0;
            }
        }
        return info.quota_standing();
    }

    [[nodiscard]] bool available(
        std::chrono::system_clock::time_point now) const noexcept {
        return kind == CooldownKind::None || now >= cooldown_until;
    }

    [[nodiscard]] std::chrono::seconds cooldown_remaining(
        std::chrono::system_clock::time_point now) const noexcept {
        if (kind == CooldownKind::None) return std::chrono::seconds{0};
        const auto remaining = cooldown_until - now;
        if (remaining <= std::chrono::system_clock::duration{0}) {
            return std::chrono::seconds{0};
        }
        return std::chrono::duration_cast<std::chrono::seconds>(remaining);
    }
};

/**
 * @brief Computes when a provider becomes usable again after a rate-limit
 *        response, from structured header data.
 *
 * A response counts as limited when `is_rate_limited` is set or the unified
 * status is "rate_limited".  Candidate deadlines are combined conservatively
 * (the latest wins): `retry_after` seconds, RPM/TPM reset timestamps, and any
 * subscription window whose utilization reached 1.0.  When the provider is
 * limited but reports no usable timestamp, a short fallback cooldown is used
 * so routing still backs off instead of hammering.
 *
 * @return The cooldown deadline, or nullopt when the info does not indicate a
 *         rate limit.  Always clamped to at most 24 h from `now`.
 */
[[nodiscard]] std::optional<std::chrono::system_clock::time_point>
rate_limit_cooldown_deadline(const protocols::RateLimitInfo& info,
                             std::chrono::system_clock::time_point now);

/// "1h 05m" / "12m 30s" / "45s": compact human durations for cooldown and
/// countdown notices.
[[nodiscard]] std::string format_wait_duration(std::chrono::seconds duration);

class ProviderHealthRegistry {
public:
    using Clock = std::chrono::system_clock;

    // Circuit breaker: after this many consecutive retryable failures a
    // provider enters an escalating cooldown so chains stop burning attempts.
    static constexpr int kBreakerFailureThreshold = 3;
    static constexpr std::chrono::seconds kBreakerBaseCooldown{30};
    static constexpr std::chrono::seconds kBreakerMaxCooldown{600};

    // Used when a limited response carries no usable reset timestamp, and as
    // the upper bound for any rate-limit cooldown (a week-long 7d window is
    // real, but waiting on it is the wait-policy's decision, not the
    // registry's; routing simply treats the provider as unavailable).
    static constexpr std::chrono::seconds kFallbackRateLimitCooldown{60};
    static constexpr std::chrono::hours kMaxRateLimitCooldown{24};

    /**
     * @brief Records the latest rate-limit state for a provider.
     *
     * Limited info puts the provider into a RateLimit cooldown until the
     * computed deadline.  Non-limited info clears any active RateLimit
     * cooldown (the provider answered normally) but deliberately leaves
     * breaker state untouched — only a successful request does that.
     */
    void observe_rate_limit(std::string_view provider,
                            const protocols::RateLimitInfo& info,
                            Clock::time_point now);

    /// Records one retryable generic failure (circuit breaker accounting).
    void observe_failure(std::string_view provider, Clock::time_point now);

    /// Records a successful request: clears cooldowns and failure counts,
    /// and remembers the quota fraction its headers report.
    void observe_success(std::string_view provider, const protocols::RateLimitInfo& info);

    [[nodiscard]] ProviderHealthSnapshot snapshot(std::string_view provider) const;

    /**
     * @brief Soonest future RateLimit cooldown expiry across providers.
     *
     * This powers the wait-for-reset policy: "every candidate is limited, but
     * one of them comes back at 15:02".  Breaker cooldowns are excluded — a
     * failing provider is not something to wait for.
     *
     * @param now          Current time; expired cooldowns are ignored.
     * @param provider_out When non-null, receives the provider name.
     */
    [[nodiscard]] std::optional<Clock::time_point> soonest_rate_limit_reset(
        Clock::time_point now,
        std::string* provider_out = nullptr) const;

    /// Clears all state (test helper).
    void reset();

private:
    [[nodiscard]] ProviderHealthSnapshot& entry_locked(const std::string& provider);

    mutable std::mutex mutex_;
    std::unordered_map<std::string, ProviderHealthSnapshot> entries_;
};

/// How far ahead a quota reset makes a leftover "expiring" when no spend
/// deadline is set.
inline constexpr std::chrono::hours kDefaultQuotaHorizon{5};

/// The time unattended work spends quota until (work mode's end time), or
/// nullopt. Process-wide: every router reads it. While it is set, routers
/// order by quota and wait for resets that come before it.
void set_quota_spend_deadline(std::optional<std::chrono::system_clock::time_point> deadline);
[[nodiscard]] std::optional<std::chrono::system_clock::time_point> quota_spend_deadline();

/// Reorders a fallback chain by subscription quota (router.prefer_remaining_quota,
/// or a spend deadline): first the providers whose leftover expires before
/// the horizon (their tightest window resets by then, so what is not spent
/// is lost), then the ones with the most left. A provider that never
/// reported quota (an API key, a local model) goes after every one that did.
/// The router's own choices stand: an entry picked by a strategy other than
/// fallback never moves, and entries move only among a contiguous run of
/// fallback entries of the same rule, so policy defaults stay last. Stable,
/// so policy order breaks ties. The horizon is the spend deadline, else
/// @p now + kDefaultQuotaHorizon.
void order_by_remaining_quota(std::vector<RouteDecision>& chain,
                              const ProviderHealthRegistry& health,
                              std::chrono::system_clock::time_point now);

} // namespace core::llm::routing
