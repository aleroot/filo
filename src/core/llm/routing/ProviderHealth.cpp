#include "ProviderHealth.hpp"

#include <algorithm>
#include <format>
#include <utility>

namespace core::llm::routing {

namespace {

[[nodiscard]] bool indicates_rate_limit(const protocols::RateLimitInfo& info) noexcept {
    return info.is_rate_limited || info.unified_status == "rate_limited";
}

[[nodiscard]] std::chrono::system_clock::time_point unix_to_time_point(
    int64_t unix_seconds) noexcept {
    return std::chrono::system_clock::time_point{
        std::chrono::seconds{unix_seconds}};
}

} // namespace

std::string format_wait_duration(std::chrono::seconds duration) {
    const auto total = duration.count();
    if (total <= 0) return "0s";
    const auto hours   = total / 3600;
    const auto minutes = (total % 3600) / 60;
    const auto seconds = total % 60;
    if (hours > 0) return std::format("{}h {:02}m", hours, minutes);
    if (minutes > 0) return std::format("{}m {:02}s", minutes, seconds);
    return std::format("{}s", seconds);
}

std::optional<std::chrono::system_clock::time_point> rate_limit_cooldown_deadline(
    const protocols::RateLimitInfo& info,
    std::chrono::system_clock::time_point now) {
    if (!indicates_rate_limit(info)) return std::nullopt;

    std::optional<std::chrono::system_clock::time_point> deadline;

    const auto consider = [&](std::chrono::system_clock::time_point candidate) {
        if (candidate <= now) return; // stale timestamp — ignore
        deadline = deadline.has_value() ? std::max(*deadline, candidate) : candidate;
    };

    if (info.retry_after > 0) {
        consider(now + std::chrono::seconds{info.retry_after});
    }
    if (info.requests_reset > 0) {
        consider(unix_to_time_point(info.requests_reset));
    }
    if (info.tokens_reset > 0) {
        consider(unix_to_time_point(info.tokens_reset));
    }
    for (const auto& window : info.usage_windows) {
        // Only saturated windows block usage; a 0.4-utilized 7d window must
        // not extend a cooldown triggered by the 5h window.
        if (window.utilization >= 1.0f && window.resets_at > 0) {
            consider(unix_to_time_point(window.resets_at));
        }
    }

    if (!deadline.has_value()) {
        deadline = now + ProviderHealthRegistry::kFallbackRateLimitCooldown;
    }
    return std::min(*deadline,
                    now + ProviderHealthRegistry::kMaxRateLimitCooldown);
}

ProviderHealthSnapshot& ProviderHealthRegistry::entry_locked(
    const std::string& provider) {
    auto [it, inserted] = entries_.try_emplace(provider);
    if (inserted) {
        it->second = ProviderHealthSnapshot{};
    }
    return it->second;
}

void ProviderHealthRegistry::observe_rate_limit(
    std::string_view provider,
    const protocols::RateLimitInfo& info,
    Clock::time_point now) {
    std::lock_guard lock(mutex_);
    auto& snap = entry_locked(std::string{provider});
    if (!info.usage_windows.empty()) snap.quota_windows = info.usage_windows;

    const auto deadline = rate_limit_cooldown_deadline(info, now);
    if (deadline.has_value()) {
        // Rate-limit cooldowns are authoritative; never shorten an existing
        // one from an older response, and keep breaker failure counts intact.
        if (snap.kind != CooldownKind::RateLimit || *deadline > snap.cooldown_until) {
            snap.kind = CooldownKind::RateLimit;
            snap.cooldown_until = *deadline;
            if (info.retry_after > 0) {
                snap.reason = std::format("rate limited (retry after {}s)",
                                          info.retry_after);
            } else if (!info.usage_windows.empty()) {
                snap.reason = "rate limited (quota window reset)";
            } else {
                snap.reason = "rate limited";
            }
        }
        return;
    }

    // A non-limited report clears a rate-limit cooldown but not breaker state.
    if (snap.kind == CooldownKind::RateLimit) {
        snap.kind = CooldownKind::None;
        snap.cooldown_until = {};
        snap.reason.clear();
    }
}

void ProviderHealthRegistry::observe_failure(std::string_view provider,
                                             Clock::time_point now) {
    std::lock_guard lock(mutex_);
    auto& snap = entry_locked(std::string{provider});

    ++snap.consecutive_failures;
    if (snap.consecutive_failures < kBreakerFailureThreshold) return;
    if (snap.kind == CooldownKind::RateLimit) return; // rate limit owns the cooldown

    const auto escalation = static_cast<unsigned long>(
        snap.consecutive_failures - kBreakerFailureThreshold);
    auto cooldown = kBreakerBaseCooldown * (1u << std::min<unsigned long>(escalation, 5u));
    cooldown = std::min(cooldown, kBreakerMaxCooldown);

    snap.kind = CooldownKind::Breaker;
    snap.cooldown_until = now + cooldown;
    snap.reason = std::format("{} consecutive failures",
                              snap.consecutive_failures);
}

void ProviderHealthRegistry::observe_success(std::string_view provider,
                                             const protocols::RateLimitInfo& info) {
    std::lock_guard lock(mutex_);
    auto& snap = entry_locked(std::string{provider});
    auto windows = info.usage_windows.empty() ? std::move(snap.quota_windows) : info.usage_windows;
    snap = ProviderHealthSnapshot{};
    snap.quota_windows = std::move(windows);
}

ProviderHealthSnapshot ProviderHealthRegistry::snapshot(
    std::string_view provider) const {
    std::lock_guard lock(mutex_);
    const auto it = entries_.find(std::string{provider});
    return it != entries_.end() ? it->second : ProviderHealthSnapshot{};
}

std::optional<ProviderHealthRegistry::Clock::time_point>
ProviderHealthRegistry::soonest_rate_limit_reset(
    Clock::time_point now,
    std::string* provider_out) const {
    std::lock_guard lock(mutex_);

    std::optional<Clock::time_point> soonest;
    std::string soonest_provider;
    for (const auto& [name, snap] : entries_) {
        if (snap.kind != CooldownKind::RateLimit) continue;
        if (snap.cooldown_until <= now) continue; // already expired
        if (!soonest.has_value() || snap.cooldown_until < *soonest) {
            soonest = snap.cooldown_until;
            soonest_provider = name;
        }
    }

    if (soonest.has_value() && provider_out != nullptr) {
        *provider_out = soonest_provider;
    }
    return soonest;
}

void ProviderHealthRegistry::reset() {
    std::lock_guard lock(mutex_);
    entries_.clear();
}

namespace {

std::mutex quota_deadline_mutex;
std::optional<std::chrono::system_clock::time_point> quota_deadline;

} // namespace

void set_quota_spend_deadline(std::optional<std::chrono::system_clock::time_point> deadline) {
    std::lock_guard lock(quota_deadline_mutex);
    quota_deadline = deadline;
}

std::optional<std::chrono::system_clock::time_point> quota_spend_deadline() {
    std::lock_guard lock(quota_deadline_mutex);
    return quota_deadline;
}

void order_by_remaining_quota(std::vector<RouteDecision>& chain,
                              const ProviderHealthRegistry& health,
                              std::chrono::system_clock::time_point now) {
    const auto horizon = quota_spend_deadline().value_or(now + kDefaultQuotaHorizon);
    // 0: expiring before the horizon, 1: known, 2: unknown; then most left.
    struct Rank {
        int group = 2;
        float remaining = 0.0f;
    };
    const auto rank_of = [&](const RouteDecision& decision) {
        // Windows that already reset are full again until the provider says
        // otherwise; the tightest one left binds.
        const auto quota = health.snapshot(decision.provider).quota_at(now);
        if (!quota) return Rank{};
        if (quota->resets_at > 0 && unix_to_time_point(quota->resets_at) <= horizon && quota->remaining > 0.0f) {
            return Rank{.group = 0, .remaining = quota->remaining};
        }
        return Rank{.group = 1, .remaining = quota->remaining};
    };
    const auto before = [](const Rank& a, const Rank& b) {
        return a.group != b.group ? a.group < b.group : a.remaining > b.remaining;
    };

    for (std::size_t begin = 0; begin < chain.size();) {
        if (chain[begin].strategy != Strategy::Fallback) {
            ++begin;
            continue;
        }
        auto end = begin + 1;
        while (end < chain.size() && chain[end].strategy == Strategy::Fallback
               && chain[end].rule == chain[begin].rule) {
            ++end;
        }
        std::vector<std::pair<Rank, RouteDecision>> run;
        run.reserve(end - begin);
        for (auto i = begin; i < end; ++i) run.emplace_back(rank_of(chain[i]), std::move(chain[i]));
        std::ranges::stable_sort(run, [&](const auto& a, const auto& b) { return before(a.first, b.first); });
        for (auto i = begin; i < end; ++i) chain[i] = std::move(run[i - begin].second);
        begin = end;
    }
}

} // namespace core::llm::routing
