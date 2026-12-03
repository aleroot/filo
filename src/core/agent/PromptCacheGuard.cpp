#include "PromptCacheGuard.hpp"

#include "../config/ConfigManager.hpp"

#include <algorithm>

namespace core::agent {

PromptCacheGuardSettings prompt_cache_guard_settings(
    const core::config::AppConfig& config) {
    PromptCacheGuardSettings settings;
    if (config.prompt_cache_guard_tokens.has_value()) {
        settings.min_context_tokens = *config.prompt_cache_guard_tokens;
    }
    if (config.prompt_cache_notice_seconds.has_value()) {
        settings.notice_lead = std::chrono::seconds{*config.prompt_cache_notice_seconds};
    }
    if (config.prompt_cache_keep_warm == kPromptCacheKeepWarmAuto) {
        settings.keep_warm = PromptCacheKeepWarm::Auto;
    } else if (config.prompt_cache_keep_warm == kPromptCacheKeepWarmCompact) {
        settings.keep_warm = PromptCacheKeepWarm::Compact;
    }
    return settings;
}

PromptCacheAssessment PromptCacheGuard::assess(
    const PromptCacheState& state,
    std::chrono::system_clock::time_point now) noexcept {
    PromptCacheAssessment assessment{
        .context_tokens = state.context_tokens,
        .conversation_turns = state.conversation_turns,
        .profile = state.profile,
    };
    if (!state.profile.remote() || !state.last_exchange_at.has_value()) {
        return assessment;
    }
    // A clock that stepped backwards reads as "just used", never as expired.
    assessment.idle = std::max(
        std::chrono::seconds::zero(),
        std::chrono::duration_cast<std::chrono::seconds>(now - *state.last_exchange_at));
    if (assessment.idle >= state.profile.ttl) {
        assessment.warmth = PromptCacheWarmth::Expired;
    } else {
        assessment.warmth = PromptCacheWarmth::Warm;
        assessment.remaining = state.profile.ttl - assessment.idle;
    }
    return assessment;
}

bool PromptCacheGuard::should_confirm_send(
    const PromptCacheAssessment& assessment) const noexcept {
    return assessment.expired() && is_heavy(assessment.context_tokens);
}

std::optional<std::chrono::system_clock::time_point> PromptCacheGuard::before_expiry(
    const PromptCacheState& state, std::chrono::seconds lead) const noexcept {
    if (!state.profile.remote()
        || !state.last_exchange_at.has_value()
        || !is_heavy(state.context_tokens)
        || lead <= std::chrono::seconds::zero()
        || lead >= state.profile.ttl) {
        return std::nullopt;
    }
    return *state.last_exchange_at + state.profile.ttl - lead;
}

std::optional<PromptCacheDeadlines> PromptCacheGuard::deadlines(
    const PromptCacheState& state) const noexcept {
    const auto notice = before_expiry(state, settings_.notice_lead_for(state.profile.ttl));
    if (!notice.has_value()) {
        return std::nullopt;
    }
    return PromptCacheDeadlines{
        .notice = *notice,
        .expiry = *state.last_exchange_at + state.profile.ttl,
    };
}

std::optional<std::chrono::system_clock::time_point> PromptCacheGuard::in_turn_renewal_at(
    const PromptCacheState& state) const noexcept {
    if (in_turn_renewal_budget(state.profile) <= 0) {
        return std::nullopt;
    }
    return before_expiry(state, automatic_notice_lead(state.profile.ttl));
}

SwitchCacheEstimate estimate_switch(
    const PromptCacheAssessment& current,
    const std::optional<PromptCacheVisit>& target,
    std::int64_t context_tokens,
    std::chrono::system_clock::time_point now) noexcept {
    const auto context = std::max<std::int64_t>(0, context_tokens);
    if (target.has_value() && target->ttl.count() > 0 && now >= target->last_used) {
        const auto idle = std::chrono::duration_cast<std::chrono::seconds>(now - target->last_used);
        if (idle < target->ttl) {
            return {.cost = SwitchCacheCost::Warm,
                    .resend_tokens = std::max<std::int64_t>(0, context - target->cached_tokens),
                    .remaining = target->ttl - idle};
        }
    }
    return {.cost = current.warmth == PromptCacheWarmth::Warm ? SwitchCacheCost::Rewrite
                                                              : SwitchCacheCost::Free,
            .resend_tokens = context};
}

} // namespace core::agent
