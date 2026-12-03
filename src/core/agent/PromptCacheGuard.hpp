#pragma once

#include "../llm/PromptCacheProfile.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string_view>

namespace core::config {
struct AppConfig;
}

namespace core::agent {

/// What happens when an idle heavy cache is about to expire.
enum class PromptCacheKeepWarm : std::uint8_t {
    /// Ask: keep warm, compact now, or let it expire.
    Ask,
    /// Renew it without asking while a return is likely enough to pay for it
    /// (PromptCacheGuard::keep_warm_budget), then ask as usual.
    Auto,
    /// Write a compaction summary from the warm cache without asking, and use
    /// it only if the next prompt comes after the cache has expired; ask as
    /// usual where that is impossible or fails.
    Compact,
};

/// The `prompt_cache_keep_warm` spellings.
inline constexpr std::string_view kPromptCacheKeepWarmAsk = "ask";
inline constexpr std::string_view kPromptCacheKeepWarmAuto = "auto";
inline constexpr std::string_view kPromptCacheKeepWarmCompact = "compact";

/// The setting's spelling of @p mode.
[[nodiscard]] constexpr std::string_view prompt_cache_keep_warm_token(
    PromptCacheKeepWarm mode) noexcept {
    switch (mode) {
    case PromptCacheKeepWarm::Ask: return kPromptCacheKeepWarmAsk;
    case PromptCacheKeepWarm::Auto: return kPromptCacheKeepWarmAuto;
    case PromptCacheKeepWarm::Compact: return kPromptCacheKeepWarmCompact;
    }
    return kPromptCacheKeepWarmAsk;
}

/// The shortest automatic notice lead: a minute is about what a user needs to
/// read the notice and answer it before the cache is gone.
inline constexpr std::chrono::seconds kMinAutomaticNoticeLead{std::chrono::minutes{1}};

/// How long before a cache living @p ttl expires Filo acts on its own: a
/// tenth of the lifetime and at least kMinAutomaticNoticeLead. That keeps the
/// minute a 5-minute cache always had, and gives a 1-hour cache 54 minutes,
/// where Claude Code compacts idle conversations (90% of the lifetime).
[[nodiscard]] constexpr std::chrono::seconds automatic_notice_lead(
    std::chrono::seconds ttl) noexcept {
    return std::max(kMinAutomaticNoticeLead, ttl / 10);
}

/// User-tunable thresholds for cold-cache protection. Pure data: the policy
/// below never reads configuration or clocks on its own.
struct PromptCacheGuardSettings {
    /// Context size from which a cold cache is worth a question. Zero turns
    /// every cold-cache prompt off.
    std::int64_t min_context_tokens = 100'000;
    /// How long before expiry an idle heavy session is offered to keep its
    /// cache warm or compact. Zero turns the expiry notice off; unset scales
    /// it with the cache lifetime (notice_lead_for).
    std::optional<std::chrono::seconds> notice_lead;
    /// Applies at the notice instant, so a zero notice_lead turns it off too.
    PromptCacheKeepWarm keep_warm = PromptCacheKeepWarm::Ask;

    [[nodiscard]] constexpr bool enabled() const noexcept {
        return min_context_tokens > 0;
    }

    /// The lead before a cache living @p ttl expires: the configured one, or
    /// else automatic_notice_lead.
    [[nodiscard]] constexpr std::chrono::seconds notice_lead_for(
        std::chrono::seconds ttl) const noexcept {
        if (notice_lead.has_value()) return *notice_lead;
        return automatic_notice_lead(ttl);
    }
};

/// The configured thresholds: `prompt_cache_guard_tokens`,
/// `prompt_cache_notice_seconds` and `prompt_cache_keep_warm`, each falling
/// back to the default above.
[[nodiscard]] PromptCacheGuardSettings prompt_cache_guard_settings(
    const core::config::AppConfig& config);

/// What a session's prompt cache looks like, as the agent knows it.
struct PromptCacheState {
    /// When the conversation last touched the provider's cache: the start of
    /// the latest successful model request. Unset before the first exchange
    /// and after a history rewrite (compaction, clear) made it irrelevant.
    std::optional<std::chrono::system_clock::time_point> last_exchange_at;
    /// Tokens the next request re-reads.
    std::int64_t context_tokens = 0;
    /// User prompts in the conversation the cache holds.
    int conversation_turns = 0;
    core::llm::PromptCacheProfile profile;
};

enum class PromptCacheWarmth {
    /// No billed remote cache, or no exchange yet: nothing can go cold.
    Untracked,
    Warm,
    Expired,
};

struct PromptCacheAssessment {
    PromptCacheWarmth warmth = PromptCacheWarmth::Untracked;
    std::chrono::seconds idle{0};
    /// Time left before expiry; zero once expired.
    std::chrono::seconds remaining{0};
    std::int64_t context_tokens = 0;
    int conversation_turns = 0;
    core::llm::PromptCacheProfile profile;

    [[nodiscard]] constexpr bool expired() const noexcept {
        return warmth == PromptCacheWarmth::Expired;
    }
};

/// When an idle session needs attention. Both instants are absolute so a
/// scheduler can sleep until them without polling.
struct PromptCacheDeadlines {
    std::chrono::system_clock::time_point notice;
    std::chrono::system_clock::time_point expiry;
};

/// The last time this conversation used one provider and model's cache.
struct PromptCacheVisit {
    std::chrono::system_clock::time_point last_used;
    std::chrono::seconds ttl{0};
    /// What that cache holds of the conversation: the prompt then read.
    std::int64_t cached_tokens = 0;
};

/// What moving the conversation to another model does to its prompt cache.
enum class SwitchCacheCost : std::uint8_t {
    /// The target still holds a warm cache of this conversation: only what
    /// was said since it last served is sent uncached.
    Warm,
    /// The current cache has expired (or there is none): the next request
    /// pays for the whole context wherever it goes.
    Free,
    /// The current cache is warm and the target holds none: switching gives
    /// up cheap reads and sends the whole context to the target uncached.
    Rewrite,
};

struct SwitchCacheEstimate {
    SwitchCacheCost cost = SwitchCacheCost::Free;
    /// Tokens the first request on the target sends uncached.
    std::int64_t resend_tokens = 0;
    /// Time the target's warm cache has left (Warm only).
    std::chrono::seconds remaining{0};
};

/// Compares switching to a target model against staying, from the current
/// cache's @p current assessment, the target's last @p target visit, and the
/// conversation's @p context_tokens. Moving right after a compaction or once
/// the current cache expired costs nothing extra; returning to a model whose
/// cache is still warm costs only what it missed.
[[nodiscard]] SwitchCacheEstimate estimate_switch(
    const PromptCacheAssessment& current,
    const std::optional<PromptCacheVisit>& target,
    std::int64_t context_tokens,
    std::chrono::system_clock::time_point now) noexcept;

/// Decides, from a state snapshot and a clock reading, whether a session's
/// prompt cache is warm, and when it needs the user. Stateless and free of
/// I/O so every front end shares one rule and tests drive it with any clock.
class PromptCacheGuard {
public:
    explicit constexpr PromptCacheGuard(PromptCacheGuardSettings settings) noexcept
        : settings_(settings) {}

    [[nodiscard]] constexpr const PromptCacheGuardSettings& settings() const noexcept {
        return settings_;
    }

    [[nodiscard]] static PromptCacheAssessment assess(
        const PromptCacheState& state,
        std::chrono::system_clock::time_point now) noexcept;

    /// True when a prompt about to be sent would re-write a heavy cache that
    /// has expired.
    [[nodiscard]] bool should_confirm_send(
        const PromptCacheAssessment& assessment) const noexcept;

    /// The notice and expiry instants for an idle heavy session, or nullopt
    /// when the notice is off, the session is light or untracked, or the
    /// lead does not fit inside the cache lifetime.
    [[nodiscard]] std::optional<PromptCacheDeadlines> deadlines(
        const PromptCacheState& state) const noexcept;

    /// Keeping a cache warm means re-sending the last request; it is offered
    /// only where that renews the lifetime without side effects.
    [[nodiscard]] static constexpr bool can_keep_warm(
        const core::llm::PromptCacheProfile& profile) noexcept {
        return profile.remote() && profile.replay_renews;
    }

    /// How many replays in a row keep a cache warm for less than the cold
    /// write they avoid. A cold prompt pays a write instead of a read, so the
    /// saving is (write - read) and each replay costs one read: 11 replays on
    /// a 5-minute Anthropic cache (1.25x vs 0.1x), 19 on a 1-hour one. Zero
    /// where keeping warm is impossible or the prices are unknown.
    [[nodiscard]] static constexpr int break_even_replays(
        const core::llm::PromptCacheProfile& profile) noexcept {
        const int read = profile.read_cost_percent;
        const int write = profile.write_cost_percent;
        if (!can_keep_warm(profile) || read == 0 || write <= read) return 0;
        return (write - read) / read;
    }

    /// How many replays in a row are worth sending for a conversation of
    /// @p conversation_turns user prompts. Break-even only bounds the loss if
    /// the user never returns; a replay pays off when the user returns within
    /// the lifetime it buys, and that grows less likely with every one. On
    /// Filo's own recorded sessions (715 idle spells, 2026-11/12) the chance
    /// of returning in each further 4-minute window fell below the 5-minute
    /// break-even (~4%) after 2 windows up to 6 prompts deep, after 3 up to
    /// 10, and stayed above it longer only in deeper conversations; per hour,
    /// shallow conversations (up to 3 prompts) never cleared the 1-hour
    /// break-even (~2.6%), deeper ones cleared it once, the deepest twice.
    [[nodiscard]] static constexpr int keep_warm_budget(
        const core::llm::PromptCacheProfile& profile, int conversation_turns) noexcept {
        const bool hourly = profile.ttl >= std::chrono::hours{1};
        int worth = 0;
        if (conversation_turns <= 3) worth = hourly ? 0 : 2;
        else if (conversation_turns <= 6) worth = hourly ? 1 : 2;
        else if (conversation_turns <= 10) worth = hourly ? 1 : 3;
        else worth = hourly ? 2 : 5;
        return std::min(worth, break_even_replays(profile));
    }

    /// When a turn waiting between two of its own requests — tools running,
    /// a subagent working, a permission or question dialog open — should
    /// renew the cache its next request will read, or nullopt where that
    /// cannot or need not happen (no replayable cache, a light session, the
    /// guard off). Unlike the idle notice this asks nobody and ignores
    /// `prompt_cache_keep_warm`: that setting weighs whether the user will
    /// come back, while a turn resumes on its own. The lead is
    /// automatic_notice_lead, not `prompt_cache_notice_seconds`, which only
    /// times the question.
    [[nodiscard]] std::optional<std::chrono::system_clock::time_point> in_turn_renewal_at(
        const PromptCacheState& state) const noexcept;

    /// How many renewals one wait may spend: the break-even count, so a turn
    /// that is abandoned while waiting (a dialog nobody answers) never costs
    /// more than the cold write the renewals were protecting against.
    [[nodiscard]] static constexpr int in_turn_renewal_budget(
        const core::llm::PromptCacheProfile& profile) noexcept {
        return break_even_replays(profile);
    }

    /// True when the cache should be renewed without asking, @p replays
    /// automatic renewals having already run since the user last sent.
    [[nodiscard]] constexpr bool should_keep_warm(
        const PromptCacheAssessment& assessment, int replays) const noexcept {
        return settings_.keep_warm == PromptCacheKeepWarm::Auto
            && replays < keep_warm_budget(assessment.profile, assessment.conversation_turns);
    }

    /// True when an idle heavy cache should be summarised at its notice rather
    /// than renewed or put to the user. Summarising re-reads the warm cache
    /// the way a keep-warm replay does, so it needs the same guarantee.
    [[nodiscard]] constexpr bool should_compact_idle(
        const core::llm::PromptCacheProfile& profile) const noexcept {
        return settings_.keep_warm == PromptCacheKeepWarm::Compact && can_keep_warm(profile);
    }

private:
    [[nodiscard]] bool is_heavy(std::int64_t context_tokens) const noexcept {
        return settings_.enabled() && context_tokens >= settings_.min_context_tokens;
    }

    /// @p lead before a tracked heavy cache expires, or nullopt when there is
    /// no such cache or the lead does not fit inside its lifetime.
    [[nodiscard]] std::optional<std::chrono::system_clock::time_point> before_expiry(
        const PromptCacheState& state, std::chrono::seconds lead) const noexcept;

    PromptCacheGuardSettings settings_;
};

} // namespace core::agent
