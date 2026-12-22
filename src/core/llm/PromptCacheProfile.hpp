#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <string_view>

namespace core::llm {

/// How long the provider is asked to keep the prompt cache. Only protocols
/// that expose a choice on the wire honour Extended, as the provider's longer
/// documented lifetime (Anthropic and Moonshot: 1 h; OpenAI Responses: 12 h);
/// everywhere else the provider's own retention applies.
enum class PromptCacheTtl : std::uint8_t {
    Standard,
    Extended,
};

/// Accepts the provider-config spellings: "" / "5m" / "standard" and
/// "1h" / "12h" / "extended". Anything else is nullopt so a typo is reported rather
/// than silently paying for the wrong retention.
[[nodiscard]] std::optional<PromptCacheTtl> parse_prompt_cache_ttl(
    std::string_view value) noexcept;

/// Whose prompt prefix a request caches. Only the user's own conversation is
/// revisited after long pauses, so it is the only prefix worth a longer, and
/// dearer, retention.
enum class PromptCacheScope : std::uint8_t {
    /// Short-lived work: subagents, reviews, compaction, titles, side queries.
    Auxiliary,
    /// The user's conversation, keep-warm replays of it included.
    Conversation,
};

/// The lifetime a protocol asks for, per scope.
struct PromptCacheTtlPolicy {
    PromptCacheTtl conversation = PromptCacheTtl::Standard;
    PromptCacheTtl auxiliary = PromptCacheTtl::Standard;

    [[nodiscard]] static constexpr PromptCacheTtlPolicy uniform(PromptCacheTtl ttl) noexcept {
        return {.conversation = ttl, .auxiliary = ttl};
    }

    [[nodiscard]] constexpr PromptCacheTtl for_scope(PromptCacheScope scope) const noexcept {
        return scope == PromptCacheScope::Conversation ? conversation : auxiliary;
    }

    bool operator==(const PromptCacheTtlPolicy&) const = default;
};

/// Where a profile's lifetime comes from. The wording shown to the user
/// follows it: a documented lifetime "has expired", an estimated one "has
/// likely expired".
enum class PromptCacheBasis : std::uint8_t {
    Documented,
    Estimated,
    Observed,
};

/// What a provider's prompt cache does with an idle conversation. Owned by
/// the wire protocol, which is the only component that knows what it asked
/// the server for.
struct PromptCacheProfile {
    /// Lifetime after the last request that read or wrote the cache; every
    /// hit restarts it. Zero means there is no billed remote cache to lose
    /// (local inference, unknown providers).
    std::chrono::seconds ttl{0};
    /// Re-sending the last request renews the lifetime without side effects
    /// on conversation state, so it can keep a cache warm. False by default:
    /// protocols that chain server-side responses (previous_response_id)
    /// would chain onto the replay, and models that reason before their
    /// first visible token would bill that reasoning.
    bool replay_renews = false;
    /// A request that continues the last one, word for word, reads its prefix
    /// from the cache, so a summary of the conversation is best asked that
    /// way. Set it where that holds but re-sending is no promise to renew the
    /// lifetime; `replay_renews` implies it.
    bool continuation_reads = false;
    PromptCacheBasis basis = PromptCacheBasis::Estimated;
    /// What reading and writing the cached prefix costs, in percent of the
    /// uncached input price; zero when the provider publishes no price.
    std::uint16_t read_cost_percent = 0;
    std::uint16_t write_cost_percent = 0;
    /// A change to the tools a request offers keeps the cached prefix: the
    /// conversation declares the change in a message instead of changing the
    /// request's top-level tools (core/llm/ToolDeclarations.hpp). A protocol
    /// sets it when its wire can say so; the provider clears it for a model
    /// its endpoint's catalog says does not accept it.
    bool tool_changes_in_conversation = false;
    /// The wire feature behind tool_changes_in_conversation is sent only to a
    /// model whose catalog entry confirms it. False for a protocol that says
    /// the change in ordinary messages, which any model takes.
    bool tool_changes_need_catalog = true;
    /// The provider keeps a separate cache per reasoning effort: a
    /// conversation moved to another level is re-sent uncached once.
    bool keyed_by_effort = false;

    [[nodiscard]] constexpr bool remote() const noexcept {
        return ttl.count() > 0;
    }

    /// The last request is worth keeping: something can be read back by
    /// sending it again or continuing it.
    [[nodiscard]] constexpr bool keeps_last_request() const noexcept {
        return remote() && (replay_renews || continuation_reads);
    }

    /// Whether a model can be sent tool changes, given whether its catalog
    /// entry confirms the wire feature.
    [[nodiscard]] constexpr bool accepts_tool_changes(bool catalog_confirms) const noexcept {
        return tool_changes_in_conversation && (!tool_changes_need_catalog || catalog_confirms);
    }

    [[nodiscard]] static constexpr PromptCacheProfile none() noexcept {
        return {};
    }

    [[nodiscard]] static constexpr PromptCacheProfile estimated(
        std::chrono::seconds lifetime) noexcept {
        return {.ttl = lifetime, .basis = PromptCacheBasis::Estimated};
    }

    [[nodiscard]] static constexpr PromptCacheProfile documented(
        std::chrono::seconds lifetime, bool replay_renews) noexcept {
        return {
            .ttl = lifetime,
            .replay_renews = replay_renews,
            .basis = PromptCacheBasis::Documented,
        };
    }

    /// This profile with the provider's published cache prices.
    [[nodiscard]] constexpr PromptCacheProfile with_costs(
        std::uint16_t read_percent, std::uint16_t write_percent) const noexcept {
        auto priced = *this;
        priced.read_cost_percent = read_percent;
        priced.write_cost_percent = write_percent;
        return priced;
    }

    bool operator==(const PromptCacheProfile&) const = default;
};

/// Lifetime assumed for a remote provider that documents none. Five minutes
/// is the shortest common lifetime (Anthropic default, OpenAI in-memory,
/// DashScope explicit), so the estimate errs towards warning.
inline constexpr std::chrono::seconds kEstimatedPromptCacheTtl{std::chrono::minutes{5}};

} // namespace core::llm
