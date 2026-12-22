#pragma once

#include "../utils/AsciiUtils.hpp"
#include "../utils/StringUtils.hpp"
#include "ModelRegistry.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <optional>

#include <string>
#include <string_view>

namespace core::llm::claude {

inline constexpr std::string_view kThinkingBindingBeta =
    "thinking-binding-controls-2026-08-01";

// Canonical id behind each short Claude alias. The Messages API accepts only
// these ids, so aliases have to be resolved before the request is written.
// Claude Code 2.1.353 resolves the bare family names (`--model sonnet`,
// `--model opus`, `--model haiku`) to the current generation of each family;
// `best` stays Filo's own pick.
inline constexpr std::string_view kDefaultSonnet56 = "claude-sonnet-5-6";
inline constexpr std::string_view kDefaultSonnet55 = "claude-sonnet-5-5";
inline constexpr std::string_view kDefaultFable   = "claude-fable-5-2";
inline constexpr std::string_view kDefaultOpus56 = "claude-opus-5-6";
inline constexpr std::string_view kDefaultOpus55 = "claude-opus-5-5";
// Bare family aliases follow the current generation.
inline constexpr std::string_view kDefaultOpus   = kDefaultOpus56;
inline constexpr std::string_view kDefaultSonnet = kDefaultSonnet56;
inline constexpr std::string_view kDefaultHaiku  = "claude-haiku-5-5";

// Id/alias shaping only. Which request fields a model accepts is metadata, not
// a name: see AnthropicWirePolicy and ModelWireConstraints.
[[nodiscard]] inline bool is_fable_alias(std::string_view model) {
    return model == "fable" || model == "best" || model == "claude-fable";
}

[[nodiscard]] inline bool is_opus_55_alias(std::string_view model) {
    return model == "opus-5-5" || model == "opus-5.5"
        || model == "claude-opus-5.5";
}

// Versioned aliases name their own generation, so they stay pinned when the
// bare family alias moves on.
[[nodiscard]] inline bool is_opus_56_alias(std::string_view model) {
    return model == "opus-5-6" || model == "opus-5.6"
        || model == "claude-opus-5.6";
}

[[nodiscard]] inline bool is_sonnet_55_alias(std::string_view model) {
    return model == "sonnet-5-5" || model == "sonnet-5.5"
        || model == "claude-sonnet-5.5";
}

[[nodiscard]] inline bool is_sonnet_56_alias(std::string_view model) {
    return model == "sonnet-5-6" || model == "sonnet-5.6"
        || model == "claude-sonnet-5.6";
}

/// Lowercased id with a trailing `[1m]` context suffix removed.
[[nodiscard]] inline std::string normalized_claude_id(std::string_view model) {
    auto normalized = core::utils::str::to_lower_ascii_copy(
        core::utils::str::trim_ascii_copy(model));
    if (normalized.ends_with("[1m]")) normalized.resize(normalized.size() - 4);
    return normalized;
}

// Shared policies for registry cards and generation/deployment fallbacks. An id
// takes the newest entry of its family whose version does not exceed its own
// within the same major, so an unlisted point release (`claude-fable-5-2`
// before it was added) inherits its predecessor's constraints rather than an
// older generation's (see model_policy).
struct ModelPolicy {
    std::string_view token;
    ReasoningCapabilities effort;
    bool adaptive_thinking;
    bool manual_thinking;
    ModelWireConstraints wire;
    [[nodiscard]] constexpr ModelReasoningProfile reasoning() const noexcept {
        return {effort, adaptive_thinking, manual_thinking, true};
    }
};

inline constexpr ModelWireConstraints kWireNone = {};
inline constexpr ModelWireConstraints kWireAdaptive = {
    .reasoning_text_hidden = true,
    .fixed_sampling = true,
};
// The models Anthropic lists for server-side fallback
// (platform.claude.com/docs/en/build-with-claude/fallback-credit): Fable 5.2,
// Mythos 5.2, Fable 5.1, Mythos 5.1, Fable 5, Opus 5.5, Opus 5, Sonnet 5.5.
// Haiku 5.5 has none.
inline constexpr ModelWireConstraints kWireAdaptiveFallback = {
    .reasoning_text_hidden = true,
    .fixed_sampling = true,
    .server_side_fallback = true,
};
inline constexpr ModelWireConstraints kWireNoForcedTools = {
    .reasoning_text_hidden = true,
    .fixed_sampling = true,
    .forced_tool_choice_rejected = true,
    .server_side_fallback = true,
};
inline constexpr ModelWireConstraints kWireBoundThinking = {
    .thinking_always_on = true,
    .reasoning_text_hidden = true,
    .reasoning_bound_to_prefix = true,
    .fixed_sampling = true,
    .forced_tool_choice_rejected = true,
    .server_side_fallback = true,
};

inline constexpr ModelWireConstraints kWireHaiku55 = {
    .reasoning_text_hidden = true,
    .reasoning_bound_to_prefix = true,
    .fixed_sampling = true,
    .disabled_thinking = true,
};
inline constexpr ModelWireConstraints kWireSonnet55 = {
    .reasoning_text_hidden = true,
    .reasoning_bound_to_prefix = true,
    .fixed_sampling = true,
    .forced_tool_choice_rejected = true,
    .between_tools_thinking = true,
    .server_side_fallback = true,
};

inline constexpr ReasoningCapabilities kEffortMax =
    ReasoningCapability::Effort | ReasoningCapability::MaxEffort;
inline constexpr ReasoningCapabilities kEffortMaxXHigh =
    kEffortMax | ReasoningCapability::XHighEffort;

inline constexpr std::array<ModelPolicy, 18>
    kModelPolicies{{
        // Fable/Mythos 5.2 keep 5.1's wire: adaptive thinking always on, no
        // sampling parameters, forced tool_choice rejected with a 400
        // (platform.claude.com/docs/en/models/fable-5-2/migration-guide).
        {"fable-5-2", kEffortMaxXHigh, false, false, kWireBoundThinking},
        {"mythos-5-2", kEffortMaxXHigh, false, false, kWireBoundThinking},
        {"fable-5-1", kEffortMaxXHigh, false, false, kWireBoundThinking},
        {"mythos-5-1", kEffortMaxXHigh, false, false, kWireNoForcedTools},
        {"fable-5", kEffortMaxXHigh, false, false, kWireAdaptiveFallback},
        {"mythos-5", kEffortMaxXHigh, false, false, kWireAdaptive},
        // Opus/Sonnet 5.6 keep thinking on at every effort; a request that
        // turns it off is an error
        // (anthropic.com/claude-opus-5-6-and-sonnet-5-6). Both use preserved
        // thinking, so reasoning binds to the request prefix like Opus 5.5's.
        // Neither keeps Sonnet 5.5's `between_tools` off-mode: the announced
        // substitute for no thinking is effort `low`, which
        // `thinking_always_on` already maps `/effort off` to.
        {"opus-5-6", kEffortMaxXHigh, true, false, kWireBoundThinking},
        {"sonnet-5-6", kEffortMaxXHigh, true, false, kWireBoundThinking},
        {"opus-5-5", kEffortMaxXHigh, true, false, kWireBoundThinking},
        {"haiku-5-5", kEffortMaxXHigh, true, false, kWireHaiku55},
        {"sonnet-5-5", kEffortMaxXHigh, true, false, kWireSonnet55},
        {"sonnet-5", kEffortMaxXHigh, false, false, kWireAdaptive},
        {"opus-4-8", kEffortMaxXHigh, true, false, kWireAdaptive},
        {"opus-4-7", kEffortMaxXHigh, true, false, kWireAdaptive},
        {"opus-5", kEffortMaxXHigh, true, false, kWireAdaptiveFallback},
        {"sonnet-4-6", kEffortMax, false, true, kWireNone},
        // Unversioned family ids keep the family's adaptive wire.
        {"fable", kEffortMaxXHigh, false, false, kWireAdaptive},
        {"mythos", kEffortMaxXHigh, false, false, kWireAdaptive},
    }};

/// True when `token` names the whole id or one generation segment of it.
[[nodiscard]] inline bool matches_generation(std::string_view normalized,
                                      std::string_view token) {
    const std::size_t start = normalized.find(token);
    if (start == std::string_view::npos) return false;
    const std::size_t end = start + token.size();
    return end == normalized.size()
        || normalized[end] == '-'
        || normalized[end] == '[';
}

/// The models that run the prefix check on the thinking blocks they produced:
/// a change to the request's `system`, `tools` or an earlier message
/// invalidates that reasoning. Anthropic documents the set at
/// platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks.
///
/// A model outside the set runs no prefix check, so editing the request's
/// tools costs it nothing.
inline constexpr std::array<std::string_view, 9> kPrefixCheckedModels{
    "fable-5-2", "mythos-5-2", "mythos-5-1", "fable-5-1",
    "opus-5-6", "sonnet-5-6",
    "opus-5-5", "sonnet-5-5", "haiku-5-5"};

/// Whether the model runs the prefix check on its own thinking blocks.
[[nodiscard]] inline bool model_runs_prefix_check(std::string_view model) {
    const auto normalized = normalized_claude_id(model);
    if (normalized.empty()) return false;
    return std::ranges::any_of(kPrefixCheckedModels, [&](std::string_view token) {
        return matches_generation(normalized, token);
    });
}

namespace detail {

struct GenerationVersion {
    std::array<unsigned, 4> parts{};
    std::size_t size = 0;

    [[nodiscard]] bool operator<(const GenerationVersion& other) const noexcept {
        return std::lexicographical_compare(parts.begin(), parts.begin() + size,
                                            other.parts.begin(),
                                            other.parts.begin() + other.size);
    }
};

/// Version segments after the `family` segment of `id`: 5,2 for
/// `claude-fable-5-2`. Stops at the first segment that is not a one- or
/// two-digit number, so a date snapshot (`-20260801`) is not a version.
/// nullopt when no segment of `id` is `family`.
[[nodiscard]] inline std::optional<GenerationVersion> version_after(
    std::string_view id, std::string_view family) {
    namespace ascii = core::utils::ascii;
    GenerationVersion version;
    bool found = false;
    std::size_t pos = 0;
    while (pos <= id.size()) {
        std::size_t end = pos;
        while (end < id.size() && ascii::is_alnum(static_cast<unsigned char>(id[end]))) ++end;
        const auto segment = id.substr(pos, end - pos);
        if (!found) {
            found = segment == family;
        } else {
            unsigned value = 0;
            if (segment.empty() || segment.size() > 2
                || version.size == version.parts.size()
                || std::from_chars(segment.data(), segment.data() + segment.size(), value).ptr
                       != segment.data() + segment.size()) {
                break;
            }
            version.parts[version.size++] = value;
        }
        pos = end + 1;
    }
    if (!found) return std::nullopt;
    return version;
}

/// The canonical id a bare family alias (`opus`, `claude-sonnet`, `fable`)
/// stands for; any other id unchanged.
[[nodiscard]] inline std::string_view resolve_family_alias(std::string_view normalized) {
    if (normalized == "haiku" || normalized == "claude-haiku") return kDefaultHaiku;
    if (normalized == "sonnet" || normalized == "claude-sonnet") return kDefaultSonnet;
    if (normalized == "opus" || normalized == "claude-opus") return kDefaultOpus;
    if (is_fable_alias(normalized)) return kDefaultFable;
    return normalized;
}

} // namespace detail

/// Policy for a normalized Claude id: the newest entry of the id's family
/// whose version does not exceed the id's, within the same major. Point
/// releases have so far only added wire constraints (Fable 5 -> 5.1 and Opus
/// 5 -> 5.5 both started rejecting forced tool_choice), so an unlisted one is
/// safer with its predecessor's than with an older generation's. A new major
/// matches only an unversioned family entry, or nothing.
[[nodiscard]] inline const ModelPolicy* model_policy(
    std::string_view normalized) {
    if (normalized.empty()) return nullptr;
    normalized = detail::resolve_family_alias(normalized);
    const ModelPolicy* best = nullptr;
    detail::GenerationVersion best_version;
    for (const auto& candidate : kModelPolicies) {
        const auto family = candidate.token.substr(0, candidate.token.find('-'));
        const auto requested = detail::version_after(normalized, family);
        if (!requested) continue;
        const auto offered = detail::version_after(candidate.token, family).value();
        if (offered.size > 0
            && (requested->size == 0 || offered.parts[0] != requested->parts[0])) {
            continue;
        }
        if (*requested < offered) continue;
        if (!best || best_version < offered) {
            best = &candidate;
            best_version = offered;
        }
    }
    return best;
}

/// Whether @p model is what Anthropic calls a later model for structured
/// outputs: one whose version is above 5.5 (Opus 5.6, Sonnet 5.6; not Fable
/// 5.2 or an unversioned preview). Its JSON outputs and strict tools reject
/// keywords outside JSON Schema, can stop with `schema_enforcement_failed`,
/// and allow 256 strict tools with no limit on optional or union parameters
/// (platform.claude.com/docs/en/build-with-claude/structured-outputs/later-models).
[[nodiscard]] inline bool uses_later_structured_outputs(std::string_view model) {
    const auto normalized = normalized_claude_id(model);
    const auto id = detail::resolve_family_alias(normalized);
    constexpr detail::GenerationVersion kLastEarlier{.parts = {5, 5}, .size = 2};
    for (const std::string_view family : {"opus", "sonnet", "haiku", "fable", "mythos"}) {
        const auto version = detail::version_after(id, family);
        if (version && version->size > 0) return kLastEarlier < *version;
    }
    return false;
}

inline constexpr std::string_view kFastModeBeta = "fast-mode-2026-02-01";

/// Where a Claude model can run fast (`speed: "fast"`), from
/// platform.claude.com/docs/en/build-with-claude/fast-mode#availability.
/// Fast mode is per exact version: a later point release does not inherit
/// it (Opus 5.6 has it only on Google Cloud, Opus 5.5 everywhere).
enum class ClaudeFastMode : std::uint8_t {
    None,
    /// The Claude API serves it fast with no beta.
    Api,
    /// The Claude API serves it fast as a research preview, with
    /// kFastModeBeta, for organizations given access.
    ApiPreview,
    /// Only Claude on Google Cloud serves it fast.
    GoogleCloudOnly,
};

[[nodiscard]] inline ClaudeFastMode claude_fast_mode(std::string_view model) {
    struct Row {
        std::string_view family;
        detail::GenerationVersion version;
        ClaudeFastMode mode;
    };
    constexpr std::array kRows = {
        Row{"fable", {.parts = {5, 2}, .size = 2}, ClaudeFastMode::Api},
        Row{"mythos", {.parts = {5, 2}, .size = 2}, ClaudeFastMode::Api},
        Row{"opus", {.parts = {5, 5}, .size = 2}, ClaudeFastMode::Api},
        Row{"opus", {.parts = {5, 6}, .size = 2}, ClaudeFastMode::GoogleCloudOnly},
        Row{"opus", {.parts = {5}, .size = 1}, ClaudeFastMode::ApiPreview},
    };
    const auto normalized = normalized_claude_id(model);
    const auto id = detail::resolve_family_alias(normalized);
    for (const auto& row : kRows) {
        const auto version = detail::version_after(id, row.family);
        if (version && !(*version < row.version) && !(row.version < *version)) return row.mode;
    }
    return ClaudeFastMode::None;
}

} // namespace core::llm::claude
