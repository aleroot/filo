#pragma once

#include "ReasoningCapabilities.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace core::llm {

class LLMProvider;

enum class ReasoningEffortResolutionKind {
    ProviderDefault,
    Exact,
    RequiredMinimum,
    Mapped,
    UnsupportedFallback,
    UnsupportedProviderDefault,
};

struct ReasoningEffortResolution {
    std::string effective;
    ReasoningEffortResolutionKind kind = ReasoningEffortResolutionKind::Exact;
};

// Resolve a configured effort to the value supported by a model. Capability
// interpretation belongs to the LLM layer so callers only need to present the
// resulting value and resolution kind.
[[nodiscard]] ReasoningEffortResolution resolve_reasoning_effort(
    std::string_view configured,
    const ReasoningCapabilities& capabilities);

/// True for the effort spellings that ask for no reasoning ("off", "none",
/// "disabled"), ignoring case and surrounding whitespace.
[[nodiscard]] bool is_reasoning_off_effort(std::string_view effort);

/// The effort levels a user can name, strongest last (`auto` and `off` aside).
inline constexpr std::array<std::string_view, 6> kEffortLevels{
    "low", "medium", "high", "xhigh", "max", "ultra"};

/// A selection that is not a reasoning level: the model works on one request
/// for as long as its time budget allows (GPT-6.3 Astra persistent mode).
/// Only a model that offers it honours it; the others run their default.
inline constexpr std::string_view kPersistentEffort = "persistent";

/// Every effort a user can select, as help text lists them:
/// "auto, off, low, medium, high, xhigh, max, ultra, persistent".
[[nodiscard]] std::string selectable_effort_levels();

/// The level a conversation started from another one runs at instead of
/// persistent mode, which belongs to the conversation the user drives
/// (codex-rs #67983). @p effective is the effort it would otherwise run at.
/// nullopt when that is not persistent; else @p model_default, or `medium`
/// when the model names none or names persistent itself.
[[nodiscard]] std::optional<std::string> effort_instead_of_persistent(
    std::string_view effective, std::string_view model_default);

/// The effort a conversation started from another one (a delegated worker, a
/// fork) runs at on @p provider and @p model, given the @p inherited one
/// ("" = whatever the provider is configured with): @p inherited unchanged,
/// unless it, or the configured effort it defers to, selects persistent mode.
[[nodiscard]] std::string spawned_conversation_effort(
    const LLMProvider& provider, std::string_view model, std::string inherited);

/// An effort token as the selection parser compares it: lowercase, without
/// spaces, `-` or `_` ("X-High" is "xhigh").
[[nodiscard]] std::string normalized_effort_token(std::string_view token);

/// Parse a user's effort selection (`/effort`, `--effort`) into the value an
/// Agent carries: "" for auto (provider/catalog default), "none" for off,
/// else the level. Case, spaces, '-' and '_' are ignored. nullopt = unknown.
[[nodiscard]] std::optional<std::string> parse_effort_selection(std::string_view requested);

/// The effort a prompt containing the `ultrathink` keyword runs at.
inline constexpr std::string_view kUltrathinkEffort = "xhigh";

/// Set to a non-empty value other than "0"/"false" to ignore the keyword.
inline constexpr std::string_view kDisableUltrathinkEnv = "FILO_DISABLE_ULTRATHINK";

/// True when the user wrote the word `ultrathink` (any case) as an
/// instruction: not quoted or bracketed, not inside a backtick code span or
/// fence, not part of a longer word, identifier, file name or path, and not in
/// a prompt that starts with `/` (a command) or `!` (a shell command).
[[nodiscard]] bool mentions_ultrathink(std::string_view prompt);

/// The [begin, end) byte ranges of every occurrence mentions_ultrathink counts.
[[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>> ultrathink_spans(
    std::string_view prompt);

/// mentions_ultrathink() unless FILO_DISABLE_ULTRATHINK is set.
[[nodiscard]] bool ultrathink_requested(std::string_view prompt);

/// `floor` (lowercased) when it is a stronger effort than `current`, where
/// auto ("") and off rank below every level. nullopt when `current` already
/// meets it or either value is unrecognised, so a raise never lowers effort.
[[nodiscard]] std::optional<std::string> raised_effort(
    std::string_view current, std::string_view floor);

} // namespace core::llm
