#pragma once

// How a prompt submitted while an agent turn is already running is handled.
//
// Default behavior is Steer (redirect the running turn: inject mid-turn when
// the model framing supports it, or stop the current turn and run next). Users
// can switch the default to Queue in /settings so Enter lets the active turn
// finish before running the new prompt. Option+Enter always performs the
// opposite action of the configured default.
//
// Pure rules: MainApp resolves the submit gesture against config and applies
// the resulting mode to ThreadRuntime.

#include <span>
#include <string_view>

namespace tui {

enum class MidTurnSubmitMode {
    Steer,
    Queue,
};

enum class SubmitGesture {
    Default,    ///< Enter: uses the configured MidTurnSubmitMode.
    Alternate,  ///< Option+Enter: uses the opposite of the configured mode.
};

inline constexpr std::string_view kMidTurnSubmitSteer = "steer";
inline constexpr std::string_view kMidTurnSubmitQueue = "queue";

struct MidTurnSubmitOption {
    std::string_view token;
    std::string_view label;
};

/// Parses the `mid_turn_submit` setting value ("steer" or "queue").
/// Empty or unrecognized values fall back to Steer.
[[nodiscard]] MidTurnSubmitMode parse_mid_turn_submit_mode(std::string_view setting) noexcept;

/// Canonical setting token for @p mode ("steer" or "queue").
[[nodiscard]] std::string_view mid_turn_submit_token(MidTurnSubmitMode mode) noexcept;

/// Effective mode for @p gesture given the configured @p default_mode.
[[nodiscard]] MidTurnSubmitMode resolve_mid_turn_submit(
    MidTurnSubmitMode default_mode,
    SubmitGesture gesture) noexcept;

/// Choices shown in the settings panel (single source of truth for tokens).
[[nodiscard]] std::span<const MidTurnSubmitOption> mid_turn_submit_options() noexcept;

} // namespace tui
