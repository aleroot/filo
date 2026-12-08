#pragma once

#include "core/version/Version.hpp"

#include <chrono>
#include <compare>
#include <cstddef>
#include <optional>

namespace tui {

// ── Application identity ──────────────────────────────────────────────────────
inline constexpr std::string_view kAppVersion = core::version::display_name;

// ── Autocomplete ──────────────────────────────────────────────────────────────

/// Maximum number of suggestions shown in the mention (@ file) or command (/)
/// picker dropdown.  Kept large so that the scrollable picker can surface many
/// results; the visible window is controlled by kPickerMaxDisplayRows.
inline constexpr std::size_t kMaxAutocompleteSuggestions = 64;

// ── Permission overlay ────────────────────────────────────────────────────────

/// Maximum number of characters shown in the tool-argument preview inside the
/// permission overlay.  Arguments longer than this are truncated with "…".
inline constexpr std::size_t kPermissionArgsPreviewMaxLen = 300;

// ── Tool-call display ─────────────────────────────────────────────────────────

/// Maximum length (in characters) of a tool-argument summary line shown next
/// to the tool-call activity in the conversation history.
inline constexpr std::size_t kToolPreviewMaxLen = 88;

/// Byte bound on the argument summary shown in a tool call's header. This is a
/// memory bound, not a layout one: it sits well past any terminal width, and
/// the header elides the summary to the width it is actually given at render
/// time, so a wide terminal shows as much as fits instead of a fixed prefix.
inline constexpr std::size_t kToolDescriptionMaxBytes = 1024;

/// Longest diff a tool card still opens on its own. A change that fits here is
/// worth showing without a click; anything longer would bury the transcript, so
/// the card starts collapsed and advertises its size in the header instead.
inline constexpr std::size_t kToolDiffAutoExpandMaxLines = 12;

/// Diff lines drawn once the user expands a tool card. Deliberately generous —
/// expanding is an explicit request to read the change — while still bounding
/// the height a single card can add to the transcript.
inline constexpr std::size_t kToolDiffExpandedMaxLines = 400;

/// Hard ceiling on the diff lines the UI model keeps for one tool call. Beyond
/// this the remainder is dropped at build time and the card says so: no amount
/// of expanding can reveal it. Generated files are the only realistic way to
/// reach this limit.
inline constexpr std::size_t kToolDiffModelMaxLines = 2000;

/// Maximum number of tool-result lines shown inline in conversation cards.
/// Additional lines are collapsed to keep long transcripts scrollable.
inline constexpr std::size_t kToolResultPreviewMaxLines = 12;

/// Maximum number of reasoning (chain-of-thought) lines shown while it streams
/// live. Older lines scroll out of the box; the finished, collapsed box still
/// expands to the full text on demand.
inline constexpr std::size_t kReasoningStreamPreviewMaxLines = 8;

/// Maximum number of diff lines rendered in the permission overlay.
inline constexpr std::size_t kPermissionDiffPreviewMaxLines = 28;

// ── Prompt layout ─────────────────────────────────────────────────────────────

/// Estimated terminal column width used for wrapping-line-count estimation in
/// the prompt box height calculation.  This is intentionally conservative so
/// that the box does not grow too aggressively on narrower terminals.
inline constexpr int kEstimatedLineWidthChars = 56;

/// Maximum number of suggestion items visible in the picker viewport at once
/// for compact pickers such as file mentions. When the list is longer,
/// overflow is shown as "↑ N more above" / "↓ N more below" indicators and
/// the viewport slides as the user navigates.
inline constexpr int kPickerMaxDisplayRows = 12;

/// Slash-command suggestions are rendered as taller two-line cards, so keep a
/// smaller visible window to avoid the bottom panel taking over the screen.
inline constexpr int kCommandPickerMaxDisplayRows = 6;

/// Cap on the number of input rows visible inside a PromptInput that is not
/// given its own (see PromptInputMaxLines).  The PromptInput element reports
/// its full (virtualized) line window as its minimum height requirement;
/// without a cap a long paste enters a feedback loop (bigger box → bigger
/// virtualization window → bigger requirement → bigger box) until the prompt
/// swallows the whole screen and clips the banner/status bar.  When content
/// exceeds the cap, the inner `frame` scrolls to keep the cursor visible.
inline constexpr int kPromptInputMaxVisibleLines = 10;

/// Rows the default prompt panel draws around the text: the separator above
/// the prompt box and the box's top and bottom border.
inline constexpr int kPromptBoxChromeRows = 3;

/// Rows the main prompt never takes from the rest of the window however high
/// `ui_input_height` is: the window frame (2), the footer (1) and at least
/// three transcript rows.
inline constexpr int kPromptInputReservedRows = 6;

/// The prompt keeps at least this many text rows, terminal permitting.
inline constexpr int kPromptInputMinVisibleLines = 3;

// ── Animation ─────────────────────────────────────────────────────────────────

/// Interval between animation frames in milliseconds (controls the spinner and
/// thinking-pulse animations in the conversation history).
/// 150 ms → thinking dots cycle ≈ 900 ms; status spinners cycle smoothly without layout jitter.
inline constexpr int kAnimationIntervalMs = 150;

/// Shortest gap between two redraws asked for by state changes (streamed
/// text, tool progress). ~30 fps: smooth for text, and every frame re-lays out
/// the live card and rewrites the whole terminal screen. See RedrawThrottle.
inline constexpr std::chrono::milliseconds kContentRedrawInterval{33};

struct AnimationCadence {
    std::chrono::milliseconds period;
    bool advance_frame = false;
    auto operator<=>(const AnimationCadence&) const = default;
};

// Select the cheapest cadence that preserves every visible behavior.
// Review progress is deliberately static; it only needs a one-second refresh
// for the elapsed label. Spinner frames remain reserved for live chat/tool
// activity.
[[nodiscard]] constexpr std::optional<AnimationCadence> select_animation_cadence(
    bool show_spinner,
    bool assistant_active,
    bool review_active,
    bool conversation_animation_active) noexcept {
    if (show_spinner && (assistant_active || conversation_animation_active)) {
        return AnimationCadence{
            .period = std::chrono::milliseconds(kAnimationIntervalMs),
            .advance_frame = true,
        };
    }
    if (assistant_active || review_active) {
        return AnimationCadence{
            .period = std::chrono::seconds(1),
            .advance_frame = false,
        };
    }
    return std::nullopt;
}

} // namespace tui
