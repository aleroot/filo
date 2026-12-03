#pragma once

#include "core/llm/UsageResets.hpp"

#include <ftxui/screen/box.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace tui {

/// What the usage popover shows about the account's banked usage-limit
/// resets. Produced by UsageResetController, drawn by the usage panel.
struct UsageResetView {
    enum class Phase {
        Hidden,     ///< The provider has no resets, or nothing was read yet.
        Loading,    ///< Reading the account.
        Ready,      ///< `offers` is the account's answer.
        Confirming, ///< The confirmation dialog asks about `pending`.
        Redeeming,  ///< The claim of `pending` is in flight.
    };
    Phase phase = Phase::Hidden;
    /// Every reset the account holds, the one to spend first first.
    std::vector<core::llm::UsageResetOffer> offers;
    /// The list of resets is disclosed (the heading alone otherwise).
    bool expanded = false;
    /// The highlighted reset in the list.
    std::size_t selected = 0;
    /// The reset being confirmed or spent.
    core::llm::UsageResetOffer pending;
    /// The dialog's focus is on "Use reset"; it opens on "Cancel".
    bool confirm_focused = false;
    /// A count is being read again while `offers` shows the last one.
    bool refreshing = false;
    /// A claim failed without the provider settling it; only its retry is
    /// offered, which cannot spend a second reset.
    bool retry_pending = false;
    /// What that claim spends, e.g. "Weekly reset card"; empty when unnamed.
    std::string retry_label;
    /// The last claim's answer, until the popover closes.
    std::optional<core::llm::UsageResetOutcome> outcome;
};

/// What @p offers add up to: resets held, how many can be spent now, and
/// when the first of them expires (0 = none reports an expiry).
struct UsageResetTotals {
    int held = 0;
    int claimable = 0;
    int64_t next_expiry = 0;
};
[[nodiscard]] UsageResetTotals usage_reset_totals(
    const std::vector<core::llm::UsageResetOffer>& offers);

/// Where the resets section drew what can be clicked; written by the
/// render, read by the controller's mouse handling. A box left at
/// kUndrawn was not drawn this frame and contains no cell.
struct UsageResetHitboxes {
    static constexpr ftxui::Box kUndrawn{0, -1, 0, -1};
    ftxui::Box heading = kUndrawn;   ///< The disclosure heading.
    std::vector<ftxui::Box> rows;    ///< Each listed reset, by offer index.
    std::vector<ftxui::Box> use;     ///< Each reset's "Use" button, by offer index.
    ftxui::Box retry = kUndrawn;     ///< "Retry" of an unanswered claim.
    ftxui::Box confirm = kUndrawn;   ///< The dialog's "Use reset".
    ftxui::Box cancel = kUndrawn;    ///< The dialog's "Cancel".
};

/// The list shows at most this many resets, scrolled to keep the
/// highlighted one in sight.
inline constexpr std::size_t kUsageResetVisibleRows = 6;

} // namespace tui
