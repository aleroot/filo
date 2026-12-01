#pragma once

#include "core/llm/UsageResets.hpp"

#include <cstddef>
#include <optional>
#include <vector>

namespace tui {

/// What the usage popover shows about the account's banked usage-limit
/// resets. Produced by UsageResetController, drawn by the usage panel.
struct UsageResetView {
    enum class Phase {
        Hidden,     ///< The provider has no resets, or nothing was read yet.
        Loading,    ///< Reading the account.
        Ready,      ///< `offers` is the account's answer.
        Confirming, ///< Waiting for the user to confirm spending one.
        Redeeming,  ///< The claim is in flight.
    };
    Phase phase = Phase::Hidden;
    /// Each kind of reset the account holds (Z.ai has two: 5-hour, weekly).
    std::vector<core::llm::UsageResetOffer> offers;
    /// The offer being confirmed or spent.
    std::size_t selected = 0;
    /// A claim failed without the provider settling it; `r` retries that
    /// same claim, which cannot spend a second reset.
    bool retry_pending = false;
    /// What that claim spends, e.g. "Weekly reset card"; empty when unnamed.
    std::string retry_label;
    /// The last claim's answer, until the popover closes.
    std::optional<core::llm::UsageResetOutcome> outcome;
};

/// The key that spends offer @p index of @p count: `r` when there is one,
/// else its number, `1` to `9`; nothing past the ninth.
[[nodiscard]] constexpr std::optional<char> usage_reset_key(std::size_t index,
                                                            std::size_t count) noexcept {
    if (count == 1 && index == 0) return 'r';
    if (index < count && index < 9) return static_cast<char>('1' + index);
    return std::nullopt;
}

} // namespace tui
