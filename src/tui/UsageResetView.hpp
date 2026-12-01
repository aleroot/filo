#pragma once

#include "core/llm/UsageResets.hpp"

#include <optional>

namespace tui {

/// What the usage popover shows about the account's banked usage-limit
/// resets. Produced by UsageResetController, drawn by the usage panel.
struct UsageResetView {
    enum class Phase {
        Hidden,     ///< The provider has no resets, or nothing was read yet.
        Loading,    ///< Reading the account.
        Ready,      ///< `offer` is the account's answer.
        Confirming, ///< Waiting for the user to confirm spending one.
        Redeeming,  ///< The claim is in flight.
    };
    Phase phase = Phase::Hidden;
    std::optional<core::llm::UsageResetOffer> offer;
    /// A claim failed without the provider settling it; `r` retries that
    /// same claim, which cannot spend a second reset.
    bool retry_pending = false;
    /// The last claim's answer, until the popover closes.
    std::optional<core::llm::UsageResetOutcome> outcome;
};

} // namespace tui
