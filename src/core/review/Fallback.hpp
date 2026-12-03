#pragma once

#include "Types.hpp"

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace core::agent {
class Agent;
}

namespace core::review {

/// The campaigns one review ran: the configured reviewer's and, when that
/// reviewer could not do its part, the conversation model's rerun of what it
/// left. Shared by the `review` tool and /review, so both survive a reviewer
/// that is signed out, out of quota or unreachable in the same way.
struct ReviewRuns {
    std::optional<CampaignResult> primary;
    std::optional<CampaignResult> fallback;
    /// The configured reviewer when it is not the conversation's own model.
    std::string reviewer;
    /// The conversation's model as "provider · model", once it took over.
    std::string fallback_reviewer;
    std::string fallback_reason;
    /// Why no campaign could run at all.
    std::string error;

    /// True when either campaign was stopped before it finished.
    [[nodiscard]] bool interrupted() const noexcept {
        return (primary.has_value() && primary->interrupted)
            || (fallback.has_value() && fallback->interrupted);
    }

    /// Files the conversation's model reviewed in the configured reviewer's
    /// place: the rerun's, plus the units it answered first when that
    /// reviewer went quiet. With no distinct reviewer the hedge is the same
    /// model, so its units are not counted.
    [[nodiscard]] int files_taken_over() const noexcept {
        int files = fallback.has_value() ? fallback->files_in_scope : 0;
        if (!reviewer.empty() && primary.has_value()) files += primary->hedged_files;
        return files;
    }
};

/// What the conversation's model is about to take over, and why.
struct FallbackNotice {
    std::size_t files = 0;
    std::string reviewer;
    std::string fallback_reviewer;
    std::string reason;
};

struct ReviewRunOptions {
    std::function<void(const Progress&)> on_progress = {};
    std::function<bool()> cancellation_requested = {};
    /// Run each campaign's summary turn: /review shows its explanation; the
    /// tool would throw it away.
    bool summarize = false;
    /// Called once, before the conversation's model takes over.
    std::function<void(const FallbackNotice&)> on_fallback = {};
};

/// Reviews @p input with the configured reviewer, pointed at @p root. When
/// that reviewer is a different model and fails at its provider, times out,
/// or cannot be reached, the units it left go to the conversation's own
/// model: the conversation is demonstrably working, and a review that cannot
/// run is the one outcome the caller cannot act on.
[[nodiscard]] ReviewRuns run_with_fallback(
    const std::shared_ptr<core::agent::Agent>& session_agent,
    const std::filesystem::path& root,
    const CampaignInput& input,
    const ReviewRunOptions& options = {});

/// One report from the runs: the configured reviewer's, with the units the
/// rerun took over replaced by the rerun's outcome, and every unit neither
/// campaign reached listed as failed. Requires at least one campaign.
[[nodiscard]] Report merged_report(const ReviewRuns& runs);

} // namespace core::review
