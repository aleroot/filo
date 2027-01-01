#pragma once

#include "Types.hpp"

#include "../config/ModelChain.hpp"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace core::agent {
class Agent;
}

namespace core::review {

/// One campaign of a review, on one model of the reviewer chain.
struct ReviewCampaign {
    /// The model that ran it, as "provider · model".
    std::string reviewer;
    /// It ran on the chain's first model, the reviewer configured to go first.
    bool first_choice = false;
    CampaignResult result;
};

/// The campaigns one review ran, in order: the first reviewer's over every
/// unit and, each time a reviewer could not do its part, the next one's
/// rerun of what it left (reviewer_chain). Shared by the `review` tool and
/// /review, so both survive a reviewer that is signed out, out of quota or
/// unreachable in the same way.
struct ReviewRuns {
    std::vector<ReviewCampaign> campaigns;
    /// The chain's first model when it is not the conversation's own.
    std::string reviewer;
    /// The conversation's own model, "provider · model": it answers for the
    /// units a reviewer goes quiet on.
    std::string conversation;
    /// The models that took over, in order; or the conversation's model when
    /// it only answered for units the first reviewer went quiet on.
    std::string fallback_reviewer;
    /// Why each reviewer before them gave up.
    std::string fallback_reason;
    /// Why no campaign could run at all.
    std::string error;

    /// The models whose reviews the result holds, " + "-joined: what a
    /// review names as its reviewer. While nobody took over, the configured
    /// reviewer (`reviewer`, empty when it is the conversation's own).
    [[nodiscard]] std::string reviewed_by() const;

    /// True when any campaign was stopped before it finished.
    [[nodiscard]] bool interrupted() const noexcept {
        return std::ranges::any_of(campaigns, [](const ReviewCampaign& campaign) {
            return campaign.result.interrupted;
        });
    }

    /// True when a model other than the first reviewer ran a campaign.
    [[nodiscard]] bool taken_over() const noexcept {
        return std::ranges::any_of(campaigns, [](const ReviewCampaign& campaign) {
            return !campaign.first_choice;
        });
    }

    /// Files reviewed in the first reviewer's place: the first rerun's (each
    /// later one reruns part of those), plus the units the conversation's
    /// model answered first when that reviewer went quiet. With no distinct
    /// reviewer the hedge is the same model, so its units are not counted.
    [[nodiscard]] int files_taken_over() const noexcept {
        int files = 0;
        for (const auto& campaign : campaigns) {
            if (!campaign.first_choice) return files + campaign.result.files_in_scope;
            if (!reviewer.empty()) files += campaign.result.hedged_files;
        }
        return files;
    }
};

/// What the next model of the chain is about to take over, and why.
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
    /// Called before each model that takes over.
    std::function<void(const FallbackNotice&)> on_fallback = {};
    /// What the caller asks for in place of the configured reviewer
    /// (reviewer_chain). No other model answers for one asked for by name.
    core::config::ModelChoice reviewer = {};
};

/// Reviews @p input along reviewer_chain, pointed at @p root. When a
/// reviewer fails at its provider, times out, or cannot be reached, the
/// units it left go to the next model of the chain, which ends with the
/// conversation's own: the conversation is demonstrably working, and a
/// review that cannot run is the one outcome the caller cannot act on.
[[nodiscard]] ReviewRuns run_with_fallback(
    const std::shared_ptr<core::agent::Agent>& session_agent,
    const std::filesystem::path& root,
    const CampaignInput& input,
    const ReviewRunOptions& options = {});

/// One report from the runs: the first campaign's, with the units each rerun
/// took over replaced by the rerun's outcome, and every unit no campaign
/// reached listed as failed. Requires at least one campaign.
[[nodiscard]] Report merged_report(const ReviewRuns& runs);

} // namespace core::review
