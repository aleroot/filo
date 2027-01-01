#pragma once

#include "MergePolicy.hpp"
#include "Types.hpp"

#include "../config/ModelChain.hpp"

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::agent {
class Agent;
}

namespace core::review {

// Result of reviewing one git checkout. An empty diff never calls the model.
// `ok` is false when the campaign did not finish; `findings` may still hold
// whatever units completed, and `failed_groups` names the units that did not.
struct WorkspaceReview {
    bool ok = false;
    bool empty = false;
    ClassifiedFindings findings;
    /// Units with no review: failed, or never started (kind NotReached).
    std::vector<FailedGroup> failed_groups;
    /// Changed files left out because their diff exceeds the review budget.
    std::vector<std::string> skipped_paths;
    /// Changed files in scope, and how many of them a finished unit covered.
    int files_in_scope = 0;
    int files_reviewed = 0;
    /// Changed files the requested `paths` left out, and requested paths
    /// that matched no changed file (as the caller wrote them).
    int files_outside_scope = 0;
    std::vector<std::string> unmatched_paths;
    std::string repository;
    /// The commits reviewed, for the `commits` target.
    std::optional<CommittedRange> range;
    /// The models that reviewed (ReviewRuns::reviewed_by); empty when only
    /// the conversation's own model did, as configured.
    std::string reviewer;
    /// Changed files the configured reviewer could not review (it failed at
    /// the provider, timed out or could not be reached) that were handed to
    /// the next models of its chain instead; zero when no fallback ran.
    int fallback_files = 0;
    std::string fallback_reviewer;
    std::string fallback_reason;
    std::string error;
};

// What the caller asks of a review beyond its target.
struct ReviewRequest {
    /// Files or directories to limit the review to: absolute, or relative to
    /// the repository. Empty reviews every changed file.
    std::vector<std::string> paths = {};
    /// The author's notes on intent and settled decisions, shown to the
    /// reviewer as context.
    std::string notes = {};
    /// ReviewRunOptions::reviewer.
    std::optional<core::config::ModelChoice> reviewer = {};
};

// `target` is "uncommitted", "staged", "against" (`against_ref` against the
// working tree), or "commits" (what HEAD committed since its merge base with
// `against_ref`). The last two require `against_ref`.
// The isolated reviewer is pointed at `repository`, so its read tools open
// that tree rather than whichever checkout the session was using.
[[nodiscard]] WorkspaceReview review_workspace(
    const std::shared_ptr<core::agent::Agent>& session_agent,
    const std::filesystem::path& repository,
    std::string_view target,
    std::string_view against_ref = {},
    const std::function<void(const Progress&)>& on_progress = {},
    const std::function<bool()>& cancellation_requested = {},
    const ReviewRequest& request = {});

[[nodiscard]] std::string render_review_json(const WorkspaceReview& review);

} // namespace core::review
