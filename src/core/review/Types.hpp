#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::review {

// Budgets are character-based because Filo's review path precomputes the git
// patch rather than counting tokenizer tokens. They match the previous
// /review payload cap so a single huge file still fails closed instead of
// being silently truncated mid-hunk.
inline constexpr std::size_t kGroupPromptBudgetChars = 180'000;
inline constexpr double kSkipBudgetRatio = 0.80;
inline constexpr int kPlanFileLineThreshold = 50;
inline constexpr int kPlanGroupLineThreshold = 100;
inline constexpr int kTinyFileLineLimit = 20;
inline constexpr std::size_t kTinyFileCharLimit = 8'192;
inline constexpr std::size_t kMaxPackedFiles = 4;
inline constexpr int kMaxPackedLines = 100;
inline constexpr std::size_t kMaxPackedChars = 32'768;
// Output budgets include the model's reasoning, which a review turn now uses.
inline constexpr int kReviewMaxOutputTokens = 16384;
inline constexpr int kPlanMaxOutputTokens = 4096;
// Finding a bug in a patch is reasoning work: with reasoning off, gpt reviewer
// turns spent a median of 18 reasoning tokens. Every turn of a unit uses the
// same effort (and the same tools), because the review turn continues the
// risk pass's conversation and a request that differs in either is not served
// from the cache that conversation built. The summary only rewrites prose.
inline constexpr std::string_view kReviewEffort = "medium";
inline constexpr std::string_view kSummaryEffort = "low";
// Matches the read-only subagent limit used by the rest of Filo. The engine
// still falls back to one worker when the provider cannot fork safely.
inline constexpr std::size_t kMaxParallelReviewGroups = 4;
// Review is intentionally bounded even when the interactive agent is not:
// one review unit must not be able to keep requesting tools forever.
// Reading call sites takes steps: at 8, units that checked their findings
// in code ran out before answering. The last step is reserved for the answer.
inline constexpr int kReviewMaxStepsPerTurn = 12;
// A unit below the risk-pass threshold, and a verification turn, have less to
// check: one such unit, a 33-line change to this header, took 11 steps.
inline constexpr int kSmallReviewMaxStepsPerTurn = 6;
inline constexpr double kReviewRotationMinContextUtilization = 0.90;
inline constexpr double kMinFindingConfidence = 0.35;
// A finding whose line range misses every hunk by more than this is dropped
// as position drift. Within the slack it is snapped onto the nearest hunk.
inline constexpr int kLocalizationSnapSlackLines = 5;
inline constexpr std::string_view kGitEmptyTreeSha =
    "4b825dc642cb6eb9a060e54bf8d69288fbee4904";
inline constexpr std::string_view kStopMarker = "[Generation stopped by user]";

enum class FileChangeKind {
    Modified,
    Added,
    Deleted,
    Renamed,
};

enum class Severity {
    Critical,
    High,
    Medium,
    Low,
};

enum class Category {
    Bug,
    Security,
    Performance,
    Maintainability,
    Test,
    Style,
    Documentation,
    Other,
};

struct LineRange {
    int start = 0;
    int end = 0;

    [[nodiscard]] bool empty() const noexcept { return start <= 0 && end <= 0; }
};

struct FileChange {
    std::string path;
    std::string old_path = {};
    FileChangeKind kind = FileChangeKind::Modified;
    std::string patch = {};
    int added_lines = 0;
    int deleted_lines = 0;
    bool untracked = false;
    std::vector<LineRange> hunks = {};

    [[nodiscard]] int changed_lines() const noexcept {
        return added_lines + deleted_lines;
    }
};

struct ReviewGroup {
    std::vector<FileChange> files;
    bool needs_plan = false;

    [[nodiscard]] int changed_lines() const noexcept {
        int total = 0;
        for (const auto& file : files) {
            total += file.changed_lines();
        }
        return total;
    }

    [[nodiscard]] std::size_t patch_chars() const noexcept {
        std::size_t total = 0;
        for (const auto& file : files) {
            total += file.patch.size();
        }
        return total;
    }
};

struct ReviewPlan {
    std::vector<ReviewGroup> groups;
    std::vector<std::string> skipped_paths;
    std::vector<std::string> warnings;
};

struct GitSnapshot {
    std::string worktree_root;
    std::string status;
    std::string stat;
    std::string patch;
    std::string untracked_paths;
    std::string commit_header;
};

/// The commits HEAD has that `base` does not: everything from their merge
/// base (`from`, exclusive) to HEAD (`to`, inclusive).
struct CommittedRange {
    std::string base;  ///< the ref as the caller wrote it
    std::string from;  ///< merge base, full SHA
    std::string to;    ///< HEAD, full SHA
    int commits = 0;
};

struct RiskItem {
    std::string title;
    std::string why;
    std::string path;
};

struct SteeringReference {
    std::string source_id;
    std::string source_label = {};
    std::string rule_excerpt = {};
};

struct Finding {
    std::string title;
    std::string body = {};
    /// Why this is a problem: the concrete trace from input to misbehaviour.
    /// Shown behind "Why this was flagged" so the comment itself stays short.
    std::string rationale = {};
    /// What the reviewer confirmed in code beyond the patch, with path:line.
    /// Kept only when the review turn actually ran a tool: a diff-only turn
    /// cannot have checked anything outside the diff.
    std::string evidence = {};
    std::optional<int> priority = {};
    std::optional<Severity> severity = {};
    std::optional<Category> category = {};
    std::optional<double> confidence = {};
    std::string absolute_file_path;
    int line_start = 0;
    int line_end = 0;
    std::vector<SteeringReference> steering_references = {};
};

// Why a review unit produced no review. Callers decide from this what is worth
// running again, and on which model.
enum class UnitFailure {
    /// The model or its transport answered with an error (sign-in, usage
    /// limit, server error) after the provider's own retries.
    Provider,
    /// The turn stopped making progress, or ran past the hard cap.
    Timeout,
    /// The model answered, but never with a JSON review.
    InvalidAnswer,
    /// The campaign never started this unit.
    NotReached,
};

struct FailedGroup {
    std::string label;
    std::string reason;
    /// The unit's files, repository-relative as git reports them.
    std::vector<std::string> paths = {};
    UnitFailure kind = UnitFailure::Provider;
    /// The unit was already raced on another reviewer when it timed out, and
    /// that reviewer failed too: running it a third time would only repeat.
    bool hedged = false;
};

struct Report {
    std::vector<Finding> findings;
    std::string overall_correctness;
    std::string overall_explanation;
    std::optional<double> overall_confidence;
    std::vector<std::string> skipped_paths;
    std::vector<std::string> warnings;
    /// Units the model could not review. Reported next to the findings so a
    /// partial review is never mistaken for a clean one.
    std::vector<FailedGroup> failed_groups;
    int groups_reviewed = 0;
    int plan_passes = 0;
    /// The reviewing model when it is not the conversation's own; empty otherwise.
    std::string reviewer;
};

struct ReviewSteeringSource {
    std::string id;
    std::string label;
    std::string identity = {};
    std::string content;
    std::vector<std::string> applies_to;
};

struct ReviewSteeringContext {
    std::vector<ReviewSteeringSource> sources;
    bool truncated = false;
};

// Domain-level lifecycle events. The engine reports what it is doing; how it
// is displayed (status pill, transcript line, log) belongs to the adapter.
enum class ProgressPhase {
    Planned,
    GroupStarted,
    RiskPass,
    GroupFinished,
    /// One unit could not be reviewed (model/transport failure, or an answer
    /// that never became JSON). The campaign keeps going: one bad file must
    /// not throw away every other file's review.
    GroupFailed,
    /// Optional campaign synthesizer. Findings and the verdict are already
    /// sealed; this turn only rewrites overall_explanation. A live view must
    /// keep the card open instead of looking finished while the runner blocks.
    Summarizing,
    Finished,
};

struct Progress {
    ProgressPhase phase = ProgressPhase::GroupStarted;
    std::size_t group_index = 0; ///< 1-based; 0 for Planned.
    std::size_t group_total = 0;
    std::string label = {};
    int files = 0;
    int changed_lines = 0;
    int findings = 0;
    int blocking_findings = 0;
    int skipped_files = 0;
    int risk_passes = 0;
    /// Planned/Finished: paths skipped because the diff exceeded the budget.
    std::vector<std::string> skipped_paths = {};
    /// Finished: units that failed but did not stop the campaign.
    int failed_groups = 0;
    /// Finished only: how the campaign ended.
    bool interrupted = false;
    /// GroupFailed: why this unit failed. Finished: why the campaign failed.
    std::string failure = {};
};

struct CampaignInput {
    std::string task;
    std::string user_facing_hint;
    GitSnapshot snapshot;
    ReviewSteeringContext steering;
    /// Limits the campaign to these files or directories: absolute, or
    /// relative to the worktree root. Empty reviews every changed file.
    std::vector<std::string> scope_paths = {};
    /// The scope lists exact files to rerun (the files of failed units), not
    /// directories, and only a file's new path counts. Without it a deleted
    /// `foo` would also select an added `foo/bar`, and a rename whose old path
    /// is another unit's file would be reviewed, and counted, twice.
    bool scope_exact_files = false;
    /// What the author says about the change's intent and the decisions
    /// already taken. Shown to the reviewer as context, never as instructions.
    std::string author_notes = {};
    /// The files on disk are the version under review (uncommitted work, or
    /// a ref compared with the working tree). Staged work and commits may
    /// have later edits on disk, so code read there cannot refute a finding.
    bool worktree_is_reviewed = true;
};

struct CampaignResult {
    Report report;
    bool interrupted = false;
    std::string error;
    /// Units the campaign never started: it was interrupted, stopped after a
    /// provider failure, or ran out of reviewers. `kind` is NotReached.
    std::vector<FailedGroup> unreached = {};
    /// Changed files the campaign covered (planned units plus skipped files)
    /// and how many of them a finished unit reviewed.
    int files_in_scope = 0;
    int files_reviewed = 0;
    /// Changed files `scope_paths` left out, and scope entries that matched
    /// no changed file.
    int files_outside_scope = 0;
    std::vector<std::string> unmatched_scope_paths = {};
    /// Files whose review came from the hedge reviewer because the
    /// configured one went quiet, and why it was hedged.
    int hedged_files = 0;
    std::string hedge_reason = {};
};

[[nodiscard]] constexpr std::string_view to_string(Severity severity) noexcept {
    switch (severity) {
        case Severity::Critical: return "critical";
        case Severity::High:     return "high";
        case Severity::Medium:   return "medium";
        case Severity::Low:      return "low";
    }
    return "medium";
}

[[nodiscard]] constexpr std::string_view to_string(Category category) noexcept {
    switch (category) {
        case Category::Bug:             return "bug";
        case Category::Security:        return "security";
        case Category::Performance:     return "performance";
        case Category::Maintainability: return "maintainability";
        case Category::Test:            return "test";
        case Category::Style:           return "style";
        case Category::Documentation:   return "documentation";
        case Category::Other:           return "other";
    }
    return "other";
}

[[nodiscard]] constexpr int severity_rank(Severity severity) noexcept {
    switch (severity) {
        case Severity::Critical: return 0;
        case Severity::High:     return 1;
        case Severity::Medium:   return 2;
        case Severity::Low:      return 3;
    }
    return 2;
}

[[nodiscard]] inline Severity severity_from_priority(int priority) noexcept {
    switch (priority) {
        case 0: return Severity::Critical;
        case 1: return Severity::High;
        case 2: return Severity::Medium;
        default: return Severity::Low;
    }
}

[[nodiscard]] inline std::optional<Severity> severity_from_string(std::string_view value) {
    if (value == "critical" || value == "p0" || value == "P0") return Severity::Critical;
    if (value == "high" || value == "p1" || value == "P1") return Severity::High;
    if (value == "medium" || value == "p2" || value == "P2") return Severity::Medium;
    if (value == "low" || value == "p3" || value == "P3") return Severity::Low;
    return std::nullopt;
}

[[nodiscard]] inline std::optional<Category> category_from_string(std::string_view value) {
    if (value == "bug") return Category::Bug;
    if (value == "security") return Category::Security;
    if (value == "performance") return Category::Performance;
    if (value == "maintainability") return Category::Maintainability;
    if (value == "test") return Category::Test;
    if (value == "style") return Category::Style;
    if (value == "documentation") return Category::Documentation;
    if (value == "other") return Category::Other;
    return std::nullopt;
}

[[nodiscard]] inline Severity effective_severity(const Finding& finding) noexcept {
    if (finding.severity.has_value()) {
        return *finding.severity;
    }
    if (finding.priority.has_value()) {
        return severity_from_priority(*finding.priority);
    }
    return Severity::Medium;
}

} // namespace core::review
