#include "RunReview.hpp"

#include "Fallback.hpp"
#include "Findings.hpp"
#include "Git.hpp"
#include "Prompt.hpp"
#include "ReviewSteering.hpp"

#include "../agent/Agent.hpp"
#include "../context/SteeringLoader.hpp"
#include "../utils/JsonWriter.hpp"
#include "../utils/StringUtils.hpp"

#include <algorithm>
#include <expected>
#include <filesystem>
#include <format>
#include <optional>
#include <span>
#include <system_error>
#include <utility>

namespace core::review {
namespace {

using core::utils::str::trim_ascii_copy;

[[nodiscard]] bool has_diff(const GitSnapshot& snapshot) {
    return !trim_ascii_copy(snapshot.patch).empty()
        || !trim_ascii_copy(snapshot.untracked_paths).empty()
        || !trim_ascii_copy(snapshot.stat).empty()
        || !trim_ascii_copy(snapshot.status).empty();
}

// A finding's body carries the suggested fix in its last sentences, so the
// limit is generous.
inline constexpr std::size_t kMaxBodyBytes = 1500;
inline constexpr std::size_t kMaxRationaleBytes = 800;

// A finding path relative to the repository the caller works in: the
// model's own read/edit tools resolve relative paths against that root, and
// the absolute prefix was the largest repeated cost in a result. A path
// outside the repository stays absolute.
[[nodiscard]] std::string repository_relative(std::string_view path,
                                              std::string_view repository) {
    if (path.empty() || repository.empty()) return std::string(path);
    namespace fs = std::filesystem;
    const fs::path absolute(std::string{path});
    if (!absolute.is_absolute()) return std::string(path);
    const auto relative = absolute.lexically_relative(fs::path(std::string(repository)));
    const std::string text = relative.generic_string();
    if (text.empty() || text == "." || text == ".." || text.starts_with("../")) {
        return std::string(path);
    }
    return text;
}

void write_finding(core::utils::JsonWriter& writer,
                   const Finding& finding,
                   std::string_view repository) {
    auto object = writer.object();
    writer.kv_str("title", finding.title).comma();
    writer.kv_str("severity", std::string(to_string(effective_severity(finding)))).comma();
    writer.kv_str("category", finding.category.has_value()
                                 ? std::string(to_string(*finding.category))
                                 : std::string("unset"))
        .comma();
    writer.kv_str("path", repository_relative(finding.absolute_file_path, repository)).comma();
    writer.kv_num("line_start", finding.line_start).comma();
    writer.kv_num("line_end", finding.line_end).comma();
    writer.kv_str("body", clamp_text(finding.body, kMaxBodyBytes));
    if (!finding.rationale.empty()) {
        writer.comma().kv_str("rationale", clamp_text(finding.rationale, kMaxRationaleBytes));
    }
}

void write_finding_array(core::utils::JsonWriter& writer,
                         const std::vector<Finding>& findings,
                         std::string_view repository) {
    auto array = writer.array();
    for (std::size_t i = 0; i < findings.size(); ++i) {
        if (i != 0) writer.comma();
        write_finding(writer, findings[i], repository);
    }
}

void write_string_array(core::utils::JsonWriter& writer, const std::vector<std::string>& values) {
    auto array = writer.array();
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) writer.comma();
        writer.str(values[i]);
    }
}

struct UnreviewedEntry {
    std::string units;
    std::string reason;
};

// Units that share a reason are listed once: a reviewer whose account ran
// out of quota fails every unit with the same message, and repeating it per
// unit once filled most of a result.
[[nodiscard]] std::vector<UnreviewedEntry> unreviewed_entries(const WorkspaceReview& review) {
    std::vector<UnreviewedEntry> entries;
    const auto add = [&entries](std::string_view unit, std::string_view reason) {
        const std::string clamped = clamp_text(reason, 300);
        for (auto& entry : entries) {
            if (entry.reason != clamped) continue;
            entry.units += "; ";
            entry.units += unit;
            return;
        }
        entries.push_back({std::string(unit), clamped});
    };
    for (const auto& group : review.failed_groups) add(group.label, group.reason);
    for (const auto& path : review.skipped_paths) {
        add(path, "its diff is larger than one review unit can hold; review it by hand or split the change");
    }
    return entries;
}

[[nodiscard]] std::string_view short_sha(std::string_view sha) noexcept {
    return sha.substr(0, std::min<std::size_t>(sha.size(), 12));
}

void write_review_body(core::utils::JsonWriter& writer, const WorkspaceReview& review) {
    if (!review.repository.empty()) {
        writer.kv_str("repository", review.repository).comma();
    }
    if (review.range.has_value()) {
        writer.key("commits");
        {
            auto object = writer.object();
            writer.kv_str("base", review.range->base).comma();
            writer.kv_num("count", review.range->commits).comma();
            writer.kv_str("from", short_sha(review.range->from)).comma();
            writer.kv_str("to", short_sha(review.range->to));
        }
        writer.comma();
    }
    if (!review.reviewer.empty()) {
        writer.kv_str("reviewer", review.reviewer).comma();
    }
    if (review.fallback_files > 0) {
        writer.key("fallback");
        {
            auto object = writer.object();
            writer.kv_num("files", review.fallback_files).comma();
            writer.kv_str("reviewer", review.fallback_reviewer).comma();
            writer.kv_str("reason", clamp_text(review.fallback_reason, 300));
        }
        writer.comma();
    }
    writer.kv_bool("empty", review.empty).comma();
    writer.kv_bool("incomplete", review.findings.incomplete).comma();
    writer.kv_num("files_changed", review.files_in_scope).comma();
    writer.kv_num("files_reviewed", review.files_reviewed).comma();
    if (review.files_outside_scope > 0) {
        writer.kv_num("files_outside_paths", review.files_outside_scope).comma();
    }
    if (!review.unmatched_paths.empty()) {
        writer.key("unmatched_paths");
        write_string_array(writer, review.unmatched_paths);
        writer.comma();
    }
    writer.kv_num("blocking_count", static_cast<int>(review.findings.blocking.size())).comma();
    writer.kv_num("follow_up_count", static_cast<int>(review.findings.follow_ups.size())).comma();
    writer.key("blocking");
    write_finding_array(writer, review.findings.blocking, review.repository);
    writer.comma().key("follow_ups");
    write_finding_array(writer, review.findings.follow_ups, review.repository);
    const auto unreviewed = unreviewed_entries(review);
    if (unreviewed.empty()) return;
    writer.comma().key("unreviewed");
    auto array = writer.array();
    for (std::size_t i = 0; i < unreviewed.size(); ++i) {
        if (i != 0) writer.comma();
        auto object = writer.object();
        writer.kv_str("unit", unreviewed[i].units).comma();
        writer.kv_str("reason", unreviewed[i].reason);
    }
}

// Fills the review task and the git snapshot for `target`, and `range` for a
// committed range; an error message when the target is unknown or git cannot
// produce it.
[[nodiscard]] std::optional<std::string> collect_target(const GitClient& git,
                                                        std::string_view target,
                                                        std::string_view against_ref,
                                                        CampaignInput& input,
                                                        std::optional<CommittedRange>& range) {
    std::expected<GitSnapshot, std::string> snapshot;
    if (target == "uncommitted" || target.empty()) {
        snapshot = git.collect_uncommitted();
        input.task = uncommitted_task();
        input.user_facing_hint = "uncommitted changes";
    } else if (target == "staged") {
        snapshot = git.collect_staged();
        input.task = staged_task();
        input.worktree_is_reviewed = false;
        input.user_facing_hint = "staged changes";
    } else if (target == "against") {
        if (trim_ascii_copy(against_ref).empty()) {
            return "review target 'against' requires a ref";
        }
        snapshot = git.collect_against_ref(against_ref);
        // The diff is collected here; the backup task would have the
        // reviewer look for a merge base and run git itself.
        input.task = against_ref_task(against_ref);
        input.user_facing_hint = std::string(against_ref);
    } else if (target == "commits") {
        auto resolved = git.resolve_committed_range(against_ref);
        if (!resolved.has_value()) return resolved.error();
        snapshot = git.collect_range(*resolved);
        input.task = committed_range_task(*resolved);
        input.user_facing_hint = std::format("commits since {}", resolved->base);
        input.worktree_is_reviewed = false;
        range = std::move(*resolved);
    } else {
        return "review target must be uncommitted, staged, against, or commits";
    }
    if (!snapshot.has_value()) return snapshot.error();
    input.snapshot = std::move(*snapshot);
    return std::nullopt;
}

// Scope entries the caller wrote, turned absolute for the engine (a relative
// entry is relative to the repository, which may sit below the worktree
// root), remembering how each was written so unmatched ones are reported in
// the caller's own words.
class RequestedPaths {
public:
    RequestedPaths(std::span<const std::string> paths, const std::filesystem::path& root) {
        for (const auto& path : paths) {
            std::string written = trim_ascii_copy(path);
            if (written.empty()) continue;
            const std::filesystem::path candidate(written);
            auto absolute = (candidate.is_absolute() ? candidate : root / candidate)
                                .lexically_normal()
                                .string();
            entries_.emplace_back(std::move(absolute), std::move(written));
        }
    }

    [[nodiscard]] std::vector<std::string> absolute() const {
        std::vector<std::string> out;
        out.reserve(entries_.size());
        for (const auto& entry : entries_) out.push_back(entry.first);
        return out;
    }

    [[nodiscard]] std::vector<std::string> as_written(const std::vector<std::string>& absolute) const {
        std::vector<std::string> out;
        out.reserve(absolute.size());
        for (const auto& path : absolute) {
            const auto it = std::ranges::find(entries_, path, &Entry::first);
            out.push_back(it != entries_.end() ? it->second : path);
        }
        return out;
    }

private:
    using Entry = std::pair<std::string, std::string>;  // absolute, as written
    std::vector<Entry> entries_;
};

// One result from the campaigns: coverage and scope from the campaign that
// saw every changed file, outcomes from both.
void merge_runs(const ReviewRuns& runs,
                const RequestedPaths& requested,
                WorkspaceReview& review) {
    const CampaignResult& whole = runs.primary.has_value() ? *runs.primary : *runs.fallback;
    review.skipped_paths = whole.report.skipped_paths;
    review.files_in_scope = whole.files_in_scope;
    review.files_outside_scope = whole.files_outside_scope;
    review.unmatched_paths = requested.as_written(whole.unmatched_scope_paths);

    for (const auto* run : {&runs.primary, &runs.fallback}) {
        if (run->has_value()) review.files_reviewed += (*run)->files_reviewed;
    }
    review.fallback_files = runs.files_taken_over();
    if (runs.fallback.has_value() || review.fallback_files > 0) {
        review.fallback_reviewer = runs.fallback_reviewer;
        review.fallback_reason = runs.fallback_reason;
        // Only hedged units: the reason is why the reviewer went quiet.
        if (review.fallback_reason.empty() && runs.primary.has_value()) {
            review.fallback_reason = runs.primary->hedge_reason;
        }
    }

    Report merged = merged_report(runs);
    review.findings = classify_findings(merged);
    review.findings.incomplete = !merged.failed_groups.empty() || !review.skipped_paths.empty();
    review.failed_groups = std::move(merged.failed_groups);

    if (runs.interrupted()) {
        review.error = "review was interrupted";
    } else if (review.files_reviewed == 0 && !review.failed_groups.empty()) {
        review.error = review.failed_groups.front().reason;
    } else {
        review.ok = true;
    }
}

} // namespace

WorkspaceReview review_workspace(
    const std::shared_ptr<core::agent::Agent>& session_agent,
    const std::filesystem::path& repository,
    std::string_view target,
    std::string_view against_ref,
    const std::function<void(const Progress&)>& on_progress,
    const std::function<bool()>& cancellation_requested,
    const ReviewRequest& request) {
    WorkspaceReview review;
    if (!session_agent) {
        review.error = "review requires an active agent";
        return review;
    }
    if (repository.empty()) {
        review.error = "review requires a repository";
        return review;
    }
    if (cancellation_requested && cancellation_requested()) {
        review.error = "review was interrupted";
        return review;
    }

    const GitClient git(repository);
    std::string git_error;
    if (!git.is_repository(&git_error)) {
        review.error = git_error.empty() ? "not a git repository" : git_error;
        return review;
    }

    CampaignInput input;
    if (auto error = collect_target(git, target, against_ref, input, review.range)) {
        review.error = std::move(*error);
        return review;
    }
    if (!has_diff(input.snapshot)) {
        review.ok = true;
        review.empty = true;
        return review;
    }

    // One spelling of the repository for scoping and for the paths the
    // result reports: git reports the worktree through resolved symlinks.
    std::error_code canonical_error;
    std::filesystem::path root = std::filesystem::weakly_canonical(repository, canonical_error);
    if (canonical_error || root.empty()) root = repository;
    review.repository = root.string();

    const RequestedPaths requested(request.paths, root);
    input.scope_paths = requested.absolute();
    input.author_notes = request.notes;
    // The project's instructions, scoped to the paths each unit changes, as
    // /review loads them: the reviewer's system prompt carries none.
    const auto workspace = session_agent->workspace_snapshot();
    input.steering = load_review_steering_guidance(
        input.snapshot,
        core::context::collect_steering_roots(repository, workspace.additional()),
        session_agent->session_context_snapshot().steering_policy);

    const auto runs = run_with_fallback(session_agent, root, input, {
        .on_progress = on_progress,
        .cancellation_requested = cancellation_requested,
        // Nothing here shows overall_explanation, so the campaign summary
        // would be a serial model turn whose answer is thrown away.
        .summarize = false,
    });
    review.reviewer = runs.reviewer;
    if (!runs.primary.has_value() && !runs.fallback.has_value()) {
        review.error = runs.error.empty() ? std::string("review was interrupted") : runs.error;
        return review;
    }
    merge_runs(runs, requested, review);
    return review;
}

std::string render_review_json(const WorkspaceReview& review) {
    core::utils::JsonWriter writer(1024);
    {
        auto root = writer.object();
        const bool has_findings =
            !review.findings.blocking.empty() || !review.findings.follow_ups.empty();
        writer.kv_bool("ok", review.ok).comma();
        if (!review.ok) {
            writer.kv_str("error", review.error);
        }
        // An interrupted or failed campaign still reports what the finished
        // units found, what they covered, and which units it never reached;
        // dropping any of it would pass a partial review off as a bare error.
        if (review.ok || has_findings || !review.failed_groups.empty()
            || !review.skipped_paths.empty() || review.files_reviewed > 0) {
            if (!review.ok) writer.comma();
            write_review_body(writer, review);
        }
    }
    return std::move(writer).take();
}

} // namespace core::review
