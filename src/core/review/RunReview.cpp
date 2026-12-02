#include "RunReview.hpp"

#include "Engine.hpp"
#include "Git.hpp"
#include "Prompt.hpp"
#include "Reviewer.hpp"
#include "TurnRunner.hpp"

#include "../agent/Agent.hpp"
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
// limit is generous; past it the cut lands on a word boundary and never inside
// a UTF-8 sequence.
inline constexpr std::size_t kMaxBodyBytes = 1500;
inline constexpr std::size_t kMaxRationaleBytes = 800;

[[nodiscard]] std::string clamp_text(std::string_view text, std::size_t limit) {
    if (text.size() <= limit) return std::string(text);
    std::size_t cut = limit;
    while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) --cut;
    if (const auto space = text.find_last_of(" \n\t", cut); space != std::string_view::npos
        && space > limit / 2) {
        cut = space;
    }
    std::string out(trim_ascii_copy(text.substr(0, cut)));
    out += "...";
    return out;
}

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

void write_review_body(core::utils::JsonWriter& writer, const WorkspaceReview& review) {
    if (!review.repository.empty()) {
        writer.kv_str("repository", review.repository).comma();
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

[[nodiscard]] bool retry_elsewhere(const FailedGroup& group) noexcept {
    return group.kind == UnitFailure::Provider
        || group.kind == UnitFailure::Timeout
        || group.kind == UnitFailure::NotReached;
}

// Fills the review task and the git snapshot for `target`; an error message
// when the target is unknown or git cannot produce it.
[[nodiscard]] std::optional<std::string> collect_target(const GitClient& git,
                                                        std::string_view target,
                                                        std::string_view against_ref,
                                                        CampaignInput& input) {
    std::expected<GitSnapshot, std::string> snapshot;
    if (target == "uncommitted" || target.empty()) {
        snapshot = git.collect_uncommitted();
        input.task = uncommitted_task();
        input.user_facing_hint = "uncommitted changes";
    } else if (target == "staged") {
        snapshot = git.collect_staged();
        input.task = staged_task();
        input.user_facing_hint = "staged changes";
    } else if (target == "against") {
        if (trim_ascii_copy(against_ref).empty()) {
            return "review target 'against' requires a ref";
        }
        snapshot = git.collect_against_ref(against_ref);
        input.task = base_branch_backup_task(against_ref);
        input.user_facing_hint = std::string(against_ref);
    } else {
        return "review target must be uncommitted, staged, or against";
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

[[nodiscard]] CampaignResult run_campaign(
    const std::shared_ptr<core::agent::Agent>& review_agent,
    const CampaignInput& input,
    bool stop_after_provider_failure,
    const std::function<void(const Progress&)>& on_progress,
    const std::function<bool()>& cancellation_requested) {
    Engine engine({
        .runner = std::make_unique<AgentTurnRunner>(review_agent, cancellation_requested),
        .cancellation_requested = cancellation_requested,
        .on_progress = on_progress,
        // Nothing here shows overall_explanation, so the campaign summary
        // would be a serial model turn whose answer is thrown away.
        .summarize = false,
        .stop_after_provider_failure = stop_after_provider_failure,
    });
    return engine.run(input);
}

[[nodiscard]] std::shared_ptr<core::agent::Agent> pointed_at(
    std::shared_ptr<core::agent::Agent> agent,
    const std::filesystem::path& repository) {
    if (!agent) return agent;
    agent->update_session_context([&](core::context::SessionContext& context) {
        (void)context.set_workspace_primary(repository);
    });
    return agent;
}

// The campaigns one review ran: the configured reviewer's and, when that
// reviewer could not do its part, the conversation model's rerun.
struct ReviewRuns {
    std::optional<CampaignResult> primary;
    std::optional<CampaignResult> fallback;
    /// The configured reviewer when it is not the conversation's own model.
    std::string reviewer;
    std::string fallback_reason;
    std::string error;
};

// The units the configured reviewer left for another model: the files of
// every unit it failed at the provider, timed out on, or never reached.
[[nodiscard]] std::vector<std::string> files_to_rerun(const CampaignResult& primary,
                                                      std::string_view reviewer,
                                                      std::string& reason) {
    std::vector<std::string> paths;
    for (const auto* groups : {&primary.report.failed_groups, &primary.unreached}) {
        for (const auto& group : *groups) {
            if (!retry_elsewhere(group)) continue;
            if (reason.empty() && group.kind != UnitFailure::NotReached) {
                reason = std::format("{}: {}", reviewer, group.reason);
            }
            paths.insert(paths.end(), group.paths.begin(), group.paths.end());
        }
    }
    return paths;
}

// The configured reviewer first. When it is a different model and fails at
// its provider (signed out, out of quota), times out, or cannot be reached at
// all, the units it left go to the conversation's own model: the conversation
// is demonstrably working, and a review that cannot run is the one outcome
// the caller cannot act on.
[[nodiscard]] ReviewRuns run_with_fallback(
    const std::shared_ptr<core::agent::Agent>& session_agent,
    const std::filesystem::path& root,
    const CampaignInput& input,
    const std::function<void(const Progress&)>& on_progress,
    const std::function<bool()>& cancellation_requested) {
    ReviewRuns runs;
    auto configured = resolve_reviewer(*session_agent);
    if (configured && configured->label.empty()) {
        auto agent = pointed_at(make_review_agent(*session_agent, *configured), root);
        if (!agent) {
            runs.error = "review requires an active provider";
            return runs;
        }
        runs.primary = run_campaign(agent, input, false, on_progress, cancellation_requested);
        return runs;
    }
    if (configured) {
        runs.reviewer = configured->label;
        if (auto agent = pointed_at(make_review_agent(*session_agent, *configured), root)) {
            runs.primary = run_campaign(agent, input, true, on_progress, cancellation_requested);
        } else {
            runs.fallback_reason = std::format("{} has no provider", configured->label);
        }
    } else {
        runs.fallback_reason = configured.error();
    }

    CampaignInput rerun = input;
    if (runs.primary.has_value()) {
        if (runs.primary->interrupted) return runs;
        auto paths = files_to_rerun(*runs.primary, runs.reviewer, runs.fallback_reason);
        if (paths.empty()) return runs;
        // Worktree-relative, as git reported them, and exact files: the
        // rerun must not pick up anything another unit covered.
        rerun.scope_paths = std::move(paths);
        rerun.scope_exact_files = true;
    }
    if (cancellation_requested && cancellation_requested()) return runs;
    auto agent = pointed_at(
        make_review_agent(*session_agent, conversation_reviewer(*session_agent)), root);
    if (!agent) {
        runs.error = runs.fallback_reason.empty()
            ? std::string("review requires an active provider")
            : runs.fallback_reason;
        return runs;
    }
    runs.fallback = run_campaign(agent, rerun, false, on_progress, cancellation_requested);
    return runs;
}

// One result from the campaigns: the rerun covered exactly the units it was
// handed, so the configured reviewer's entries for them give way to its
// outcome.
void merge_runs(const ReviewRuns& runs,
                const RequestedPaths& requested,
                WorkspaceReview& review) {
    // Coverage and scope come from the campaign that saw every changed file.
    const CampaignResult& whole = runs.primary.has_value() ? *runs.primary : *runs.fallback;
    review.skipped_paths = whole.report.skipped_paths;
    review.files_in_scope = whole.files_in_scope;
    review.files_outside_scope = whole.files_outside_scope;
    review.unmatched_paths = requested.as_written(whole.unmatched_scope_paths);

    Report merged;
    bool interrupted = false;
    if (runs.primary.has_value()) {
        merged.findings = runs.primary->report.findings;
        for (const auto* groups : {&runs.primary->report.failed_groups, &runs.primary->unreached}) {
            for (const auto& group : *groups) {
                if (runs.fallback.has_value() && retry_elsewhere(group)) continue;
                merged.failed_groups.push_back(group);
            }
        }
        review.files_reviewed = runs.primary->files_reviewed;
        interrupted = runs.primary->interrupted;
    }
    if (runs.fallback.has_value()) {
        const auto& fallback = *runs.fallback;
        merged.findings.insert(merged.findings.end(),
                               fallback.report.findings.begin(),
                               fallback.report.findings.end());
        merged.failed_groups.insert(merged.failed_groups.end(),
                                    fallback.report.failed_groups.begin(),
                                    fallback.report.failed_groups.end());
        merged.failed_groups.insert(merged.failed_groups.end(),
                                    fallback.unreached.begin(),
                                    fallback.unreached.end());
        review.files_reviewed += fallback.files_reviewed;
        review.fallback_files = fallback.files_in_scope;
        review.fallback_reason = runs.fallback_reason;
        interrupted = interrupted || fallback.interrupted;
    }

    review.findings = classify_findings(merged);
    review.findings.incomplete = !merged.failed_groups.empty() || !review.skipped_paths.empty();
    review.failed_groups = std::move(merged.failed_groups);

    if (interrupted) {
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
    if (auto error = collect_target(git, target, against_ref, input)) {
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

    auto runs = run_with_fallback(session_agent, root, input, on_progress, cancellation_requested);
    review.reviewer = runs.reviewer;
    if (runs.fallback.has_value()) {
        review.fallback_reviewer = std::format("{} · {}",
                                               session_agent->get_active_provider_name(),
                                               session_agent->get_active_model_name());
    }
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
