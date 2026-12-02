#include "Fallback.hpp"

#include "Engine.hpp"
#include "Findings.hpp"
#include "Reviewer.hpp"
#include "TurnRunner.hpp"

#include "../agent/Agent.hpp"

#include <algorithm>
#include <format>
#include <utility>
#include <vector>

namespace core::review {
namespace {

// Failures another model can fix: the reviewer's account or connection, not
// the unit. An answer the reviewer gave but got wrong stays its own.
[[nodiscard]] bool retry_elsewhere(const FailedGroup& group) noexcept {
    return group.kind == UnitFailure::Provider
        || group.kind == UnitFailure::Timeout
        || group.kind == UnitFailure::NotReached;
}

[[nodiscard]] CampaignResult run_campaign(const std::shared_ptr<core::agent::Agent>& review_agent,
                                          const CampaignInput& input,
                                          bool stop_after_provider_failure,
                                          const ReviewRunOptions& options) {
    Engine engine({
        .runner = std::make_unique<AgentTurnRunner>(review_agent, options.cancellation_requested),
        .cancellation_requested = options.cancellation_requested,
        .on_progress = options.on_progress,
        .summarize = options.summarize,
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

// The files of every unit the configured reviewer failed at the provider,
// timed out on, or never reached; `reason` gets the first real failure.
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

[[nodiscard]] bool cancelled(const ReviewRunOptions& options) {
    return options.cancellation_requested && options.cancellation_requested();
}

} // namespace

ReviewRuns run_with_fallback(const std::shared_ptr<core::agent::Agent>& session_agent,
                             const std::filesystem::path& root,
                             const CampaignInput& input,
                             const ReviewRunOptions& options) {
    ReviewRuns runs;
    if (!session_agent) {
        runs.error = "review requires an active agent";
        return runs;
    }
    auto configured = resolve_reviewer(*session_agent);
    if (configured && configured->label.empty()) {
        auto agent = pointed_at(make_review_agent(*session_agent, *configured), root);
        if (!agent) {
            runs.error = "review requires an active provider";
            return runs;
        }
        runs.primary = run_campaign(agent, input, false, options);
        return runs;
    }
    if (configured) {
        runs.reviewer = configured->label;
        if (auto agent = pointed_at(make_review_agent(*session_agent, *configured), root)) {
            runs.primary = run_campaign(agent, input, true, options);
        } else {
            runs.fallback_reason = std::format("{} has no provider", configured->label);
        }
    } else {
        runs.fallback_reason = configured.error();
    }

    CampaignInput rerun = input;
    std::size_t rerun_files = 0;
    if (runs.primary.has_value()) {
        if (runs.primary->interrupted) return runs;
        auto paths = files_to_rerun(*runs.primary, runs.reviewer, runs.fallback_reason);
        if (paths.empty()) return runs;
        rerun_files = paths.size();
        // Worktree-relative, as git reported them, and exact files: the
        // rerun must not pick up anything another unit covered.
        rerun.scope_paths = std::move(paths);
        rerun.scope_exact_files = true;
    }
    if (cancelled(options)) {
        // Stopped before the rerun: what the reviewer left is unreviewed
        // because of the stop, which callers report as an interruption.
        if (runs.primary.has_value()) {
            runs.primary->interrupted = true;
        } else {
            runs.error = "review was interrupted";
        }
        return runs;
    }
    auto agent = pointed_at(
        make_review_agent(*session_agent, conversation_reviewer(*session_agent)), root);
    if (!agent) {
        runs.error = runs.fallback_reason.empty()
            ? std::string("review requires an active provider")
            : runs.fallback_reason;
        return runs;
    }
    runs.fallback_reviewer = std::format("{} · {}",
                                         session_agent->get_active_provider_name(),
                                         session_agent->get_active_model_name());
    if (options.on_fallback) {
        options.on_fallback(FallbackNotice{
            .files = rerun_files,
            .reviewer = runs.reviewer,
            .fallback_reviewer = runs.fallback_reviewer,
            .reason = runs.fallback_reason,
        });
    }
    runs.fallback = run_campaign(agent, rerun, false, options);
    return runs;
}

Report merged_report(const ReviewRuns& runs) {
    // A campaign's report with the units it never reached listed as failed
    // and, unless @p keep_retried, without the units the rerun took over:
    // their failure is no longer the outcome. The review notes follow the
    // list, since /review shows failures only there.
    const auto outcome = [](const CampaignResult& campaign, bool keep_retried) {
        Report report = campaign.report;
        report.failed_groups.clear();
        for (const auto& group : campaign.report.failed_groups) {
            if (keep_retried || !retry_elsewhere(group)) {
                report.failed_groups.push_back(group);
            } else {
                std::erase(report.warnings, failure_warning(group));
            }
        }
        for (const auto& group : campaign.unreached) {
            if (!keep_retried && retry_elsewhere(group)) continue;
            report.failed_groups.push_back(group);
            report.warnings.push_back(failure_warning(group));
        }
        // The explanation counted the failures the rerun took over too.
        const auto& failed = campaign.report.failed_groups;
        if (const auto sentence = failed_groups_sentence(failed.size());
            !failed.empty() && report.overall_explanation.ends_with(sentence)) {
            report.overall_explanation.resize(report.overall_explanation.size() - sentence.size());
            const auto still_failed = static_cast<std::size_t>(std::ranges::count_if(
                failed, [&](const FailedGroup& group) { return keep_retried || !retry_elsewhere(group); }));
            if (still_failed > 0) report.overall_explanation += failed_groups_sentence(still_failed);
        }
        return report;
    };
    const bool reran = runs.fallback.has_value();
    if (!runs.primary.has_value()) return outcome(*runs.fallback, true);
    Report primary = outcome(*runs.primary, !reran);
    if (!reran) return primary;
    return combine_reports(primary, outcome(*runs.fallback, true));
}

} // namespace core::review
