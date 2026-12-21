#include "Fallback.hpp"

#include "Engine.hpp"
#include "Findings.hpp"
#include "Reviewer.hpp"
#include "TurnRunner.hpp"

#include "../agent/Agent.hpp"
#include "../config/ConfigManager.hpp"
#include "../llm/routing/ModelChainHealth.hpp"
#include "../utils/StringUtils.hpp"

#include <algorithm>
#include <cstddef>
#include <format>
#include <functional>
#include <ranges>
#include <utility>
#include <vector>

namespace core::review {
namespace {

// Failures another model can fix: the reviewer's account or connection, not
// the unit. An answer the reviewer gave but got wrong stays its own.
// A unit already raced on the conversation's model when it went quiet failed
// there too, so it is not run a third time.
[[nodiscard]] bool retry_elsewhere(const FailedGroup& group) noexcept {
    if (group.hedged) return false;
    return group.kind == UnitFailure::Provider
        || group.kind == UnitFailure::Timeout
        || group.kind == UnitFailure::NotReached;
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

// Feeds every turn's rate-limit state into the model-chain cooldowns, so a
// provider out of quota is passed over by the next review or task.
[[nodiscard]] AgentTurnRunner::TurnObserver observing(std::string provider) {
    return [provider = std::move(provider)](const core::agent::Agent& agent) {
        core::llm::routing::observe_model_chain_provider(provider, agent.last_turn_rate_limit());
    };
}

// Runs a unit whose review turn went quiet on the conversation's own model,
// over a connection of its own, while the quiet turn keeps running.
[[nodiscard]] Engine::HedgeRunnerFactory
hedge_factory(std::shared_ptr<core::agent::Agent> session_agent, std::filesystem::path root) {
    return [session_agent = std::move(session_agent), root = std::move(root)](
               std::function<bool()> stop) -> std::unique_ptr<TurnRunner> {
        // A provider that cannot fork serves one request at a time and has
        // one cancel flag: a hedge on it would queue behind the quiet turn,
        // and stopping either would stop both.
        auto reviewer = conversation_reviewer(*session_agent);
        if (!reviewer.provider || reviewer.provider == session_agent->get_provider()) return {};
        auto agent = pointed_at(make_review_agent(*session_agent, reviewer), root);
        if (!agent) return {};
        return std::make_unique<AgentTurnRunner>(std::move(agent), std::move(stop), TurnTimeouts{},
                                                 observing(reviewer.selection.provider));
    };
}

[[nodiscard]] CampaignResult run_campaign(const std::shared_ptr<core::agent::Agent>& review_agent,
                                          const CampaignInput& input,
                                          bool stop_after_provider_failure,
                                          const ReviewRunOptions& options,
                                          Engine::HedgeRunnerFactory make_hedge_runner,
                                          std::string effort,
                                          std::string hedge_label,
                                          AgentTurnRunner::TurnObserver on_turn_end) {
    Engine engine({
        .runner = std::make_unique<AgentTurnRunner>(review_agent, options.cancellation_requested,
                                                    TurnTimeouts{}, std::move(on_turn_end)),
        .cancellation_requested = options.cancellation_requested,
        .on_progress = options.on_progress,
        .summarize = options.summarize,
        .stop_after_provider_failure = stop_after_provider_failure,
        .make_hedge_runner = std::move(make_hedge_runner),
        .hedge_label = std::move(hedge_label),
        .effort = std::move(effort),
    });
    return engine.run(input);
}

[[nodiscard]] std::string conversation_label(const core::agent::Agent& session_agent) {
    return std::format("{} · {}",
                       session_agent.get_active_provider_name(),
                       session_agent.get_active_model_name());
}

// The files of every unit @p campaign failed at the provider, timed out on,
// or never reached; `reason` gets its first real failure.
[[nodiscard]] std::vector<std::string> files_to_rerun(const CampaignResult& campaign,
                                                      std::string_view reviewer,
                                                      std::string& reason) {
    std::vector<std::string> paths;
    for (const auto* groups : {&campaign.report.failed_groups, &campaign.unreached}) {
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

// Whether a candidate that can take over now follows @p index: a reviewer
// with none after it keeps going past a provider failure, since nobody
// could take over.
[[nodiscard]] bool has_successor(const core::config::ModelChain& chain, std::size_t index) {
    return std::ranges::any_of(chain.candidates | std::views::drop(static_cast<std::ptrdiff_t>(index) + 1),
                               [](const core::config::ModelCandidate& candidate) {
                                   return core::llm::routing::model_chain_skip_reason(candidate).empty();
                               });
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
    const auto [session_provider, session_model] = reviewed_conversation(*session_agent);
    const auto chain = reviewer_chain(core::config::ConfigManager::get_instance().get_config(),
                                      session_provider, session_model,
                                      core::llm::routing::model_chain_cooldowns());
    if (!chain.candidates.empty() && chain.candidates.front().usable()) {
        runs.reviewer = reviewer_label(selection_of(chain.candidates.front()),
                                       session_provider, session_model);
    }

    CampaignInput remaining = input;
    std::size_t remaining_files = 0;  // 0 = every file of the input
    std::string reason;               // why the reviewer before gave up
    for (std::size_t index = 0; index < chain.candidates.size(); ++index) {
        const auto& candidate = chain.candidates[index];
        // Asked again for every reviewer: the one before may just have run
        // its provider out of quota, which the chain resolved before it ran
        // could not know.
        if (const auto skip = core::llm::routing::model_chain_skip_reason(candidate); !skip.empty()) {
            core::utils::str::append_separated(reason, skip, "; ");
            continue;
        }
        if (cancelled(options)) {
            // Stopped before the rerun: what the reviewer left is unreviewed
            // because of the stop, which callers report as an interruption.
            if (runs.campaigns.empty()) {
                runs.error = "review was interrupted";
            } else {
                runs.campaigns.back().result.interrupted = true;
            }
            return runs;
        }
        auto reviewer = acquire_reviewer(*session_agent, candidate);
        if (!reviewer) {
            core::utils::str::append_separated(reason, reviewer.error(), "; ");
            continue;
        }
        auto agent = pointed_at(make_review_agent(*session_agent, *reviewer), root);
        if (!agent) {
            core::utils::str::append_separated(
                reason, std::format("{} has no provider", candidate.label()), "; ");
            continue;
        }
        if (index > 0) {
            core::utils::str::append_separated(runs.fallback_reason, reason, "; ");
            if (options.on_fallback) {
                options.on_fallback(FallbackNotice{
                    .files = remaining_files,
                    .reviewer = runs.campaigns.empty() ? runs.reviewer : runs.campaigns.back().reviewer,
                    .fallback_reviewer = candidate.label(),
                    .reason = reason,
                });
            }
        }
        reason.clear();
        // Units a reviewer goes quiet on are raced on the conversation's
        // model, which is then named for them.
        runs.campaigns.push_back(ReviewCampaign{
            .reviewer = candidate.label(),
            .first_choice = index == 0,
            .result = run_campaign(agent, remaining, has_successor(chain, index), options,
                                   hedge_factory(session_agent, root), reviewer->selection.effort,
                                   candidate.conversation ? std::string() : candidate.label(),
                                   observing(candidate.provider)),
        });
        const auto& ran = runs.campaigns.back();
        if (ran.result.interrupted) break;
        auto paths = files_to_rerun(ran.result, ran.reviewer, reason);
        if (paths.empty()) break;
        remaining_files = paths.size();
        // Worktree-relative, as git reported them, and exact files: the
        // rerun must not pick up anything another unit covered.
        remaining.scope_paths = std::move(paths);
        remaining.scope_exact_files = true;
    }

    if (runs.campaigns.empty()) {
        runs.error = reason.empty() ? std::string("review requires an active provider") : reason;
        return runs;
    }
    for (const auto& campaign : runs.campaigns) {
        if (campaign.first_choice) continue;
        core::utils::str::append_separated(runs.fallback_reviewer, campaign.reviewer, ", then ");
    }
    if (runs.fallback_reviewer.empty() && runs.campaigns.front().result.hedged_files > 0) {
        runs.fallback_reviewer = conversation_label(*session_agent);
    }
    return runs;
}

Report merged_report(const ReviewRuns& runs) {
    // A campaign's report with the units it never reached listed as failed
    // and, unless @p keep_retried, without the units the next one took over:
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
    const auto& campaigns = runs.campaigns;
    // Each campaign but the last handed its retried failures to the next.
    Report merged = outcome(campaigns.front().result, campaigns.size() == 1);
    for (std::size_t i = 1; i < campaigns.size(); ++i) {
        merged = combine_reports(merged, outcome(campaigns[i].result, i + 1 == campaigns.size()));
    }
    return merged;
}

} // namespace core::review
