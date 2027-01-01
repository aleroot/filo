#include "Fallback.hpp"

#include "Engine.hpp"
#include "Findings.hpp"
#include "Reviewer.hpp"
#include "TurnRunner.hpp"

#include "../agent/Agent.hpp"
#include "../config/ConfigManager.hpp"
#include "../llm/routing/ModelChainHealth.hpp"
#include "../llm/routing/ModelChainWalk.hpp"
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

// Another model can review any unit this one could not: its account or
// connection failed, or it never gave a review even when asked again. A unit
// already raced on the conversation's model when it went quiet failed there
// too, so it is not run a third time.
[[nodiscard]] bool retry_elsewhere(const FailedGroup& group) noexcept {
    return !group.hedged;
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

// The files of every unit @p campaign failed or never reached that another
// model should take; `reason` gets its first real failure.
[[nodiscard]] std::vector<std::string> files_to_rerun(const CampaignResult& campaign, std::string& reason) {
    std::vector<std::string> paths;
    for (const auto* groups : {&campaign.report.failed_groups, &campaign.unreached}) {
        for (const auto& group : *groups) {
            if (!retry_elsewhere(group)) continue;
            if (reason.empty() && group.kind != UnitFailure::NotReached) reason = group.reason;
            paths.insert(paths.end(), group.paths.begin(), group.paths.end());
        }
    }
    return paths;
}

} // namespace

std::string ReviewRuns::reviewed_by() const {
    if (!taken_over() && files_taken_over() == 0) return reviewer;
    std::vector<std::string> names;
    const auto add = [&names](const std::string& name) {
        if (!name.empty() && std::ranges::find(names, name) == names.end()) names.push_back(name);
    };
    for (const auto& campaign : campaigns) {
        if (campaign.result.files_reviewed > campaign.result.hedged_files) add(campaign.reviewer);
        if (campaign.result.hedged_files > 0) add(conversation);
    }
    // Nobody finished a file: name who tried.
    if (names.empty()) std::ranges::for_each(campaigns, add, &ReviewCampaign::reviewer);
    std::string text;
    for (const auto& name : names) core::utils::str::append_separated(text, name, " + ");
    return text;
}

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
    const auto& config = core::config::ConfigManager::get_instance().get_config();
    auto chain = options.reviewer
        ? requested_reviewer(config, *options.reviewer, session_provider, session_model)
        : reviewer_chain(config, session_provider, session_model, core::llm::routing::model_chain_cooldowns());
    if (!chain.candidates.empty() && chain.candidates.front().usable()) {
        runs.reviewer = reviewer_label(selection_of(chain.candidates.front()),
                                       session_provider, session_model);
    }
    runs.conversation = conversation_label(*session_agent);

    // Each reviewer of the chain reviews what the one before left: every
    // unit at first, then the files of the units it failed at the provider,
    // timed out on or never reached.
    CampaignInput remaining = input;
    std::size_t remaining_files = 0;  // 0 = every file of the input
    const auto review_on = [&](const core::llm::routing::ChainTurn& turn) {
        using core::llm::routing::ChainAttempt;
        const auto& candidate = turn.candidate;
        auto reviewer = acquire_reviewer(*session_agent, candidate);
        if (!reviewer) return ChainAttempt::unavailable(reviewer.error());
        auto agent = pointed_at(make_review_agent(*session_agent, *reviewer), root);
        if (!agent) return ChainAttempt::unavailable("it has no provider");
        if (turn.falling_back && options.on_fallback) {
            options.on_fallback(FallbackNotice{
                .files = remaining_files,
                .reviewer = runs.campaigns.empty() ? runs.reviewer : runs.campaigns.back().reviewer,
                .fallback_reviewer = candidate.label(),
                .reason = turn.why,
            });
        }
        // Units a reviewer goes quiet on are raced on the conversation's
        // model, which is then named for them. A reviewer with nobody after
        // it keeps going past a provider failure, since nobody could take
        // over. Each turn reports its own rate limit as it ends (observing),
        // so later units of this campaign already see the cooldown.
        runs.campaigns.push_back(ReviewCampaign{
            .reviewer = candidate.label(),
            .first_choice = !turn.falling_back,
            .result = run_campaign(agent, remaining, turn.has_successor, options,
                                   options.reviewer
                                       ? Engine::HedgeRunnerFactory{}
                                       : hedge_factory(session_agent, root),
                                   reviewer->selection.effort,
                                   candidate.conversation ? std::string() : candidate.label(),
                                   observing(candidate.provider)),
        });
        const auto& ran = runs.campaigns.back().result;
        if (ran.interrupted) return ChainAttempt::done();
        std::string reason;
        auto paths = files_to_rerun(ran, reason);
        if (paths.empty()) return ChainAttempt::done();
        remaining_files = paths.size();
        // Worktree-relative, as git reported them, and exact files: the
        // rerun must not pick up anything another unit covered.
        remaining.scope_paths = std::move(paths);
        remaining.scope_exact_files = true;
        return ChainAttempt::hand_off(std::move(reason));
    };
    const auto walk = core::llm::routing::walk_model_chain(std::move(chain), review_on,
                                                           options.cancellation_requested);

    if (runs.campaigns.empty()) {
        runs.error = walk.interrupted ? std::string("review was interrupted")
            : walk.passed_over().empty() ? std::string("review requires an active provider")
            : walk.passed_over();
        return runs;
    }
    // Stopped before the rerun: what the reviewer left is unreviewed because
    // of the stop, which callers report as an interruption.
    if (walk.interrupted) runs.campaigns.back().result.interrupted = true;
    runs.fallback_reason = walk.passed_over();
    for (const auto& campaign : runs.campaigns) {
        if (campaign.first_choice) continue;
        core::utils::str::append_separated(runs.fallback_reviewer, campaign.reviewer, ", then ");
    }
    if (runs.fallback_reviewer.empty() && runs.campaigns.front().result.hedged_files > 0) {
        runs.fallback_reviewer = runs.conversation;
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
