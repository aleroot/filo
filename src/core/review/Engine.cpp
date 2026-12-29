#include "Engine.hpp"

#include "Findings.hpp"
#include "MergePolicy.hpp"
#include "Prompt.hpp"
#include "ReviewSteering.hpp"
#include "Scope.hpp"
#include "SummaryPrompt.hpp"

#include "../tools/ToolNames.hpp"
#include "../utils/StringUtils.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <format>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

namespace core::review {
namespace {

[[nodiscard]] bool cancelled(const std::function<bool()>& cancellation_requested) {
    return cancellation_requested && cancellation_requested();
}

[[nodiscard]] std::string group_label(const ReviewGroup& group) {
    auto names = join_group_paths(group);
    return names.empty() ? std::string("changes") : names;
}

[[nodiscard]] int count_blocking(const Report& report) noexcept {
    int blocking = 0;
    for (const auto& finding : report.findings) {
        if (blocks_merge(finding)) ++blocking;
    }
    return blocking;
}

void resolve_finding_paths(Report& report, std::string_view worktree_root) {
    for (auto& finding : report.findings) {
        if (finding.absolute_file_path.empty()) continue;
        finding.absolute_file_path =
            absolute_review_path(worktree_root, finding.absolute_file_path);
    }
}

struct GroupOutcome {
    Report report;
    bool reviewed = false;
    bool failed = false;
    bool interrupted = false;
    bool plan_passed = false;
    /// The runner abandoned a turn that may still finish later, so it must
    /// not be handed another unit.
    bool retire_runner = false;
    /// The review turn went quiet and the unit was raced on a hedge runner:
    /// reviewed by it when `reviewed`, failed on both when `failed`.
    bool hedged = false;
    std::string hedge_reason;
    UnitFailure failure_kind = UnitFailure::Provider;
    std::string label;
    std::string failure;
};

[[nodiscard]] std::vector<std::string> group_paths(const ReviewGroup& group) {
    std::vector<std::string> paths;
    paths.reserve(group.files.size());
    for (const auto& file : group.files) paths.push_back(file.path);
    return paths;
}

inline constexpr std::string_view kStoppedBeforeUnit = "the review was stopped before this unit";

[[nodiscard]] FailedGroup unit_failure(const ReviewGroup& group,
                                       std::string reason,
                                       UnitFailure kind,
                                       bool hedged = false) {
    return FailedGroup{
        .label = group_label(group),
        .reason = std::move(reason),
        .paths = group_paths(group),
        .kind = kind,
        .hedged = hedged,
    };
}

[[nodiscard]] bool answers_with_review(const TurnRunner::Response& response) {
    return !response.interrupted && !response.timed_out && response.error.empty()
        && parse_review_json(response.text).has_value();
}

struct HedgeRace {
    /// The answer kept for the unit; empty when the race was stopped.
    std::optional<TurnRunner::Response> winner;
    bool from_hedge = false;
    /// The quiet turn ended on its own; otherwise it may still be unwinding
    /// on its runner.
    bool quiet_turn_ended = false;
};

// Runs @p request on @p hedge_runner while the quiet turn behind @p pending
// keeps going, and keeps whichever answers with a review first. The loser is
// stopped and the hedge thread joined before returning. A winning hedge has
// ended its turn and stays usable: the unit's JSON retry and verification run
// on it.
[[nodiscard]] HedgeRace race_quiet_turn(PendingTurn& pending,
                                        TurnRunner& hedge_runner,
                                        TurnRunner::Request request,
                                        std::atomic_bool& stop_hedge,
                                        const std::function<bool()>& cancellation_requested) {
    std::mutex hedge_mutex;
    std::optional<TurnRunner::Response> hedged;
    std::jthread hedge_thread([&, request = std::move(request)] {
        auto response = hedge_runner.run(request);
        std::lock_guard lock(hedge_mutex);
        hedged = std::move(response);
    });
    const auto hedge_result = [&]() -> std::optional<TurnRunner::Response> {
        std::lock_guard lock(hedge_mutex);
        return hedged;
    };

    // After the hedge failed, the quiet turn is given this much longer.
    static constexpr auto kQuietTurnGrace = std::chrono::minutes(2);
    std::optional<TurnRunner::Response> original;
    std::optional<std::chrono::steady_clock::time_point> give_up_at;
    HedgeRace race;
    for (;;) {
        if (!original) {
            original = pending.wait_for(std::chrono::milliseconds(100));
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        const auto hedge = hedge_result();
        if (original && answers_with_review(*original)) {
            race.winner = std::move(original);
            break;
        }
        if (hedge && answers_with_review(*hedge)) {
            race.winner = hedge;
            race.from_hedge = true;
            break;
        }
        const bool stopped = (original && original->interrupted)
            || (hedge && hedge->interrupted)
            || cancelled(cancellation_requested);
        if (stopped) {
            stop_hedge.store(true, std::memory_order_release);
            pending.abandon();
            return {};
        }
        if (original && hedge) {
            // Neither answered with a review. One that answered at all (in
            // prose) still gets the unit's JSON retry; otherwise the hedge's
            // failure is how the unit is reported.
            race.from_hedge = !(original->error.empty() && !original->timed_out)
                || (hedge->error.empty() && !hedge->timed_out);
            race.winner = race.from_hedge ? hedge : std::move(original);
            break;
        }
        if (hedge && !original) {
            if (!give_up_at) {
                give_up_at = std::chrono::steady_clock::now() + kQuietTurnGrace;
            } else if (std::chrono::steady_clock::now() >= *give_up_at) {
                race.winner = hedge;
                race.from_hedge = true;
                break;
            }
        }
    }
    race.quiet_turn_ended = original.has_value() && !original->timed_out;
    if (race.from_hedge) {
        if (!race.quiet_turn_ended) pending.abandon();
    } else {
        stop_hedge.store(true, std::memory_order_release);
    }
    if (hedge_thread.joinable()) hedge_thread.join();
    if (race.from_hedge) {
        // The pending answer of a quiet hedge is not wanted either.
        race.winner->pending.reset();
    }
    return race;
}

enum class Verification { Done, Interrupted, TimedOut };

// A blocking finding sends the author into a fix and a re-review, so one the
// reviewer raised without reading any code outside the patch is checked
// against that code, continuing @p runner's conversation, before it is
// reported. Findings the check refutes are dropped from @p report with a
// warning saying why.
[[nodiscard]] Verification verify_blocking_findings(TurnRunner& runner,
                                                    Report& report,
                                                    const std::vector<std::string>& tools,
                                                    const std::string& effort) {
    std::vector<std::size_t> unchecked;
    for (std::size_t i = 0; i < report.findings.size(); ++i) {
        if (blocks_merge(report.findings[i])) unchecked.push_back(i);
    }
    if (unchecked.empty()) return Verification::Done;

    std::vector<Finding> listed;
    listed.reserve(unchecked.size());
    for (const auto i : unchecked) listed.push_back(report.findings[i]);
    auto verification = runner.run(TurnRunner::Request{
        .prompt = build_verification_prompt(listed),
        .max_tokens = kReviewMaxOutputTokens,
        .max_steps = kSmallReviewMaxStepsPerTurn,
        .effort = effort,
        .json_object = false,
        .allowed_tools = tools,
        .continue_conversation = true,
    });
    if (verification.interrupted) return Verification::Interrupted;
    if (verification.timed_out) {
        if (verification.pending) verification.pending->abandon();
        return Verification::TimedOut;
    }
    // Only a verdict reached by reading code may drop a finding: a second
    // patch-only answer is no check.
    if (!verification.error.empty() || verification.tools_run == 0) return Verification::Done;
    const auto verdicts = parse_verdicts(verification.text);
    if (!verdicts) return Verification::Done;

    // A finding the answer also confirms stays: a split verdict is no
    // refutation.
    const auto confirmed = [&](std::size_t index) {
        return std::ranges::any_of(*verdicts, [&](const FindingVerdict& v) {
            return v.index == index && !v.refuted;
        });
    };
    std::vector<std::size_t> refuted;
    for (const auto& verdict : *verdicts) {
        if (!verdict.refuted || verdict.index > unchecked.size() || confirmed(verdict.index)) {
            continue;
        }
        const auto at = unchecked[verdict.index - 1];
        if (std::ranges::find(refuted, at) != refuted.end()) continue;
        refuted.push_back(at);
        report.warnings.push_back(std::format(
            "Dropped \"{}\": checked against the code, the reviewer refuted it{}{}",
            report.findings[at].title,
            verdict.reason.empty() ? "" : ": ",
            verdict.reason.empty() ? std::string(".") : verdict.reason));
    }
    std::ranges::sort(refuted, std::greater<>());
    for (const auto at : refuted) {
        report.findings.erase(report.findings.begin() + static_cast<std::ptrdiff_t>(at));
    }
    return Verification::Done;
}

} // namespace

Engine::Engine(Options options) : options_(std::move(options)) {}

CampaignResult Engine::run(const CampaignInput& input) const {
    std::mutex progress_mutex;
    const auto report_progress = [this, &progress_mutex](const Progress& progress) {
        if (options_.on_progress) {
            // Group workers report concurrently. Keep adapters such as the
            // transcript writer serialized without forcing model turns back
            // onto one lane.
            std::lock_guard lock(progress_mutex);
            options_.on_progress(progress);
        }
    };
    // Exactly one terminal event per campaign, on every exit path, so a live
    // view can always settle into a final state instead of spinning forever.
    const auto finish = [&report_progress](CampaignResult result) {
        Progress done{.phase = ProgressPhase::Finished};
        done.findings = static_cast<int>(result.report.findings.size());
        done.blocking_findings = count_blocking(result.report);
        done.skipped_files = static_cast<int>(result.report.skipped_paths.size());
        done.skipped_paths = result.report.skipped_paths;
        done.failed_groups = static_cast<int>(result.report.failed_groups.size());
        done.interrupted = result.interrupted;
        done.failure = result.error;
        report_progress(done);
        return result;
    };

    CampaignResult result;
    if (!options_.runner) {
        result.error = "review engine is missing a turn runner";
        return finish(std::move(result));
    }

    const auto scoped = apply_scope(parse_unified_diff(input.snapshot.patch),
                                    input.scope_paths,
                                    input.snapshot.worktree_root,
                                    input.scope_exact_files);
    const auto& files = scoped.files;
    const auto plan = plan_review(
        files, options_.grouper,
        header_families(files, input.snapshot.worktree_root,
                        static_cast<std::size_t>(static_cast<double>(options_.grouper.prompt_budget_chars)
                                                 * options_.grouper.skip_budget_ratio)));
    result.files_outside_scope = scoped.outside;
    result.unmatched_scope_paths = scoped.unmatched;
    result.files_in_scope = static_cast<int>(plan.skipped_paths.size());
    for (const auto& group : plan.groups) {
        result.files_in_scope += static_cast<int>(group.files.size());
    }

    if (cancelled(options_.cancellation_requested)) {
        // Every planned unit is unreviewed; say which, so a caller that
        // reruns or reports them is not told the review covered nothing.
        result.interrupted = true;
        for (const auto& group : plan.groups) {
            result.unreached.push_back(
                unit_failure(group, std::string(kStoppedBeforeUnit), UnitFailure::NotReached));
        }
        return finish(std::move(result));
    }

    if (plan.groups.empty()) {
        result.report = aggregate_reports({}, plan.skipped_paths, plan.warnings);
        return finish(std::move(result));
    }

    std::vector<Report> group_reports;
    group_reports.reserve(plan.groups.size());
    std::vector<FailedGroup> failed_groups;
    std::vector<FailedGroup> unreached;
    int plan_passes = 0;
    int files_reviewed = 0;
    int hedged_files = 0;
    std::string hedge_reason;
    // The summary turn runs on options_.runner; once that runner abandoned a
    // turn it must not be given another, and after a provider failure it
    // would only repeat the error.
    std::atomic_bool main_runner_retired{false};
    std::atomic_bool stopped_after_provider_failure{false};

    // Stop/Esc used to return an empty CampaignResult, throwing away every
    // group that had already finished. Seal whatever we have so the caller can
    // still render a partial summary.
    const auto seal = [&](bool interrupted) {
        CampaignResult out;
        out.interrupted = interrupted;
        out.unreached = unreached;
        out.files_in_scope = result.files_in_scope;
        out.files_reviewed = files_reviewed;
        out.hedged_files = hedged_files;
        out.hedge_reason = hedge_reason;
        out.files_outside_scope = result.files_outside_scope;
        out.unmatched_scope_paths = result.unmatched_scope_paths;

        auto warnings = plan.warnings;
        for (const auto& failure : failed_groups) {
            warnings.push_back(failure_warning(failure));
        }

        if (group_reports.empty()) {
            out.report.skipped_paths.assign(
                plan.skipped_paths.begin(), plan.skipped_paths.end());
            out.report.warnings = std::move(warnings);
            out.report.failed_groups = failed_groups;
            out.report.plan_passes = plan_passes;
            out.report.overall_explanation = !failed_groups.empty()
                ? std::format("No file groups completed review; {} group(s) could not be reviewed.",
                              failed_groups.size())
                : "Review stopped before any file group completed.";
            if (!interrupted && !failed_groups.empty()) {
                out.error = failed_groups.front().reason;
            }
            return finish(std::move(out));
        }

        out.report = aggregate_reports(group_reports, plan.skipped_paths, warnings);
        out.report.plan_passes = plan_passes;
        if (!failed_groups.empty()) {
            out.report.overall_explanation += failed_groups_sentence(failed_groups.size());
        }
        if (interrupted
            && group_reports.size() + failed_groups.size() < plan.groups.size()) {
            out.report.overall_explanation += std::format(
                " Review stopped after {} of {} file-group(s).",
                group_reports.size() + failed_groups.size(),
                plan.groups.size());
        }
        out.report.failed_groups = failed_groups;

        // Findings and the verdict are already sealed. A synthesizer turn is
        // optional: skip it for a one-group review that already has a staff
        // summary, and never relabel a completed findings pass as interrupted
        // just because the synthesizer was cancelled or returned junk.
        if (!interrupted
            && options_.summarize
            && !main_runner_retired.load(std::memory_order_acquire)
            && !stopped_after_provider_failure.load(std::memory_order_acquire)
            && campaign_needs_summary(out.report)
            && !cancelled(options_.cancellation_requested)) {
            Progress summarizing{.phase = ProgressPhase::Summarizing};
            summarizing.group_total = plan.groups.size();
            summarizing.findings = static_cast<int>(out.report.findings.size());
            summarizing.blocking_findings = count_blocking(out.report);
            summarizing.label = "campaign summary";
            report_progress(summarizing);

            const auto response = options_.runner->run(TurnRunner::Request{
                .prompt = build_summary_prompt(input, out.report),
                .max_tokens = kPlanMaxOutputTokens,
                .effort = std::string(kSummaryEffort),
                .json_object = true,
            });
            bool summary_applied = false;
            if (!response.interrupted && response.error.empty()) {
                if (auto summary = parse_summary_response(response.text);
                    summary.has_value()) {
                    out.report.overall_explanation = std::move(*summary);
                    summary_applied = true;
                }
            }
            if (!summary_applied) {
                out.report.warnings.push_back(
                    "The campaign summary could not be generated; using the group summaries.");
            }
        }
        return finish(std::move(out));
    };

    if (options_.on_progress) {
        Progress planned{.phase = ProgressPhase::Planned};
        planned.group_total = plan.groups.size();
        planned.skipped_files = static_cast<int>(plan.skipped_paths.size());
        planned.skipped_paths = plan.skipped_paths;
        for (const auto& group : plan.groups) {
            planned.files += static_cast<int>(group.files.size());
            planned.changed_lines += group.changed_lines();
            planned.risk_passes += group.needs_plan ? 1 : 0;
        }
        report_progress(planned);
    }

    std::vector<GroupOutcome> outcomes(plan.groups.size());
    const auto run_group = [&](std::size_t i, TurnRunner& runner) {
        auto& outcome = outcomes[i];
        const auto& group = plan.groups[i];
        outcome.label = group_label(group);
        const auto base_progress = [&](ProgressPhase phase) {
            Progress progress{.phase = phase};
            progress.group_index = i + 1;
            progress.group_total = plan.groups.size();
            progress.label = outcome.label;
            progress.files = static_cast<int>(group.files.size());
            progress.changed_lines = group.changed_lines();
            return progress;
        };

        if (cancelled(options_.cancellation_requested)) {
            outcome.interrupted = true;
            return;
        }
        report_progress(base_progress(ProgressPhase::GroupStarted));

        // A timed-out turn may still be running on this runner, so the unit
        // fails here (the campaign goes on) and the runner is retired.
        const auto time_out = [&](const TurnRunner::Response& response) {
            outcome.failed = true;
            outcome.retire_runner = true;
            outcome.failure_kind = UnitFailure::Timeout;
            outcome.failure = response.error.empty()
                ? std::string("the reviewer stopped responding")
                : response.error;
            auto failure = base_progress(ProgressPhase::GroupFailed);
            failure.failure = outcome.failure;
            report_progress(failure);
        };

        std::vector<RiskItem> risks;
        // The review turn continues the risk pass's conversation when there
        // was one: the patch it holds is then a cached prefix, not input sent
        // a second time.
        bool continue_from_risks = false;
        // Every turn of the unit is offered the same read-only tools, effort
        // and (no) response format: the review turn extends the risk pass's
        // conversation, and a request that differs in any of them does not
        // reuse the cache that conversation built.
        const std::vector<std::string> read_only_tools{
            std::string(core::tools::names::kRead),
            std::string(core::tools::names::kGrepSearch),
            std::string(core::tools::names::kFileSearch),
        };
        if (group.needs_plan) {
            report_progress(base_progress(ProgressPhase::RiskPass));
            const auto plan_response = runner.run(TurnRunner::Request{
                .prompt = build_plan_prompt(input, group),
                .max_tokens = kPlanMaxOutputTokens,
                .effort = options_.effort,
                .json_object = false,
                .allowed_tools = read_only_tools,
            });
            if (plan_response.interrupted) {
                outcome.interrupted = true;
                return;
            }
            if (plan_response.timed_out) {
                if (plan_response.pending) plan_response.pending->abandon();
                time_out(plan_response);
                return;
            }
            // A reviewer out of quota (or signed out, or down) would fail the
            // review turn the same way: when another reviewer can take the
            // unit, it goes there now instead of paying a second failed
            // request first. The last reviewer still tries the review turn.
            if (plan_response.failed_at_provider && options_.stop_after_provider_failure) {
                outcome.failed = true;
                outcome.failure_kind = UnitFailure::Provider;
                outcome.failure = plan_response.error;
                auto failure = base_progress(ProgressPhase::GroupFailed);
                failure.failure = outcome.failure;
                report_progress(failure);
                return;
            }
            if (plan_response.error.empty() && !plan_response.text.empty()) {
                risks = parse_risk_output(plan_response.text);
                outcome.plan_passed = true;
                continue_from_risks = true;
            }
        }

        if (cancelled(options_.cancellation_requested)) {
            outcome.interrupted = true;
            return;
        }

        // Every unit may read the code around its patch: a unit reviewed from
        // the patch alone once reported a header "out of step" with a
        // definition that sat, updated, in another unit. If a tool turn never
        // answers with JSON, the unit is retried once as a plain JSON-mode
        // turn: the patch alone is still a usable review, and losing a whole
        // file because one tool turn misbehaved is not.
        const auto review_request = [&](bool with_tools, bool follow_up) {
            return TurnRunner::Request{
                .prompt = follow_up
                    ? build_review_followup_prompt(input, group, with_tools)
                    : build_review_prompt(input, group, risks, with_tools),
                .max_tokens = kReviewMaxOutputTokens,
                .max_steps = group.needs_plan ? kReviewMaxStepsPerTurn : kSmallReviewMaxStepsPerTurn,
                .effort = options_.effort,
                .json_object = !with_tools,
                .allowed_tools = with_tools ? read_only_tools : std::vector<std::string>{},
                .continue_conversation = follow_up,
            };
        };

        // The runner whose conversation holds the unit's answer, and a hedge
        // runner kept alive when it was the hedge that answered.
        TurnRunner* answer_runner = &runner;
        std::unique_ptr<TurnRunner> hedge_runner;

        auto review_response = runner.run(review_request(true, continue_from_risks));
        if (review_response.interrupted) {
            outcome.interrupted = true;
            return;
        }
        if (review_response.timed_out) {
            // The quiet turn may still answer (one once did 5 s after the
            // limit, with its review's only finding). Keep it running, start
            // the unit on a hedge runner, and keep whichever answers first.
            auto pending = std::move(review_response.pending);
            auto stop_hedge = std::make_shared<std::atomic_bool>(false);
            if (pending && options_.make_hedge_runner) {
                const auto user_cancel = options_.cancellation_requested;
                hedge_runner = options_.make_hedge_runner([stop_hedge, user_cancel] {
                    return stop_hedge->load(std::memory_order_acquire) || cancelled(user_cancel);
                });
            }
            if (!hedge_runner) {
                if (pending) pending->abandon();
                time_out(review_response);
                return;
            }
            const std::string quiet_reason = review_response.error;

            auto race = race_quiet_turn(*pending, *hedge_runner, review_request(true, false),
                                        *stop_hedge, options_.cancellation_requested);
            if (!race.winner) {
                outcome.interrupted = true;
                return;
            }
            const bool from_hedge = race.from_hedge;
            // The quiet turn that lost may still be unwinding on the lane's
            // runner, so the lane moves on to a fresh one.
            if (from_hedge && !race.quiet_turn_ended) outcome.retire_runner = true;

            review_response = std::move(*race.winner);
            if (from_hedge) answer_runner = hedge_runner.get();
            if (review_response.timed_out || !review_response.error.empty()) {
                outcome.failed = true;
                outcome.hedged = true;
                outcome.failure_kind = review_response.timed_out
                    ? UnitFailure::Timeout
                    : UnitFailure::Provider;
                outcome.failure = review_response.error;
                auto failure = base_progress(ProgressPhase::GroupFailed);
                failure.failure = outcome.failure;
                report_progress(failure);
                return;
            }
            if (from_hedge) {
                outcome.hedged = true;
                outcome.hedge_reason = options_.hedge_label.empty()
                    ? quiet_reason
                    : std::format("{}: {}", options_.hedge_label, quiet_reason);
            }
        }

        // Whether the lane's own runner was already retired (by the race).
        const bool retire_lane = outcome.retire_runner;
        std::optional<Report> parsed_json;
        if (review_response.error.empty()) {
            parsed_json = parse_review_json(review_response.text);
        }
        // A turn that answered, but not with JSON, gets one tool-less JSON-mode
        // retry. A provider failure does not: the provider already retried,
        // and the unit goes to another model instead.
        if (!parsed_json.has_value() && review_response.error.empty()) {
            auto retry = answer_runner->run(review_request(false, false));
            if (retry.interrupted) {
                outcome.interrupted = true;
                return;
            }
            if (retry.timed_out) {
                if (retry.pending) retry.pending->abandon();
                time_out(retry);
                // Only the runner that owns the quiet turn is retired: a
                // hedge's is discarded with the unit.
                if (answer_runner != &runner) {
                    outcome.retire_runner = retire_lane;
                    outcome.hedged = true;
                }
                return;
            }
            if (retry.error.empty()) {
                parsed_json = parse_review_json(retry.text);
            }
            // Keep the retry's outcome when it parsed, when the first turn had
            // failed anyway, or when the retry failed at the provider: that
            // failure, not the earlier prose, is what decides how the unit is
            // classified (and whether another model should take it).
            if (parsed_json.has_value() || !review_response.error.empty()
                || !retry.error.empty()) {
                review_response = std::move(retry);
            }
        }

        if (!parsed_json.has_value()) {
            outcome.failed = true;
            // Failed on the hedge (the conversation's model) too.
            outcome.hedged = outcome.hedged || answer_runner != &runner;
            outcome.failure_kind = review_response.error.empty()
                ? UnitFailure::InvalidAnswer
                : UnitFailure::Provider;
            outcome.failure = review_response.error.empty()
                ? std::string("the model did not return a JSON review")
                : review_response.error;
            auto failure = base_progress(ProgressPhase::GroupFailed);
            failure.failure = outcome.failure;
            report_progress(failure);
            return;
        }

        auto parsed = std::move(*parsed_json);
        // `review_response` is the turn the JSON came from (possibly the
        // tool-less retry), so its tool count is the one that vouches.
        drop_unchecked_evidence(parsed, review_response.tools_run);
        const auto dropped = localize_findings(
            parsed.findings, group.files, input.snapshot.worktree_root);
        if (dropped > 0) {
            parsed.warnings.push_back(std::format(
                "Dropped {} finding(s) whose location did not overlap the diff.",
                dropped));
        }
        resolve_finding_paths(parsed, input.snapshot.worktree_root);
        const auto rejected_steering_references = validate_steering_references(
            parsed,
            group,
            input.steering,
            input.snapshot.worktree_root);
        if (rejected_steering_references > 0) {
            parsed.warnings.push_back(std::format(
                "Dropped {} steering reference(s) without a matching applicable source quote.",
                rejected_steering_references));
        }

        // A blocking finding sends the author into a fix and a re-review, so
        // one the reviewer raised without reading any code outside the patch
        // is checked against that code before it is reported. Only when the
        // code on disk is the version under review: a later edit there must
        // not refute a finding about staged or committed work.
        if (review_response.tools_run == 0 && input.worktree_is_reviewed) {
            switch (verify_blocking_findings(*answer_runner, parsed, read_only_tools, options_.effort)) {
            case Verification::Interrupted:
                outcome.interrupted = true;
                return;
            case Verification::TimedOut:
                // The findings stand unverified; the runner may still be
                // finishing that turn.
                if (answer_runner == &runner) outcome.retire_runner = true;
                break;
            case Verification::Done:
                break;
            }
        }
        parsed.groups_reviewed = 1;

        auto finished = base_progress(ProgressPhase::GroupFinished);
        finished.findings = static_cast<int>(parsed.findings.size());
        finished.blocking_findings = count_blocking(parsed);
        report_progress(finished);

        outcome.report = std::move(parsed);
        outcome.reviewed = true;
    };

    // Use provider-forked runners for independent groups. A custom runner (or
    // a provider that serializes requests) returns no fork and therefore keeps
    // the old deterministic one-at-a-time behavior.
    const auto requested_workers = std::min(
        options_.max_parallel_groups,
        plan.groups.size());
    std::vector<std::unique_ptr<TurnRunner>> parallel_runners;
    std::vector<TurnRunner*> runners;
    runners.reserve(requested_workers);
    parallel_runners.reserve(requested_workers > 0 ? requested_workers - 1 : 0);
    runners.push_back(options_.runner.get());
    while (runners.size() < requested_workers) {
        auto fork = options_.runner->fork_for_parallel_request();
        if (!fork) break;
        runners.push_back(fork.get());
        parallel_runners.push_back(std::move(fork));
    }

    std::atomic_size_t next_group{0};
    std::atomic_bool stop_dispatching{false};
    std::mutex fork_mutex;
    std::vector<std::jthread> workers;
    workers.reserve(runners.size());
    for (TurnRunner* lane_runner : runners) {
        workers.emplace_back([&, lane_runner](std::stop_token) {
            TurnRunner* runner = lane_runner;
            std::unique_ptr<TurnRunner> replacement;
            for (;;) {
                if (stop_dispatching.load(std::memory_order_acquire)
                    || cancelled(options_.cancellation_requested)) {
                    return;
                }
                const auto i = next_group.fetch_add(1, std::memory_order_relaxed);
                if (i >= plan.groups.size()) return;
                run_group(i, *runner);
                if (outcomes[i].interrupted) {
                    // A cancelled runner may still have a late provider
                    // callback. Never reuse that runner for another group,
                    // and stop handing out new work to sibling lanes.
                    stop_dispatching.store(true, std::memory_order_release);
                    return;
                }
                // A hedged unit's provider failure is the hedge's, not the
                // configured reviewer's, so it says nothing about the rest.
                if (options_.stop_after_provider_failure
                    && outcomes[i].failed
                    && !outcomes[i].hedged
                    && outcomes[i].failure_kind == UnitFailure::Provider) {
                    stopped_after_provider_failure.store(true, std::memory_order_release);
                    stop_dispatching.store(true, std::memory_order_release);
                    return;
                }
                if (outcomes[i].retire_runner) {
                    // The abandoned turn may still call back into this
                    // runner, so the lane continues on a fresh fork, or ends
                    // when the provider cannot run requests side by side.
                    if (runner == options_.runner.get()) {
                        main_runner_retired.store(true, std::memory_order_release);
                    }
                    std::unique_ptr<TurnRunner> fork;
                    {
                        std::lock_guard lock(fork_mutex);
                        fork = options_.runner->fork_for_parallel_request();
                    }
                    if (!fork) return;
                    replacement = std::move(fork);
                    runner = replacement.get();
                }
            }
        });
    }
    // jthread joins before outcomes are aggregated, so provider-forked agents
    // have released their turns before the campaign publishes its result.
    workers.clear();

    bool interrupted_group = false;
    for (const auto& outcome : outcomes) {
        interrupted_group = interrupted_group || outcome.interrupted;
    }
    const bool interrupted = interrupted_group || cancelled(options_.cancellation_requested);
    const std::string not_reached_reason = interrupted
        ? std::string(kStoppedBeforeUnit)
        : stopped_after_provider_failure.load(std::memory_order_acquire)
            ? std::string("not started after another unit failed at the provider")
            : std::string("no reviewer was left to run it after earlier units timed out");
    for (std::size_t i = 0; i < outcomes.size(); ++i) {
        const auto& outcome = outcomes[i];
        if (outcome.plan_passed) ++plan_passes;
        if (outcome.reviewed) {
            group_reports.push_back(outcome.report);
            files_reviewed += static_cast<int>(plan.groups[i].files.size());
            if (outcome.hedged) {
                hedged_files += static_cast<int>(plan.groups[i].files.size());
                if (hedge_reason.empty()) hedge_reason = outcome.hedge_reason;
            }
        } else if (outcome.failed) {
            failed_groups.push_back(unit_failure(
                plan.groups[i], outcome.failure, outcome.failure_kind, outcome.hedged));
        } else {
            // Never started, or started and then stopped by the user.
            unreached.push_back(
                unit_failure(plan.groups[i], not_reached_reason, UnitFailure::NotReached));
        }
    }

    return seal(interrupted);
}

} // namespace core::review
