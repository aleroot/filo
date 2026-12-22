#include "WorkerChain.hpp"

#include "../llm/routing/ModelChainHealth.hpp"
#include "../utils/StringUtils.hpp"

#include <format>
#include <utility>

namespace core::agent {

using core::llm::routing::ChainAttempt;

namespace worker_hand_off {

ChainAttempt attempt(const DelegatedAgentRunner::Result& result, int steps_left) {
    using StopReason = DelegatedAgentRunner::Result::StopReason;
    if (result.stop_reason != StopReason::Failed || !result.has_settled() || steps_left <= 0) {
        return ChainAttempt::done(result.rate_limit);
    }
    if (!did_work(result)) {
        const auto why = core::utils::str::trim_ascii_copy(result.final_text);
        return ChainAttempt::hand_off(
            std::format("failed before doing any work ({})", why.empty() ? std::string("no answer") : why),
            result.rate_limit);
    }
    return ChainAttempt::hand_off_if_limited("stopped partway", result.rate_limit);
}

bool did_work(const DelegatedAgentRunner::Result& result) noexcept {
    return result.tool_calls_total > 0;
}

std::string carry_on_prompt(std::string_view stopped, std::string_view why) {
    return std::format(
        "{}, the model working on this task, stopped partway ({}). The conversation above "
        "is its work so far. Carry the task on from where it stopped: do not redo what it "
        "finished, then answer as the task asks.",
        stopped, why.empty() ? std::string_view("failed") : why);
}

std::string note(const core::llm::routing::ChainRecord& record, bool carried) {
    const auto* worker = record.worker();
    if (worker == nullptr || !record.fell_back()) return {};
    const auto reasons = record.passed_over();
    const auto ran = carried ? std::format("{} carried this task on", worker->model)
                             : std::format("this task ran on {} instead", worker->model);
    return reasons.empty() ? std::format("[{}.]\n", ran) : std::format("[{}; {}.]\n", reasons, ran);
}

} // namespace worker_hand_off

WorkerChain::WorkerChain(const SubagentOrchestrator& orchestrator,
                         SubagentOrchestrator::ExecutionRequest request,
                         core::config::ModelChain chain)
    : orchestrator_(orchestrator),
      request_(std::move(request)),
      chained_(chain.first_usable() != nullptr),
      walk_(std::move(chain)) {}

std::optional<WorkerChain::Plan> WorkerChain::next_plan() {
    while (const auto* candidate = walk_.next()) {
        auto request = request_;
        request.provider_override = candidate->provider;
        request.model_override = candidate->model;
        request.effort_override = candidate->reasoning_effort;
        auto plan = orchestrator_.build_execution_plan(request);
        if (plan) return std::move(*plan);
        walk_.settle(ChainAttempt::unavailable(plan.error()));
    }
    return std::nullopt;
}

std::expected<WorkerChain::Plan, std::string> WorkerChain::first_plan() {
    if (!chained_) return orchestrator_.build_execution_plan(request_);
    if (auto plan = next_plan()) return std::move(*plan);
    const auto reasons = walk_.record().passed_over();
    return std::unexpected(reasons.empty()
        ? std::string("No provider is available for delegated task execution.")
        : reasons);
}

std::expected<WorkerChain::Outcome, std::string> WorkerChain::run(Plan plan,
                                                                  WorkerStart start,
                                                                  const RunFn& run_on,
                                                                  const ModeFn& mode_of,
                                                                  const std::function<bool()>& cancelled) {
    auto ran = run_on(plan, start);
    if (!ran) return std::unexpected(std::move(ran.error()));
    // A model pinned outside any chain still tells later chains about its
    // provider; a chained run reports through the walk.
    if (!chained_) core::llm::routing::observe_model_chain_provider(plan.provider_name, ran->rate_limit);
    const auto stopped = [&] { return cancelled && cancelled(); };
    const int budget = plan.max_steps;
    WorkDone earlier;
    bool carried = false;
    while (chained_) {
        const bool did_work = worker_hand_off::did_work(*ran);
        const int steps_left = budget - earlier.steps - (did_work ? ran->steps : 0);
        if (!walk_.settle(worker_hand_off::attempt(*ran, steps_left)) || stopped()) break;
        const auto label = std::format("{} · {}", plan.provider_name, plan.model_name);
        const auto why = core::utils::str::trim_ascii_copy(ran->final_text);
        std::optional<Plan> fallback;
        std::optional<DelegatedAgentRunner::Result> next;
        WorkerStart next_start;
        while (!next && !stopped() && (fallback = next_plan())) {
            fallback->max_steps = steps_left;
            next_start = did_work
                ? WorkerStart{
                      .resume = DelegatedAgentRunner::ResumeState{
                          .messages = ran->history,
                          .context_summary = ran->context_summary,
                          .mode = mode_of(*fallback),
                      },
                      .prompt = worker_hand_off::carry_on_prompt(label, why),
                  }
                : start;
            if (auto attempt = run_on(*fallback, next_start)) {
                next = std::move(*attempt);
            } else {
                walk_.settle(ChainAttempt::unavailable(std::move(attempt.error())));
            }
        }
        if (!next) break;
        if (did_work) {
            earlier.add(*ran);
            start = std::move(next_start);
            carried = true;
        }
        ran = std::move(*next);
        plan = std::move(*fallback);
    }
    return Outcome{
        .plan = std::move(plan),
        .result = std::move(*ran),
        .earlier = earlier,
        .note = worker_hand_off::note(walk_.record(), carried),
    };
}

} // namespace core::agent
