#pragma once

#include "DelegatedAgentRunner.hpp"
#include "SubagentOrchestrator.hpp"

#include "../llm/routing/ModelChainWalk.hpp"

#include <expected>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace core::agent {

/// Where a worker starts on a model: what it resumes, and what it is asked.
struct WorkerStart {
    std::optional<DelegatedAgentRunner::ResumeState> resume = std::nullopt;
    std::string prompt = {};
    /// resume holds the spawning agent's conversation, not this task's.
    bool forked_context = false;
};

/// What the runs of a task did before another model carried the task on.
struct WorkDone {
    int steps = 0;
    int tool_calls = 0;
    int failed_tool_calls = 0;

    void add(const DelegatedAgentRunner::Result& result) noexcept {
        steps += result.steps;
        tool_calls += result.tool_calls_total;
        failed_tool_calls += result.tool_calls_total - result.tool_calls_success;
    }
};

/// How a delegated worker's run ends its turn on its model chain: the
/// Strategy every worker gives core::llm::routing::ModelChainWalk.
namespace worker_hand_off {

/// A worker that failed before calling any tool (signed out, out of quota,
/// unreachable) hands the task, as given, to the next model. One that ran
/// its provider out of quota partway hands it on with its work so far. Any
/// other ending, or one that leaves no budget (@p steps_left, what the next
/// model would get), is the task's outcome.
[[nodiscard]] core::llm::routing::ChainAttempt attempt(const DelegatedAgentRunner::Result& result,
                                                       int steps_left);

/// The run did work the next model carries on instead of redoing.
[[nodiscard]] bool did_work(const DelegatedAgentRunner::Result& result) noexcept;

/// What the next model is asked when it carries on the work @p stopped (a
/// "provider · model") left partway, for @p why, with that work as the
/// conversation above.
[[nodiscard]] std::string carry_on_prompt(std::string_view stopped, std::string_view why);

/// The note a task result opens with when it did not run where its chain
/// starts: why each model before was passed over, then who ran it, e.g.
/// "[a · m: failed before doing any work (…); this task ran on b · n
/// instead.]\n". @p carried: that model carried on another's work. Empty
/// when the chain's first model ran it.
[[nodiscard]] std::string note(const core::llm::routing::ChainRecord& record, bool carried);

} // namespace worker_hand_off

/// A delegated worker (the `task` tool, delegate_task) run along its model
/// chain (SubagentOrchestrator::worker_model_chain): each model is planned
/// with the worker's own request, and each run hands the work on to the
/// next as worker_hand_off::attempt says, until one finishes or none is
/// left. Model selection, quota cooldowns and the account of who ran it
/// are the walk's; how a run starts is the caller's.
class WorkerChain {
public:
    using Plan = SubagentOrchestrator::ExecutionPlan;
    using RunFn = std::function<std::expected<DelegatedAgentRunner::Result, std::string>(const Plan&, WorkerStart)>;
    /// The mode a worker resumed on @p plan runs in.
    using ModeFn = std::function<std::string(const Plan&)>;

    struct Outcome {
        Plan plan;  ///< The model the work ended on.
        DelegatedAgentRunner::Result result;  ///< Its run.
        WorkDone earlier;  ///< By the runs a later model carried on from.
        std::string note;  ///< worker_hand_off::note; empty when the chain's first model ran it.
    };

    /// Each model of @p chain overrides @p request's provider, model and
    /// effort. Without a usable model (an unknown worker, or a conversation
    /// whose provider has no name), @p request resolves its own and runs once.
    WorkerChain(const SubagentOrchestrator& orchestrator,
                SubagentOrchestrator::ExecutionRequest request,
                core::config::ModelChain chain);

    /// The plan for the first model that can run, or why none can.
    [[nodiscard]] std::expected<Plan, std::string> first_plan();

    /// Runs @p plan from @p start with @p run_on and, while a run hands the work
    /// on, the next models: from the same start when it failed before doing
    /// any work, else carrying on its history (resumed in @p mode_of). Only
    /// a first run that could not start is unexpected.
    [[nodiscard]] std::expected<Outcome, std::string> run(Plan plan,
                                                          WorkerStart start,
                                                          const RunFn& run_on,
                                                          const ModeFn& mode_of,
                                                          const std::function<bool()>& cancelled);

private:
    [[nodiscard]] std::optional<Plan> next_plan();

    const SubagentOrchestrator& orchestrator_;
    SubagentOrchestrator::ExecutionRequest request_;
    bool chained_ = false;
    core::llm::routing::ModelChainWalk walk_;
};

} // namespace core::agent
