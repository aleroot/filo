#pragma once

#include "Plan.hpp"
#include "TurnRunner.hpp"
#include "Types.hpp"

#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace core::review {

class Engine {
public:
    /// Makes a runner that must stop when its argument returns true.
    using HedgeRunnerFactory = std::function<std::unique_ptr<TurnRunner>(std::function<bool()> stop)>;

    struct Options {
        std::unique_ptr<TurnRunner> runner;
        std::function<bool()> cancellation_requested = {};
        std::function<void(const Progress&)> on_progress = {};
        GrouperConfig grouper{};
        std::size_t max_parallel_groups = kMaxParallelReviewGroups;
        /// Run the campaign-level summary turn that rewrites
        /// overall_explanation. Callers that never show it (the `review`
        /// tool, the issue queue) turn it off and save a serial model turn.
        bool summarize = true;
        /// Stop starting new units once one fails at the provider. Set when
        /// the caller can rerun what is left on another model: a reviewer
        /// whose account is out of quota or signed out fails every unit the
        /// same way, and reaching each of them only repeats the error.
        bool stop_after_provider_failure = false;
        /// A fresh runner on another reviewer (or another connection to the
        /// same one) for a unit whose review turn went quiet: the quiet turn
        /// keeps running and the unit goes to whichever answers first. The
        /// runner must stop when @p stop returns true. Null, or a factory
        /// that returns null, leaves a quiet unit failed as a timeout.
        HedgeRunnerFactory make_hedge_runner = {};
        /// Why a hedged unit's review came from the hedge runner, prefixed to
        /// the quiet turn's error (for example the configured reviewer's name).
        std::string hedge_label = {};
        /// The effort of every unit turn (risk pass, review, verification);
        /// one value, so a unit's turns share their cached conversation.
        std::string effort = std::string(kReviewEffort);
    };

    explicit Engine(Options options);

    [[nodiscard]] CampaignResult run(const CampaignInput& input) const;

private:
    Options options_;
};

} // namespace core::review
