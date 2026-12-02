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
    };

    explicit Engine(Options options);

    [[nodiscard]] CampaignResult run(const CampaignInput& input) const;

private:
    Options options_;
};

} // namespace core::review
