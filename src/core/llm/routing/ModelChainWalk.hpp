#pragma once

#include "../protocols/RateLimitInfo.hpp"

#include "../../config/ModelChain.hpp"

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace core::llm::routing {

/// How the work a model was handed ended on it: what the work itself (a
/// review, a worker run) tells the walk, which decides what comes next.
struct ChainAttempt {
    enum class Outcome {
        Unavailable,       ///< Could not start on this model; nothing ran.
        Done,              ///< Finished, or failed in a way another model would not fix.
        HandOff,           ///< The next model takes over what is left.
        HandOffIfLimited,  ///< HandOff only when the run's own report names a rate limit.
    };

    Outcome outcome = Outcome::Done;
    /// Why the model could not start or finish; empty when it did.
    std::string reason = {};
    /// What the run heard from its provider (Agent::last_turn_rate_limit);
    /// nullopt when it heard nothing, or reports it as it goes itself.
    std::optional<core::llm::protocols::RateLimitInfo> rate_limit = std::nullopt;

    [[nodiscard]] static ChainAttempt done(std::optional<core::llm::protocols::RateLimitInfo> heard = std::nullopt);
    [[nodiscard]] static ChainAttempt unavailable(std::string why);
    [[nodiscard]] static ChainAttempt hand_off(std::string why,
                                               std::optional<core::llm::protocols::RateLimitInfo> heard = std::nullopt);
    [[nodiscard]] static ChainAttempt hand_off_if_limited(std::string why,
                                                          std::optional<core::llm::protocols::RateLimitInfo> heard);
};

/// What the walk did at one model of the chain.
struct ChainStep {
    enum class Kind {
        Skipped,      ///< Passed over before anything was tried: a problem, or its provider cooling down.
        Unavailable,  ///< Tried, but the work could not start on it.
        Ran,          ///< The work ran on it.
    };

    std::string model;  ///< "provider · model"
    Kind kind = Kind::Ran;
    /// It ran and left the rest to the next model.
    bool handed_off = false;
    /// Why it was passed over or handed off, "provider · model: why" (a
    /// choice that names no model states its problem in full); empty when
    /// it finished the work.
    std::string reason = {};
};

/// Everything a walk did, in order: the one account of who did the work and
/// why each model before it did not, which every caller reports from.
struct ChainRecord {
    std::vector<ChainStep> steps;
    /// Stopped before a model could take over.
    bool interrupted = false;

    /// The last model the work ran on; null when it ran on none.
    [[nodiscard]] const ChainStep* worker() const noexcept;
    /// The work ran on a model other than the chain's first.
    [[nodiscard]] bool fell_back() const noexcept;
    /// Why every model before the worker was passed over or gave up (all of
    /// them when none ran), "; "-joined.
    [[nodiscard]] std::string passed_over() const;
};

/// Walks a ModelChain for one piece of work (Iterator over the chain; the
/// work's own ChainAttempt is the Strategy). It owns what every caller used
/// to repeat: a model is asked again whether it can serve right before it
/// is tried, since the one before may just have run its provider out of
/// quota; a run's rate-limit report feeds the model-chain cooldowns; and
/// each model passed over is recorded with why.
class ModelChainWalk {
public:
    explicit ModelChainWalk(core::config::ModelChain chain);

    /// The next model that can take the work now, or null when none is left.
    [[nodiscard]] const core::config::ModelCandidate* next();

    /// Settles the model next() returned with what the work did on it.
    /// True when the work goes on to the next model.
    bool settle(ChainAttempt attempt);

    /// Stops the walk before the current model: nothing more will run.
    void interrupt() noexcept { record_.interrupted = true; }

    /// Whether a model after the current one could take over now.
    [[nodiscard]] bool has_successor() const;
    /// The current model is not the chain's first.
    [[nodiscard]] bool falling_back() const noexcept { return index_ > 0; }
    /// Why the work reached the current model: the reasons recorded since the
    /// last model that ran. Empty for the chain's first.
    [[nodiscard]] std::string why() const;

    [[nodiscard]] const ChainRecord& record() const noexcept { return record_; }
    [[nodiscard]] ChainRecord take_record() && noexcept { return std::move(record_); }

private:
    core::config::ModelChain chain_;
    std::size_t index_ = 0;  // of the current model; candidates.size() once none is left
    bool started_ = false;
    std::size_t since_ran_ = 0;  // the step of the last model that ran and handed off
    ChainRecord record_;
};

/// The context a work's attempt runs in.
struct ChainTurn {
    const core::config::ModelCandidate& candidate;
    /// Not the chain's first: an earlier model was passed over or gave up.
    bool falling_back = false;
    /// A later model could take over now.
    bool has_successor = false;
    /// Why the work reached this model (ModelChainWalk::why).
    std::string why = {};
};

/// Runs @p attempt on each model of @p chain until one is done, none is
/// left, or @p cancelled says stop before the next model.
[[nodiscard]] ChainRecord walk_model_chain(core::config::ModelChain chain,
                                           const std::function<ChainAttempt(const ChainTurn&)>& attempt,
                                           const std::function<bool()>& cancelled = {});

} // namespace core::llm::routing
