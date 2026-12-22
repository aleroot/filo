#include "ModelChainWalk.hpp"

#include "ModelChainHealth.hpp"

#include "../../utils/StringUtils.hpp"

#include <algorithm>
#include <format>
#include <ranges>
#include <span>
#include <utility>

namespace core::llm::routing {
namespace {

// "provider · model: why"; a choice that names no model words its problem
// in full.
[[nodiscard]] std::string labelled(const core::config::ModelCandidate& candidate, std::string_view why) {
    if (why.empty() || !candidate.usable()) return std::string(why);
    return std::format("{}: {}", candidate.label(), why);
}

[[nodiscard]] std::string label_of(const core::config::ModelCandidate& candidate) {
    return candidate.usable() ? candidate.label() : candidate.provider;
}

[[nodiscard]] std::string joined_reasons(std::span<const ChainStep> steps) {
    std::string text;
    for (const auto& step : steps) core::utils::str::append_separated(text, step.reason, "; ");
    return text;
}

} // namespace

ChainAttempt ChainAttempt::done(std::optional<core::llm::protocols::RateLimitInfo> heard) {
    return {.outcome = Outcome::Done, .rate_limit = std::move(heard)};
}

ChainAttempt ChainAttempt::unavailable(std::string why) {
    return {.outcome = Outcome::Unavailable, .reason = std::move(why)};
}

ChainAttempt ChainAttempt::hand_off(std::string why, std::optional<core::llm::protocols::RateLimitInfo> heard) {
    return {.outcome = Outcome::HandOff, .reason = std::move(why), .rate_limit = std::move(heard)};
}

ChainAttempt ChainAttempt::hand_off_if_limited(std::string why,
                                               std::optional<core::llm::protocols::RateLimitInfo> heard) {
    return {.outcome = Outcome::HandOffIfLimited, .reason = std::move(why), .rate_limit = std::move(heard)};
}

const ChainStep* ChainRecord::worker() const noexcept {
    const auto ran = std::ranges::find(steps | std::views::reverse, ChainStep::Kind::Ran, &ChainStep::kind);
    return ran == steps.rend() ? nullptr : &*ran;
}

bool ChainRecord::fell_back() const noexcept {
    const auto* ran = worker();
    return ran != nullptr && ran != &steps.front();
}

std::string ChainRecord::passed_over() const {
    const auto* ran = worker();
    const auto before = ran == nullptr ? steps.size() : static_cast<std::size_t>(ran - steps.data());
    return joined_reasons(std::span(steps).first(before));
}

ModelChainWalk::ModelChainWalk(core::config::ModelChain chain) : chain_(std::move(chain)) {}

const core::config::ModelCandidate* ModelChainWalk::next() {
    std::size_t index = started_ ? index_ + 1 : 0;
    started_ = true;
    for (; index < chain_.candidates.size(); ++index) {
        const auto& candidate = chain_.candidates[index];
        if (const auto skip = model_chain_skip_reason(candidate); !skip.empty()) {
            record_.steps.push_back(ChainStep{
                .model = label_of(candidate),
                .kind = ChainStep::Kind::Skipped,
                .reason = labelled(candidate, skip),
            });
            continue;
        }
        index_ = index;
        return &candidate;
    }
    index_ = chain_.candidates.size();
    return nullptr;
}

bool ModelChainWalk::settle(ChainAttempt attempt) {
    const auto& candidate = chain_.candidates.at(index_);
    observe_model_chain_provider(candidate.provider, attempt.rate_limit);
    if (attempt.outcome == ChainAttempt::Outcome::HandOffIfLimited) {
        // Whether the run stopped at a limit is its own report's to say, not
        // the cooldown another run left on the same provider.
        const auto limit = model_chain_run_limit(candidate.provider, attempt.rate_limit);
        if (limit.empty()) {
            attempt.outcome = ChainAttempt::Outcome::Done;
        } else {
            attempt.outcome = ChainAttempt::Outcome::HandOff;
            attempt.reason = attempt.reason.empty() ? limit : std::format("{} ({})", attempt.reason, limit);
        }
    }
    ChainStep step{.model = candidate.label()};
    switch (attempt.outcome) {
        case ChainAttempt::Outcome::Unavailable:
            step.kind = ChainStep::Kind::Unavailable;
            step.reason = labelled(candidate, attempt.reason);
            record_.steps.push_back(std::move(step));
            return true;
        case ChainAttempt::Outcome::Done:
            record_.steps.push_back(std::move(step));
            since_ran_ = record_.steps.size();
            return false;
        case ChainAttempt::Outcome::HandOff:
        case ChainAttempt::Outcome::HandOffIfLimited:
            step.handed_off = true;
            step.reason = labelled(candidate, attempt.reason);
            since_ran_ = record_.steps.size();
            record_.steps.push_back(std::move(step));
            return true;
    }
    return false;
}

bool ModelChainWalk::has_successor() const {
    if (index_ >= chain_.candidates.size()) return false;
    return std::ranges::any_of(chain_.candidates | std::views::drop(index_ + 1),
                               [](const core::config::ModelCandidate& candidate) {
                                   return model_chain_skip_reason(candidate).empty();
                               });
}

std::string ModelChainWalk::why() const {
    return joined_reasons(std::span(record_.steps).subspan(std::min(since_ran_, record_.steps.size())));
}

ChainRecord walk_model_chain(core::config::ModelChain chain,
                             const std::function<ChainAttempt(const ChainTurn&)>& attempt,
                             const std::function<bool()>& cancelled) {
    ModelChainWalk walk(std::move(chain));
    while (const auto* candidate = walk.next()) {
        if (cancelled && cancelled()) {
            walk.interrupt();
            break;
        }
        const bool go_on = walk.settle(attempt(ChainTurn{
            .candidate = *candidate,
            .falling_back = walk.falling_back(),
            .has_successor = walk.has_successor(),
            .why = walk.why(),
        }));
        if (!go_on) break;
    }
    return std::move(walk).take_record();
}

} // namespace core::llm::routing
