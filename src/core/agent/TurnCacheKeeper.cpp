#include "TurnCacheKeeper.hpp"

#include "../budget/TokenUsageFormatters.hpp"

#include <format>
#include <utility>

namespace core::agent {

namespace {

[[nodiscard]] std::string tokens(std::int64_t count) {
    return core::budget::formatters::CompactTokenCountFormatter{}.format(count);
}

} // namespace

TurnCacheKeeper::TurnCacheKeeper(Dependencies dependencies)
    : deps_(std::move(dependencies)) {}

void TurnCacheKeeper::wait_began(Notify notify) {
    std::uint64_t wait = 0;
    {
        std::lock_guard lock(mutex_);
        wait = ++wait_;
        waiting_ = true;
        renewals_ = 0;
        notify_ = std::move(notify);
    }
    arm(wait);
}

void TurnCacheKeeper::wait_ended() {
    std::lock_guard lock(mutex_);
    ++wait_;
    waiting_ = false;
    notify_ = {};
    deps_.cancel();
}

bool TurnCacheKeeper::current(std::uint64_t wait) const {
    return waiting_ && wait_ == wait;
}

void TurnCacheKeeper::arm(std::uint64_t wait) {
    // The agent is consulted without holding the lock, so the keeper never
    // waits on the agent's history lock while the agent might wait on it.
    const auto when = PromptCacheGuard(deps_.settings()).in_turn_renewal_at(deps_.state());
    if (!when.has_value()) return;
    std::lock_guard lock(mutex_);
    // Checked under the lock that wait_ended() cancels under: a stale wait
    // must not replace the timer of the one that followed it.
    if (!current(wait)) return;
    deps_.schedule(*when, [weak = weak_from_this(), wait] {
        if (const auto self = weak.lock()) self->due(wait);
    });
}

void TurnCacheKeeper::due(std::uint64_t wait) {
    {
        std::lock_guard lock(mutex_);
        if (!current(wait)) return;
    }
    const PromptCacheGuard policy(deps_.settings());
    const auto state = deps_.state();
    const auto now = deps_.now();
    const auto assessment = PromptCacheGuard::assess(state, now);
    // An expired cache has nothing left to keep: the next request writes it
    // either way, and a renewal now would only pay for that write early.
    if (assessment.warmth != PromptCacheWarmth::Warm) return;
    const auto when = policy.in_turn_renewal_at(state);
    if (!when.has_value()) return;
    if (now + std::chrono::seconds{1} < *when) {
        arm(wait);  // read since this was armed: follow its new lifetime
        return;
    }
    const int budget = PromptCacheGuard::in_turn_renewal_budget(assessment.profile);
    int number = 0;
    {
        std::lock_guard lock(mutex_);
        if (!current(wait) || renewals_ >= budget) return;
        number = ++renewals_;
    }
    deps_.renew(
        [weak = weak_from_this(), wait] {
            const auto self = weak.lock();
            if (!self) return false;
            std::lock_guard lock(self->mutex_);
            return self->current(wait);
        },
        [weak = weak_from_this(), wait, number, budget,
         profile = assessment.profile](Renewal renewal) {
            if (const auto self = weak.lock()) self->renewed(wait, renewal, number, budget, profile);
        });
}

void TurnCacheKeeper::renewed(std::uint64_t wait, const Renewal& renewal, int number,
                              int budget, const core::llm::PromptCacheProfile& profile) {
    {
        // Reported under the lock wait_ended() takes, so nothing reaches the
        // turn's status sink once its wait is over: the sink may refer to
        // front-end state that only lives as long as the turn.
        std::lock_guard lock(mutex_);
        if (!current(wait)) return;
        if (notify_) notify_(in_turn_renewal_notice(renewal, number, budget, profile));
    }
    // A failed renewal is not retried: the next one would most likely fail
    // the same way, and the cache it was meant to keep is gone by then.
    if (renewal.refreshed && number < budget) arm(wait);
}

std::string in_turn_renewal_notice(const TurnCacheKeeper::Renewal& renewal, int number,
                                   int budget, const core::llm::PromptCacheProfile& profile) {
    if (!renewal.refreshed) {
        return std::format(
            "\n\xe2\x9c\x97  Could not keep the prompt cache warm while the turn waits: {}.\n",
            renewal.error.empty() ? std::string("the provider returned an error") : renewal.error);
    }
    const std::string count =
        number >= budget ? std::format("{} of {}; no more while this wait lasts", number, budget)
                         : std::format("{} of {}", number, budget);
    const auto& usage = renewal.usage;
    if (usage.prompt_tokens > 0 && usage.cached_prompt_tokens == 0) {
        // The provider read nothing from its cache: it was already gone, and
        // this request paid to write it again.
        return std::format(
            "\n\xe2\x84\xb9  The prompt cache had already expired while the turn waited; "
            "{} tokens were re-sent ({}).\n",
            tokens(usage.prompt_tokens), count);
    }
    const auto minutes = std::chrono::duration_cast<std::chrono::minutes>(profile.ttl).count();
    const std::string lifetime = minutes % 60 == 0 && minutes >= 60
        ? std::format("{} h", minutes / 60)
        : std::format("{} min", minutes);
    if (usage.cached_prompt_tokens > 0) {
        return std::format(
            "\n\xe2\x9c\x93  Prompt cache kept warm while the turn waits: {} tokens read from the "
            "cache, renewed for {} ({}).\n",
            tokens(usage.cached_prompt_tokens), lifetime, count);
    }
    return std::format("\n\xe2\x9c\x93  Prompt cache kept warm while the turn waits, renewed for {} ({}).\n",
                       lifetime, count);
}

} // namespace core::agent
