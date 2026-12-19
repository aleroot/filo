#pragma once

// TurnRateLimitMark — what a provider said about rate limits during one turn.
//
// A provider keeps its last rate-limit report across turns, so reading it
// after a failure can blame an older 429 (or a quota read) for a failure
// that had nothing to do with it. The mark notes the provider and how many
// reports it had answered requests with when the turn began; a later report
// from the same provider belongs to the turn.

#include "../llm/LLMProvider.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>

namespace core::agent {

class TurnRateLimitMark {
public:
    /// A turn begins on @p provider.
    void begin(const std::shared_ptr<core::llm::LLMProvider>& provider) {
        std::lock_guard lock(mutex_);
        provider_ = provider;
        revision_ = provider ? provider->rate_limit_revision() : 0;
    }

    /// The report @p current (the provider the agent uses now) answered a
    /// request of the turn with; nullopt when it sent none since the turn
    /// began, or it is not the provider the turn began on.
    [[nodiscard]] std::optional<core::llm::protocols::RateLimitInfo> heard(
        const std::shared_ptr<core::llm::LLMProvider>& current) const {
        std::shared_ptr<core::llm::LLMProvider> provider;
        std::uint64_t revision = 0;
        {
            std::lock_guard lock(mutex_);
            provider = provider_.lock();
            revision = revision_;
        }
        if (!provider || provider != current || provider->rate_limit_revision() == revision) {
            return std::nullopt;
        }
        return provider->last_response_rate_limit();
    }

private:
    mutable std::mutex mutex_;
    std::weak_ptr<core::llm::LLMProvider> provider_;
    std::uint64_t revision_ = 0;
};

} // namespace core::agent
