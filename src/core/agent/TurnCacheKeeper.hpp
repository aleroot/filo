#pragma once

#include "PromptCacheGuard.hpp"
#include "../llm/Models.hpp"

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>

namespace core::agent {

/// Keeps a conversation's prompt cache warm while its turn waits between two
/// of its own requests: a build or test that outlives the cache, a subagent
/// at work, a permission or question dialog the user has not answered yet.
/// The idle watch of a front end covers the time between turns; without this
/// the next request of a turn that waited longer than the cache lifetime
/// re-writes the whole context.
///
/// A wait opens when the turn starts and after every successful request, and
/// closes when the next request starts or the turn ends. Within one wait the
/// cache is renewed shortly before it expires, at most
/// PromptCacheGuard::in_turn_renewal_budget times. The decisions are
/// PromptCacheGuard's; everything that touches the agent, a clock or a timer
/// comes through Dependencies, so tests drive it without either.
///
/// Thread-safe. Timer tasks and renewal callbacks hold the keeper weakly.
class TurnCacheKeeper final : public std::enable_shared_from_this<TurnCacheKeeper> {
public:
    using Clock = std::chrono::system_clock;

    /// What one renewal did.
    struct Renewal {
        bool refreshed = false;
        core::llm::TokenUsage usage = {};
        std::string error = {};
    };

    using Notify = std::function<void(const std::string&)>;

    struct Dependencies {
        /// The conversation's cache as the next request would read it.
        std::function<PromptCacheState()> state;
        /// The thresholds in force now.
        std::function<PromptCacheGuardSettings()> settings;
        /// Re-sends the last request unless `still_wanted`, asked right
        /// before it goes out, says the wait is over; `done` runs once, on
        /// any thread.
        std::function<void(std::function<bool()> still_wanted,
                           std::function<void(Renewal)> done)> renew;
        /// Runs `task` at `when`, replacing whatever was scheduled before.
        std::function<void(Clock::time_point when, std::function<void()> task)> schedule;
        /// Drops the scheduled task, if any.
        std::function<void()> cancel;
        std::function<Clock::time_point()> now;
    };

    explicit TurnCacheKeeper(Dependencies dependencies);

    /// The turn starts waiting; @p notify, when set, receives one status line
    /// per renewal. It is called under the keeper's lock, never after
    /// wait_ended() returns, so it must not call back into the keeper.
    void wait_began(Notify notify);

    /// The turn sends a request or ends. A renewal that has not gone out yet
    /// is dropped; one already sent finishes, but neither reports nor
    /// re-arms.
    void wait_ended();

private:
    void arm(std::uint64_t wait);
    void due(std::uint64_t wait);
    void renewed(std::uint64_t wait, const Renewal& renewal, int number, int budget,
                 const core::llm::PromptCacheProfile& profile);
    [[nodiscard]] bool current(std::uint64_t wait) const;

    const Dependencies deps_;
    mutable std::mutex mutex_;
    /// Identifies the open wait; bumped by every open and close, so a timer or
    /// a renewal from an earlier wait recognises itself as stale.
    std::uint64_t wait_ = 0;
    bool waiting_ = false;
    int renewals_ = 0;
    Notify notify_;
};

/// The status line for an in-turn renewal: the @p number th of @p budget.
[[nodiscard]] std::string in_turn_renewal_notice(const TurnCacheKeeper::Renewal& renewal,
                                                 int number, int budget,
                                                 const core::llm::PromptCacheProfile& profile);

} // namespace core::agent
