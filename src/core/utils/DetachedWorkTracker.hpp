#pragma once

#include "../logging/Logger.hpp"

/**
 * @file DetachedWorkTracker.hpp
 * @brief A bounded observation point for threads that are detached on purpose.
 *
 * Some work must never block its caller. A task worker cannot be joined without
 * letting a non-cooperative tool hang the cancellation of that task, and an
 * agent's tool loop is detached for the same reason, so both outlive the call
 * that started them. Whatever such a thread still touches — session state, or
 * the singletons a process destroys on exit — can therefore be freed underneath
 * it, which is a crash that arrives *after* the caller reported success.
 *
 * This does not make those threads joinable and does not change why they are
 * detached. It counts them, so a caller that is about to destroy such state can
 * wait for them within a bound and be told whether they finished. Waiting is
 * always optional and always time-limited: a thread that never ends costs its
 * waiter the timeout and nothing more.
 */

#include <chrono>
#include <cstddef>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>

namespace core::utils {

class DetachedWorkTracker {
public:
    /// One unit of detached work in flight, counted from its construction
    /// until the last ticket moved from it is destroyed.
    class Ticket {
    public:
        explicit Ticket(DetachedWorkTracker& tracker) noexcept : tracker_(&tracker) {
            tracker_->enter();
        }
        Ticket(Ticket&& other) noexcept : tracker_(std::exchange(other.tracker_, nullptr)) {}
        Ticket& operator=(Ticket&&) = delete;
        Ticket(const Ticket&) = delete;
        Ticket& operator=(const Ticket&) = delete;
        ~Ticket() {
            if (tracker_) tracker_->leave();
        }

    private:
        DetachedWorkTracker* tracker_;
    };

    /// Work wrapped by track(). The ticket is declared first so that it is
    /// destroyed after the work: the work's captures (an agent, a provider,
    /// a callback) are gone before the count drops. A ticket taken in the
    /// thread body would drop it while those captures were still alive.
    template <typename Work>
    class Tracked {
    public:
        Tracked(Ticket ticket, Work work, std::string session_id)
            : ticket_(std::move(ticket))
            , session_id_(std::move(session_id))
            , work_(std::move(work)) {}
        Tracked(Tracked&&) = default;
        Tracked& operator=(Tracked&&) = delete;

        decltype(auto) operator()() {
            const core::logging::LogSessionScope session_scope(session_id_);
            return std::invoke(work_);
        }

    private:
        Ticket ticket_;
        std::string session_id_;
        Work work_;
    };

    /**
     * @brief Counts @p work, on the process-wide tracker, from now until the
     * callable and everything it captured are destroyed.
     *
     * Every detached thread is started with it:
     * `std::thread(DetachedWorkTracker::track(work)).detach()`. Counting
     * starts before the thread exists, so there is no moment when it runs
     * uncounted.
     */
    template <typename Work>
    [[nodiscard]] static auto track(Work&& work) {
        return Tracked<std::decay_t<Work>>(Ticket(instance()), std::forward<Work>(work),
                                          core::logging::current_log_session_id());
    }

    /// Wait until all tracked work has ended, or @p timeout elapses.
    /// @return false when work was still in flight at that point.
    bool wait_for_idle(std::chrono::milliseconds timeout);

    /// Units of detached work currently in flight.
    [[nodiscard]] std::size_t active() const noexcept;

    /**
     * @brief Lets the process end only once no detached work is left.
     *
     * Waits up to @p timeout. Work still running then would outlive what it
     * uses, so the process ends right here with @p exit_code instead: output
     * and logs are flushed, and no destructor runs, so nothing that work
     * still touches is ever freed under it. Returns only when the work ended.
     */
    static void settle_or_exit_now(std::chrono::milliseconds timeout, int exit_code);

    /**
     * @brief The process-wide tracker for detached agent and task threads.
     *
     * Deliberately never destroyed: a detached thread can report its exit while
     * the process is tearing down its statics, and destroying the tracker then
     * would trade one use-after-free for another.
     */
    [[nodiscard]] static DetachedWorkTracker& instance() noexcept;

private:
    void enter() noexcept;
    void leave() noexcept;

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::size_t active_ = 0;
};

} // namespace core::utils
