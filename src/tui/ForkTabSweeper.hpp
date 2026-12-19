#pragma once

// ForkTabSweeper — closes the tabs of finished forks the model started.
//
// ForkTabCloser holds the rules (which tab may close, when, what the parent
// reads); this class applies them to the live threads: it gathers each tab's
// facts, closes the tabs whose time is up and tells their parents, and keeps
// a background look-out that schedules that on the UI thread while any tab
// the model opened is still open.
//
// Everything it needs from the application goes through Port, as with
// ThreadForker: MainApp wires it, tests drive it with fakes.

#include "ThreadRuntime.hpp"

#include <chrono>
#include <functional>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>

namespace tui {

class ForkTabSweeper final {
public:
    using Clock = std::chrono::system_clock;

    struct Port {
        /// How long a finished tab waits untouched now; nullopt: it never closes.
        std::function<std::optional<std::chrono::seconds>()> delay;
        /// @p thread still holds something a close would cut short: work, a
        /// question or approval, a draft in its composer.
        std::function<bool(const ThreadRuntime::Ptr& thread)> busy;
        /// Closes @p session_id's thread; the reason when it cannot.
        std::function<std::optional<std::string>(std::string_view session_id)> close;
        /// Adds a line to @p thread's transcript.
        std::function<void(const ThreadRuntime::Ptr& thread, std::string line)> notify;
        /// Draws the screen again, so a countdown moves.
        std::function<void()> repaint;
        /// Runs @p task on the UI thread; false once the UI stopped.
        std::function<bool(std::function<void()> task)> post;
        std::function<Clock::time_point()> now = [] { return Clock::now(); };
    };

    ForkTabSweeper(ThreadRuntimeRegistry& threads, Port port);
    ForkTabSweeper(const ForkTabSweeper&) = delete;
    ForkTabSweeper& operator=(const ForkTabSweeper&) = delete;
    /// Stops the look-out.
    ~ForkTabSweeper();

    /// Starts the background look-out: every @p period, while a tab the
    /// model opened is open, posts sweep() to the UI thread.
    void start(std::chrono::milliseconds period = std::chrono::seconds(5));

    /// The share of the wait still ahead for @p thread's tab, 1 down to 0;
    /// nullopt when it is not on its way to closing. For the tab bar.
    [[nodiscard]] std::optional<double> closing(const ThreadRuntime::Ptr& thread) const;

    /// On the UI thread: closes the tabs whose time is up, tells each parent
    /// once which of its forks went, and repaints while any counts down.
    void sweep();

private:
    [[nodiscard]] std::optional<Clock::time_point> closes_at(
        const ThreadRuntime::Ptr& thread, std::optional<std::chrono::seconds> delay) const;

    ThreadRuntimeRegistry& threads_;
    Port port_;
    /// Last, so it stops before anything it reads goes.
    std::jthread lookout_;
};

} // namespace tui
