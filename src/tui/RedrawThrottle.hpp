#pragma once

#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

namespace tui {

/// Limits how often state changes ask the UI to redraw.
///
/// Streaming wakes the UI once per token, reasoning delta and subagent delta.
/// FTXUI then draws as fast as its 60 fps loop allows, and every frame
/// re-lays out the live card and rewrites the whole terminal screen. Text
/// streaming reads the same at 30 fps, so redraws asked for within
/// `min_interval` of the previous one are merged into a single redraw at the
/// end of that interval. Nothing is dropped: the last request always yields a
/// redraw.
///
/// Only the posting is delayed. A frame drawn for any other reason (a key, a
/// resize, an animation tick) still shows the latest state, and input is
/// never throttled because terminal events do not pass through here.
///
/// `post` runs on the caller's thread when no redraw happened in the last
/// interval, otherwise on the throttle's own thread. It must be cheap and
/// thread-safe (MainApp posts an FTXUI event).
class RedrawThrottle final {
public:
    using Clock = std::chrono::steady_clock;

    RedrawThrottle(std::chrono::milliseconds min_interval, std::function<void()> post);
    ~RedrawThrottle();

    RedrawThrottle(const RedrawThrottle&) = delete;
    RedrawThrottle& operator=(const RedrawThrottle&) = delete;

    /// Asks for a redraw. Thread-safe and never blocks on the UI.
    void request();

    /// Drops a pending redraw and joins the thread; later requests do nothing.
    /// Idempotent.
    void stop();

private:
    void run();

    const std::chrono::milliseconds min_interval_;
    const std::function<void()> post_;

    std::mutex mutex_;
    std::condition_variable cv_;
    Clock::time_point last_post_{};
    bool deferred_ = false;
    bool stopping_ = false;
    std::thread thread_;
};

} // namespace tui
