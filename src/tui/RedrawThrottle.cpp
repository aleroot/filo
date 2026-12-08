#include "RedrawThrottle.hpp"

#include <utility>

namespace tui {

RedrawThrottle::RedrawThrottle(std::chrono::milliseconds min_interval,
                               std::function<void()> post)
    : min_interval_(min_interval),
      post_(std::move(post)),
      thread_([this] { run(); }) {}

RedrawThrottle::~RedrawThrottle() {
    stop();
}

void RedrawThrottle::request() {
    std::unique_lock lock(mutex_);
    if (stopping_ || deferred_) {
        // A redraw is already due at the end of the interval; it will show
        // this change too.
        return;
    }
    const auto now = Clock::now();
    if (now - last_post_ >= min_interval_) {
        last_post_ = now;
        lock.unlock();
        post_();
        return;
    }
    deferred_ = true;
    cv_.notify_one();
}

void RedrawThrottle::stop() {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
        deferred_ = false;
    }
    cv_.notify_one();
    if (thread_.joinable() && thread_.get_id() != std::this_thread::get_id()) {
        thread_.join();
    }
}

void RedrawThrottle::run() {
    std::unique_lock lock(mutex_);
    while (true) {
        cv_.wait(lock, [this] { return stopping_ || deferred_; });
        if (stopping_) {
            return;
        }
        // Only stop() can end the wait early; the deadline itself is fixed.
        const auto due = last_post_ + min_interval_;
        if (cv_.wait_until(lock, due, [this] { return stopping_; })) {
            return;
        }
        deferred_ = false;
        last_post_ = Clock::now();
        lock.unlock();
        post_();
        lock.lock();
    }
}

} // namespace tui
