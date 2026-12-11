#include "DetachedWorkTracker.hpp"

#include "../logging/Logger.hpp"

#include <cstdio>
#include <cstdlib>
#include <iostream>

namespace core::utils {

bool DetachedWorkTracker::wait_for_idle(std::chrono::milliseconds timeout) {
    std::unique_lock lock(mutex_);
    return cv_.wait_for(lock, timeout, [&] { return active_ == 0; });
}

std::size_t DetachedWorkTracker::active() const noexcept {
    std::lock_guard lock(mutex_);
    return active_;
}

DetachedWorkTracker& DetachedWorkTracker::instance() noexcept {
    static DetachedWorkTracker* const tracker = new DetachedWorkTracker();
    return *tracker;
}

void DetachedWorkTracker::settle_or_exit_now(std::chrono::milliseconds timeout, int exit_code) {
    auto& tracker = instance();
    if (tracker.wait_for_idle(timeout)) return;
    core::logging::warn("Exiting without teardown: {} detached work thread(s) still running",
                        tracker.active());
    std::cout.flush();
    std::cerr.flush();
    std::fflush(nullptr);
    std::_Exit(exit_code);
}

void DetachedWorkTracker::enter() noexcept {
    std::lock_guard lock(mutex_);
    ++active_;
}

void DetachedWorkTracker::leave() noexcept {
    {
        std::lock_guard lock(mutex_);
        --active_;
    }
    cv_.notify_all();
}

} // namespace core::utils
