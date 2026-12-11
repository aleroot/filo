#include "WakeHold.hpp"

#include "core/logging/Logger.hpp"

#include <algorithm>
#include <exception>
#include <utility>

namespace core::power {
namespace {

struct Marked {
    std::weak_ptr<WakeHold> hold;
    /// False when an outer scope on this thread already counts the hold.
    bool counted = false;
};

/// The holds the calling thread works for, innermost last.
thread_local std::vector<Marked> working_for;
/// How many Waiting scopes are open on the calling thread.
thread_local int waiting_depth = 0;

[[nodiscard]] bool same_hold(const std::weak_ptr<WakeHold>& a, const std::weak_ptr<WakeHold>& b) {
    return !a.owner_before(b) && !b.owner_before(a);
}

} // namespace

WakeHold::WakeHold(std::shared_ptr<SleepInhibitor> inhibitor, std::string reason)
    : inhibitor_(std::move(inhibitor))
    , reason_(std::move(reason)) {
    std::lock_guard lock(mutex_);
    settle_unlocked();
}

bool WakeHold::holding() const {
    std::lock_guard lock(mutex_);
    return lease_ != nullptr && lease_->is_active();
}

bool WakeHold::waiting_on_delegates() const {
    std::lock_guard lock(mutex_);
    return waiting_ > 0 && waiting_ == working_ && waiting_on_user_ == 0;
}

void WakeHold::count(int working, int waiting, int waiting_on_user) {
    std::lock_guard lock(mutex_);
    working_ += working;
    waiting_ += waiting;
    waiting_on_user_ += waiting_on_user;
    settle_unlocked();
}

void WakeHold::settle_unlocked() {
    const bool wanted = waiting_ == 0 || working_ > waiting_;
    if (!wanted) {
        lease_.reset();
        return;
    }
    if (lease_ || !inhibitor_) return;
    try {
        lease_ = inhibitor_->inhibit(reason_);
    } catch (const std::exception& error) {
        core::logging::warn("Could not prevent idle system sleep: {}", error.what());
    } catch (...) {
        core::logging::warn("Could not prevent idle system sleep: unknown error");
    }
}

WorkingFor::WorkingFor(std::weak_ptr<WakeHold> hold) {
    const bool counted = !hold.expired()
        && std::ranges::none_of(working_for, [&](const Marked& marked) {
               return same_hold(marked.hold, hold);
           });
    if (counted) {
        if (const auto locked = hold.lock()) locked->count(+1, 0, 0);
    }
    working_for.push_back({std::move(hold), counted});
}

WorkingFor::~WorkingFor() {
    const auto marked = std::move(working_for.back());
    working_for.pop_back();
    if (!marked.counted) return;
    if (const auto hold = marked.hold.lock()) hold->count(-1, 0, 0);
}

Waiting::Waiting(WaitingOn on)
    : on_user_(on == WaitingOn::User ? 1 : 0) {
    if (waiting_depth++ > 0) return;
    for (const auto& marked : working_for) {
        if (!marked.counted) continue;
        if (const auto hold = marked.hold.lock()) {
            hold->count(0, +1, +on_user_);
            holds_.push_back(hold);
        }
    }
}

Waiting::~Waiting() {
    --waiting_depth;
    for (const auto& weak : holds_) {
        if (const auto hold = weak.lock()) hold->count(0, -1, -on_user_);
    }
}

} // namespace core::power
