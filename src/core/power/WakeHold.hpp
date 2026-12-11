#pragma once

#include "SleepInhibitor.hpp"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace core::power {

/// What a waiting thread waits for (see Waiting).
enum class WaitingOn {
    /// A question or permission prompt the user must answer.
    User,
    /// Work handed to another turn that keeps the computer awake by itself:
    /// a subagent, or forks the turn waits to report back.
    Delegates,
};

/// Keeps the computer awake for one piece of work (an agent turn) except
/// while all of it waits for the user. Someone who walked away from an open
/// question or permission prompt gets the computer's normal idle sleep; the
/// work picks up where it was when they answer, and the hold comes back with
/// it. A thread that still works for the hold while another waits (a command
/// running beside a prompt) keeps it.
///
/// Threads say what they work for with WorkingFor and that they wait with
/// Waiting. While no thread is marked at all (the turn streams a model
/// reply) the hold stays.
///
/// Destroying the hold releases it for good: a wait that ends afterwards
/// (the turn was stopped while its dialog was still open) takes nothing
/// back. Thread-safe.
class WakeHold final {
public:
    /// Prevents idle sleep from now on. When the platform refuses, the
    /// failure is logged and the work runs anyway.
    WakeHold(std::shared_ptr<SleepInhibitor> inhibitor, std::string reason);

    WakeHold(const WakeHold&) = delete;
    WakeHold& operator=(const WakeHold&) = delete;

    /// True while the computer is being kept awake.
    [[nodiscard]] bool holding() const;

    /// True while every thread working for the hold waits for delegated work
    /// and none for the user: the turn itself does nothing until the work it
    /// handed off reports back. False while it streams a model reply.
    [[nodiscard]] bool waiting_on_delegates() const;

private:
    friend class WorkingFor;
    friend class Waiting;

    /// Adds threads that work for the hold and threads that wait.
    void count(int working, int waiting, int waiting_on_user);
    void settle_unlocked();

    const std::shared_ptr<SleepInhibitor> inhibitor_;
    const std::string reason_;
    mutable std::mutex mutex_;
    /// Threads working for this hold, how many of them wait, and how many of
    /// those wait for the user rather than for delegated work.
    int working_ = 0;
    int waiting_ = 0;
    int waiting_on_user_ = 0;
    std::shared_ptr<SleepInhibitionLease> lease_;
};

/// Marks the calling thread as working for @p hold until destroyed, so code
/// that blocks on the user without knowing whose work it holds up (a front
/// end's permission prompt, the question tool) can set that work aside
/// through Waiting. Scopes nest, also across holds: a subagent's
/// permission request runs through its parent's gate on the subagent's
/// thread, so both turns are marked and both stand down. A thread counts
/// once per hold however deep it nests.
class WorkingFor {
public:
    explicit WorkingFor(std::weak_ptr<WakeHold> hold);
    ~WorkingFor();
    WorkingFor(const WorkingFor&) = delete;
    WorkingFor& operator=(const WorkingFor&) = delete;
};

/// While alive, the calling thread waits instead of working for the holds it
/// is marked for (see WorkingFor): for the user, or for something that keeps
/// the computer awake on its own while it works (a subagent's turn, another
/// thread's prompt). A hold stands down once every thread working for it
/// waits. Nested waits on one thread count once, as the outermost one says.
class Waiting {
public:
    explicit Waiting(WaitingOn on = WaitingOn::User);
    ~Waiting();
    Waiting(const Waiting&) = delete;
    Waiting& operator=(const Waiting&) = delete;

private:
    int on_user_ = 0;
    std::vector<std::weak_ptr<WakeHold>> holds_;
};

} // namespace core::power
