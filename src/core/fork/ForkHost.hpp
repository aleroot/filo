#pragma once

// ForkHost — what the `fork` tool needs from the application that runs
// threads. The tool validates what the model asked for and renders what
// happened; the host owns threads, sessions and the screen. Only an
// interactive host with threads provides one.

#include "ForkLedger.hpp"
#include "ForkTypes.hpp"

#include <chrono>
#include <cstddef>
#include <expected>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::fork {

/// `fork start`, validated.
struct StartOrder {
    std::string title;
    std::string task;
    /// nullopt: the host chooses (ThreadForker: full when the fork works in
    /// the parent's own directory, whose prompt cache it can re-read; else
    /// answers).
    std::optional<Inheritance> inheritance = std::nullopt;
    /// The last of the user's prompts whose turn the fork keeps
    /// (cut_after_prompt): 1 the first, -1 the latest. nullopt: every turn.
    std::optional<int> at = std::nullopt;
    /// As the model wrote it; empty means the parent's working directory.
    std::string working_dir = {};
    Isolation isolation = Isolation::automatic;
    /// A branch, tag or commit for the fork's new branch to start from, in a
    /// worktree of its own and without the checkout's uncommitted changes.
    /// Empty: the fork continues from the checkout as it is.
    std::string base = {};
    /// Empty: the fork reports on its own.
    std::string group = {};
    std::string then = {};
    /// Show the fork instead of the parent once it starts.
    bool open = false;
    /// What the fork works on, for a program that starts forks (work mode):
    /// a name that stays the same across restarts, so the program finds the
    /// fork again. Empty for forks the model starts. No two forks of a
    /// thread without a delivery share one.
    std::string key = {};
};

/// A fork that started, and everything about it the model should know.
struct Started {
    std::string fork_id;
    std::string thread;
    std::string working_dir;
    std::string group;
    Isolation isolation = Isolation::shared;
    std::string isolation_reason;
    std::string branch = {};
    /// What the branch started from, when the order named a base.
    std::string base = {};
    std::size_t inherited_messages = 0;
    /// What the fork inherited, and whether the host chose it.
    Inheritance inheritance = Inheritance::full;
    bool inheritance_chosen = false;
    /// Set when the order named `at`: the turns the fork kept.
    std::optional<std::size_t> kept_prompts = std::nullopt;
    std::size_t prompts = 0;
    std::string last_kept_prompt = {};
    std::string first_dropped_prompt = {};
    /// The fork's first request re-reads the parent's prompt cache.
    bool cache_shared = false;
    std::string cache_note;
    /// Filo's file tools cannot write the parent's checkout.
    bool writes_confined = true;
    std::string scope_note;
    bool opened = false;
};

/// A fork as `status` and `wait` describe it.
struct ForkView {
    Member member;
    std::string thread;
    /// A turn of the fork runs right now.
    bool running = false;
    /// Why a fork without a delivery is not running; nullopt while it runs
    /// or once it delivers. Lets the parent tell a failed fork from one
    /// waiting on a prompt, and know to resume it.
    std::optional<Halt> halt = std::nullopt;
    /// Completes the halt's phrase (a quota's reset time, …); empty when
    /// there is nothing to add.
    std::string halt_detail = {};
};

struct StatusReport {
    /// Set when the caller is itself a fork.
    std::optional<Origin> origin;
    std::vector<ForkView> forks;
    std::vector<Group> groups;
};

/// `fork wait`: a group, some forks, or (both empty) every fork still working.
struct WaitOrder {
    std::string group = {};
    std::vector<std::string> forks = {};
    std::chrono::seconds timeout{600};
};

struct WaitResult {
    /// Every fork waited for has delivered.
    bool complete = false;
    bool cancelled = false;
    /// Every fork waited for that has not delivered has stopped: its turn
    /// ended (an error, an interruption, a question for the user) and it
    /// will not deliver unless someone resumes it.
    bool stopped = false;
    std::vector<ForkView> forks;
    /// The report the forks' deliveries make; empty unless complete.
    std::string report;
};

/// `fork resume`: a group, some forks, or (both empty) every fork of the
/// caller that halted without delivering.
struct ResumeOrder {
    std::string group = {};
    std::vector<std::string> forks = {};
};

/// One fork a resume reached, and what became of it.
struct ResumedFork {
    std::string fork_id;
    std::string title;
    /// A turn was started (or queued) for it.
    bool resumed = false;
    /// It was already running; there was nothing to do.
    bool running = false;
    /// It waits for the user (a question or an approval): only an answer in
    /// its thread moves it on, so it is left as it is.
    bool asking = false;
    /// It already delivered; there is nothing to resume.
    bool delivered = false;
    /// Why it could not be resumed; empty when it was.
    std::string error = {};
};

struct Resumed {
    /// In the order they were reached.
    std::vector<ResumedFork> forks;
};

/// `fork tell`: a message for a group, some forks, or (both empty) every
/// fork still working.
struct TellOrder {
    std::string message;
    std::string group = {};
    std::vector<std::string> forks = {};
};

/// One fork a message was meant for, and what became of it.
struct ToldFork {
    std::string fork_id;
    std::string title;
    /// Its conversation has the message.
    bool told = false;
    /// It reads the message now, or when the turn it runs ends. False for a
    /// halted fork, which reads it once something continues it.
    bool running = false;
    /// Why the message did not reach it; empty when it did.
    std::string error = {};
};

struct Told {
    /// In start order.
    std::vector<ToldFork> forks;
};

/// `fork deliver`, validated.
struct DeliverOrder {
    Outcome outcome = Outcome::done;
    std::string summary;
    std::string artifacts = {};
    std::string verification = {};
};

struct Delivered {
    std::string parent_id;
    std::string group;
    /// The parent's thread is open in this Filo, so it hears now; otherwise
    /// it hears when it is next opened.
    bool parent_present = false;
};

/// `fork land`: a group, some forks, or (both empty) every fork with work to
/// land.
struct LandOrder {
    std::string group = {};
    std::vector<std::string> forks = {};
    Landing how = Landing::changes;
};

/// One fork's work, landed or refused.
struct LandedFork {
    std::string fork_id;
    std::string title;
    std::string branch;
    /// Where the work went.
    std::string checkout;
    bool landed = false;
    /// Why it did not land; empty when it did.
    std::string error = {};
    /// The files it changed in the checkout, relative to it.
    std::vector<std::string> files = {};
    std::string merge_commit = {};
    /// What of the worktree and branch could not be removed after landing.
    std::string leftover = {};
};

struct LandReport {
    Landing how = Landing::changes;
    /// A fork landed its own work, and its worktree is gone from under it.
    bool own_work = false;
    /// In the order they landed; landing stops at the first refusal, which
    /// is the last entry.
    std::vector<LandedFork> forks;
};

class ForkHost {
public:
    virtual ~ForkHost() = default;

    /// Forks the conversation of session @p caller.
    [[nodiscard]] virtual std::expected<Started, std::string> start(
        std::string_view caller, const StartOrder& order) = 0;

    /// The forks @p caller started (of @p group, when set) and, for a fork,
    /// where it came from.
    [[nodiscard]] virtual std::expected<StatusReport, std::string> status(
        std::string_view caller, std::string_view group) = 0;

    /// Blocks until the forks deliver, every fork without a delivery has
    /// stopped, @p order times out, or @p cancelled.
    [[nodiscard]] virtual std::expected<WaitResult, std::string> wait(
        std::string_view caller, const WaitOrder& order,
        const std::function<bool()>& cancelled) = 0;

    /// Records the delivery of fork @p caller and tells its parent.
    [[nodiscard]] virtual std::expected<Delivered, std::string> deliver(
        std::string_view caller, const DeliverOrder& order) = 0;

    /// Resumes forks of @p caller that halted without delivering, reopening
    /// a closed thread from its saved session so it can be continued. Only
    /// an interactive host with threads can; the default refuses.
    [[nodiscard]] virtual std::expected<Resumed, std::string> resume(
        std::string_view /*caller*/, const ResumeOrder& /*order*/) {
        return std::unexpected("Resuming forks needs Filo's interactive threads, which this "
                               "session does not have.");
    }

    /// Hands a message to forks of @p caller that have not delivered. Only an
    /// interactive host with threads can; the default refuses.
    [[nodiscard]] virtual std::expected<Told, std::string> tell(
        std::string_view /*caller*/, const TellOrder& /*order*/) {
        return std::unexpected("Telling forks needs Filo's interactive threads, which this "
                               "session does not have.");
    }

    /// Brings the work of forks @p caller started in worktrees into the
    /// checkout each stands in for, then removes the worktree and branch.
    [[nodiscard]] virtual std::expected<LandReport, std::string> land(
        std::string_view caller, const LandOrder& order) = 0;
};

} // namespace core::fork
