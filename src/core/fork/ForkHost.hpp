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
    Inheritance inheritance = Inheritance::full;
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
};

} // namespace core::fork
