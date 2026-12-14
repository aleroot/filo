#pragma once

// Work mode: tasks become forks, looked after while nobody watches.
//
// A TaskSource says what there is to do (the notebook's queued notes are the
// first source). While work mode is on, the WorkRunner starts each task as a
// fork of the conversation that turned it on: a thread of its own, in a
// worktree on a branch of its own, given the task and nothing else. Forks
// already isolate, report and land their work, so the runner adds only the
// care a fork needs while nobody watches: a reminder when it forgets to
// deliver, a wait for the quota to come back when it ran out, a checkpoint
// commit when it stops, and a report at the end.
//
// Every fork the runner starts carries the task's key (StartOrder::key), so
// the runner finds its forks again after a restart, and a fork that started
// just before Filo closed is not started twice.
//
// Two ways to run it:
//   - open-ended (`/note work on`): until it is turned off;
//   - with an end time (`/note work until 07:30`, `for 6h`): the same,
//     unattended. When nothing is ready it lets the source pick more
//     (WorkSettings::pick), routers spend the quota that expires before the
//     end time first (core::llm::routing::set_quota_spend_deadline), forks
//     stop at the end time and a report is left with the source.
//
// WorkSession (WorkSession.hpp) runs a WorkRunner on a thread of its own.

#include "core/fork/ForkHost.hpp"

#include <chrono>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace core::work {

using WorkClock = std::chrono::system_clock;

/// The settings work mode runs with (`work_*` in settings.json).
struct WorkSettings {
    /// Forks work mode keeps working at once, 1 to ForkLedger::kMaxWorkingForks.
    std::size_t max_forks = 2;
    /// With an end time, when nothing is ready, let the source pick tasks.
    bool pick = true;
    /// Work stops at this time. Unset: until work mode is turned off.
    std::optional<WorkClock::time_point> deadline = std::nullopt;
    /// No task starts this close to the deadline: it could not finish.
    std::chrono::minutes reserve{20};
};

/// The end time `/note work until` uses when settings name none.
inline constexpr std::string_view kDefaultEndTime = "07:30";

/// At most this many tasks are picked in one run.
inline constexpr std::size_t kMaxPicksPerRun = 6;

/// The settings from configuration values (empty: default):
/// `work_parallel_forks` ("1".."4") and `work_pick` (on/off).
[[nodiscard]] WorkSettings work_settings_from(std::string_view parallel_forks, std::string_view pick);

/// @p settings ending at @p until (parse_work_deadline), or unchanged when
/// @p until is empty. Fails when it cannot be read or leaves no more than the
/// reserve: nothing could start.
[[nodiscard]] std::expected<WorkSettings, std::string> with_end_time(WorkSettings settings, std::string_view until,
                                                                    WorkClock::time_point now);

/// The next time the clock reads @p text ("07:30", "7:30", "7"), local
/// time, after @p now; or @p now plus a duration ("6h", "1h30m", "90m").
[[nodiscard]] std::expected<WorkClock::time_point, std::string> parse_work_deadline(std::string_view text,
                                                                                   WorkClock::time_point now);

/// Local time as `07:30`, and as `Mon 14 Dec, 07:30`.
[[nodiscard]] std::string clock_text(WorkClock::time_point time);
[[nodiscard]] std::string day_text(WorkClock::time_point time);

/// What every unattended fork is told, whatever its source: decide instead
/// of asking, verify, commit as it goes, never push, deliver.
[[nodiscard]] std::string unattended_rules();

/// The prompt that reminds a fork to deliver, and the one that continues a
/// fork whose turn ended on a failure.
[[nodiscard]] std::string nudge_prompt();
[[nodiscard]] std::string resume_prompt();

/// One thing to do, as a source describes it.
struct Task {
    /// Names the task across restarts; it becomes the fork's
    /// StartOrder::key. TaskSource::owns recognises it.
    std::string key;
    /// What reports call it.
    std::string label;
    /// Where it comes from, when that is not the label (the note a list
    /// item belongs to).
    std::string context = {};
    /// Why the source picked it on its own; empty when the user asked.
    std::string picked = {};
    /// The fork it becomes; the runner sets its key.
    core::fork::StartOrder order = {};
};

/// Where tasks come from: the notebook (core::notes::NotesSource), and
/// later anything else that holds work (issues, a TODO file, …).
///
/// The runner calls a source from one thread. It records what a fork did by
/// the fork's id and the task's key, so a source never keeps state the
/// fork ledger already has.
class TaskSource {
public:
    virtual ~TaskSource() = default;

    /// Claims the source for one run, so two runs never work it at once (two
    /// Filo windows on one project). WorkSession calls open() and close() on
    /// the run's thread.
    [[nodiscard]] virtual std::expected<void, std::string> open() = 0;
    virtual void close() = 0;
    /// Where the source is, as the user knows it (the notebook's folder).
    [[nodiscard]] virtual std::string location() const = 0;
    /// What is waiting, for the line that starts a run ("3 queued notes");
    /// empty when nothing is.
    [[nodiscard]] virtual std::string backlog() = 0;

    /// Reads the source again; the runner calls it at the start of a pass.
    [[nodiscard]] virtual std::expected<void, std::string> refresh() = 0;
    /// Whether @p key names a task of this source.
    [[nodiscard]] virtual bool owns(std::string_view key) const = 0;
    /// The tasks to start now, in order. @p forks are the caller's forks by
    /// id, so a task can start from the branch of the one before it.
    [[nodiscard]] virtual std::vector<Task> ready(const std::map<std::string, core::fork::ForkView>& forks) = 0;
    /// Records that fork @p fork_id works on task @p key. Called again for a
    /// fork found working whose record is missing; does nothing when the
    /// record is there.
    [[nodiscard]] virtual std::expected<void, std::string> started(std::string_view key,
                                                                   std::string_view fork_id) = 0;
    /// Records that fork @p fork_id finished task @p key. False when there
    /// was nothing left to record (done already, or the task is gone).
    [[nodiscard]] virtual std::expected<bool, std::string> done(std::string_view key, std::string_view fork_id) = 0;

    /// One question to a model, for picking.
    using Ask = std::function<std::expected<std::string, std::string>(std::string prompt)>;
    struct Pick {
        std::string label;
        std::string reason;
    };
    /// Picks up to @p at_most tasks nobody asked for, for a run with an end
    /// time whose queue is empty; they are ready() from the next pass. The
    /// default picks nothing.
    [[nodiscard]] virtual std::expected<std::vector<Pick>, std::string> pick(std::size_t at_most, const Ask& ask) {
        (void)at_most;
        (void)ask;
        return std::vector<Pick>{};
    }
    /// Ends a run: picked tasks that never started go back, and the report
    /// is kept. Returns where the report is.
    [[nodiscard]] virtual std::expected<std::string, std::string> wrap_up(std::string_view title,
                                                                          std::string_view report) = 0;
};

/// What a fork work mode started is doing.
enum class WorkForkState {
    Working,    ///< A turn runs.
    Stopped,    ///< Its turn ended without a delivery: it holds a slot until
                ///< someone resumes it.
    Delivered,  ///< It reported done.
    Landed,     ///< It reported done and its work landed in the checkout.
    Blocked,    ///< It reported blocked.
    Closed,     ///< Its session no longer exists, so it can never deliver.
};

[[nodiscard]] std::string_view to_string(WorkForkState state) noexcept;
[[nodiscard]] WorkForkState state_of(const core::fork::ForkView& view);

/// Whether a fork in this state holds a ledger slot: every fork without a
/// delivery does, running or stopped, as ForkLedger::admit counts them.
[[nodiscard]] constexpr bool holds_slot(WorkForkState state) noexcept {
    return state == WorkForkState::Working || state == WorkForkState::Stopped;
}

/// What work mode needs from the application about the threads of its forks.
class WorkHost {
public:
    virtual ~WorkHost() = default;

    struct Turn {
        /// The fork's thread is open in this Filo.
        bool exists = false;
        /// A turn of it runs (or is queued to run).
        bool active = false;
        /// Its last turn ended on an error.
        bool failed = false;
        /// When that error was a usage limit: when the quota comes back.
        std::optional<WorkClock::time_point> quota_back = std::nullopt;
        /// The turn waits for the user: a tool approval or a question.
        bool waiting_for_user = false;
    };
    [[nodiscard]] virtual Turn turn(std::string_view fork_id) = 0;
    /// Starts a turn of the fork with @p prompt.
    virtual void send(std::string_view fork_id, std::string prompt) = 0;
    /// Asks the fork's running turn to stop.
    virtual void stop(std::string_view fork_id) = 0;
    /// Opens the fork's thread from its saved session (after a restart), so
    /// it can be continued; the next pass sees it.
    virtual void open(std::string_view fork_id) = 0;
    /// A line for the thread that turned work mode on.
    virtual void report(std::string text) = 0;
    /// One model call, for picking; @p cancelled turns true when the run
    /// is being stopped.
    [[nodiscard]] virtual std::expected<std::string, std::string> complete(std::string prompt,
                                                                           std::function<bool()> cancelled) = 0;
    /// Commits everything uncommitted in @p worktree; the new commit, empty
    /// when there was nothing to commit.
    [[nodiscard]] virtual std::expected<std::string, std::string> checkpoint(
        const std::filesystem::path& worktree, std::string message) = 0;
    /// Why the run cannot go on (the thread that turned it on closed), or
    /// nullopt. Asked before every pass.
    [[nodiscard]] virtual std::optional<std::string> cannot_continue() = 0;
    /// After every pass: the caller hears its forks' deliveries.
    virtual void after_pass() = 0;
};

/// A WorkHost made of functions, for an application whose pieces are
/// lambdas. Every function must be set.
class FunctionWorkHost final : public WorkHost {
public:
    std::function<Turn(std::string_view)> on_turn;
    std::function<void(std::string_view, std::string)> on_send;
    std::function<void(std::string_view)> on_stop;
    std::function<void(std::string_view)> on_open;
    std::function<void(std::string)> on_report;
    std::function<std::expected<std::string, std::string>(std::string, std::function<bool()>)> on_complete;
    std::function<std::expected<std::string, std::string>(const std::filesystem::path&, std::string)> on_checkpoint;
    std::function<std::optional<std::string>()> on_cannot_continue;
    std::function<void()> on_after_pass;

    Turn turn(std::string_view fork_id) override { return on_turn(fork_id); }
    void send(std::string_view fork_id, std::string prompt) override { on_send(fork_id, std::move(prompt)); }
    void stop(std::string_view fork_id) override { on_stop(fork_id); }
    void open(std::string_view fork_id) override { on_open(fork_id); }
    void report(std::string text) override { on_report(std::move(text)); }
    std::expected<std::string, std::string> complete(std::string prompt, std::function<bool()> cancelled) override {
        return on_complete(std::move(prompt), std::move(cancelled));
    }
    std::expected<std::string, std::string> checkpoint(const std::filesystem::path& worktree,
                                                       std::string message) override {
        return on_checkpoint(worktree, std::move(message));
    }
    std::optional<std::string> cannot_continue() override { return on_cannot_continue(); }
    void after_pass() override { on_after_pass(); }
};

/// Commits everything uncommitted in the git worktree @p worktree with
/// @p message, hooks skipped (a checkpoint, not a release). Returns the short
/// commit id, or empty when there was nothing to commit.
[[nodiscard]] std::expected<std::string, std::string> checkpoint_worktree(const std::filesystem::path& worktree,
                                                                         std::string_view message);

/// One task work mode started.
struct WorkTask {
    enum class State {
        Working,
        /// Waiting to continue: its quota is spent, or its turn failed.
        Waiting,
        Delivered,
        Blocked,
        /// Left for the user: it kept failing, or kept ending without a
        /// delivery.
        GaveUp,
        /// Stopped at the deadline.
        Stopped,
    };

    std::string fork_id;
    std::string thread;
    std::string branch;
    std::filesystem::path worktree;
    std::string key;
    std::string label;
    std::string context;
    std::string picked;
    /// The source recorded that this fork works on the task.
    bool recorded = true;
    State state = State::Working;
    WorkClock::time_point started{};
    /// The fork's delivery summary, or why it was left.
    std::string summary;
    /// Checkpoint commits made when its turns stopped.
    std::vector<std::string> checkpoints;
    std::size_t nudges = 0;
    std::size_t failures = 0;
    /// Continues at this time (Waiting).
    std::optional<WorkClock::time_point> resume_at = std::nullopt;
    /// A follow-up was sent at this time and its turn has not been seen yet.
    std::optional<WorkClock::time_point> sent_at = std::nullopt;
    /// A stop was sent at the deadline.
    bool stopping = false;
    /// Its turn waits for the user (an approval, a question); told once.
    bool waiting_for_user = false;
    /// Its thread was not open, and opening it was asked at this time.
    std::optional<WorkClock::time_point> reopen_asked = std::nullopt;
};

[[nodiscard]] std::string_view to_string(WorkTask::State state) noexcept;

/// One run of work mode: from on to off, or until the end time. Its passes
/// run on one thread; summary() and tasks() may be read from any.
class WorkRunner {
public:
    WorkRunner(std::unique_ptr<TaskSource> source, core::fork::ForkHost& forks, WorkHost& host,
               std::string caller, WorkSettings settings, WorkClock::time_point now);

    /// Starts what is ready, looks after the forks, and at the deadline
    /// stops them. False once the run is over: the deadline came and every
    /// fork has stopped, or work mode cannot go on.
    bool pass(WorkClock::time_point now, std::stop_token stop = {});

    /// Ends the run: leaves the report with the source when the run had an
    /// end time or a task ran, and returns what the caller should be told.
    std::string finish(WorkClock::time_point now);

    struct Summary {
        std::size_t working = 0;
        /// Of those working, the ones waiting for the user.
        std::size_t asking = 0;
        std::size_t waiting = 0;
        std::size_t delivered = 0;
        std::size_t blocked = 0;
        std::size_t left = 0;
        std::optional<WorkClock::time_point> deadline;
        std::optional<WorkClock::time_point> quota_back;
    };
    [[nodiscard]] Summary summary() const;
    [[nodiscard]] std::vector<WorkTask> tasks() const;
    [[nodiscard]] TaskSource& source() noexcept { return *source_; }
    [[nodiscard]] const WorkSettings& settings() const noexcept { return settings_; }
    [[nodiscard]] const std::string& location() const noexcept { return location_; }
    /// What the run starts with, for the line that turns it on.
    [[nodiscard]] std::string start_text();

private:
    void follow_forks(const std::map<std::string, core::fork::ForkView>& views, WorkClock::time_point now);
    void look_after(WorkTask& task, const std::optional<core::fork::ForkView>& view, WorkClock::time_point now);
    void delivered(WorkTask& task, const core::fork::Delivery& delivery);
    void give_up(WorkTask& task, std::string why);
    /// At the end time with nothing readable: stops what runs and
    /// checkpoints what stopped, from the threads alone.
    void stop_at_deadline_blind();
    void checkpoint(WorkTask& task);
    /// Starts ready tasks into @p free slots.
    void start_tasks(const std::map<std::string, core::fork::ForkView>& views, std::size_t free,
                     WorkClock::time_point now, std::stop_token stop);
    void pick(std::size_t free, std::stop_token stop);
    [[nodiscard]] bool may_start(WorkClock::time_point now) const;
    [[nodiscard]] std::string report_text(WorkClock::time_point now) const;

    std::unique_ptr<TaskSource> source_;
    core::fork::ForkHost& forks_;
    WorkHost& host_;
    std::string caller_;
    WorkSettings settings_;
    WorkClock::time_point began_;
    std::string location_;

    mutable std::mutex mutex_;  // Guards tasks_ and quota_back_ for summary().
    std::vector<WorkTask> tasks_;
    std::optional<WorkClock::time_point> quota_back_;

    std::size_t read_failures_ = 0;
    std::size_t start_failures_ = 0;
    std::size_t picks_ = 0;
    std::size_t pick_failures_ = 0;
    /// Delivered forks whose delivery the source could not record, reported once.
    std::set<std::string> unrecorded_;
    bool asked_to_pick_ = false;
    bool finished_ = false;
};

/// The status line the notes panel shows for a run.
[[nodiscard]] std::string status_line(const WorkRunner::Summary& summary, WorkClock::time_point now);

} // namespace core::work
