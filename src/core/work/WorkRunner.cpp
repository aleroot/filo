#include "WorkRunner.hpp"

#include "core/fork/ForkLedger.hpp"
#include "core/scm/WorktreeSupport.hpp"
#include "core/utils/StringUtils.hpp"
#include "core/utils/TimeUtils.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <ctime>
#include <format>
#include <ranges>

namespace core::work {
namespace {

using core::utils::str::one_line;
using core::utils::str::trim_ascii_view;

using namespace std::chrono_literals;

/// Failed turns (not a usage limit) a task is continued after, and how long
/// each wait is: a provider outage lasts minutes to hours.
constexpr std::array kFailureBackoff{2min, 5min, 10min, 20min, 30min, 30min};
/// A follow-up was sent; its turn should show up before this.
constexpr auto kFollowUpGrace = 90s;
/// Past the deadline, forks that still have not stopped are left to it.
constexpr auto kStopGrace = 10min;
/// A margin after a quota reset before continuing.
constexpr auto kQuotaMargin = 1min;
/// Failures in a row (reading forks or the source, starting a fork) that end
/// a run.
constexpr std::size_t kMaxFailures = 3;

[[nodiscard]] bool active(const WorkTask& task) {
    return task.state == WorkTask::State::Working || task.state == WorkTask::State::Waiting;
}

[[nodiscard]] std::string plural(std::size_t count, std::string_view noun) {
    return std::format("{} {}{}", count, noun, count == 1 ? "" : "s");
}

} // namespace

WorkSettings work_settings_from(std::string_view parallel_forks, std::string_view pick) {
    WorkSettings settings;
    parallel_forks = trim_ascii_view(parallel_forks);
    std::size_t forks = 0;
    if (const auto [end, error] = std::from_chars(parallel_forks.data(),
                                                  parallel_forks.data() + parallel_forks.size(), forks);
        error == std::errc{} && end == parallel_forks.data() + parallel_forks.size()) {
        settings.max_forks = std::clamp<std::size_t>(forks, 1, core::fork::ForkLedger::kMaxWorkingForks);
    }
    pick = trim_ascii_view(pick);
    if (pick == "off" || pick == "false" || pick == "no") settings.pick = false;
    return settings;
}

std::expected<WorkClock::time_point, std::string> parse_work_deadline(std::string_view text,
                                                                      WorkClock::time_point now) {
    text = trim_ascii_view(text);
    if (text.empty()) return std::unexpected("Say when work mode should stop: a time (07:30) or a duration (6h).");
    const auto number = [](std::string_view digits) -> std::optional<int> {
        int value = 0;
        const auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), value);
        if (error != std::errc{} || end != digits.data() + digits.size() || digits.empty()) return std::nullopt;
        return value;
    };
    // A duration: 6h, 90m, 1h30m.
    if (text.back() == 'h' || text.back() == 'm') {
        std::chrono::minutes total{0};
        std::string_view rest = text;
        bool any = false;
        while (!rest.empty()) {
            const auto unit = rest.find_first_of("hm");
            if (unit == std::string_view::npos) return std::unexpected(std::format("'{}' is not a duration.", text));
            const auto value = number(rest.substr(0, unit));
            if (!value) return std::unexpected(std::format("'{}' is not a duration.", text));
            if (*value > 24 * 60) return std::unexpected(std::format("'{}': give a duration between 1m and 24h.", text));
            total += rest[unit] == 'h' ? std::chrono::minutes(*value * 60) : std::chrono::minutes(*value);
            rest.remove_prefix(unit + 1);
            any = true;
        }
        if (!any || total <= 0min || total > 24h) {
            return std::unexpected(std::format("'{}': give a duration between 1m and 24h.", text));
        }
        return now + total;
    }
    // A time of day: 7, 07:30.
    const auto colon = text.find(':');
    const auto hours = number(text.substr(0, colon));
    const auto minutes = colon == std::string_view::npos ? std::optional<int>(0) : number(text.substr(colon + 1));
    if (!hours || !minutes || *hours < 0 || *hours > 23 || *minutes < 0 || *minutes > 59) {
        return std::unexpected(std::format("'{}' is neither a time (07:30) nor a duration (6h).", text));
    }
    const auto seconds = WorkClock::to_time_t(now);
    std::tm local{};
    localtime_r(&seconds, &local);
    local.tm_hour = *hours;
    local.tm_min = *minutes;
    local.tm_sec = 0;
    local.tm_isdst = -1;
    auto at = WorkClock::from_time_t(std::mktime(&local));
    if (at <= now) {
        local.tm_mday += 1;
        local.tm_isdst = -1;
        at = WorkClock::from_time_t(std::mktime(&local));
    }
    return at;
}

std::expected<WorkSettings, std::string> with_end_time(WorkSettings settings, std::string_view until,
                                                      WorkClock::time_point now) {
    if (until.empty()) return settings;
    const auto deadline = parse_work_deadline(until, now);
    if (!deadline) return std::unexpected(deadline.error());
    if (*deadline - now <= settings.reserve) {
        return std::unexpected(std::format("Too little time until {}: a run with an end time needs more than {} min.",
                                           until, settings.reserve.count()));
    }
    settings.deadline = *deadline;
    return settings;
}

std::string clock_text(WorkClock::time_point time) { return core::utils::time::local_text(time, "%H:%M"); }
std::string day_text(WorkClock::time_point time) { return core::utils::time::local_text(time, "%a %d %b, %H:%M"); }

std::string unattended_rules() {
    return "Nobody is watching this thread, so do not ask questions. When the task leaves a decision open, "
           "decide it from the task, the project and its history, and keep going. In your delivery, list "
           "each decision you made and mark the ones nothing in the task or the project backs as a guess. "
           "Before delivering, check your work the way this project does (build it, run its tests) and say "
           "what you ran. Commit your work on your branch as you go, so an interruption (a usage limit, the "
           "end time coming) loses nothing; never push, publish or send anything. When you are done, or cannot "
           "go on, deliver with the fork tool.";
}

std::string nudge_prompt() {
    return "Your turn ended without a delivery. If the assignment is unfinished, keep working first. "
           "Then deliver with the fork tool: outcome done or blocked, a summary of what you did and what "
           "is left, the decisions you made (guesses marked), the artifacts (branch, commits), and how you "
           "checked the work.";
}

std::string resume_prompt() {
    return "Your previous turn ended on an error (often a usage limit). Read git log and the working "
           "tree, then continue the assignment from where it stopped; do not start over. When it is done, "
           "deliver with the fork tool.";
}

std::string_view to_string(WorkForkState state) noexcept {
    switch (state) {
    case WorkForkState::Working:   return "working";
    case WorkForkState::Stopped:   return "stopped";
    case WorkForkState::Delivered: return "delivered";
    case WorkForkState::Landed:    return "landed";
    case WorkForkState::Blocked:   return "blocked";
    case WorkForkState::Closed:    return "closed";
    }
    return "closed";
}

WorkForkState state_of(const core::fork::ForkView& view) {
    const auto& delivery = view.member.delivery;
    // A fork without a delivery holds a ledger slot whether its turn runs or
    // has stopped; only a delivery (or a session that no longer exists)
    // frees it.
    if (!delivery) return view.running ? WorkForkState::Working : WorkForkState::Stopped;
    switch (delivery->outcome) {
    case core::fork::Outcome::done:
        return view.member.child.landed ? WorkForkState::Landed : WorkForkState::Delivered;
    case core::fork::Outcome::abandoned: return WorkForkState::Closed;
    default:                             return WorkForkState::Blocked;
    }
}

std::string_view to_string(WorkTask::State state) noexcept {
    switch (state) {
    case WorkTask::State::Working:   return "working";
    case WorkTask::State::Waiting:   return "waiting";
    case WorkTask::State::Delivered: return "delivered";
    case WorkTask::State::Blocked:   return "blocked";
    case WorkTask::State::GaveUp:    return "left for you";
    case WorkTask::State::Stopped:   return "stopped";
    }
    return "stopped";
}

std::expected<std::string, std::string> checkpoint_worktree(const std::filesystem::path& worktree,
                                                            std::string_view message) {
    namespace wt = core::scm::worktree;
    const auto status = wt::run(wt::git(worktree, "status --porcelain"), 1 << 20);
    if (status.exit_code != 0) return std::unexpected(std::format("git status failed: {}", trim_ascii_view(status.output)));
    if (trim_ascii_view(status.output).empty()) return std::string{};
    if (const auto added = wt::run(wt::git(worktree, "add -A")); added.exit_code != 0) {
        return std::unexpected(std::format("git add failed: {}", trim_ascii_view(added.output)));
    }
    const auto commit_args = std::format("commit --no-verify -q -m {}", wt::quote(message));
    auto committed = wt::run(wt::git(worktree, commit_args));
    if (committed.exit_code != 0) {
        // No identity configured: a checkpoint still must not be lost.
        committed = wt::run(wt::git(worktree, "-c user.name=Filo -c user.email=filo@localhost " + commit_args));
    }
    if (committed.exit_code != 0) return std::unexpected(std::format("git commit failed: {}", trim_ascii_view(committed.output)));
    const auto head = wt::run(wt::git(worktree, "rev-parse --short HEAD"));
    return std::string(trim_ascii_view(head.output));
}

// ── WorkRunner ──────────────────────────────────────────────────────────────

WorkRunner::WorkRunner(std::unique_ptr<TaskSource> source, core::fork::ForkHost& forks, WorkHost& host,
                       std::string caller, WorkSettings settings, WorkClock::time_point now)
    : source_(std::move(source)), forks_(forks), host_(host), caller_(std::move(caller)),
      settings_(std::move(settings)), began_(now), location_(source_->location()) {
    settings_.max_forks = std::clamp<std::size_t>(settings_.max_forks, 1, core::fork::ForkLedger::kMaxWorkingForks);
}

bool WorkRunner::may_start(WorkClock::time_point now) const {
    if (settings_.deadline && now + settings_.reserve >= *settings_.deadline) return false;
    std::lock_guard lock(mutex_);
    return !quota_back_ || now >= *quota_back_;
}

std::string WorkRunner::start_text() {
    const auto backlog = source_->backlog();
    const auto forks = plural(settings_.max_forks, "fork");
    if (settings_.deadline) {
        return std::format("Work mode until {}: {}, {} at once{}. At the end time forks stop, their work is "
                           "committed on their branches and a report is written.",
                           clock_text(*settings_.deadline), backlog, forks,
                           settings_.pick ? ", then tasks it picks itself" : "");
    }
    return std::format("Work mode on: {}. Each starts as a fork on a branch of its own, {} at once.", backlog, forks);
}

void WorkRunner::follow_forks(const std::map<std::string, core::fork::ForkView>& views, WorkClock::time_point now) {
    std::size_t adopted = 0;
    for (const auto& [id, view] : views) {
        const auto& child = view.member.child;
        if (child.key.empty() || !source_->owns(child.key)) continue;
        {
            std::lock_guard lock(mutex_);
            if (std::ranges::contains(tasks_, id, &WorkTask::fork_id)) continue;
        }
        const auto state = state_of(view);
        if (holds_slot(state)) {
            // A fork an earlier run started (or this one, just before Filo
            // closed): it is looked after again, and its task records it.
            const auto recorded = source_->started(child.key, id);
            if (!recorded) {
                host_.report(std::format("\n⚠  Work mode: fork {} works on “{}”, but that could not be recorded: {}\n",
                                         id, child.title, recorded.error()));
            }
            std::lock_guard lock(mutex_);
            tasks_.push_back(WorkTask{.fork_id = id, .thread = view.thread, .branch = child.branch,
                                      .worktree = child.working_dir, .key = child.key, .label = child.title,
                                      .recorded = recorded.has_value(), .started = now});
            ++adopted;
        } else if ((state == WorkForkState::Delivered || state == WorkForkState::Landed) && !view.running) {
            // Delivered while nobody looked after it (work mode was off, or
            // the user took over a fork it left): its task catches up.
            const auto recorded = source_->done(child.key, id);
            if (!recorded) {
                if (unrecorded_.insert(id).second) {
                    host_.report(std::format("\n⚠  Work mode: fork {} delivered “{}”, but that could not be "
                                             "recorded: {}\n", id, child.title, recorded.error()));
                }
            } else if (*recorded) {
                const auto& summary = view.member.delivery->summary;
                host_.report(std::format("\n✓  Work mode: “{}” was delivered by fork {}{}.\n", child.title, id,
                                         summary.empty() ? "" : " — " + summary));
            }
        }
    }
    if (adopted > 0) {
        host_.report(std::format("\n⚙  Work mode looks after {} it started earlier.\n", plural(adopted, "fork")));
    }
}

void WorkRunner::stop_at_deadline_blind() {
    // Without the fork list, the threads still tell whether a turn runs:
    // each working fork is asked to stop, and one whose turn has ended is
    // checkpointed and counted stopped.
    for (std::size_t i = 0;; ++i) {
        WorkTask task;
        {
            std::lock_guard lock(mutex_);
            if (i >= tasks_.size()) break;
            task = tasks_[i];
        }
        if (!active(task)) continue;
        if (host_.turn(task.fork_id).active) {
            if (!task.stopping) {
                task.stopping = true;
                host_.stop(task.fork_id);
            }
        } else {
            checkpoint(task);
            task.state = WorkTask::State::Stopped;
            if (task.summary.empty()) task.summary = "stopped at the end time";
        }
        std::lock_guard lock(mutex_);
        tasks_[i] = std::move(task);
    }
}

bool WorkRunner::pass(WorkClock::time_point now, std::stop_token stop) {
    if (finished_) return false;
    const bool past_deadline = settings_.deadline && now >= *settings_.deadline;
    const auto failed_read = [&](std::string what) {
        if (++read_failures_ == 1) host_.report(std::format("\n✗  Work mode cannot read {}\n", what));
        // A run with an end time keeps trying until then, so its forks are
        // still stopped at the end time and checkpointed once they stopped.
        if (!settings_.deadline) {
            // An open-ended run ends on failures once nothing it started works.
            if (read_failures_ < kMaxFailures) return true;
            std::lock_guard lock(mutex_);
            return std::ranges::any_of(tasks_, active);
        }
        if (!past_deadline) return true;
        stop_at_deadline_blind();
        std::lock_guard lock(mutex_);
        return std::ranges::any_of(tasks_, active) && now < *settings_.deadline + kStopGrace;
    };
    const auto status = forks_.status(caller_, {});
    if (!status) return failed_read(std::format("its forks: {}", status.error()));
    // An unreadable source stops new starts, not the care of running forks.
    const auto refreshed = source_->refresh();
    if (refreshed) {
        read_failures_ = 0;
    } else if (++read_failures_ == 1) {
        host_.report(std::format("\n✗  Work mode cannot read {}: {}\n", location_, refreshed.error()));
    }
    std::map<std::string, core::fork::ForkView> views;
    for (const auto& view : status->forks) views.emplace(view.member.child.session_id, view);
    follow_forks(views, now);

    for (std::size_t i = 0;; ++i) {
        WorkTask task;
        {
            std::lock_guard lock(mutex_);
            if (i >= tasks_.size()) break;
            task = tasks_[i];
        }
        if (!active(task)) continue;
        const auto view = views.find(task.fork_id);
        look_after(task, view == views.end() ? std::nullopt : std::optional(view->second), now);
        if (past_deadline && active(task)) {
            if (task.state == WorkTask::State::Waiting) {
                task.state = WorkTask::State::Stopped;
                task.summary = "the end time came while it waited to continue";
            } else if (!task.stopping) {
                task.stopping = true;
                host_.stop(task.fork_id);
            } else if (now >= *settings_.deadline + kStopGrace) {
                task.state = WorkTask::State::Stopped;
                task.summary = "it was still running at the end time";
            }
        }
        std::lock_guard lock(mutex_);
        tasks_[i] = std::move(task);
    }
    if (past_deadline) {
        std::lock_guard lock(mutex_);
        return std::ranges::any_of(tasks_, active);
    }

    // Free places: work mode's own limit, and the ledger's, which counts
    // every fork of the caller without a delivery.
    std::size_t mine = 0;
    {
        std::lock_guard lock(mutex_);
        mine = static_cast<std::size_t>(std::ranges::count_if(tasks_, active));
    }
    const auto held = static_cast<std::size_t>(std::ranges::count_if(
        views | std::views::values, [](const core::fork::ForkView& view) { return holds_slot(state_of(view)); }));
    const auto ledger_free = held >= core::fork::ForkLedger::kMaxWorkingForks
        ? 0 : core::fork::ForkLedger::kMaxWorkingForks - held;
    const auto own_free = mine >= settings_.max_forks ? 0 : settings_.max_forks - mine;
    if (refreshed) start_tasks(views, std::min(ledger_free, own_free), now, stop);
    // Failures end an open-ended run once nothing it started still works.
    if (settings_.deadline || (start_failures_ < kMaxFailures && read_failures_ < kMaxFailures)) return true;
    std::lock_guard lock(mutex_);
    return std::ranges::any_of(tasks_, active);
}

void WorkRunner::give_up(WorkTask& task, std::string why) {
    task.state = WorkTask::State::GaveUp;
    task.summary = why;
    // Delivering on its behalf frees its place and tells the parent; the
    // user can still open the thread and go on.
    if (const auto delivered = forks_.deliver(task.fork_id, core::fork::DeliverOrder{
            .outcome = core::fork::Outcome::blocked,
            .summary = std::format("Work mode left this fork: {}. Open its thread to continue.", why),
        });
        !delivered) {
        // It keeps its place until someone opens its thread.
        task.summary += std::format(" (it still holds a fork place: {})", delivered.error());
    }
    host_.report(std::format("\n⚠  Work mode: “{}” ({}) is left for you: {}.\n", task.label,
                             task.thread.empty() ? task.fork_id : task.thread, why));
}

void WorkRunner::look_after(WorkTask& task, const std::optional<core::fork::ForkView>& view,
                            WorkClock::time_point now) {
    if (!view) {
        task.state = WorkTask::State::GaveUp;
        task.summary = "its session no longer exists";
        return;
    }
    const auto turn = host_.turn(task.fork_id);
    if (view->member.delivery) {
        // The turn that delivered may still be writing: done once it ended.
        if (turn.active || view->running) {
            task.state = WorkTask::State::Working;
            return;
        }
        delivered(task, *view->member.delivery);
        return;
    }
    if (!turn.exists) {
        // A fork an earlier run started, not open since a restart: opened
        // once to be continued; left for the user if it cannot open.
        if (!task.reopen_asked) {
            task.reopen_asked = now;
            host_.open(task.fork_id);
            return;
        }
        if (now - *task.reopen_asked < kFollowUpGrace) return;
        give_up(task, "its thread is closed and could not be opened");
        return;
    }
    task.reopen_asked.reset();
    if (turn.active || view->running) {
        task.sent_at.reset();
        task.state = WorkTask::State::Working;
        if (turn.waiting_for_user && !task.waiting_for_user) {
            host_.report(std::format("\n⏸  Work mode: “{}” waits for you in thread {}: it asks before going on.\n",
                                     task.label, task.thread.empty() ? task.fork_id : task.thread));
        }
        task.waiting_for_user = turn.waiting_for_user;
        return;
    }
    task.waiting_for_user = false;
    // The turn ended without a delivery.
    if (task.sent_at && now - *task.sent_at < kFollowUpGrace) return;
    task.sent_at.reset();
    if (task.state == WorkTask::State::Waiting) {
        if (task.resume_at && now < *task.resume_at) return;
        if (settings_.deadline && now >= *settings_.deadline) return;
        {
            // The account another fork spent is this fork's too.
            std::lock_guard lock(mutex_);
            if (quota_back_ && now < *quota_back_) return;
        }
        task.resume_at.reset();
        task.state = WorkTask::State::Working;
        task.sent_at = now;
        host_.send(task.fork_id, resume_prompt());
        return;
    }
    checkpoint(task);
    if (task.stopping || (settings_.deadline && now >= *settings_.deadline)) {
        task.state = WorkTask::State::Stopped;
        if (task.summary.empty()) task.summary = "stopped at the end time";
        return;
    }
    if (turn.failed) {
        if (turn.quota_back) {
            const auto back = *turn.quota_back + kQuotaMargin;
            {
                std::lock_guard lock(mutex_);
                // Every fork shares the account: no new task until it is back.
                if (!quota_back_ || *quota_back_ < back) quota_back_ = back;
            }
            if (settings_.deadline && back + settings_.reserve >= *settings_.deadline) {
                task.state = WorkTask::State::Stopped;
                task.summary = std::format("its quota comes back at {}, too close to the end time", clock_text(back));
                host_.report(std::format("\n⚙  Work mode: “{}” stops: {}.\n", task.label, task.summary));
                return;
            }
            task.state = WorkTask::State::Waiting;
            task.resume_at = back;
            host_.report(std::format("\n⚙  Work mode: “{}” ran out of quota; it continues at {}.\n", task.label,
                                     clock_text(back)));
            return;
        }
        if (task.failures >= kFailureBackoff.size()) {
            give_up(task, std::format("its turn failed {} times in a row", task.failures + 1));
            return;
        }
        task.state = WorkTask::State::Waiting;
        task.resume_at = now + kFailureBackoff[task.failures];
        ++task.failures;
        return;
    }
    task.failures = 0;  // this turn did not fail: failures count in a row
    if (task.nudges >= 1) {
        give_up(task, "its turns ended twice without a delivery");
        return;
    }
    ++task.nudges;
    task.sent_at = now;
    host_.send(task.fork_id, nudge_prompt());
}

void WorkRunner::delivered(WorkTask& task, const core::fork::Delivery& delivery) {
    task.summary = delivery.summary;
    // What it left uncommitted is kept on its branch.
    checkpoint(task);
    if (delivery.outcome != core::fork::Outcome::done) {
        task.state = WorkTask::State::Blocked;
        host_.report(std::format("\n⚠  Work mode: “{}” {}{}.\n", task.label,
                                 delivery.outcome == core::fork::Outcome::abandoned ? "is gone" : "reported blocked",
                                 delivery.summary.empty() ? "" : " — " + delivery.summary));
        return;
    }
    task.state = WorkTask::State::Delivered;
    if (!task.recorded) {
        // Its start could not be recorded: record it now, so the task is not
        // started again.
        task.recorded = source_->started(task.key, task.fork_id).has_value();
    }
    const auto recorded = source_->done(task.key, task.fork_id);
    host_.report(std::format("\n✓  Work mode: “{}” delivered{}{}{}.\n", task.label,
                             task.branch.empty() ? "" : " on " + task.branch,
                             delivery.summary.empty() ? "" : " — " + delivery.summary,
                             recorded ? std::string{} : " (" + location_ + " was not updated: " + recorded.error() + ")"));
}

void WorkRunner::checkpoint(WorkTask& task) {
    if (task.worktree.empty()) return;
    const auto committed = host_.checkpoint(task.worktree, std::format("Work mode checkpoint: {}", task.label));
    if (!committed) {
        host_.report(std::format("\n⚠  Work mode could not checkpoint “{}”: {}\n", task.label, committed.error()));
        return;
    }
    if (!committed->empty()) task.checkpoints.push_back(*committed);
}

void WorkRunner::start_tasks(const std::map<std::string, core::fork::ForkView>& views, std::size_t free,
                             WorkClock::time_point now, std::stop_token stop) {
    if (free == 0 || !may_start(now) || start_failures_ >= kMaxFailures) return;
    bool started_any = false;
    bool waiting = false;  // A ready task waits for a fork on the same task.
    for (auto& task : source_->ready(views)) {
        if (free == 0) break;
        // A fork already works on it: follow_forks took it up, or it started
        // in this pass (two items of a list that read the same share a key,
        // so they run one after the other).
        const bool taken = std::ranges::any_of(views | std::views::values, [&](const core::fork::ForkView& view) {
            return view.member.child.key == task.key && holds_slot(state_of(view));
        });
        const bool mine = [&] {
            std::lock_guard lock(mutex_);
            return std::ranges::any_of(tasks_, [&](const WorkTask& known) { return known.key == task.key && active(known); });
        }();
        if (taken || mine) {
            waiting = true;
            continue;
        }
        task.order.key = task.key;
        const auto started = forks_.start(caller_, task.order);
        if (!started) {
            host_.report(std::format("\n✗  Work mode: “{}” could not start: {}\n", task.label, started.error()));
            if (++start_failures_ == kMaxFailures) {
                host_.report("\n✗  Work mode starts nothing more after repeated failures; it looks after the "
                             "forks already working.\n");
            }
            return;
        }
        const auto recorded = source_->started(task.key, started->fork_id);
        if (!recorded) {
            host_.report(std::format("\n⚠  Work mode: “{}” started as fork {}, but that could not be recorded: {}\n",
                                     task.label, started->fork_id, recorded.error()));
        }
        host_.report(std::format("\n⚙  Work mode started “{}”{} as fork {}{}{}.\n", task.label,
                                 task.context.empty() ? "" : " (from “" + task.context + "”)", started->thread,
                                 started->branch.empty() ? "" : " on " + started->branch,
                                 task.picked.empty() ? "" : " (picked: " + task.picked + ")"));
        {
            std::lock_guard lock(mutex_);
            tasks_.push_back(WorkTask{.fork_id = started->fork_id, .thread = started->thread,
                                      .branch = started->branch, .worktree = started->working_dir,
                                      .key = task.key, .label = task.label, .context = task.context,
                                      .picked = task.picked, .recorded = recorded.has_value(), .started = now});
        }
        started_any = true;
        --free;
    }
    if (started_any) {
        start_failures_ = 0;
    } else if (free > 0 && !waiting) {
        pick(free, stop);
    }
    return;
}

void WorkRunner::pick(std::size_t free, std::stop_token stop) {
    if (!settings_.pick || !settings_.deadline || asked_to_pick_) return;
    if (picks_ >= kMaxPicksPerRun || pick_failures_ >= kMaxFailures) return;
    const auto picked = source_->pick(std::min(free, kMaxPicksPerRun - picks_), [&](std::string prompt) {
        return host_.complete(std::move(prompt), [stop] { return stop.stop_requested(); });
    });
    if (!picked) {
        ++pick_failures_;
        host_.report(std::format("\n⚠  Work mode could not pick tasks: {}\n", picked.error()));
        return;
    }
    // Asked again once what it picked is underway; picking nothing ends it.
    asked_to_pick_ = picked->empty();
    picks_ += picked->size();
    for (const auto& one : *picked) {
        host_.report(std::format("\n⚙  Work mode picked “{}”: {}\n", one.label, one.reason));
    }
}

std::vector<WorkTask> WorkRunner::tasks() const {
    std::lock_guard lock(mutex_);
    return tasks_;
}

WorkRunner::Summary WorkRunner::summary() const {
    std::lock_guard lock(mutex_);
    Summary out{.deadline = settings_.deadline, .quota_back = quota_back_};
    for (const auto& task : tasks_) {
        switch (task.state) {
        case WorkTask::State::Working:
            ++out.working;
            if (task.waiting_for_user) ++out.asking;
            break;
        case WorkTask::State::Waiting:   ++out.waiting; break;
        case WorkTask::State::Delivered: ++out.delivered; break;
        case WorkTask::State::Blocked:   ++out.blocked; break;
        case WorkTask::State::GaveUp:
        case WorkTask::State::Stopped:   ++out.left; break;
        }
    }
    return out;
}

std::string WorkRunner::report_text(WorkClock::time_point now) const {
    const auto all = tasks();
    std::string text = std::format("Work mode ran from {} to {}", day_text(began_), day_text(now));
    if (settings_.deadline) text += std::format(" (end time {})", clock_text(*settings_.deadline));
    text += std::format(". Forks at once: {}.\n", settings_.max_forks);
    const auto section = [&](std::string_view heading, auto&& keep) {
        std::string out;
        for (const auto& task : all) {
            if (!keep(task)) continue;
            out += std::format("- **{}**", task.label);
            if (!task.context.empty()) out += std::format(" (from “{}”)", task.context);
            out += std::format(" — fork `{}`", task.thread.empty() ? task.fork_id : task.thread);
            if (!task.branch.empty()) out += std::format(", branch `{}`", task.branch);
            if (!task.checkpoints.empty()) out += std::format(", checkpoint {}", task.checkpoints.back());
            out += "\n";
            if (!task.picked.empty()) out += std::format("  - Picked by Filo: {}\n", task.picked);
            if (!task.summary.empty()) out += std::format("  - {}\n", one_line(task.summary, 1200));
        }
        if (!out.empty()) text += std::format("\n## {}\n\n{}", heading, out);
    };
    section("Done", [](const WorkTask& task) { return task.state == WorkTask::State::Delivered; });
    section("Blocked", [](const WorkTask& task) { return task.state == WorkTask::State::Blocked; });
    section("Stopped, to continue", [](const WorkTask& task) {
        return task.state == WorkTask::State::Stopped || task.state == WorkTask::State::GaveUp;
    });
    section("Still running", [](const WorkTask& task) { return active(task); });
    if (all.empty()) text += "\nNothing was started: nothing was ready and nothing was picked.\n";
    text += "\n## What next\n\n"
            "- Review a fork's work: open its thread (/resume <fork>), or ask in this thread.\n"
            "- Keep it: `fork land` (ask this thread to land a fork), or merge its branch yourself.\n"
            "- Continue a stopped fork: open its thread and say continue, or turn work mode on again "
            "(it picks up the forks it started).\n";
    return text;
}

std::string WorkRunner::finish(WorkClock::time_point now) {
    if (finished_) return {};
    finished_ = true;
    const auto counts = summary();
    const bool report = !tasks().empty() || settings_.deadline.has_value();
    const auto kept = source_->wrap_up(report ? std::format("Work report {}", day_text(now)) : std::string{},
                                       report ? report_text(now) : std::string{});
    if (!report) return "Work mode off.";
    std::string message = std::format("Work mode off: {} delivered, {} blocked, {} left to continue, {} still running.",
                                      counts.delivered, counts.blocked, counts.left, counts.working + counts.waiting);
    if (kept) {
        if (!kept->empty()) message += std::format(" Report: {}.", *kept);
    } else {
        message += std::format(" The report could not be kept: {}.", kept.error());
    }
    return message;
}

std::string status_line(const WorkRunner::Summary& summary, WorkClock::time_point now) {
    std::string line = summary.deadline ? std::format("⚙ Work mode until {}", clock_text(*summary.deadline))
                                        : std::string("⚙ Work mode on");
    line += std::format(" · {} working", summary.working);
    if (summary.asking > 0) line += std::format(" · {} waiting for you", summary.asking);
    if (summary.waiting > 0) line += std::format(" · {} waiting", summary.waiting);
    if (summary.quota_back && *summary.quota_back > now) line += " · quota back " + clock_text(*summary.quota_back);
    if (summary.delivered > 0) line += std::format(" · {} done", summary.delivered);
    if (summary.blocked + summary.left > 0) line += std::format(" · {} for you", summary.blocked + summary.left);
    return line;
}

} // namespace core::work
