#pragma once

// ThreadForker — the TUI's ForkHost: forks a thread's conversation into a new
// thread, records it on the parent, and tells the parent what its forks
// delivered.
//
// Everything it needs from the application goes through Port, so this class
// holds the forking rules and nothing of MainApp: MainApp wires the port, and
// tests drive the class with a fake one.

#include "ThreadRuntime.hpp"
#include "core/fork/ConversationFork.hpp"
#include "core/fork/ForkHost.hpp"
#include "core/fork/ForkLedger.hpp"
#include "core/session/SessionData.hpp"
#include "core/workspace/SessionWorkspace.hpp"

#include <condition_variable>
#include <expected>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tui {

class ThreadForker final : public core::fork::ForkHost {
public:
    /// What forking needs from the application that runs the threads.
    struct Port {
        /// A thread's conversation as it would be saved now.
        std::function<std::optional<core::session::SessionData>(const ThreadRuntime::Ptr&)> snapshot;
        /// The workspace a thread works in.
        std::function<core::workspace::SessionWorkspace(const ThreadRuntime::Ptr&)> workspace;
        /// A saved conversation that is not open as a thread; nullopt when
        /// none has that id.
        std::function<std::optional<core::session::SessionData>(std::string_view session_id)> load;
        /// Opens @p data as a thread the user is not looking at, working in
        /// @p workspace, with @p parent's model, effort and approvals.
        std::function<std::expected<ThreadRuntime::Ptr, std::string>(
            const core::session::SessionData& data,
            const core::workspace::WorkspaceSnapshot& workspace,
            const ThreadRuntime::Ptr& parent)> open;
        /// Starts a turn of @p thread with @p prompt, after the one it runs.
        std::function<void(const ThreadRuntime::Ptr&, std::string prompt)> submit;
        /// Hands @p message to @p thread's conversation without starting a
        /// turn: a running turn reads it before its next request, whatever its
        /// model. False when it cannot take one now (the turn is ending).
        std::function<bool(const ThreadRuntime::Ptr&, core::llm::Message message)> tell;
        std::function<void(const ThreadRuntime::Ptr&)> save;
        /// Adds a line to @p thread's transcript.
        std::function<void(const ThreadRuntime::Ptr&, std::string line)> notify;
        /// Brings @p thread on screen.
        std::function<void(const ThreadRuntime::Ptr&)> show;
        /// Builds @p fork's prompt from @p parent's (memory block, task
        /// state), so a fork that inherits the whole conversation in the
        /// parent's directory sends the prompt the parent's cache holds.
        /// Optional.
        std::function<void(const ThreadRuntime::Ptr& parent, const ThreadRuntime::Ptr& fork)>
            share_prompt = {};
        /// What a fork's agent says about its last turn (failed, waiting on
        /// the user, quota), for liveness. Optional: without it a halted
        /// fork reads as idle. Work mode reads the same signals.
        std::function<core::fork::TurnSignals(std::string_view fork_id)> signals = {};
        /// Reopens a closed fork from its saved session so it can be
        /// continued, with @p parent's model and approvals. Optional: without
        /// it, resume only reaches forks whose thread is already open.
        std::function<std::expected<ThreadRuntime::Ptr, std::string>(
            std::string_view fork_id, const ThreadRuntime::Ptr& parent)> reopen = {};
        /// Gives @p fork @p parent's current model selection and approvals,
        /// so a resumed fork continues on the provider this conversation uses
        /// now (the one known to work after a switch). Optional.
        std::function<void(const ThreadRuntime::Ptr& parent, const ThreadRuntime::Ptr& fork)>
            adopt_model = {};
        /// Where forks' worktrees are created.
        std::filesystem::path worktrees_dir;
        std::function<std::string()> now;
        std::function<std::string()> new_id;
        /// How long every fork without a delivery must stay idle before a wait
        /// gives up on them, so a turn that ends and another that starts at
        /// once (a queued prompt, a resubmission) do not end it.
        std::chrono::milliseconds stopped_grace = std::chrono::seconds(2);
    };

    ThreadForker(ThreadRuntimeRegistry& threads, Port port);

    [[nodiscard]] std::expected<core::fork::Started, std::string> start(
        std::string_view caller, const core::fork::StartOrder& order) override;
    [[nodiscard]] std::expected<core::fork::StatusReport, std::string> status(
        std::string_view caller, std::string_view group) override;
    [[nodiscard]] std::expected<core::fork::WaitResult, std::string> wait(
        std::string_view caller, const core::fork::WaitOrder& order,
        const std::function<bool()>& cancelled) override;
    [[nodiscard]] std::expected<core::fork::Delivered, std::string> deliver(
        std::string_view caller, const core::fork::DeliverOrder& order) override;
    [[nodiscard]] std::expected<core::fork::Resumed, std::string> resume(
        std::string_view caller, const core::fork::ResumeOrder& order) override;
    [[nodiscard]] std::expected<core::fork::Told, std::string> tell(
        std::string_view caller, const core::fork::TellOrder& order) override;
    [[nodiscard]] std::expected<core::fork::LandReport, std::string> land(
        std::string_view caller, const core::fork::LandOrder& order) override;

    /// A fork wherever it stands, open or saved, whichever thread started it.
    struct FoundFork {
        std::string parent_id;
        core::fork::ForkView view;
    };
    /// The forks @p ids name that exist, open or saved. Their parents' records
    /// say whether they landed: read live from an open parent, else once from
    /// its saved session.
    [[nodiscard]] std::vector<FoundFork> find_forks(const std::vector<std::string>& ids);

    /// Tells @p parent what its forks delivered that it has not heard yet.
    /// Called when one of its forks delivers, when a turn of it ends, and
    /// when it is opened; anything it cannot take now waits for the next.
    void reconcile(const ThreadRuntime::Ptr& parent);

    /// A thread's turn ended. When it is a fork that halted without
    /// delivering, its parent hears why, so a failed fork is never a silent
    /// dead end. Called from the turn-end callback beside reconcile().
    void turn_ended(const ThreadRuntime::Ptr& thread);

    /// A thread continues under @p new_id (rotation, rewind): the parent
    /// that forked it, when open, follows it there.
    void rekeyed(std::string_view old_id, std::string_view new_id);

    /// Refuses further work and wakes every wait, before the threads stop.
    void close();

private:
    /// What a fork is known to have done.
    struct Facts {
        std::optional<core::fork::Delivery> delivery;
        core::fork::RecordedChanges changed_files;
        /// The thread that started it.
        std::string parent_id;
    };

    [[nodiscard]] std::optional<core::fork::Delivery> delivery_of(std::string_view session_id);
    [[nodiscard]] core::fork::RecordedChanges changed_files_of(std::string_view session_id);
    [[nodiscard]] const Facts& saved_facts(std::string_view session_id);
    [[nodiscard]] core::fork::DeliveryLookup lookup();
    /// One member as a view, naming why it halted when it is not running.
    [[nodiscard]] core::fork::ForkView view_of(const core::fork::Member& member) const;
    [[nodiscard]] std::vector<core::fork::ForkView> views(
        const std::vector<core::fork::Member>& members) const;
    /// Tells @p parent about forks that halted without delivering, once each.
    /// A plain idle halt is only surfaced when @p include_idle (a turn just
    /// ended), so a fork momentarily between turns is not cried wolf.
    void announce_halts_locked(const ThreadRuntime::Ptr& parent, bool include_idle = false);
    /// The parent heard this halt of @p fork_id: it was announced and the
    /// fork has not run since. A closed fork's earlier notice stands.
    [[nodiscard]] bool halt_heard(const std::string& fork_id) const;
    [[nodiscard]] ThreadRuntime::Ptr parent_of(const ThreadRuntime::Ptr& fork,
                                               const core::fork::Origin& origin) const;
    void reconcile_locked(const ThreadRuntime::Ptr& parent);
    /// Tells the open forks among @p siblings that @p newcomer works beside them.
    void introduce(const core::fork::Child& newcomer,
                   const std::vector<core::fork::Child>& siblings);
    /// Lands @p child's worktree in the checkout it stands in for, records it
    /// on @p parent and tells the threads concerned.
    [[nodiscard]] core::fork::LandedFork land_one(const ThreadRuntime::Ptr& parent,
                                                  const core::fork::Child& child,
                                                  core::fork::Landing how, bool lands_itself);
    void settle(const ThreadRuntime::Ptr& parent, const core::fork::Announcement& announcement);
    /// @p parent read @p heard's deliveries in a tool result (wait, status):
    /// no report repeats them, and each group they cover whole joins, except
    /// one with a follow-up still to start unless @p join_follow_ups.
    void settle_heard(const ThreadRuntime::Ptr& parent,
                      const std::vector<core::fork::Member>& heard,
                      bool join_follow_ups);

    ThreadRuntimeRegistry& threads_;
    Port port_;
    std::mutex mutex_;
    std::condition_variable delivered_;
    /// Facts of forks that are not open, read from their saved sessions.
    /// A closed fork cannot deliver in this process, so they stay true until
    /// it is opened again, which drops them.
    std::unordered_map<std::string, Facts> saved_;
    /// A fork's record in its parent's saved session, by fork id, while the
    /// parent is not open (it cannot change then).
    std::unordered_map<std::string, std::optional<core::fork::Child>> saved_records_;
    /// Parents inside `wait`: their forks' news goes to the wait, not to
    /// their conversation as well.
    std::unordered_set<std::string> waiting_;
    /// Where a fork stood when its parent heard it halt: a fork that ran
    /// again since (whoever continued it: a resume, the user, work mode) or
    /// was asked something new halts anew.
    struct HaltMark {
        std::chrono::system_clock::time_point last_activity;
        std::uint64_t asked = 0;
        bool operator==(const HaltMark&) const = default;
    };
    [[nodiscard]] HaltMark halt_mark(const std::string& fork_id) const;
    /// Forks whose halt the parent has already heard, so a notice is not
    /// repeated every reconcile. Cleared when a fork resumes or delivers.
    std::unordered_map<std::string, HaltMark> halt_notified_;
    bool closed_ = false;
};

} // namespace tui
