#pragma once

#include "ActivityTimer.hpp"
#include "Conversation.hpp"
#include "ErrorInbox.hpp"
#include "ModelSelectionHistory.hpp"
#include "core/agent/Agent.hpp"
#include "core/session/ActiveSessionLease.hpp"
#include "core/session/SessionData.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tui {

enum class TurnCompletionStatus {
    None,
    Succeeded,
    Failed,
};

struct PendingAgentTurn {
    std::string text;
    core::agent::Agent::TurnCallbacks callbacks = {};
};

/// Parked composer contents for a thread that is not the visible TUI page.
/// The live PromptInput still binds to MainApp's visible string; switching
/// threads exchanges that string with this draft. Never persisted — drafts are
/// ephemeral TUI state, unlike session history.
struct PromptDraft {
    std::string text;
    int cursor = 0;

    void clamp_cursor() noexcept {
        if (cursor < 0) {
            cursor = 0;
        }
        const auto size = static_cast<int>(text.size());
        if (cursor > size) {
            cursor = size;
        }
    }
};

/// Live /review mailbox for this conversation. Same contract as PromptDraft:
/// the TUI may switch away while the campaign keeps mutating this object.
struct ReviewActivity {
    bool active = false;
    /// True when this campaign called begin_turn() so finish_turn() is ours.
    bool owns_turn = false;
    std::string hint;
    std::chrono::steady_clock::time_point started_at =
        std::chrono::steady_clock::time_point::min();
    std::string card_message_id;
    ReviewProgressView view;
};

struct ThreadRuntimeMetadata {
    std::string session_id;
    /// User-facing label for this live runtime, shown on its tab. A rename
    /// (tab, /rename, /threads) sets it and `session_name` together, and a
    /// named conversation reopens under its name; the automatic name (the
    /// project's) is never saved.
    std::string thread_name = {};
    /// True when `thread_name` was auto-derived from the workspace directory
    /// name rather than chosen by the user. Auto-derived names follow the
    /// owning thread's primary workspace when it changes; user-assigned names
    /// never do.
    bool auto_thread_name = false;
    /// Name of the persisted conversation currently owned by this thread.
    std::string session_name = {};
    std::string created_at;
    std::string file_path = {};
    std::string provider = {};
    std::string model = {};
    ModelSelectionSnapshot model_selection = {};
    /// Earlier selections, most recent first (see record_model_switch).
    std::vector<ModelSelectionSnapshot> recent_model_selections = {};
    bool yolo_enabled = false;
    std::unordered_set<std::string> permission_rules = {};
    std::optional<core::session::SessionGoal> goal = std::nullopt;
    std::optional<core::session::SessionGoalGraph> goal_graph = std::nullopt;
    /// Where this conversation was forked from, and the forks it started.
    core::fork::Lineage forks = {};
};

// Owns every mutable resource whose lifetime must follow a conversation rather
// than the currently visible TUI page. The TUI may switch away while this
// object continues receiving agent callbacks. That includes the parked prompt
// draft: one visible PromptInput, per-thread composer text, same contract as
// ThreadModalHost overlays.
class ThreadRuntime final {
public:
    using Ptr = std::shared_ptr<ThreadRuntime>;
    using Messages = std::vector<UiMessage>;

    ThreadRuntime(ThreadRuntimeMetadata metadata,
                  std::shared_ptr<core::agent::Agent> agent,
                  std::shared_ptr<Messages> messages,
                  core::session::ActiveSessionLease::Ptr lease);

    struct TabIdentity {
        std::string session_id;
        std::string label;
    };
    [[nodiscard]] TabIdentity tab_identity() const;
    [[nodiscard]] std::string session_id() const;
    [[nodiscard]] std::shared_ptr<core::agent::Agent> agent() const noexcept;
    [[nodiscard]] std::shared_ptr<Messages> messages() const noexcept;
    [[nodiscard]] core::session::ActiveSessionLease::Ptr lease() const;
    void set_lease(core::session::ActiveSessionLease::Ptr lease);

    [[nodiscard]] ThreadRuntimeMetadata metadata() const;
    void update_metadata(ThreadRuntimeMetadata metadata);
    void mutate_metadata(
        const std::function<void(ThreadRuntimeMetadata&)>& mutation);

    void set_prompt_draft(PromptDraft draft);
    [[nodiscard]] PromptDraft prompt_draft() const;

    /// Hands a prompt that was not sent back to this thread's composer. Any
    /// thread may call it; the UI thread applies it with take_returned_prompt
    /// once this thread's composer is the visible one, so a worker never
    /// writes the live input buffer.
    void return_prompt(std::string text);
    [[nodiscard]] std::optional<std::string> take_returned_prompt();

    [[nodiscard]] bool review_active() const;
    [[nodiscard]] ReviewActivity review_activity() const;
    void mutate_review_activity(const std::function<void(ReviewActivity&)>& mutation);

    [[nodiscard]] bool begin_turn();
    [[nodiscard]] bool begin_or_queue(PendingAgentTurn& turn);
    void queue_turn(PendingAgentTurn turn);
    [[nodiscard]] std::optional<PendingAgentTurn> finish_turn(bool succeeded);
    [[nodiscard]] bool turn_active() const noexcept;
    [[nodiscard]] TurnCompletionStatus completion_status() const noexcept;
    /// Outcome of the last finished turn until the user has looked at this
    /// thread; None once acknowledged or while no finished turn is pending.
    [[nodiscard]] TurnCompletionStatus unseen_completion() const noexcept;
    /// Marks the last finished turn as seen. ThreadRuntimeRegistry::select()
    /// calls it for both the thread being left and the one being shown.
    void acknowledge_completion() noexcept;
    [[nodiscard]] std::size_t queued_turn_count() const;
    void reset_turn_state();

    /// Drop every queued turn without touching the in-flight one. Used at
    /// shutdown so a runtime never starts fresh work while the app winds
    /// down; steering deliberately keeps its queue (it stops + re-queues).
    [[nodiscard]] std::size_t discard_queued_turns();

    /// Tracks detached turn-entry functions independently from logical turn
    /// state. A turn can become idle just before its worker releases the last
    /// references captured from MainApp.
    void begin_worker();
    void finish_worker() noexcept;
    [[nodiscard]] std::size_t workers_in_flight() const;

    void request_stop();
    void wait_until_idle();

    /// Last observable activity (turn start/end, queueing). Powers the
    /// thread browser's recency grouping for live, unsaved threads.
    [[nodiscard]] std::chrono::system_clock::time_point last_activity() const noexcept;

    /// Who keeps this thread's tab. A tab Filo opened for a fork the model
    /// started is the model's until the user takes it over (switches to it,
    /// sends it a prompt); only such a tab may close by itself once its fork
    /// is done (ForkTabCloser). Every other tab is the user's from the start.
    void entrust_tab_to_model() noexcept;
    void claim_tab() noexcept;
    [[nodiscard]] bool tab_kept_by_model() const noexcept;
    /// When this thread last left or came on screen; the epoch if never.
    /// ThreadRuntimeRegistry::select() stamps both threads of a switch.
    [[nodiscard]] std::chrono::system_clock::time_point last_seen() const noexcept;
    void mark_seen() noexcept;

    [[nodiscard]] std::uint64_t request_save() noexcept;
    [[nodiscard]] bool is_latest_save(std::uint64_t generation) const noexcept;
    [[nodiscard]] std::mutex& save_mutex() noexcept;
    void begin_save() noexcept;
    void finish_save() noexcept;
    void wait_until_saved();

    ActivityTimerRegistry& activity_timers() noexcept;
    ErrorInbox& errors() noexcept { return errors_; }

private:
    mutable std::mutex metadata_mutex_;
    ThreadRuntimeMetadata metadata_;
    std::shared_ptr<core::agent::Agent> agent_;
    std::shared_ptr<Messages> messages_;
    core::session::ActiveSessionLease::Ptr lease_;
    mutable std::mutex prompt_draft_mutex_;
    PromptDraft prompt_draft_;
    std::optional<std::string> returned_prompt_;
    mutable std::mutex review_mutex_;
    ReviewActivity review_activity_;

    std::atomic_bool turn_active_{false};
    std::atomic<TurnCompletionStatus> completion_status_{TurnCompletionStatus::None};
    std::atomic_bool completion_unseen_{false};
    mutable std::mutex queue_mutex_;
    std::deque<PendingAgentTurn> queued_turns_;
    std::size_t workers_in_flight_ = 0;
    std::condition_variable idle_cv_;
    ActivityTimerRegistry activity_timers_;
    ErrorInbox errors_;
    std::atomic<std::chrono::system_clock::time_point> last_activity_{
        std::chrono::system_clock::now()};
    std::atomic_bool tab_kept_by_model_{false};
    std::atomic<std::chrono::system_clock::time_point> last_seen_{};

    void touch() noexcept;

    std::mutex save_mutex_;
    std::atomic<std::uint64_t> latest_save_requested_{0};
    std::mutex save_wait_mutex_;
    std::condition_variable save_wait_cv_;
    std::size_t saves_in_flight_ = 0;
};

// Registry and selection are deliberately separate: selecting a thread never
// stops, clears, or replaces another runtime. Live threads are a queue:
// insert appends, erase removes, and the front is the primary thread.
class ThreadRuntimeRegistry final {
public:
    [[nodiscard]] bool insert(ThreadRuntime::Ptr runtime);
    [[nodiscard]] ThreadRuntime::Ptr find(std::string_view session_id) const;
    /// Includes provisional IDs retained for in-flight logging scopes.
    [[nodiscard]] ThreadRuntime::Ptr find_for_log_routing(
        std::string_view session_id) const;
    /// Shows @p session_id. Finished turns of the thread being left and of
    /// the thread being shown are acknowledged: both were (or are now) on
    /// screen, so neither needs the tab's attention marker.
    [[nodiscard]] ThreadRuntime::Ptr select(std::string_view session_id);
    [[nodiscard]] bool rekey(std::string_view old_session_id,
                             std::string_view new_session_id);
    [[nodiscard]] ThreadRuntime::Ptr current() const;
    /// Oldest living thread. Owns saved model defaults; closing it promotes
    /// the next queue entry.
    [[nodiscard]] ThreadRuntime::Ptr primary() const;
    /// Neighbor to switch to when closing @p session_id: the next thread,
    /// or the previous one when closing the tail.
    [[nodiscard]] ThreadRuntime::Ptr successor(std::string_view session_id) const;
    [[nodiscard]] std::size_t size() const;
    [[nodiscard]] std::vector<ThreadRuntime::Ptr> snapshot() const;
    /// Snapshot in queue order (oldest / primary first).
    [[nodiscard]] std::vector<ThreadRuntime::Ptr> ordered_snapshot() const;
    [[nodiscard]] bool any_turn_active() const;
    [[nodiscard]] std::unordered_set<std::string> running_session_ids() const;
    [[nodiscard]] bool erase(std::string_view session_id);

    /// Update only this thread's auto-generated workspace name, reserving
    /// every other thread's existing name. User-assigned names stay unchanged.
    void retitle_auto_named_thread(std::string_view session_id,
                                  std::string_view base_name);

    void request_stop_all();
    void wait_until_all_idle();
    void wait_until_all_saved();

private:
    mutable std::mutex mutex_;
    std::unordered_map<std::string, ThreadRuntime::Ptr> runtimes_;
    // Provisional IDs stay routable while an in-flight turn crosses a rekey.
    std::unordered_map<std::string, ThreadRuntime::Ptr> session_aliases_;
    std::vector<std::string> queue_;
    std::string current_session_id_;
};

/// Routes only owned errors to a runtime. Unknown nonempty owners have already
/// closed and must not be promoted into the app-wide panel.
void route_error_to_thread(ThreadRuntimeRegistry& runtimes, ErrorInbox& app_errors,
                           std::string_view session_id, std::string line);

/// Parks the visible composer onto `hiding` and loads `showing`'s parked draft.
/// No-op when both arguments are the same runtime. The live PromptInput keeps
/// its StringRef; only the bound string/cursor values change.
void exchange_prompt_draft(ThreadRuntime& hiding,
                           ThreadRuntime& showing,
                           std::string& visible_text,
                           int& visible_cursor);

} // namespace tui
