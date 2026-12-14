#pragma once

// WorkActivity — what the notes panel's Work view lists beside the notes:
// threads waiting for the user, threads at work, and forks the model started.
// Gathered from the open threads; fork states are read without marking a
// delivery as heard (ThreadForker::find_forks, not status).

#include "core/work/WorkRunner.hpp"

#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace tui {

class ThreadForker;
class ThreadRuntime;

/// Something in the app at work, or waiting, outside the notebook: a row of
/// the notes panel's Work view.
struct WorkActivity {
    enum class Kind {
        /// A thread whose turn waits for the user: an approval, a question.
        Waiting,
        /// A thread whose turn runs.
        Running,
        /// A fork the model started (not one from a note), not landed yet.
        Fork,
    };
    Kind kind = Kind::Running;
    /// The thread Enter shows: the thread itself, or the fork.
    std::string thread_id;
    std::string label;
    /// One line on where it stands ("fork of main", "asks before a tool").
    std::string detail;
    /// For Fork.
    core::work::WorkForkState state = core::work::WorkForkState::Working;
};

/// Where each fork of @p fork_ids stands, whichever thread started it,
/// open or saved. Forks that no longer exist are left out.
[[nodiscard]] std::map<std::string, core::work::WorkForkState> fork_states(
    ThreadForker& forker, const std::vector<std::string>& fork_ids);

/// What @p threads are doing for the user, in their order: those @p waiting
/// for an answer, those with a turn running (forks and the @p visible thread
/// left out), and the forks the model started that have not landed. Forks
/// work mode started (keyed) are the notes' business.
[[nodiscard]] std::vector<WorkActivity> gather_work_activity(
    const std::vector<std::shared_ptr<ThreadRuntime>>& threads, const std::unordered_set<std::string>& waiting,
    std::string_view visible, ThreadForker& forker);

} // namespace tui
