#include "WorkActivity.hpp"

#include "ThreadForker.hpp"
#include "ThreadRuntime.hpp"

#include <format>

namespace tui {

std::map<std::string, core::work::WorkForkState> fork_states(ThreadForker& forker,
                                                             const std::vector<std::string>& fork_ids) {
    std::map<std::string, core::work::WorkForkState> states;
    for (const auto& found : forker.find_forks(fork_ids)) {
        states[found.view.member.child.session_id] = core::work::state_of(found.view);
    }
    return states;
}

std::vector<WorkActivity> gather_work_activity(const std::vector<std::shared_ptr<ThreadRuntime>>& threads,
                                               const std::unordered_set<std::string>& waiting,
                                               std::string_view visible, ThreadForker& forker) {
    using Kind = WorkActivity::Kind;
    std::vector<WorkActivity> activity;
    std::vector<std::string> forks;
    std::map<std::string, std::string> parent_of;
    for (const auto& runtime : threads) {
        const auto metadata = runtime->metadata();
        const auto& id = metadata.session_id;
        const auto label = metadata.thread_name.empty() ? id : metadata.thread_name;
        if (waiting.contains(id)) {
            activity.push_back({.kind = Kind::Waiting, .thread_id = id, .label = label,
                                .detail = "It asks before going on: a tool approval or a question."});
        } else if (runtime->turn_active() && id != visible && !metadata.forks.origin) {
            activity.push_back({.kind = Kind::Running, .thread_id = id, .label = label,
                                .detail = "A turn is running in this thread."});
        }
        for (const auto& child : metadata.forks.children) {
            if (!child.key.empty() || child.landed || waiting.contains(child.session_id)) continue;
            forks.push_back(child.session_id);
            parent_of[child.session_id] = label;
        }
    }
    for (const auto& found : forker.find_forks(forks)) {
        const auto state = core::work::state_of(found.view);
        if (state == core::work::WorkForkState::Closed || state == core::work::WorkForkState::Landed) continue;
        const auto& child = found.view.member.child;
        auto detail = std::format("A fork of {}", parent_of[child.session_id]);
        if (!child.branch.empty()) detail += std::format(", on branch {}", child.branch);
        if (const auto& delivery = found.view.member.delivery; delivery && !delivery->summary.empty()) {
            detail += ". " + delivery->summary;
        }
        activity.push_back({.kind = Kind::Fork, .thread_id = child.session_id, .label = child.title,
                            .detail = std::move(detail), .state = state});
    }
    return activity;
}

} // namespace tui
