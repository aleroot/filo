#include "ForkTabSweeper.hpp"

#include "ForkTabCloser.hpp"
#include "core/logging/Logger.hpp"

#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <utility>
#include <vector>

namespace tui {

ForkTabSweeper::ForkTabSweeper(ThreadRuntimeRegistry& threads, Port port)
    : threads_(threads), port_(std::move(port)) {}

ForkTabSweeper::~ForkTabSweeper() {
    lookout_.request_stop();
}

void ForkTabSweeper::start(std::chrono::milliseconds period) {
    // A posted sweep runs on the UI thread, which ends before this object
    // goes, so it never outlives `this`.
    lookout_ = std::jthread([this, period](std::stop_token stop) {
        std::mutex wait_mutex;
        std::condition_variable_any wake;
        while (!stop.stop_requested()) {
            std::unique_lock lock(wait_mutex);
            if (wake.wait_for(lock, stop, period, [] { return false; })) break;
            if (stop.stop_requested()) break;
            if (std::ranges::any_of(threads_.snapshot(), &ThreadRuntime::tab_kept_by_model)) {
                static_cast<void>(port_.post([this] { sweep(); }));
            }
        }
    });
}

std::optional<double> ForkTabSweeper::closing(const ThreadRuntime::Ptr& thread) const {
    const auto delay = port_.delay();
    const auto at = closes_at(thread, delay);
    if (!at) return std::nullopt;
    return fork_tab_time_left(*at, *delay, port_.now());
}

std::optional<ForkTabSweeper::Clock::time_point> ForkTabSweeper::closes_at(
    const ThreadRuntime::Ptr& thread, std::optional<std::chrono::seconds> delay) const {
    // Checked first: most tabs are the user's, and the rest costs a copy of
    // the thread's record.
    if (!delay || !thread || !thread->tab_kept_by_model()) return std::nullopt;
    const auto metadata = thread->metadata();
    const auto& origin = metadata.forks.origin;
    return fork_tab_closes_at(
        ForkTabFacts{
            .opened_by_model = true,
            .delivered_done = origin && origin->delivery
                && origin->delivery->outcome == core::fork::Outcome::done,
            .on_screen = thread == threads_.current(),
            .busy = port_.busy(thread),
            .quiet_since = std::max(thread->last_activity(), thread->last_seen()),
        },
        delay);
}

void ForkTabSweeper::sweep() {
    const auto delay = port_.delay();
    if (!delay) return;
    const auto now = port_.now();
    // Parents in the order their first fork closed, each told once.
    struct ClosedForks {
        std::string parent_id;
        std::vector<std::string> titles;
    };
    std::vector<ClosedForks> closed;
    bool counting_down = false;
    for (const auto& thread : threads_.ordered_snapshot()) {
        const auto at = closes_at(thread, delay);
        if (!at) continue;
        if (*at > now) {
            counting_down = true;
            continue;
        }
        const auto metadata = thread->metadata();
        if (const auto error = port_.close(metadata.session_id); error.has_value()) {
            // Not retried every few seconds: the tab stays, as the user's.
            thread->claim_tab();
            core::logging::warn("Could not close finished fork tab {}: {}", metadata.session_id,
                                *error);
            continue;
        }
        const auto& origin = *metadata.forks.origin;
        auto parent = std::ranges::find(closed, origin.parent_id, &ClosedForks::parent_id);
        if (parent == closed.end()) {
            parent = closed.insert(closed.end(), ClosedForks{.parent_id = origin.parent_id});
        }
        parent->titles.push_back(origin.title.empty() ? metadata.session_id : origin.title);
    }
    for (const auto& [parent_id, titles] : closed) {
        if (const auto parent = threads_.find(parent_id)) {
            port_.notify(parent, fork_tabs_closed_notice(titles, *delay));
        }
    }
    if (counting_down || !closed.empty()) port_.repaint();
}

} // namespace tui
