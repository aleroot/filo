#pragma once

// ForkMessages — the words a fork and its parent read: the assignment that
// opens a fork, and the report a parent receives when its forks deliver.

#include "ForkLedger.hpp"
#include "ForkTypes.hpp"

#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace core::fork {

/// Everything a fork is told when it starts.
struct Assignment {
    std::string parent_id;
    std::string parent_label;
    std::string title;
    std::string task;
    Inheritance inheritance = Inheritance::full;
    std::string working_dir;
    /// Empty when the fork reports on its own rather than with a group.
    std::string group = {};
    /// Set for a worktree: its branch and the checkout it stands in for.
    std::string branch = {};
    std::string replaced_checkout = {};
    std::string worktree_root = {};
    /// What the branch started from; empty when it continues the checkout's
    /// HEAD and uncommitted changes.
    std::string base = {};
};

/// The first message of a fork's own conversation.
[[nodiscard]] std::string assignment_text(const Assignment& assignment);

/// The files a fork's turns changed, by its session id.
using ChangedFiles = std::function<std::vector<std::string>(std::string_view session_id)>;

/// What the parent's conversation receives for @p announcement. A join of a
/// group with a follow-up ends with it, when every fork finished; otherwise
/// it says why the follow-up did not start.
[[nodiscard]] std::string report_text(const Announcement& announcement,
                                      const ChangedFiles& changed_files);

/// One line for the parent's transcript.
[[nodiscard]] std::string report_notice(const Announcement& announcement);

/// True when @p announcement should start the parent's follow-up turn.
[[nodiscard]] bool starts_follow_up(const Announcement& announcement) noexcept;

} // namespace core::fork
