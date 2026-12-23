#pragma once

// ForkMessages — the words a fork and its parent read: the assignment that
// opens a fork, and the report a parent receives when its forks deliver.

#include "ConversationFork.hpp"
#include "ForkHost.hpp"
#include "ForkLedger.hpp"
#include "ForkTypes.hpp"

#include <cstddef>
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
    /// Set when the fork kept the parent's turns only up to one of its
    /// prompts: that prompt's number, and how many the parent holds.
    std::size_t kept_prompts = 0;
    std::size_t prompts = 0;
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
    /// The parent's other forks that have not delivered.
    std::vector<Child> siblings = {};
};

/// The first message of a fork's own conversation.
[[nodiscard]] std::string assignment_text(const Assignment& assignment);

/// What Child::task keeps of a fork's task.
[[nodiscard]] std::string task_opening(std::string_view task);

/// What a working fork hears when its parent starts @p newcomer beside it.
[[nodiscard]] std::string sibling_text(const Child& newcomer);

/// What a fork hears when the thread that started it tells it @p message.
[[nodiscard]] std::string tell_text(std::string_view parent_label, std::string_view message);

/// The files a fork's turns changed, by its session id.
using ChangedFiles = std::function<RecordedChanges(std::string_view session_id)>;

/// What the parent's conversation receives for @p announcement. A join of a
/// group with a follow-up ends with it, when every fork finished; otherwise
/// it says why the follow-up did not start.
[[nodiscard]] std::string report_text(const Announcement& announcement,
                                      const ChangedFiles& changed_files);

/// One line for the parent's transcript.
[[nodiscard]] std::string report_notice(const Announcement& announcement);

/// Why a halted fork stopped, completing "stopped: …"; empty when it runs
/// or has delivered.
[[nodiscard]] std::string halt_phrase(const ForkView& view);

/// What the parent's conversation receives when forks it started halted
/// without delivering: why each stopped, and how to continue it. Comes from
/// Filo, not from the user.
[[nodiscard]] std::string halt_report_text(const std::vector<ForkView>& halted);

/// One line for the parent's transcript when forks halted.
[[nodiscard]] std::string halt_notice(const std::vector<ForkView>& halted);

/// The prompt that continues a fork whose turn ended without delivering.
/// Work mode and the interactive `fork resume` share it.
[[nodiscard]] std::string resume_prompt();

/// How landing brought a fork's work in: "by a merge", "as uncommitted changes".
[[nodiscard]] std::string_view landing_phrase(Landing how) noexcept;

/// What became of a landed fork's worktree and branch at @p root.
[[nodiscard]] std::string cleanup_text(bool removed, std::string_view root,
                                       std::string_view branch);

/// What the parent hears when fork @p child landed its own work in @p checkout.
[[nodiscard]] std::string self_landing_report(const Child& child, std::string_view checkout,
                                              Landing how, std::string_view cleanup);

/// The line a landed fork's transcript gets.
[[nodiscard]] std::string landing_notice(std::string_view checkout, Landing how,
                                         std::string_view cleanup);

/// One line for what @p report landed: the fork, or how many and how many
/// files, then the refusal that stopped landing, if any.
[[nodiscard]] std::string landing_summary(const LandReport& report);

/// True when @p announcement should start the parent's follow-up turn.
[[nodiscard]] bool starts_follow_up(const Announcement& announcement) noexcept;

} // namespace core::fork
