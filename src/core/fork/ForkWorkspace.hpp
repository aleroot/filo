#pragma once

// ForkWorkspace — where a fork works: which checkout it writes, and which
// roots its tools reach.

#include "ForkTypes.hpp"
#include "core/workspace/Workspace.hpp"

#include <expected>
#include <filesystem>
#include <optional>
#include <string>

namespace core::fork {

/// The workspace of a fork.
struct ForkScope {
    core::workspace::WorkspaceSnapshot snapshot;
    /// False when a root of the fork's workspace still contains the checkout
    /// its worktree stands in for, so its file tools could write there. True
    /// without a worktree: there is nothing to keep it out of.
    bool confined = true;
};

/// Every root the parent sees, with @p working_dir as the primary, so a fork
/// in one repository still reads the others it was planned with. @p replaced,
/// when set, is the checkout a worktree stands in for: it and every root
/// inside it are left out, so paths the fork inherited from the parent's
/// conversation cannot reach the parent's files through Filo's file tools.
[[nodiscard]] ForkScope fork_workspace(const core::workspace::WorkspaceSnapshot& parent,
                                       const std::filesystem::path& working_dir,
                                       const std::filesystem::path& replaced = {});

/// The workspace of a fork reopened after its thread closed (from the picker,
/// or after a restart): fork_workspace around its own @p working_dir, with
/// the roots open now in place of its parent's, and still outside the
/// checkout its worktree stands in for. Empty when @p working_dir is gone
/// (its worktree was removed): the fork then opens like any other session.
[[nodiscard]] std::optional<core::workspace::WorkspaceSnapshot> reopened_workspace(
    const core::workspace::WorkspaceSnapshot& current, const Origin& origin,
    const std::filesystem::path& working_dir);

/// What the host found out about where a fork would write.
struct IsolationFacts {
    Isolation requested = Isolation::automatic;
    /// The commit the fork's branch starts from, as the model named it; empty
    /// to continue from the checkout as it is. A base always means a worktree.
    std::string base = {};
    /// The git checkout holding the fork's directory; empty when there is none.
    std::filesystem::path repository = {};
    /// The parent, or a fork still working in the shared checkout, writes in
    /// that repository.
    bool shares_with_writer = false;
    /// A worktree can be created here (not under the sandbox, for one).
    bool worktrees_available = true;
};

struct IsolationChoice {
    /// `shared` or `worktree`, never `automatic`.
    Isolation isolation = Isolation::shared;
    /// Why, in words the model can repeat to the user.
    std::string reason;
};

/// Resolves `auto` and checks that a worktree, when one is required (an
/// explicit `worktree`, or a base), is possible.
[[nodiscard]] std::expected<IsolationChoice, std::string> choose_isolation(
    const IsolationFacts& facts);

} // namespace core::fork
