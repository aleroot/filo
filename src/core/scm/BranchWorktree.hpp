#pragma once

// Worktrees that outlive Filo: a fork's checkout on a branch of its own. The
// branch is the fork's work, so nothing here removes it; the user merges or
// deletes it like any branch.

#include <expected>
#include <filesystem>
#include <string>
#include <string_view>

namespace core::scm {

/// The top of the git checkout holding @p directory, normalized; empty when
/// it is in none.
[[nodiscard]] std::filesystem::path checkout_root(const std::filesystem::path& directory);

/// False while the sandbox is on: creating a worktree runs git (and the
/// repository's checkout filters) on the host, outside the sandbox.
[[nodiscard]] bool worktrees_available();

/// Adds a worktree of @p repository at @p root on a new branch @p branch.
/// Without @p base it starts from HEAD with the repository's Filo
/// configuration and its uncommitted tracked changes applied and left
/// uncommitted: the user's work, continued. With @p base (a branch, tag or
/// commit, e.g. `upstream/main`) it starts from that commit alone, with no
/// upstream set and none of the checkout's changes: a clean branch for a pull
/// request. Filo's configuration then comes along only where the base ignores
/// it. @p root must not exist yet; its parent directories are created.
[[nodiscard]] std::expected<void, std::string> add_branch_worktree(
    const std::filesystem::path& repository,
    const std::filesystem::path& root,
    std::string_view branch,
    std::string_view base);

/// Undoes add_branch_worktree for a fork that never started: removes the
/// worktree at @p root and deletes @p branch, which holds no work yet.
void remove_branch_worktree(const std::filesystem::path& repository,
                            const std::filesystem::path& root,
                            std::string_view branch);

} // namespace core::scm
