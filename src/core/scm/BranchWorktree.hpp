#pragma once

// Worktrees that outlive Filo: a fork's checkout on a branch of its own. The
// branch is the fork's work, so nothing here removes it; the user merges or
// deletes it like any branch.

#include <expected>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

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

/// Removes the worktree at @p root, deletes @p branch and the ref keeping its
/// starting point (pin_start_tree): for a fork that never started, or once
/// its work landed. False when the worktree or the branch is still there.
bool remove_branch_worktree(const std::filesystem::path& repository,
                            const std::filesystem::path& root,
                            std::string_view branch);

/// The tree the files of the worktree at @p root make now: its commits and
/// its uncommitted changes, new files included and ignored ones left out.
/// Written through a scratch index, so the worktree's own index and branch
/// stay as they are. Nothing refers to the tree: git may collect it once it is
/// two weeks old, unless pin_start_tree keeps it.
[[nodiscard]] std::expected<std::string, std::string> worktree_tree(
    const std::filesystem::path& root);

/// Where a fork's worktree is, found from the directory it worked in.
struct BranchWorktreeLocation {
    std::filesystem::path root;
    /// The checkout the worktree stands in for.
    std::filesystem::path repository;
};

/// The worktree holding @p directory (or, when the fork removed it, its
/// nearest existing parent), provided it is still on @p branch and a
/// worktree of @p repository: of the repository whose main checkout it then
/// names, when @p repository is empty. Anything else, a checkout found in its
/// place included, is an error, so nothing unrelated is landed or removed.
[[nodiscard]] std::expected<BranchWorktreeLocation, std::string> locate_branch_worktree(
    const std::filesystem::path& directory,
    std::string_view branch,
    const std::filesystem::path& repository);

/// The ref under which pin_start_tree keeps the starting tree of the
/// worktree on @p branch.
[[nodiscard]] std::string start_tree_ref(std::string_view branch);

/// worktree_tree of the new worktree at @p root (on @p branch), kept from
/// git's garbage collection under start_tree_ref until remove_branch_worktree,
/// so a fork that works for weeks still lands against it.
[[nodiscard]] std::expected<std::string, std::string> pin_start_tree(
    const std::filesystem::path& repository,
    const std::filesystem::path& root,
    std::string_view branch);

/// How a fork's work joins the checkout its worktree stands in for.
enum class LandAs {
    /// As uncommitted changes, for the user to review.
    changes,
    /// By merging the worktree's branch.
    merge,
};

/// What landing brought into the checkout.
struct Landed {
    /// The files that changed, relative to the repository.
    std::vector<std::string> files;
    /// The merge commit, for LandAs::merge; empty when the branch had
    /// nothing the checkout lacked.
    std::string merge_commit = {};
};

/// Brings the work of the worktree at @p root (on @p branch) into
/// @p repository, the checkout it stands in for, all or nothing:
/// - changes: what the worktree's files changed since @p start_tree (from
///   worktree_tree when it was made; empty: where @p branch left the
///   checkout's HEAD), committed or not, applied as uncommitted changes.
///   Refused, with nothing applied, when it does not apply cleanly.
/// - merge: @p branch merged into the checkout's branch. Refused while the
///   worktree has uncommitted changes; a merge that conflicts is aborted.
/// The worktree and its branch stay: removing them is the caller's choice.
[[nodiscard]] std::expected<Landed, std::string> land_branch_worktree(
    const std::filesystem::path& repository,
    const std::filesystem::path& root,
    std::string_view branch,
    std::string_view start_tree,
    LandAs how);

} // namespace core::scm
