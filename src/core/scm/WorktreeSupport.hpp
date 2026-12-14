#pragma once

// Helpers every kind of Filo worktree shares: running git against a
// repository, and seeding a new worktree with what the user has but has not
// committed. EphemeralWorktree (Boost candidates) and add_branch_worktree
// (forks) differ in lifetime, not in how a worktree is made.

#include <cstddef>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>

namespace core::scm::worktree {

struct CommandResult {
    std::string output = {};
    int exit_code = -1;
    bool truncated = false;
};

/// What happens to a command's stderr.
enum class Stderr {
    /// Folded into the output, for messages a caller may show.
    merged,
    /// Dropped, for output that must stay exactly what the command printed
    /// (a patch git may interleave warnings with).
    discarded,
};

/// Runs @p command, keeping at most @p max_output bytes of its output.
[[nodiscard]] CommandResult run(const std::string& command,
                                std::size_t max_output = std::numeric_limits<std::size_t>::max(),
                                Stderr stderr_output = Stderr::merged);

/// @p value as one single-quoted shell word.
[[nodiscard]] std::string quote(std::string_view value);

/// A git command line for the repository at @p root. Every command names its
/// repository with `git -C`, so none depends on the process's directory.
[[nodiscard]] std::string git(const std::filesystem::path& root, std::string_view args);

/// @p label reduced to a short lowercase alphabet a path or branch can hold.
[[nodiscard]] std::string sanitize(std::string_view label);

/// Copies @p repository's `.filo/` into @p worktree_root, after
/// apply_uncommitted_changes (a file it already changed would fail the patch). Filo's project
/// configuration is conventionally gitignored, so a checkout would not have
/// it, and without it the copy finds no verification recipes. Bounded: the
/// directory holds small configuration, not caches. The notebook
/// (`.filo/notes`) stays behind: a worktree reads the main checkout's.
void copy_project_config(const std::filesystem::path& repository,
                         const std::filesystem::path& worktree_root);

/// Applies @p repository's uncommitted tracked changes inside
/// @p worktree_root, so the copy starts from what the user has rather than
/// from a stale commit. Untracked files stay behind: they are often large
/// build output. A failure, or a diff too large to replay, only means a clean
/// start from HEAD.
void apply_uncommitted_changes(const std::filesystem::path& repository,
                               const std::filesystem::path& worktree_root);

} // namespace core::scm::worktree
