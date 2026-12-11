#pragma once

// MainCheckout — which repository a linked worktree belongs to.
//
// A worktree (a fork's, a review's, or one the user added) is another
// checkout of the same repository: what Filo remembers about the project and
// the conversations held there belong to the repository, not to the
// worktree's own path, which is usually removed after the work merges.

#include <filesystem>

namespace core::scm {

/// @p directory as the same place in the repository's main checkout when it
/// lies inside a linked git worktree; @p directory itself otherwise (a main
/// checkout, a submodule, a bare repository's worktree, or no repository).
/// Reads the worktree's `.git` file and its `commondir`: no git process.
[[nodiscard]] std::filesystem::path in_main_checkout(const std::filesystem::path& directory);

} // namespace core::scm
