#pragma once

#include "Types.hpp"

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace core::review {

// The changed files a review is limited to, and what the limit left out.
struct ScopedFiles {
    std::vector<FileChange> files;
    /// Changed files no scope entry selected.
    int outside = 0;
    /// Scope entries, as given, that selected no changed file.
    std::vector<std::string> unmatched;
};

/// Keeps the changed files a scope entry names. Entries are absolute or
/// relative to `worktree_root`; an empty scope keeps everything. By default
/// an entry names a file or a directory and everything below it, and a
/// rename is selected by either of its paths. With `exact_files` an entry
/// selects only a file whose new path equals it: the caller is rerunning
/// specific units and must not pick up a file another unit covered.
[[nodiscard]] ScopedFiles apply_scope(std::vector<FileChange> files,
                                      std::span<const std::string> scope,
                                      std::string_view worktree_root,
                                      bool exact_files = false);

} // namespace core::review
