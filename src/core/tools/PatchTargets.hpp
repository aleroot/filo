#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::tools {

/// Paths a patch will touch, relative to the patch working directory.
/// Unified diffs are the `---`/`+++` paths `patch -p1` sees (`a/` and `b/`
/// stripped, `/dev/null` skipped). A Codex envelope (`*** Begin Patch`) yields
/// its Update, Add, Delete, and Move paths verbatim, so a context line cannot
/// be mistaken for a unified header.
[[nodiscard]] std::vector<std::string> patch_target_paths(std::string_view patch_text);

/// True when the first non-empty line is `*** Begin Patch` at column 0.
[[nodiscard]] bool is_codex_patch(std::string_view patch_text) noexcept;

/// A file an envelope renames: `*** Update File: from` then `*** Move to: to`.
struct PatchMove {
    std::string from;
    std::string to;
};

/// The renames of a Codex envelope, paths as patch_target_paths() yields
/// them. Unified diffs and moves of a file onto itself yield none.
[[nodiscard]] std::vector<PatchMove> patch_moves(std::string_view patch_text);

/// A reason to refuse a unified diff before invoking `patch`, or nullopt when
/// the text has no counted hunks or every hunk body agrees with its header.
/// Apple patch 2.0 reports a bad count as "No file found" because the repair
/// prompt reads the rest of the diff. Callers surface this message instead.
[[nodiscard]] std::optional<std::string> unified_diff_diagnostic(std::string_view patch_text);

/// @p patch_text with each hunk header's line counts recounted from its body,
/// blank lines inside a body made context lines, and blank lines after a body
/// dropped. Starts and everything outside hunks are kept. Envelopes are
/// returned unchanged.
[[nodiscard]] std::string repair_unified_hunk_counts(std::string_view patch_text);

} // namespace core::tools
