#pragma once

#include "Types.hpp"

#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace core::review {

struct GrouperConfig {
    std::size_t prompt_budget_chars = kGroupPromptBudgetChars;
    double skip_budget_ratio = kSkipBudgetRatio;
    int plan_file_line_threshold = kPlanFileLineThreshold;
    int plan_group_line_threshold = kPlanGroupLineThreshold;
    int tiny_file_line_limit = kTinyFileLineLimit;
    std::size_t tiny_file_char_limit = kTinyFileCharLimit;
    std::size_t max_packed_files = kMaxPackedFiles;
    int max_packed_lines = kMaxPackedLines;
    std::size_t max_packed_chars = kMaxPackedChars;
};

[[nodiscard]] std::vector<FileChange> parse_unified_diff(std::string_view patch);

/// @p family_overrides puts a file (by display path) in another file's
/// family, as header_families pairs a header with its source.
[[nodiscard]] ReviewPlan plan_review(std::span<const FileChange> files,
                                     const GrouperConfig& config = {},
                                     const std::map<std::string, std::string>& family_overrides = {});

/// Pairs each changed C-family header that has no family by name with the
/// changed source file that #includes it and is named for it
/// (TurnRunner.hpp with TurnRunners.cpp), read from @p worktree_root. Maps
/// the header's path to that source's family key. A header reviewed apart
/// from its definitions can only guess at them.
/// Files whose patch exceeds @p max_patch_chars (the planner skips them)
/// are not paired.
[[nodiscard]] std::map<std::string, std::string> header_families(
    std::span<const FileChange> files,
    std::string_view worktree_root,
    std::size_t max_patch_chars = static_cast<std::size_t>(-1));

[[nodiscard]] std::string absolute_review_path(std::string_view worktree_root,
                                               std::string_view relative_path);

/// Human-readable file list for one group, shared by prompts and progress.
[[nodiscard]] std::string join_group_paths(const ReviewGroup& group);

[[nodiscard]] std::string_view file_display_path(const FileChange& file) noexcept;

/// Family key used to bundle related files (foo.cpp + foo.hpp + test_foo.cpp).
[[nodiscard]] std::string file_family_key(std::string_view path);

/// New-file line ranges covered by unified-diff hunks in @p patch.
[[nodiscard]] std::vector<LineRange> parse_hunk_ranges(std::string_view patch);

/// Drop or snap findings whose location does not overlap the supplied diff.
/// Returns how many findings were removed as undrifted noise.
std::size_t localize_findings(std::vector<Finding>& findings,
                              std::span<const FileChange> files,
                              std::string_view worktree_root = {},
                              int snap_slack_lines = kLocalizationSnapSlackLines);

} // namespace core::review
