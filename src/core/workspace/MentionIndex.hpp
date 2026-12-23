#pragma once

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace core::workspace {

/// One workspace-relative path candidate offered for `@` mention completion.
struct MentionSuggestion {
    std::string display_path;
    std::string insertion_text;
    std::string search_path = {};
    std::string search_basename = {};
    int depth = 0;
    bool is_directory = false;
};

/// Walks `root` once, honouring agent-ignore visibility and pruning generated
/// directories, producing a path-sorted index suitable for repeated queries.
std::vector<MentionSuggestion> build_mention_index(const std::filesystem::path& root,
                                                   std::stop_token stop_token = {});

/// Ranks `index` against `query`: exact basename (with or without extension),
/// path prefix, basename prefix, segment prefix, then substring. Ties break on
/// shorter basename when the basename matched, then shallower depth, shorter
/// path, then name.
std::vector<MentionSuggestion> search_mention_index(const std::vector<MentionSuggestion>& index,
                                                    std::string_view query,
                                                    std::size_t max_results);

/// One match of ``search_mention_indexes``: the position of its index and its entry.
struct MentionMatch {
    std::size_t index = 0;
    const MentionSuggestion* suggestion = nullptr;
};

/// Ranks several indexes as one, with the rules of ``search_mention_index``.
/// A better match wins in any index; an equal match keeps the order of `indexes`.
/// Each match points into its index, so the indexes must outlive the result.
std::vector<MentionMatch> search_mention_indexes(
    std::span<const std::vector<MentionSuggestion>* const> indexes,
    std::string_view query,
    std::size_t max_results);

/// Thread-safe, TTL-bounded cache of per-root mention indexes.
///
/// Completion is keystroke-driven, so one walk is amortised across a burst of
/// requests. Entries expire instead of being invalidated by a filesystem
/// watcher, which keeps workspace edits visible without any background state.
class MentionIndexCache {
public:
    using Clock = std::chrono::steady_clock;
    using Index = std::vector<MentionSuggestion>;

    explicit MentionIndexCache(Clock::duration ttl) noexcept : ttl_(ttl) {}

    /// Returns the index for `root`, rebuilding it when absent or expired.
    [[nodiscard]] std::shared_ptr<const Index> index_for(const std::filesystem::path& root);

private:
    struct Entry {
        std::shared_ptr<const Index> index;
        Clock::time_point expires_at;
    };

    Clock::duration ttl_;
    std::mutex mutex_;
    std::unordered_map<std::string, Entry> entries_;
};

} // namespace core::workspace
