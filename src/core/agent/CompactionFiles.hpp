#pragma once

// The files a compacted conversation was working on, brought back as they
// are now. The summary keeps what was learned; without the files themselves
// the agent reads them all again after compacting (on Filo's recorded
// sessions, 4.6 re-reads in the first turn after a compaction against 1.7
// after an expired cache that was sent whole). Claude Code re-reads up to
// five files after compacting for the same reason.

#include "../context/SessionContext.hpp"
#include "../llm/Models.hpp"

#include <cstddef>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

namespace core::agent {

/// The files a conversation's successful tool calls read or wrote. Calls are
/// noted as they finish, so one an exec script makes counts like a direct
/// one, and a patch counts for every file it touches: Codex models work
/// almost entirely through scripts and `apply_patch`, which the history
/// alone does not show. Bounded to the most recently used files.
/// Thread-safe: parallel tool calls note concurrently.
class RecentFiles {
public:
    /// How many distinct files are remembered.
    static constexpr std::size_t kCapacity = 64;

    /// Records the files @p call read or wrote; call it only for a call that
    /// succeeded, since a denied one never had leave to reach its file.
    void note(const core::llm::ToolCall& call, const core::context::SessionContext& context);

    /// Starts over from a loaded conversation: what its successful top-level
    /// calls used. Calls a script made are not in a history and are lost.
    void reset(const std::vector<core::llm::Message>& history,
               const core::context::SessionContext& context);

    /// Forgets every file: the conversation starts over.
    void clear();

    /// The remembered files that still exist and that @p context may read
    /// now, most recently modified first; among equals, the one used last.
    /// Each is checked again as a read would be (scope, symlinks resolved,
    /// ignore rules): a directory may have become a link out of the
    /// workspace since the call that used it.
    [[nodiscard]] std::vector<std::filesystem::path> by_modification(
        const core::context::SessionContext& context) const;

private:
    void touch_unlocked(std::filesystem::path path);

    mutable std::mutex mutex_;
    /// Least recently used first, each once.
    std::vector<std::filesystem::path> used_;
};

/// The current text of up to @p max_files of @p files, in order. A file over
/// @p max_file_tokens, or not text, is named without its content. Paths
/// under @p root are shown relative to it. Empty when there is nothing to
/// show.
[[nodiscard]] std::string current_files_section(
    const std::vector<std::filesystem::path>& files,
    std::size_t max_files,
    std::size_t max_file_tokens,
    const std::filesystem::path& root);

} // namespace core::agent
