#pragma once

// PromptTree — the prompt history arranged by thread, for /prompts.
//
// A thread is listed by its first prompt. Under it, oldest first, come its
// follow-ups and the threads forked from it (each again a first prompt with
// its own follow-ups). Pure: it reads records and returns indices into them,
// so the picker can render, filter and act on entries without copying them.

#include "core/history/PromptHistoryStore.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

namespace core::history {

/// What a node is to the node above it.
enum class PromptRole : std::uint8_t {
    Initial,   ///< The first prompt of a thread listed at the top level.
    FollowUp,  ///< A later prompt of the thread above.
    Fork,      ///< The first prompt of a thread forked from the one above.
};

struct PromptNode {
    std::size_t entry = 0;            ///< Index into the records (oldest first).
    PromptRole role = PromptRole::Initial;
    std::size_t latest = 0;           ///< The newest entry in this subtree.
    std::size_t prompt_count = 1;     ///< Prompts in this subtree, this one included.
    std::vector<PromptNode> children; ///< Follow-ups and forks, oldest first.
};

struct PromptTreeOptions {
    bool include_drafts = false;
    bool include_commands = false;
    /// The visible thread: the tree holding it is listed first.
    std::string current_session = {};
    /// Threads of this workspace are listed before the others; when empty,
    /// every thread counts as local.
    std::string current_workspace = {};
    /// When set, only the threads of these sessions are listed (a fork
    /// whose parent is not becomes a top-level thread).
    std::optional<std::unordered_set<std::string>> only_sessions = std::nullopt;
};

struct PromptForest {
    /// The current thread's tree, then the current workspace's, then the
    /// rest; each group by latest activity, newest first.
    std::vector<PromptNode> roots;
    /// roots[0, local_count): the current thread's tree and the current
    /// workspace's; the rest come from other workspaces.
    std::size_t local_count = 0;
    /// Prompts listed, at every depth.
    std::size_t prompt_count = 0;
};

/// Whether @p entry is a slash command rather than a prompt.
[[nodiscard]] bool is_command_entry(const PromptHistoryEntry& entry) noexcept;

/// Arranges @p records (oldest first, as PromptHistoryStore::records gives
/// them) into threads. Drafts and slash commands are left out unless
/// @p options asks for them; a thread whose first prompt is left out starts
/// at its first listed one. A fork whose parent lists nothing, and an entry
/// recorded without a session, stand at the top level.
[[nodiscard]] PromptForest build_prompt_tree(std::span<const PromptHistoryEntry> records,
                                             const PromptTreeOptions& options);

} // namespace core::history
