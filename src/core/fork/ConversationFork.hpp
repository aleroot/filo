#pragma once

// ConversationFork — what a fork starts with: the part of its parent's
// conversation it inherits, and the session that holds it.

#include "ForkTypes.hpp"
#include "core/llm/Models.hpp"
#include "core/session/SessionData.hpp"

#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace core::fork {

/// The messages a fork starts with: @p history (the system prompt excluded,
/// as Agent::get_history returns it) reduced to @p inheritance.
///
/// Inherited messages keep their text, tool calls and replay items but not
/// their file-change summaries: those describe the parent's turns, and in the
/// fork they would offer to revert work the fork never did. What a fork's
/// history records as changed is therefore its own work (changed_files).
[[nodiscard]] std::vector<core::llm::Message> inherit(
    std::span<const core::llm::Message> history, Inheritance inheritance);

/// What the host decided about a new fork.
struct ForkPlan {
    std::string session_id;
    std::string created_at;
    std::string title;
    std::string group;
    Inheritance inheritance = Inheritance::full;
    std::string working_dir;
    std::string cache_key = {};
    /// The checkout a worktree fork stands in for; empty in a shared one.
    std::string replaced_checkout = {};
};

/// The session of a new fork of @p parent: its inherited conversation, its
/// own name and directory, and an Origin pointing back at the parent. The
/// parent's goal, plan and forks stay with the parent.
[[nodiscard]] core::session::SessionData fork_session(
    const core::session::SessionData& parent, const ForkPlan& plan);

/// Files a conversation's own turns changed, first change first, each once.
/// A reverted turn's files are left out: the workspace no longer holds them.
[[nodiscard]] std::vector<std::string> changed_files(
    std::span<const core::llm::Message> history);

} // namespace core::fork
