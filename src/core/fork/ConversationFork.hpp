#pragma once

// ConversationFork — what a fork starts with: the part of its parent's
// conversation it inherits, and the session that holds it.

#include "ForkTypes.hpp"
#include "core/llm/Models.hpp"
#include "core/session/SessionData.hpp"

#include <cstddef>
#include <expected>
#include <optional>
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

/// Where a fork that keeps its parent's turns up to one of the user's
/// prompts cuts the parent's conversation.
struct TurnCut {
    /// The messages the fork keeps: a prefix of the history.
    std::size_t messages = 0;
    /// The user's prompts the kept prefix holds, and the conversation holds.
    std::size_t kept_prompts = 0;
    std::size_t prompts = 0;
    /// Short previews, so the model can see it cut where it meant to.
    std::string last_kept = {};
    std::string first_dropped = {};
    /// The dropped turns told the model its settings or task state changed,
    /// so what the conversation announced last is not what the kept prefix
    /// told it.
    bool drops_state_updates = false;
};

/// The cut that keeps the turns of @p history up to its @p at-th prompt of
/// the user and drops the later ones: 1 is the first prompt, -1 the latest
/// (everything), -2 the one before it. A prompt is a user message that is
/// not synthetic, as /rewind counts them; context Filo added for the next
/// turn (a repository snapshot, say) goes with that turn.
///
/// @p summarized: the conversation was compacted. Its summary then covers
/// everything up to the compaction, including the turns of the prompts it
/// kept verbatim (the user messages it starts with), so a cut among those
/// cannot leave them behind and is refused.
[[nodiscard]] std::expected<TurnCut, std::string> cut_after_prompt(
    std::span<const core::llm::Message> history, int at, bool summarized = false);

/// What the host found out about what a fork can inherit.
struct ContextFacts {
    /// As the order asked; nullopt lets choose_context pick.
    std::optional<Inheritance> requested = std::nullopt;
    /// The fork works in the parent's own directory, so its prompt can be
    /// the parent's and re-read the parent's prompt cache.
    bool same_directory = false;
    /// TurnCut::drops_state_updates of the cut the order asked for.
    bool drops_state_updates = false;
};

struct ContextChoice {
    Inheritance inheritance = Inheritance::full;
    /// Picked by choose_context rather than asked for.
    bool chosen = false;
    /// The fork starts with the parent's prompt (Agent::prompt_seed) and
    /// cache key.
    bool cache_shared = false;
    /// Why, in words the model can repeat to the user.
    std::string cache_note;
};

/// What a fork inherits, and whether it shares the parent's prompt cache.
/// Unless asked, a fork in the parent's directory inherits everything: the
/// cache makes the copy cheap. Anywhere else its prompt starts a new cache,
/// and every inherited tool result would be sent anew on each of its
/// requests, so it inherits requests and answers.
[[nodiscard]] ContextChoice choose_context(const ContextFacts& facts);

/// What the host decided about a new fork.
struct ForkPlan {
    std::string session_id;
    std::string created_at;
    std::string title;
    std::string group;
    Inheritance inheritance = Inheritance::full;
    std::string working_dir;
    /// How many of the parent's messages the fork draws from (TurnCut);
    /// nullopt: all of them.
    std::optional<std::size_t> keep_messages = std::nullopt;
    std::string cache_key = {};
    /// The checkout a worktree fork stands in for; empty in a shared one.
    std::string replaced_checkout = {};
};

/// The session of a new fork of @p parent: its inherited conversation, its
/// own name and directory, and an Origin pointing back at the parent. The
/// parent's goal, plan and forks stay with the parent.
[[nodiscard]] core::session::SessionData fork_session(
    const core::session::SessionData& parent, const ForkPlan& plan);

/// What a conversation's turns recorded as changed.
struct RecordedChanges {
    /// First change first, each once.
    std::vector<std::string> paths;
    /// A turn found changes it cannot tell from another writer's, as in a
    /// checkout other threads change too: some paths may not be its work.
    bool may_include_others = false;
    /// The conversation's turn was still running, so its changes so far are
    /// not recorded yet.
    bool turn_running = false;
};

/// Files a conversation's own turns changed. A reverted turn's files are
/// left out: the workspace no longer holds them.
[[nodiscard]] RecordedChanges changed_files(std::span<const core::llm::Message> history);

} // namespace core::fork
