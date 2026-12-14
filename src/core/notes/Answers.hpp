#pragma once

// The answers of a conversation, as a person would point at them: one per
// turn, the text the turn ended with, newest first.

#include "NoteStore.hpp"
#include "core/llm/Models.hpp"

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace core::notes {

struct ConversationAnswer {
    /// What the user asked (the prompt as typed, before attachments).
    std::string prompt;
    /// The last assistant text of the turn: its answer, without the
    /// intermediate "let me look at…" messages between tool calls.
    std::string answer;
    /// One-based position of the turn in the conversation.
    std::size_t turn = 0;
};

/// Every turn that ended with assistant text, most recent first.
[[nodiscard]] std::vector<ConversationAnswer> conversation_answers(
    std::span<const core::llm::Message> history);

/// A note holding @p answer: titled after the answer's first heading, else
/// after the question; `origin` names the conversation it came from.
[[nodiscard]] NoteDraft answer_note(const ConversationAnswer& answer,
                                    std::string_view session_id);

} // namespace core::notes
