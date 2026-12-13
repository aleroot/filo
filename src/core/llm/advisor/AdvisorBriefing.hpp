#pragma once

#include "../Models.hpp"

#include <cstddef>
#include <span>
#include <string>
#include <string_view>

namespace core::llm::advisor {

/// The standing instructions of an advisor Filo hosts: its system prompt.
/// The same text on every consultation, so it stays in the advisor
/// provider's prompt cache.
[[nodiscard]] std::string_view advisor_instructions();

/// What the executor was told about the project and the workspace, from its
/// prompt: the advisor judges the work by the same rules. How to drive
/// Filo's tools stays out.
[[nodiscard]] std::string project_context(const core::context::PromptPlan& plan);

/// What the advisor is shown when the executor consults it.
struct BriefingInput {
    /// The executor's conversation, up to and including the message that
    /// asks for the consultation.
    std::span<const Message> conversation = {};
    /// The summary that replaced compacted turns; empty when none did.
    std::string_view summary = {};
    /// What the executor was told about the project and the workspace.
    std::string_view project_context = {};
    /// The executor's question.
    std::string_view question = {};
    /// The tool call that asks: shown as the question, not in the transcript.
    std::string_view call_id = {};
    /// The most the briefing may take, in bytes.
    std::size_t budget_bytes = 0;
};

/// The advisor's view of the conversation: one user message.
struct Briefing {
    std::string text;
    /// Messages left out between the first one and the latest ones, so the
    /// briefing fits its budget.
    std::size_t omitted_messages = 0;
    /// Entries cut to their head and tail.
    std::size_t shortened_entries = 0;
};

/**
 * @brief Renders the executor's conversation for the advisor.
 *
 * Plain tagged text rather than the executor's own messages: any model on any
 * wire reads it, the advisor is never handed tool calls it might try to
 * answer, and the executor's tool schemas stay out of the advisor's prompt.
 *
 * The rendering is deterministic and grows only at its end, so consecutive
 * consultations in one conversation share a prefix the advisor provider can
 * cache. The question comes last for the same reason. Earlier consultations
 * are rendered as such, which is the advisor's memory of its own advice.
 *
 * When the conversation does not fit @p budget_bytes the first message (the
 * task) and the latest messages are kept, and the briefing says how many in
 * between were left out.
 */
[[nodiscard]] Briefing build_briefing(const BriefingInput& input);

} // namespace core::llm::advisor
