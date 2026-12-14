#include "Answers.hpp"

#include "core/utils/StringUtils.hpp"

#include <algorithm>
#include <format>

namespace core::notes {
namespace {

using core::utils::str::trim_ascii_view;

/// The first ATX heading of @p text, outside code fences.
[[nodiscard]] std::string_view first_heading(std::string_view text) noexcept {
    bool fenced = false;
    while (!text.empty()) {
        const auto end = text.find('\n');
        const auto line = trim_ascii_view(text.substr(0, end));
        text = end == std::string_view::npos ? std::string_view{} : text.substr(end + 1);
        if (line.starts_with("```") || line.starts_with("~~~")) {
            fenced = !fenced;
            continue;
        }
        if (fenced || !line.starts_with('#')) continue;
        auto heading = line;
        while (heading.starts_with('#')) heading.remove_prefix(1);
        if (!heading.empty() && heading.front() != ' ' && heading.front() != '\t') continue;
        if (const auto title = trim_ascii_view(heading); !title.empty()) return title;
    }
    return {};
}

[[nodiscard]] std::string_view first_line(std::string_view text) noexcept {
    text = trim_ascii_view(text);
    return trim_ascii_view(text.substr(0, text.find('\n')));
}

} // namespace

std::vector<ConversationAnswer> conversation_answers(std::span<const core::llm::Message> history) {
    std::vector<ConversationAnswer> answers;
    ConversationAnswer current;
    bool in_turn = false;
    const auto close_turn = [&] {
        if (in_turn && !trim_ascii_view(current.answer).empty()) answers.push_back(current);
    };
    std::size_t turn = 0;
    for (const auto& message : history) {
        if (message.role == "user" && !message.synthetic) {
            close_turn();
            current = ConversationAnswer{
                .prompt = std::string(trim_ascii_view(!message.input_text.empty() ? message.input_text
                                                                       : message.content)),
                .answer = {},
                .turn = ++turn,
            };
            in_turn = true;
            continue;
        }
        // Text beside a tool call is the turn thinking aloud, not its answer.
        if (message.role != "assistant") continue;
        if (!message.tool_calls.empty()) current.answer.clear();
        else if (!trim_ascii_view(message.content).empty()) current.answer = message.content;
    }
    close_turn();
    std::ranges::reverse(answers);
    return answers;
}

NoteDraft answer_note(const ConversationAnswer& answer, std::string_view session_id) {
    std::string title(first_heading(answer.answer));
    if (title.empty()) title = std::string(first_line(answer.prompt));
    return NoteDraft{
        .title = std::move(title),
        .body = answer.answer,
        .source = "answer",
        .origin = session_id.empty() ? std::string{} : std::format("session {}", session_id),
        .asked = answer.prompt,
    };
}

} // namespace core::notes
