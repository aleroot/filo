#include "CacheContinuation.hpp"

#include <algorithm>
#include <string_view>
#include <unordered_set>

namespace core::agent {

std::optional<std::vector<core::llm::Message>> final_answer_after(
    const std::vector<core::llm::Message>& history, std::size_t request_size) {
    if (request_size >= history.size()) return std::nullopt;
    std::vector<core::llm::Message> answer(
        history.begin() + static_cast<std::ptrdiff_t>(request_size), history.end());
    const bool final_text = std::ranges::all_of(answer, [](const core::llm::Message& message) {
        return message.role == "assistant" && message.tool_calls.empty();
    });
    if (!final_text) return std::nullopt;
    return answer;
}

std::optional<std::vector<core::llm::Message>> settled_messages_after(
    const std::vector<core::llm::Message>& history, std::size_t request_size) {
    if (request_size >= history.size() || history[request_size].role != "assistant") {
        return std::nullopt;
    }
    std::vector<core::llm::Message> settled(
        history.begin() + static_cast<std::ptrdiff_t>(request_size), history.end());
    std::unordered_set<std::string_view> pending;
    for (const auto& message : settled) {
        for (const auto& call : message.tool_calls) pending.insert(call.id);
        if (message.role == "tool") pending.erase(message.tool_call_id);
    }
    if (!pending.empty()) return std::nullopt;
    return settled;
}

} // namespace core::agent
