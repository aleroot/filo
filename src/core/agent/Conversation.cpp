#include "Conversation.hpp"


namespace core::agent {

void Conversation::set_system_prompt(std::string prompt) {
    if (!messages_.empty() && messages_.front().role == "system") {
        messages_.front().content = std::move(prompt);
        return;
    }
    messages_.insert(messages_.begin(), core::llm::Message{.role = "system", .content = std::move(prompt)});
}

void Conversation::compact(std::string summary) {
    summary_ = std::move(summary);
    edit([](Messages& messages) {
        const bool has_system = !messages.empty() && messages.front().role == "system";
        messages.erase(messages.begin() + (has_system ? 1 : 0), messages.end());
    });
}

void Conversation::rewind_to(std::size_t first) {
    ++generation_;
    edit([first](Messages& messages) {
        if (first < messages.size()) {
            messages.erase(messages.begin() + static_cast<std::ptrdiff_t>(first), messages.end());
        }
    });
}

void Conversation::replace(Messages messages, std::string summary) {
    ++generation_;
    summary_ = std::move(summary);
    edit([&](Messages& current) { current = std::move(messages); });
}

} // namespace core::agent
