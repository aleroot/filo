#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace core::session {

/// A conversation can support or contradict a preference once. No user text
/// survives extraction. The id selects trusted wording for both audit and recall.
struct PreferenceSignal {
    std::string id;
    std::size_t message = 0;
    bool opposed = false;
};

struct ConversationSignals {
    std::string session_id;
    std::vector<PreferenceSignal> signals;
};

struct RecurringPrompt {
    std::string id;
    std::string_view text;
    std::size_t conversations = 0;
    std::string session_id;
    std::size_t message = 0;
    // A single card line can combine several independently auditable checks.
    std::string_view before = {};
    std::string_view check = {};
    std::string_view parent = {};
};

/// Bounded, trusted lines frozen with the rest of the memory projection.
/// Match the current turn without reopening the store or rewriting the stable prefix.
struct WorkflowHints {
    std::string header;
    std::vector<std::pair<std::string_view, std::string>> lines;
    [[nodiscard]] std::string for_turn(std::string_view prompt) const;
};

/// Add a visible user message in transcript order.
void observe_preferences(ConversationSignals& conversation, std::string_view prompt,
                         std::size_t message);

/// Most recently active conversations first. A contrary request resets the
/// evidence for that preference. Plain repetition in one session adds no weight.
[[nodiscard]] std::vector<RecurringPrompt> recurring_preferences(
    std::span<const ConversationSignals> conversations);

[[nodiscard]] bool known_preference(std::string_view id);

} // namespace core::session
