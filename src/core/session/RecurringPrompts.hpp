#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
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
    std::string_view milestone = {};
    std::string_view check = {};
    std::string_view parent = {};
};

/// Bounded, trusted lines frozen with the rest of the memory projection.
/// Match the current turn without reopening the store or rewriting the stable prefix.
class WorkflowHints {
public:
    [[nodiscard]] static WorkflowHints build(std::span<const RecurringPrompt> items,
                                             std::string_view header, std::size_t budget);
    [[nodiscard]] bool empty() const noexcept { return lines_.empty(); }
    [[nodiscard]] std::size_t bytes() const noexcept;
    [[nodiscard]] std::string for_turn(std::string_view prompt) const;

private:
    struct Line {
        std::string_view milestone;
        std::string text;
    };
    std::string header_;
    std::vector<Line> lines_;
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
