#pragma once

#include "AgentMode.hpp"
#include "../context/WorkspaceUpdate.hpp"
#include "../llm/Models.hpp"

#include <string>
#include <string_view>

namespace core::agent {

/// First lines of the messages that tell a running conversation its settings
/// or its task state changed since its system prompt said otherwise.
inline constexpr std::string_view kSessionUpdateHeader = "[Session Update]\n";
inline constexpr std::string_view kTaskStateUpdateHeader = "[Task State Update]\n";

/// Whether @p message is one of those updates: after it, the model holds a
/// state its system prompt does not describe.
[[nodiscard]] inline bool is_state_update(const core::llm::Message& message) noexcept {
    return message.role == "user" && message.synthetic
        && (message.content.starts_with(kSessionUpdateHeader)
            || message.content.starts_with(kTaskStateUpdateHeader));
}

/// The session settings the system prompt describes that the user can change
/// while a conversation runs: from the settings, F2, or /workspace.
struct SessionSettings {
    core::context::WorkspaceScope workspace;
    AgentMode mode = AgentMode::Build;
    /// The project instructions and the skill catalog, as the prompt states
    /// them: the workspace folders decide which apply.
    std::string steering{};
    std::string skills{};

    friend bool operator==(const SessionSettings&, const SessionSettings&) = default;
};

/// The `[Session Update]` message that tells the model its settings went from
/// @p told, what it was last told, to @p now. A new mode comes with
/// @p mode_rules, what the prompt would say about it
/// (PromptFraming::mode_rules). Empty when nothing it is told about changed.
[[nodiscard]] std::string render_session_update(const SessionSettings& told,
                                                const SessionSettings& now,
                                                std::string_view mode_rules);

} // namespace core::agent
