#pragma once

#include "AgentMode.hpp"
#include "../context/WorkspaceUpdate.hpp"

#include <string>

namespace core::agent {

/// The session settings the system prompt describes that the user can change
/// while a conversation runs: from the settings, F2, or /workspace.
struct SessionSettings {
    core::context::WorkspaceScope workspace;
    AgentMode mode = AgentMode::Build;

    friend bool operator==(const SessionSettings&, const SessionSettings&) = default;
};

/// The `[Session Update]` message that tells the model its settings went from
/// @p told, what it was last told, to @p now. Empty when nothing it is told
/// about changed.
[[nodiscard]] std::string render_session_update(const SessionSettings& told,
                                                const SessionSettings& now);

} // namespace core::agent
