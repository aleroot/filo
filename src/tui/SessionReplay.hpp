#pragma once

#include "Conversation.hpp"
#include "core/session/SessionData.hpp"

#include <span>
#include <vector>

namespace tui {

struct SessionReplayOptions {
    bool include_continue_hint = false;
};

std::vector<UiMessage> build_resumed_ui_messages(
    const core::session::SessionData& data,
    SessionReplayOptions options = {});

// Use the agent's repaired history with the saved session's header.
std::vector<UiMessage> build_resumed_ui_messages(
    const core::session::SessionData& data,
    std::span<const core::llm::Message> history,
    SessionReplayOptions options);

} // namespace tui
