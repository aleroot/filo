#pragma once

/**
 * @file UnfinishedReply.hpp
 * @brief Recognises a reply that announced its next action and then ended.
 *
 * Some models (MiniMax among them) end a turn on "Let me check the parser:"
 * or "Now I'll run the tests." without the tool call that should follow.
 * oh-my-pi (can1357/oh-my-pi, session/turn-recovery.ts) asks a judge model
 * whether such a turn stopped early; Filo reads the reply's last sentence
 * instead, which costs no request and only recognises English.
 */

#include <string_view>

namespace core::agent {

/// The reply's last sentence announces what the model is about to do ("Let me
/// read the file.", "I'll now run the tests:", "Now checking the logs."), or
/// its last line ends in a colon with nothing after it. A question, an offer
/// ("Let me know if…", "I can … if you want") or an unfinished code block is
/// not one.
[[nodiscard]] bool announces_next_action(std::string_view reply);

} // namespace core::agent
