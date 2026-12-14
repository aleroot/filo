#pragma once

/**
 * @file MiniMaxPromptCache.hpp
 * @brief MiniMax-protocol-local prompt-cache breakpoints.
 *
 * Owned by MiniMaxProtocol. MiniMax's Anthropic-compatible endpoint caches
 * the prefix before an explicit block-level `cache_control` marker. MiniMax
 * Code (`anthropic.ts`) places one ephemeral marker on the last system block,
 * one on the last tool and one on the last block of a trailing user message,
 * and sends no top-level marker. The shared Messages encoder's cache option
 * places a top-level automatic marker and a system marker at filo's stable
 * prompt boundary instead, so MiniMax leaves it off and adds MiniMax Code's
 * markers to the encoded request here.
 */

#include <cstddef>
#include <string>

namespace core::llm::protocols {

/// Adds MiniMax Code's three breakpoints to a serialized Messages request in
/// place. The message breakpoint skips the last @p request_local_messages
/// messages (ChatRequest::request_local_messages). A payload this cannot
/// parse is left unchanged, uncached.
void add_minimax_cache_breakpoints(std::string& payload, std::size_t request_local_messages);

} // namespace core::llm::protocols
