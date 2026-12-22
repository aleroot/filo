#pragma once

/**
 * @file HookPayloads.hpp
 * @brief The JSON a lifecycle hook receives about the agent's work.
 *
 * Every free-text field is clamped to 4 KiB (head and tail kept) and flagged
 * `*_truncated` when it was, so a hook never receives a whole transcript.
 */

#include "../llm/Models.hpp"

#include <span>
#include <string>
#include <string_view>

namespace core::agent {

/// UserPromptSubmit: the prompt as the user sees it, in @p mode.
[[nodiscard]] std::string build_user_prompt_hook_payload(const core::llm::Message& user_message,
                                                         std::string_view mode);

/// PreToolUse (no @p result) and PostToolUse: one call, and how it ended.
[[nodiscard]] std::string build_tool_hook_payload(const core::llm::ToolCall& tool_call,
                                                  const core::llm::Message* result = nullptr);

/// PostToolBatch: how many calls a step made and how many failed.
[[nodiscard]] std::string build_tool_batch_hook_payload(
    std::span<const core::llm::ToolCall> tool_calls,
    std::span<const core::llm::Message> results);

/// Stop: the final reply, and whether the turn changed files.
[[nodiscard]] std::string build_stop_hook_payload(const core::llm::Message& assistant_message,
                                                  std::string_view mode,
                                                  bool mutation_observed);

} // namespace core::agent
