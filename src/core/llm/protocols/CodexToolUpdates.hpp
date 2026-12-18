#pragma once

/**
 * @file
 * @brief How a Responses Lite conversation tells the model its tools changed.
 *
 * codex-rs (core/src/context/world_state/top_level_tools.rs, incremental_tools
 * and incremental_exec_tools, both on by default) keeps the tools a
 * conversation first declared at the front of every request, so the cached
 * prefix survives a catalog change. A later change becomes items after the
 * message where it took effect: changed top-level tools in an
 * `additional_tools` item, the tools a script calls as complete replacement
 * entries for `functions.exec`, and removals as notices.
 *
 * The conversation records the changes (Message::tool_declarations); this
 * unit only renders them.
 */

#include "../Models.hpp"

#include <functional>
#include <span>
#include <string>
#include <vector>

namespace core::llm::codex_tool_updates {

/// What the wire knows about its own tool layout.
struct Layout {
    /// The model calls its tools from an `exec` script (code_mode_only).
    bool script = false;
    /// For a script model: whether a tool is declared beside `exec` rather
    /// than inside it.
    std::function<bool(const Tool&)> top_level;
    /// The `additional_tools` item declaring @p tools (top-level tools only).
    std::function<std::string(std::span<const Tool>)> declarations_item;
    /// How a removal notice names a top-level tool (`functions.<name>`).
    std::function<std::string(const Tool&)> qualified_name;
};

/// Whether @p messages carry a recorded change after their baseline.
[[nodiscard]] bool has_tool_changes(const std::vector<Message>& messages);

/// @p messages with, after each message that recorded a tool change, the
/// messages that tell the model about it. @p baseline is what the request
/// declares at its front. A declarations item travels as the wire's own form
/// of a developer message (kNativeMessageContinuationKind).
[[nodiscard]] std::vector<Message> with_tool_updates(const std::vector<Message>& messages,
                                                     std::span<const Tool> baseline,
                                                     const Layout& layout);

} // namespace core::llm::codex_tool_updates
