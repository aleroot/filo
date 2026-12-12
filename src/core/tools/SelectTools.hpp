#pragma once

/**
 * @file
 * @brief Deferred tools and the `select_tools` tool that loads them.
 *
 * A tool registered as deferred (an MCP server configured `"deferred": true`)
 * is not offered to the model with its full schema. Its name and a one-line
 * summary are listed in the description of `select_tools`; once the model
 * selects it, the tool is offered from the next step on. This keeps the
 * schemas of large tool sets out of every request until they are needed, on
 * every provider. Endpoints that declare tools in the conversation also keep
 * their prompt cache when a tool is loaded (see core/llm/ToolDeclarations.hpp).
 *
 * The selection lives in the conversation itself (the `select_tools` calls),
 * so it survives a resume and is forgotten with the history a compaction
 * drops, when the model can select again.
 */

#include "../llm/Models.hpp"

#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace core::tools {

/// The definition of `select_tools`, listing @p deferred.
[[nodiscard]] ToolDefinition select_tools_definition(std::span<const core::llm::Tool> deferred);

/// The tool names the conversation selected with `select_tools`.
[[nodiscard]] std::unordered_set<std::string> selected_tool_names(
    std::span<const core::llm::Message> conversation);

/// Shapes the tools a request offers: a deferred tool stays in @p tools only
/// once @p conversation selected it, and `select_tools` is added while any
/// deferred tool is available. When @p can_select is false every deferred
/// tool is offered directly, so a turn without `select_tools` loses nothing.
void offer_deferred_tools(std::vector<core::llm::Tool>& tools,
                          std::span<const core::llm::Message> conversation,
                          bool can_select);

/// Runs `select_tools`: reports which of the requested names were loaded,
/// were already available, or are unknown among @p available.
[[nodiscard]] std::string execute_select_tools(std::string_view arguments,
                                               std::span<const core::llm::Tool> available);

} // namespace core::tools
