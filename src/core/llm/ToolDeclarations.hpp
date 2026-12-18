#pragma once

/**
 * @file
 * @brief Provider-neutral record of the tools a conversation declares.
 *
 * A request's top-level tool list is part of every provider's cached prompt
 * prefix: changing it mid-conversation (an MCP server reconnecting, a deferred
 * tool being loaded, a mode that withholds write tools) makes the provider
 * process the whole conversation again. Some endpoints accept tool changes as
 * messages instead (Kimi `system` messages carrying `tools` / `unload_tools`),
 * which leaves the prefix intact.
 *
 * The conversation records each change on the message after which it took
 * effect (Message::tool_declarations). A request for an endpoint that accepts
 * such messages sends the record's baseline as its tools and replays the
 * changes in place; any other request drops the record and sends the current
 * tools, exactly as before.
 */

#include "Models.hpp"

#include <optional>
#include <span>
#include <string>
#include <vector>

#include <simdjson.h>

namespace core::llm {

/// Whether two tools are the same declaration: type, name, description and
/// canonical input schema.
[[nodiscard]] bool same_tool_declaration(const Tool& a, const Tool& b);

/// The tool named @p name in @p tools, or nullptr.
[[nodiscard]] const Tool* find_tool(std::span<const Tool> tools, std::string_view name);

/// Index of the latest of @p messages that starts a record, or nullopt.
[[nodiscard]] std::optional<std::size_t> latest_tool_baseline(std::span<const Message> messages);

/// The tools @p messages declare from their latest baseline on, or nullopt
/// when they hold no baseline or a change an endpoint would refuse (unloading
/// a tool not declared, declaring one still declared).
[[nodiscard]] std::optional<std::vector<Tool>> declared_tools(
    std::span<const Message> messages);

/// Records on the last of @p messages how @p current differs from the tools
/// the earlier messages declared, replacing what that message recorded. With
/// no usable record a new baseline starts there and older records are
/// dropped. The same call on two copies of a history gives the same record.
/// Returns whether any message changed.
bool record_tool_declarations(std::span<Message> messages,
                              const std::vector<Tool>& current);

/// Drops every recorded declaration from @p messages.
void clear_tool_declarations(std::span<Message> messages);

/// Shapes @p request for its endpoint. When the endpoint declares tools in
/// messages and the record reproduces `request.tools` exactly, the top-level
/// tools become the record's baseline and the changes stay in place.
/// Otherwise the record is dropped and `request.tools` is sent unchanged.
/// Sets `request.tool_declarations_replayed` to the outcome and returns it.
bool apply_tool_declarations(ChatRequest& request, bool declares_in_messages);

/// Session persistence: appends `change` as a JSON object to @p out.
void append_tool_declarations_json(std::string& out, const ToolDeclarationChange& change);

/// Session persistence: the inverse of append_tool_declarations_json.
[[nodiscard]] ToolDeclarationChange parse_tool_declarations_json(simdjson::dom::object object);

} // namespace core::llm
