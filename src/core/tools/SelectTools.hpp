#pragma once

/**
 * @file
 * @brief Withheld tools and the `select_tools` tool that loads them.
 *
 * A tool whose loading is on demand (ToolLoading.hpp) is not declared to the
 * model with its full schema: `select_tools` names it, and loads it by exact
 * name or by a ranked search of what the model needs (ToolSearch.hpp). Once
 * loaded, the tool is declared from the next step on. Automatic tools are
 * withheld the same way, but only while declaring them all would take more
 * than automatic_tool_budget() of the context window. This keeps the schemas
 * of large tool sets out of every request until they are needed, on every
 * provider. Endpoints that declare tools in the conversation also keep their
 * prompt cache when a tool is loaded (see core/llm/ToolDeclarations.hpp).
 *
 * The selection lives in the conversation itself (the `select_tools` calls
 * and the tools their results report as loaded), so it survives a resume and
 * is forgotten with the history a compaction drops, when the model can
 * select again.
 */

#include "../llm/Models.hpp"

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace core::tools {

/// Tokens the automatic tools may take before they are withheld: a tenth of
/// @p context_window_tokens up to a fixed cap, or a fixed budget when the
/// window is unknown (0).
[[nodiscard]] std::size_t automatic_tool_budget(std::size_t context_window_tokens) noexcept;

/// The definition of `select_tools`, naming the @p loadable tools.
[[nodiscard]] ToolDefinition select_tools_definition(std::span<const core::llm::Tool> loadable);

/// The tool names the conversation loaded with `select_tools`.
[[nodiscard]] std::unordered_set<std::string> selected_tool_names(
    std::span<const core::llm::Message> conversation);

/// Shapes the tools @p request declares: the on-demand tools its conversation
/// has not loaded move to ChatRequest::withheld_tools, and so do the
/// automatic ones when together they exceed automatic_tool_budget() of
/// @p context_window_tokens. `select_tools` is added while any tool can be
/// withheld, loaded or not, naming them all. When @p can_select is false
/// every tool is declared, so a turn without `select_tools` loses nothing.
void offer_deferred_tools(core::llm::ChatRequest& request,
                          bool can_select,
                          std::size_t context_window_tokens);

/// Runs `select_tools` against the tools a request declared (@p offered) and
/// withheld (@p withheld): loads the requested names and the best matches of
/// the query, reports the tools already available and the unknown names. The
/// result lists what it loaded under `loaded`.
[[nodiscard]] std::string execute_select_tools(std::string_view arguments,
                                               std::span<const core::llm::Tool> offered,
                                               std::span<const core::llm::Tool> withheld);

} // namespace core::tools
