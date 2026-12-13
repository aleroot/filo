#pragma once

#include "Tool.hpp"
#include "../llm/Models.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace core::tools {

/// Codex's standalone web search, `web.run` (codex-rs ext/web-search), which
/// Responses Lite models on the ChatGPT backend were trained to call: search,
/// image and literature queries, and open, click, find and screenshot on the
/// pages a call returned, in one batch. Filo serves it as `web_run`; the
/// Codex wire declares it in the `web` namespace as `run`.
///
/// The definition Codex gives @p model: the long description for the models
/// it lists, else the compact one, with the literature guidance and the
/// `literature_search_query` command only when @p literature_search
/// (`experimental_supported_tools` names it).
[[nodiscard]] ToolDefinition web_run_definition(std::string_view model, bool literature_search);

/// The conversation tail Codex sends beside the commands (history.rs
/// recent_input): the previous user message, up to 1k tokens of assistant
/// text after it, and the latest user message, as a JSON array of Responses
/// message items. Empty when the conversation has no user message.
[[nodiscard]] std::string web_run_recent_input(const std::vector<core::llm::Message>& history);

/// Runs one `web_run` call: @p arguments is the model's SearchCommands
/// object, @p recent_input what web_run_recent_input returned. Returns the
/// service's text, or a Filo tool error.
[[nodiscard]] std::string execute_web_run(std::string_view arguments,
                                          const ToolInvocationContext& context,
                                          std::string recent_input,
                                          bool literature_search);

} // namespace core::tools
