#pragma once

#include "../llm/Models.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace core::tools {

/// Member of a tool result envelope that carries inline media, as MCP
/// content blocks (`{type: "image" | "audio", data, mimeType}`). A tool
/// returns pictures or recordings there; the agent attaches them to the
/// result message, and an exec script reads them as `result.content`.
inline constexpr std::string_view kResultMediaField = "content";

/// Whether @p block_type names a media block the field may carry.
[[nodiscard]] constexpr bool is_result_media_block(std::string_view block_type) noexcept {
    return block_type == "image" || block_type == "audio";
}

/// The media blocks @p result carries, as parts for the result message:
/// images as image parts, recordings as audio parts, each with its bytes
/// inline (`data:` URLs, never a local file). The blocks are removed from
/// @p result, so the history's text does not repeat them. Whether a model
/// may see a part, and how much fits a request, is decided when it is sent.
[[nodiscard]] std::vector<core::llm::ContentPart> take_result_media(std::string& result,
                                                                    std::string_view tool_name);

} // namespace core::tools
