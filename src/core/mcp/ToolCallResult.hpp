#pragma once

#include "../tools/read/ImageFile.hpp"

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace core::mcp {

struct ToolCallResultClassification {
    bool is_error = false;
    bool is_structured_object = false;
};

[[nodiscard]] ToolCallResultClassification classify_tool_call_payload(std::string_view payload);

/// The images a `read` result describes, with their bytes. Empty for every
/// other tool: a payload must not name a file for Filo to open. When a file
/// changed since the read, @p payload is replaced by an error, so call this
/// before the payload is classified.
[[nodiscard]] std::vector<core::tools::read::DescribedImage> load_result_images(
    std::string_view tool_name, std::string& payload);

/// Writes @p images as MCP image blocks next to the payload.
[[nodiscard]] std::string build_call_tool_result_from_payload(
    std::string_view payload,
    ToolCallResultClassification classification,
    std::string_view related_task_id = {},
    std::span<const core::tools::read::DescribedImage> images = {});

} // namespace core::mcp
