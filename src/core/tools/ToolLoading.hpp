#pragma once

/**
 * @file
 * @brief How a tool's declaration reaches the model.
 *
 * A tool is either declared in every request (`loaded`), or withheld until
 * the conversation loads it with `select_tools` (`on_demand`, SelectTools.hpp).
 * `automatic` tools are withheld only while declaring them all would take more
 * than their share of the context window, which keeps a few small MCP servers
 * loaded and a large tool set out of every request.
 */

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace core::tools {

enum class ToolLoading : std::uint8_t {
    automatic,
    loaded,
    on_demand,
};

/// The spelling settings and configuration files use.
[[nodiscard]] constexpr std::string_view tool_loading_name(ToolLoading loading) noexcept {
    switch (loading) {
        case ToolLoading::automatic: return "auto";
        case ToolLoading::loaded: return "loaded";
        case ToolLoading::on_demand: return "on_demand";
    }
    return "auto";
}

inline constexpr std::array kToolLoadings{
    ToolLoading::automatic, ToolLoading::loaded, ToolLoading::on_demand};

[[nodiscard]] constexpr std::optional<ToolLoading> parse_tool_loading(std::string_view name) noexcept {
    for (const auto loading : kToolLoadings) {
        if (tool_loading_name(loading) == name) return loading;
    }
    return std::nullopt;
}

} // namespace core::tools
