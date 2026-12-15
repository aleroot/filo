#pragma once

/**
 * @file
 * @brief Ranked search over tool declarations.
 *
 * The one ranking every tool discovery path shares: `select_tools` loading by
 * query, and a script's `tools.tool_search(...)`. Each tool is indexed by its
 * name (also split into words), its description, and the names and
 * descriptions of its parameters, then scored against the query with BM25,
 * as codex-rs ranks its deferred tools (core/src/tools/handlers/tool_search.rs).
 */

#include "../llm/Models.hpp"

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace core::tools {

/// How many matches a search returns when the caller names no limit (codex-rs
/// TOOL_SEARCH_DEFAULT_LIMIT).
inline constexpr std::size_t kDefaultToolSearchLimit = 8;

/// The tools of @p candidates that match @p query, best first: at most
/// @p limit, and none that shares no word with it. A tool named exactly
/// @p query comes first.
[[nodiscard]] std::vector<const core::llm::Tool*> search_tools(
    std::span<const core::llm::Tool> candidates, std::string_view query, std::size_t limit);

/// The `query` and `limit` of a search tool's JSON arguments (`select_tools`,
/// a script's `tool_search`). Missing or invalid fields keep their defaults.
struct ToolSearchRequest {
    std::string query;
    std::size_t limit = kDefaultToolSearchLimit;

    [[nodiscard]] static ToolSearchRequest parse(std::string_view arguments);
    [[nodiscard]] std::vector<const core::llm::Tool*> run(
        std::span<const core::llm::Tool> candidates) const {
        return search_tools(candidates, query, limit);
    }
};

} // namespace core::tools
