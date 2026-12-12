#pragma once

// ForkActions — which `fork` calls change things outside Filo's own state.
//
// The permission gate, the call planner and the change tracker each decide
// differently, but about the same two actions; reading them in one place
// keeps the three in step.

#include "ToolNames.hpp"
#include "../utils/JsonUtils.hpp"

#include <string_view>

namespace core::tools {

/// A `fork` call that starts a fork: a thread that works on its own.
/// The action is read exactly as sent, as ForkTool reads it.
[[nodiscard]] inline bool starts_fork(std::string_view tool_name, std::string_view args) {
    return tool_name == names::kFork && core::utils::json::string_field(args, "action") == "start";
}

/// A `fork` call that lands forks: writes their work into a checkout and
/// deletes their branches.
[[nodiscard]] inline bool lands_fork(std::string_view tool_name, std::string_view args) {
    return tool_name == names::kFork && core::utils::json::string_field(args, "action") == "land";
}

} // namespace core::tools
