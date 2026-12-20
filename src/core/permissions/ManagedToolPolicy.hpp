#pragma once

#include "core/config/ConfigManager.hpp"

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace core::permissions {

enum class ManagedPermissionDecision { None, Ask, Deny };

struct ManagedPermissionResult {
    ManagedPermissionDecision decision = ManagedPermissionDecision::None;
    std::string rule;
};

/** Applies account-managed Claude/Filo permission rules to a Filo tool call. */
[[nodiscard]] ManagedPermissionResult evaluate_managed_permission(
    const core::config::RemoteConfiguration& policy,
    std::string_view tool_name,
    std::string_view tool_args_json,
    const std::vector<std::filesystem::path>& workspace_roots = {});

} // namespace core::permissions
