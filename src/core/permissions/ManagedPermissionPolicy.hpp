#pragma once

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

/**
 * @brief Tool-call rules an account or organization manages for a provider.
 *
 * The agent depends only on this contract. Each provider that delivers managed
 * rules brings its own rule dialect and implements it; the agent never learns
 * which provider the rules came from. A policy can only deny or ask: it never
 * widens what local permissions allow.
 */
class IManagedPermissionPolicy {
public:
    virtual ~IManagedPermissionPolicy() = default;

    [[nodiscard]] virtual ManagedPermissionResult evaluate(
        std::string_view tool_name,
        std::string_view tool_args_json,
        const std::vector<std::filesystem::path>& workspace_roots) const = 0;
};

/// Evaluates @p policy, or answers None when no provider manages rules.
[[nodiscard]] inline ManagedPermissionResult evaluate_managed_permission(
    const IManagedPermissionPolicy* policy,
    std::string_view tool_name,
    std::string_view tool_args_json,
    const std::vector<std::filesystem::path>& workspace_roots = {}) {
    return policy ? policy->evaluate(tool_name, tool_args_json, workspace_roots)
                  : ManagedPermissionResult{};
}

} // namespace core::permissions
