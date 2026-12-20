#pragma once

#include "ManagedPermissionPolicy.hpp"

#include <string>
#include <utility>
#include <vector>

namespace core::permissions {

/**
 * @brief Claude Code's permission-rule dialect (`Bash(git commit:*)`,
 * `Read(//etc/...)`, `WebFetch(domain:*.example.com)`) applied to Filo tools.
 *
 * Deny rules win over ask rules. Unknown specifiers match conservatively.
 */
class ClaudePermissionRules final : public IManagedPermissionPolicy {
public:
    ClaudePermissionRules(std::vector<std::string> deny, std::vector<std::string> ask)
        : deny_(std::move(deny)), ask_(std::move(ask)) {}

    [[nodiscard]] ManagedPermissionResult evaluate(
        std::string_view tool_name,
        std::string_view tool_args_json,
        const std::vector<std::filesystem::path>& workspace_roots) const override;

    [[nodiscard]] const std::vector<std::string>& deny() const noexcept { return deny_; }
    [[nodiscard]] const std::vector<std::string>& ask() const noexcept { return ask_; }

private:
    std::vector<std::string> deny_;
    std::vector<std::string> ask_;
};

} // namespace core::permissions
