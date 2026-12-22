#pragma once

/**
 * @file ToolPermissions.hpp
 * @brief Whether a tool call may run without asking, and asking when not.
 *
 * Three sources decide: the session's permission profile, the account's
 * managed policy (which can deny, ask, or force read-only), and the tool's
 * own annotations (destructive or open-world tools ask). A call that needs
 * approval goes to the gate the host installed — the TUI's prompt — one
 * prompt at a time.
 */

#include "PermissionGate.hpp"
#include "../context/SessionContext.hpp"
#include "../permissions/ManagedPermissionPolicy.hpp"
#include "../power/WakeHold.hpp"

#include <functional>
#include <memory>
#include <mutex>
#include <string_view>

namespace core::tools {
class ToolManager;
}

namespace core::agent {

class ToolPermissions {
public:
    /// Asks the user about one call; true approves it.
    using Gate = std::function<bool(std::string_view tool, std::string_view arguments)>;
    /// The running turn's wake hold, which a prompt sets aside while it waits.
    using TurnWake = std::function<std::weak_ptr<core::power::WakeHold>()>;

    ToolPermissions(const core::tools::ToolManager& tools, TurnWake turn_wake);

    void set_profile(PermissionProfile profile);
    /// No gate (a headless run) approves what the profile and the tool allow
    /// and refuses what the account asks about.
    void set_gate(Gate gate);

    /// True when @p tool may run with @p arguments in @p context, asking the
    /// gate when it must. @p evaluated is the managed policy's verdict when
    /// the caller already has it.
    [[nodiscard]] bool check(std::string_view tool,
                             std::string_view arguments,
                             const core::context::SessionContext& context,
                             const core::permissions::ManagedPermissionResult* evaluated = nullptr);

private:
    /// The profile and the tool's annotations ask for approval.
    [[nodiscard]] bool requires_approval(std::string_view tool,
                                         std::string_view arguments,
                                         PermissionProfile profile) const;
    [[nodiscard]] bool ask(const Gate& gate, std::string_view tool, std::string_view arguments);

    const core::tools::ToolManager& tools_;
    const TurnWake turn_wake_;
    mutable std::mutex mutex_;
    PermissionProfile profile_ = PermissionProfile::Interactive;
    Gate gate_;
    /// Held while a prompt is open: the gate shows one at a time.
    std::mutex prompt_mutex_;
};

} // namespace core::agent
