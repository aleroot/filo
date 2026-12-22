#include "ToolPermissions.hpp"

#include "../config/ConfigManager.hpp"
#include "../tools/ToolManager.hpp"
#include "../tools/ToolNames.hpp"
#include "../tools/read/ReadTypes.hpp"

#include <algorithm>
#include <string>
#include <utility>

namespace core::agent {

namespace {

using core::permissions::ManagedPermissionDecision;

/// `read` advertises openWorldHint because it can fetch HTTP(S). Local files
/// and result:// snapshots stay plain reads, approved as they always were.
[[nodiscard]] bool reads_network(std::string_view arguments) {
    const auto options = core::tools::read::parse_options(arguments);
    return options.has_value()
        && std::ranges::any_of(options->paths, [](const std::string& path) {
               return path.starts_with("http://") || path.starts_with("https://");
           });
}

} // namespace

ToolPermissions::ToolPermissions(const core::tools::ToolManager& tools, TurnWake turn_wake)
    : tools_(tools), turn_wake_(std::move(turn_wake)) {}

void ToolPermissions::set_profile(PermissionProfile profile) {
    std::lock_guard lock(mutex_);
    profile_ = profile;
}

void ToolPermissions::set_gate(Gate gate) {
    std::lock_guard lock(mutex_);
    gate_ = std::move(gate);
}

bool ToolPermissions::check(std::string_view tool,
                            std::string_view arguments,
                            const core::context::SessionContext& context,
                            const core::permissions::ManagedPermissionResult* evaluated) {
    PermissionProfile profile;
    Gate gate;
    {
        std::lock_guard lock(mutex_);
        profile = profile_;
        gate = gate_;
    }

    const auto remote = core::config::ConfigManager::get_instance().get_remote_config();
    const auto managed = evaluated
        ? *evaluated
        : core::permissions::evaluate_managed_permission(
              remote->permission_policy.get(), tool, arguments,
              context.workspace_view().ordered_roots());
    if (managed.decision == ManagedPermissionDecision::Deny) return false;
    if (remote->force_read_only && needs_permission(tool, PermissionProfile::Restricted, arguments)) {
        return false;
    }
    if (managed.decision != ManagedPermissionDecision::Ask
        && !requires_approval(tool, arguments, profile)) {
        return true;
    }
    // An account ask is not an approval. With no gate to ask (a headless
    // run), it fails closed rather than silently granting it.
    if (!gate) return managed.decision != ManagedPermissionDecision::Ask;
    return ask(gate, tool, arguments);
}

bool ToolPermissions::requires_approval(std::string_view tool,
                                        std::string_view arguments,
                                        PermissionProfile profile) const {
    if (needs_permission(tool, profile, arguments)) return true;
    if (profile == PermissionProfile::Autonomous) return false;
    // Standard deliberately lets file edits through.
    if (profile == PermissionProfile::Standard
        && core::tools::names::is_file_modification_tool(tool)) {
        return false;
    }
    const auto definition = tools_.get_tool_definition(std::string(tool));
    if (!definition) return false;
    const auto& hints = definition->annotations;
    if (hints.destructive_hint) return true;
    if (!hints.open_world_hint) return false;
    return !core::tools::names::is_read_tool(tool) || reads_network(arguments);
}

bool ToolPermissions::ask(const Gate& gate, std::string_view tool, std::string_view arguments) {
    // Waiting on the user sets the turn's wake hold aside (core::power::Waiting).
    const core::power::WorkingFor working(turn_wake_ ? turn_wake_() : std::weak_ptr<core::power::WakeHold>{});
    // Parallel read-only workers may ask at once; a prompt queued behind
    // another waits for that one's answer.
    std::unique_lock prompt(prompt_mutex_, std::try_to_lock);
    if (!prompt.owns_lock()) {
        const core::power::Waiting queued;
        prompt.lock();
    }
    return gate(tool, arguments);
}

} // namespace core::agent
