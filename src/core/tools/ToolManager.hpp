#pragma once

#include "Tool.hpp"
#include "LandrunToolPolicy.hpp"
#include "ToolPolicy.hpp"
#include "ToolSchema.hpp"
#include "ToolNames.hpp"
#include "../context/SessionContext.hpp"
#include "../landrun/LandrunSettings.hpp"
#include "../policy/PolicySnapshot.hpp"
#include <algorithm>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <string>
#include <string_view>
#include <vector>
#include <stdexcept>
#include <optional>
#include <expected>
#include "../utils/JsonUtils.hpp"
#include "../llm/Models.hpp"

namespace core::changes { class WorkspaceMutationGate; class MutationObservations; }
namespace core::tools::shell { class ShellSessions; }

namespace core::tools {

/// How a registered tool is disclosed to the model.
struct ToolRegistration {
    /// How the tool's declaration reaches the model (ToolLoading.hpp).
    ToolLoading loading = ToolLoading::loaded;
    /// Offered to the model and callable. A disabled tool keeps its name but
    /// is hidden from requests and refuses calls (/settings → Tools).
    bool enabled = true;
};

class ToolManager {
public:
    // Omitted services are owned per instance; callers may explicitly share them.
    explicit ToolManager(std::shared_ptr<core::changes::WorkspaceMutationGate> mutations = {},
                         std::shared_ptr<shell::ShellSessions> shells = {},
                         std::shared_ptr<core::changes::MutationObservations> observations = {});

    [[nodiscard]] const std::shared_ptr<core::changes::WorkspaceMutationGate>& mutation_gate() const noexcept {
        return mutations_;
    }

    [[nodiscard]] const std::shared_ptr<shell::ShellSessions>& shell_sessions() const noexcept { return shells_; }
    [[nodiscard]] const std::shared_ptr<core::changes::MutationObservations>& mutation_observations() const noexcept {
        return observations_;
    }

    static ToolManager& get_instance() {
        static ToolManager instance;
        return instance;
    }

    /**
     * The policy every tool that reaches the network must obey.
     *
     * It is the policy the process runs under, installed once at startup.
     * A tool call that names a different policy is refused: one process has
     * one policy, and two of them cannot be combined safely.
     */
    [[nodiscard]] std::shared_ptr<const core::policy::PolicySnapshot> policy_snapshot() const {
        return core::policy::active_policy();
    }

    [[nodiscard]] bool policy_enabled() const {
        return static_cast<bool>(policy_snapshot());
    }

    // Thread-safe: called from both the main (TUI) thread and the daemon thread
    // at startup. Overwrites silently if a tool with the same name already exists.
    void register_tool(std::shared_ptr<Tool> tool, ToolRegistration registration = {}) {
        auto def = tool->get_definition();
        std::lock_guard lock(mutex_);
        tools_[def.name] = {std::move(tool), std::move(def.title), registration.loading,
                            registration.enabled};
    }

    // Thread-safe remove: useful for replacing dynamic tool sets (e.g. MCP).
    [[nodiscard]] bool unregister_tool(const std::string& name) {
        std::lock_guard lock(mutex_);
        return tools_.erase(name) > 0;
    }

    // Thread-safe: how @p names reach the model from the next request on.
    void set_loading(const std::vector<std::string>& names, ToolLoading loading) {
        std::lock_guard lock(mutex_);
        for (const auto& name : names) {
            if (const auto it = tools_.find(name); it != tools_.end()) it->second.loading = loading;
        }
    }

    // Thread-safe: a disabled tool keeps its name but is offered to no one
    // and refuses every call (/settings → Tools, per MCP tool).
    void set_enabled(const std::vector<std::string>& names, bool enabled) {
        std::lock_guard lock(mutex_);
        for (const auto& name : names) {
            if (const auto it = tools_.find(name); it != tools_.end()) it->second.enabled = enabled;
        }
    }

    // Thread-safe batch remove for efficiency when pruning many tools at once.
    void unregister_tools(const std::vector<std::string>& names) {
        std::lock_guard lock(mutex_);
        for (const auto& name : names) {
            tools_.erase(name);
        }
    }

    // Thread-safe read: called from any HTTP handler thread or the TUI agent thread.
    std::vector<core::llm::Tool> get_all_tools(
        core::context::SessionTransport transport = core::context::SessionTransport::unspecified) const {
        std::lock_guard lock(mutex_);
        std::vector<core::llm::Tool> tools;
        tools.reserve(tools_.size());
        for (const auto& [name, registered] : tools_) {
            if (!registered.enabled) continue;
            core::llm::Tool entry;
            entry.type = "function";
            entry.function = definition_of(registered);
            if (!tool_allows_transport(entry.function, transport)) continue;
            if (!landrun_allows_tool(
                    core::landrun::LandrunSettings::instance().mode(),
                    entry.function.name)) {
                continue;
            }
            tools.push_back(entry);
        }
        std::ranges::sort(tools, [](const core::llm::Tool& a, const core::llm::Tool& b) {
            return a.function.name < b.function.name;
        });
        return tools;
    }

    // Thread-safe: locks only for the map lookup, then releases before executing
    // the tool (execution can be slow — shell commands, file I/O — and must not
    // hold the mutex while it runs).
    std::string execute_tool(const std::string& name, std::string_view json_args,
                             const core::context::SessionContext& context);
    std::string execute_tool(const std::string& name, std::string_view json_args,
                             const ToolInvocationContext& invocation);

    [[nodiscard]] std::expected<std::string, std::string>
    normalize_tool_arguments(const std::string& name,
                             std::string_view json_args) const {
        ToolDefinition definition;
        {
            std::lock_guard lock(mutex_);
            const auto* registered = find_tool_unlocked(name);
            if (!registered) {
                return std::unexpected("tool not found");
            }
            definition = registered->tool->get_definition();
        }
        return schema::normalize_arguments(definition, json_args);
    }

    [[nodiscard]] bool has_tool(const std::string& name) const {
        std::lock_guard lock(mutex_);
        return static_cast<bool>(find_tool_unlocked(name));
    }

    // The definition a name is registered under, enabled or not. Ownership
    // checks (an MCP server reclaiming its tool on reconnect) must see a
    // disabled tool, which get_tool_definition deliberately hides.
    [[nodiscard]] std::optional<ToolDefinition> registered_definition(std::string_view name) const {
        std::lock_guard lock(mutex_);
        const auto* registered = find_tool_unlocked(name);
        if (!registered) return std::nullopt;
        return definition_of(*registered);
    }

    [[nodiscard]] std::optional<ToolDefinition>
    get_tool_definition(const std::string& name,
        core::context::SessionTransport transport = core::context::SessionTransport::unspecified) const {
        std::lock_guard lock(mutex_);
        const auto* registered = find_tool_unlocked(name);
        if (!registered || !registered->enabled) return std::nullopt;
        auto definition = definition_of(*registered);
        if (!tool_allows_transport(definition, transport)) return std::nullopt;
        return definition;
    }

    [[nodiscard]] std::optional<std::string>
    get_tool_title(const std::string& name) const {
        std::lock_guard lock(mutex_);
        const auto* registered = find_tool_unlocked(name);
        if (!registered) {
            const auto agent_title = names::agent_tool_title(name);
            if (agent_title.empty()) return std::nullopt;
            return std::string(agent_title);
        }
        if (registered->title.empty()) return std::nullopt;
        return registered->title;
    }

    void clear_session_state(std::string_view session_id) {
        std::vector<std::shared_ptr<Tool>> tools;
        {
            std::lock_guard lock(mutex_);
            tools.reserve(tools_.size());
            for (const auto& [_, registered] : tools_) {
                tools.push_back(registered.tool);
            }
        }
        for (const auto& tool : tools) {
            tool->clear_session_state(session_id);
        }
    }

    void move_session_state(std::string_view from, std::string_view to) {
        std::vector<std::shared_ptr<Tool>> tools;
        {
            std::lock_guard lock(mutex_);
            tools.reserve(tools_.size());
            for (const auto& [_, registered] : tools_) {
                tools.push_back(registered.tool);
            }
        }
        for (const auto& tool : tools) {
            tool->move_session_state(from, to);
        }
    }

private:
    struct RegisteredTool {
        std::shared_ptr<Tool> tool;
        std::string title;
        ToolLoading loading = ToolLoading::loaded;
        bool enabled = true;
    };

    [[nodiscard]] static ToolDefinition definition_of(const RegisteredTool& registered) {
        auto definition = registered.tool->get_definition();
        definition.loading = registered.loading;
        return definition;
    }

    [[nodiscard]] const RegisteredTool* find_tool_unlocked(std::string_view name) const {
        const std::string key{name};
        if (auto it = tools_.find(key); it != tools_.end()) return &it->second;
        const auto canonical = policy::canonical_tool_name(name);
        if (canonical == key) return {};
        if (auto it = tools_.find(canonical); it != tools_.end()) return &it->second;
        return {};
    }

    std::shared_ptr<core::changes::WorkspaceMutationGate> mutations_;
    std::shared_ptr<shell::ShellSessions> shells_;
    std::shared_ptr<core::changes::MutationObservations> observations_;
    mutable std::mutex mutex_;
    std::unordered_map<std::string, RegisteredTool> tools_;
};

} // namespace core::tools
