#pragma once

#include "SteeringLoader.hpp"
#include "../memory/MemoryPolicy.hpp"
#include "../workspace/SessionWorkspace.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace core::workspace {
class PathVisibility;
}

namespace core::context {

enum class SessionTransport {
    unspecified,
    cli,
    mcp_stdio,
    mcp_http,
    mcp_client,
    acp,
};

struct SessionContext {
    SessionContext(std::string session_id,
                   core::workspace::SessionWorkspace workspace,
                   SessionTransport transport = SessionTransport::unspecified,
                   std::shared_ptr<const core::workspace::PathVisibility> path_visibility = {})
        : session_id(std::move(session_id))
        , workspace(std::move(workspace))
        , transport(transport)
        , path_visibility(std::move(path_visibility)) {}

    std::string session_id;
    // The top-level session a delegated context works for; empty for a
    // top-level session. Session-scoped tool state that a conversation shares
    // with its workers (the Python namespace) is keyed by root_session().
    std::string root_session_id;
    core::workspace::SessionWorkspace workspace;
    SessionTransport transport;
    std::shared_ptr<const core::workspace::PathVisibility> path_visibility;
    core::memory::MemoryThreadPolicy memory_policy;
    SteeringPolicy steering_policy;
    /// False for a fresh-context (isolated) subagent: its prompt carries no
    /// project steering or skill catalog. Steering *policy* is unaffected, so
    /// nothing becomes unreadable.
    bool include_project_context = true;
    /// False for single-purpose turns handed their exact input (the review
    /// engine): no repository snapshot (git status + file tree) is added to
    /// the conversation before each turn.
    bool include_project_facts = true;
    /// Replaces the framing's opening instructions (Filo's or the model's
    /// own doctrine) for single-purpose agents whose whole job is described
    /// here, such as the review engine's reviewer. Empty keeps the framing's.
    std::string runtime_instructions;
    /// Subagent nesting level: 0 for a top-level session, +1 per delegation.
    int delegation_depth = 0;
    /// The provider and model of the top-level conversation a delegated
    /// context works for; empty for a top-level session. A review that a
    /// code-review worker runs avoids, and falls back to, the model that
    /// launched the work, not the worker's own.
    std::string conversation_provider;
    std::string conversation_model;

    /// Records the conversation that launched this delegated context, unless
    /// an outer delegation already did: nested workers keep the top-level
    /// one. A conversation without both a provider and a model is ignored.
    void launched_from(std::string_view provider, std::string_view model) {
        if (!conversation_provider.empty() || provider.empty() || model.empty()) return;
        conversation_provider = provider;
        conversation_model = model;
    }
    /// Empty means session_id.
    std::string shell_session_id;
    /// Only commands the command policy allows without asking may run.
    bool read_only_shell = false;

    [[nodiscard]] std::string_view shell_session() const noexcept {
        return shell_session_id.empty() ? std::string_view(session_id)
                                        : std::string_view(shell_session_id);
    }

    [[nodiscard]] std::string_view root_session() const noexcept {
        return root_session_id.empty() ? std::string_view(session_id)
                                       : std::string_view(root_session_id);
    }
    [[nodiscard]] const core::workspace::SessionWorkspace& workspace_view() const noexcept;
    [[nodiscard]] const core::workspace::WorkspaceSnapshot& effective_workspace() const noexcept;
    [[nodiscard]] std::filesystem::path resolve_path(
        const std::filesystem::path& target_path) const;
    [[nodiscard]] bool allows_read(const std::filesystem::path& target_path) const;
    [[nodiscard]] bool allows_write(const std::filesystem::path& target_path) const;

    // Extends the workspace and invalidates visibility derived from its roots.
    std::size_t extend_workspace(
        const std::vector<std::filesystem::path>& paths);

    bool remove_workspace_directory(const std::filesystem::path& directory);

    // Replaces the primary workspace root and invalidates visibility derived
    // from it. Returns false when the candidate directory is invalid or
    // already the current primary; see SessionWorkspace::set_primary.
    bool set_workspace_primary(const std::filesystem::path& new_primary);
};

[[nodiscard]] SessionContext make_session_context(
    core::workspace::WorkspaceSnapshot snapshot,
    SessionTransport transport = SessionTransport::unspecified,
    std::string session_id = {});

inline constexpr char kWorkerShellSeparator = '/';

[[nodiscard]] inline std::string worker_shell_session_id(std::string_view parent_shell,
                                                         std::string_view worker_id) {
    std::string id(parent_shell);
    id += kWorkerShellSeparator;
    id += worker_id;
    return id;
}

/// True for the session's own shell and for its workers' shells.
[[nodiscard]] inline bool shell_belongs_to_session(std::string_view shell_id,
                                                   std::string_view session_id) noexcept {
    return shell_id == session_id
        || (!session_id.empty() && shell_id.size() > session_id.size()
            && shell_id.starts_with(session_id)
            && shell_id[session_id.size()] == kWorkerShellSeparator);
}

} // namespace core::context
