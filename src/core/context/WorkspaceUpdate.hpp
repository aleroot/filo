#pragma once

#include "../workspace/SessionWorkspace.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace core::context {

/// The part of a session workspace the model is told about: the primary root
/// and the additional directories, as the system prompt's `[Workspace]`
/// section lists them. Attached files are left out on purpose: the message
/// that carried one already names it.
struct WorkspaceScope {
    std::filesystem::path primary;
    std::vector<std::filesystem::path> directories;

    friend bool operator==(const WorkspaceScope&, const WorkspaceScope&) = default;
};

[[nodiscard]] WorkspaceScope workspace_scope(const core::workspace::SessionWorkspace& workspace);

/// The lines that tell the model how the workspace went from @p previous to
/// @p current, each ending in a newline. Empty when nothing the model is told
/// about changed (a reordering, or an attached file).
[[nodiscard]] std::string render_workspace_changes(const WorkspaceScope& previous,
                                                   const WorkspaceScope& current);

} // namespace core::context
