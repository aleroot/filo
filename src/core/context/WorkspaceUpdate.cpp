#include "WorkspaceUpdate.hpp"

#include <algorithm>

namespace core::context {

namespace {

/// True when a root of @p scope is @p path or contains it: set_primary drops
/// an additional root nested in the new primary, which is still reachable.
[[nodiscard]] bool covers(const WorkspaceScope& scope, const std::filesystem::path& path) {
    const auto contains = [&](const std::filesystem::path& root) {
        return !root.empty() && core::workspace::SessionWorkspace::is_subpath(root, path);
    };
    return contains(scope.primary) || std::ranges::any_of(scope.directories, contains);
}

/// The roots of @p from, primary first, that @p to does not cover.
[[nodiscard]] std::vector<std::filesystem::path> uncovered(const WorkspaceScope& from,
                                                           const WorkspaceScope& to) {
    std::vector<std::filesystem::path> missing;
    if (!from.primary.empty() && !covers(to, from.primary)) {
        missing.push_back(from.primary);
    }
    for (const auto& directory : from.directories) {
        if (!covers(to, directory)) {
            missing.push_back(directory);
        }
    }
    return missing;
}

void append_list(std::string& out, std::string_view heading,
                 const std::vector<std::filesystem::path>& paths) {
    if (paths.empty()) return;
    out += heading;
    out += '\n';
    for (const auto& path : paths) {
        out += "- " + path.string() + "\n";
    }
}

} // namespace

WorkspaceScope workspace_scope(const core::workspace::SessionWorkspace& workspace) {
    return WorkspaceScope{
        .primary = workspace.primary(),
        .directories = workspace.additional_directories(),
    };
}

std::string render_workspace_changes(const WorkspaceScope& previous,
                                    const WorkspaceScope& current) {
    const bool primary_changed = previous.primary != current.primary;
    // A new primary is named on its own line, not listed as an addition.
    auto added = uncovered(current, previous);
    std::erase(added, current.primary);
    const auto removed = uncovered(previous, current);

    std::string changes;
    if (primary_changed) {
        changes += "Primary workspace is now " + current.primary.string();
        if (!previous.primary.empty()) {
            changes += " (was " + previous.primary.string()
                + (covers(current, previous.primary) ? ", which stays in the workspace)" : ")");
        }
        changes += ". Relative paths resolve against it.\n";
    }
    append_list(changes, "Added to the workspace, usable by your tools from now on:", added);
    append_list(changes, "No longer in the workspace:", removed);
    return changes;
}

} // namespace core::context
