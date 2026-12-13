#pragma once

#include "FileSystemPicker.hpp"
#include "PromptComponents.hpp"
#include "core/workspace/SessionWorkspace.hpp"
#include "core/utils/PathUtils.hpp"

#include <algorithm>

namespace tui {

inline FileSystemPickerRequest workspace_folder_picker(
    const core::workspace::SessionWorkspace& workspace, std::string_view action = {}) {
    FileSystemPickerRequest request{
        .title = "WORKSPACE FOLDERS",
        .hint = "Space on a folder: add it, make it primary or remove it.",
        .start_directory = workspace.primary(),
        .show_context_files = false,
        .excluded_directory = workspace.primary(),
        .opens_actions = action.empty(),
    };
    if (action == "change") {
        request.title = "CHANGE WORKING DIRECTORY";
        request.hint = "The folder you choose becomes the primary working directory.";
    } else if (action == "add") {
        request.title = "ADD WORKSPACE FOLDER";
        request.hint = "The folder you choose gains session read/write access.";
    }
    request.quick_roots.push_back({.label = "Primary", .path = workspace.primary()});
    for (const auto& root : workspace.additional_directories()) {
        request.quick_roots.push_back({
            .label = "Added · " + root.filename().string(),
            .path = root,
            .selectable = action != "add",
            // Only the action menu can do something with a deleted folder: remove it.
            .keep_when_missing = action.empty(),
        });
    }
    if (const auto home = core::utils::path::home_directory(); !home.empty()) {
        request.quick_roots.push_back({.label = "Home", .path = home});
    }
    return request;
}

inline std::vector<OptionPickerRow> workspace_folder_actions(
    const core::workspace::SessionWorkspace& workspace,
    const std::filesystem::path& folder) {
    std::vector<OptionPickerRow> actions;
    const auto path = workspace.resolve_path(folder);
    std::error_code ec;
    const bool exists = std::filesystem::is_directory(path, ec) && !ec;
    if (exists && !workspace.allows_read(path)) {
        actions.push_back({"add", "Add folder", "Grant this session read/write access."});
    }
    if (exists && path != workspace.primary()) {
        actions.push_back({"change", "Change primary folder", "Use this as the working directory."});
    }
    if (std::ranges::contains(workspace.additional_directories(), path)) {
        actions.push_back({"remove", "Remove from workspace",
                           exists ? "Keep all files on disk." : "The folder no longer exists."});
    }
    return actions;
}

/// One row per added folder, for removing a grant without browsing to it.
/// The value is the folder's path; folders deleted from disk stay listed.
inline std::vector<OptionPickerRow> workspace_removal_options(
    const core::workspace::SessionWorkspace& workspace) {
    std::vector<OptionPickerRow> options;
    for (const auto& root : workspace.additional_directories()) {
        std::error_code ec;
        const bool exists = std::filesystem::is_directory(root, ec) && !ec;
        options.push_back({
            root.string(),
            core::utils::path::abbreviate_user_path(root),
            exists ? "Keep all files on disk." : "The folder no longer exists.",
        });
    }
    return options;
}

} // namespace tui
