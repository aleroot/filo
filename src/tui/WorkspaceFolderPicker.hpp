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
        .hint = "Add a folder, change the primary or remove an added folder.",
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
            .label = "Added · " + root.filename().string(), .path = root, .selectable = action != "add"});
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
    if (!workspace.allows_read(path)) {
        actions.push_back({"add", "Add folder", "Grant this session read/write access."});
    }
    if (path != workspace.primary()) {
        actions.push_back({"change", "Change primary folder", "Use this as the working directory."});
    }
    if (std::ranges::contains(workspace.additional_directories(), path)) {
        actions.push_back({"remove", "Remove from workspace", "Keep all files on disk."});
    }
    return actions;
}

} // namespace tui
