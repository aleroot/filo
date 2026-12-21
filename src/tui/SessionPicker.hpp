#pragma once

// Shared picker mechanics for two deliberately distinct resources:
// active in-process threads and persisted sessions.
//
// Owns picker state + pure event handling so MainApp stays a thin wiring layer.
// Rendering lives in PromptComponents; catalogue logic lives in ThreadCatalog.

#include "InlineLineEdit.hpp"
#include "core/session/SessionStore.hpp"
#include "core/session/ThreadCatalog.hpp"

#include <ftxui/component/event.hpp>

#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace tui {

enum class SessionPickerMode {
    Browse,
    Filter,
    Rename,
};

enum class SessionPickerResource {
    ActiveThreads,
    SavedSessions,
};

struct SessionPickerState {
    bool active = false;
    SessionPickerResource resource = SessionPickerResource::SavedSessions;
    SessionPickerMode mode = SessionPickerMode::Browse;
    int selected = 0;
    std::vector<core::session::SessionInfo> sessions = {};   ///< full catalogue
    std::vector<core::session::SessionInfo> filtered = {};   ///< after query
    std::string query = {};
    InlineLineEdit rename_editor = {};
    std::string status_message = {};
    std::string current_session_id = {};
    /// Sessions with a bookmark: listed first, under "Bookmarked".
    std::unordered_set<std::string> bookmarked = {};
};

enum class SessionPickerAction {
    None,
    Open,
    Delete,
    CloseThread,
    NewThread,
    RenameCommit,
    /// Bookmark the focused conversation, or remove its bookmark.
    ToggleBookmark,
    Close,
};

struct SessionPickerEventResult {
    bool handled = false;
    SessionPickerAction action = SessionPickerAction::None;
    /// Index into state.filtered for Open/Delete/CloseThread/RenameCommit/ToggleBookmark.
    std::optional<int> filtered_index = std::nullopt;
    std::string rename_name = {};
};

/// Populate the persisted-session browser.
void open_session_picker(SessionPickerState& state,
                         std::vector<core::session::SessionInfo> sessions,
                         std::string_view current_session_id,
                         std::unordered_set<std::string> bookmarked = {});

/// Populate the active-thread browser. Always opens; `N` can create another
/// thread even if the registry catalogue is unexpectedly empty.
void open_thread_picker(SessionPickerState& state,
                        std::vector<core::session::SessionInfo> threads,
                        std::string_view current_session_id,
                        std::unordered_set<std::string> bookmarked = {});

/// Records whether @p session_id is bookmarked and lists it accordingly,
/// keeping the cursor on the same session.
void set_session_picker_bookmark(SessionPickerState& state,
                                 std::string_view session_id,
                                 bool bookmarked);

/// Recompute filtered list and clamp selection after query / catalogue changes.
void refresh_session_picker_filter(SessionPickerState& state);

/// Handle a key event while the picker is active.
[[nodiscard]] SessionPickerEventResult handle_session_picker_event(
    SessionPickerState& state,
    const ftxui::Event& event);

/// Snapshot of the focused filtered entry, if any.
[[nodiscard]] std::optional<core::session::SessionInfo>
selected_session(const SessionPickerState& state);

} // namespace tui
