#pragma once

// The prompts picker (/prompts, Ctrl+T): the prompt history as a tree of
// threads. Each thread is listed by its first prompt; its disclosure arrow
// shows the follow-ups and the threads forked from it.
//
// Owns the picker's state, pure key handling and rendering, like the notes
// panel: MainApp loads the history into it, routes keys to
// handle_prompts_picker_event and performs the action it returns (use, copy,
// delete), so everything that touches the store or the clipboard stays there.

#include "core/history/PromptHistoryStore.hpp"
#include "core/history/PromptTree.hpp"

#include <ftxui/component/event.hpp>
#include <ftxui/dom/elements.hpp>

#include <chrono>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace tui {

/// The history the picker was opened on, arranged for its filters. Shared so
/// a frame snapshot copies a pointer, not the history.
struct PromptsCatalog {
    std::vector<core::history::PromptHistoryEntry> records;  ///< Oldest first.
    core::history::PromptForest forest;
};

/// One line of the list: a prompt, or the heading before the threads of
/// other workspaces (node == nullptr).
struct PromptsPickerRow {
    const core::history::PromptNode* node = nullptr;
    std::size_t depth = 0;
    /// Tree guides drawn before the prompt ("│  ├─ "); empty at the top level.
    std::string guide = {};
    bool expanded = false;
    /// The row of the prompt this one is listed under.
    std::optional<std::size_t> parent_row = std::nullopt;

    [[nodiscard]] bool is_heading() const noexcept { return node == nullptr; }
    [[nodiscard]] bool expandable() const noexcept { return node && !node->children.empty(); }
};

/// Only offer prompt history at a word boundary inside a draft. Standalone
/// commands are handled by the normal command picker.
[[nodiscard]] std::string_view inline_prompts_token(std::string_view draft, std::size_t cursor);

struct PromptsPickerState {
    /// Empty for Ctrl+T. Keep the token in the draft until a row is accepted.
    std::string replace_token = {};
    void insert_selection(std::string& draft, int& cursor, std::string_view selection) const;

    bool active = false;
    std::shared_ptr<const PromptsCatalog> catalog = std::make_shared<const PromptsCatalog>();
    /// The visible rows; rebuilt when a thread is expanded or collapsed.
    std::shared_ptr<const std::vector<PromptsPickerRow>> rows =
        std::make_shared<const std::vector<PromptsPickerRow>>();
    int selected = 0;
    /// Expanded threads, by session id: kept across reloads and filters.
    std::unordered_set<std::string> expanded = {};
    /// Tab lists drafts and slash commands too.
    bool show_all = false;
    /// Sessions with a bookmark: their threads are starred.
    std::unordered_set<std::string> bookmarked = {};
    /// `*` lists only the bookmarked threads.
    bool bookmarked_only = false;
    std::string current_session = {};
    std::string current_workspace = {};
    std::string status_message = {};
};

enum class PromptsPickerAction {
    None,
    Close,
    /// Put the prompt into the composer.
    Use,
    Copy,
    Delete,
    /// Bookmark the thread the prompt belongs to, or remove its bookmark.
    ToggleBookmark,
};

struct PromptsPickerEventResult {
    bool handled = false;
    PromptsPickerAction action = PromptsPickerAction::None;
    /// The prompt the action is about.
    std::optional<core::history::PromptHistoryEntry> entry = std::nullopt;
    /// Its index in the records the picker was given (oldest first).
    std::size_t index = 0;
};

/// Opens the picker on @p records (oldest first), with the thread holding
/// @p current_session listed first and expanded, and the threads of
/// @p bookmarked sessions starred.
void open_prompts_picker(PromptsPickerState& state,
                         std::vector<core::history::PromptHistoryEntry> records,
                         std::string current_session, std::string current_workspace,
                         std::unordered_set<std::string> bookmarked = {});

/// Records whether @p session_id is bookmarked, keeping the cursor's place.
void set_prompts_picker_bookmark(PromptsPickerState& state, const std::string& session_id,
                                 bool bookmarked);

/// Replaces the history after a change, keeping expanded threads and the
/// cursor's position.
void reload_prompts_picker(PromptsPickerState& state,
                           std::vector<core::history::PromptHistoryEntry> records);

/// The prompt under the cursor, if any.
[[nodiscard]] const core::history::PromptHistoryEntry* selected_prompt(
    const PromptsPickerState& state);

[[nodiscard]] PromptsPickerEventResult handle_prompts_picker_event(PromptsPickerState& state,
                                                                   const ftxui::Event& event);

[[nodiscard]] ftxui::Element render_prompts_picker(
    const PromptsPickerState& state,
    std::chrono::system_clock::time_point now = std::chrono::system_clock::now());

} // namespace tui
