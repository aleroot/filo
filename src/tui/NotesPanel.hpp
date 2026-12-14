#pragma once

// The notes panel (/note, Ctrl+Q): the project's notebook, its open items,
// the notes queued for work mode, and the actions on them.
//
// Owns the panel's state and pure key handling, like SessionPicker: MainApp
// loads the notebook into it, routes keys to handle_notes_panel_event and
// performs the action it returns (open, edit, save, import…), so everything
// that touches files or other modals stays in one place.

#include "core/notes/Answers.hpp"
#include "core/notes/NoteStore.hpp"
#include "core/notes/NotesSource.hpp"
#include "core/notes/OpenItems.hpp"
#include "WorkActivity.hpp"
#include "core/work/WorkRunner.hpp"

#include <ftxui/component/event.hpp>
#include <ftxui/dom/elements.hpp>

#include <chrono>
#include <cstddef>
#include <map>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace tui {

enum class NotesView {
    /// Notes still open, newest first.
    Open,
    /// Everything working for the user, or waiting for them: threads that
    /// ask for an answer, queued notes and the forks work mode started,
    /// running threads, and forks the model started.
    Work,
    /// Every open item of every open note.
    Items,
    /// Everything, done and archived notes included.
    All,
};

enum class NotesPanelMode {
    Browse,
    Filter,
    /// Choosing which answer of the conversation to save.
    Answers,
    /// Waiting for `y` before moving a note to the notebook's trash.
    ConfirmRemove,
};

/// The notebook as last read, with each note's open items. Shared so a frame
/// snapshot of the panel copies a pointer, not the notes.
struct NotesCatalog {
    std::vector<core::notes::Note> notes;
    std::vector<std::vector<core::notes::OpenItem>> items;  ///< Parallel to notes.
};

struct NotesRow {
    std::size_t note = 0;
    /// Set in the Work view for a row that is an activity, not a note.
    std::optional<std::size_t> activity = std::nullopt;
    /// Set in the Items view: the item this row stands for.
    std::optional<core::notes::OpenItem> item = std::nullopt;
};

struct NotesPanelState {
    bool active = false;
    NotesView view = NotesView::Work;
    NotesPanelMode mode = NotesPanelMode::Browse;
    int selected = 0;
    std::string query = {};
    std::shared_ptr<const NotesCatalog> catalog = std::make_shared<const NotesCatalog>();
    std::vector<NotesRow> rows = {};
    /// The conversation's answers, newest first (Answers mode).
    std::shared_ptr<const std::vector<core::notes::ConversationAnswer>> answers =
        std::make_shared<const std::vector<core::notes::ConversationAnswer>>();
    int answer_selected = 0;
    /// The notebook folder, as shown in the header.
    std::string notebook = {};
    /// A one-line result of the last action, or a hint.
    std::string status_message = {};
    /// What work mode is doing, when it is on.
    std::string work_status = {};
    /// What each fork work mode started is doing, by fork id.
    std::map<std::string, core::work::WorkForkState> fork_states = {};
    /// The rest of the app at work or waiting, for the Work view.
    std::vector<WorkActivity> activity = {};
    /// What a paste brought so far: the terminal sends a file dragged onto
    /// the panel as a paste of its path. Set between the paste's markers.
    std::optional<std::string> pasted = std::nullopt;
    /// `?` shows every key in place of the preview.
    bool show_keys = false;
    /// The note ConfirmRemove asks about: kept by id, so a refresh that moves
    /// the cursor meanwhile cannot change what `y` removes.
    std::string remove_id = {};
    /// How work mode works list notes (the work_list_mode setting), so the
    /// preview can say how a queued note will be worked.
    core::notes::ListMode list_mode = core::notes::ListMode::InOrder;
};

enum class NotesAction {
    None,
    Close,
    /// Show the note (at the item's line) in the document pane.
    Open,
    /// Edit the note's file in the configured editor.
    Edit,
    /// Write a new note in the configured editor.
    New,
    /// Save answer_index (0 = newest) as a note.
    SaveAnswer,
    /// Pick a document to copy into a note, or one to collect open items from.
    Import,
    ImportItems,
    ToggleDone,
    /// Check off the selected open item (Items view).
    CompleteItem,
    /// Queue the note for work mode, or take it out of the queue.
    ToggleQueued,
    ToggleArchive,
    Remove,
    /// Put the note into the prompt as an @mention.
    Mention,
    /// Turn work mode on or off.
    ToggleWork,
    /// Turn work mode on until the end time setting.
    StartUntil,
    Reload,
    /// Files or folders were dropped onto the panel: import them (paths),
    /// and queue them when dropped on the Work view (queue).
    ImportDropped,
    /// Show a thread (forks[0]): a fork work mode started for the note, or
    /// the thread of an activity row.
    OpenThread,
    /// Bring the work of the note's delivered forks into the checkout
    /// (forks, in order).
    LandForks,
};

struct NotesPanelEventResult {
    bool handled = false;
    NotesAction action = NotesAction::None;
    /// The note the action is about.
    std::optional<core::notes::Note> note = std::nullopt;
    /// For Open and CompleteItem in the Items view.
    std::optional<std::size_t> line = std::nullopt;
    /// For CompleteItem: the item's text, checked before it is ticked.
    std::string item_text = {};
    std::size_t answer_index = 0;
    /// For ImportDropped.
    std::vector<std::filesystem::path> paths = {};
    bool queue = false;
    /// For OpenThread and LandForks.
    std::vector<std::string> forks = {};
};

/// Opens the panel on @p catalog (newest first), keeping the view.
void open_notes_panel(NotesPanelState& state, NotesCatalog catalog, std::string notebook,
                      std::vector<core::notes::ConversationAnswer> answers);

/// Replaces the catalogue after a change, keeping the selection on the same
/// note (or item) when it is still listed.
void reload_notes_panel(NotesPanelState& state, NotesCatalog catalog);

/// Rebuilds the rows for the view and query; clamps the selection.
void refresh_notes_rows(NotesPanelState& state);

/// Replaces the activity rows after the app looked again; the cursor stays
/// on the same row when it is still listed.
void refresh_notes_activity(NotesPanelState& state, std::vector<WorkActivity> activity);

/// Moves the cursor to note @p id when the view lists it.
void select_notes_panel_note(NotesPanelState& state, std::string_view id);

/// The activity under the cursor (Work view), if any.
[[nodiscard]] const WorkActivity* selected_activity(const NotesPanelState& state);

/// The note under the cursor, if any.
[[nodiscard]] const core::notes::Note* selected_note(const NotesPanelState& state);

[[nodiscard]] NotesPanelEventResult handle_notes_panel_event(NotesPanelState& state,
                                                             const ftxui::Event& event);

/// How many rows each view would show, ignoring the query.
[[nodiscard]] std::size_t notes_view_count(const NotesCatalog& catalog, NotesView view);

[[nodiscard]] ftxui::Element render_notes_panel(
    const NotesPanelState& state,
    std::chrono::system_clock::time_point now = std::chrono::system_clock::now());

/// Reads @p store into a catalogue, open items included.
[[nodiscard]] std::expected<NotesCatalog, std::string> load_notes_catalog(
    const core::notes::NoteStore& store);

} // namespace tui
