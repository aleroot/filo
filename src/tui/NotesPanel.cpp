#include "NotesPanel.hpp"

#include "KeyInput.hpp"
#include "Text.hpp"
#include "TextLayout.hpp"
#include "TuiTheme.hpp"
#include "core/context/MentionPathUtils.hpp"
#include "core/notes/NotesSource.hpp"
#include "core/session/ThreadCatalog.hpp"
#include "core/utils/StringUtils.hpp"

#include <algorithm>
#include <format>
#include <utility>

namespace tui {
namespace {

using namespace ftxui;
using core::notes::Note;
using core::notes::NoteStatus;

constexpr int kListRows = 12;
constexpr int kPreviewLines = 11;

// The queue first: what Filo works on, or will, is why the panel is opened.
constexpr NotesView kViews[] = {NotesView::Work, NotesView::Open, NotesView::Items, NotesView::All};

[[nodiscard]] std::string_view view_label(NotesView view) {
    switch (view) {
    case NotesView::Open: return "Open";
    case NotesView::Work: return "Work";
    case NotesView::Items: return "Items";
    case NotesView::All: return "All";
    }
    return "Open";
}

[[nodiscard]] bool in_view(const Note& note, NotesView view) {
    switch (view) {
    case NotesView::Open:
    case NotesView::Items: return note.status == NoteStatus::Open;
    case NotesView::Work:
        // Waiting, or worked on by work mode: done items too, so a list
        // whose items all delivered stays here until its work lands.
        return note.queued || !note.fork.empty() || !core::notes::item_forks(note).empty();
    case NotesView::All: return true;
    }
    return true;
}

[[nodiscard]] bool matches(const Note& note, std::string_view query) {
    using core::utils::str::contains_case_insensitive;
    if (query.empty()) return true;
    if (contains_case_insensitive(note.title, query) || contains_case_insensitive(note.id, query)
        || contains_case_insensitive(note.body, query)) {
        return true;
    }
    return std::ranges::any_of(note.tags, [&](const std::string& tag) {
        return contains_case_insensitive(tag, query);
    });
}

/// A typed character, multi-byte ones included; never a control key.
[[nodiscard]] bool typed_character(const Event& event) {
    if (!event.is_character()) return false;
    const auto text = event.character();
    return !text.empty() && static_cast<unsigned char>(text.front()) >= 0x20 && text != "\x7F";
}

void move_selection(int& selected, int count, int step) {
    if (count <= 0) {
        selected = 0;
        return;
    }
    selected = std::clamp(selected + step, 0, count - 1);
}

[[nodiscard]] core::work::WorkForkState fork_state(const NotesPanelState& state, const std::string& fork) {
    const auto found = state.fork_states.find(fork);
    return found == state.fork_states.end() ? core::work::WorkForkState::Closed : found->second;
}

/// A fork and where it stands, for the preview.
[[nodiscard]] std::string fork_label(const NotesPanelState& state, const std::string& fork) {
    return std::format("fork {} {}", fork, core::work::to_string(fork_state(state, fork)));
}

/// The row under the cursor, if any.
[[nodiscard]] const NotesRow* selected_row(const NotesPanelState& state) {
    if (state.rows.empty()) return nullptr;
    return &state.rows[static_cast<std::size_t>(std::clamp(state.selected, 0, static_cast<int>(state.rows.size()) - 1))];
}

/// The forks work mode started for the selected row: the item's, the
/// note's, or every item's of a list note, in order.
[[nodiscard]] std::vector<std::string> selected_forks(const NotesPanelState& state) {
    const auto* note = selected_note(state);
    if (note == nullptr) return {};
    if (const auto& item = selected_row(state)->item) {
        for (const auto& listed : core::notes::list_items(*note)) {
            if (listed.line == item->line && !listed.fork.empty()) return {listed.fork};
        }
        return {};
    }
    if (!note->fork.empty()) return {note->fork};
    return core::notes::item_forks(*note);
}


/// How far work mode got through a list note's items: "1/3 delivered";
/// empty when no item has a fork.
[[nodiscard]] std::string list_progress(const NotesPanelState& state, const Note& note) {
    const auto forks = core::notes::item_forks(note);
    if (forks.empty()) return {};
    const auto delivered = std::ranges::count_if(forks, [&](const std::string& fork) {
        const auto stands = fork_state(state, fork);
        return stands == core::work::WorkForkState::Delivered || stands == core::work::WorkForkState::Landed;
    });
    const auto landed = std::ranges::count_if(forks, [&](const std::string& fork) {
        return fork_state(state, fork) == core::work::WorkForkState::Landed;
    });
    const auto items = core::notes::list_items(note);
    const auto total = forks.size()
        + static_cast<std::size_t>(std::ranges::count_if(items, [](const auto& item) { return item.fork.empty(); }));
    if (static_cast<std::size_t>(landed) == total) return std::format("{}/{} landed", landed, total);
    return std::format("{}/{} delivered", delivered, total);
}

/// A word or two for a row: what work mode is doing with the note.
[[nodiscard]] std::string row_work_label(const NotesPanelState& state, const Note& note) {
    if (!note.fork.empty()) return std::string(core::work::to_string(fork_state(state, note.fork)));
    if (auto progress = list_progress(state, note); !progress.empty()) return progress;
    return note.queued ? "queued" : "";
}

/// The same for the preview, with the fork and why work mode picked it.
[[nodiscard]] std::string work_label(const NotesPanelState& state, const Note& note) {
    std::string label;
    if (note.queued) {
        label = note.picked.empty() ? "queued" : "picked by work mode: " + note.picked;
        if (note.fork.empty() && core::notes::item_forks(note).empty()) {
            label += core::notes::worked_by_item(note, state.list_mode)
                ? std::format(" · one fork per item ({})", core::notes::to_string(state.list_mode))
                : " · as one task";
        }
    }
    const auto progress = !note.fork.empty() ? fork_label(state, note.fork) : list_progress(state, note);
    if (!progress.empty()) label += (label.empty() ? "" : " · ") + progress;
    return label;
}


[[nodiscard]] std::string_view activity_word(const WorkActivity& entry) {
    switch (entry.kind) {
    case WorkActivity::Kind::Waiting: return "waiting for you";
    case WorkActivity::Kind::Running: return "working";
    case WorkActivity::Kind::Fork: return core::work::to_string(entry.state);
    }
    return "";
}

[[nodiscard]] Color activity_color(const WorkActivity& entry) {
    return entry.kind == WorkActivity::Kind::Waiting ? Color{ColorWarn} : Color{ColorYellowBright};
}

[[nodiscard]] Element activity_preview(const WorkActivity& entry) {
    Elements lines;
    lines.push_back(elided_text(" " + sanitize_terminal_text(entry.label)) | bold | color(ColorText));
    lines.push_back(elided_text(" " + std::string(activity_word(entry))) | color(activity_color(entry)));
    if (!entry.detail.empty()) {
        lines.push_back(paragraph(" " + sanitize_terminal_text(entry.detail)) | color(ColorTextSecondary));
    }
    lines.push_back(separator() | color(ColorTextMuted));
    std::string hint = " Enter or f shows the thread";
    if (entry.kind == WorkActivity::Kind::Waiting) hint += ", where it waits for your answer";
    if (entry.kind == WorkActivity::Kind::Fork && entry.state == core::work::WorkForkState::Delivered) {
        hint += " · L lands its work";
    }
    lines.push_back(paragraph(hint + ".") | color(ColorTextMuted));
    lines.push_back(filler());
    return vbox(std::move(lines));
}

[[nodiscard]] Element preview(const NotesPanelState& state, std::chrono::system_clock::time_point now) {
    if (const auto* entry = selected_activity(state)) return activity_preview(*entry);
    const Note* note = selected_note(state);
    if (note == nullptr) {
        return vbox({
            text(" Nothing here yet.") | color(ColorTextSecondary),
            text(" n new note · drop a file to import it") | color(ColorTextMuted),
            filler(),
        });
    }
    Elements lines;
    lines.push_back(elided_text(" " + sanitize_terminal_text(note->title)) | bold | color(ColorText));
    std::string meta = std::string(core::notes::to_string(note->status));
    if (!note->source.empty()) meta += " · " + note->source;
    if (!note->updated.empty()) meta += " · " + core::session::format_relative_time(note->updated, now);
    for (const auto& tag : note->tags) meta += " #" + tag;
    lines.push_back(elided_text(" " + sanitize_terminal_text(meta)) | color(ColorTextMuted));
    if (const auto work = work_label(state, *note); !work.empty()) {
        lines.push_back(elided_text(" ⚙ " + work) | color(ColorYellowBright));
    }
    if (!note->asked.empty()) {
        lines.push_back(elided_text(" asked: " + sanitize_terminal_text(note->asked)) | color(ColorTextSecondary));
    }
    if (!note->problem.empty()) {
        lines.push_back(elided_text(" ⚠ " + sanitize_terminal_text(note->problem)) | color(ColorWarn));
    }
    lines.push_back(separator() | color(ColorTextMuted));

    const auto* row = selected_row(state);
    const bool item_row = row != nullptr && row->item.has_value();
    if (item_row) {
        const auto& item = *row->item;
        if (!item.heading.empty()) {
            lines.push_back(elided_text(" under " + sanitize_terminal_text(item.heading)) | color(ColorTextMuted));
        }
        lines.push_back(paragraph(" ☐ " + sanitize_terminal_text(item.text)) | color(ColorText));
        for (const auto& listed : core::notes::list_items(*note)) {
            if (listed.line == item.line && !listed.fork.empty()) {
                lines.push_back(elided_text(" ⚙ " + fork_label(state, listed.fork)) | color(ColorYellowBright));
            }
        }
        lines.push_back(text(std::format(" line {} · d or Space checks it off", item.line)) | color(ColorTextMuted));
    } else {
        // A line that names a fork shows where that fork stands instead of
        // the marker comment.
        const auto body = core::notes::split_lines(note->body);
        for (std::size_t i = 0; i < body.size() && i < kPreviewLines; ++i) {
            const auto fork = core::notes::item_fork_marker(body[i]);
            const auto shown = sanitize_terminal_text(fork ? core::notes::with_item_fork_marker(body[i], "")
                                                           : std::string(body[i]));
            if (!fork) {
                lines.push_back(elided_text(" " + shown) | color(ColorTextSecondary));
                continue;
            }
            lines.push_back(hbox({
                elided_text(" " + shown) | color(ColorTextSecondary),
                text("  ⚙ " + std::string(core::work::to_string(fork_state(state, *fork)))) | color(ColorYellowBright),
            }));
        }
        if (body.size() > kPreviewLines) lines.push_back(text(" …") | color(ColorTextMuted));
    }
    lines.push_back(filler());
    return vbox(std::move(lines));
}

[[nodiscard]] Element activity_row(const WorkActivity& entry, bool selected) {
    const Color primary = selected ? Color{Color::Black} : Color{ColorText};
    std::string_view glyph = "⚙ ";
    if (entry.kind == WorkActivity::Kind::Waiting) glyph = "⏸ ";
    else if (entry.kind == WorkActivity::Kind::Fork) glyph = "⑂ ";
    auto element = hbox({
        text(selected ? " ▸ " : "   ") | color(primary),
        text(std::string(glyph)) | color(selected ? Color{Color::Black} : activity_color(entry)),
        elided_text(sanitize_terminal_text(entry.label)) | color(primary) | flex,
        text(" " + std::string(activity_word(entry))) | color(selected ? Color{Color::Black} : activity_color(entry)),
        text(" "),
    });
    if (selected) element = element | bgcolor(Color(FillYellowBright));
    return element;
}

[[nodiscard]] Element note_row(const NotesPanelState& state, const NotesRow& row, bool selected,
                               std::chrono::system_clock::time_point now) {
    if (row.activity) return activity_row(state.activity[*row.activity], selected);
    const auto& catalog = *state.catalog;
    const auto& note = catalog.notes[row.note];
    const Color primary = selected ? Color{Color::Black} : Color{ColorText};
    const Color muted = selected ? Color{Color::Black} : Color{ColorTextMuted};
    Elements cells;
    cells.push_back(text(selected ? " ▸ " : "   ") | color(primary));
    if (row.item) {
        cells.push_back(text("☐ ") | color(primary));
        cells.push_back(elided_text(sanitize_terminal_text(row.item->text)) | color(primary) | flex);
        cells.push_back(text("  " + fit_column(sanitize_terminal_text(note.title), 18)) | color(muted));
    } else {
        std::string_view glyph = "• ";
        if (!note.problem.empty()) glyph = "⚠ ";
        else if (note.status == NoteStatus::Done) glyph = "✓ ";
        else if (note.status == NoteStatus::Archived) glyph = "▫ ";
        cells.push_back(text(std::string(glyph)) | color(primary));
        cells.push_back(elided_text(sanitize_terminal_text(note.title)) | color(primary) | flex);
        const auto open = catalog.items[row.note].size();
        if (open > 0) cells.push_back(text(std::format(" {} open", open)) | color(muted));
        if (const auto work = row_work_label(state, note); !work.empty()) {
            cells.push_back(text(" " + work) | color(selected ? Color{Color::Black} : Color{ColorYellowBright}));
        }
        cells.push_back(text(" " + fit_column_right(core::session::format_relative_time(note.updated, now), 8))
                        | color(muted));
    }
    cells.push_back(text(" "));
    auto element = hbox(std::move(cells));
    if (selected) element = element | bgcolor(Color(FillYellowBright));
    return element;
}

[[nodiscard]] Element keys_list() {
    static constexpr std::pair<std::string_view, std::string_view> kKeys[] = {
        {"drop a file", "import it as a note (on Work: and queue it)"},
        {"n · i · I", "new note · import a file · collect a file's open items"},
        {"a", "save one of this conversation's answers"},
        {"Enter · e", "open the note (at the item) · edit it in your editor"},
        {"q", "queue for work mode, or take it out of the queue"},
        {"W · U", "work mode on/off · work until the end time setting"},
        {"f · L", "show the thread (a note's fork, a waiting thread) · land delivered work"},
        {"d / Space", "done (in Items: check the item off)"},
        {"x · Del · p", "archive · move to the trash · mention in the prompt"},
        {"/ · Tab · 1-4", "filter · next view · a view"},
        {"r · Esc", "reload · close"},
    };
    Elements lines;
    for (const auto& [keys, what] : kKeys) {
        lines.push_back(hbox({
            text(" " + fit_column(std::string(keys), 14)) | bold | color(ColorYellowBright),
            elided_text(std::string(what)) | color(ColorTextSecondary),
        }));
    }
    lines.push_back(filler());
    return vbox(std::move(lines));
}

[[nodiscard]] Element answers_list(const NotesPanelState& state) {
    const auto& answers = *state.answers;
    Elements rows;
    rows.push_back(text(" Save which answer? Enter saves · Esc back") | color(ColorTextSecondary));
    const int total = static_cast<int>(answers.size());
    const int selected = std::clamp(state.answer_selected, 0, std::max(0, total - 1));
    const int start = std::clamp(selected - kListRows / 2, 0, std::max(0, total - kListRows));
    for (int i = start; i < std::min(total, start + kListRows); ++i) {
        const auto& answer = answers[static_cast<std::size_t>(i)];
        const bool is_selected = i == selected;
        const Color primary = is_selected ? Color{Color::Black} : Color{ColorText};
        auto row = hbox({
            text(is_selected ? " ▸ " : "   ") | color(primary),
            text(std::format("#{:<3}", answer.turn)) | color(is_selected ? Color{Color::Black} : Color{ColorTextMuted}),
            elided_text(sanitize_terminal_text(flatten_whitespace(answer.prompt))) | color(primary) | flex,
        });
        if (is_selected) row = row | bgcolor(Color(FillYellowBright));
        rows.push_back(row);
    }
    rows.push_back(filler());
    return vbox(std::move(rows));
}

[[nodiscard]] Element answer_preview(const NotesPanelState& state) {
    const auto& answers = *state.answers;
    if (answers.empty()) return filler();
    const auto index = static_cast<std::size_t>(
        std::clamp(state.answer_selected, 0, static_cast<int>(answers.size()) - 1));
    const auto body = sanitize_terminal_text(answers[index].answer);
    Elements lines;
    std::size_t at = 0;
    for (int shown = 0; at < body.size() && shown < kPreviewLines + 3; ++shown) {
        auto end = body.find('\n', at);
        if (end == std::string::npos) end = body.size();
        lines.push_back(elided_text(" " + body.substr(at, end - at)) | color(ColorTextSecondary));
        at = end + 1;
    }
    lines.push_back(filler());
    return vbox(std::move(lines));
}

} // namespace

std::size_t notes_view_count(const NotesCatalog& catalog, NotesView view) {
    std::size_t count = 0;
    for (std::size_t i = 0; i < catalog.notes.size(); ++i) {
        if (!in_view(catalog.notes[i], view)) continue;
        count += view == NotesView::Items ? catalog.items[i].size() : 1;
    }
    return count;
}

void refresh_notes_rows(NotesPanelState& state) {
    const auto& catalog = *state.catalog;
    state.rows.clear();
    for (std::size_t i = 0; i < catalog.notes.size(); ++i) {
        const auto& note = catalog.notes[i];
        if (!in_view(note, state.view)) continue;
        if (state.view == NotesView::Items) {
            for (const auto& item : catalog.items[i]) {
                using core::utils::str::contains_case_insensitive;
                if (!state.query.empty() && !contains_case_insensitive(item.text, state.query)
                    && !contains_case_insensitive(note.title, state.query)) {
                    continue;
                }
                state.rows.push_back(NotesRow{.note = i, .item = item});
            }
            continue;
        }
        if (matches(note, state.query)) state.rows.push_back(NotesRow{.note = i});
    }
    if (state.view == NotesView::Work) {
        // What waits for the user first, then the queue, the notes work mode
        // started, the threads at work and the forks the model started.
        std::ranges::stable_partition(state.rows, [&](const NotesRow& row) {
            return catalog.notes[row.note].queued;
        });
        const auto of_kind = [&](WorkActivity::Kind kind) {
            std::vector<NotesRow> rows;
            for (std::size_t i = 0; i < state.activity.size(); ++i) {
                const auto& entry = state.activity[i];
                if (entry.kind != kind) continue;
                if (!state.query.empty()
                    && !core::utils::str::contains_case_insensitive(entry.label, state.query)) {
                    continue;
                }
                rows.push_back(NotesRow{.activity = i});
            }
            return rows;
        };
        auto rows = of_kind(WorkActivity::Kind::Waiting);
        std::ranges::move(state.rows, std::back_inserter(rows));
        std::ranges::move(of_kind(WorkActivity::Kind::Running), std::back_inserter(rows));
        std::ranges::move(of_kind(WorkActivity::Kind::Fork), std::back_inserter(rows));
        state.rows = std::move(rows);
    }
    move_selection(state.selected, static_cast<int>(state.rows.size()), 0);
}

namespace {

/// What a row stands for, to find it again after the rows are rebuilt.
[[nodiscard]] std::string row_key(const NotesPanelState& state, const NotesRow& row) {
    if (row.activity) return "thread:" + state.activity[*row.activity].thread_id;
    auto key = "note:" + state.catalog->notes[row.note].id;
    if (row.item) key += std::format("#{}", row.item->line);
    return key;
}

[[nodiscard]] std::string selected_row_key(const NotesPanelState& state) {
    const auto* row = selected_row(state);
    return row ? row_key(state, *row) : std::string{};
}

void select_row_key(NotesPanelState& state, std::string_view key) {
    for (std::size_t i = 0; i < state.rows.size(); ++i) {
        if (row_key(state, state.rows[i]) == key) {
            state.selected = static_cast<int>(i);
            return;
        }
    }
}

} // namespace

void refresh_notes_activity(NotesPanelState& state, std::vector<WorkActivity> activity) {
    const auto key = selected_row_key(state);
    state.activity = std::move(activity);
    refresh_notes_rows(state);
    select_row_key(state, key);
}

void open_notes_panel(NotesPanelState& state, NotesCatalog catalog, std::string notebook,
                      std::vector<core::notes::ConversationAnswer> answers) {
    const auto view = state.view;
    const auto list_mode = state.list_mode;
    const auto work_status = state.work_status;
    auto fork_states = std::move(state.fork_states);
    auto activity = std::move(state.activity);
    state = NotesPanelState{};
    state.activity = std::move(activity);
    state.active = true;
    state.view = view;
    state.list_mode = list_mode;
    state.work_status = work_status;
    state.fork_states = std::move(fork_states);
    state.notebook = std::move(notebook);
    state.catalog = std::make_shared<const NotesCatalog>(std::move(catalog));
    state.answers = std::make_shared<const std::vector<core::notes::ConversationAnswer>>(std::move(answers));
    refresh_notes_rows(state);
}

void reload_notes_panel(NotesPanelState& state, NotesCatalog catalog) {
    std::string id;
    std::optional<std::size_t> line;
    const auto key = selected_row_key(state);
    if (const auto* note = selected_note(state)) id = note->id;
    const auto index = static_cast<std::size_t>(std::max(0, state.selected));
    if (index < state.rows.size() && state.rows[index].item) line = state.rows[index].item->line;

    state.catalog = std::make_shared<const NotesCatalog>(std::move(catalog));
    refresh_notes_rows(state);
    if (id.empty()) {
        select_row_key(state, key);
        return;
    }
    for (std::size_t i = 0; i < state.rows.size(); ++i) {
        if (state.rows[i].activity || state.catalog->notes[state.rows[i].note].id != id) continue;
        state.selected = static_cast<int>(i);
        // In the items view, stay near the item just checked off.
        if (!line || !state.rows[i].item || state.rows[i].item->line >= *line) break;
    }
    move_selection(state.selected, static_cast<int>(state.rows.size()), 0);
}

void select_notes_panel_note(NotesPanelState& state, std::string_view id) {
    const auto found = std::ranges::find_if(state.rows, [&](const NotesRow& row) {
        return !row.activity && state.catalog->notes[row.note].id == id;
    });
    if (found != state.rows.end()) state.selected = static_cast<int>(found - state.rows.begin());
}

const Note* selected_note(const NotesPanelState& state) {
    const auto* row = selected_row(state);
    return row && !row->activity ? &state.catalog->notes[row->note] : nullptr;
}

const WorkActivity* selected_activity(const NotesPanelState& state) {
    const auto* row = selected_row(state);
    return row && row->activity ? &state.activity[*row->activity] : nullptr;
}

NotesPanelEventResult handle_notes_panel_event(NotesPanelState& state, const Event& event) {
    NotesPanelEventResult result{.handled = true};
    if (!state.active) return {};
    // A paste is text, never keys: a file dragged onto the panel must not
    // archive, queue or remove notes letter by letter.
    if (event == Event::Special("\x1B[200~")) {
        state.pasted = std::string{};
        return result;
    }
    if (state.pasted) {
        if (event != Event::Special("\x1B[201~")) {
            if (event == Event::Return) *state.pasted += '\n';
            else if (event.is_character()) *state.pasted += event.character();
            return result;
        }
        auto text = std::move(*state.pasted);
        state.pasted.reset();
        if (const auto paths = core::context::pasted_paths(text)) {
            result.action = NotesAction::ImportDropped;
            result.paths.assign(paths->begin(), paths->end());
            result.queue = state.view == NotesView::Work;
        } else if (state.mode == NotesPanelMode::Filter) {
            std::ranges::replace(text, '\n', ' ');
            state.query += text;
            state.selected = 0;
            refresh_notes_rows(state);
        } else {
            state.status_message = "Drop Markdown or text files here to import them, or a folder to collect its open items.";
        }
        return result;
    }
    const int count = static_cast<int>(state.rows.size());
    const auto with_note = [&](NotesAction action) {
        const auto* note = selected_note(state);
        if (note == nullptr) {
            state.status_message = "No note selected.";
            return result;
        }
        result.action = action;
        result.note = *note;
        if (const auto& item = selected_row(state)->item) {
            result.line = item->line;
            result.item_text = item->text;
        }
        return result;
    };

    // Ctrl+C closes the panel from any mode, as it leaves every other
    // overlay: swallowing it would leave no way to quit Filo from here.
    if (is_ctrl_c_event(event)) {
        state.active = false;
        state.mode = NotesPanelMode::Browse;
        result.action = NotesAction::Close;
        return result;
    }

    switch (state.mode) {
    case NotesPanelMode::Filter:
        if (event == Event::Escape) {
            state.query.clear();
            state.mode = NotesPanelMode::Browse;
            refresh_notes_rows(state);
        } else if (event == Event::Return) {
            state.mode = NotesPanelMode::Browse;
        } else if (event == Event::Backspace) {
            if (state.query.empty()) state.mode = NotesPanelMode::Browse;
            else erase_last_utf8_codepoint(state.query);
            refresh_notes_rows(state);
        } else if (event == Event::ArrowUp) {
            move_selection(state.selected, count, -1);
        } else if (event == Event::ArrowDown) {
            move_selection(state.selected, count, 1);
        } else if (typed_character(event)) {
            state.query += event.character();
            state.selected = 0;
            refresh_notes_rows(state);
        }
        return result;

    case NotesPanelMode::Answers: {
        const int answers = static_cast<int>(state.answers->size());
        if (event == Event::Escape) {
            state.mode = NotesPanelMode::Browse;
        } else if (event == Event::ArrowUp) {
            move_selection(state.answer_selected, answers, -1);
        } else if (event == Event::ArrowDown) {
            move_selection(state.answer_selected, answers, 1);
        } else if (event == Event::Return && answers > 0) {
            state.mode = NotesPanelMode::Browse;
            result.action = NotesAction::SaveAnswer;
            result.answer_index = static_cast<std::size_t>(std::clamp(state.answer_selected, 0, answers - 1));
        }
        return result;
    }

    case NotesPanelMode::ConfirmRemove: {
        state.mode = NotesPanelMode::Browse;
        const auto target = std::ranges::find(state.catalog->notes, state.remove_id, &Note::id);
        state.remove_id.clear();
        if ((event == Event::Character('y') || event == Event::Character('Y')) && target != state.catalog->notes.end()) {
            result.action = NotesAction::Remove;
            result.note = *target;
            return result;
        }
        state.status_message = "Kept.";
        return result;
    }

    case NotesPanelMode::Browse:
        break;
    }

    if (state.show_keys && (event == Event::Escape || event == Event::Character('?'))) {
        state.show_keys = false;
        return result;
    }
    if (event == Event::Escape || is_ctrl_letter_event(event, 'q')) {
        state.active = false;
        result.action = NotesAction::Close;
        return result;
    }
    if (event == Event::Character('?')) {
        state.show_keys = true;
        return result;
    }
    // A thread's row (Work view) takes the keys of a note it can answer.
    if (const auto* entry = selected_activity(state)) {
        if (event == Event::Return || event == Event::Character('f')) {
            result.action = NotesAction::OpenThread;
            result.forks = {entry->thread_id};
            return result;
        }
        if (event == Event::Character('L')) {
            if (entry->kind == WorkActivity::Kind::Fork && entry->state == core::work::WorkForkState::Delivered) {
                result.action = NotesAction::LandForks;
                result.forks = {entry->thread_id};
            } else {
                state.status_message = "Nothing to land: this fork has not delivered.";
            }
            return result;
        }
        if (event == Event::Character('e') || event == Event::Character('d') || event == Event::Character(' ')
            || event == Event::Character('q') || event == Event::Character('x') || event == Event::Character('p')
            || event == Event::Delete || event == Event::Backspace) {
            state.status_message = "That row is a thread, not a note: Enter shows it.";
            return result;
        }
    }
    if (event == Event::ArrowUp) move_selection(state.selected, count, -1);
    else if (event == Event::ArrowDown) move_selection(state.selected, count, 1);
    else if (event == Event::PageUp) move_selection(state.selected, count, -kListRows);
    else if (event == Event::PageDown) move_selection(state.selected, count, kListRows);
    else if (event == Event::Home) state.selected = 0;
    else if (event == Event::End) state.selected = std::max(0, count - 1);
    else if (event == Event::Tab || event == Event::TabReverse) {
        const auto current = std::ranges::find(kViews, state.view) - std::begin(kViews);
        const auto step = event == Event::Tab ? 1 : 3;
        state.view = kViews[static_cast<std::size_t>((current + step) % 4)];
        state.selected = 0;
        state.status_message.clear();
        refresh_notes_rows(state);
    } else if (event.is_character() && event.character().size() == 1
               && event.character()[0] >= '1' && event.character()[0] <= '4') {
        state.view = kViews[static_cast<std::size_t>(event.character()[0] - '1')];
        state.selected = 0;
        refresh_notes_rows(state);
    } else if (event == Event::Return) {
        return with_note(NotesAction::Open);
    } else if (event == Event::Character('/')) {
        state.mode = NotesPanelMode::Filter;
    } else if (event == Event::Character('n')) {
        result.action = NotesAction::New;
    } else if (event == Event::Character('a')) {
        if (state.answers->empty()) {
            state.status_message = "This conversation has no answer to save yet.";
        } else {
            state.mode = NotesPanelMode::Answers;
            state.answer_selected = 0;
        }
    } else if (event == Event::Character('i')) {
        result.action = NotesAction::Import;
    } else if (event == Event::Character('I')) {
        result.action = NotesAction::ImportItems;
    } else if (event == Event::Character('e')) {
        return with_note(NotesAction::Edit);
    } else if (event == Event::Character('d') || event == Event::Character(' ')) {
        return with_note(state.view == NotesView::Items ? NotesAction::CompleteItem : NotesAction::ToggleDone);
    } else if (event == Event::Character('q')) {
        return with_note(NotesAction::ToggleQueued);
    } else if (event == Event::Character('x')) {
        return with_note(NotesAction::ToggleArchive);
    } else if (event == Event::Delete || event == Event::Backspace) {
        if (const auto* note = selected_note(state)) {
            state.mode = NotesPanelMode::ConfirmRemove;
            state.remove_id = note->id;
            state.status_message = std::format("Move “{}” to .filo/notes/.trash? y to confirm", note->title);
        }
    } else if (event == Event::Character('p')) {
        return with_note(NotesAction::Mention);
    } else if (event == Event::Character('f') || event == Event::Character('L')) {
        auto forks = selected_forks(state);
        const bool landed = !forks.empty() && std::ranges::all_of(forks, [&](const std::string& fork) {
            return fork_state(state, fork) == core::work::WorkForkState::Landed;
        });
        if (event == Event::Character('L')) {
            std::erase_if(forks, [&](const std::string& fork) {
                return fork_state(state, fork) != core::work::WorkForkState::Delivered;
            });
        } else {
            // The fork still at work, else the latest.
            const auto at_work = std::ranges::find_if(forks, [&](const std::string& fork) {
                return core::work::holds_slot(fork_state(state, fork));
            });
            if (!forks.empty()) forks = {at_work != forks.end() ? *at_work : forks.back()};
        }
        if (forks.empty()) {
            state.status_message = event != Event::Character('L') ? "Work mode has not started this note."
                : landed                                            ? "Already landed."
                                                                    : "Nothing to land: no fork of this note has delivered.";
            return result;
        }
        result = with_note(event == Event::Character('L') ? NotesAction::LandForks : NotesAction::OpenThread);
        result.forks = std::move(forks);
        return result;
    } else if (event == Event::Character('W')) {
        result.action = NotesAction::ToggleWork;
    } else if (event == Event::Character('U')) {
        result.action = NotesAction::StartUntil;
    } else if (event == Event::Character('r')) {
        result.action = NotesAction::Reload;
    }
    // Every other key stays in the panel rather than reaching the prompt.
    return result;
}

Element render_notes_panel(const NotesPanelState& state, std::chrono::system_clock::time_point now) {
    const auto& catalog = *state.catalog;
    Elements tabs;
    tabs.push_back(text(" NOTES ") | bold | color(Color::Black) | bgcolor(Color(FillYellowBright)));
    for (const auto view : kViews) {
        const auto count = notes_view_count(catalog, view) + (view == NotesView::Work ? state.activity.size() : 0);
        const auto label = std::format(" {} {} ", view_label(view), count);
        auto tab = text(label);
        tab = view == state.view ? tab | bold | color(ColorYellowBright) | underlined
                                 : tab | color(ColorTextSecondary);
        tabs.push_back(tab);
    }
    tabs.push_back(filler());
    tabs.push_back(elided_path_text(state.notebook) | color(ColorTextMuted) | size(WIDTH, LESS_THAN, 40));

    Elements panel{hbox(std::move(tabs)), separator()};
    if (state.mode == NotesPanelMode::Filter || !state.query.empty()) {
        panel.push_back(hbox({
            text(state.mode == NotesPanelMode::Filter ? " Filter: " : " Filtered: ") | color(ColorYellowBright),
            text(state.query) | color(ColorText),
            text(state.mode == NotesPanelMode::Filter ? "█" : "") | color(ColorYellowBright),
            filler(),
        }));
    }

    Element left;
    Element right;
    if (state.mode == NotesPanelMode::Answers) {
        left = answers_list(state);
        right = answer_preview(state);
    } else {
        Elements rows;
        const int total = static_cast<int>(state.rows.size());
        if (total == 0) {
            const std::string empty = !state.query.empty() ? " Nothing matches this filter."
                : catalog.notes.empty()            ? " No notes yet. Drop a file here, or n writes one."
                : state.view == NotesView::Work   ? " Nothing queued. Drop a file here, or q on a note."
                : state.view == NotesView::Items   ? " No open items: write `- [ ] …` in a note."
                                                   : " Nothing in this view.";
            rows.push_back(text(empty) | color(ColorTextSecondary));
        }
        const int selected = std::clamp(state.selected, 0, std::max(0, total - 1));
        const int start = std::clamp(selected - kListRows / 2, 0, std::max(0, total - kListRows));
        for (int i = start; i < std::min(total, start + kListRows); ++i) {
            rows.push_back(note_row(state, state.rows[static_cast<std::size_t>(i)], i == selected, now));
        }
        rows.push_back(filler());
        left = vbox(std::move(rows));
        right = state.show_keys ? keys_list() : preview(state, now);
    }
    panel.push_back(hbox({
        left | xflex | size(HEIGHT, EQUAL, kListRows + 1),
        separator() | color(ColorTextMuted),
        right | xflex | size(HEIGHT, EQUAL, kListRows + 1),
    }));
    panel.push_back(separator());

    if (!state.work_status.empty()) {
        panel.push_back(elided_text(" " + state.work_status) | color(ColorYellowBright));
    }
    std::string help;
    switch (state.mode) {
    case NotesPanelMode::Filter: help = " type to filter · Enter keep · Esc clear"; break;
    case NotesPanelMode::Answers: help = " ↑↓ choose · Enter save as a note · Esc back"; break;
    case NotesPanelMode::ConfirmRemove: help = " y moves it to the trash · any other key keeps it"; break;
    case NotesPanelMode::Browse:
        switch (state.view) {
        case NotesView::Work:
            help = " Enter show · drop a file to queue it · q queue · f thread · L land · W work mode · U until · ? keys · Esc";
            break;
        case NotesView::Items:
            help = " d check off · Enter open · q queue its note · f open fork · / filter · ? keys · Esc";
            break;
        case NotesView::Open:
        case NotesView::All:
            help = " n new · drop a file · Enter open · e edit · q queue · d done · W work mode · ? keys · Esc";
            break;
        }
        break;
    }
    if (!state.status_message.empty()) {
        panel.push_back(elided_text(" " + sanitize_terminal_text(state.status_message)) | color(ColorTextSecondary));
    }
    panel.push_back(elided_text(help) | color(ColorTextMuted));
    return vbox(std::move(panel)) | UiBorder(ColorYellowBright);
}

std::expected<NotesCatalog, std::string> load_notes_catalog(const core::notes::NoteStore& store) {
    auto notes = store.list();
    if (!notes) return std::unexpected(notes.error());
    NotesCatalog catalog;
    catalog.items.reserve(notes->size());
    for (const auto& note : *notes) {
        // Lines of the file, not of the body, so an item opens and checks off
        // where it is.
        auto items = core::notes::open_items(note.body);
        for (auto& item : items) item.line += note.body_line - 1;
        catalog.items.push_back(std::move(items));
    }
    catalog.notes = std::move(*notes);
    return catalog;
}

} // namespace tui
