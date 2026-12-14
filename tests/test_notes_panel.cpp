#include "tui/NotesPanel.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/screen.hpp>

#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <unistd.h>

using namespace tui;
using core::notes::Note;
using core::notes::NoteStatus;
using ftxui::Event;
using Catch::Matchers::ContainsSubstring;

namespace {

Note note(std::string id, std::string title, std::string body, NoteStatus status = NoteStatus::Open,
          bool queued = false, std::string fork = {}) {
    Note n;
    n.id = std::move(id);
    n.title = std::move(title);
    n.body = std::move(body);
    n.status = status;
    n.queued = queued;
    n.fork = std::move(fork);
    n.updated = "2026-12-14T04:00:00Z";
    n.body_line = 10;
    return n;
}

NotesCatalog catalog() {
    NotesCatalog c;
    c.notes = {
        note("grok", "Grok adapter", "- [ ] Write the client code\n- [ ] Add the tests for it", NoteStatus::Open,
             true),
        note("quota", "Quota research", "Look into windows."),
        note("old", "Old idea", "- [ ] never mind this one", NoteStatus::Archived),
        note("shipped", "Shipped thing", "done", NoteStatus::Done, false, "f1"),
    };
    for (const auto& n : c.notes) {
        auto items = core::notes::open_items(n.body);
        for (auto& item : items) item.line += n.body_line - 1;
        c.items.push_back(std::move(items));
    }
    return c;
}

std::string render(const NotesPanelState& state) {
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(160), ftxui::Dimension::Fixed(24));
    ftxui::Render(screen, render_notes_panel(state));
    return screen.ToString();
}

NotesPanelState opened(std::vector<core::notes::ConversationAnswer> answers = {}) {
    NotesPanelState state;
    state.view = NotesView::Open;
    open_notes_panel(state, catalog(), "/repo/.filo/notes", std::move(answers));
    return state;
}

} // namespace

TEST_CASE("Notes panel: views split the notebook", "[notes][notes_panel]") {
    auto state = opened();
    CHECK(state.active);
    CHECK(state.rows.size() == 2);  // open notes
    CHECK(notes_view_count(*state.catalog, NotesView::Work) == 2);
    CHECK(notes_view_count(*state.catalog, NotesView::Items) == 2);  // the archived note's item is not open
    CHECK(notes_view_count(*state.catalog, NotesView::All) == 4);

    (void)handle_notes_panel_event(state, Event::Character('1'));
    CHECK(state.view == NotesView::Work);
    // The queue comes before the notes already started.
    REQUIRE(state.rows.size() == 2);
    CHECK(state.catalog->notes[state.rows[0].note].id == "grok");

    (void)handle_notes_panel_event(state, Event::Character('3'));
    CHECK(state.view == NotesView::Items);
    REQUIRE(state.rows.size() == 2);
    CHECK(state.rows[1].item->text == "Add the tests for it");
    CHECK(state.rows[1].item->line == 11);  // a line of the file

    (void)handle_notes_panel_event(state, Event::TabReverse);
    CHECK(state.view == NotesView::Open);
}

TEST_CASE("Notes panel: actions carry the note and, for items, the line", "[notes][notes_panel]") {
    auto state = opened();
    auto result = handle_notes_panel_event(state, Event::Return);
    CHECK(result.action == NotesAction::Open);
    REQUIRE(result.note.has_value());
    CHECK(result.note->id == "grok");
    CHECK_FALSE(result.line.has_value());

    (void)handle_notes_panel_event(state, Event::ArrowDown);
    CHECK(handle_notes_panel_event(state, Event::Character('q')).note->id == "quota");
    CHECK(handle_notes_panel_event(state, Event::Character('q')).action == NotesAction::ToggleQueued);
    CHECK(handle_notes_panel_event(state, Event::Character('d')).action == NotesAction::ToggleDone);
    CHECK(handle_notes_panel_event(state, Event::Character('x')).action == NotesAction::ToggleArchive);
    CHECK(handle_notes_panel_event(state, Event::Character('e')).action == NotesAction::Edit);
    CHECK(handle_notes_panel_event(state, Event::Character('p')).action == NotesAction::Mention);
    CHECK(handle_notes_panel_event(state, Event::Character('n')).action == NotesAction::New);
    CHECK(handle_notes_panel_event(state, Event::Character('i')).action == NotesAction::Import);
    CHECK(handle_notes_panel_event(state, Event::Character('I')).action == NotesAction::ImportItems);
    CHECK(handle_notes_panel_event(state, Event::Character('W')).action == NotesAction::ToggleWork);
    CHECK(handle_notes_panel_event(state, Event::Character('U')).action == NotesAction::StartUntil);

    (void)handle_notes_panel_event(state, Event::Character('3'));
    (void)handle_notes_panel_event(state, Event::ArrowDown);
    result = handle_notes_panel_event(state, Event::Character(' '));
    CHECK(result.action == NotesAction::CompleteItem);
    CHECK(result.line == std::optional<std::size_t>(11));

    // Keys the panel does not use never reach the prompt.
    CHECK(handle_notes_panel_event(state, Event::Character('z')).handled);
}

TEST_CASE("Notes panel: removing asks first", "[notes][notes_panel]") {
    auto state = opened();
    CHECK(handle_notes_panel_event(state, Event::Delete).action == NotesAction::None);
    CHECK(state.mode == NotesPanelMode::ConfirmRemove);
    CHECK(handle_notes_panel_event(state, Event::Character('n')).action == NotesAction::None);
    CHECK(state.mode == NotesPanelMode::Browse);

    (void)handle_notes_panel_event(state, Event::Delete);
    const auto result = handle_notes_panel_event(state, Event::Character('y'));
    CHECK(result.action == NotesAction::Remove);
    CHECK(result.note->id == "grok");
}

TEST_CASE("Notes panel: filtering, accents included", "[notes][notes_panel]") {
    auto state = opened();
    (void)handle_notes_panel_event(state, Event::Character('/'));
    for (const char* ch : {"q", "u", "o"}) (void)handle_notes_panel_event(state, Event::Character(ch));
    REQUIRE(state.rows.size() == 1);
    CHECK(selected_note(state)->id == "quota");
    (void)handle_notes_panel_event(state, Event::Backspace);
    (void)handle_notes_panel_event(state, Event::Character("è"));
    CHECK(state.query == "què");
    CHECK(state.rows.empty());
    (void)handle_notes_panel_event(state, Event::Escape);
    CHECK(state.query.empty());
    CHECK(state.rows.size() == 2);
    CHECK(state.active);
    (void)handle_notes_panel_event(state, Event::Escape);
    CHECK_FALSE(state.active);
}

TEST_CASE("Notes panel: saving an answer picks it from a list", "[notes][notes_panel]") {
    auto empty = opened();
    CHECK(handle_notes_panel_event(empty, Event::Character('a')).action == NotesAction::None);
    CHECK_THAT(empty.status_message, ContainsSubstring("no answer"));

    auto state = opened({{.prompt = "second question", .answer = "second answer", .turn = 2},
                         {.prompt = "first question", .answer = "first answer", .turn = 1}});
    (void)handle_notes_panel_event(state, Event::Character('a'));
    CHECK(state.mode == NotesPanelMode::Answers);
    CHECK_THAT(render(state), ContainsSubstring("second question"));
    (void)handle_notes_panel_event(state, Event::ArrowDown);
    const auto result = handle_notes_panel_event(state, Event::Return);
    CHECK(result.action == NotesAction::SaveAnswer);
    CHECK(result.answer_index == 1);
    CHECK(state.mode == NotesPanelMode::Browse);
}

TEST_CASE("Notes panel: a reload keeps the cursor on the same note", "[notes][notes_panel]") {
    auto state = opened();
    (void)handle_notes_panel_event(state, Event::ArrowDown);
    CHECK(selected_note(state)->id == "quota");
    auto changed = catalog();
    std::swap(changed.notes[0], changed.notes[1]);
    std::swap(changed.items[0], changed.items[1]);
    reload_notes_panel(state, std::move(changed));
    CHECK(selected_note(state)->id == "quota");
    CHECK(state.selected == 0);
}

TEST_CASE("Notes panel: drawing", "[notes][notes_panel]") {
    auto state = opened();
    state.work_status = "⚙ Work mode on · 1 fork working";
    state.fork_states = {{"f1", core::work::WorkForkState::Delivered}};
    const auto screen = render(state);
    CHECK_THAT(screen, ContainsSubstring("NOTES"));
    CHECK_THAT(screen, ContainsSubstring("Open 2"));
    CHECK_THAT(screen, ContainsSubstring("Work 2"));
    CHECK_THAT(screen, ContainsSubstring("Grok adapter"));
    CHECK_THAT(screen, ContainsSubstring("Write the client code"));  // preview
    CHECK_THAT(screen, ContainsSubstring("Work mode on"));

    NotesPanelState empty;
    open_notes_panel(empty, {}, "/repo/.filo/notes", {});
    CHECK_THAT(render(empty), ContainsSubstring("No notes yet"));
}

TEST_CASE("Notes panel: a file dropped on it is imported, never typed as keys", "[notes][notes_panel]") {
    const auto dir = std::filesystem::temp_directory_path() / std::format("filo-drop-{}", ::getpid());
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "My plan.md") << "# Plan\n";
    const auto paste = [](NotesPanelState& state, std::string_view text) {
        NotesPanelEventResult last;
        (void)handle_notes_panel_event(state, ftxui::Event::Special("\x1B[200~"));
        for (const char c : text) {
            last = handle_notes_panel_event(state, c == '\n' ? ftxui::Event::Return
                                                             : ftxui::Event::Character(std::string(1, c)));
            CHECK(last.action == NotesAction::None);
        }
        return handle_notes_panel_event(state, ftxui::Event::Special("\x1B[201~"));
    };

    auto state = opened();
    // The terminal escapes the space; 'x' or 'q' in a path archive or queue nothing.
    const auto dropped = paste(state, (dir / "My\\ plan.md").string());
    REQUIRE(dropped.action == NotesAction::ImportDropped);
    REQUIRE(dropped.paths.size() == 1);
    CHECK(dropped.paths[0].filename() == "My plan.md");

    const auto prose = paste(state, "not a path, x q d");
    CHECK(prose.action == NotesAction::None);
    CHECK_THAT(state.status_message, ContainsSubstring("Drop Markdown"));

    state.mode = NotesPanelMode::Filter;
    (void)paste(state, "grok");
    CHECK(state.query == "grok");

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("Notes panel: Ctrl+C closes it from any mode", "[notes][notes_panel]") {
    for (const auto mode : {NotesPanelMode::Browse, NotesPanelMode::Filter, NotesPanelMode::Answers,
                            NotesPanelMode::ConfirmRemove}) {
        auto state = opened();
        state.mode = mode;
        const auto result = handle_notes_panel_event(state, Event::Character('\x03'));
        CHECK(result.action == NotesAction::Close);
        CHECK_FALSE(state.active);
    }
}

TEST_CASE("Notes panel: a delivered fork's note can be opened and landed", "[notes][notes_panel]") {
    auto state = opened();
    state.fork_states = {{"f1", core::work::WorkForkState::Delivered}};
    state.view = NotesView::All;
    refresh_notes_rows(state);
    select_notes_panel_note(state, "shipped");
    REQUIRE(selected_note(state)->id == "shipped");

    const auto open = handle_notes_panel_event(state, Event::Character('f'));
    CHECK(open.action == NotesAction::OpenThread);
    CHECK(open.forks == std::vector<std::string>{"f1"});
    const auto land = handle_notes_panel_event(state, Event::Character('L'));
    CHECK(land.action == NotesAction::LandForks);
    CHECK(land.forks == std::vector<std::string>{"f1"});
    CHECK_THAT(render(state), ContainsSubstring("delivered"));

    // Once landed it says so.
    state.fork_states = {{"f1", core::work::WorkForkState::Landed}};
    CHECK(handle_notes_panel_event(state, Event::Character('L')).action == NotesAction::None);
    CHECK(state.status_message == "Already landed.");
    CHECK_THAT(render(state), ContainsSubstring("landed"));

    // A fork still working has nothing to land yet.
    state.fork_states = {{"f1", core::work::WorkForkState::Working}};
    CHECK(handle_notes_panel_event(state, Event::Character('L')).action == NotesAction::None);
    CHECK_THAT(state.status_message, ContainsSubstring("Nothing to land"));

    // A note work mode never started has no fork to open.
    select_notes_panel_note(state, "quota");
    CHECK(handle_notes_panel_event(state, Event::Character('f')).action == NotesAction::None);
}

TEST_CASE("Notes panel: ? lists every key; a marker shows as its fork's state", "[notes][notes_panel]") {
    auto state = opened();
    (void)handle_notes_panel_event(state, Event::Character('?'));
    CHECK(state.show_keys);
    CHECK_THAT(render(state), ContainsSubstring("land delivered work"));
    (void)handle_notes_panel_event(state, Event::Escape);
    CHECK_FALSE(state.show_keys);
    CHECK(state.active);

    NotesCatalog marked;
    marked.notes = {note("week", "Week", "- [ ] One <!-- filo:fork=f9 -->\n- [ ] Two")};
    marked.items = {core::notes::open_items(marked.notes[0].body)};
    open_notes_panel(state, std::move(marked), "/repo/.filo/notes", {});
    state.fork_states = {{"f9", core::work::WorkForkState::Working}};
    const auto screen = render(state);
    CHECK_THAT(screen, !ContainsSubstring("filo:fork"));
    CHECK_THAT(screen, ContainsSubstring("⚙ working"));
    CHECK_THAT(screen, ContainsSubstring("0/2 delivered"));
}

TEST_CASE("Notes panel: a file dropped on the Queue view is queued", "[notes][notes_panel]") {
    const auto dir = std::filesystem::temp_directory_path() / std::format("filo-drop-q-{}", ::getpid());
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "feature.md") << "# Feature\n";
    auto state = opened();
    state.view = NotesView::Work;
    (void)handle_notes_panel_event(state, Event::Special("\x1B[200~"));
    for (const char c : (dir / "feature.md").string()) {
        (void)handle_notes_panel_event(state, Event::Character(std::string(1, c)));
    }
    const auto dropped = handle_notes_panel_event(state, Event::Special("\x1B[201~"));
    CHECK(dropped.action == NotesAction::ImportDropped);
    CHECK(dropped.queue);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("Notes panel: a list whose items all delivered stays in the queue", "[notes][notes_panel]") {
    NotesCatalog done;
    done.notes = {note("week", "Week", "- [x] One <!-- filo:fork=f1 -->\n- [x] Two <!-- filo:fork=f2 -->",
                       NoteStatus::Done)};
    done.items = {core::notes::open_items(done.notes[0].body)};
    NotesPanelState state;
    state.view = NotesView::Work;
    open_notes_panel(state, std::move(done), "/repo/.filo/notes", {});
    state.fork_states = {{"f1", core::work::WorkForkState::Delivered}, {"f2", core::work::WorkForkState::Delivered}};
    REQUIRE(state.rows.size() == 1);
    CHECK_THAT(render(state), ContainsSubstring("2/2 delivered"));
    const auto land = handle_notes_panel_event(state, Event::Character('L'));
    CHECK(land.action == NotesAction::LandForks);
    CHECK(land.forks == std::vector<std::string>{"f1", "f2"});
}

TEST_CASE("Notes panel: y removes the note it asked about, even after a refresh", "[notes][notes_panel]") {
    auto state = opened();
    select_notes_panel_note(state, "quota");
    (void)handle_notes_panel_event(state, Event::Delete);
    REQUIRE(state.mode == NotesPanelMode::ConfirmRemove);
    select_notes_panel_note(state, "grok");  // a refresh moved the cursor
    const auto removed = handle_notes_panel_event(state, Event::Character('y'));
    REQUIRE(removed.action == NotesAction::Remove);
    CHECK(removed.note->id == "quota");
}

TEST_CASE("Notes panel: it opens on the queue, the first view", "[notes][notes_panel]") {
    NotesPanelState state;
    open_notes_panel(state, catalog(), "/repo/.filo/notes", {});
    CHECK(state.view == NotesView::Work);
    CHECK(selected_note(state)->id == "grok");
    (void)handle_notes_panel_event(state, Event::Character('1'));
    CHECK(state.view == NotesView::Work);
    (void)handle_notes_panel_event(state, Event::Tab);
    CHECK(state.view == NotesView::Open);
}

TEST_CASE("Notes panel: the Work view lists what waits, what runs and the model's forks", "[notes][notes_panel]") {
    NotesPanelState state;
    open_notes_panel(state, catalog(), "/repo/.filo/notes", {});
    REQUIRE(state.view == NotesView::Work);
    refresh_notes_activity(state, {
        WorkActivity{.kind = WorkActivity::Kind::Running, .thread_id = "t-run", .label = "Refactor routing"},
        WorkActivity{.kind = WorkActivity::Kind::Fork, .thread_id = "f-model", .label = "PR for mlx",
                     .state = core::work::WorkForkState::Delivered},
        WorkActivity{.kind = WorkActivity::Kind::Waiting, .thread_id = "t-ask", .label = "Deploy script"},
    });
    // Waiting first, then the notes (queued first), the running threads, the forks.
    REQUIRE(state.rows.size() == 5);
    CHECK(state.activity[*state.rows[0].activity].thread_id == "t-ask");
    CHECK(state.catalog->notes[state.rows[1].note].id == "grok");
    CHECK(state.activity[*state.rows[3].activity].thread_id == "t-run");
    CHECK(state.activity[*state.rows[4].activity].thread_id == "f-model");
    const auto screen = render(state);
    CHECK_THAT(screen, ContainsSubstring("Work 5"));
    CHECK_THAT(screen, ContainsSubstring("waiting for you"));

    // The cursor stayed on the note it was on; the waiting thread is first.
    CHECK(selected_note(state)->id == "grok");
    state.selected = 0;
    // Enter shows the waiting thread; note keys do not act on it.
    const auto show = handle_notes_panel_event(state, Event::Return);
    CHECK(show.action == NotesAction::OpenThread);
    CHECK(show.forks == std::vector<std::string>{"t-ask"});
    CHECK(handle_notes_panel_event(state, Event::Character('x')).action == NotesAction::None);
    CHECK_THAT(state.status_message, ContainsSubstring("not a note"));

    // A delivered fork of the model lands with L.
    state.selected = 4;
    const auto land = handle_notes_panel_event(state, Event::Character('L'));
    CHECK(land.action == NotesAction::LandForks);
    CHECK(land.forks == std::vector<std::string>{"f-model"});

    // A refresh keeps the cursor on the same row, wherever it moved.
    refresh_notes_activity(state, {
        WorkActivity{.kind = WorkActivity::Kind::Fork, .thread_id = "f-model", .label = "PR for mlx",
                     .state = core::work::WorkForkState::Delivered},
    });
    CHECK(selected_activity(state)->thread_id == "f-model");
}
