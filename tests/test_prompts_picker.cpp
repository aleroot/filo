#include "tui/PromptsPicker.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/screen.hpp>

#include <regex>
#include <string>
#include <vector>

using namespace tui;
using core::history::PromptHistoryEntry;
using core::history::PromptKind;
using ftxui::Event;
using Catch::Matchers::ContainsSubstring;

namespace {

PromptHistoryEntry sent(std::string text, std::string session, std::string workspace = "/here",
                        std::string parent = {}) {
    return PromptHistoryEntry{
        .text = std::move(text),
        .session_id = std::move(session),
        .workspace = std::move(workspace),
        .parent_session_id = std::move(parent),
        .recorded_at = "2026-12-14T04:00:00Z",
    };
}

/// Thread "cur" (with a fork), an older local thread, a thread elsewhere.
std::vector<PromptHistoryEntry> history() {
    return {
        sent("older local thread", "old"),
        sent("elsewhere thread", "far", "/there"),
        sent("refactor the parser", "cur"),
        sent("also add tests", "cur"),
        sent("try the streaming approach", "fork", "/here", "cur"),
        sent("ship it", "cur"),
    };
}

PromptsPickerState opened() {
    PromptsPickerState state;
    open_prompts_picker(state, history(), "cur", "/here");
    return state;
}

void press(PromptsPickerState& state, const Event& event) {
    static_cast<void>(handle_prompts_picker_event(state, event));
}

std::string selected_text(const PromptsPickerState& state) {
    const auto* entry = selected_prompt(state);
    return entry ? entry->text : std::string{};
}

std::string rendered(const PromptsPickerState& state) {
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(140), ftxui::Dimension::Fixed(30));
    ftxui::Render(screen, render_prompts_picker(state));
    // Without the colour escapes, which split a line between its cells.
    return std::regex_replace(screen.ToString(), std::regex("\x1b\\[[0-9;]*m"), "");
}

} // namespace

TEST_CASE("Prompts picker opens on the current thread, expanded", "[tui][prompts]") {
    const auto state = opened();
    REQUIRE(state.active);
    CHECK(selected_text(state) == "refactor the parser");
    // The thread, its follow-ups and its fork; the other local thread; the
    // heading; the thread from another workspace.
    REQUIRE(state.rows->size() == 7);
    CHECK((*state.rows)[0].expanded);
    CHECK((*state.rows)[2].guide.ends_with("\xe2\x94\x9c\xe2\x94\x80 "));      // ├─
    CHECK((*state.rows)[3].guide.ends_with("\xe2\x94\x94\xe2\x94\x80 "));      // └─
    CHECK((*state.rows)[5].is_heading());
}

TEST_CASE("Prompts picker folds threads with the arrow keys", "[tui][prompts]") {
    auto state = opened();
    // Left on an expanded thread collapses it.
    press(state, Event::ArrowLeft);
    CHECK_FALSE((*state.rows)[0].expanded);
    CHECK(state.rows->size() == 4);
    // Right expands it again, then steps onto its first follow-up.
    press(state, Event::ArrowRight);
    CHECK((*state.rows)[0].expanded);
    press(state, Event::ArrowRight);
    CHECK(selected_text(state) == "also add tests");
    // Left on a follow-up goes back to its thread.
    press(state, Event::ArrowLeft);
    CHECK(selected_text(state) == "refactor the parser");
}

TEST_CASE("Prompts picker skips the workspace heading and wraps", "[tui][prompts]") {
    auto state = opened();
    press(state, Event::ArrowUp);
    CHECK(selected_text(state) == "elsewhere thread");
    press(state, Event::ArrowUp);
    CHECK(selected_text(state) == "older local thread");
    press(state, Event::ArrowDown);
    press(state, Event::ArrowDown);
    CHECK(selected_text(state) == "refactor the parser");
}

TEST_CASE("Prompts picker reports the prompt an action is about", "[tui][prompts]") {
    auto state = opened();
    press(state, Event::ArrowDown);
    press(state, Event::ArrowDown);

    const auto use = handle_prompts_picker_event(state, Event::Return);
    CHECK(use.action == PromptsPickerAction::Use);
    REQUIRE(use.entry);
    CHECK(use.entry->text == "try the streaming approach");
    CHECK(use.index == 4);

    const auto remove = handle_prompts_picker_event(state, Event::Delete);
    CHECK(remove.action == PromptsPickerAction::Delete);
    CHECK(remove.index == 4);

    CHECK(handle_prompts_picker_event(state, Event::Escape).action == PromptsPickerAction::Close);
}

TEST_CASE("Prompts picker keeps its place after a delete", "[tui][prompts]") {
    auto state = opened();
    auto records = history();
    records.erase(records.begin() + 2);  // The current thread's first prompt.
    reload_prompts_picker(state, std::move(records));
    // Its first follow-up now starts the thread, still expanded.
    CHECK(selected_text(state) == "also add tests");
    CHECK((*state.rows)[0].expanded);
}

TEST_CASE("Prompts picker lists drafts and commands on Tab", "[tui][prompts]") {
    PromptsPickerState state;
    auto records = history();
    records.push_back(sent("/model", "cur"));
    auto stashed = sent("unfinished thought", "cur");
    stashed.kind = PromptKind::Draft;
    records.push_back(stashed);
    open_prompts_picker(state, records, "cur", "/here");
    const auto hidden = state.rows->size();

    press(state, Event::Tab);
    CHECK(state.show_all);
    CHECK(state.rows->size() == hidden + 2);
    // The cursor stays on the same prompt.
    CHECK(selected_text(state) == "refactor the parser");
}

TEST_CASE("Prompts picker draws the tree", "[tui][prompts]") {
    const auto screen = rendered(opened());
    CHECK_THAT(screen, ContainsSubstring("PROMPTS"));
    CHECK_THAT(screen, ContainsSubstring("3 threads"));
    CHECK_THAT(screen, ContainsSubstring("\xe2\x96\xbe refactor the parser"));     // ▾
    CHECK_THAT(screen, ContainsSubstring("\xe2\x91\x82 try the streaming approach"));  // ⑂
    CHECK_THAT(screen, ContainsSubstring("this thread"));
    CHECK_THAT(screen, ContainsSubstring("other workspaces"));
    CHECK_THAT(screen, ContainsSubstring("/there \xc2\xb7 "));  // Not padded.
    CHECK_THAT(screen, ContainsSubstring("PREVIEW"));
    CHECK_THAT(screen, ContainsSubstring("first prompt"));
}

TEST_CASE("Prompts picker explains an empty list", "[tui][prompts]") {
    PromptsPickerState state;
    open_prompts_picker(state, {sent("/help", "a")}, "a", "/here");
    CHECK_THAT(rendered(state), ContainsSubstring("Tab lists them"));
}

TEST_CASE("Bookmarked threads are starred, and * lists only them", "[tui][prompts_picker][bookmarks]") {
    PromptsPickerState state;
    open_prompts_picker(state, history(), "cur", "/here", {"old", "fork"});

    const auto all = rendered(state);
    CHECK_THAT(all, ContainsSubstring("\xe2\x98\x85 older local thread"));
    CHECK_THAT(all, ContainsSubstring("\xe2\x98\x85 try the streaming approach"));
    CHECK_FALSE(all.find("\xe2\x98\x85 refactor the parser") != std::string::npos);

    press(state, Event::Character('*'));
    CHECK(state.bookmarked_only);
    const auto only = rendered(state);
    CHECK_THAT(only, ContainsSubstring("bookmarked only"));
    CHECK_THAT(only, ContainsSubstring("older local thread"));
    // A bookmarked fork stands on its own when its parent is not bookmarked.
    CHECK_THAT(only, ContainsSubstring("try the streaming approach"));
    CHECK_FALSE(only.find("refactor the parser") != std::string::npos);
    CHECK_FALSE(only.find("elsewhere thread") != std::string::npos);

    // B asks to toggle the bookmark of the prompt's conversation.
    const auto toggled = handle_prompts_picker_event(state, Event::Character('B'));
    CHECK(toggled.action == PromptsPickerAction::ToggleBookmark);
    REQUIRE(toggled.entry);
    const auto session = toggled.entry->session_id;
    set_prompts_picker_bookmark(state, session, false);
    CHECK_FALSE(rendered(state).find(toggled.entry->text) != std::string::npos);

    press(state, Event::Character('*'));
    CHECK_THAT(rendered(state), ContainsSubstring("elsewhere thread"));
}

TEST_CASE("Listing only bookmarked threads with none says how to add one", "[tui][prompts_picker][bookmarks]") {
    auto state = opened();
    press(state, Event::Character('*'));
    CHECK_THAT(rendered(state), ContainsSubstring("No bookmarked thread"));
}

TEST_CASE("Only a separate /prompts word offers insertion inside a draft", "[tui][prompts]") {
    CHECK(inline_prompts_token("use /pro", 8) == "/pro");
    CHECK(inline_prompts_token("use\n/prompts here", 12) == "/prompts");
    CHECK(inline_prompts_token("/prompts first", 8) == "/prompts");
    CHECK(inline_prompts_token(" /prompts ", 9).empty());
    CHECK(inline_prompts_token("use /", 5).empty());
    CHECK(inline_prompts_token("use /model", 10).empty());
    CHECK(inline_prompts_token("use dir/prompts", 15).empty());
    CHECK(inline_prompts_token("use /prompts/file", 12).empty());
    CHECK(inline_prompts_token("use /prompts ", 13).empty());
}

TEST_CASE("Ctrl+T inserts verbatim at the cursor and leaves it after the selection", "[tui][prompts]") {
    auto state = opened();
    std::string draft = "Café []";
    int cursor = static_cast<int>(draft.size()) - 1;
    state.insert_selection(draft, cursor, "one\n二");
    CHECK(draft == "Café [one\n二]");
    CHECK(cursor == static_cast<int>(draft.size()) - 1);

    draft.clear();
    state.insert_selection(draft, cursor, "first");
    CHECK(draft == "first");
    CHECK(cursor == 5);
    state.insert_selection(draft, cursor, " second");
    CHECK(draft == "first second");
    CHECK(cursor == 12);
}

TEST_CASE("Inline history replaces only the active token on acceptance", "[tui][prompts]") {
    auto state = opened();
    std::string draft = "/prompts then /pro here";
    int cursor = 18;
    state.replace_token = inline_prompts_token(draft, cursor);
    REQUIRE(state.replace_token == "/pro");
    press(state, Event::ArrowDown);
    const auto use = handle_prompts_picker_event(state, Event::Return);
    REQUIRE(use.entry);
    state.insert_selection(draft, cursor, use.entry->text);
    CHECK(draft == "/prompts then also add tests here");
    CHECK(cursor == 28);
}
