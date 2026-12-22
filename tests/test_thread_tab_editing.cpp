#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "tui/InlineLineEdit.hpp"
#include "tui/PromptComponents.hpp"
#include "tui/ThreadTabGestures.hpp"

#include <ftxui/component/event.hpp>
#include <ftxui/component/mouse.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/screen.hpp>

#include <chrono>
#include <string>
#include <vector>

using namespace std::chrono_literals;
using ftxui::Event;
using tui::InlineEditResult;

namespace {

InlineEditResult type(tui::InlineLineEdit& edit, std::string_view text) {
    auto result = InlineEditResult::Ignored;
    std::size_t at = 0;
    while (at < text.size()) {
        std::size_t end = at + 1;
        while (end < text.size() && (static_cast<unsigned char>(text[end]) & 0xC0) == 0x80) ++end;
        result = tui::handle_inline_edit_event(edit, Event::Character(std::string(text.substr(at, end - at))));
        at = end;
    }
    return result;
}

ftxui::Mouse press(ftxui::Mouse::Button button, bool meta = false, bool control = false) {
    ftxui::Mouse mouse;
    mouse.button = button;
    mouse.motion = ftxui::Mouse::Pressed;
    mouse.meta = meta;
    mouse.control = control;
    return mouse;
}

std::string render_plain(ftxui::Element element, int width) {
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(width),
                                        ftxui::Dimension::Fit(element));
    ftxui::Render(screen, element);
    std::string out;
    for (int y = 0; y < screen.dimy(); ++y) {
        for (int x = 0; x < screen.dimx(); ++x) out += screen.at(x, y);
        out += '\n';
    }
    return out;
}

} // namespace

TEST_CASE("An inline name field opens selected, so typing replaces the name",
          "[tui][inline_edit]") {
    auto edit = tui::begin_inline_edit("filo");
    CHECK(edit.selected_all);
    CHECK(edit.cursor == 4);
    CHECK(type(edit, "api") == InlineEditResult::Edited);
    CHECK(edit.text == "api");
    CHECK_FALSE(edit.selected_all);
    CHECK(tui::handle_inline_edit_event(edit, Event::Return) == InlineEditResult::Commit);
}

TEST_CASE("Arrow keys keep the name and drop the selection at either end",
          "[tui][inline_edit]") {
    auto edit = tui::begin_inline_edit("filo");
    CHECK(tui::handle_inline_edit_event(edit, Event::ArrowLeft) == InlineEditResult::Edited);
    CHECK(edit.cursor == 0);
    CHECK(type(edit, ">") == InlineEditResult::Edited);
    CHECK(edit.text == ">filo");

    edit = tui::begin_inline_edit("filo");
    static_cast<void>(tui::handle_inline_edit_event(edit, Event::ArrowRight));
    static_cast<void>(type(edit, "!"));
    CHECK(edit.text == "filo!");

    static_cast<void>(tui::handle_inline_edit_event(edit, Event::Home));
    CHECK(edit.cursor == 0);
    static_cast<void>(tui::handle_inline_edit_event(edit, Event::End));
    CHECK(edit.cursor == edit.text.size());
}

TEST_CASE("Backspace and Delete remove whole characters, never half of one",
          "[tui][inline_edit]") {
    auto edit = tui::begin_inline_edit("caf\xc3\xa9 \xf0\x9f\x9a\x80");  // "café 🚀"
    static_cast<void>(tui::handle_inline_edit_event(edit, Event::ArrowRight));
    static_cast<void>(tui::handle_inline_edit_event(edit, Event::Backspace));
    CHECK(edit.text == "caf\xc3\xa9 ");
    static_cast<void>(tui::handle_inline_edit_event(edit, Event::ArrowLeft));
    static_cast<void>(tui::handle_inline_edit_event(edit, Event::ArrowLeft));
    CHECK(edit.cursor == 3);
    static_cast<void>(tui::handle_inline_edit_event(edit, Event::Delete));
    CHECK(edit.text == "caf ");

    // With the name selected, Backspace clears it: an empty name restores
    // the automatic one.
    edit = tui::begin_inline_edit("filo");
    static_cast<void>(tui::handle_inline_edit_event(edit, Event::Backspace));
    CHECK(edit.text.empty());
}

TEST_CASE("Ctrl+W, Ctrl+U and Ctrl+K delete a word, the start and the end",
          "[tui][inline_edit]") {
    auto edit = tui::begin_inline_edit("fix auth flow");
    static_cast<void>(tui::handle_inline_edit_event(edit, Event::End));
    static_cast<void>(tui::handle_inline_edit_event(edit, Event::CtrlW));
    CHECK(edit.text == "fix auth ");
    static_cast<void>(tui::handle_inline_edit_event(edit, Event::ArrowLeft));
    static_cast<void>(tui::handle_inline_edit_event(edit, Event::CtrlK));
    CHECK(edit.text == "fix auth");
    static_cast<void>(tui::handle_inline_edit_event(edit, Event::ArrowLeft));
    static_cast<void>(tui::handle_inline_edit_event(edit, Event::CtrlU));
    CHECK(edit.text == "h");
}

TEST_CASE("A name field refuses control characters and text past its limit",
          "[tui][inline_edit]") {
    auto edit = tui::begin_inline_edit("", 6);
    CHECK_FALSE(edit.selected_all);
    CHECK(tui::handle_inline_edit_event(edit, Event::Character("\t")) == InlineEditResult::Ignored);
    static_cast<void>(type(edit, "abcde\xc3\xa9"));  // é would need bytes 6-7
    CHECK(edit.text == "abcde");
    CHECK(tui::handle_inline_edit_event(edit, Event::Escape) == InlineEditResult::Cancel);

    // A longer name is kept whole, and a paste too long for the field leaves
    // the selected name in place.
    edit = tui::begin_inline_edit("ab\xc3\xa9", 3);
    CHECK(edit.text == "ab\xc3\xa9");
    CHECK(tui::handle_inline_edit_event(edit, Event::Character("toolong")) == InlineEditResult::Edited);
    CHECK(edit.text == "ab\xc3\xa9");
    CHECK(edit.selected_all);
}

TEST_CASE("An inline name field keeps its cursor in view", "[tui][inline_edit]") {
    auto edit = tui::begin_inline_edit("abcdefghijkl");
    static_cast<void>(tui::handle_inline_edit_event(edit, Event::End));
    const auto shown = render_plain(tui::render_inline_edit(edit, 6), 6);
    CHECK_THAT(shown, Catch::Matchers::ContainsSubstring("hijkl"));
    CHECK_THAT(shown, !Catch::Matchers::ContainsSubstring("abc"));

    // Text after the cursor is what gets clipped, never the text before it,
    // so a click lands where the cursor is drawn.
    edit = tui::begin_inline_edit("abcdefghij");
    tui::place_inline_edit_cursor(edit, 4, 5);
    CHECK(edit.cursor == 4);
    CHECK_THAT(render_plain(tui::render_inline_edit(edit, 5), 5),
               Catch::Matchers::StartsWith("abcde"));

    // A wide character under the cursor gets both of its cells.
    edit = tui::begin_inline_edit("ab\xe7\x95\x8c");  // "ab界"
    static_cast<void>(tui::handle_inline_edit_event(edit, Event::ArrowRight));
    static_cast<void>(tui::handle_inline_edit_event(edit, Event::ArrowLeft));
    const auto wide = render_plain(tui::render_inline_edit(edit, 3), 3);
    CHECK_THAT(wide, Catch::Matchers::StartsWith("b\xe7\x95\x8c"));
}

TEST_CASE("Two presses on one tab within the window rename it", "[tui][thread_tabs]") {
    tui::ThreadTabClickTracker clicks;
    const auto t0 = std::chrono::steady_clock::time_point{} + 10s;
    using tui::ThreadTabGesture;
    using ftxui::Mouse;
    CHECK(clicks.press("a", true, press(Mouse::Left), t0) == ThreadTabGesture::Select);
    CHECK(clicks.press("a", true, press(Mouse::Left), t0 + 300ms) == ThreadTabGesture::Rename);
    // The pair is spent: a third press starts over.
    CHECK(clicks.press("a", true, press(Mouse::Left), t0 + 500ms) == ThreadTabGesture::Select);
    CHECK(clicks.press("a", true, press(Mouse::Left), t0 + 1s) == ThreadTabGesture::Select);
    // Another tab, or the same one too late, is a plain click.
    CHECK(clicks.press("b", true, press(Mouse::Left), t0 + 1100ms) == ThreadTabGesture::Select);
    CHECK(clicks.press("b", true, press(Mouse::Left), t0 + 1600ms) == ThreadTabGesture::Select);
    // A press elsewhere in between breaks the pair.
    CHECK(clicks.press("a", true, press(Mouse::Left), t0 + 3s) == ThreadTabGesture::Select);
    clicks.forget();
    CHECK(clicks.press("a", true, press(Mouse::Left), t0 + 3100ms) == ThreadTabGesture::Select);
}

TEST_CASE("Clicking a hidden tab twice shows it and does not rename it",
          "[tui][thread_tabs][regression]") {
    tui::ThreadTabClickTracker clicks;
    const auto t0 = std::chrono::steady_clock::time_point{} + 10s;
    using tui::ThreadTabGesture;
    using ftxui::Mouse;
    // The first press switches to the tab; the second lands on it showing.
    CHECK(clicks.press("a", false, press(Mouse::Left), t0) == ThreadTabGesture::Select);
    CHECK(clicks.press("a", true, press(Mouse::Left), t0 + 200ms) == ThreadTabGesture::Select);
}

TEST_CASE("Two presses on different cells of a tab are two clicks",
          "[tui][thread_tabs][regression]") {
    tui::ThreadTabClickTracker clicks;
    const auto t0 = std::chrono::steady_clock::time_point{} + 10s;
    using tui::ThreadTabGesture;
    using ftxui::Mouse;
    auto first = press(Mouse::Left);
    first.x = 10;
    first.y = 3;
    auto far = first;
    far.x = 14;
    CHECK(clicks.press("a", true, first, t0) == ThreadTabGesture::Select);
    CHECK(clicks.press("a", true, far, t0 + 200ms) == ThreadTabGesture::Select);
    // A one-cell wobble still counts.
    auto near = far;
    near.x = 15;
    CHECK(clicks.press("a", true, near, t0 + 400ms) == ThreadTabGesture::Rename);
}

TEST_CASE("Modifier and right presses on a tab", "[tui][thread_tabs]") {
    tui::ThreadTabClickTracker clicks;
    const auto now = std::chrono::steady_clock::time_point{} + 10s;
    using tui::ThreadTabGesture;
    using ftxui::Mouse;
    CHECK(clicks.press("a", true, press(Mouse::Left, /*meta=*/true), now) == ThreadTabGesture::Rename);
    CHECK(clicks.press("a", true, press(Mouse::Right), now) == ThreadTabGesture::Menu);
    CHECK(clicks.press("a", true, press(Mouse::Left, false, /*control=*/true), now)
          == ThreadTabGesture::Menu);
    CHECK(clicks.press("a", true, press(Mouse::Middle), now) == ThreadTabGesture::None);
    auto released = press(Mouse::Left);
    released.motion = Mouse::Released;
    CHECK(clicks.press("a", true, released, now) == ThreadTabGesture::None);
}

TEST_CASE("The tab menu picks by key, skips a disabled Close and closes on Esc",
          "[tui][thread_tabs]") {
    tui::ThreadTabMenuState menu;
    tui::open_thread_tab_menu(menu, "abc", /*bookmarked=*/true, "busy");
    REQUIRE(menu.items.size() == 3);
    CHECK(menu.items[1].label == "Remove bookmark");
    CHECK_FALSE(menu.items[2].enabled);

    const ftxui::Box nowhere{0, -1, 0, -1};
    CHECK_FALSE(tui::handle_thread_tab_menu_event(menu, Event::Character('c'), nowhere, {}).chosen);
    CHECK(menu.active);
    static_cast<void>(tui::handle_thread_tab_menu_event(menu, Event::ArrowDown, nowhere, {}));
    static_cast<void>(tui::handle_thread_tab_menu_event(menu, Event::ArrowDown, nowhere, {}));
    CHECK(menu.selected == 0);  // wrapped past the disabled Close
    const auto picked = tui::handle_thread_tab_menu_event(menu, Event::Character('B'), nowhere, {});
    REQUIRE(picked.chosen);
    CHECK(*picked.chosen == tui::ThreadTabMenuAction::Bookmark);
    CHECK_FALSE(menu.active);

    tui::open_thread_tab_menu(menu, "abc", false, std::nullopt);
    CHECK(tui::handle_thread_tab_menu_event(menu, Event::Escape, nowhere, {}).consumed);
    CHECK_FALSE(menu.active);
}

TEST_CASE("A press outside the tab menu closes it and passes through",
          "[tui][thread_tabs]") {
    tui::ThreadTabMenuState menu;
    tui::open_thread_tab_menu(menu, "abc", false, std::nullopt);
    const ftxui::Box menu_box{10, 30, 2, 8};
    const std::vector<ftxui::Box> rows{{11, 29, 3, 3}, {11, 29, 4, 4}, {11, 29, 5, 5}};

    auto mouse = press(ftxui::Mouse::Left);
    mouse.x = 12;
    mouse.y = 5;
    const auto picked = tui::handle_thread_tab_menu_event(
        menu, Event::Mouse("", mouse), menu_box, rows);
    REQUIRE(picked.chosen);
    CHECK(*picked.chosen == tui::ThreadTabMenuAction::Close);

    tui::open_thread_tab_menu(menu, "abc", false, std::nullopt);
    mouse.x = 50;
    const auto outside = tui::handle_thread_tab_menu_event(
        menu, Event::Mouse("", mouse), menu_box, rows);
    CHECK_FALSE(outside.consumed);
    CHECK_FALSE(outside.chosen);
    CHECK_FALSE(menu.active);
}

TEST_CASE("A tab being renamed shows its field and the banner its keys",
          "[tui][thread_tabs][render]") {
    std::vector<tui::ThreadTab> tabs{
        {.label = "filo", .active = true, .rename = tui::begin_inline_edit("filo")},
        {.label = "other"},
    };
    auto banner = tui::render_startup_banner_panel(
        "provider", "model", 0, "", "", "", tabs, nullptr, {}, false, 0, {},
        "Enter save \xc2\xb7 Esc cancel");
    const auto shown = render_plain(banner, 140);
    CHECK_THAT(shown, Catch::Matchers::ContainsSubstring("filo"));
    CHECK_THAT(shown, Catch::Matchers::ContainsSubstring("other"));
    CHECK_THAT(shown, Catch::Matchers::ContainsSubstring("Esc cancel"));
}

TEST_CASE("A tab's name field is as wide as the name, within bounds",
          "[tui][thread_tabs][render]") {
    CHECK(tui::thread_tab_edit_width(tui::begin_inline_edit("filo"))
          == tui::kThreadTabEditMinWidth);
    CHECK(tui::thread_tab_edit_width(tui::begin_inline_edit("a name of twenty chars")) == 23);
    CHECK(tui::thread_tab_edit_width(tui::begin_inline_edit(std::string(60, 'x')))
          == tui::kThreadTabEditWidth);
}
