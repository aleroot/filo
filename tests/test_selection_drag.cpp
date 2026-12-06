#include <catch2/catch_test_macros.hpp>

#include "tui/SelectionDragTracker.hpp"

#include <ftxui/component/event.hpp>
#include <ftxui/component/mouse.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/dom/node.hpp>
#include <ftxui/dom/selection.hpp>
#include <ftxui/screen/screen.hpp>

namespace {

ftxui::Event left_mouse(ftxui::Mouse::Motion motion, int x, int y) {
    ftxui::Mouse mouse;
    mouse.button = ftxui::Mouse::Left;
    mouse.motion = motion;
    mouse.x = x;
    mouse.y = y;
    return ftxui::Event::Mouse("", mouse);
}

ftxui::Event bare_mouse(ftxui::Mouse::Motion motion, int x, int y) {
    ftxui::Mouse mouse;
    mouse.button = ftxui::Mouse::None;
    mouse.motion = motion;
    mouse.x = x;
    mouse.y = y;
    return ftxui::Event::Mouse("", mouse);
}

} // namespace

TEST_CASE("A one-cell selection holds the character under the pointer",
          "[tui][selection][regression]") {
    // Why a plain click must not reach the clipboard: FTXUI finalises a
    // selection on every left release, even one that never moved, and the
    // selection it builds from that single cell is the character drawn there.
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(40),
                                        ftxui::Dimension::Fixed(3));
    auto document = ftxui::text("SELECTABLE_REPLY_TEXT");

    ftxui::Selection one_cell(3, 0, 3, 0);
    ftxui::Render(screen, document.get(), one_cell);
    CHECK(one_cell.GetParts() == "E");

    ftxui::Selection dragged(0, 0, 5, 0);
    ftxui::Render(screen, document.get(), dragged);
    CHECK(dragged.GetParts() == "SELECT");
}

TEST_CASE("A click is not a selection", "[tui][selection][regression]") {
    tui::SelectionDragTracker tracker;

    tracker.observe(left_mouse(ftxui::Mouse::Pressed, 12, 4));
    CHECK_FALSE(tracker.dragged());

    // The terminal can report motion between the press and the release; on the
    // same cell it is still a click.
    tracker.observe(left_mouse(ftxui::Mouse::Moved, 12, 4));
    CHECK_FALSE(tracker.dragged());

    tracker.observe(left_mouse(ftxui::Mouse::Released, 12, 4));
    CHECK_FALSE(tracker.dragged());
}

TEST_CASE("A drag that leaves its first cell is a selection", "[tui][selection]") {
    tui::SelectionDragTracker tracker;

    tracker.observe(left_mouse(ftxui::Mouse::Pressed, 12, 4));
    tracker.observe(left_mouse(ftxui::Mouse::Moved, 13, 4));
    CHECK(tracker.dragged());

    // The selection-change callback runs after the release has been dispatched,
    // so the release must not undo what the drag established.
    tracker.observe(left_mouse(ftxui::Mouse::Released, 20, 6));
    CHECK(tracker.dragged());

    // The next press starts over: a click after a drag copies nothing again.
    tracker.observe(left_mouse(ftxui::Mouse::Pressed, 2, 2));
    CHECK_FALSE(tracker.dragged());
}

TEST_CASE("A drag is tracked across lines and in both directions", "[tui][selection]") {
    tui::SelectionDragTracker tracker;

    tracker.observe(left_mouse(ftxui::Mouse::Pressed, 30, 2));
    tracker.observe(left_mouse(ftxui::Mouse::Moved, 30, 3));
    CHECK(tracker.dragged());

    tracker.observe(left_mouse(ftxui::Mouse::Released, 30, 3));
    tracker.observe(left_mouse(ftxui::Mouse::Pressed, 30, 3));
    CHECK_FALSE(tracker.dragged());
    tracker.observe(left_mouse(ftxui::Mouse::Moved, 29, 3));
    CHECK(tracker.dragged());
}

TEST_CASE("Motion without a pressed button is not a drag", "[tui][selection]") {
    tui::SelectionDragTracker tracker;

    // Bare motion (the terminal reports it with no button) never selects.
    tracker.observe(bare_mouse(ftxui::Mouse::Moved, 40, 9));
    CHECK_FALSE(tracker.dragged());

    // Neither does motion after a press whose release was never seen — say the
    // transcript consumed it — once another press has started over.
    tracker.observe(left_mouse(ftxui::Mouse::Pressed, 5, 5));
    tracker.observe(left_mouse(ftxui::Mouse::Moved, 9, 5));
    CHECK(tracker.dragged());
    tracker.observe(left_mouse(ftxui::Mouse::Released, 9, 5));
    tracker.observe(left_mouse(ftxui::Mouse::Pressed, 5, 5));
    tracker.observe(bare_mouse(ftxui::Mouse::Moved, 40, 9));
    CHECK_FALSE(tracker.dragged());

    // Keys and redraw notifications are not mouse input at all.
    tracker.observe(ftxui::Event::Character('x'));
    tracker.observe(ftxui::Event::Custom);
    CHECK_FALSE(tracker.dragged());
}
