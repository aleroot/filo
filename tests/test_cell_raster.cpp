#include <catch2/catch_test_macros.hpp>

#include "tui/CellRaster.hpp"

#include <ftxui/dom/elements.hpp>
#include <ftxui/dom/node.hpp>
#include <ftxui/screen/screen.hpp>

#include <string>

using namespace ftxui;

namespace {

Element sample() {
    return vbox({
               hbox({text("plain "), text("bold") | bold, text(" 漢字 "), text("🙂"),
                     text(" dim") | dim | italic}),
               hbox({text("red") | color(Color::Red), text(" on blue ") | bgcolor(Color::Blue),
                     text("inv") | inverted, text(" under") | underlined,
                     text(" strike") | strikethrough}),
               text("a link") | hyperlink("https://example.com"),
               separator(),
               hbox({text("tail "), filler(), text("right")}),
           })
        | border;
}

/// What a target looks like before the element is drawn on it.
void paint_under(Screen& screen) {
    for (int y = 0; y < screen.dimy(); ++y) {
        for (int x = 0; x < screen.dimx(); ++x) {
            auto& cell = screen.CellAt(x, y);
            cell.background_color = Color::RGB(10, 20, 30);
            cell.bold = (x + y) % 3 == 0;
            cell.inverted = (x + y) % 5 == 0;
            cell.character = (x % 7 == 0) ? "." : " ";
        }
    }
}

void require_same(const Screen& a, const Screen& b) {
    REQUIRE(a.ToString() == b.ToString());
    for (int y = 0; y < a.dimy(); ++y) {
        for (int x = 0; x < a.dimx(); ++x) {
            const auto& l = a.CellAt(x, y);
            const auto& r = b.CellAt(x, y);
            INFO(x << "," << y);
            REQUIRE(l.character == r.character);
            REQUIRE(l.automerge == r.automerge);
            REQUIRE(l.inverted == r.inverted);
            REQUIRE((l.hyperlink == 0) == (r.hyperlink == 0));
        }
    }
}

} // namespace

TEST_CASE("A captured raster lays down exactly what drawing the element does",
          "[tui][cell_raster]") {
    const int width = 40;
    auto element = sample();
    Render(*std::make_unique<Screen>(width, 9), element);  // lay out once
    const int height = 9;

    SECTION("on a cleared screen") {
        Screen direct(width, height);
        element->Render(direct);

        auto canvas = tui::CellRaster::make_canvas(width, height);
        element->Render(canvas);
        tui::CellRaster raster;
        raster.capture(canvas);
        Screen replayed(width, height);
        raster.layer_onto(replayed, 0, 0, Box{0, width - 1, 0, height - 1});
        require_same(replayed, direct);
    }

    SECTION("over what parents drew first") {
        Screen direct(width, height);
        paint_under(direct);
        element->Render(direct);

        auto canvas = tui::CellRaster::make_canvas(width, height);
        element->Render(canvas);
        tui::CellRaster raster;
        raster.capture(canvas);
        Screen replayed(width, height);
        paint_under(replayed);
        raster.layer_onto(replayed, 0, 0, Box{0, width - 1, 0, height - 1});
        require_same(replayed, direct);
    }

    SECTION("shifted and clipped") {
        auto canvas = tui::CellRaster::make_canvas(width, height);
        element->Render(canvas);
        tui::CellRaster raster;
        raster.capture(canvas);
        Screen target(width + 4, 5);
        raster.layer_onto(target, 2, -3, Box{0, width + 3, 0, 4});
        // Row 0 of the target shows row 3 of the raster, at column 2.
        Screen direct(width, height);
        element->Render(direct);
        for (int x = 0; x < width; ++x) {
            REQUIRE(target.CellAt(x + 2, 0).character == direct.CellAt(x, 3).character);
        }
        // Outside the raster nothing was written.
        REQUIRE(target.CellAt(0, 0).character == Screen(1, 1).CellAt(0, 0).character);
    }
}
