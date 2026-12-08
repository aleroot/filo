#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <ftxui/screen/box.hpp>
#include <ftxui/screen/color.hpp>
#include <ftxui/screen/screen.hpp>

namespace tui {

/// A drawn region kept between frames, at under half the memory of an
/// ftxui::Screen (20 bytes a cell instead of 48: glyphs are interned, ASCII
/// is stored inline).
///
/// Draw into a canvas from make_canvas(), then capture() it. The canvas marks
/// every cell as untouched, so the raster remembers exactly what the element
/// drew; layer_onto() then writes only that over a target, the way drawing
/// the element there would: parents' backgrounds and styles show through
/// where the element drew nothing. Filo draws no translucent colours, so a
/// colour the element set replaces the one under it.
class CellRaster final {
public:
    /// A screen of @p width x @p height whose cells are all untouched.
    [[nodiscard]] static ftxui::Screen make_canvas(int width, int height);

    /// Keeps what was drawn on @p canvas (made by make_canvas).
    void capture(const ftxui::Screen& canvas);

    /// Lays the kept cells over @p target with the raster's top-left cell at
    /// (@p left, @p top), writing only cells inside @p clip.
    void layer_onto(ftxui::Screen& target, int left, int top, const ftxui::Box& clip) const;

    [[nodiscard]] int width() const noexcept { return width_; }
    [[nodiscard]] int height() const noexcept { return height_; }
    [[nodiscard]] std::size_t cell_count() const noexcept { return cells_.size(); }

private:
    struct Cell {
        std::uint32_t glyph = 0;     // see glyph encoding in the .cpp
        ftxui::Color foreground;
        ftxui::Color background;
        std::uint16_t flags = 0;
        std::uint8_t hyperlink = 0;  // 1-based index into hyperlinks_
    };

    [[nodiscard]] const std::string& glyph_text(std::uint32_t glyph) const;

    int width_ = 0;
    int height_ = 0;
    std::vector<Cell> cells_;
    std::vector<std::string> glyphs_;      // non-ASCII glyphs
    std::vector<std::string> hyperlinks_;
};

} // namespace tui
