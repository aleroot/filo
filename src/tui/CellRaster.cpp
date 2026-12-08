#include "CellRaster.hpp"

#include <algorithm>
#include <array>
#include <unordered_map>

namespace tui {
namespace {

// A cell of a canvas the element did not draw on.
const std::string kUntouchedCharacter = "\x01";
const ftxui::Color kUntouchedForeground = ftxui::Color::RGB(1, 2, 3);
const ftxui::Color kUntouchedBackground = ftxui::Color::RGB(3, 2, 1);

// Glyph encoding: kNoGlyph = untouched, kEmptyGlyph = "" (the cell after a
// wide character), 1..127 = that ASCII character, kFirstTableGlyph + i =
// glyphs_[i].
constexpr std::uint32_t kNoGlyph = 0;
constexpr std::uint32_t kEmptyGlyph = 128;
constexpr std::uint32_t kFirstTableGlyph = 129;

enum Flag : std::uint16_t {
    kBlink = 1 << 0,
    kBold = 1 << 1,
    kDim = 1 << 2,
    kItalic = 1 << 3,
    kInverted = 1 << 4,
    kUnderlined = 1 << 5,
    kUnderlinedDouble = 1 << 6,
    kStrikethrough = 1 << 7,
    kAutomerge = 1 << 8,
    kHasForeground = 1 << 9,
    kHasBackground = 1 << 10,
};

const std::array<std::string, 128>& ascii_strings() {
    static const auto table = [] {
        std::array<std::string, 128> strings;
        for (std::size_t i = 0; i < strings.size(); ++i) {
            strings[i] = std::string(1, static_cast<char>(i));
        }
        return strings;
    }();
    return table;
}

const std::string kEmpty;

} // namespace

ftxui::Screen CellRaster::make_canvas(int width, int height) {
    ftxui::Screen canvas(std::max(width, 0), std::max(height, 0));
    for (int y = 0; y < canvas.dimy(); ++y) {
        for (int x = 0; x < canvas.dimx(); ++x) {
            auto& cell = canvas.CellAt(x, y);
            cell.character = kUntouchedCharacter;
            cell.foreground_color = kUntouchedForeground;
            cell.background_color = kUntouchedBackground;
        }
    }
    return canvas;
}

void CellRaster::capture(const ftxui::Screen& canvas) {
    width_ = canvas.dimx();
    height_ = canvas.dimy();
    cells_.assign(static_cast<std::size_t>(width_) * static_cast<std::size_t>(height_), Cell{});
    glyphs_.clear();
    hyperlinks_.clear();
    std::unordered_map<std::string, std::uint32_t> glyph_index;
    std::unordered_map<std::uint8_t, std::uint8_t> link_index;

    for (int y = 0; y < height_; ++y) {
        for (int x = 0; x < width_; ++x) {
            const auto& source = canvas.CellAt(x, y);
            auto& cell = cells_[static_cast<std::size_t>(y) * width_ + x];
            const auto& text = source.character;
            if (text == kUntouchedCharacter) {
                cell.glyph = kNoGlyph;
            } else if (text.empty()) {
                cell.glyph = kEmptyGlyph;
            } else if (text.size() == 1 && static_cast<unsigned char>(text[0]) < 128) {
                cell.glyph = static_cast<unsigned char>(text[0]);
            } else {
                auto [found, inserted] = glyph_index.try_emplace(
                    text, kFirstTableGlyph + static_cast<std::uint32_t>(glyphs_.size()));
                if (inserted) glyphs_.push_back(text);
                cell.glyph = found->second;
            }
            std::uint16_t flags = 0;
            if (source.blink) flags |= kBlink;
            if (source.bold) flags |= kBold;
            if (source.dim) flags |= kDim;
            if (source.italic) flags |= kItalic;
            if (source.inverted) flags |= kInverted;
            if (source.underlined) flags |= kUnderlined;
            if (source.underlined_double) flags |= kUnderlinedDouble;
            if (source.strikethrough) flags |= kStrikethrough;
            if (source.automerge) flags |= kAutomerge;
            if (source.foreground_color != kUntouchedForeground) {
                flags |= kHasForeground;
                cell.foreground = source.foreground_color;
            }
            if (source.background_color != kUntouchedBackground) {
                flags |= kHasBackground;
                cell.background = source.background_color;
            }
            cell.flags = flags;
            if (source.hyperlink != 0) {
                auto [found, inserted] = link_index.try_emplace(
                    source.hyperlink, static_cast<std::uint8_t>(hyperlinks_.size() + 1));
                if (inserted) hyperlinks_.push_back(canvas.Hyperlink(source.hyperlink));
                cell.hyperlink = found->second;
            }
        }
    }
}

const std::string& CellRaster::glyph_text(std::uint32_t glyph) const {
    if (glyph == kEmptyGlyph) return kEmpty;
    if (glyph < 128) return ascii_strings()[glyph];
    return glyphs_[glyph - kFirstTableGlyph];
}

void CellRaster::layer_onto(ftxui::Screen& target,
                            int left,
                            int top,
                            const ftxui::Box& clip) const {
    const int x_begin = std::max({left, clip.x_min, 0});
    const int x_end = std::min({left + width_ - 1, clip.x_max, target.dimx() - 1});
    const int y_begin = std::max({top, clip.y_min, 0});
    const int y_end = std::min({top + height_ - 1, clip.y_max, target.dimy() - 1});
    for (int y = y_begin; y <= y_end; ++y) {
        const Cell* row = cells_.data() + static_cast<std::size_t>(y - top) * width_;
        for (int x = x_begin; x <= x_end; ++x) {
            const Cell& cell = row[x - left];
            auto& out = target.CellAt(x, y);
            if (cell.glyph != kNoGlyph) out.character = glyph_text(cell.glyph);
            if (cell.flags & kHasForeground) out.foreground_color = cell.foreground;
            if (cell.flags & kHasBackground) out.background_color = cell.background;
            if (cell.flags & kBlink) out.blink = true;
            if (cell.flags & kBold) out.bold = true;
            if (cell.flags & kDim) out.dim = true;
            if (cell.flags & kItalic) out.italic = true;
            if (cell.flags & kInverted) out.inverted = !out.inverted;
            if (cell.flags & kUnderlined) out.underlined = true;
            if (cell.flags & kUnderlinedDouble) out.underlined_double = true;
            if (cell.flags & kStrikethrough) out.strikethrough = true;
            if (cell.flags & kAutomerge) out.automerge = true;
            if (cell.hyperlink != 0) {
                out.hyperlink = target.RegisterHyperlink(hyperlinks_[cell.hyperlink - 1]);
            }
        }
    }
}

} // namespace tui
