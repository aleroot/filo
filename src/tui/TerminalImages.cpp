#include "TerminalImages.hpp"

#include "DocumentImage.hpp"

#include "core/utils/Base64.hpp"

#include <ftxui/dom/node.hpp>
#include <ftxui/screen/cell.hpp>
#include <ftxui/screen/color.hpp>
#include <ftxui/screen/string.hpp>

#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <format>
#include <string_view>
#include <utility>
#include <vector>

namespace tui {
namespace {

using ftxui::Box;
using ftxui::Cell;
using ftxui::Color;
using ftxui::Screen;

/// kitty's row and column numbers, as combining marks after a placeholder
/// (rowcolumn-diacritics.txt, from kitty's graphics protocol): the nth mark
/// stands for n. A picture is at most this many cells a side.
constexpr std::array<char32_t, 297> kDiacritics = {
    0x305, 0x30D, 0x30E, 0x310, 0x312, 0x33D, 0x33E, 0x33F, 0x346, 0x34A,
    0x34B, 0x34C, 0x350, 0x351, 0x352, 0x357, 0x35B, 0x363, 0x364, 0x365,
    0x366, 0x367, 0x368, 0x369, 0x36A, 0x36B, 0x36C, 0x36D, 0x36E, 0x36F,
    0x483, 0x484, 0x485, 0x486, 0x487, 0x592, 0x593, 0x594, 0x595, 0x597,
    0x598, 0x599, 0x59C, 0x59D, 0x59E, 0x59F, 0x5A0, 0x5A1, 0x5A8, 0x5A9,
    0x5AB, 0x5AC, 0x5AF, 0x5C4, 0x610, 0x611, 0x612, 0x613, 0x614, 0x615,
    0x616, 0x617, 0x657, 0x658, 0x659, 0x65A, 0x65B, 0x65D, 0x65E, 0x6D6,
    0x6D7, 0x6D8, 0x6D9, 0x6DA, 0x6DB, 0x6DC, 0x6DF, 0x6E0, 0x6E1, 0x6E2,
    0x6E4, 0x6E7, 0x6E8, 0x6EB, 0x6EC, 0x730, 0x732, 0x733, 0x735, 0x736,
    0x73A, 0x73D, 0x73F, 0x740, 0x741, 0x743, 0x745, 0x747, 0x749, 0x74A,
    0x7EB, 0x7EC, 0x7ED, 0x7EE, 0x7EF, 0x7F0, 0x7F1, 0x7F3, 0x816, 0x817,
    0x818, 0x819, 0x81B, 0x81C, 0x81D, 0x81E, 0x81F, 0x820, 0x821, 0x822,
    0x823, 0x825, 0x826, 0x827, 0x829, 0x82A, 0x82B, 0x82C, 0x82D, 0x951,
    0x953, 0x954, 0xF82, 0xF83, 0xF86, 0xF87, 0x135D, 0x135E, 0x135F, 0x17DD,
    0x193A, 0x1A17, 0x1A75, 0x1A76, 0x1A77, 0x1A78, 0x1A79, 0x1A7A, 0x1A7B, 0x1A7C,
    0x1B6B, 0x1B6D, 0x1B6E, 0x1B6F, 0x1B70, 0x1B71, 0x1B72, 0x1B73, 0x1CD0, 0x1CD1,
    0x1CD2, 0x1CDA, 0x1CDB, 0x1CE0, 0x1DC0, 0x1DC1, 0x1DC3, 0x1DC4, 0x1DC5, 0x1DC6,
    0x1DC7, 0x1DC8, 0x1DC9, 0x1DCB, 0x1DCC, 0x1DD1, 0x1DD2, 0x1DD3, 0x1DD4, 0x1DD5,
    0x1DD6, 0x1DD7, 0x1DD8, 0x1DD9, 0x1DDA, 0x1DDB, 0x1DDC, 0x1DDD, 0x1DDE, 0x1DDF,
    0x1DE0, 0x1DE1, 0x1DE2, 0x1DE3, 0x1DE4, 0x1DE5, 0x1DE6, 0x1DFE, 0x20D0, 0x20D1,
    0x20D4, 0x20D5, 0x20D6, 0x20D7, 0x20DB, 0x20DC, 0x20E1, 0x20E7, 0x20E9, 0x20F0,
    0x2CEF, 0x2CF0, 0x2CF1, 0x2DE0, 0x2DE1, 0x2DE2, 0x2DE3, 0x2DE4, 0x2DE5, 0x2DE6,
    0x2DE7, 0x2DE8, 0x2DE9, 0x2DEA, 0x2DEB, 0x2DEC, 0x2DED, 0x2DEE, 0x2DEF, 0x2DF0,
    0x2DF1, 0x2DF2, 0x2DF3, 0x2DF4, 0x2DF5, 0x2DF6, 0x2DF7, 0x2DF8, 0x2DF9, 0x2DFA,
    0x2DFB, 0x2DFC, 0x2DFD, 0x2DFE, 0x2DFF, 0xA66F, 0xA67C, 0xA67D, 0xA6F0, 0xA6F1,
    0xA8E0, 0xA8E1, 0xA8E2, 0xA8E3, 0xA8E4, 0xA8E5, 0xA8E6, 0xA8E7, 0xA8E8, 0xA8E9,
    0xA8EA, 0xA8EB, 0xA8EC, 0xA8ED, 0xA8EE, 0xA8EF, 0xA8F0, 0xA8F1, 0xAAB0, 0xAAB2,
    0xAAB3, 0xAAB7, 0xAAB8, 0xAABE, 0xAABF, 0xAAC1, 0xFE20, 0xFE21, 0xFE22, 0xFE23,
    0xFE24, 0xFE25, 0xFE26, 0x10A0F, 0x10A38, 0x1D185, 0x1D186, 0x1D187, 0x1D188, 0x1D189,
    0x1D1AA, 0x1D1AB, 0x1D1AC, 0x1D1AD, 0x1D242, 0x1D243, 0x1D244,
};

/// The character a kitty placeholder cell starts with (U+10EEEE).
constexpr std::string_view kPlaceholder = "\xf4\x8e\xbb\xae";

/// Cells under an iTerm2 picture: the cursor moves on without painting, so
/// the picture stays. Not two columns wide to FTXUI, which would hide the
/// next cell.
constexpr std::string_view kSkipCell = "\x1b[1C";

/// kitty takes its base64 payload in chunks of at most 4096 bytes.
constexpr std::size_t kKittyChunk = 4096;

std::atomic<TerminalImageProtocol> g_protocol{TerminalImageProtocol::none};
std::atomic<bool> g_forget{false};

/// A picture of the frame being drawn, as its node left it.
struct Placement {
    std::shared_ptr<const DocumentImage> image;
    /// The cells it drew in: its box, within the stencil.
    Box clip;
    /// Where the protocol shows it.
    Box cells;
    /// The clip's cells before and after the half blocks.
    std::vector<Cell> before;
    std::vector<Cell> after;
};

struct Frame {
    TerminalImageProtocol protocol = TerminalImageProtocol::none;
    CellPixelSize cell;
    std::vector<Placement> placements;
};

/// The frame with_terminal_images is drawing, if any. UI thread only.
Frame* g_frame = nullptr;

/// kitty: a picture given an id, and what the terminal was last told of it.
struct Sent {
    std::uint32_t id = 0;
    std::weak_ptr<const DocumentImage> image;
    bool transmitted = false;
    int columns = 0;
    int rows = 0;
};

/// iTerm2: a picture painted and still on screen.
struct Painted {
    std::weak_ptr<const DocumentImage> image;
    Box cells;
};

/// What the terminal holds, as far as Filo knows. UI thread only.
struct TerminalState {
    std::vector<Sent> sent;
    std::uint32_t next_id = 0;
    std::vector<Painted> painted;
    int dimx = -1;
    int dimy = -1;
};

TerminalState& terminal_state() {
    static TerminalState state;
    return state;
}

[[nodiscard]] bool same_cell(const Cell& a, const Cell& b) {
    return a.character == b.character && a.foreground_color == b.foreground_color
        && a.background_color == b.background_color && a.blink == b.blink && a.bold == b.bold
        && a.dim == b.dim && a.italic == b.italic && a.inverted == b.inverted
        && a.underlined == b.underlined && a.underlined_double == b.underlined_double
        && a.strikethrough == b.strikethrough && a.automerge == b.automerge
        && a.hyperlink == b.hyperlink;
}

[[nodiscard]] std::vector<Cell> copy_cells(const Screen& screen, const Box& box) {
    std::vector<Cell> cells;
    cells.reserve(static_cast<std::size_t>(box.x_max - box.x_min + 1)
                  * static_cast<std::size_t>(box.y_max - box.y_min + 1));
    for (int y = box.y_min; y <= box.y_max; ++y) {
        for (int x = box.x_min; x <= box.x_max; ++x) cells.push_back(screen.CellAt(x, y));
    }
    return cells;
}

void append_utf8(std::string& out, char32_t c) {
    if (c < 0x80) {
        out += static_cast<char>(c);
    } else if (c < 0x800) {
        out += static_cast<char>(0xC0 | (c >> 6));
        out += static_cast<char>(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
        out += static_cast<char>(0xE0 | (c >> 12));
        out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (c & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (c >> 18));
        out += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (c & 0x3F));
    }
}

/// The cells @p image takes inside @p box: as large as fits, never past its
/// own pixels, centred across and at the top, as the half blocks are.
/// Empty when the protocol cannot show it there.
[[nodiscard]] Box fit_cells(const DocumentImage& image, const Box& box, CellPixelSize cell,
                            TerminalImageProtocol protocol) {
    constexpr Box kNone{0, -1, 0, -1};
    const int columns = box.x_max - box.x_min + 1;
    const int rows = box.y_max - box.y_min + 1;
    if (columns <= 0 || rows <= 0 || image.source_width <= 0 || image.source_height <= 0) {
        return kNone;
    }
    // A terminal that does not say gets a typical cell, twice as tall as wide.
    const bool known = cell.width > 0 && cell.height > 0;
    const double cell_width = known ? cell.width : 8.0;
    const double cell_height = known ? cell.height : 16.0;
    const double scale = std::min({columns * cell_width / image.source_width,
                                   rows * cell_height / image.source_height, 1.0});
    const int width = std::clamp(
        static_cast<int>(std::lround(image.source_width * scale / cell_width)), 1, columns);
    const int height = std::clamp(
        static_cast<int>(std::lround(image.source_height * scale / cell_height)), 1, rows);
    if (protocol == TerminalImageProtocol::kitty
        && (width > static_cast<int>(kDiacritics.size())
            || height > static_cast<int>(kDiacritics.size()))) {
        return kNone;
    }
    const int left = box.x_min + (columns - width) / 2;
    return {left, left + width - 1, box.y_min, box.y_min + height - 1};
}

[[nodiscard]] bool contains(const Box& outer, const Box& inner) {
    return inner.x_min >= outer.x_min && inner.x_max <= outer.x_max && inner.y_min >= outer.y_min
        && inner.y_max <= outer.y_max;
}

/// The kept pixels, no longer premultiplied, as kitty's 32-bit RGBA wants.
[[nodiscard]] std::string straight_rgba(const DocumentImage& image) {
    std::string out(image.rgba.size(), '\0');
    for (std::size_t i = 0; i + 3 < image.rgba.size(); i += 4) {
        const unsigned alpha = image.rgba[i + 3];
        for (std::size_t c = 0; c < 3; ++c) {
            const unsigned value = image.rgba[i + c];
            out[i + c] = static_cast<char>(
                alpha == 0 ? 0U : std::min(255U, (value * 255U + alpha / 2) / alpha));
        }
        out[i + 3] = static_cast<char>(alpha);
    }
    return out;
}

/// Sends @p image to kitty as picture @p id with a virtual placement of
/// @p columns × @p rows cells, quietly (q=2: no replies to read).
[[nodiscard]] std::string kitty_transmit(const DocumentImage& image, std::uint32_t id,
                                         int columns, int rows) {
    auto keys = std::format("a=T,U=1,i={},p=1,c={},r={},q=2", id, columns, rows);
    std::string payload;
    if (image.kind == "PNG" && !image.file_bytes.empty()) {
        keys += ",f=100";
        payload = core::utils::Base64::encode(std::string_view(image.file_bytes));
    } else {
        keys += std::format(",f=32,s={},v={}", image.width, image.height);
        payload = core::utils::Base64::encode(std::string_view(straight_rgba(image)));
    }
    std::string out;
    out.reserve(payload.size() + payload.size() / kKittyChunk * 16 + 64);
    for (std::size_t at = 0; at < payload.size(); at += kKittyChunk) {
        const bool more = at + kKittyChunk < payload.size();
        out += "\x1b_G";
        out += at == 0 ? keys : std::string("q=2");
        out += more ? ",m=1;" : ",m=0;";
        out.append(payload, at, kKittyChunk);
        out += "\x1b\\";
    }
    return out;
}

[[nodiscard]] std::string kitty_place(std::uint32_t id, int columns, int rows) {
    return std::format("\x1b_Ga=p,U=1,i={},p=1,c={},r={},q=2\x1b\\", id, columns, rows);
}

[[nodiscard]] std::string kitty_delete(std::uint32_t id) {
    return std::format("\x1b_Ga=d,d=I,i={},q=2\x1b\\", id);
}

/// Paints @p image over @p columns × @p rows cells from the cursor, and puts
/// the cursor back one cell on, as if one character had been printed.
[[nodiscard]] std::string iterm2_paint(const DocumentImage& image, int columns, int rows) {
    return std::format(
        "\x1b"
        "7\x1b]1337;File=inline=1;size={};width={};height={};preserveAspectRatio=1;"
        "doNotMoveCursor=1:{}\a\x1b"
        "8{}",
        image.file_bytes.size(), columns, rows,
        core::utils::Base64::encode(std::string_view(image.file_bytes)), kSkipCell);
}

[[nodiscard]] std::uint32_t first_kitty_id() {
    // Ids are shared by everything in the terminal window: start somewhere
    // another program is unlikely to be.
    const auto id = (static_cast<std::uint32_t>(::getpid()) * 2654435761U) & 0xFFFFFFU;
    return id == 0 ? 1 : id;
}

[[nodiscard]] Sent& sent_for(TerminalState& state, const std::shared_ptr<const DocumentImage>& image) {
    for (auto& sent : state.sent) {
        if (sent.image.lock() == image) return sent;
    }
    if (state.next_id == 0) state.next_id = first_kitty_id();
    // A 24-bit id: the placeholder's colour carries it.
    const std::uint32_t id = state.next_id;
    state.next_id = (state.next_id + 1) & 0xFFFFFFU;
    if (state.next_id == 0) state.next_id = 1;
    return state.sent.emplace_back(Sent{.id = id, .image = image});
}

/// A cell of the first row the kitty commands can ride on: one column wide
/// and not a line joined to its neighbours, outside every picture.
[[nodiscard]] Cell* command_cell(Screen& screen, const Frame& frame) {
    if (screen.dimy() <= 0) return nullptr;
    for (int x = 0; x < screen.dimx(); ++x) {
        const bool in_picture = std::ranges::any_of(frame.placements, [x](const Placement& p) {
            return p.clip.Contain(x, 0);
        });
        if (in_picture) continue;
        Cell& cell = screen.CellAt(x, 0);
        if (cell.automerge) continue;
        if (cell.character.empty() || ftxui::string_width(cell.character) == 1) return &cell;
    }
    return nullptr;
}

void show_kitty(Screen& screen, const Placement& placement, TerminalState& state,
                std::string& commands) {
    Sent& sent = sent_for(state, placement.image);
    const auto id = sent.id;
    const auto id_color = Color::RGB(static_cast<std::uint8_t>(id >> 16),
                                     static_cast<std::uint8_t>(id >> 8),
                                     static_cast<std::uint8_t>(id));
    const Box& clip = placement.clip;
    const Box& cells = placement.cells;
    bool shown = false;
    std::size_t i = 0;
    for (int y = clip.y_min; y <= clip.y_max; ++y) {
        for (int x = clip.x_min; x <= clip.x_max; ++x, ++i) {
            Cell& cell = screen.CellAt(x, y);
            // Something drawn over the picture keeps its cell.
            if (!same_cell(cell, placement.after[i])) continue;
            cell = placement.before[i];
            if (!cells.Contain(x, y)) continue;
            Cell placeholder;
            placeholder.character = kPlaceholder;
            append_utf8(placeholder.character, kDiacritics[static_cast<std::size_t>(y - cells.y_min)]);
            append_utf8(placeholder.character, kDiacritics[static_cast<std::size_t>(x - cells.x_min)]);
            placeholder.foreground_color = id_color;
            placeholder.background_color = placement.before[i].background_color;
            cell = std::move(placeholder);
            shown = true;
        }
    }
    if (!shown) return;
    const int columns = cells.x_max - cells.x_min + 1;
    const int rows = cells.y_max - cells.y_min + 1;
    if (!sent.transmitted) {
        commands += kitty_transmit(*placement.image, id, columns, rows);
        sent.transmitted = true;
    } else if (sent.columns != columns || sent.rows != rows) {
        commands += kitty_place(id, columns, rows);
    }
    sent.columns = columns;
    sent.rows = rows;
}

void show_iterm2(Screen& screen, const Placement& placement, const TerminalState& state,
                 std::vector<Painted>& painted) {
    const Box& clip = placement.clip;
    std::size_t i = 0;
    for (int y = clip.y_min; y <= clip.y_max; ++y) {
        for (int x = clip.x_min; x <= clip.x_max; ++x, ++i) {
            // A picture painted over its cells would hide what covers it.
            if (!same_cell(screen.CellAt(x, y), placement.after[i])) return;
        }
    }
    i = 0;
    for (int y = clip.y_min; y <= clip.y_max; ++y) {
        for (int x = clip.x_min; x <= clip.x_max; ++x, ++i) screen.CellAt(x, y) = placement.before[i];
    }
    const Box& cells = placement.cells;
    for (int y = cells.y_min; y <= cells.y_max; ++y) {
        for (int x = cells.x_min; x <= cells.x_max; ++x) {
            Cell skip;
            skip.character = kSkipCell;
            screen.CellAt(x, y) = std::move(skip);
        }
    }
    // Painted once; the cells under it are skipped, not written, until
    // something else is drawn there.
    const bool on_screen = std::ranges::any_of(state.painted, [&](const Painted& p) {
        return p.image.lock() == placement.image && p.cells == cells;
    });
    if (!on_screen) {
        screen.CellAt(cells.x_min, cells.y_min).character =
            iterm2_paint(*placement.image, cells.x_max - cells.x_min + 1,
                         cells.y_max - cells.y_min + 1);
    }
    painted.push_back({.image = placement.image, .cells = cells});
}

void finish_frame(Screen& screen, Frame& frame) {
    auto& state = terminal_state();
    if (g_forget.exchange(false)) {
        for (auto& sent : state.sent) sent.transmitted = false;
        state.painted.clear();
    }
    // A new size redraws the whole screen, painted pictures included.
    if (screen.dimx() != state.dimx || screen.dimy() != state.dimy) {
        state.painted.clear();
        state.dimx = screen.dimx();
        state.dimy = screen.dimy();
    }

    if (frame.protocol == TerminalImageProtocol::iterm2) {
        std::vector<Painted> painted;
        for (const auto& placement : frame.placements) {
            show_iterm2(screen, placement, state, painted);
        }
        state.painted = std::move(painted);
        return;
    }

    // kitty's commands ride on a cell of the first row, written before the
    // placeholders below it. Without one this frame keeps the half blocks.
    Cell* carrier = command_cell(screen, frame);
    if (carrier == nullptr) return;
    std::string commands;
    std::erase_if(state.sent, [&commands](const Sent& sent) {
        if (!sent.image.expired()) return false;
        commands += kitty_delete(sent.id);
        return true;
    });
    for (const auto& placement : frame.placements) show_kitty(screen, placement, state, commands);
    if (commands.empty()) return;
    carrier->character = commands + (carrier->character.empty() ? std::string(" ")
                                                                : carrier->character);
}

class TerminalImageLayer final : public ftxui::Node {
public:
    TerminalImageLayer(ftxui::Element child, std::function<CellPixelSize()> cell_size)
        : Node({std::move(child)}), cell_size_(std::move(cell_size)) {}

    void SetBox(Box box) override {
        Node::SetBox(box);
        children_[0]->SetBox(box);
    }

    void Render(Screen& screen) override {
        const auto protocol = terminal_image_protocol();
        if (protocol == TerminalImageProtocol::none || g_frame != nullptr) {
            Node::Render(screen);
            return;
        }
        Frame frame{.protocol = protocol, .cell = cell_size_ ? cell_size_() : CellPixelSize{}};
        g_frame = &frame;
        struct Restore {
            ~Restore() { g_frame = nullptr; }
        } restore;
        Node::Render(screen);
        g_frame = nullptr;
        finish_frame(screen, frame);
    }

private:
    std::function<CellPixelSize()> cell_size_;
};

} // namespace

TerminalImageProtocol detect_terminal_image_protocol(
    const std::function<std::optional<std::string>(const char*)>& env, bool true_color) {
    const auto value = [&env](const char* name) { return env(name).value_or(""); };
    const auto kitty = true_color ? TerminalImageProtocol::kitty : TerminalImageProtocol::none;
    const auto chosen = value("FILO_TERMINAL_IMAGES");
    if (chosen == "blocks" || chosen == "none" || chosen == "off") {
        return TerminalImageProtocol::none;
    }
    if (chosen == "kitty") return kitty;
    if (chosen == "iterm2") return TerminalImageProtocol::iterm2;

    const auto term = value("TERM");
    const auto program = value("TERM_PROGRAM");
    if (!value("TMUX").empty() || !value("STY").empty() || term.starts_with("screen")
        || term.starts_with("tmux")) {
        return TerminalImageProtocol::none;
    }
    if (term == "xterm-kitty" || !value("KITTY_WINDOW_ID").empty() || program == "ghostty"
        || term == "xterm-ghostty") {
        return kitty;
    }
    if (program == "iTerm.app" || program == "WezTerm") return TerminalImageProtocol::iterm2;
    return TerminalImageProtocol::none;
}

void set_terminal_image_protocol(TerminalImageProtocol protocol) noexcept {
    g_protocol.store(protocol, std::memory_order_relaxed);
}

TerminalImageProtocol terminal_image_protocol() noexcept {
    return g_protocol.load(std::memory_order_relaxed);
}

CellPixelSize query_cell_pixel_size() {
    winsize size{};
    if (::ioctl(STDOUT_FILENO, TIOCGWINSZ, &size) != 0 || size.ws_col == 0 || size.ws_row == 0
        || size.ws_xpixel == 0 || size.ws_ypixel == 0) {
        return {};
    }
    return {.width = size.ws_xpixel / size.ws_col, .height = size.ws_ypixel / size.ws_row};
}

ftxui::Element with_terminal_images(ftxui::Element root,
                                    std::function<CellPixelSize()> cell_size) {
    return std::make_shared<TerminalImageLayer>(std::move(root), std::move(cell_size));
}

void forget_terminal_images() noexcept {
    g_forget.store(true, std::memory_order_relaxed);
}

std::function<void()> lending_terminal(std::function<void()> body) {
    return [body = std::move(body)] {
        struct Forget {
            ~Forget() { forget_terminal_images(); }
        } forget;
        body();
    };
}

std::string release_terminal_images() {
    auto& state = terminal_state();
    std::string commands;
    for (const auto& sent : state.sent) commands += kitty_delete(sent.id);
    state.sent.clear();
    state.painted.clear();
    return commands;
}

void draw_picture(Screen& screen, const Box& box, const std::shared_ptr<const DocumentImage>& image,
                  const std::function<void()>& draw_blocks) {
    Frame* frame = g_frame;
    if (frame == nullptr || !image) {
        draw_blocks();
        return;
    }
    const Box clip = Box::Intersection(
        Box::Intersection(box, screen.stencil), Box{0, screen.dimx() - 1, 0, screen.dimy() - 1});
    const Box cells = fit_cells(*image, box, frame->cell, frame->protocol);
    const bool usable = !clip.IsEmpty() && !cells.IsEmpty()
        && (frame->protocol == TerminalImageProtocol::kitty
            || (!image->file_bytes.empty() && contains(clip, cells)));
    if (!usable) {
        draw_blocks();
        return;
    }
    Placement placement{.image = image, .clip = clip, .cells = cells,
                        .before = copy_cells(screen, clip)};
    draw_blocks();
    placement.after = copy_cells(screen, clip);
    frame->placements.push_back(std::move(placement));
}

} // namespace tui
