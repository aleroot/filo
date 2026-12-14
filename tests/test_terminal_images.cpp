#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/utils/Base64.hpp"
#include "tui/DocumentImage.hpp"
#include "tui/DocumentPane.hpp"
#include "tui/TerminalImages.hpp"

#include <ftxui/component/app.hpp>
#include <ftxui/component/component.hpp>
#include <ftxui/component/event.hpp>
#include <ftxui/component/loop.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/screen.hpp>
#include <ftxui/screen/string.hpp>

#include <zlib.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unistd.h>

using Catch::Matchers::ContainsSubstring;
using tui::TerminalImageProtocol;

namespace {

/// An opaque 8-bit RGB PNG of @p width × @p height in one colour.
[[nodiscard]] std::string solid_png(std::uint32_t width, std::uint32_t height) {
    std::string out = "\x89PNG\r\n\x1a\n";
    const auto be32 = [](std::string& s, std::uint32_t v) {
        for (int shift = 24; shift >= 0; shift -= 8) s += static_cast<char>((v >> shift) & 0xff);
    };
    const auto chunk = [&](std::string_view type, const std::string& data) {
        be32(out, static_cast<std::uint32_t>(data.size()));
        out += type;
        out += data;
        be32(out, 0);
    };
    std::string header;
    be32(header, width);
    be32(header, height);
    header += {8, 2, 0, 0, 0};
    chunk("IHDR", header);
    std::string scanlines;
    for (std::uint32_t y = 0; y < height; ++y) {
        scanlines += '\0';
        for (std::uint32_t x = 0; x < width; ++x) scanlines += "\x20\x80\xc0";
    }
    uLongf size = compressBound(static_cast<uLong>(scanlines.size()));
    std::string compressed(size, '\0');
    compress(reinterpret_cast<Bytef*>(compressed.data()), &size,
             reinterpret_cast<const Bytef*>(scanlines.data()), static_cast<uLong>(scanlines.size()));
    compressed.resize(size);
    chunk("IDAT", compressed);
    chunk("IEND", "");
    return out;
}

[[nodiscard]] std::shared_ptr<const tui::DocumentImage> picture(std::uint32_t width,
                                                                std::uint32_t height) {
    auto image = tui::decode_document_image(solid_png(width, height));
    REQUIRE(image.has_value());
    return std::make_shared<const tui::DocumentImage>(std::move(*image));
}

/// Sets the protocol for one test and leaves the terminal state as it found it.
class ProtocolScope {
public:
    explicit ProtocolScope(TerminalImageProtocol protocol) {
        (void)tui::release_terminal_images();
        tui::set_terminal_image_protocol(protocol);
    }
    ~ProtocolScope() {
        tui::set_terminal_image_protocol(TerminalImageProtocol::none);
        (void)tui::release_terminal_images();
    }
    ProtocolScope(const ProtocolScope&) = delete;
    ProtocolScope& operator=(const ProtocolScope&) = delete;
};

/// A title row above the picture, as the pane has: kitty's commands ride on it.
[[nodiscard]] ftxui::Element frame_of(std::shared_ptr<const tui::DocumentImage> image,
                                      ftxui::Element over = nullptr) {
    auto page = ftxui::vbox({ftxui::text("title"), tui::render_document_image(std::move(image))
                                                       | ftxui::flex});
    if (over) page = ftxui::dbox({std::move(page), std::move(over)});
    return tui::with_terminal_images(std::move(page), [] {
        return tui::CellPixelSize{.width = 10, .height = 20};
    });
}

[[nodiscard]] ftxui::Screen draw(const ftxui::Element& element, int width = 40, int height = 10) {
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(width),
                                        ftxui::Dimension::Fixed(height));
    ftxui::Render(screen, element);
    return screen;
}

[[nodiscard]] std::string utf8(char32_t c) {
    std::string out;
    if (c < 0x800) {
        out += static_cast<char>(0xC0 | (c >> 6));
        out += static_cast<char>(0x80 | (c & 0x3F));
    } else {
        out += static_cast<char>(0xE0 | (c >> 12));
        out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (c & 0x3F));
    }
    return out;
}

const std::string kPlaceholder = "\xf4\x8e\xbb\xae";

[[nodiscard]] std::optional<std::string> from(const std::map<std::string, std::string>& env,
                                              const char* name) {
    const auto found = env.find(name);
    if (found == env.end()) return std::nullopt;
    return found->second;
}

[[nodiscard]] TerminalImageProtocol detect(const std::map<std::string, std::string>& env,
                                           bool true_color = true) {
    return tui::detect_terminal_image_protocol(
        [&env](const char* name) { return from(env, name); }, true_color);
}

/// Captures std::cout while alive.
class CoutCapture {
public:
    CoutCapture() : previous_(std::cout.rdbuf(buffer_.rdbuf())) {}
    ~CoutCapture() { std::cout.rdbuf(previous_); }
    CoutCapture(const CoutCapture&) = delete;
    CoutCapture& operator=(const CoutCapture&) = delete;

    std::string take() {
        auto text = buffer_.str();
        buffer_.str({});
        return text;
    }

private:
    std::ostringstream buffer_;
    std::streambuf* previous_;
};

/// What a real FTXUI app writes for each frame of a picture under a title
/// that changes every frame, as the transcript beside the pane does.
class PictureApp {
public:
    explicit PictureApp(std::shared_ptr<const tui::DocumentImage> image)
        : image_(std::move(image)) {
        component_ = ftxui::Renderer([this] {
            return frame_of_titled(image_, "title " + std::to_string(++frames_));
        });
        loop_ = std::make_unique<ftxui::Loop>(&app_, component_);
    }

    std::string draw() {
        app_.PostEvent(ftxui::Event::Custom);
        loop_->RunOnce();
        return capture_.take();
    }

    void lend_terminal() { app_.WithRestoredIO(tui::lending_terminal([] {}))(); }

private:
    static ftxui::Element frame_of_titled(std::shared_ptr<const tui::DocumentImage> image,
                                          std::string title) {
        return tui::with_terminal_images(
            ftxui::vbox({ftxui::text(std::move(title)),
                         tui::render_document_image(std::move(image)) | ftxui::flex}),
            [] { return tui::CellPixelSize{.width = 10, .height = 20}; });
    }

    CoutCapture capture_;
    std::shared_ptr<const tui::DocumentImage> image_;
    int frames_ = 0;
    ftxui::App app_ = ftxui::App::FixedSize(40, 10);
    ftxui::Component component_;
    std::unique_ptr<ftxui::Loop> loop_;
};

} // namespace

TEST_CASE("The terminal's own variables choose how pictures are drawn", "[document][terminal_images]") {
    CHECK(detect({{"TERM", "xterm-kitty"}}) == TerminalImageProtocol::kitty);
    CHECK(detect({{"TERM", "xterm-256color"}, {"KITTY_WINDOW_ID", "1"}})
          == TerminalImageProtocol::kitty);
    CHECK(detect({{"TERM_PROGRAM", "ghostty"}}) == TerminalImageProtocol::kitty);
    CHECK(detect({{"TERM", "xterm-ghostty"}}) == TerminalImageProtocol::kitty);
    CHECK(detect({{"TERM_PROGRAM", "iTerm.app"}}) == TerminalImageProtocol::iterm2);
    CHECK(detect({{"TERM_PROGRAM", "WezTerm"}}) == TerminalImageProtocol::iterm2);
    CHECK(detect({{"TERM_PROGRAM", "Apple_Terminal"}, {"TERM", "xterm-256color"}})
          == TerminalImageProtocol::none);
    CHECK(detect({}) == TerminalImageProtocol::none);

    // tmux and screen pass the escapes on only when set up to.
    CHECK(detect({{"TERM_PROGRAM", "iTerm.app"}, {"TMUX", "/tmp/tmux-501/default,1,0"}})
          == TerminalImageProtocol::none);
    CHECK(detect({{"TERM", "screen-256color"}, {"KITTY_WINDOW_ID", "1"}})
          == TerminalImageProtocol::none);
    // A placeholder's colour is the picture's id: no true colour, no kitty.
    CHECK(detect({{"TERM", "xterm-kitty"}}, /*true_color=*/false) == TerminalImageProtocol::none);

    CHECK(detect({{"TERM", "xterm-kitty"}, {"FILO_TERMINAL_IMAGES", "blocks"}})
          == TerminalImageProtocol::none);
    CHECK(detect({{"FILO_TERMINAL_IMAGES", "iterm2"}}) == TerminalImageProtocol::iterm2);
    CHECK(detect({{"FILO_TERMINAL_IMAGES", "kitty"}, {"TMUX", "x"}})
          == TerminalImageProtocol::kitty);
}

TEST_CASE("Without a protocol a picture stays in half blocks", "[document][terminal_images]") {
    ProtocolScope scope(TerminalImageProtocol::none);
    const auto image = picture(200, 100);
    const auto plain = draw(ftxui::vbox({ftxui::text("title"),
                                         tui::render_document_image(image) | ftxui::flex}))
                           .ToString();
    CHECK(draw(frame_of(image)).ToString() == plain);
    CHECK_THAT(plain, ContainsSubstring("▀"));
}

TEST_CASE("kitty gets the file once and placeholders in the picture's cells",
          "[document][terminal_images]") {
    ProtocolScope scope(TerminalImageProtocol::kitty);
    const auto png = solid_png(200, 100);
    auto image = picture(200, 100);
    REQUIRE(image->file_bytes == png);

    // 200×100 pixels in 10×20 cells: 20 columns × 5 rows, centred in 40.
    auto screen = draw(frame_of(image));
    const auto& carrier = screen.CellAt(0, 0).character;
    CHECK_THAT(carrier, ContainsSubstring("\x1b_Ga=T,U=1,i="));
    CHECK_THAT(carrier, ContainsSubstring(",p=1,c=20,r=5,q=2,f=100,m=0;"
                                          + core::utils::Base64::encode(std::string_view(png))
                                          + "\x1b\\"));
    CHECK(carrier.ends_with("t"));  // Then the cell's own letter.

    const auto id_color = screen.CellAt(10, 1).foreground_color;
    for (int y = 1; y <= 9; ++y) {
        for (int x = 0; x < 40; ++x) {
            const auto& cell = screen.CellAt(x, y);
            INFO("cell " << x << "," << y);
            // One column to FTXUI, or it would skip the cell after it.
            CHECK(ftxui::string_width(cell.character) <= 1);
            CHECK_THAT(cell.character, !ContainsSubstring("▀"));
            const bool inside = x >= 10 && x <= 29 && y <= 5;
            CHECK(cell.character.starts_with(kPlaceholder) == inside);
            if (inside) CHECK(cell.foreground_color == id_color);
        }
    }
    // Row 2, column 3 of the picture: the diacritics for 2 and 3.
    CHECK(screen.CellAt(13, 3).character == kPlaceholder + utf8(0x30E) + utf8(0x310));

    SECTION("an unchanged frame sends nothing again") {
        screen = draw(frame_of(image));
        CHECK(screen.CellAt(0, 0).character == "t");
        CHECK(screen.CellAt(13, 3).character == kPlaceholder + utf8(0x30E) + utf8(0x310));
    }
    SECTION("a new size moves the placement, without the file") {
        // Three rows of 20 pixels hold 60 of the 100: 12 columns × 3 rows.
        screen = draw(frame_of(image), 40, 4);
        const auto& moved = screen.CellAt(0, 0).character;
        CHECK_THAT(moved, ContainsSubstring("\x1b_Ga=p,U=1,i="));
        CHECK_THAT(moved, ContainsSubstring(",p=1,c=12,r=3,q=2\x1b\\"));
        CHECK_THAT(moved, !ContainsSubstring("f=100"));
    }
    SECTION("a terminal lent to another program gets the file again") {
        tui::forget_terminal_images();
        screen = draw(frame_of(image));
        CHECK_THAT(screen.CellAt(0, 0).character, ContainsSubstring("a=T,U=1,"));
    }
    SECTION("a picture no longer kept is freed") {
        image.reset();
        screen = draw(tui::with_terminal_images(ftxui::text("title")));
        CHECK_THAT(screen.CellAt(0, 0).character, ContainsSubstring("\x1b_Ga=d,d=I,i="));
        screen = draw(tui::with_terminal_images(ftxui::text("title")));
        CHECK(screen.CellAt(0, 0).character == "t");
    }
}

TEST_CASE("kitty leaves what is drawn over a picture alone", "[document][terminal_images]") {
    ProtocolScope scope(TerminalImageProtocol::kitty);
    const auto image = picture(200, 100);
    const auto over = ftxui::vbox({ftxui::text(""), ftxui::text(std::string(12, ' ') + "XY")});
    const auto screen = draw(frame_of(image, over));
    CHECK(screen.CellAt(12, 1).character == "X");
    CHECK(screen.CellAt(13, 1).character == "Y");
    CHECK(screen.CellAt(14, 1).character.starts_with(kPlaceholder));
    CHECK(screen.CellAt(10, 2).character.starts_with(kPlaceholder));
}

TEST_CASE("kitty without a cell to carry its commands keeps the half blocks",
          "[document][terminal_images]") {
    ProtocolScope scope(TerminalImageProtocol::kitty);
    const auto image = picture(200, 100);
    const auto screen = draw(tui::with_terminal_images(tui::render_document_image(image)));
    CHECK(screen.CellAt(20, 0).character == "▀");
    CHECK_THAT(screen.ToString(), !ContainsSubstring("\x1b_G"));
}

TEST_CASE("BMP pictures reach kitty as pixels", "[document][terminal_images]") {
    ProtocolScope scope(TerminalImageProtocol::kitty);
    std::string bmp = "BM";
    const auto u16 = [&](std::uint32_t v) { bmp += static_cast<char>(v & 0xff); bmp += static_cast<char>((v >> 8) & 0xff); };
    const auto u32 = [&](std::uint32_t v) { u16(v & 0xffff); u16(v >> 16); };
    u32(54 + 8); u32(0); u32(54);
    u32(40); u32(2); u32(1); u16(1); u16(24); u32(0); u32(8);
    u32(2835); u32(2835); u32(0); u32(0);
    bmp += std::string("\x01\x02\x03\x04\x05\x06\0\0", 8);
    auto decoded = tui::decode_document_image(bmp);
    REQUIRE(decoded.has_value());
    const auto image = std::make_shared<const tui::DocumentImage>(std::move(*decoded));
    const auto screen = draw(frame_of(image));
    const auto& carrier = screen.CellAt(0, 0).character;
    CHECK_THAT(carrier, ContainsSubstring(",f=32,s=2,v=1,m=0;"
                                          + core::utils::Base64::encode(std::string_view(
                                              "\x03\x02\x01\xff\x06\x05\x04\xff", 8))));
}

TEST_CASE("iTerm2 paints a picture once and skips its cells after", "[document][terminal_images]") {
    ProtocolScope scope(TerminalImageProtocol::iterm2);
    const auto png = solid_png(200, 100);
    const auto image = picture(200, 100);
    const std::string skip = "\x1b[1C";

    auto screen = draw(frame_of(image));
    const auto& paint = screen.CellAt(10, 1).character;
    CHECK(paint
          == "\x1b" "7\x1b]1337;File=inline=1;size=" + std::to_string(png.size())
                 + ";width=20;height=5;preserveAspectRatio=1;doNotMoveCursor=1:"
                 + core::utils::Base64::encode(std::string_view(png)) + "\a\x1b" "8" + skip);
    CHECK(screen.CellAt(0, 0).character == "t");
    for (int y = 1; y <= 9; ++y) {
        for (int x = 0; x < 40; ++x) {
            if (x == 10 && y == 1) continue;
            INFO("cell " << x << "," << y);
            const bool inside = x >= 10 && x <= 29 && y <= 5;
            CHECK((screen.CellAt(x, y).character == skip) == inside);
            CHECK(ftxui::string_width(screen.CellAt(x, y).character) != 2);
        }
    }

    // Painted already: the next frame only skips.
    screen = draw(frame_of(image));
    CHECK(screen.CellAt(10, 1).character == skip);

    SECTION("covered, it is drawn in half blocks, and painted again once uncovered") {
        const auto over = ftxui::vbox({ftxui::text(""), ftxui::text(std::string(12, ' ') + "XY")});
        screen = draw(frame_of(image, over));
        CHECK(screen.CellAt(12, 1).character == "X");
        CHECK(screen.CellAt(10, 2).character == "▀");
        CHECK_THAT(screen.ToString(), !ContainsSubstring("1337"));

        screen = draw(frame_of(image));
        CHECK_THAT(screen.CellAt(10, 1).character, ContainsSubstring("1337;File=inline=1"));
    }
    SECTION("a terminal lent to another program gets it painted again") {
        tui::forget_terminal_images();
        screen = draw(frame_of(image));
        CHECK_THAT(screen.CellAt(10, 1).character, ContainsSubstring("1337;File=inline=1"));
    }
    SECTION("a resized screen gets it painted again") {
        screen = draw(frame_of(image), 40, 11);
        CHECK_THAT(screen.CellAt(10, 1).character, ContainsSubstring("1337;File=inline=1"));
    }
}

TEST_CASE("A picture never grows past its own pixels in the terminal", "[document][terminal_images]") {
    ProtocolScope scope(TerminalImageProtocol::iterm2);
    // 30×20 pixels in 10×20 cells: 3 columns, 1 row.
    const auto image = picture(30, 20);
    const auto screen = draw(frame_of(image));
    CHECK_THAT(screen.CellAt(18, 1).character, ContainsSubstring(";width=3;height=1;"));
    CHECK(screen.CellAt(21, 1).character != "\x1b[1C");
    CHECK(screen.CellAt(18, 2).character != "\x1b[1C");
}

TEST_CASE("o opens the pane's file in the system's app", "[document][terminal_images]") {
    const auto dir = std::filesystem::temp_directory_path()
        / ("filo-open-" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    const auto file = dir / "notes.md";
    std::ofstream(file) << "# Notes\n";

    tui::DocumentPaneState pane;
    pane.show({.path = file});
    auto action = tui::handle_document_pane_event(pane, ftxui::Event::Character('o'));
    CHECK(action.kind == tui::DocumentPaneAction::Kind::open_file);
    CHECK(action.url == std::filesystem::absolute(file).string());

    std::filesystem::remove(file);
    action = tui::handle_document_pane_event(pane, ftxui::Event::Character('o'));
    CHECK(action.kind == tui::DocumentPaneAction::Kind::handled);
    CHECK(pane.notice == "There is no file to open");
    std::filesystem::remove_all(dir);
}

TEST_CASE("A kitty picture reaches the terminal once, before its placeholders",
          "[document][terminal_images]") {
    ProtocolScope scope(TerminalImageProtocol::kitty);
    PictureApp app(picture(200, 100));

    const auto first = app.draw();
    const auto sent = first.find("\x1b_Ga=T,U=1,");
    REQUIRE(sent != std::string::npos);
    const auto placeholder = first.find(kPlaceholder);
    REQUIRE(placeholder != std::string::npos);
    CHECK(placeholder > sent);
    CHECK(first.find("\x1b_G", sent + 1) == std::string::npos);
    CHECK_THAT(first, !ContainsSubstring("▀"));

    // The title changes; the picture's cells do not, so nothing of it is sent.
    const auto second = app.draw();
    CHECK_THAT(second, ContainsSubstring("title 2"));
    CHECK_THAT(second, !ContainsSubstring("\x1b_G"));
    CHECK_THAT(second, !ContainsSubstring(kPlaceholder));

    app.lend_terminal();
    const auto after = app.draw();
    CHECK_THAT(after, ContainsSubstring("\x1b_Ga=T,U=1,"));
    CHECK_THAT(after, ContainsSubstring(kPlaceholder));
}

TEST_CASE("An iTerm2 picture is painted again only when its cells were redrawn",
          "[document][terminal_images]") {
    ProtocolScope scope(TerminalImageProtocol::iterm2);
    PictureApp app(picture(200, 100));

    const auto first = app.draw();
    CHECK_THAT(first, ContainsSubstring("\x1b]1337;File=inline=1;"));
    CHECK_THAT(first, !ContainsSubstring("▀"));

    const auto second = app.draw();
    CHECK_THAT(second, ContainsSubstring("2"));  // Only what changed: "1" became "2".
    CHECK_THAT(second, !ContainsSubstring("1337"));
    CHECK_THAT(second, !ContainsSubstring("▀"));

    app.lend_terminal();
    CHECK_THAT(app.draw(), ContainsSubstring("\x1b]1337;File=inline=1;"));
}
