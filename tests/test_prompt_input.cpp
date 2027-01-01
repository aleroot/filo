#include <catch2/catch_test_macros.hpp>

#include "core/context/MentionPathUtils.hpp"
#include "core/utils/UriUtils.hpp"
#include "tui/MouseWheel.hpp"
#include "tui/PromptInput.hpp"

#include <ftxui/dom/elements.hpp>
#include <ftxui/component/component_options.hpp>
#include <ftxui/component/event.hpp>
#include <ftxui/screen/screen.hpp>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#include <chrono>

using namespace ftxui;
namespace fs = std::filesystem;

// Helper: build a PromptInput component with a shared content string and cursor
static ftxui::Component make_input(std::string& content,
                                   int& cursor,
                                   bool multiline = false) {
    InputOption opt;
    opt.content = &content;
    opt.cursor_position = &cursor;
    opt.multiline = multiline;
    return tui::PromptInput(&content, "", opt);
}

static void paste_text(ftxui::Component& comp, std::string_view text) {
    comp->OnEvent(Event::Special("\x1B[200~"));
    for (const char ch : text) {
        if (ch == '\n') {
            comp->OnEvent(Event::Return);
        } else {
            comp->OnEvent(Event::Character(ch));
        }
    }
    comp->OnEvent(Event::Special("\x1B[201~"));
}

static fs::path make_prompt_input_temp_file(std::string_view filename) {
    const auto dir = fs::temp_directory_path()
        / ("filo_prompt_input_" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    const auto file = dir / filename;
    std::ofstream out(file);
    out << "x";
    return file;
}

// ── Cursor movement ───────────────────────────────────────────────────────────

TEST_CASE("PromptInput - Ctrl+A moves to start of line", "[prompt_input][cursor]") {
    std::string content = "hello world";
    int cursor = static_cast<int>(content.size());

    auto comp = make_input(content, cursor);
    comp->OnEvent(Event::Special({1}));  // Ctrl+A

    REQUIRE(cursor == 0);
    REQUIRE(content == "hello world");
}

TEST_CASE("PromptInput - Ctrl+E moves to end of line", "[prompt_input][cursor]") {
    std::string content = "hello world";
    int cursor = 0;

    auto comp = make_input(content, cursor);
    comp->OnEvent(Event::Special({5}));  // Ctrl+E

    REQUIRE(cursor == static_cast<int>(content.size()));
    REQUIRE(content == "hello world");
}

TEST_CASE("PromptInput - Ctrl+F moves right one character", "[prompt_input][cursor]") {
    std::string content = "hello";
    int cursor = 0;

    auto comp = make_input(content, cursor);
    comp->OnEvent(Event::Special({6}));  // Ctrl+F

    REQUIRE(cursor == 1);
    REQUIRE(content == "hello");
}

TEST_CASE("PromptInput - Alt+Left moves one word left", "[prompt_input][cursor]") {
    std::string content = "hello world";
    int cursor = static_cast<int>(content.size());  // at end

    auto comp = make_input(content, cursor);
    comp->OnEvent(Event::Special("\x1B[1;3D"));  // Alt+Left

    REQUIRE(cursor == 6);  // start of "world"
}

TEST_CASE("PromptInput - Alt+B moves one word left", "[prompt_input][cursor]") {
    std::string content = "hello world";
    int cursor = static_cast<int>(content.size());  // at end

    auto comp = make_input(content, cursor);
    comp->OnEvent(Event::Special("\x1B" "b"));  // Alt+B

    REQUIRE(cursor == 6);  // start of "world"
}

TEST_CASE("PromptInput - Alt+Right moves one word right", "[prompt_input][cursor]") {
    std::string content = "hello world";
    int cursor = 0;

    auto comp = make_input(content, cursor);
    comp->OnEvent(Event::Special("\x1B[1;3C"));  // Alt+Right

    REQUIRE(cursor == 5);  // end of "hello"
}

TEST_CASE("PromptInput - Alt+F moves one word right", "[prompt_input][cursor]") {
    std::string content = "hello world";
    int cursor = 0;

    auto comp = make_input(content, cursor);
    comp->OnEvent(Event::Special("\x1B" "f"));  // Alt+F

    REQUIRE(cursor == 5);  // end of "hello"
}

// ── Editing ───────────────────────────────────────────────────────────────────

TEST_CASE("PromptInput - Ctrl+K deletes to end of line", "[prompt_input][edit]") {
    std::string content = "hello world";
    int cursor = 5;  // after "hello"

    auto comp = make_input(content, cursor);
    comp->OnEvent(Event::Special({11}));  // Ctrl+K

    REQUIRE(content == "hello");
    REQUIRE(cursor == 5);
}

TEST_CASE("PromptInput - Ctrl+K at end of content is no-op", "[prompt_input][edit]") {
    std::string content = "hello";
    int cursor = static_cast<int>(content.size());

    auto comp = make_input(content, cursor);
    bool handled = comp->OnEvent(Event::Special({11}));  // Ctrl+K

    REQUIRE(!handled);
    REQUIRE(content == "hello");
}

TEST_CASE("PromptInput - Ctrl+U deletes to start of line", "[prompt_input][edit]") {
    std::string content = "hello world";
    int cursor = 5;  // after "hello"

    auto comp = make_input(content, cursor);
    comp->OnEvent(Event::Special({21}));  // Ctrl+U

    REQUIRE(content == " world");
    REQUIRE(cursor == 0);
}

TEST_CASE("PromptInput - Ctrl+U at start of content is no-op", "[prompt_input][edit]") {
    std::string content = "hello";
    int cursor = 0;

    auto comp = make_input(content, cursor);
    bool handled = comp->OnEvent(Event::Special({21}));  // Ctrl+U

    REQUIRE(!handled);
    REQUIRE(content == "hello");
}

TEST_CASE("PromptInput - Ctrl+W deletes previous word", "[prompt_input][edit]") {
    std::string content = "hello world";
    int cursor = static_cast<int>(content.size());  // at end

    auto comp = make_input(content, cursor);
    comp->OnEvent(Event::Special({23}));  // Ctrl+W

    REQUIRE(content == "hello ");
    REQUIRE(cursor == 6);
}

TEST_CASE("PromptInput - Alt+Backspace deletes previous word", "[prompt_input][edit]") {
    std::string content = "hello world";
    int cursor = static_cast<int>(content.size());

    auto comp = make_input(content, cursor);
    comp->OnEvent(Event::Special("\x1B\x7f"));  // Alt+Backspace

    REQUIRE(content == "hello ");
    REQUIRE(cursor == 6);
}

TEST_CASE("PromptInput - Ctrl+W skips whitespace then deletes word", "[prompt_input][edit]") {
    std::string content = "hello   world";
    int cursor = static_cast<int>(content.size());

    auto comp = make_input(content, cursor);
    comp->OnEvent(Event::Special({23}));  // Ctrl+W — delete "world"

    REQUIRE(content == "hello   ");
    REQUIRE(cursor == 8);
}

TEST_CASE("PromptInput - Alt+D deletes next word", "[prompt_input][edit]") {
    std::string content = "hello world";
    int cursor = 0;

    auto comp = make_input(content, cursor);
    comp->OnEvent(Event::Special("\x1B" "d"));  // Alt+D

    REQUIRE(content == " world");
    REQUIRE(cursor == 0);
}

TEST_CASE("PromptInput - Ctrl+Delete deletes next word", "[prompt_input][edit]") {
    std::string content = "hello world";
    int cursor = 6;  // at start of "world"

    auto comp = make_input(content, cursor);
    comp->OnEvent(Event::Special("\x1B[3;5~"));  // Ctrl+Delete

    REQUIRE(content == "hello ");
    REQUIRE(cursor == 6);
}

TEST_CASE("PromptInput - Alt+Delete deletes next word", "[prompt_input][edit]") {
    std::string content = "hello world";
    int cursor = 6;  // at start of "world"

    auto comp = make_input(content, cursor);
    comp->OnEvent(Event::Special("\x1B[3;3~"));  // Alt+Delete

    REQUIRE(content == "hello ");
    REQUIRE(cursor == 6);
}

TEST_CASE("PromptInput - Alt+D at end of content is no-op", "[prompt_input][edit]") {
    std::string content = "hello";
    int cursor = static_cast<int>(content.size());

    auto comp = make_input(content, cursor);
    bool handled = comp->OnEvent(Event::Special("\x1B" "d"));

    REQUIRE(!handled);
    REQUIRE(content == "hello");
}

TEST_CASE("PromptInput - empty placeholder keeps cursor at the left edge",
          "[prompt_input][render]") {
    std::string content;
    int cursor = 0;

    InputOption opt;
    opt.content = &content;
    opt.placeholder = "Ask anything";
    opt.cursor_position = &cursor;
    opt.multiline = false;

    auto comp = tui::PromptInput(&content, "Ask anything", opt);

    auto screen = Screen::Create(Dimension::Fixed(24), Dimension::Fixed(1));
    Render(screen, comp->Render());

    REQUIRE(screen.cursor().x == 0);
    REQUIRE(screen.cursor().y == 0);
}

TEST_CASE("PromptInput - Ctrl+D deletes character to the right", "[prompt_input][edit]") {
    std::string content = "hello";
    int cursor = 1;  // at 'e'

    auto comp = make_input(content, cursor);
    bool handled = comp->OnEvent(Event::Special({4}));  // Ctrl+D

    REQUIRE(handled);
    REQUIRE(content == "hllo");
    REQUIRE(cursor == 1);
}

TEST_CASE("PromptInput - Ctrl+D at end of content is no-op", "[prompt_input][edit]") {
    std::string content = "hello";
    int cursor = static_cast<int>(content.size());

    auto comp = make_input(content, cursor);
    bool handled = comp->OnEvent(Event::Special({4}));  // Ctrl+D

    REQUIRE(!handled);
    REQUIRE(content == "hello");
}

TEST_CASE("PromptInput - Ctrl+W at start of content is no-op", "[prompt_input][edit]") {
    std::string content = "hello";
    int cursor = 0;

    auto comp = make_input(content, cursor);
    bool handled = comp->OnEvent(Event::Special({23}));

    REQUIRE(!handled);
    REQUIRE(content == "hello");
}

// ── Newline insertion ─────────────────────────────────────────────────────────

TEST_CASE("PromptInput - Shift+Enter inserts newline without submitting",
          "[prompt_input][newline]") {
    bool entered = false;
    std::string content = "hello";
    int cursor = static_cast<int>(content.size());

    InputOption opt;
    opt.content = &content;
    opt.cursor_position = &cursor;
    opt.multiline = true;
    opt.on_enter = [&entered]() { entered = true; };
    auto comp = tui::PromptInput(&content, "", opt);

    comp->OnEvent(Event::Special("\x1B[27;2;13~"));  // Shift+Enter

    REQUIRE(content == "hello\n");
    comp->OnEvent(Event::Special("\x1B[13;2u"));     // Kitty Shift+Enter
    REQUIRE(content == "hello\n\n");
    REQUIRE(!entered);  // must NOT submit
}

TEST_CASE("PromptInput - Ctrl+Enter inserts newline without submitting",
          "[prompt_input][newline]") {
    bool entered = false;
    std::string content = "hello";
    int cursor = static_cast<int>(content.size());

    InputOption opt;
    opt.content = &content;
    opt.cursor_position = &cursor;
    opt.multiline = true;
    opt.on_enter = [&entered]() { entered = true; };
    auto comp = tui::PromptInput(&content, "", opt);

    comp->OnEvent(Event::Special("\x1B[27;5;13~"));  // Ctrl+Enter
    REQUIRE(content == "hello\n");

    comp->OnEvent(Event::Special("\x1B[13;5u"));     // Kitty Ctrl+Enter
    REQUIRE(content == "hello\n\n");
    REQUIRE(!entered);
}

TEST_CASE("PromptInput - Option+Enter is left unhandled for outer queue submit",
          "[prompt_input][newline]") {
    bool entered = false;
    std::string content = "hello";
    int cursor = static_cast<int>(content.size());

    InputOption opt;
    opt.content = &content;
    opt.cursor_position = &cursor;
    opt.multiline = true;
    opt.on_enter = [&entered]() { entered = true; };
    auto comp = tui::PromptInput(&content, "", opt);

    REQUIRE_FALSE(comp->OnEvent(Event::Special("\x1B\r")));        // Apple Terminal Option+Enter
    REQUIRE_FALSE(comp->OnEvent(Event::Special("\x1B\n")));        // Alt+Enter (ESC+LF)
    REQUIRE_FALSE(comp->OnEvent(Event::Special("\x1B[27;3;13~"))); // modifyOtherKeys Alt+Enter
    REQUIRE_FALSE(comp->OnEvent(Event::Special("\x1B[13;3u")));    // Kitty Alt+Enter

    REQUIRE(content == "hello");
    REQUIRE(!entered);
}

TEST_CASE("PromptInput - bracketed multiline paste inserts newlines without submitting",
          "[prompt_input][paste][newline]") {
    bool entered = false;
    std::string content;
    int cursor = 0;

    InputOption opt;
    opt.content = &content;
    opt.cursor_position = &cursor;
    opt.multiline = false;
    opt.on_enter = [&entered]() { entered = true; };
    auto comp = tui::PromptInput(&content, "", opt);

    comp->OnEvent(Event::Special("\x1B[200~"));  // bracketed paste start
    comp->OnEvent(Event::Character('a'));
    comp->OnEvent(Event::Return);                // newline within paste
    comp->OnEvent(Event::Character('b'));
    comp->OnEvent(Event::Special("\x1B[201~"));  // bracketed paste end

    REQUIRE(content == "a\nb");
    REQUIRE(cursor == 3);
    REQUIRE(!entered);
}

TEST_CASE("PromptInput - bracketed pasted file path becomes mention",
          "[prompt_input][paste][file]") {
    const auto file = make_prompt_input_temp_file("drag image.png");

    std::string content = "See ";
    int cursor = static_cast<int>(content.size());
    auto comp = make_input(content, cursor);

    paste_text(comp, core::context::escape_unquoted_mention_path(file.string()));

    REQUIRE(content == "See " + core::context::format_unquoted_mention(file.string()));
    REQUIRE(cursor == static_cast<int>(content.size()));

    fs::remove_all(file.parent_path());
}

TEST_CASE("PromptInput - bracketed pasted file URI becomes mention",
          "[prompt_input][paste][file]") {
    const auto file = make_prompt_input_temp_file("drag uri.png");

    std::string content;
    int cursor = 0;
    auto comp = make_input(content, cursor);

    paste_text(comp, "file://" + core::utils::uri::percent_encode_uri_path(file.string()));

    REQUIRE(content == core::context::format_unquoted_mention(file.string()));
    REQUIRE(cursor == static_cast<int>(content.size()));

    fs::remove_all(file.parent_path());
}

TEST_CASE("PromptInput - ordinary bracketed paste stays plain text",
          "[prompt_input][paste][file]") {
    std::string content;
    int cursor = 0;
    auto comp = make_input(content, cursor);

    paste_text(comp, "Look at /not/a/real/file.png please");

    REQUIRE(content == "Look at /not/a/real/file.png please");
    REQUIRE(cursor == static_cast<int>(content.size()));
}

TEST_CASE("PromptInput - fast return after typed character inserts newline without submit",
          "[prompt_input][paste][newline]") {
    bool entered = false;
    std::string content;
    int cursor = 0;

    InputOption opt;
    opt.content = &content;
    opt.cursor_position = &cursor;
    opt.multiline = false;
    opt.on_enter = [&entered]() { entered = true; };
    auto comp = tui::PromptInput(&content, "", opt);

    comp->OnEvent(Event::Character('x'));
    comp->OnEvent(Event::Return);

    REQUIRE(content == "x\n");
    REQUIRE(!entered);
}

TEST_CASE("PromptInput - return submits after paste safety window elapses",
          "[prompt_input][paste][newline]") {
    bool entered = false;
    std::string content = "hello";
    int cursor = static_cast<int>(content.size());

    InputOption opt;
    opt.content = &content;
    opt.cursor_position = &cursor;
    opt.multiline = false;
    opt.on_enter = [&entered]() { entered = true; };
    auto comp = tui::PromptInput(&content, "", opt);

    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    comp->OnEvent(Event::Return);

    REQUIRE(entered);
    REQUIRE(content == "hello");
}

// ── Multiline Ctrl+K / Ctrl+U ────────────────────────────────────────────────

TEST_CASE("PromptInput - Ctrl+K in multiline deletes to end of current line only",
          "[prompt_input][edit][multiline]") {
    std::string content = "line one\nline two";
    int cursor = 4;  // after "line" in first line

    auto comp = make_input(content, cursor, true);
    comp->OnEvent(Event::Special({11}));  // Ctrl+K

    REQUIRE(content == "line\nline two");
    REQUIRE(cursor == 4);
}

TEST_CASE("PromptInput - Ctrl+U in multiline deletes to start of current line only",
          "[prompt_input][edit][multiline]") {
    std::string content = "line one\nline two";
    // cursor at 14 = position of 't' in "two" (after "line ": 9 + 5 = 14)
    int cursor = 14;

    auto comp = make_input(content, cursor, true);
    comp->OnEvent(Event::Special({21}));  // Ctrl+U — deletes "line " leaving "two"

    REQUIRE(content == "line one\ntwo");
    REQUIRE(cursor == 9);
}

// ── Large-document virtualization ────────────────────────────────────────────
// Regression guard for the O(document) per-frame render bug: feeding FTXUI's
// non-virtualizing `frame` every line of a huge paste made each keystroke scale
// with the whole document. These unit tests pin the correctness guarantee that
// the cursor line stays visible no matter how large the document. The
// timing-sensitive performance guard lives in the integration suite.

// Renders `comp` twice. The first call assigns `box_` (via reflect); the
// second call is the one that actually exercises the virtualized window built
// from that geometry — i.e. the steady-state production path on every frame
// after the first.
static std::string render_twice(ftxui::Component& comp, int width, int height) {
    std::string out;
    for (int i = 0; i < 2; ++i) {
        Screen screen(width, height);
        Render(screen, comp->Render());
        out = screen.ToString();
    }
    return out;
}

TEST_CASE("PromptInput - large document keeps cursor line visible",
          "[prompt_input][perf]") {
    // The cursor line must remain on screen regardless of document size and
    // cursor position, including on the steady-state (box_-populated) frame.
    constexpr int kLines = 2000;
    const std::string marker = "ZZZ_MARKER_ZZZ";

    for (int target_line : {0, kLines / 2, kLines - 1}) {
        std::string content;
        int cursor = 0;
        for (int i = 0; i < kLines; ++i) {
            if (i == target_line) {
                cursor = static_cast<int>(content.size());
                content += marker;
            } else {
                content += "padding line number " + std::to_string(i);
            }
            content += '\n';
        }

        auto comp = make_input(content, cursor, true);
        const std::string rendered = render_twice(comp, 90, 24);

        INFO("cursor line " << target_line << " of " << kLines);
        REQUIRE(rendered.find(marker) != std::string::npos);
    }
}

TEST_CASE("PromptInput - large document keeps cursor line visible in a small box",
          "[prompt_input][perf]") {
    // Mirror the production layout: the input shares the screen with a flex
    // history pane, so it only gets a few rows. The virtualized window must
    // still keep the cursor line on screen.
    constexpr int kLines = 2000;
    const std::string marker = "ZZZ_MARKER_ZZZ";
    std::string content;
    for (int i = 0; i < kLines; ++i) {
        if (i == kLines - 1) content += marker;
        else content += "padding line " + std::to_string(i);
        content += '\n';
    }
    int cursor = static_cast<int>(content.size());

    auto input = make_input(content, cursor, true);
    auto layout = Container::Vertical({
        Renderer([] { return text("") | flex; }),
        input,
    });
    // Production always focuses the input (MainApp calls TakeFocus); the frame
    // only centres on the cursor when the input owns focus.
    input->TakeFocus();
    auto renderer = Renderer(layout, [&] {
        return vbox({layout->Render() | flex, separator(), text("status")});
    });

    std::string rendered;
    for (int i = 0; i < 2; ++i) {
        Screen screen(90, 24);
        Render(screen, renderer->Render());
        rendered = screen.ToString();
    }
    REQUIRE(rendered.find(marker) != std::string::npos);
}

TEST_CASE("PromptInput - large paste never squeezes surrounding chrome off screen",
          "[prompt_input][layout]") {
    // Regression: the virtualized line window used to propagate its full
    // height as a minimum layout requirement.  After a multi-hundred-line
    // paste the prompt box would grow until it displaced the banner, the
    // history pane, and even the top window border.  The input must instead
    // cap its height and scroll internally.
    constexpr int kLines = 800;
    std::string content;
    for (int i = 0; i < kLines; ++i) {
        content += "pasted line " + std::to_string(i) + '\n';
    }
    int cursor = static_cast<int>(content.size());

    auto input = make_input(content, cursor, true);
    input->TakeFocus();

    const std::string banner_marker = "BANNER_MARKER";
    const std::string status_marker = "STATUS_MARKER";
    auto renderer = Renderer(input, [&] {
        return vbox({
            text(banner_marker),
            text("") | flex,   // history pane
            input->Render(),
            text(status_marker),
        });
    });

    std::string rendered;
    // Render several frames so box_ feedback (via reflect) reaches steady
    // state; the old bug only manifested once box_ began inflating the
    // virtualization window.
    for (int i = 0; i < 4; ++i) {
        Screen screen(90, 24);
        Render(screen, renderer->Render());
        rendered = screen.ToString();
    }

    REQUIRE(rendered.find(banner_marker) != std::string::npos);
    REQUIRE(rendered.find(status_marker) != std::string::npos);
    // Cursor (end of paste) must still be visible inside the capped viewport.
    REQUIRE(rendered.find("pasted line " + std::to_string(kLines - 1))
            != std::string::npos);
}

// ── Height cap ───────────────────────────────────────────────────────────────

TEST_CASE("PromptInput - the prompt may grow to a share of the terminal height",
          "[prompt_input][layout][input-height]") {
    using tui::prompt_input_max_visible_lines;
    // The share covers the whole prompt box: text plus separator and border.
    CHECK(prompt_input_max_visible_lines(24, 50) == 9);
    CHECK(prompt_input_max_visible_lines(120, 50) == 57);
    CHECK(prompt_input_max_visible_lines(120, 25) == 27);
    CHECK(prompt_input_max_visible_lines(120, 90) == 105);
    // The window frame, the footer and some transcript always stay visible.
    CHECK(prompt_input_max_visible_lines(24, 90) == 15);
    // A small share still leaves room to see a few lines...
    CHECK(prompt_input_max_visible_lines(40, 10) == 3);
    // ...unless the terminal is too short for that, and never less than one.
    CHECK(prompt_input_max_visible_lines(11, 50) == 2);
    CHECK(prompt_input_max_visible_lines(5, 50) == 1);
    CHECK(prompt_input_max_visible_lines(0, 50) == 1);
}

namespace {

// Rows of a rendered screen that show one of the input's "row N" lines.
int visible_input_rows(const std::string& rendered) {
    int rows = 0;
    std::size_t start = 0;
    while (start < rendered.size()) {
        const auto end = std::min(rendered.find('\n', start), rendered.size());
        if (rendered.substr(start, end - start).find("row ") != std::string::npos) ++rows;
        start = end + 1;
    }
    return rows;
}

std::string render_in_window(ftxui::Component& input, int width, int height) {
    auto renderer = Renderer(input, [&] {
        return vbox({text("") | flex, input->Render(), text("STATUS_MARKER")});
    });
    Screen screen(width, height);
    Render(screen, renderer->Render());
    return screen.ToString();
}

} // namespace

TEST_CASE("PromptInput - a tall terminal shows the whole capped height on the first frame",
          "[prompt_input][layout][input-height]") {
    // A vertical monitor: the cap is far above the old fixed ten rows and above
    // the virtualized window's floor, so the window must be sized from the cap
    // or the box would stop short of it until some later redraw.
    constexpr int kTerminalRows = 120;
    std::string content;
    for (int i = 0; i < 100; ++i) content += "row " + std::to_string(i) + '\n';
    content += "row last";
    int cursor = static_cast<int>(content.size());

    int max_lines = tui::prompt_input_max_visible_lines(kTerminalRows, 50);
    InputOption option;
    option.cursor_position = &cursor;
    option.multiline = true;
    auto input = tui::PromptInput(&content, "", option, {}, [&] { return max_lines; });
    input->TakeFocus();

    auto rendered = render_in_window(input, 90, kTerminalRows);
    CHECK(visible_input_rows(rendered) == 57);
    CHECK(rendered.find("row last") != std::string::npos);
    CHECK(rendered.find("STATUS_MARKER") != std::string::npos);

    // The cap is asked for on every frame, so a new setting or a resized
    // terminal applies to the next frame without rebuilding the component.
    max_lines = 20;
    rendered = render_in_window(input, 90, kTerminalRows);
    CHECK(visible_input_rows(rendered) == 20);
    CHECK(rendered.find("row last") != std::string::npos);
}

TEST_CASE("PromptInput - grows with its lines up to the cap, then scrolls",
          "[prompt_input][layout][input-height]") {
    std::string content = "row 0\nrow 1\nrow 2";
    int cursor = static_cast<int>(content.size());
    InputOption option;
    option.cursor_position = &cursor;
    option.multiline = true;
    auto input = tui::PromptInput(&content, "", option, {}, [] { return 6; });
    input->TakeFocus();
    CHECK(visible_input_rows(render_in_window(input, 60, 40)) == 3);

    content += "\nrow 3\nrow 4\nrow 5\nrow 6\nrow 7";
    cursor = static_cast<int>(content.size());
    const auto rendered = render_in_window(input, 60, 40);
    CHECK(visible_input_rows(rendered) == 6);
    CHECK(rendered.find("row 7") != std::string::npos);

    // Without a cap of its own the input keeps the historical ten rows.
    std::string long_content;
    for (int i = 0; i < 30; ++i) long_content += "row " + std::to_string(i) + '\n';
    long_content += "row last";
    int long_cursor = static_cast<int>(long_content.size());
    auto uncapped = make_input(long_content, long_cursor, true);
    uncapped->TakeFocus();
    CHECK(visible_input_rows(render_in_window(uncapped, 60, 40)) == 10);
}

TEST_CASE("PromptInput - a new line grows the prompt by exactly one row",
          "[prompt_input][layout][input-height]") {
    // Regression: split_lines() used to give a text ending in '\n' two
    // trailing empty lines, so Shift+Enter grew the box by two rows and the
    // frame scrolled one blank row past the cursor.
    std::string content = "row 0\nrow 1";
    int cursor = static_cast<int>(content.size());
    InputOption option;
    option.cursor_position = &cursor;
    option.multiline = true;
    auto input = tui::PromptInput(&content, "", option, {}, [] { return 20; });
    input->TakeFocus();

    const auto rows_above_status = [&] {
        const auto rendered = render_in_window(input, 40, 30);
        std::vector<std::string> lines;
        std::size_t start = 0;
        while (start < rendered.size()) {
            const auto end = std::min(rendered.find('\n', start), rendered.size());
            lines.push_back(rendered.substr(start, end - start));
            start = end + 1;
        }
        int first_row = -1;
        int status = -1;
        for (int i = 0; i < static_cast<int>(lines.size()); ++i) {
            if (first_row < 0 && lines[i].find("row 0") != std::string::npos) first_row = i;
            if (lines[i].find("STATUS_MARKER") != std::string::npos) status = i;
        }
        return status - first_row;
    };
    CHECK(rows_above_status() == 2);
    REQUIRE(input->OnEvent(Event::Special("\x1B[27;2;13~")));  // Shift+Enter
    REQUIRE(content == "row 0\nrow 1\n");
    CHECK(rows_above_status() == 3);
}

// ── Mouse wheel ───────────────────────────────────────────────────────────────

namespace {

constexpr int kWheelWindowWidth = 40;
constexpr int kWheelWindowHeight = 30;
// render_in_window draws the input's last row just above the status line.
constexpr int kInputRow = kWheelWindowHeight - 2;

Event wheel_at(Mouse::Button button, int y) {
    Mouse mouse;
    mouse.button = button;
    mouse.motion = Mouse::Pressed;
    mouse.x = 1;
    mouse.y = y;
    return Event::Mouse("", mouse);
}

struct WheelRig {
    std::string content;
    int cursor = 0;
    std::vector<int> overscrolls;
    bool overscroll_result = true;
    ftxui::Component input;

    explicit WheelRig(std::string text) : content(std::move(text)) {
        cursor = static_cast<int>(content.size());
        InputOption option;
        option.cursor_position = &cursor;
        option.multiline = true;
        input = tui::PromptInput(&content, "", option, {}, [] { return 6; },
                                 [this](int direction) {
                                     overscrolls.push_back(direction);
                                     return overscroll_result;
                                 });
        input->TakeFocus();
        static_cast<void>(render_in_window(input, kWheelWindowWidth, kWheelWindowHeight));
    }

    int cursor_line() const {
        return static_cast<int>(std::count(content.begin(), content.begin() + cursor, '\n'));
    }
};

std::string numbered_rows(int count) {
    std::string text;
    for (int i = 0; i < count; ++i) {
        if (i > 0) text += '\n';
        text += "row " + std::to_string(i);
    }
    return text;
}

} // namespace

TEST_CASE("PromptInput - the wheel over a short draft goes past it",
          "[prompt_input][wheel]") {
    WheelRig rig("one line");
    CHECK(rig.input->OnEvent(wheel_at(Mouse::WheelUp, kInputRow)));
    CHECK(rig.input->OnEvent(wheel_at(Mouse::WheelDown, kInputRow)));
    CHECK(rig.overscrolls == std::vector<int>{-1, 1});
    CHECK(rig.content == "one line");

    // An unused notch is left to what sits behind the input.
    rig.overscroll_result = false;
    CHECK_FALSE(rig.input->OnEvent(wheel_at(Mouse::WheelUp, kInputRow)));
}

TEST_CASE("PromptInput - the wheel elsewhere is not the input's",
          "[prompt_input][wheel]") {
    WheelRig rig("one line");
    CHECK_FALSE(rig.input->OnEvent(wheel_at(Mouse::WheelUp, 0)));
    CHECK(rig.overscrolls.empty());
}

TEST_CASE("PromptInput - the wheel scrolls a tall draft before going past it",
          "[prompt_input][wheel]") {
    WheelRig rig(numbered_rows(20));
    REQUIRE(rig.cursor_line() == 19);

    REQUIRE(rig.input->OnEvent(wheel_at(Mouse::WheelUp, kInputRow)));
    CHECK(rig.cursor_line() == 18);
    REQUIRE(rig.input->OnEvent(wheel_at(Mouse::WheelDown, kInputRow)));
    CHECK(rig.cursor_line() == 19);

    // At the last row the gesture that scrolled the draft stops there...
    CHECK(rig.input->OnEvent(wheel_at(Mouse::WheelDown, kInputRow)));
    CHECK(rig.overscrolls.empty());

    // ...and only a fresh one reaches past it.
    std::this_thread::sleep_for(tui::WheelStepGate::kGestureGap + std::chrono::milliseconds(50));
    CHECK(rig.input->OnEvent(wheel_at(Mouse::WheelDown, kInputRow)));
    CHECK(rig.overscrolls == std::vector<int>{1});
    CHECK(rig.content == numbered_rows(20));
}

TEST_CASE("WheelStepGate - one step per gesture",
          "[prompt_input][wheel]") {
    using namespace std::chrono_literals;
    tui::WheelStepGate gate;
    auto now = tui::WheelStepGate::Clock::time_point{} + 1h;

    CHECK(gate.admit(-1, now));
    // However long the gesture lasts, its other notches are held back.
    for (int i = 0; i < 40; ++i) {
        now += 100ms;
        CHECK_FALSE(gate.admit(-1, now));
    }

    // Reversing starts a gesture at once.
    now += 20ms;
    CHECK(gate.admit(1, now));
    // So does a pause longer than a momentum tail.
    now += tui::WheelStepGate::kGestureGap + 1ms;
    CHECK(gate.admit(1, now));
}

TEST_CASE("WheelStepGate - a trackpad swipe and its momentum tail are one step",
          "[prompt_input][wheel]") {
    using namespace std::chrono_literals;
    // Gaps between the notches of one swipe on a MacBook trackpad in
    // Terminal.app, recorded with a probe: the fading momentum tail spreads
    // the last notches up to 150 ms apart.
    constexpr int kGapsMs[] = {
        8, 17, 8, 8, 8, 17, 0, 8, 8, 8, 17, 0, 17, 0, 8, 8, 17, 8, 8, 8, 17, 0,
        8, 8, 9, 8, 8, 8, 8, 8, 8, 8, 8, 8, 9, 8, 8, 8, 25, 0, 33, 0, 0, 33, 0,
        33, 0, 42, 0, 50, 0, 50, 0, 78, 150};
    tui::WheelStepGate gate;
    auto now = tui::WheelStepGate::Clock::time_point{} + 1h;
    int steps = gate.admit(-1, now) ? 1 : 0;
    for (const int gap : kGapsMs) {
        now += std::chrono::milliseconds(gap);
        steps += gate.admit(-1, now) ? 1 : 0;
    }
    CHECK(steps == 1);
}

TEST_CASE("wheel_direction - only wheel notches have one",
          "[prompt_input][wheel]") {
    CHECK(tui::wheel_direction(wheel_at(Mouse::WheelUp, 0)) == -1);
    CHECK(tui::wheel_direction(wheel_at(Mouse::WheelDown, 0)) == 1);
    CHECK(tui::wheel_direction(wheel_at(Mouse::Left, 0)) == 0);
    CHECK(tui::wheel_direction(Event::ArrowUp) == 0);
}
