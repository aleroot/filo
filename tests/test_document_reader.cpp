#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "tui/DocumentLink.hpp"
#include "tui/DocumentPane.hpp"
#include "tui/DocumentReader.hpp"
#include "tui/DocumentView.hpp"
#include "tui/MarkdownRenderer.hpp"

#include <ftxui/dom/elements.hpp>
#include <ftxui/dom/node.hpp>
#include <ftxui/dom/selection.hpp>
#include <ftxui/screen/screen.hpp>

#include <zlib.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <atomic>
#include <map>
#include <memory>
#include <random>
#include <unistd.h>
#include <tuple>
#include <unordered_map>
#include <string>
#include <thread>
#include <vector>

using Catch::Matchers::ContainsSubstring;
using tui::DocumentTarget;

namespace {

[[nodiscard]] std::string strip_sgr(const std::string& raw) {
    std::string out;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '\x1b' && i + 1 < raw.size() && raw[i + 1] == ']') {
            // OSC 8 hyperlinks: skip to the string terminator.
            const auto end = raw.find("\x1b\\", i);
            if (end == std::string::npos) break;
            i = end + 1;
            continue;
        }
        if (raw[i] == '\x1b' && i + 1 < raw.size() && raw[i + 1] == '[') {
            i += 2;
            while (i < raw.size() && !(raw[i] >= '@' && raw[i] <= '~')) ++i;
            continue;
        }
        out.push_back(raw[i]);
    }
    return out;
}

[[nodiscard]] std::string draw(ftxui::Element element, int width, int height) {
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(width),
                                        ftxui::Dimension::Fixed(height));
    ftxui::Render(screen, element);
    return strip_sgr(screen.ToString());
}

/// A directory of its own, removed with everything in it.
class TempDir {
public:
    TempDir()
        : path_(std::filesystem::temp_directory_path()
                / std::format("filo-doc-{}-{}-{}", ::getpid(), std::random_device{}(),
                              counter_.fetch_add(1))) {
        std::filesystem::create_directories(path_);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    [[nodiscard]] const std::filesystem::path& path() const { return path_; }
    std::filesystem::path write(const std::string& name, const std::string& content) const {
        const auto file = path_ / name;
        std::ofstream(file, std::ios::binary) << content;
        return file;
    }

private:
    static inline std::atomic<int> counter_{0};
    std::filesystem::path path_;
};

[[nodiscard]] std::string numbered(int lines) {
    std::string content;
    for (int i = 1; i <= lines; ++i) content += std::format("Line {}\n", i);
    return content;
}

[[nodiscard]] ftxui::Event click(int x, int y, ftxui::Mouse::Motion motion = ftxui::Mouse::Pressed) {
    ftxui::Mouse mouse;
    mouse.button = ftxui::Mouse::Left;
    mouse.motion = motion;
    mouse.x = x;
    mouse.y = y;
    return ftxui::Event::Mouse("", mouse);
}

} // namespace

TEST_CASE("Local file links are read in every spelling models use", "[document][links]") {
    using tui::parse_document_link;
    CHECK(parse_document_link("/abs/app.py") == DocumentTarget{"/abs/app.py", std::nullopt});
    CHECK(parse_document_link("/abs/app.py:12") == DocumentTarget{"/abs/app.py", 12});
    CHECK(parse_document_link("/abs/app.py:12:3") == DocumentTarget{"/abs/app.py", 12});
    CHECK(parse_document_link("src/app.py#L12") == DocumentTarget{"src/app.py", 12});
    CHECK(parse_document_link("src/app.py#L12-L20") == DocumentTarget{"src/app.py", 12});
    CHECK(parse_document_link("src/app.py#L5C2") == DocumentTarget{"src/app.py", 5});
    CHECK(parse_document_link("file:///abs/a.md") == DocumentTarget{"/abs/a.md", std::nullopt});
    CHECK(parse_document_link("file://localhost/abs/a.md")
          == DocumentTarget{"/abs/a.md", std::nullopt});
    CHECK(parse_document_link("</abs/My Project/Report.md:3>")
          == DocumentTarget{"/abs/My Project/Report.md", 3});
    CHECK(parse_document_link("/abs/My%20Report.md") == DocumentTarget{"/abs/My Report.md", std::nullopt});
    CHECK(parse_document_link("README.md \"the readme\"") == DocumentTarget{"README.md", std::nullopt});
    CHECK(parse_document_link("~/notes.md") == DocumentTarget{"~/notes.md", std::nullopt});
    CHECK(parse_document_link("README.md:7") == DocumentTarget{"README.md", 7});

    // Not files.
    CHECK_FALSE(parse_document_link("https://example.com/a.md"));
    CHECK_FALSE(parse_document_link("mailto:someone@example.com"));
    CHECK_FALSE(parse_document_link("vscode://file/abs/a.md"));
    CHECK_FALSE(parse_document_link("#section"));
    CHECK_FALSE(parse_document_link(""));
}

TEST_CASE("A relative link resolves against its base, and ~ against home", "[document][links]") {
    const auto resolved = tui::resolve_document_target({"docs/../src/a.cpp", 4}, "/work");
    CHECK(resolved.path == std::filesystem::path("/work/src/a.cpp"));
    CHECK(resolved.line == 4);
    CHECK(tui::resolve_document_target({"/abs/b.md", {}}, "/work").path == "/abs/b.md");
}

TEST_CASE("A file link shows its label only; a web link keeps its URL", "[document][markdown]") {
    const auto output = draw(
        tui::render_markdown("See [bench.md](/tmp/x/bench.md:3) and [docs](https://example.com)."),
        100, 3);
    CHECK_THAT(output, ContainsSubstring("bench.md"));
    CHECK_FALSE(output.contains("/tmp/x/bench.md"));
    CHECK_THAT(output, ContainsSubstring("(https://example.com)"));
}

TEST_CASE("Markdown links record their boxes under their scope, wrapped ones in pieces",
          "[document][markdown]") {
    std::unordered_map<std::string, ftxui::Box> boxes;
    auto element = tui::render_markdown(
        "First [a long link label that wraps](/w/a.md) then [b](https://b.example).",
        tui::MarkdownRenderOptions{.links = {.hitboxes = &boxes, .scope = "msg-1"}});
    std::ignore = draw(element, 24, 6);

    std::map<std::size_t, std::size_t> pieces;
    for (const auto& [key, box] : boxes) {
        const auto ref = tui::parse_markdown_link_key(key);
        REQUIRE(ref);
        CHECK(ref->scope == "msg-1");
        CHECK(ref->href == (ref->ordinal == 0 ? "/w/a.md" : "https://b.example"));
        CHECK(box.x_max >= box.x_min);
        ++pieces[ref->ordinal];
    }
    REQUIRE(pieces.size() == 2);
    CHECK(pieces[0] > 1);  // the label wrapped over several rows
    CHECK_FALSE(tui::parse_markdown_link_key("turn-file-change:abc"));
}

TEST_CASE("A scroll window shows the rows it is given, from its offset", "[document][scroll]") {
    // The window keeps views into the content, which outlives the frame.
    const std::string content = numbered(40);
    tui::ScrollMetrics metrics;
    auto window = tui::render_document_content(content, tui::DocumentFormat::Markdown, {}, 10,
                                               &metrics);
    const auto output = draw(window, 30, 5);
    CHECK(metrics.content_rows >= 40);
    CHECK(metrics.viewport_rows == 5);
    CHECK(metrics.offset == 10);
    CHECK(metrics.fresh);
    CHECK_THAT(output, ContainsSubstring("Line 11"));
    CHECK_THAT(output, ContainsSubstring("Line 15"));
    CHECK_FALSE(output.contains("Line 16"));

    // Past the end it stops at the last page.
    auto past = tui::render_document_content(content, tui::DocumentFormat::Text, {}, 500,
                                             &metrics);
    CHECK_THAT(draw(past, 30, 5), ContainsSubstring("40 Line 40"));
    CHECK(metrics.offset == 35);

    // A line asked for is brought into view, a third of the way down.
    auto anchored = tui::render_document_content(content, tui::DocumentFormat::Text, {}, 0,
                                                 &metrics, 20);
    std::ignore = draw(anchored, 30, 9);
    CHECK(metrics.anchored);
    CHECK(metrics.offset == 19 - 3);
}

TEST_CASE("A Markdown table is laid out whole before it is scrolled", "[document][scroll]") {
    const std::string table = "| Names | Scan |\n|---|---|\n| 1,000 | 50.5 |\n| 10,000 | 450.6 |\n";
    tui::ScrollMetrics metrics;
    const std::string document = "# Title\n\n" + table;
    auto window = tui::render_document_content(document, tui::DocumentFormat::Markdown,
                                               {}, 3, &metrics);
    const auto output = draw(window, 40, 6);
    // The rows in view are the table's own, borders and all: no raw pipes.
    CHECK_FALSE(output.contains("|---|"));
    CHECK_THAT(output, ContainsSubstring("450.6"));
}

TEST_CASE("The scroll keys stay within the document", "[document][scroll]") {
    int offset = 0;
    CHECK(tui::handle_scroll_event(offset, ftxui::Event::PageDown, 10, 25));
    CHECK(offset == 10);
    CHECK(tui::handle_scroll_event(offset, ftxui::Event::End, 10, 25));
    CHECK(offset == 15);
    CHECK(tui::handle_scroll_event(offset, ftxui::Event::ArrowDown, 10, 25));
    CHECK(offset == 15);
    CHECK(tui::handle_scroll_event(offset, ftxui::Event::Character('k'), 10, 25));
    CHECK(offset == 14);
    CHECK(tui::handle_scroll_event(offset, ftxui::Event::Home, 10, 25));
    CHECK(offset == 0);
    CHECK_FALSE(tui::handle_scroll_event(offset, ftxui::Event::Character('z'), 10, 25));
}

TEST_CASE("Find matches lines ignoring case", "[document][find]") {
    CHECK(tui::find_document_lines("alpha\nBeta\nalphabet\n", "ALPHA") == std::vector<int>{1, 3});
    CHECK(tui::find_document_lines("alpha", "").empty());
    CHECK(tui::document_line_count("a\nb\n") == 2);
    CHECK(tui::document_line_count("a\nb") == 2);
    CHECK(tui::document_format("NOTES.MD") == tui::DocumentFormat::Markdown);
    CHECK(tui::document_format("main.cpp") == tui::DocumentFormat::Text);
}

TEST_CASE("The reader keeps one tab per file and reads a changed file again",
          "[document][reader]") {
    TempDir dir;
    const auto a = dir.write("a.md", "# A\n");
    const auto b = dir.write("b.txt", "one\ntwo\n");
    tui::DocumentReader reader;
    reader.open({a, {}});
    reader.open({b, 2});
    reader.open({a, {}});
    REQUIRE(reader.tabs().size() == 2);
    CHECK(reader.selected_index() == 0);
    CHECK(reader.tabs()[1].marked_line == 2);
    CHECK(reader.tabs()[0].format == tui::DocumentFormat::Markdown);

    // Same size, later time: still a change.
    reader.selected()->offset = 4;
    const auto generation = reader.selected()->generation;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    dir.write("a.md", "# B\n");
    std::filesystem::last_write_time(
        a, std::filesystem::last_write_time(a) + std::chrono::seconds(2));
    CHECK(reader.refresh(std::chrono::steady_clock::now() + std::chrono::hours(1)));
    CHECK(reader.selected()->content == "# B\n");
    CHECK(reader.selected()->generation > generation);
    CHECK(reader.selected()->offset == 4);  // the place is kept

    reader.close_selected();
    REQUIRE(reader.tabs().size() == 1);
    CHECK(reader.selected()->path == b);
}

TEST_CASE("The reader says why a file cannot be shown", "[document][reader]") {
    TempDir dir;
    tui::DocumentReader reader;
    reader.open({dir.path() / "missing.md", {}});
    CHECK_THAT(reader.selected()->problem, ContainsSubstring("does not exist"));
    reader.open({dir.write("blob.bin", std::string("PK\0\0data", 8)), {}});
    CHECK_THAT(reader.selected()->problem, ContainsSubstring("binary"));
    reader.open({dir.path(), {}});
    CHECK_THAT(reader.selected()->problem, ContainsSubstring("directory"));
}

TEST_CASE("The reader drops the oldest tab past its limit, never the one in front",
          "[document][reader]") {
    TempDir dir;
    tui::DocumentReader reader;
    for (std::size_t i = 0; i <= tui::DocumentReader::kMaxTabs; ++i) {
        reader.open({dir.write(std::format("{}.txt", i), "x"), {}});
    }
    CHECK(reader.tabs().size() == tui::DocumentReader::kMaxTabs);
    CHECK(reader.tabs().front().path.filename() == "1.txt");
    CHECK(reader.selected()->path.filename()
          == std::format("{}.txt", tui::DocumentReader::kMaxTabs));
}

TEST_CASE("Find marks the first match in view and steps through the rest", "[document][find]") {
    tui::DocumentTab tab{.content = "x\nneedle\ny\nneedle\nz\nneedle\n"};
    tui::DocumentFind find{.query = "needle"};
    REQUIRE(tui::find_in_document(find, tab, 3));
    CHECK(tab.marked_line == 4);
    tui::step_document_find(find, tab, 1);
    CHECK(tab.marked_line == 6);
    tui::step_document_find(find, tab, 1);
    CHECK(tab.marked_line == 2);
    tui::step_document_find(find, tab, -1);
    CHECK(tab.marked_line == 6);

    // The file was read again: the next step searches what it says now.
    tab.content = "needle\n";
    ++tab.generation;
    tui::step_document_find(find, tab, 1);
    CHECK(find.matches == std::vector<int>{1});
    CHECK(tab.marked_line == 1);
}

TEST_CASE("The pane follows a link to a file beside the document", "[document][pane]") {
    TempDir dir;
    dir.write("other.md", "# Other\n");
    const auto index = dir.write("index.md", "Read [the other one](other.md:1) next.\n");
    tui::DocumentPaneState pane;
    pane.show({index, {}});
    REQUIRE(pane.focused);

    // Draw a frame so the pane knows where its links are.
    std::ignore = draw(tui::render_document_pane(pane), 60, 12);
    CHECK(tui::handle_document_pane_event(pane, ftxui::Event::Tab).kind
          == tui::DocumentPaneAction::Kind::handled);
    CHECK(pane.reader.selected()->selected_link == 0);
    std::ignore = draw(tui::render_document_pane(pane), 60, 12);
    std::ignore = tui::handle_document_pane_event(pane, ftxui::Event::Return);
    REQUIRE(pane.reader.tabs().size() == 2);
    CHECK(pane.reader.selected()->path == dir.path() / "other.md");
    CHECK(pane.reader.selected()->marked_line == 1);
}

TEST_CASE("The pane hands web links to its host and owns keys only while focused",
          "[document][pane]") {
    TempDir dir;
    const auto doc = dir.write("doc.md", "See [site](https://example.com).\n");
    tui::DocumentPaneState pane;
    pane.show({doc, {}});
    const auto output = draw(tui::render_document_pane(pane), 70, 10);
    CHECK_THAT(output, ContainsSubstring("doc.md"));
    CHECK_THAT(output, ContainsSubstring("Esc hide"));

    std::ignore = tui::handle_document_pane_event(pane, ftxui::Event::Tab);
    std::ignore = draw(tui::render_document_pane(pane), 60, 10);
    const auto action = tui::handle_document_pane_event(pane, ftxui::Event::Return);
    CHECK(action.kind == tui::DocumentPaneAction::Kind::open_url);
    CHECK(action.url == "https://example.com");

    // F6 hands the keyboard back to the prompt and leaves the pane shown;
    // the prompt's keys, Esc included, are no longer the pane's.
    std::ignore = tui::handle_document_pane_event(pane, ftxui::Event::F6);
    CHECK_FALSE(pane.focused);
    CHECK(pane.open);
    CHECK(tui::handle_document_pane_event(pane, ftxui::Event::Character('a')).kind
          == tui::DocumentPaneAction::Kind::ignored);
    CHECK(tui::handle_document_pane_event(pane, ftxui::Event::Escape).kind
          == tui::DocumentPaneAction::Kind::ignored);
    CHECK_THAT(draw(tui::render_document_pane(pane), 70, 10), ContainsSubstring("F6 focus pane"));
    CHECK(tui::handle_document_pane_event(pane, ftxui::Event::F6).kind
          == tui::DocumentPaneAction::Kind::handled);
    CHECK(pane.focused);

    // Esc lets go of the link first, then hides the pane; the file stays for
    // F6 or /open to bring back.
    REQUIRE(pane.reader.selected()->selected_link);
    std::ignore = tui::handle_document_pane_event(pane, ftxui::Event::Escape);
    CHECK(pane.open);
    CHECK(pane.focused);
    std::ignore = tui::handle_document_pane_event(pane, ftxui::Event::Escape);
    CHECK_FALSE(pane.open);
    CHECK_FALSE(pane.focused);
    CHECK_FALSE(pane.reader.empty());
    CHECK(tui::handle_document_pane_event(pane, ftxui::Event::F6).kind
          == tui::DocumentPaneAction::Kind::handled);
    CHECK(pane.open);

    // q hides it as well.
    std::ignore = tui::handle_document_pane_event(pane, ftxui::Event::Character('q'));
    CHECK_FALSE(pane.open);
    CHECK_FALSE(pane.reader.empty());
}

TEST_CASE("Clicking a tab's × closes it, and the last one closes the pane", "[document][pane]") {
    TempDir dir;
    tui::DocumentPaneState pane;
    pane.show({dir.write("a.txt", "a"), {}});
    pane.show({dir.write("b.txt", "b"), {}});
    std::ignore = draw(tui::render_document_pane(pane), 60, 8);
    REQUIRE(pane.close_boxes.size() == 2);
    const auto close_b = pane.close_boxes[1];
    std::ignore = tui::handle_document_pane_event(pane, click(close_b.x_min, close_b.y_min));
    REQUIRE(pane.reader.tabs().size() == 1);
    std::ignore = draw(tui::render_document_pane(pane), 60, 8);
    const auto close_a = pane.close_boxes[0];
    std::ignore = tui::handle_document_pane_event(pane, click(close_a.x_min, close_a.y_min));
    CHECK(pane.reader.empty());
    CHECK_FALSE(pane.open);
}

TEST_CASE("A drag over the pane's text is left to the mouse selection",
          "[document][pane][selection]") {
    using Kind = tui::DocumentPaneAction::Kind;
    TempDir dir;
    tui::DocumentPaneState pane;
    pane.show({dir.write("a.txt", "alpha\nbeta\n"), {}});
    pane.show({dir.write("b.txt", "gamma\n"), {}});
    pane.focused = false;
    std::ignore = draw(tui::render_document_pane(pane), 60, 10);
    const auto body = pane.metrics.box;
    REQUIRE(body.y_max >= body.y_min);

    // FTXUI cancels a selection whenever the event that would move it is
    // claimed, so press, drag and release must all stay unclaimed.
    CHECK(tui::handle_document_pane_event(pane, click(body.x_min + 3, body.y_min)).kind
          == Kind::select);
    CHECK(pane.focused);
    CHECK(tui::handle_document_pane_event(
              pane, click(body.x_min + 6, body.y_min + 1, ftxui::Mouse::Moved)).kind
          == Kind::select);
    CHECK(tui::handle_document_pane_event(
              pane, click(body.x_min + 6, body.y_min + 1, ftxui::Mouse::Released)).kind
          == Kind::select);

    // The controls still claim their clicks.
    const auto tab_a = pane.tab_boxes[0];
    CHECK(tui::handle_document_pane_event(pane, click(tab_a.x_min, tab_a.y_min)).kind
          == Kind::handled);
    CHECK(pane.reader.selected()->path.filename() == "a.txt");
}

TEST_CASE("A selection over a text document copies the lines, not the line numbers",
          "[document][selection]") {
    const std::string content = numbered(30);
    auto window = tui::render_document_content(content, tui::DocumentFormat::Text, {}, 4,
                                               nullptr, std::nullopt);
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(40),
                                        ftxui::Dimension::Fixed(6));
    ftxui::Selection selection(0, 0, 39, 1);
    ftxui::Render(screen, window.get(), selection);
    CHECK(selection.GetParts() == "Line 5\nLine 6");
}

TEST_CASE("c puts the whole document on the clipboard", "[document][pane]") {
    TempDir dir;
    tui::DocumentPaneState pane;
    pane.show({dir.write("notes.md", "# Notes\n\nSome text.\n"), {}});
    const auto action = tui::handle_document_pane_event(pane, ftxui::Event::Character('c'));
    CHECK(action.kind == tui::DocumentPaneAction::Kind::copy);
    CHECK(action.text == "# Notes\n\nSome text.\n");

    // The host reports how it went in the footer, until the next key.
    pane.notice = "Copied";
    CHECK_THAT(draw(tui::render_document_pane(pane), 60, 8), ContainsSubstring("Copied"));
    std::ignore = tui::handle_document_pane_event(pane, ftxui::Event::ArrowDown);
    CHECK(pane.notice.empty());

    // While typing a search, c is a letter of the query.
    std::ignore = tui::handle_document_pane_event(pane, ftxui::Event::Character('/'));
    CHECK(tui::handle_document_pane_event(pane, ftxui::Event::Character('c')).kind
          == tui::DocumentPaneAction::Kind::handled);
    CHECK(pane.find.query == "c");
}

TEST_CASE("Ctrl+C reaches the app while the find prompt is open", "[document][pane]") {
    TempDir dir;
    tui::DocumentPaneState pane;
    pane.show({dir.write("f.txt", "text"), {}});
    std::ignore = tui::handle_document_pane_event(pane, ftxui::Event::Character('/'));
    REQUIRE(pane.find.editing);
    CHECK(tui::handle_document_pane_event(pane, ftxui::Event::Special("\x03")).kind
          == tui::DocumentPaneAction::Kind::ignored);
}

TEST_CASE("A file's C1 control characters never reach the terminal", "[document][reader]") {
    TempDir dir;
    tui::DocumentReader reader;
    reader.open({dir.write("c1.txt", "a\xC2\x9B" "31mb \xC3\xA9"), {}});
    CHECK(reader.selected()->content == "a31mb \xC3\xA9");
}

TEST_CASE("Keys that arrive before the next frame each move the pane", "[document][pane]") {
    TempDir dir;
    tui::DocumentPaneState pane;
    pane.show({dir.write("n.txt", numbered(100)), {}});
    std::ignore = draw(tui::render_document_pane(pane), 60, 14);
    std::ignore = tui::handle_document_pane_event(pane, ftxui::Event::ArrowDown);
    std::ignore = tui::handle_document_pane_event(pane, ftxui::Event::ArrowDown);
    CHECK(pane.reader.selected()->offset == 2);
}

TEST_CASE("The pane splits a wide terminal and takes a narrow one whole", "[document][pane]") {
    CHECK_FALSE(tui::document_pane_split_width(100));
    REQUIRE(tui::document_pane_split_width(160));
    CHECK(*tui::document_pane_split_width(160) == 72);
    CHECK(*tui::document_pane_split_width(400) == 110);
}

TEST_CASE("A file the agent shows never takes the keyboard or the user's tab",
          "[document][pane][agent]") {
    using Placement = tui::DocumentPaneState::Placement;
    TempDir dir;
    const auto plan = dir.write("plan.md", "# Plan\n");
    const auto notes = dir.write("notes.md", "# Notes\n");
    tui::DocumentPaneState pane;

    // A wide terminal: the pane opens beside the transcript, unfocused.
    CHECK(pane.show_for_agent({plan, 3}, /*can_split=*/true) == Placement::front);
    CHECK(pane.open);
    CHECK_FALSE(pane.focused);
    CHECK(pane.reader.selected()->path == plan);

    // While the user reads in the focused pane, a new file waits behind.
    pane.focused = true;
    CHECK(pane.show_for_agent({notes, {}}, true) == Placement::behind);
    CHECK(pane.reader.tabs().size() == 2);
    CHECK(pane.reader.selected()->path == plan);
    CHECK(pane.focused);

    // The file already in front is simply shown again.
    CHECK(pane.show_for_agent({plan, {}}, true) == Placement::front);
}

TEST_CASE("On a narrow terminal the agent's file waits for F6", "[document][pane][agent]") {
    using Placement = tui::DocumentPaneState::Placement;
    TempDir dir;
    const auto plan = dir.write("plan.md", "# Plan\n");
    tui::DocumentPaneState pane;

    CHECK(pane.show_for_agent({plan, {}}, /*can_split=*/false) == Placement::hidden);
    CHECK_FALSE(pane.open);
    CHECK_FALSE(pane.focused);
    // Hidden, the pane leaves every other key and click to the app.
    CHECK(tui::handle_document_pane_event(pane, ftxui::Event::Character('a')).kind
          == tui::DocumentPaneAction::Kind::ignored);
    CHECK(tui::handle_document_pane_event(pane, click(0, 0)).kind
          == tui::DocumentPaneAction::Kind::ignored);

    CHECK(tui::handle_document_pane_event(pane, ftxui::Event::F6).kind
          == tui::DocumentPaneAction::Kind::handled);
    CHECK(pane.open);
    CHECK(pane.focused);
    CHECK(pane.reader.selected()->path == plan);
}

TEST_CASE("A tab opened in the background leaves the selected one in front",
          "[document][reader]") {
    TempDir dir;
    tui::DocumentReader reader;
    reader.open({dir.write("a.txt", "a"), {}}, /*select=*/false);
    CHECK(reader.selected()->path == dir.path() / "a.txt");  // The first is always in front.
    reader.open({dir.write("b.txt", "b"), 1}, /*select=*/false);
    CHECK(reader.selected()->path == dir.path() / "a.txt");
    CHECK(reader.tabs().back().marked_line == 1);
}

namespace {

/// A 24-bit BMP of @p rows (top row first) of 0xRRGGBB pixels.
[[nodiscard]] std::string bmp(const std::vector<std::vector<std::uint32_t>>& rows) {
    const auto height = static_cast<std::uint32_t>(rows.size());
    const auto width = static_cast<std::uint32_t>(rows.front().size());
    const std::uint32_t stride = (width * 3 + 3) / 4 * 4;
    std::string out;
    const auto u16 = [&](std::uint32_t v) { out += static_cast<char>(v & 0xff); out += static_cast<char>((v >> 8) & 0xff); };
    const auto u32 = [&](std::uint32_t v) { u16(v & 0xffff); u16(v >> 16); };
    out += "BM";
    u32(54 + stride * height); u32(0); u32(54);
    u32(40); u32(width); u32(height); u16(1); u16(24); u32(0); u32(stride * height);
    u32(2835); u32(2835); u32(0); u32(0);
    for (auto row = rows.rbegin(); row != rows.rend(); ++row) {  // Stored bottom up.
        std::uint32_t written = 0;
        for (const auto rgb : *row) {
            out += static_cast<char>(rgb & 0xff);
            out += static_cast<char>((rgb >> 8) & 0xff);
            out += static_cast<char>((rgb >> 16) & 0xff);
            written += 3;
        }
        out.append(stride - written, '\0');
    }
    return out;
}

/// A PNG of @p width × @p height, @p color type at @p depth, whose scanlines
/// (filter byte first, every pass in order) are @p scanlines.
[[nodiscard]] std::string png(std::uint32_t width, std::uint32_t height, int depth, int color,
                              const std::string& scanlines, bool interlaced = false,
                              const std::string& palette = {},
                              const std::string& transparency = {}) {
    std::string out = "\x89PNG\r\n\x1a\n";
    const auto be32 = [](std::string& s, std::uint32_t v) {
        for (int shift = 24; shift >= 0; shift -= 8) s += static_cast<char>((v >> shift) & 0xff);
    };
    const auto chunk = [&](std::string_view type, const std::string& data) {
        be32(out, static_cast<std::uint32_t>(data.size()));
        out += type;
        out += data;
        be32(out, 0);  // The reader does not check CRCs.
    };
    std::string header;
    be32(header, width);
    be32(header, height);
    header += {static_cast<char>(depth), static_cast<char>(color), 0, 0,
               static_cast<char>(interlaced ? 1 : 0)};
    chunk("IHDR", header);
    if (!palette.empty()) chunk("PLTE", palette);
    if (!transparency.empty()) chunk("tRNS", transparency);
    uLongf size = compressBound(static_cast<uLong>(scanlines.size()));
    std::string compressed(size, '\0');
    compress(reinterpret_cast<Bytef*>(compressed.data()), &size,
             reinterpret_cast<const Bytef*>(scanlines.data()), static_cast<uLong>(scanlines.size()));
    compressed.resize(size);
    // Split in two: a picture's data may span several chunks.
    chunk("IDAT", compressed.substr(0, compressed.size() / 2));
    chunk("IDAT", compressed.substr(compressed.size() / 2));
    chunk("IEND", {});
    return out;
}

/// The kept pixel at @p x, @p y as {r, g, b, a} (premultiplied).
[[nodiscard]] std::vector<int> pixel(const tui::DocumentImage& image, int x, int y) {
    const auto* p = image.rgba.data() + (static_cast<std::size_t>(y) * image.width + x) * 4;
    return {p[0], p[1], p[2], p[3]};
}

[[nodiscard]] std::string bytes(std::initializer_list<int> values) {
    std::string out;
    for (const int v : values) out += static_cast<char>(v);
    return out;
}

} // namespace

TEST_CASE("PNG rows are unfiltered with every filter", "[document][image]") {
    // RGB 8-bit, 2×5: row 0 None, then Sub, Up, Average, Paeth, each
    // encoding the same two pixels {10,20,30} {40,60,80}.
    std::string rows = bytes({0, 10, 20, 30, 40, 60, 80});
    rows += bytes({1, 10, 20, 30, 30, 40, 50});        // Sub: minus the pixel left.
    rows += bytes({2, 0, 0, 0, 0, 0, 0});              // Up: same as above.
    rows += bytes({3, 5, 10, 15, 15, 20, 25});         // Average of left and up.
    rows += bytes({4, 0, 0, 0, 0, 0, 0});              // Paeth picks up.
    const auto image = tui::decode_document_image(png(2, 5, 8, 2, rows));
    REQUIRE(image.has_value());
    CHECK(image->kind == "PNG");
    for (int y = 0; y < 5; ++y) {
        CHECK(pixel(*image, 0, y) == std::vector<int>{10, 20, 30, 255});
        CHECK(pixel(*image, 1, y) == std::vector<int>{40, 60, 80, 255});
    }
}

TEST_CASE("PNG palettes, transparency, bit depths and interlacing", "[document][image]") {
    SECTION("2-bit palette with a transparent entry") {
        const auto image = tui::decode_document_image(
            png(4, 1, 2, 3, bytes({0, 0b00'01'10'01}), false,
                bytes({255, 0, 0, 0, 255, 0, 0, 0, 255}), bytes({255, 0})));
        REQUIRE(image.has_value());
        CHECK(pixel(*image, 0, 0) == std::vector<int>{255, 0, 0, 255});
        CHECK(pixel(*image, 1, 0) == std::vector<int>{0, 0, 0, 0});  // Clear, premultiplied.
        CHECK(pixel(*image, 2, 0) == std::vector<int>{0, 0, 255, 255});
    }
    SECTION("16-bit grey keeps the high byte; the keyed grey is clear") {
        const auto image = tui::decode_document_image(
            png(2, 1, 16, 0, bytes({0, 0x12, 0x34, 0xab, 0xcd}), false, {}, bytes({0x12, 0x34})));
        REQUIRE(image.has_value());
        CHECK(pixel(*image, 0, 0)[3] == 0);
        CHECK(pixel(*image, 1, 0) == std::vector<int>{0xab, 0xab, 0xab, 255});
    }
    SECTION("1-bit grey scales to black and white") {
        const auto image = tui::decode_document_image(png(3, 1, 1, 0, bytes({0, 0b101'00000})));
        REQUIRE(image.has_value());
        CHECK(pixel(*image, 0, 0) == std::vector<int>{255, 255, 255, 255});
        CHECK(pixel(*image, 1, 0) == std::vector<int>{0, 0, 0, 255});
    }
    SECTION("Adam7: a 2×2 grey picture in passes 1, 6 and 7") {
        // Pass 1 holds (0,0); pass 6 holds (1,0); pass 7 holds row 1.
        const auto image = tui::decode_document_image(
            png(2, 2, 8, 0, bytes({0, 10, 0, 20, 0, 30, 40}), true));
        REQUIRE(image.has_value());
        CHECK(pixel(*image, 0, 0)[0] == 10);
        CHECK(pixel(*image, 1, 0)[0] == 20);
        CHECK(pixel(*image, 0, 1)[0] == 30);
        CHECK(pixel(*image, 1, 1)[0] == 40);
    }
}

TEST_CASE("Damaged or unsupported pictures are refused", "[document][image]") {
    const auto good = png(2, 1, 8, 6, bytes({0, 1, 2, 3, 255, 4, 5, 6, 255}));
    REQUIRE(tui::decode_document_image(good).has_value());
    CHECK_FALSE(tui::decode_document_image(good.substr(0, good.size() - 20)).has_value());
    // Rows short of what the header promises.
    CHECK_FALSE(tui::decode_document_image(png(2, 2, 8, 6, bytes({0, 1, 2, 3, 4}))).has_value());
    // An unknown filter.
    CHECK_FALSE(tui::decode_document_image(png(1, 1, 8, 0, bytes({9, 1}))).has_value());
    // A header claiming far more pixels than its data could hold.
    CHECK_FALSE(tui::decode_document_image(png(8000, 8000, 16, 6, bytes({0}))).has_value());
    // JPEG is not decoded: it reads as any binary file.
    CHECK_FALSE(tui::looks_like_document_image("\xff\xd8\xff\xe0"));
}

TEST_CASE("A picture opens as a picture, a binary file as a notice", "[document][image]") {
    TempDir dir;
    tui::DocumentReader reader;
    reader.open({dir.write("shot.png", bmp({{0xff0000, 0x00ff00}, {0x0000ff, 0xffffff}}))});
    const auto* tab = reader.selected();
    REQUIRE(tab != nullptr);
    CHECK(tab->problem.empty());
    REQUIRE(tab->image != nullptr);
    CHECK(tab->image->kind == "BMP");
    CHECK(tab->image->source_width == 2);
    CHECK(tab->image->source_height == 2);

    reader.open({dir.write("blob.bin", std::string("\x01\x00\x02", 3))});
    CHECK(reader.selected()->image == nullptr);
    CHECK(reader.selected()->problem == "This is a binary file.");

    reader.open({dir.write("broken.png", std::string("\x89PNG\r\n\x1a\n\0\0\0\0", 12))});
    CHECK(reader.selected()->image == nullptr);
    CHECK(reader.selected()->problem == "This picture cannot be shown.");
}

TEST_CASE("A picture is drawn two pixels a cell, centred and never enlarged", "[document][image]") {
    const auto decoded =
        tui::decode_document_image(bmp({{0xff0000, 0x00ff00}, {0x0000ff, 0xffffff}}));
    REQUIRE(decoded.has_value());
    auto element = tui::render_document_image(std::make_shared<const tui::DocumentImage>(*decoded));
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(6), ftxui::Dimension::Fixed(3));
    ftxui::Render(screen, element);

    using ftxui::Color;
    CHECK(screen.PixelAt(2, 0).character == "▀");
    CHECK(screen.PixelAt(2, 0).foreground_color == Color::RGB(255, 0, 0));
    CHECK(screen.PixelAt(2, 0).background_color == Color::RGB(0, 0, 255));
    CHECK(screen.PixelAt(3, 0).foreground_color == Color::RGB(0, 255, 0));
    CHECK(screen.PixelAt(3, 0).background_color == Color::RGB(255, 255, 255));
    CHECK(screen.PixelAt(1, 0).character != "▀");
    CHECK(screen.PixelAt(2, 1).character != "▀");
}

TEST_CASE("A large picture is reduced to fit, averaging what it drops", "[document][image]") {
    std::vector<std::vector<std::uint32_t>> rows(4, std::vector<std::uint32_t>(8));
    for (auto& row : rows) {
        for (std::size_t x = 0; x < row.size(); ++x) row[x] = x % 2 == 0 ? 0xffffff : 0x000000;
    }
    const auto decoded = tui::decode_document_image(bmp(rows));
    REQUIRE(decoded.has_value());
    auto element = tui::render_document_image(std::make_shared<const tui::DocumentImage>(*decoded));
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(4), ftxui::Dimension::Fixed(1));
    ftxui::Render(screen, element);
    // 8×4 into 4 columns × 2 half rows: each kept pixel is one white and one black.
    CHECK(screen.PixelAt(0, 0).foreground_color == ftxui::Color::RGB(128, 128, 128));
    CHECK(screen.PixelAt(3, 0).background_color == ftxui::Color::RGB(128, 128, 128));
}
