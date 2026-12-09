// While a model streams, a frame differs from the previous one by a row or
// two. Filo relies on FTXUI (#1384, in the pinned commit) sending the terminal
// only the cells that changed instead of the whole screen on every frame.
// These tests drive a real FTXUI App and read what it writes to stdout.
#include <catch2/catch_test_macros.hpp>

#include <ftxui/component/app.hpp>
#include <ftxui/component/component.hpp>
#include <ftxui/component/loop.hpp>
#include <ftxui/dom/elements.hpp>

#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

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

bool contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

} // namespace

TEST_CASE("FTXUI sends only what changed since the last frame", "[tui][ftxui][row_diff]") {
    CoutCapture capture;
    std::vector<std::string> rows = {"alpha-row", "bravo-row", "charlie-row", "delta-row",
                                     "echo-row"};
    auto app = ftxui::App::FixedSize(30, 5);
    auto component = ftxui::Renderer([&] {
        ftxui::Elements lines;
        for (const auto& row : rows) lines.push_back(ftxui::text(row));
        return ftxui::vbox(std::move(lines));
    });
    ftxui::Loop loop(&app, component);

    auto draw = [&] {
        app.PostEvent(ftxui::Event::Custom);
        loop.RunOnce();
        return capture.take();
    };

    const auto first = draw();
    for (const auto& row : rows) {
        CHECK(contains(first, row));
    }

    rows[1] = "ZZZZZZZZZZZZZ";
    const auto second = draw();
    CHECK(contains(second, "ZZZZZZZZZZZZZ"));
    for (const auto* unchanged : {"alpha-row", "charlie-row", "delta-row", "echo-row"}) {
        CHECK_FALSE(contains(second, unchanged));
    }
    CHECK(second.size() < first.size());

    // A frame with no change carries no row content.
    const auto third = draw();
    CHECK_FALSE(contains(third, "ZZZZZZZZZZZZZ"));
    CHECK_FALSE(contains(third, "echo-row"));
}

TEST_CASE("FTXUI sends the whole frame again after the terminal was handed back",
          "[tui][ftxui][row_diff]") {
    CoutCapture capture;
    auto app = ftxui::App::FixedSize(20, 3);
    auto component = ftxui::Renderer([] {
        return ftxui::vbox({ftxui::text("top-line"), ftxui::text("mid-line"),
                            ftxui::text("end-line")});
    });
    ftxui::Loop loop(&app, component);
    app.PostEvent(ftxui::Event::Custom);
    loop.RunOnce();
    capture.take();

    // An external editor or a login prompt ran in the terminal meanwhile.
    app.WithRestoredIO([] {})();
    app.PostEvent(ftxui::Event::Custom);
    loop.RunOnce();
    const auto after = capture.take();
    CHECK(contains(after, "top-line"));
    CHECK(contains(after, "mid-line"));
}
