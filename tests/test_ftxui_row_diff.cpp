// Filo patches FTXUI (cmake/patches/ftxui-row-diff-output.patch) so a frame
// sends the terminal only the rows that changed. These tests drive a real
// FTXUI App and read what it writes to stdout.
#include <catch2/catch_test_macros.hpp>

#include <chrono>

#include <ftxui/component/app.hpp>
#include <ftxui/component/component.hpp>
#include <ftxui/component/loop.hpp>
#include <ftxui/dom/elements.hpp>

#include <iostream>
#include <sstream>
#include <string>
#include <thread>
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

TEST_CASE("FTXUI sends only the rows that changed since the last frame",
          "[tui][ftxui_patch][row_diff]") {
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
    const auto full_frame_at = std::chrono::steady_clock::now();
    for (const auto& row : rows) {
        CHECK(contains(first, row));
    }

    rows[1] = "BRAVO-changed";
    const auto second = draw();
    const auto third = draw();
    // FTXUI resends the whole frame once a second; a runner stalled that long
    // would see full frames here and prove nothing about the diff.
    if (std::chrono::steady_clock::now() - full_frame_at >= std::chrono::milliseconds(900)) {
        SKIP("the runner took too long between frames to observe a diff");
    }
    CHECK(contains(second, "BRAVO-changed"));
    CHECK_FALSE(contains(second, "alpha-row"));
    CHECK_FALSE(contains(second, "charlie-row"));
    CHECK_FALSE(contains(second, "delta-row"));
    // The last row is always written: the cursor must end where FTXUI's
    // cursor placement expects it.
    CHECK(contains(second, "echo-row"));
    CHECK(second.size() < first.size());

    // A frame with no change carries no row content but the last.
    CHECK_FALSE(contains(third, "BRAVO-changed"));
    CHECK(contains(third, "echo-row"));

    // At least once a second the whole frame is sent again, so a terminal
    // cleared behind FTXUI's back heals.
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    const auto refreshed = draw();
    for (const auto& row : rows) {
        CHECK(contains(refreshed, row));
    }
}

TEST_CASE("FTXUI sends the whole frame again after the terminal was handed back",
          "[tui][ftxui_patch][row_diff]") {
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
