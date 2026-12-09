// Filo patches FTXUI (cmake/patches/ftxui-drain-input.patch) so one loop
// iteration reads all queued terminal input. Unpatched, it read 128 bytes per
// iteration and drew a frame in between, so a 100 KB paste took ~800 frames.
#include <catch2/catch_test_macros.hpp>

#include <ftxui/component/app.hpp>
#include <ftxui/component/component.hpp>
#include <ftxui/component/loop.hpp>
#include <ftxui/dom/elements.hpp>

#include <iostream>
#include <sstream>
#include <string>

#include <unistd.h>

namespace {

/// Sends std::cout to a buffer while alive.
class CoutSink {
public:
    CoutSink() : previous_(std::cout.rdbuf(buffer_.rdbuf())) {}
    ~CoutSink() { std::cout.rdbuf(previous_); }
    CoutSink(const CoutSink&) = delete;
    CoutSink& operator=(const CoutSink&) = delete;

private:
    std::ostringstream buffer_;
    std::streambuf* previous_;
};

/// Puts the read end of a pipe on stdin while alive; FTXUI reads its input
/// from STDIN_FILENO whether or not it is a terminal.
class StdinPipe {
public:
    StdinPipe() {
        REQUIRE(pipe(fds_) == 0);
        saved_stdin_ = dup(STDIN_FILENO);
        REQUIRE(saved_stdin_ >= 0);
        REQUIRE(dup2(fds_[0], STDIN_FILENO) == STDIN_FILENO);
    }
    ~StdinPipe() {
        dup2(saved_stdin_, STDIN_FILENO);
        close(saved_stdin_);
        close(fds_[0]);
        close(fds_[1]);
    }
    StdinPipe(const StdinPipe&) = delete;
    StdinPipe& operator=(const StdinPipe&) = delete;

    void write_all(const std::string& bytes) {
        std::size_t written = 0;
        while (written < bytes.size()) {
            const auto n = ::write(fds_[1], bytes.data() + written, bytes.size() - written);
            REQUIRE(n > 0);
            written += static_cast<std::size_t>(n);
        }
    }

private:
    int fds_[2] = {-1, -1};
    int saved_stdin_ = -1;
};

} // namespace

TEST_CASE("FTXUI reads all queued input in one loop iteration",
          "[tui][ftxui_patch][drain_input]") {
    CoutSink sink;
    {
        StdinPipe input;
        // Below the smallest pipe buffer (16 KB on macOS), so it is all queued
        // before the loop reads, and well past the old 128-byte read.
        constexpr std::size_t kPasted = 12'000;
        std::string pasted(kPasted, 'x');
        input.write_all(pasted);

        std::size_t characters = 0;
        auto app = ftxui::App::FixedSize(20, 3);
        auto component = ftxui::CatchEvent(
            ftxui::Renderer([] { return ftxui::text("prompt"); }),
            [&](const ftxui::Event& event) {
                if (event.is_character()) ++characters;
                return event.is_character();
            });
        ftxui::Loop loop(&app, component);
        loop.RunOnce();
        CHECK(characters == kPasted);
    }
}
