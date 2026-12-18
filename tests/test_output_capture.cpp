#include <catch2/catch_test_macros.hpp>

#include "core/tools/shell/OutputCapture.hpp"

#include <string>
#include <string_view>

using core::tools::detail::OutputCapture;

namespace {

constexpr std::string_view kPrefix = "\n#:";

/// Appends as the session does: the sentinel is searched after every read.
std::optional<OutputCapture::Sentinel> read(OutputCapture& capture, std::string_view chunk) {
    capture.append(chunk);
    return capture.find(kPrefix);
}

} // namespace

TEST_CASE("OutputCapture keeps output under its cap whole", "[shell][capture]") {
    OutputCapture capture(16, 4, 100);
    CHECK_FALSE(read(capture, "hello "));
    CHECK_FALSE(read(capture, "world\n"));
    CHECK(capture.take() == "hello world\n");
}

TEST_CASE("OutputCapture keeps the head and the tail of output past its cap", "[shell][capture]") {
    OutputCapture capture(16, 8, 100);
    CHECK_FALSE(read(capture, "0123456789"));
    CHECK_FALSE(read(capture, "abcdefghij"));        // crosses the cap
    CHECK_FALSE(read(capture, "klmnopqrst\nEND\n")); // the end that explains a failure
    const auto out = capture.take();
    CHECK(out.starts_with("01234567\n... [OUTPUT TRUNCATED AT 16 bytes: "));
    CHECK(out.find("bytes omitted; the last 4 bytes follow") != std::string::npos);
    // The tail starts on the whole line that begins inside it.
    CHECK(out.ends_with("] ...\nEND\n"));
}

TEST_CASE("OutputCapture finds a sentinel completed by the read that crosses the cap",
          "[shell][capture]") {
    OutputCapture capture(16, 8, 100);
    CHECK_FALSE(read(capture, "0123456789ab\n#"));
    CHECK_FALSE(read(capture, ":3"));  // its line is not complete yet
    const auto sentinel = read(capture, "\n");
    REQUIRE(sentinel);
    std::string& text = capture.active();
    CHECK(text.substr(sentinel->start, sentinel->end - sentinel->start) == "\n#:3");
    text.resize(sentinel->start);
    CHECK(capture.take().ends_with("ab"));
}

TEST_CASE("OutputCapture does not cut the head through a sentinel", "[shell][capture]") {
    // The head would end after "\n#", the first two bytes of the sentinel.
    OutputCapture capture(16, 4, 100);
    CHECK_FALSE(read(capture, "0123456789\n#"));
    const auto sentinel = read(capture, ":0\nXYZ");
    REQUIRE(sentinel);
    CHECK(capture.active().substr(sentinel->start, 4) == "\n#:0");
}

TEST_CASE("OutputCapture reports a command that writes far past its cap", "[shell][capture]") {
    OutputCapture capture(16, 8, 32);
    capture.append(std::string(48, 'x'));
    CHECK_FALSE(capture.runaway());
    capture.append("y");
    CHECK(capture.runaway());
}
