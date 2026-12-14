#include <catch2/catch_test_macros.hpp>

#include "core/utils/AsciiUtils.hpp"
#include "core/utils/StringUtils.hpp"

TEST_CASE("ascii::to_lower lowercases only ASCII uppercase letters", "[utils][ascii]") {
    REQUIRE(core::utils::ascii::to_lower('A') == 'a');
    REQUIRE(core::utils::ascii::to_lower('Z') == 'z');
    REQUIRE(core::utils::ascii::to_lower('m') == 'm');
    REQUIRE(core::utils::ascii::to_lower('0') == '0');
    REQUIRE(core::utils::ascii::to_lower('-') == '-');
}

TEST_CASE("ascii::is_ascii rejects non-ASCII bytes", "[utils][ascii]") {
    REQUIRE(core::utils::ascii::is_ascii("plain ASCII"));
    REQUIRE(core::utils::ascii::is_ascii(""));
    REQUIRE_FALSE(core::utils::ascii::is_ascii("caf\xc3\xa9"));
}

TEST_CASE("ascii::is_alnum recognizes ASCII letters and digits", "[utils][ascii]") {
    REQUIRE(core::utils::ascii::is_alnum(static_cast<unsigned char>('a')));
    REQUIRE(core::utils::ascii::is_alnum(static_cast<unsigned char>('Z')));
    REQUIRE(core::utils::ascii::is_alnum(static_cast<unsigned char>('9')));

    REQUIRE_FALSE(core::utils::ascii::is_alnum(static_cast<unsigned char>('_')));
    REQUIRE_FALSE(core::utils::ascii::is_alnum(static_cast<unsigned char>('-')));
    REQUIRE_FALSE(core::utils::ascii::is_alnum(static_cast<unsigned char>(0xC0)));
}

TEST_CASE("ascii::is_space is locale-independent and ASCII-only", "[utils][ascii]") {
    for (const unsigned char ch : {' ', '\t', '\n', '\r', '\f', '\v'}) {
        REQUIRE(core::utils::ascii::is_space(ch));
    }
    REQUIRE_FALSE(core::utils::ascii::is_space(0xA0));
}

TEST_CASE("ascii::iequals is ASCII case-insensitive", "[utils][ascii]") {
    REQUIRE(core::utils::ascii::iequals("file", "FILE"));
    REQUIRE(core::utils::ascii::iequals("LocalHost", "localhost"));
    REQUIRE_FALSE(core::utils::ascii::iequals("file", "files"));
    REQUIRE_FALSE(core::utils::ascii::iequals("http", "https"));
}

TEST_CASE("ascii::istarts_with matches prefix ignoring ASCII case", "[utils][ascii]") {
    REQUIRE(core::utils::ascii::istarts_with("FILE://tmp/path", "file://"));
    REQUIRE(core::utils::ascii::istarts_with("localHOST", "LOCAL"));
    REQUIRE_FALSE(core::utils::ascii::istarts_with("abc", "abcd"));
    REQUIRE_FALSE(core::utils::ascii::istarts_with("http://x", "file://"));
}

TEST_CASE("str::trim_ascii_view trims leading and trailing ASCII whitespace",
          "[utils][string]") {
    const auto trimmed = core::utils::str::trim_ascii_view(" \t  hello\n");
    REQUIRE(trimmed == "hello");
}

TEST_CASE("str::contains_case_insensitive finds ASCII substrings without allocation",
          "[utils][string]") {
    REQUIRE(core::utils::str::contains_case_insensitive("claude-SONNET-5", "sonnet-5"));
    REQUIRE(core::utils::str::contains_case_insensitive("ReasoningModel", "REASONING"));
    REQUIRE(core::utils::str::contains_case_insensitive("anything", ""));
    REQUIRE_FALSE(core::utils::str::contains_case_insensitive("claude-haiku", "sonnet"));
    REQUIRE_FALSE(core::utils::str::contains_case_insensitive("short", "longer"));
}

TEST_CASE("str::CaseInsensitiveAsciiSearcher supports reuse and offsets",
          "[utils][string]") {
    const core::utils::str::CaseInsensitiveAsciiSearcher searcher("needle");
    const std::string_view text = "NEEDLE then another Needle";

    REQUIRE(searcher.find(text) == 0);
    REQUIRE(searcher.find(text, 1) == 20);
    REQUIRE(searcher.find(text, 21) == std::string_view::npos);
}

TEST_CASE("str::trim_ascii_view returns empty view for all-whitespace input",
          "[utils][string]") {
    const auto trimmed = core::utils::str::trim_ascii_view(" \t\r\n  ");
    REQUIRE(trimmed.empty());
}

TEST_CASE("str::trim_ascii_copy returns owned trimmed string",
          "[utils][string]") {
    REQUIRE(core::utils::str::trim_ascii_copy("  value  ") == "value");
}

TEST_CASE("str::collapse_ascii_whitespace_copy trims and collapses runs",
          "[utils][string]") {
    REQUIRE(core::utils::str::collapse_ascii_whitespace_copy("  a\t b\r\n c  ")
            == "a b c");
}

TEST_CASE("str ASCII whitespace helpers preserve UTF-8 non-breaking spaces",
          "[utils][string][utf8]") {
    const std::string nbsp = "\xc2\xa0";
    const std::string input = nbsp + "  a\t b  " + nbsp;

    REQUIRE(core::utils::str::trim_ascii_copy(input)
            == nbsp + "  a\t b  " + nbsp);
    REQUIRE(core::utils::str::collapse_ascii_whitespace_copy(input)
            == nbsp + " a b " + nbsp);
}

TEST_CASE("str::escape_xml escapes the five XML special characters",
          "[utils][ascii]") {
    REQUIRE(core::utils::str::escape_xml(R"(<a href="x">Tom & 'Jerry'</a>)")
            == "&lt;a href=&quot;x&quot;&gt;Tom &amp; &apos;Jerry&apos;&lt;/a&gt;");
    REQUIRE(core::utils::str::escape_xml("plain/path.png") == "plain/path.png");
}

TEST_CASE("str::one_line keeps to its limit, ellipsis included, on a character", "[utils][ascii]") {
    using core::utils::str::one_line;
    CHECK(one_line("abcd", 3) == "ab…");
    CHECK(one_line("abc", 3) == "abc");
    CHECK(one_line("  two\n\twords  ", 20) == "two words");
    CHECK(one_line("one two three", 8) == "one two…");
    CHECK(one_line("one two three", 5) == "one…");  // no space before the ellipsis
    CHECK(one_line("perché sì", 6) == "perch…");  // é is one character
    CHECK(one_line("perché sì", 7) == "perché…");
    CHECK(one_line("abc", 0).empty());
}
