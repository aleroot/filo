#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "tui/Conversation.hpp"
#include "tui/Text.hpp"

TEST_CASE("Text compact and trim helpers normalize whitespace", "[tui][text]") {
    REQUIRE(tui::trim_ascii("  alpha \n") == "alpha");
    REQUIRE(tui::trim_ascii("   ") == "");
    REQUIRE(tui::to_lower_ascii("HeLLo") == "hello");
    REQUIRE(tui::compact_single_line("  hello\n\tworld  ", 64) == "hello world");
    REQUIRE(tui::compact_single_line("abcdefghijk", 6) == "abc...");
    REQUIRE(tui::compact_single_line("abc", 2) == ".."); // Ellipsis fits partially
}

TEST_CASE("Text whitespace and role helpers", "[tui][text]") {
    REQUIRE(tui::flatten_whitespace("  multiple   spaces  \n  newlines  ") == "multiple spaces newlines");
    REQUIRE(tui::flatten_whitespace("already_flat") == "already_flat");
    REQUIRE(tui::flatten_whitespace("   ") == "");

    REQUIRE(tui::search_role_label(tui::MessageType::User) == "User");
    REQUIRE(tui::search_role_label(tui::MessageType::Assistant) == "Assistant");
    REQUIRE(tui::search_role_label(tui::MessageType::ToolGroup) == "Tool");
    REQUIRE(tui::search_role_label(tui::MessageType::System) == "System");
}

TEST_CASE("Text visibility parser accepts user-friendly values", "[tui][text]") {
    REQUIRE(tui::visibility_setting_enabled("show"));
    REQUIRE(tui::visibility_setting_enabled("YES"));
    REQUIRE_FALSE(tui::visibility_setting_enabled("hide"));
    REQUIRE_FALSE(tui::visibility_setting_enabled("off"));
    REQUIRE(tui::visibility_setting_enabled("unknown", true));
    REQUIRE_FALSE(tui::visibility_setting_enabled("unknown", false));
}

TEST_CASE("Text newline and utf8 editing helpers are stable", "[tui][text]") {
    REQUIRE(tui::normalize_newlines("a\r\nb\rc") == "a\nb\nc");

    std::string utf8 = "A\xe2\x9c\x85"; // A + check mark
    REQUIRE(tui::erase_last_utf8_codepoint(utf8));
    REQUIRE(utf8 == "A");
    REQUIRE(tui::erase_last_utf8_codepoint(utf8));
    REQUIRE(utf8.empty());
    REQUIRE_FALSE(tui::erase_last_utf8_codepoint(utf8));
}

TEST_CASE("Text search text includes tool metadata", "[tui][text]") {
    tui::UiMessage msg = tui::make_assistant_message("Primary answer", "", false);
    msg.secondary_text = "Secondary note";
    auto tool = tui::make_tool_activity("tool-1", "read", "{}", "Open config");
    tool.result.summary = "line one\nline two";
    msg.tools.push_back(tool);

    const std::string searchable = tui::search_text_for_message(msg);
    REQUIRE_THAT(searchable, Catch::Matchers::ContainsSubstring("Primary answer"));
    REQUIRE_THAT(searchable, Catch::Matchers::ContainsSubstring("Secondary note"));
    REQUIRE_THAT(searchable, Catch::Matchers::ContainsSubstring("read Open config"));
    REQUIRE_THAT(searchable, Catch::Matchers::ContainsSubstring("line one line two"));
}

TEST_CASE("Text builds bounded search snippets", "[tui][text]") {
    const std::string corpus =
        "prefix text that keeps going and going so the preview has enough context "
        "needle marker and some more suffix content";
    const auto pos = corpus.find("needle");
    REQUIRE(pos != std::string::npos);

    const std::string snippet = tui::build_search_snippet(corpus, pos, 6);
    REQUIRE_THAT(snippet, Catch::Matchers::ContainsSubstring("needle"));
    REQUIRE(snippet.size() <= 206); // 200 chars + optional leading/trailing "..."
}

namespace {
/// Restores the host-terminal width quirk so a case cannot leak it into the
/// rest of the suite.
struct WidthQuirkGuard {
    bool previous = tui::apple_terminal_widths();
    explicit WidthQuirkGuard(bool enabled) { tui::set_apple_terminal_widths(enabled); }
    ~WidthQuirkGuard() { tui::set_apple_terminal_widths(previous); }
};
} // namespace

TEST_CASE("Emoji presentation stripping removes only U+FE0F", "[tui][text][terminal_width]") {
    // 🗑️ = U+1F5D1 U+FE0F; the base stays, the selector goes.
    REQUIRE(tui::strip_emoji_presentation("\U0001F5D1️ Removed") == "\U0001F5D1 Removed");
    REQUIRE(tui::strip_emoji_presentation("⚠️️") == "⚠");
    // U+FE0E (text presentation) and ZWJ sequences are not the quirk's cause.
    REQUIRE(tui::strip_emoji_presentation("⚠︎") == "⚠︎");
    REQUIRE(tui::strip_emoji_presentation("\U0001F468‍\U0001F4BB") == "\U0001F468‍\U0001F4BB");
    REQUIRE(tui::strip_emoji_presentation("plain ascii") == "plain ascii");
    REQUIRE(tui::strip_emoji_presentation("") == "");
    // Malformed bytes pass through untouched; sanitize owns dropping them.
    REQUIRE(tui::strip_emoji_presentation("a\xff" "b") == "a\xff" "b");
}

TEST_CASE("Apple Terminal width quirk is detected from TERM_PROGRAM", "[tui][text][terminal_width]") {
    const auto env = [](std::string program) {
        return [program](const char* name) -> std::optional<std::string> {
            if (std::string_view{name} == "TERM_PROGRAM" && !program.empty()) return program;
            return std::nullopt;
        };
    };
    REQUIRE(tui::detect_apple_terminal_widths(env("Apple_Terminal")));
    REQUIRE_FALSE(tui::detect_apple_terminal_widths(env("iTerm.app")));
    REQUIRE_FALSE(tui::detect_apple_terminal_widths(env("tmux")));
    REQUIRE_FALSE(tui::detect_apple_terminal_widths(env("")));
}

TEST_CASE("Display text rewrites only for the quirk and never copies otherwise",
          "[tui][text][terminal_width]") {
    const std::string input = "\U0001F5D1️ Removed 1428 chunks";
    {
        WidthQuirkGuard guard(false);
        REQUIRE(tui::display_text(input) == input);
        std::string scratch = "untouched";
        const std::string_view view = tui::display_text_view(input, scratch);
        REQUIRE(view.data() == input.data());
        REQUIRE(scratch == "untouched");
        REQUIRE(tui::sanitize_terminal_text(input) == input);
    }
    {
        WidthQuirkGuard guard(true);
        REQUIRE(tui::display_text(input) == "\U0001F5D1 Removed 1428 chunks");
        std::string scratch;
        const std::string_view view = tui::display_text_view(input, scratch);
        REQUIRE(view == "\U0001F5D1 Removed 1428 chunks");
        REQUIRE(view.data() == scratch.data());
        REQUIRE(tui::sanitize_terminal_text("\U0001F5D1️ x\r\n") == "\U0001F5D1 x\n");
    }
}
