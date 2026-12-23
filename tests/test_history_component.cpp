#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "tui/HistoryComponent.hpp"
#include "tui/Conversation.hpp"
#include "tui/MarkdownBlockCache.hpp"
#include "tui/KeyInput.hpp"
#include "tui/Text.hpp"
#include "core/tools/ToolManager.hpp"

#include <ftxui/component/component.hpp>
#include <ftxui/component/mouse.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/dom/node.hpp>
#include <ftxui/dom/selection.hpp>
#include <ftxui/screen/screen.hpp>
#include <ftxui/screen/string.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <format>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {
std::vector<tui::UiMessage> mock_messages() {
    std::vector<tui::UiMessage> msgs;
    msgs.push_back(tui::make_user_message("hello", ""));
    msgs.push_back(tui::make_assistant_message("world", "", false));
    return msgs;
}

tui::ConversationRenderOptions mock_options() {
    return tui::ConversationRenderOptions{};
}

std::string strip_ansi(std::string_view input) {
    std::string out;
    out.reserve(input.size());

    for (std::size_t i = 0; i < input.size();) {
        if (input[i] == '\x1b' && i + 1 < input.size() && input[i + 1] == '[') {
            i += 2;
            while (i < input.size()) {
                const char ch = input[i++];
                if (ch >= '@' && ch <= '~') {
                    break;
                }
            }
            continue;
        }

        out.push_back(input[i]);
        ++i;
    }

    return out;
}

std::string render_history_text(tui::HistoryComponent& history, int width = 160) {
    auto panel = history.OnRender();
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(width),
                                        ftxui::Dimension::Fit(panel));
    ftxui::Render(screen, panel);
    return strip_ansi(screen.ToString());
}

std::string render_history_viewport(tui::HistoryComponent& history,
                                    int width,
                                    int height) {
    auto panel = history.OnRender();
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(width),
                                        ftxui::Dimension::Fixed(height));
    ftxui::Render(screen, panel);
    return strip_ansi(screen.ToString());
}

// Off-screen cards are positioned by estimate until they scroll into view, so
// the scrollbar thumb is approximate; compare the transcript content itself.
std::string without_scrollbar(std::string screen) {
    for (const std::string_view glyph : {"┃", "╹", "╻"}) {
        for (auto at = screen.find(glyph); at != std::string::npos; at = screen.find(glyph, at)) {
            screen.replace(at, glyph.size(), " ");
        }
    }
    return screen;
}

std::string render_reference_viewport(const std::vector<tui::UiMessage>& messages,
                                      int width,
                                      int height) {
    auto panel = tui::render_history_panel(messages, 0, mock_options());
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(width),
                                        ftxui::Dimension::Fixed(height));
    ftxui::Render(screen, panel);
    return strip_ansi(screen.ToString());
}

std::string select_history_viewport(tui::HistoryComponent& history,
                                    int width,
                                    int height,
                                    ftxui::Selection selection) {
    auto panel = history.OnRender();
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(width),
                                        ftxui::Dimension::Fixed(height));
    ftxui::Render(screen, panel.get(), selection);
    return selection.GetParts();
}

int rendered_row_containing(std::string_view text, std::string_view marker) {
    const auto pos = text.find(marker);
    if (pos == std::string_view::npos) {
        return -1;
    }
    return static_cast<int>(std::count(text.begin(), text.begin() + pos, '\n'));
}

// Cell coordinates of a marker within a rendered screen dump. Columns are
// counted in glyphs rather than bytes, because transcript rows are full of
// multi-byte box-drawing and status characters.
struct RenderedCell {
    int row = -1;
    int column = -1;
};

RenderedCell rendered_cell_of(std::string_view text, std::string_view marker) {
    const auto pos = text.find(marker);
    if (pos == std::string_view::npos) {
        return {};
    }
    const auto line_break = text.rfind('\n', pos);
    const std::size_t line_start = line_break == std::string_view::npos ? 0 : line_break + 1;

    int column = 0;
    for (std::size_t i = line_start; i < pos; ++i) {
        // Continuation bytes (10xxxxxx) share a cell with their lead byte.
        if ((static_cast<unsigned char>(text[i]) & 0xC0) != 0x80) {
            ++column;
        }
    }
    return {
        .row = static_cast<int>(std::count(text.begin(), text.begin() + pos, '\n')),
        .column = column,
    };
}

// FTXUI flexbox nodes recompute their required height several times per frame.
// This small node models a wrapped layout whose provisional height shrinks and
// then returns to its final value within the same Render() call.
class IterativeHeightNode final : public ftxui::Node {
public:
    void ComputeRequirement() override {
        static constexpr int kHeights[] = {100, 60, 100};
        requirement_ = ftxui::Requirement{};
        requirement_.min_x = 20;
        requirement_.min_y = kHeights[std::min(compute_index_, 2)];
        ++compute_index_;
    }

    void Check(Status* status) override {
        if (status->iteration == 0) {
            compute_index_ = 0;
        }
        status->need_iteration |= status->iteration < 3;
    }

private:
    int compute_index_ = 0;
};
}

TEST_CASE("HistoryComponent basic scrolling", "[tui][history_component]") {
    std::atomic<size_t> tick{0};
    tui::HistoryComponent history(mock_messages, tick, mock_options);

    static_cast<void>(render_history_text(history));

    history.ScrollDown(0.5f);
    history.ScrollUp(0.2f);
    // Internal state check if possible, or just ensuring no crash.
    
    history.JumpToMessage(0, 2);
    // scroll_pos should be 0.0f
    
    history.JumpToMessage(1, 2);
    // scroll_pos should be 1.0f
}

TEST_CASE("HistoryComponent scroll bounds", "[tui][history_component]") {
    std::atomic<size_t> tick{0};
    tui::HistoryComponent history(mock_messages, tick, mock_options);

    static_cast<void>(render_history_text(history));
    history.ScrollUp(10.0f); // Way past 0
    // Should be clamped to 0.0f
    
    history.ScrollDown(20.0f); // Way past 1
    // Should be clamped to 1.0f
}

// ============================================================================
// Auto-scroll intent tests
// ============================================================================

TEST_CASE("HistoryComponent default state is FollowBottom",
          "[tui][history_component][auto_scroll]") {
    std::atomic<size_t> tick{0};
    tui::HistoryComponent history(mock_messages, tick, mock_options);

    // A freshly created component must follow the bottom and show no badge.
    REQUIRE(history.IsAutoScrollFollowing());
    REQUIRE(history.ScrollPosition() == 1.0f);
    REQUIRE_FALSE(history.HasNewContentIndicator());
}

TEST_CASE("HistoryComponent ScrollUp suspends auto-follow",
          "[tui][history_component][auto_scroll]") {
    std::atomic<size_t> tick{0};
    tui::HistoryComponent history(mock_messages, tick, mock_options);

    static_cast<void>(render_history_text(history));
    history.ScrollUp(0.1f);

    REQUIRE_FALSE(history.IsAutoScrollFollowing());
    REQUIRE(history.ScrollPosition() < 1.0f);
}

TEST_CASE("HistoryComponent HandleWheel up suspends auto-follow",
          "[tui][history_component][auto_scroll]") {
    std::atomic<size_t> tick{0};
    tui::HistoryComponent history(mock_messages, tick, mock_options);

    static_cast<void>(render_history_text(history));
    ftxui::Mouse mouse;
    mouse.button = ftxui::Mouse::WheelUp;
    mouse.motion = ftxui::Mouse::Pressed;
    history.HandleWheel(ftxui::Event::Mouse("", mouse));

    REQUIRE_FALSE(history.IsAutoScrollFollowing());
}

TEST_CASE("HistoryComponent ScrollDown to bottom resumes auto-follow",
          "[tui][history_component][auto_scroll]") {
    std::atomic<size_t> tick{0};
    tui::HistoryComponent history(mock_messages, tick, mock_options);

    static_cast<void>(render_history_text(history));
    // Scroll up to suspend follow.
    history.ScrollUp(0.3f);
    REQUIRE_FALSE(history.IsAutoScrollFollowing());

    // Scroll back all the way down.
    history.ScrollDown(1.0f);

    REQUIRE(history.IsAutoScrollFollowing());
    REQUIRE(history.ScrollPosition() == 1.0f);
}

TEST_CASE("HistoryComponent new message does not yank while user is reading",
          "[tui][history_component][auto_scroll]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> messages = mock_messages();
    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        mock_options);

    // Prime the actual FTXUI layout.
    static_cast<void>(render_history_text(history));

    // User scrolls up to read.
    history.ScrollUp(0.3f);
    REQUIRE_FALSE(history.IsAutoScrollFollowing());
    const float pos_before = history.ScrollPosition();

    // A new message arrives.
    messages.push_back(tui::make_info_message("New tool call"));
    static_cast<void>(render_history_text(history));

    // The absolute anchor stays put, so its relative position decreases as
    // the transcript grows. It must not be yanked back to the bottom.
    REQUIRE(history.ScrollPosition() < pos_before);
    // Badge must appear.
    REQUIRE(history.HasNewContentIndicator());
}

TEST_CASE("HistoryComponent preserves held anchor while streaming grows",
          "[tui][history_component][auto_scroll]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> messages;
    messages.push_back(tui::make_user_message("prompt", ""));
    messages.push_back(tui::make_assistant_message(
        "# First heading\n"
        "READ-01\n"
        "# Second heading\n"
        "READ-02\n"
        "# Third heading\n"
        "READ-03\n"
        "# Fourth heading\n"
        "READ-04\n"
        "# Fifth heading\n"
        "READ-05\n"
        "# Sixth heading\n"
        "READ-06\n"
        "# Seventh heading\n"
        "READ-07\n"
        "# Eighth heading\n"
        "READ-08\n"
        "# Ninth heading\n"
        "READ-09\n"
        "# Tenth heading\n"
        "READ-10",
        "",
        true));
    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        mock_options);

    static_cast<void>(render_history_viewport(history, 40, 7));
    history.ScrollUp(0.35f);
    REQUIRE_FALSE(history.IsAutoScrollFollowing());
    const auto before = render_history_viewport(history, 40, 7);
    const int before_row = rendered_row_containing(before, "READ-07");
    REQUIRE(before_row >= 0);

    // Plain streamed text adds one rendered line, whereas the headings above
    // each occupy two. This is the layout mismatch that used to make the
    // estimate-based compensation twitch the viewport.
    messages.back().text += "\nSTREAMED-ONE\nSTREAMED-TWO";
    const auto after = render_history_viewport(history, 40, 7);

    REQUIRE_FALSE(history.IsAutoScrollFollowing());
    REQUIRE(history.HasNewContentIndicator());
    REQUIRE(rendered_row_containing(after, "READ-07") == before_row);
}

TEST_CASE("HistoryComponent new message snaps to bottom when following",
          "[tui][history_component][auto_scroll]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> messages = mock_messages();
    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        mock_options);

    // Prime the component (default: FollowBottom).
    static_cast<void>(render_history_text(history));
    REQUIRE(history.IsAutoScrollFollowing());

    // Simulate a partial scroll down that keeps us in the "near bottom" zone.
    // (Do NOT scroll up, so intent stays FollowBottom.)
    messages.push_back(tui::make_info_message("Status update"));
    static_cast<void>(render_history_text(history));

    REQUIRE(history.ScrollPosition() == 1.0f);
    REQUIRE_FALSE(history.HasNewContentIndicator());
}

TEST_CASE("HistoryComponent ResetToBottom clears hold and indicator",
          "[tui][history_component][auto_scroll]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> messages = mock_messages();
    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        mock_options);

    // Put the component into a held + indicator state.
    static_cast<void>(render_history_text(history));
    history.ScrollUp(0.4f);
    messages.push_back(tui::make_info_message("New content"));
    static_cast<void>(render_history_text(history));
    REQUIRE(history.HasNewContentIndicator());
    REQUIRE_FALSE(history.IsAutoScrollFollowing());

    // ResetToBottom() must clear everything.
    history.ResetToBottom();

    REQUIRE(history.IsAutoScrollFollowing());
    REQUIRE(history.ScrollPosition() == 1.0f);
    REQUIRE_FALSE(history.HasNewContentIndicator());
}

TEST_CASE("HistoryComponent transcript shrink resets stale hold state",
          "[tui][history_component][auto_scroll]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> messages = mock_messages();
    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        mock_options);

    static_cast<void>(render_history_text(history));
    history.ScrollUp(0.4f);
    messages.push_back(tui::make_info_message("New content"));
    static_cast<void>(render_history_text(history));
    REQUIRE_FALSE(history.IsAutoScrollFollowing());
    REQUIRE(history.HasNewContentIndicator());

    messages.clear();
    messages.push_back(tui::make_system_message("Fresh transcript"));
    static_cast<void>(render_history_text(history));

    REQUIRE(history.IsAutoScrollFollowing());
    REQUIRE(history.ScrollPosition() == 1.0f);
    REQUIRE_FALSE(history.HasNewContentIndicator());
}

TEST_CASE("HistoryComponent JumpToMessage suspends follow when not at end",
          "[tui][history_component][auto_scroll]") {
    std::atomic<size_t> tick{0};
    tui::HistoryComponent history(mock_messages, tick, mock_options);

    static_cast<void>(render_history_text(history));
    // Jump to the first of 5 messages => UserHeld.
    history.JumpToMessage(0, 5);
    REQUIRE_FALSE(history.IsAutoScrollFollowing());
    REQUIRE(history.ScrollPosition() == 0.0f);

    // Jump to the last of 5 messages => FollowBottom.
    history.JumpToMessage(4, 5);
    REQUIRE(history.IsAutoScrollFollowing());
    REQUIRE(history.ScrollPosition() == 1.0f);
}

TEST_CASE("HistoryComponent End key resumes auto-follow",
          "[tui][history_component][auto_scroll]") {
    std::atomic<size_t> tick{0};
    tui::HistoryComponent history(mock_messages, tick, mock_options);

    static_cast<void>(render_history_text(history));
    history.ScrollUp(0.5f);
    REQUIRE_FALSE(history.IsAutoScrollFollowing());

    // Synthesise the End key event.
    history.OnEvent(ftxui::Event::End);

    REQUIRE(history.IsAutoScrollFollowing());
    REQUIRE(history.ScrollPosition() == 1.0f);
}

TEST_CASE("HistoryComponent toggles system disclosure by mouse click",
          "[tui][history_component]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> messages;
    messages.push_back(tui::make_system_disclosure_message(
        "Internal session rotated to keep the working set lean (context preserved).",
        "Previous segment: seg-a\nNew segment: seg-b\nReason: threshold"));

    tui::ConversationRenderOptions options;
    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        [&options]() { return options; });

    const auto collapsed = render_history_text(history);
    REQUIRE_THAT(collapsed, !Catch::Matchers::ContainsSubstring("Previous segment: seg-a"));

    ftxui::Mouse mouse;
    mouse.button = ftxui::Mouse::Left;
    mouse.motion = ftxui::Mouse::Pressed;
    mouse.x = 1;
    mouse.y = 0;
    REQUIRE(history.OnEvent(ftxui::Event::Mouse("", mouse)));

    const auto expanded = render_history_text(history);
    REQUIRE_THAT(expanded, Catch::Matchers::ContainsSubstring("Previous segment: seg-a"));
    REQUIRE_THAT(expanded, Catch::Matchers::ContainsSubstring("New segment: seg-b"));
}

TEST_CASE("HistoryComponent toggles a finished reasoning box by mouse click",
          "[tui][history_component][reasoning]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> messages;
    auto msg = tui::make_assistant_message("Final answer.", "", false);
    msg.finalized = true;
    msg.reasoning_elapsed = "5s";
    msg.reasoning_text = "Hidden chain of thought.";
    messages.push_back(std::move(msg));

    tui::ConversationRenderOptions options;
    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        [&options]() { return options; });

    const auto collapsed = render_history_text(history);
    REQUIRE_THAT(collapsed, Catch::Matchers::ContainsSubstring("Thought for 5s"));
    REQUIRE_THAT(collapsed, !Catch::Matchers::ContainsSubstring("Hidden chain of thought."));

    // The reasoning header is not necessarily on row 0 (tools/answer text render
    // first), so click the row that actually carries the "Thought for" summary.
    const int summary_row = rendered_row_containing(collapsed, "Thought for 5s");
    REQUIRE(summary_row >= 0);

    ftxui::Mouse mouse;
    mouse.button = ftxui::Mouse::Left;
    mouse.motion = ftxui::Mouse::Pressed;
    mouse.x = 1;
    mouse.y = summary_row;
    REQUIRE(history.OnEvent(ftxui::Event::Mouse("", mouse)));

    const auto expanded = render_history_text(history);
    REQUIRE_THAT(expanded, Catch::Matchers::ContainsSubstring("Hidden chain of thought."));
}

TEST_CASE("HistoryComponent toggles a tool result by mouse click",
          "[tui][history_component]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> messages;
    auto msg = tui::make_assistant_message("", "", false);
    auto tool = tui::make_tool_activity(
        "read-click",
        "read",
        R"({"path":"src/main.cpp"})",
        "src/main.cpp");
    tui::apply_tool_result(tool, R"({"content":"hidden source line\n"})");
    msg.tools.push_back(std::move(tool));
    messages.push_back(std::move(msg));

    tui::ConversationRenderOptions options;
    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        [&options]() { return options; });

    // The header shows the registered tool title, or the raw name when no test
    // has registered the built-in read tool in this process (ctest runs each
    // case alone). Toggling must work either way.
    const auto label = core::tools::ToolManager::get_instance()
        .get_tool_title("read").value_or("read");
    const auto collapsed = render_history_text(history);
    REQUIRE_THAT(collapsed, Catch::Matchers::ContainsSubstring("▶ " + label));
    REQUIRE_THAT(collapsed, !Catch::Matchers::ContainsSubstring("hidden source line"));
    const auto chevron = rendered_cell_of(collapsed, "▶ " + label);
    REQUIRE(chevron.row >= 0);

    ftxui::Mouse mouse;
    mouse.button = ftxui::Mouse::Left;
    mouse.motion = ftxui::Mouse::Pressed;
    mouse.x = chevron.column;
    mouse.y = chevron.row;
    REQUIRE(history.OnEvent(ftxui::Event::Mouse("", mouse)));

    const auto expanded = render_history_text(history);
    REQUIRE_THAT(expanded, Catch::Matchers::ContainsSubstring("▼ " + label));
    REQUIRE_THAT(expanded, Catch::Matchers::ContainsSubstring("hidden source line"));
}

TEST_CASE("An opened disclosure stays under the reader's eyes",
          "[tui][history_component][disclosure][regression]") {
    constexpr int kWidth = 80;
    constexpr int kHeight = 40;
    std::atomic<size_t> tick{0};
    int diff_lines = 25;  // enough to start out closed
    const auto transcript = [&diff_lines](int streamed_lines) {
        std::vector<tui::UiMessage> messages;
        for (int turn = 0; turn < 30; ++turn) {
            // Wrapped prose, whose height is only known once it is laid out.
            std::string prose;
            for (int word = 0; word < 20 * (turn % 5); ++word) prose += "- word\n";
            auto answer = tui::make_assistant_message(std::move(prose), "", false);
            answer.id = std::format("answer-{}", turn);
            std::string content;
            for (int i = 0; i < diff_lines; ++i) content += std::format("row {} of {}\\n", i, turn);
            auto tool = tui::make_tool_activity(
                std::format("tool-{}", turn), "write_file",
                std::format(R"({{"path":"FILE_{}.txt","content":"{}"}})", turn, content),
                std::format("FILE_{}.txt", turn));
            tui::apply_tool_result(tool, R"({"result":"Done"})");
            answer.tools.push_back(std::move(tool));
            messages.push_back(std::move(answer));
        }
        if (streamed_lines > 0) {
            std::string reply;
            for (int i = 0; i < streamed_lines; ++i) reply += std::format("streamed {}\n\n", i);
            messages.push_back(tui::make_assistant_message(std::move(reply), "", true));
            messages.back().id = "reply";
        }
        return std::make_shared<const std::vector<tui::UiMessage>>(std::move(messages));
    };
    auto messages = transcript(0);
    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{
            [&messages]() { return messages; }
        },
        tick,
        mock_options);
    const auto draw = [&] { return render_history_viewport(history, kWidth, kHeight); };
    const auto click = [&](const RenderedCell& header) {
        ftxui::Mouse mouse;
        mouse.button = ftxui::Mouse::Left;
        mouse.motion = ftxui::Mouse::Pressed;
        mouse.x = 5;  // the chevron
        mouse.y = header.row;
        REQUIRE(history.OnEvent(ftxui::Event::Mouse("", mouse)));
    };

    SECTION("while the reply streams below it") {
        messages = transcript(3);
        const auto header = rendered_cell_of(draw(), "FILE_29.txt");
        REQUIRE(header.row >= 0);
        click(header);
        const int opened_row = rendered_cell_of(draw(), "FILE_29.txt").row;
        CHECK(opened_row >= 0);
        CHECK(opened_row <= header.row);
        for (int streamed = 4; streamed < 40; streamed += 5) {
            messages = transcript(streamed);
            ++tick;
            const auto frame = draw();
            CHECK(rendered_cell_of(frame, "FILE_29.txt").row == opened_row);
            CHECK_THAT(frame, Catch::Matchers::ContainsSubstring("row 24 of 29"));
        }
    }

    SECTION("at the bottom of the screen, which scrolls only to show it") {
        const auto closed = draw();
        const auto header = rendered_cell_of(closed, "FILE_29.txt");
        REQUIRE(header.row > kHeight - 8);
        click(header);
        const auto opened = draw();
        CHECK_THAT(opened, Catch::Matchers::ContainsSubstring("row 0 of 29"));
        CHECK_THAT(opened, Catch::Matchers::ContainsSubstring("row 24 of 29"));
        CHECK_FALSE(history.IsAutoScrollFollowing());

        // Closing it brings the end back, and the view follows it again.
        click(rendered_cell_of(opened, "FILE_29.txt"));
        CHECK(draw() == closed);
        CHECK(draw() == closed);
        CHECK(history.IsAutoScrollFollowing());
    }

    SECTION("when it is taller than the screen, from its header on") {
        diff_lines = 60;
        messages = transcript(0);
        click(rendered_cell_of(draw(), "FILE_29.txt"));
        const auto opened = draw();
        CHECK(rendered_cell_of(opened, "FILE_29.txt").row == 0);
        CHECK_THAT(opened, Catch::Matchers::ContainsSubstring("row 0 of 29"));
    }

    SECTION("in a part of the transcript scrolled back to") {
        static_cast<void>(draw());
        ftxui::Mouse wheel;
        wheel.button = ftxui::Mouse::WheelUp;
        const auto wheel_up = ftxui::Event::Mouse("", wheel);
        RenderedCell header;
        for (int step = 0; step < 200; ++step) {
            history.OnEvent(wheel_up);
            header = rendered_cell_of(draw(), "FILE_24.txt");
            if (header.row > 0) break;
        }
        REQUIRE(header.row > 0);
        REQUIRE(header.row < kHeight / 4);
        click(header);
        const auto opened = draw();
        CHECK(rendered_cell_of(opened, "FILE_24.txt").row == header.row);
        CHECK_THAT(opened, Catch::Matchers::ContainsSubstring("row 24 of 24"));
        click(header);
        CHECK(rendered_cell_of(draw(), "FILE_24.txt").row == header.row);
        CHECK_FALSE(history.IsAutoScrollFollowing());
    }
}

TEST_CASE("HistoryComponent reveals a long diff only after the user expands it",
          "[tui][history_component][diff][regression]") {
    // The diff used to be truncated when the ToolActivity was built, so the
    // card could never grow past the preview budget no matter how it was
    // toggled. Measured height is the honest witness: expanding must add rows.
    std::atomic<size_t> tick{0};

    std::string content;
    for (int i = 0; i < 40; ++i) {
        content += "payload line " + std::to_string(i) + "\\n";
    }

    std::vector<tui::UiMessage> messages;
    auto msg = tui::make_assistant_message("", "", false);
    auto tool = tui::make_tool_activity(
        "write-long-click",
        "write_file",
        R"({"path":"generated.txt","content":")" + content + R"("})",
        "generated.txt");
    tui::apply_tool_result(tool, R"({"result":"Done"})");
    msg.tools.push_back(std::move(tool));
    messages.push_back(std::move(msg));

    tui::ConversationRenderOptions options;
    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        [&options]() { return options; });

    const auto collapsed = render_history_text(history);
    // Tool titles depend on the process-wide registry. Expansion must work
    // both before and after another test registers the built-in write tool.
    REQUIRE_THAT(collapsed, Catch::Matchers::ContainsSubstring("▶ "));
    REQUIRE_THAT(collapsed, Catch::Matchers::ContainsSubstring("42 diff lines"));
    REQUIRE_THAT(collapsed, !Catch::Matchers::ContainsSubstring("payload line 39"));

    const auto chevron = rendered_cell_of(collapsed, "▶ ");
    REQUIRE(chevron.row >= 0);

    ftxui::Mouse mouse;
    mouse.button = ftxui::Mouse::Left;
    mouse.motion = ftxui::Mouse::Pressed;
    mouse.x = chevron.column;
    mouse.y = chevron.row;
    REQUIRE(history.OnEvent(ftxui::Event::Mouse("", mouse)));

    // The diff is taller than the viewport: it is read from its header, which
    // stays on screen, and its tail (the proof that expanding reached past the
    // old budget) is at the end of the transcript.
    const auto expanded = render_history_text(history);
    CHECK(rendered_cell_of(expanded, "▼ ").row == chevron.row);
    CHECK_THAT(expanded, Catch::Matchers::ContainsSubstring("payload line 0"));
    history.ResetToBottom();
    CHECK_THAT(render_history_text(history), Catch::Matchers::ContainsSubstring("payload line 39"));
}

TEST_CASE("HistoryComponent toggles nested raw edit JSON independently",
          "[tui][history_component][diff][regression]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> messages;
    auto msg = tui::make_assistant_message("", "", false);
    auto tool = tui::make_tool_activity(
        "replace-raw-click",
        "replace",
        R"({"file_path":"a.txt","old_string":"before","new_string":"after"})",
        "a.txt");
    tui::apply_tool_result(
        tool,
        R"({"truncated":true,"tool":"replace","digest_fnv1a64":"hidden-json"})");
    msg.tools.push_back(std::move(tool));
    messages.push_back(std::move(msg));

    tui::ConversationRenderOptions options;
    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        [&options]() { return options; });

    const auto collapsed = render_history_text(history);
    REQUIRE_THAT(collapsed, Catch::Matchers::ContainsSubstring("after"));
    REQUIRE_THAT(collapsed, Catch::Matchers::ContainsSubstring("▶ Raw result"));
    REQUIRE_THAT(
        collapsed,
        !Catch::Matchers::ContainsSubstring("digest_fnv1a64"));
    const auto chevron = rendered_cell_of(collapsed, "▶ Raw result");
    REQUIRE(chevron.row >= 0);

    ftxui::Mouse mouse;
    mouse.button = ftxui::Mouse::Left;
    mouse.motion = ftxui::Mouse::Pressed;
    mouse.x = chevron.column;
    mouse.y = chevron.row;
    REQUIRE(history.OnEvent(ftxui::Event::Mouse("", mouse)));

    const auto expanded = render_history_text(history);
    CHECK_THAT(expanded, Catch::Matchers::ContainsSubstring("▼ Raw result"));
    CHECK_THAT(expanded, Catch::Matchers::ContainsSubstring("digest_fnv1a64"));
}

// ============================================================================
// Render-cache regression tests
// ============================================================================
// The transcript Element tree is cached and reused across frames while only the
// scroll offset changes. These tests pin that behaviour down: scrolling must
// still move the viewport even though the underlying messages never change, and
// toggling a disclosure must rebuild the cached tree.

TEST_CASE("HistoryComponent wheel scroll moves viewport over cached content",
          "[tui][history_component][render_cache]") {
    std::atomic<size_t> tick{0};

    // A conversation tall enough that a short viewport cannot show both ends.
    std::vector<tui::UiMessage> messages;
    messages.push_back(tui::make_assistant_message("TOP_MARKER_LINE", "", false));
    for (int i = 0; i < 24; ++i) {
        messages.push_back(tui::make_assistant_message(
            "filler paragraph number " + std::to_string(i), "", false));
    }
    messages.push_back(tui::make_assistant_message("BOTTOM_MARKER_LINE", "", false));

    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        mock_options);

    constexpr int kWidth = 80;
    constexpr int kHeight = 6;

    // First render primes the layout + cache and pins to the bottom.
    const auto at_bottom = render_history_viewport(history, kWidth, kHeight);
    REQUIRE_THAT(at_bottom, Catch::Matchers::ContainsSubstring("BOTTOM_MARKER_LINE"));
    REQUIRE_THAT(at_bottom, !Catch::Matchers::ContainsSubstring("TOP_MARKER_LINE"));

    // Wheel-scroll up several times. The messages vector is untouched, so the
    // *only* thing that can move the viewport is re-applying the scroll anchor
    // over the cached content tree.
    ftxui::Mouse wheel;
    wheel.motion = ftxui::Mouse::Pressed;
    wheel.button = ftxui::Mouse::WheelUp;
    for (int i = 0; i < 40; ++i) {
        REQUIRE(history.HandleWheel(ftxui::Event::Mouse("", wheel)));
    }

    const auto scrolled_up = render_history_viewport(history, kWidth, kHeight);
    REQUIRE_THAT(scrolled_up, Catch::Matchers::ContainsSubstring("TOP_MARKER_LINE"));
    REQUIRE_FALSE(history.IsAutoScrollFollowing());
    REQUIRE(history.ScrollPosition() < 1.0f);
}

TEST_CASE("scroll anchor survives provisional FTXUI layout height",
          "[tui][history_component][render_cache]") {
    auto content = std::make_shared<IterativeHeightNode>();
    auto anchor = std::make_shared<tui::ConversationScrollAnchor>();
    anchor->content_height = 100;
    anchor->focus_y = 90;
    anchor->follow_bottom = false;

    auto panel = tui::apply_scroll_viewport(content, 0.9f, anchor);
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(40),
                                        ftxui::Dimension::Fixed(10));
    ftxui::Render(screen, panel);

    REQUIRE(anchor->content_height == 100);
    REQUIRE(anchor->focus_y == 90);
}

TEST_CASE("HistoryComponent re-renders a review card as the review progresses",
          "[tui][history_component][render_cache][review_card]") {
    std::atomic<size_t> tick{0};

    tui::ReviewProgressView view;
    view.hint = "staged changes";
    view.planned = true;
    view.total_groups = 2;
    view.files = 2;
    view.rows.push_back(tui::ReviewGroupRow{
        .label = "a.py",
        .state = tui::ReviewGroupRow::State::Running,
    });

    std::vector<tui::UiMessage> messages;
    messages.push_back(tui::make_review_message(view));

    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        mock_options);

    const auto first = render_history_text(history);
    REQUIRE_THAT(first, Catch::Matchers::ContainsSubstring("0/2"));
    REQUIRE_THAT(first, Catch::Matchers::ContainsSubstring("reviewing"));

    // The engine mutates the card in place. Nothing else about the transcript
    // changes, so only the card's own content can invalidate the raster cache.
    messages.front().review.rows.front().state = tui::ReviewGroupRow::State::Done;
    messages.front().review.rows.front().findings = 1;
    messages.front().review.rows.push_back(tui::ReviewGroupRow{
        .label = "b.py",
        .state = tui::ReviewGroupRow::State::Running,
    });

    const auto second = render_history_text(history);
    CHECK_THAT(second, Catch::Matchers::ContainsSubstring("1/2"));
    CHECK_THAT(second, Catch::Matchers::ContainsSubstring("b.py"));
    CHECK_THAT(second, Catch::Matchers::ContainsSubstring("1 finding(s)"));
}

TEST_CASE("Review cards stay static while running or finished",
          "[tui][history_component][review_card]") {
    tui::ReviewProgressView view;
    view.rows.push_back(tui::ReviewGroupRow{
        .label = "a.py",
        .state = tui::ReviewGroupRow::State::Running,
    });
    auto running = tui::make_review_message(view);
    CHECK_FALSE(tui::message_uses_animation(running, true));
    CHECK_FALSE(tui::message_uses_animation(running, false));

    view.rows.front().state = tui::ReviewGroupRow::State::Done;
    view.finished = true;
    auto finished = tui::make_review_message(view);
    CHECK_FALSE(tui::message_uses_animation(finished, true));
}

TEST_CASE("HistoryComponent render cache is stable across identical frames",
          "[tui][history_component][render_cache]") {
    std::atomic<size_t> tick{0};
    tui::HistoryComponent history(
        [&]() { return mock_messages(); },
        tick,
        mock_options);

    // Repeatedly rendering the same content with no state change must produce
    // identical output — i.e. the cache must not drift or corrupt layout.
    const auto first  = render_history_text(history);
    const auto second = render_history_text(history);
    const auto third  = render_history_text(history);
    REQUIRE(first == second);
    REQUIRE(second == third);
}

TEST_CASE("animation frames update without rebuilding transcript cache",
          "[tui][history_component][render_cache][animation]") {
    std::atomic<size_t> tick{0};
    auto messages = std::make_shared<const std::vector<tui::UiMessage>>(
        std::vector<tui::UiMessage>{tui::make_assistant_message("", "", true)});

    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{
            [messages]() { return messages; }
        },
        tick,
        mock_options);

    const auto frame_0 = render_history_text(history);
    REQUIRE(history.CacheBuildCount() == 1);

    tick.store(1, std::memory_order_relaxed);
    const auto frame_1 = render_history_text(history);

    REQUIRE(history.CacheBuildCount() == 1);
    REQUIRE(frame_0 != frame_1);
    REQUIRE_THAT(frame_1, Catch::Matchers::ContainsSubstring("Working."));
}

TEST_CASE("shell pulse updates without rebuilding transcript cache",
          "[tui][history_component][render_cache][animation]") {
    std::atomic<size_t> tick{0};
    auto messages = std::make_shared<const std::vector<tui::UiMessage>>(
        std::vector<tui::UiMessage>{
            tui::make_shell_command_message("sleep 1", "", true)
        });
    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{
            [messages]() { return messages; }
        },
        tick,
        mock_options);

    static_cast<void>(render_history_text(history));
    tick.store(3, std::memory_order_relaxed);
    const auto animated = render_history_text(history);

    REQUIRE(history.CacheBuildCount() == 1);
    REQUIRE_THAT(animated, Catch::Matchers::ContainsSubstring("Running..."));
}

TEST_CASE("elapsed activity text updates without rebuilding transcript cache",
          "[tui][history_component][render_cache][animation]") {
    std::atomic<size_t> tick{0};
    std::atomic<int> elapsed_seconds{1};
    auto messages = std::make_shared<const std::vector<tui::UiMessage>>(
        std::vector<tui::UiMessage>{tui::make_assistant_message("", "", true)});
    auto options = [&elapsed_seconds]() {
        auto value = mock_options();
        value.activity_elapsed = [&elapsed_seconds](std::string_view) {
            return std::to_string(elapsed_seconds.load(std::memory_order_relaxed)) + "s";
        };
        return value;
    };
    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{
            [messages]() { return messages; }
        },
        tick,
        options);

    const auto first = render_history_text(history);
    elapsed_seconds.store(2, std::memory_order_relaxed);
    const auto second = render_history_text(history);

    REQUIRE(history.CacheBuildCount() == 1);
    REQUIRE_THAT(first, Catch::Matchers::ContainsSubstring("(1s)"));
    REQUIRE_THAT(second, Catch::Matchers::ContainsSubstring("(2s)"));
}

TEST_CASE("tool and subagent spinners update without rebuilding transcript cache",
          "[tui][history_component][render_cache][animation]") {
    std::atomic<size_t> tick{0};
    auto assistant = tui::make_assistant_message("", "", true);
    assistant.thinking = false;
    auto tool = tui::make_tool_activity("parent", "task", "{}", "delegate");
    tool.status = tui::ToolActivity::Status::Executing;
    tui::ToolActivity::SubagentActivity subagent;
    subagent.id = "child";
    subagent.worker_name = "worker";
    subagent.status = tui::ToolActivity::Status::Executing;
    tool.subagents.push_back(std::move(subagent));
    assistant.tools.push_back(std::move(tool));
    auto messages = std::make_shared<const std::vector<tui::UiMessage>>(
        std::vector<tui::UiMessage>{std::move(assistant)});

    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{
            [messages]() { return messages; }
        },
        tick,
        mock_options);

    const auto frame_0 = render_history_text(history);
    tick.store(1, std::memory_order_relaxed);
    const auto frame_1 = render_history_text(history);

    REQUIRE(history.CacheBuildCount() == 1);
    REQUIRE(frame_0 != frame_1);
    REQUIRE_THAT(frame_0, Catch::Matchers::ContainsSubstring("○"));
    REQUIRE_THAT(frame_1, Catch::Matchers::ContainsSubstring("◔"));
}

TEST_CASE("large animated transcript retains one structural render",
          "[tui][history_component][render_cache][animation][performance]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> source;
    source.reserve(121);
    for (int i = 0; i < 120; ++i) {
        source.push_back(tui::make_assistant_message(
            "## Result " + std::to_string(i)
                + "\n\nA paragraph with **formatting**, `code`, and enough text to wrap "
                  "across a normal terminal viewport without changing between frames.",
            "",
            false));
    }
    source.push_back(tui::make_assistant_message("", "", true));
    auto messages = std::make_shared<const std::vector<tui::UiMessage>>(std::move(source));

    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{
            [messages]() { return messages; }
        },
        tick,
        mock_options);

    for (std::size_t frame = 0; frame < 30; ++frame) {
        tick.store(frame, std::memory_order_relaxed);
        const auto rendered = render_history_viewport(history, 120, 40);
        REQUIRE_FALSE(rendered.empty());
    }

    REQUIRE(history.CacheBuildCount() == 1);
}

TEST_CASE("cached transcript frames perform no transcript-sized work",
          "[tui][history_component][render_cache][performance]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> source;
    source.reserve(200);
    for (int i = 0; i < 200; ++i) {
        source.push_back(tui::make_assistant_message(
            "## Result " + std::to_string(i)
                + "\n\nA detailed paragraph with **formatting**, `code`, and wrapping.",
            "",
            false));
    }
    auto messages = std::make_shared<const std::vector<tui::UiMessage>>(std::move(source));
    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{
            [messages]() { return messages; }
        },
        tick,
        mock_options);

    static_cast<void>(render_history_viewport(history, 100, 20));
    const auto measured = history.MessageMeasureCount();
    const auto viewport_builds = history.ViewportBuildCount();
    // Only the cards covering the bottom viewport are laid out.
    REQUIRE(measured > 0);
    REQUIRE(measured <= 20);
    REQUIRE(viewport_builds == 1);

    for (int frame = 0; frame < 30; ++frame) {
        static_cast<void>(render_history_viewport(history, 100, 20));
    }

    REQUIRE(history.CacheBuildCount() == 1);
    REQUIRE(history.MessageMeasureCount() == measured);
    REQUIRE(history.ViewportBuildCount() == viewport_builds);
}

TEST_CASE("A streamed card is built once per frame and the cards above it are reused",
          "[tui][history_component][render_cache][performance]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> source;
    for (int i = 0; i < 6; ++i) {
        source.push_back(tui::make_user_message("question " + std::to_string(i), ""));
        source.push_back(tui::make_assistant_message(
            "## Answer " + std::to_string(i) + "\n\nShort **finished** reply.", "", false));
    }
    source.push_back(tui::make_assistant_message("Streaming", "", false));
    auto snapshot = std::make_shared<const std::vector<tui::UiMessage>>(source);
    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{[&]() { return snapshot; }},
        tick,
        mock_options);

    static_cast<void>(render_history_viewport(history, 70, 30));
    for (int frame = 0; frame < 12; ++frame) {
        source.back().text += " word" + std::to_string(frame);
        snapshot = std::make_shared<const std::vector<tui::UiMessage>>(source);
        const auto builds = history.CardBuildCount();
        const auto rendered = render_history_viewport(history, 70, 30);
        // Only the streamed card changed; it is built once (measured and
        // drawn from the same build), the finished cards come from rasters.
        REQUIRE(history.CardBuildCount() - builds == 1);
        REQUIRE(without_scrollbar(rendered)
                == without_scrollbar(render_reference_viewport(source, 70, 30)));
    }
}

TEST_CASE("A streamed card taller than a cached raster is still built once per frame",
          "[tui][history_component][render_cache][performance]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> source;
    source.push_back(tui::make_user_message("question", ""));
    std::string long_answer;
    for (int i = 0; i < 400; ++i) {
        long_answer += "- line " + std::to_string(i) + "\n";
    }
    source.push_back(tui::make_assistant_message(long_answer, "", false));
    auto snapshot = std::make_shared<const std::vector<tui::UiMessage>>(source);
    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{[&]() { return snapshot; }},
        tick,
        mock_options);

    static_cast<void>(render_history_viewport(history, 60, 20));
    for (int frame = 0; frame < 5; ++frame) {
        source.back().text += "- streamed " + std::to_string(frame) + "\n";
        snapshot = std::make_shared<const std::vector<tui::UiMessage>>(source);
        const auto builds = history.CardBuildCount();
        const auto rendered = render_history_viewport(history, 60, 20);
        REQUIRE(history.CardBuildCount() - builds == 1);
        REQUIRE(rendered.find("streamed " + std::to_string(frame)) != std::string::npos);
        REQUIRE(without_scrollbar(rendered)
                == without_scrollbar(render_reference_viewport(source, 60, 20)));
    }
}

namespace {

/// Every message kind and markdown construct the transcript draws, so a
/// cached path that styles any of them differently shows up cell by cell.
std::vector<tui::UiMessage> rich_transcript() {
    std::vector<tui::UiMessage> source;
    source.push_back(tui::make_user_message("Inspect the renderer and fix the lag.", "09:41"));

    auto answer = tui::make_assistant_message(
        "# Findings\n\n"
        "The **viewport** rebuilt *every* card and `render_markdown` re-parsed it.\n\n"
        "- first point with **bold** text\n- second point with `code`\n\n"
        "1. ordered one\n2. ordered two\n\n"
        "> a quoted remark that is long enough to wrap inside a narrow terminal\n\n"
        "```cpp\nint frame() { return 30; }\n```\n\n"
        "| metric | before | after |\n|---|---|---|\n| bytes | 9.3 MB | 1.5 MB |\n\n"
        "---\n\n"
        "See [the patch](https://example.com/patch) and ~~old~~ notes.",
        "09:42",
        false);
    auto ok_tool = tui::make_tool_activity("t1", "run_terminal_command",
                                           R"({"command":"seq 1 3"})", "seq 1 3");
    tui::apply_tool_result(ok_tool, R"({"output":"1\n2\n3\n","exit_code":0})");
    auto failed_tool = tui::make_tool_activity("t2", "run_terminal_command",
                                               R"({"command":"false"})", "false");
    tui::apply_tool_result(failed_tool, R"({"output":"boom\n","exit_code":2})");
    auto edit = tui::make_tool_activity(
        "t3", "replace",
        R"({"file_path":"src/a.cpp","old_string":"int a = 1;\nint b = 2;","new_string":"int a = 1;\nint b = 3;"})",
        "src/a.cpp");
    tui::apply_tool_result(edit, R"({"success":true})");
    answer.tools = {ok_tool, failed_tool, edit};
    source.push_back(std::move(answer));

    source.push_back(tui::make_info_message("Model switched"));
    source.push_back(tui::make_warning_message("Context is getting large"));
    source.push_back(tui::make_error_message("A tool failed"));
    source.push_back(tui::make_user_message("Now stream an answer.", "09:43"));

    auto live = tui::make_assistant_message("", "09:44", true);
    live.reasoning_text = "Thinking about the **plan** first.";
    live.activity_recorded = true;
    source.push_back(std::move(live));
    return source;
}

/// The same messages without ids: markdown is only cached for an owner, so
/// this reference is built from scratch however the cache behaves.
std::vector<tui::UiMessage> uncached(std::vector<tui::UiMessage> messages) {
    for (auto& message : messages) {
        message.id.clear();
    }
    return messages;
}

/// Compares two screens cell by cell, ignoring the scrollbar column.
void require_same_cells(const ftxui::Screen& actual, const ftxui::Screen& expected) {
    REQUIRE(actual.dimx() == expected.dimx());
    REQUIRE(actual.dimy() == expected.dimy());
    for (int y = 0; y < actual.dimy(); ++y) {
        for (int x = 0; x + 1 < actual.dimx(); ++x) {
            const auto& a = actual.CellAt(x, y);
            const auto& e = expected.CellAt(x, y);
            INFO("cell " << x << "," << y << " '" << a.character << "' vs '" << e.character << "'");
            REQUIRE(a.character == e.character);
            REQUIRE(a.foreground_color == e.foreground_color);
            REQUIRE(a.background_color == e.background_color);
            REQUIRE(a.bold == e.bold);
            REQUIRE(a.dim == e.dim);
            REQUIRE(a.italic == e.italic);
            REQUIRE(a.inverted == e.inverted);
            REQUIRE(a.underlined == e.underlined);
            REQUIRE(a.underlined_double == e.underlined_double);
            REQUIRE(a.strikethrough == e.strikethrough);
            REQUIRE(a.blink == e.blink);
            REQUIRE((a.hyperlink == 0) == (e.hyperlink == 0));
            if (a.hyperlink != 0) {
                REQUIRE(actual.Hyperlink(a.hyperlink) == expected.Hyperlink(e.hyperlink));
            }
        }
    }
}

} // namespace

TEST_CASE("Cached transcript frames match the canonical render cell for cell while streaming",
          "[tui][history_component][render_cache][layout][visual]") {
    const auto with_spinner = [] {
        auto options = mock_options();
        options.show_spinner = true;
        return options;
    };
    const auto options = GENERATE(as<int>{}, 0, 1);  // spinner off / on
    const auto render_options = options == 0 ? mock_options() : with_spinner();
    const auto [width, height] = GENERATE(std::pair{96, 140}, std::pair{72, 36}, std::pair{48, 24});

    std::atomic<size_t> tick{0};
    tui::markdown_reuse::clear();
    auto source = rich_transcript();
    auto snapshot = std::make_shared<const std::vector<tui::UiMessage>>(source);
    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{[&]() { return snapshot; }},
        tick,
        [render_options] { return render_options; });

    const std::vector<std::string> deltas = {
        "Streaming ", "**now**", "\n\n- a list\n- grows", "\n\n```\ncode line\n",
        "more code\n```\n\nTail paragraph that wraps across the width of the terminal ",
        "and keeps going."};
    for (std::size_t frame = 0; frame <= deltas.size(); ++frame) {
        if (frame > 0) {
            source.back().text += deltas[frame - 1];
            snapshot = std::make_shared<const std::vector<tui::UiMessage>>(source);
        }
        // Twice per state: the second frame is drawn from the caches.
        for (int pass = 0; pass < 2; ++pass) {
            auto actual = ftxui::Screen(width, height);
            ftxui::Render(actual, history.OnRender());
            auto expected = ftxui::Screen(width, height);
            ftxui::Render(expected, tui::render_history_panel(uncached(source), 0, render_options));
            INFO("frame " << frame << " pass " << pass << " size " << width << "x" << height);
            require_same_cells(actual, expected);
        }
    }

    // The streamed card's finished blocks were replayed, not rebuilt.
    CHECK(tui::markdown_reuse::stats().hits > 0);

    // The stream ends: the settled card is drawn from its raster.
    source.back().pending = false;
    source.back().finalized = true;
    snapshot = std::make_shared<const std::vector<tui::UiMessage>>(source);
    for (int pass = 0; pass < 2; ++pass) {
        auto actual = ftxui::Screen(width, height);
        ftxui::Render(actual, history.OnRender());
        auto expected = ftxui::Screen(width, height);
        ftxui::Render(expected, tui::render_history_panel(uncached(source), 0, render_options));
        require_same_cells(actual, expected);
    }
}

TEST_CASE("Streaming lists and linked paragraphs match the canonical render cell for cell",
          "[tui][history_component][render_cache][layout][visual]") {
    const auto [width, height] = GENERATE(std::pair{96, 60}, std::pair{48, 20});
    std::atomic<size_t> tick{0};
    tui::markdown_reuse::clear();
    auto source = rich_transcript();
    auto snapshot = std::make_shared<const std::vector<tui::UiMessage>>(source);
    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{[&]() { return snapshot; }},
        tick,
        [] { return mock_options(); });

    const std::string answer =
        "See [Agent.cpp](/src/core/agent/Agent.cpp:12) and [docs](https://example.com).\n\n"
        "- one with [a](https://a.example)\n\n- two that wraps across a narrow terminal "
        "width more than once\n\n- three\n  continued\n\n"
        "1. first\n2. second [b](https://b.example)\n3. third\n\n"
        "Done with [c](https://c.example).";
    for (std::size_t end = 0; end < answer.size(); end = std::min(end + 9, answer.size())) {
        source.back().text = answer.substr(0, std::min(end + 9, answer.size()));
        snapshot = std::make_shared<const std::vector<tui::UiMessage>>(source);
        for (int pass = 0; pass < 2; ++pass) {
            auto actual = ftxui::Screen(width, height);
            ftxui::Render(actual, history.OnRender());
            auto expected = ftxui::Screen(width, height);
            ftxui::Render(expected, tui::render_history_panel(uncached(source), 0, mock_options()));
            INFO("text:\n" << source.back().text << "\npass " << pass);
            require_same_cells(actual, expected);
        }
    }
    CHECK(tui::markdown_reuse::stats().hits > 0);
    tui::markdown_reuse::clear();
}

TEST_CASE("virtualized viewport matches the canonical FTXUI transcript layout",
          "[tui][history_component][render_cache][layout]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> source;
    source.push_back(tui::make_user_message(
        "Explain why a cached DOM can still be expensive to lay out.", "12:34"));
    source.push_back(tui::make_assistant_message(
        "## Layout\n\nThe **visible result** must match the canonical renderer, including "
        "wrapping, borders, spacing, and the bottom scroll anchor.\n\n"
        "- first item\n- second item\n- third item",
        "",
        false));
    for (int i = 0; i < 12; ++i) {
        source.push_back(tui::make_info_message("status line " + std::to_string(i)));
    }
    auto messages = std::make_shared<const std::vector<tui::UiMessage>>(source);
    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{
            [messages]() { return messages; }
        },
        tick,
        mock_options);

    const auto reference = render_reference_viewport(source, 72, 14);
    const auto virtualized = render_history_viewport(history, 72, 14);
    REQUIRE(without_scrollbar(virtualized) == without_scrollbar(reference));
}

TEST_CASE("viewport raster composes with outer FTXUI decorators",
          "[tui][history_component][render_cache][layout]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> source{
        tui::make_user_message("outer style remains visible", ""),
        tui::make_assistant_message("inner **styles** still win", "", false),
    };
    auto messages = std::make_shared<const std::vector<tui::UiMessage>>(source);
    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{
            [messages]() { return messages; }
        },
        tick,
        mock_options);

    auto render = [](ftxui::Element panel) {
        panel = std::move(panel) | ftxui::color(ftxui::Color::Blue);
        auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(64),
                                            ftxui::Dimension::Fixed(10));
        ftxui::Render(screen, panel);
        return screen.ToString();
    };

    auto reference_panel = tui::render_history_panel(source, 0, mock_options());
    REQUIRE(render(history.OnRender()) == render(std::move(reference_panel)));
}

TEST_CASE("scrolling rebuilds only the bounded viewport",
          "[tui][history_component][render_cache][performance]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> source;
    source.reserve(150);
    for (int i = 0; i < 150; ++i) {
        source.push_back(tui::make_assistant_message(
            "message " + std::to_string(i) + " with enough content to wrap", "", false));
    }
    auto messages = std::make_shared<const std::vector<tui::UiMessage>>(std::move(source));
    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{
            [messages]() { return messages; }
        },
        tick,
        mock_options);

    static_cast<void>(render_history_viewport(history, 80, 10));
    const auto measured = history.MessageMeasureCount();
    const auto viewport_builds = history.ViewportBuildCount();
    history.ScrollPageUp();
    static_cast<void>(render_history_viewport(history, 80, 10));

    // Newly exposed cards are measured on demand, bounded by the viewport.
    REQUIRE(history.MessageMeasureCount() <= measured + 10);
    REQUIRE(history.ViewportBuildCount() == viewport_builds + 1);
}

TEST_CASE("terminal resize remeasures once and then returns to bounded frames",
          "[tui][history_component][render_cache][performance][layout]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> source;
    source.reserve(40);
    for (int i = 0; i < 40; ++i) {
        source.push_back(tui::make_assistant_message(
            "A wrapping message " + std::to_string(i)
                + " with enough words to have a width-dependent height.",
            "",
            false));
    }
    auto messages = std::make_shared<const std::vector<tui::UiMessage>>(source);
    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{
            [messages]() { return messages; }
        },
        tick,
        mock_options);

    static_cast<void>(render_history_viewport(history, 100, 12));
    const auto first_layout = history.MessageMeasureCount();
    REQUIRE(first_layout <= 12);

    const auto resized = render_history_viewport(history, 52, 12);
    REQUIRE(history.MessageMeasureCount() - first_layout <= 12);
    REQUIRE(without_scrollbar(resized)
            == without_scrollbar(render_reference_viewport(source, 52, 12)));

    const auto measured = history.MessageMeasureCount();
    static_cast<void>(render_history_viewport(history, 52, 12));
    REQUIRE(history.MessageMeasureCount() == measured);
}

TEST_CASE("streaming update remeasures only the changed message",
          "[tui][history_component][render_cache][performance]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> source;
    source.reserve(80);
    for (int i = 0; i < 80; ++i) {
        source.push_back(tui::make_assistant_message(
            "stable message " + std::to_string(i), "", false));
    }
    auto messages = std::make_shared<const std::vector<tui::UiMessage>>(source);
    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{
            [&messages]() { return messages; }
        },
        tick,
        mock_options);

    static_cast<void>(render_history_viewport(history, 90, 12));
    const auto measured = history.MessageMeasureCount();

    source.back().text += "\nstreamed continuation";
    messages = std::make_shared<const std::vector<tui::UiMessage>>(source);
    static_cast<void>(render_history_viewport(history, 90, 12));

    REQUIRE(history.CacheBuildCount() == 2);
    REQUIRE(history.MessageMeasureCount() == measured + 1);
}

// ── Differential fuzz vs the canonical renderer ─────────────────────────────
//
// The virtualized viewport must be byte-identical (modulo the approximate
// scrollbar) to render_history_panel's full layout for every card that is on
// screen. These tests fuzz content mixes, terminal sizes, and streaming
// autoscroll frames with a deterministic PRNG so any failure reproduces.

struct FuzzRng {
    std::uint64_t state;
    std::uint64_t next() {
        state += 0x9e3779b97f4a7c15ULL;
        std::uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    std::size_t pick(std::size_t bound) { return static_cast<std::size_t>(next() % bound); }
    std::string words(std::size_t count) {
        static constexpr std::string_view vocabulary[] = {
            "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
            "long-ish-token", "ok", "no", "'quoted'", "`code`", "**bold**",
            "Überstraße", "日本語のテキスト", "emoji 🎉 mix", "tab\there",
            "path/to/file.cpp", "a-very-long-unbreakable-identifier-name",
        };
        std::string out;
        for (std::size_t i = 0; i < count; ++i) {
            if (i > 0) out += ' ';
            out += vocabulary[pick(std::size(vocabulary))];
        }
        return out;
    }
};

std::vector<tui::UiMessage> random_transcript(FuzzRng& rng, std::size_t count) {
    std::vector<tui::UiMessage> source;
    source.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        switch (rng.pick(8)) {
        case 0:
            source.push_back(tui::make_user_message(
                rng.words(1 + rng.pick(30)),
                rng.pick(2) ? "12:34" : ""));
            break;
        case 1:
            source.push_back(tui::make_assistant_message(
                "## Header " + rng.words(2) + "\n\n" + rng.words(5 + rng.pick(60))
                    + "\n\n- " + rng.words(3) + "\n- " + rng.words(3),
                rng.pick(2) ? "12:35" : "",
                rng.pick(4) == 0));
            break;
        case 2:
            source.push_back(tui::make_info_message(rng.words(2 + rng.pick(20))));
            break;
        case 3:
            source.push_back(tui::make_warning_message(rng.words(2 + rng.pick(12))));
            break;
        case 4:
            source.push_back(tui::make_error_message(rng.words(2 + rng.pick(12))));
            break;
        case 5: {
            std::vector<tui::ToolActivity> tools;
            const std::size_t tool_count = 1 + rng.pick(3);
            for (std::size_t t = 0; t < tool_count; ++t) {
                auto tool = tui::make_tool_activity(
                    "tool-" + std::to_string(i) + "-" + std::to_string(t),
                    rng.pick(2) ? "read" : "search",
                    "{\"path\":\"" + rng.words(1) + ".cpp\"}",
                    rng.words(2 + rng.pick(10)));
                tool.status = static_cast<tui::ToolActivity::Status>(rng.pick(4));
                tool.result.summary = rng.words(1 + rng.pick(40));
                if (rng.pick(2)) tool.result.exit_code = 0;
                tools.push_back(std::move(tool));
            }
            source.push_back(tui::make_tool_group_message(std::move(tools),
                                                           rng.pick(2) == 0,
                                                           rng.pick(2) == 0));
            break;
        }
        case 6:
            source.push_back(tui::make_shell_command_message(
                rng.words(1 + rng.pick(6)), "12:36", rng.pick(2) == 0));
            break;
        default:
            source.push_back(tui::make_system_message(rng.words(4 + rng.pick(30))));
            break;
        }
    }
    return source;
}

std::string render_reference_viewport_at(const std::vector<tui::UiMessage>& messages,
                                         int width,
                                         int height,
                                         float scroll_pos,
                                         std::size_t tick = 0) {
    auto options = mock_options();
    options.scroll_pos = scroll_pos;
    auto panel = tui::render_history_panel(messages, tick, options);
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(width),
                                        ftxui::Dimension::Fixed(height));
    ftxui::Render(screen, panel);
    return strip_ansi(screen.ToString());
}

TEST_CASE("virtualized transcript matches the canonical renderer across fuzzed content",
          "[tui][history_component][render_cache][layout][fuzz]") {
    const std::pair<int, int> sizes[] = {
        {160, 50}, {80, 24}, {72, 14}, {52, 12}, {40, 9}, {200, 8},
    };
    for (std::uint64_t seed = 1; seed <= 24; ++seed) {
        FuzzRng rng{seed * 0x2545F4914F6CDD1DULL};
        const auto source = random_transcript(rng, 30 + rng.pick(50));
        CAPTURE(seed, source.size());
        auto messages = std::make_shared<const std::vector<tui::UiMessage>>(source);
        std::atomic<size_t> tick{0};
        tui::HistoryComponent history(
            std::function<tui::HistoryComponent::MessageSnapshot()>{
                [messages]() { return messages; }
            },
            tick,
            mock_options);

        for (const auto& [width, height] : sizes) {
            const auto virtualized = render_history_viewport(history, width, height);
            const auto reference = render_reference_viewport_at(source, width, height, 1.0f);
            INFO("seed=" << seed << " size=" << width << "x" << height);
            CHECK(without_scrollbar(virtualized) == without_scrollbar(reference));
        }
    }
}

TEST_CASE("virtualized transcript matches the canonical renderer at the top anchor",
          "[tui][history_component][render_cache][layout][fuzz]") {
    for (std::uint64_t seed = 25; seed <= 32; ++seed) {
        FuzzRng rng{seed * 0x2545F4914F6CDD1DULL};
        const auto source = random_transcript(rng, 30 + rng.pick(50));
        CAPTURE(seed, source.size());
        auto messages = std::make_shared<const std::vector<tui::UiMessage>>(source);
        std::atomic<size_t> tick{0};
        tui::HistoryComponent history(
            std::function<tui::HistoryComponent::MessageSnapshot()>{
                [messages]() { return messages; }
            },
            tick,
            mock_options);

        // A rendered transcript first: JumpToMessage consults content_height,
        // which is still the initial 1 before any frame.
        static_cast<void>(render_history_viewport(history, 72, 14));
        history.JumpToMessage(0, messages->size());
        {
            const auto virtualized = render_history_viewport(history, 72, 14);
            const auto reference = render_reference_viewport_at(source, 72, 14, 0.0f);
            INFO("seed=" << seed);
            CHECK(without_scrollbar(virtualized) == without_scrollbar(reference));
        }
    }
}

TEST_CASE("streaming autoscroll frames match the canonical renderer",
          "[tui][history_component][render_cache][fuzz][regression]") {
    for (std::uint64_t seed = 101; seed <= 106; ++seed) {
        FuzzRng rng{seed * 0x2545F4914F6CDD1DULL};
        auto source = random_transcript(rng, 20 + rng.pick(40));
        std::atomic<size_t> tick{0};
        auto messages = std::make_shared<const std::vector<tui::UiMessage>>(source);
        tui::HistoryComponent history(
            std::function<tui::HistoryComponent::MessageSnapshot()>{
                [&messages]() { return messages; }
            },
            tick,
            mock_options);

        // Simulate a live turn: tokens append to the streaming card, whole
        // cards finish, and new cards appear — every frame is auto-scrolled.
        for (int frame = 0; frame < 24; ++frame) {
            tick.store(static_cast<size_t>(frame), std::memory_order_relaxed);
            switch (rng.pick(5)) {
            case 0:
                source.back().text += " " + rng.words(1 + rng.pick(8));
                break;
            case 1:
                source.back().pending = false;
                source.back().text += "\n\n" + rng.words(4 + rng.pick(20));
                break;
            case 2:
                source.push_back(tui::make_user_message(rng.words(2 + rng.pick(20))));
                break;
            case 3:
                source.push_back(tui::make_assistant_message(rng.words(1 + rng.pick(10)),
                                                             "", true));
                break;
            default:
                source.push_back(tui::make_info_message(rng.words(1 + rng.pick(6))));
                break;
            }
            messages = std::make_shared<const std::vector<tui::UiMessage>>(source);

            const auto virtualized = render_history_viewport(history, 100, 24);
            const auto reference = render_reference_viewport_at(
                source, 100, 24, 1.0f, tick.load(std::memory_order_relaxed));
            INFO("seed=" << seed << " frame=" << frame);
            CHECK(without_scrollbar(virtualized) == without_scrollbar(reference));
        }
    }
}

TEST_CASE("scrolling through the transcript measures every card exactly once",
          "[tui][history_component][render_cache][performance][regression]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> source;
    source.reserve(120);
    for (int i = 0; i < 120; ++i) {
        source.push_back(tui::make_assistant_message(
            "message " + std::to_string(i) + "\n" + FuzzRng{static_cast<std::uint64_t>(i)}.words(30),
            "", false));
    }
    auto messages = std::make_shared<const std::vector<tui::UiMessage>>(source);
    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{
            [messages]() { return messages; }
        },
        tick,
        mock_options);

    static_cast<void>(render_history_viewport(history, 80, 15));
    history.JumpToMessage(0, messages->size());
    for (int page = 0; page < 200 && history.MessageMeasureCount() < messages->size();
         ++page) {
        history.ScrollPageDown();
        static_cast<void>(render_history_viewport(history, 80, 15));
    }
    REQUIRE(history.MessageMeasureCount() == messages->size());

    // Fully measured state must agree with the canonical layout again.
    history.ResetToBottom();
    const auto virtualized = render_history_viewport(history, 80, 15);
    CHECK(without_scrollbar(virtualized)
          == without_scrollbar(render_reference_viewport_at(source, 80, 15, 1.0f)));
}

TEST_CASE("resuming a long transcript lays out only the visible cards",
          "[tui][history_component][render_cache][performance][regression]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> source;
    source.reserve(3000);
    for (int i = 0; i < 3000; ++i) {
        source.push_back(tui::make_assistant_message(
            "## Turn " + std::to_string(i)
                + "\n\nA paragraph with **formatting** and `code` that wraps.",
            "",
            false));
    }
    auto messages = std::make_shared<const std::vector<tui::UiMessage>>(source);
    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{
            [messages]() { return messages; }
        },
        tick,
        mock_options);

    const auto rendered = render_history_viewport(history, 100, 30);
    REQUIRE(history.MessageMeasureCount() <= 30);
    REQUIRE_THAT(rendered, Catch::Matchers::ContainsSubstring("Turn 2999"));

    // The bottom of a partially measured transcript is still pixel-exact.
    std::vector<tui::UiMessage> tail(source.end() - 40, source.end());
    tui::HistoryComponent tail_history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{
            [tail = std::make_shared<const std::vector<tui::UiMessage>>(tail)]() {
                return tail;
            }
        },
        tick,
        mock_options);
    REQUIRE(without_scrollbar(rendered)
            == without_scrollbar(render_history_viewport(tail_history, 100, 30)));
}

TEST_CASE("lazy measurement keeps the reading position anchored",
          "[tui][history_component][render_cache][layout][regression]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> source;
    source.reserve(300);
    for (int i = 0; i < 300; ++i) {
        // Heights far from the estimate force large corrections.
        std::string text = "ANCHOR_" + std::to_string(i) + "\n\n";
        for (int line = 0; line < i % 7; ++line) {
            text += "- item " + std::to_string(line) + "\n";
        }
        source.push_back(tui::make_assistant_message(std::move(text), "", false));
    }
    auto messages = std::make_shared<const std::vector<tui::UiMessage>>(source);
    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{
            [messages]() { return messages; }
        },
        tick,
        mock_options);

    static_cast<void>(render_history_viewport(history, 80, 20));
    for (int page = 0; page < 5; ++page) {
        history.ScrollPageUp();
    }
    const auto reading = render_history_viewport(history, 80, 20);
    // Re-rendering must not move content even though more cards got measured.
    REQUIRE(render_history_viewport(history, 80, 20) == reading);
    REQUIRE(render_history_viewport(history, 80, 20) == reading);

    history.JumpToMessage(0, messages->size());
    const auto top = render_history_viewport(history, 80, 20);
    REQUIRE_THAT(top, Catch::Matchers::ContainsSubstring("ANCHOR_0"));
    REQUIRE(history.MessageMeasureCount() < messages->size());
}

TEST_CASE("transcript selection keeps native visible-card semantics",
          "[tui][history_component][render_cache][selection]") {
    std::atomic<size_t> tick{0};
    auto messages = std::make_shared<const std::vector<tui::UiMessage>>(
        std::vector<tui::UiMessage>{
            tui::make_user_message("SELECT_THIS_EXACT_TEXT", "")
        });
    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{
            [messages]() { return messages; }
        },
        tick,
        mock_options);

    static_cast<void>(render_history_viewport(history, 60, 6));
    const auto selected = select_history_viewport(
        history, 60, 6, ftxui::Selection(0, 0, 58, 5));
    REQUIRE_THAT(selected, Catch::Matchers::ContainsSubstring("SELECT_THIS_EXACT_TEXT"));
}

TEST_CASE("A selection stays on its text while the reply streams",
          "[tui][history_component][selection][regression]") {
    constexpr int kWidth = 60;
    constexpr int kHeight = 14;
    std::atomic<size_t> tick{0};
    const auto reply = [](int lines) {
        std::string text;
        for (int line = 0; line < lines; ++line) {
            text += std::format("STREAMED_LINE_{:02}\n\n", line);
        }
        auto message = tui::make_assistant_message(std::move(text), "", true);
        message.id = "reply";
        return std::make_shared<const std::vector<tui::UiMessage>>(
            std::vector<tui::UiMessage>{tui::make_user_message("question", ""),
                                        std::move(message)});
    };
    auto messages = reply(12);
    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{
            [&messages]() { return messages; }
        },
        tick,
        mock_options);

    // What App does with a drag: the component sees each event first, and the
    // frame gets the pointer's screen cells, whatever has scrolled since.
    int press_x = 0, press_y = 0, last_x = 0, last_y = 0;
    const auto mouse = [&](ftxui::Mouse::Motion motion, int x, int y) {
        ftxui::Mouse event;
        event.button = ftxui::Mouse::Left;
        event.motion = motion;
        event.x = last_x = x;
        event.y = last_y = y;
        if (motion == ftxui::Mouse::Pressed) {
            press_x = x;
            press_y = y;
        }
        CHECK_FALSE(history.OnEvent(ftxui::Event::Mouse("", event)));
    };
    struct Drawn {
        std::string copied;
        std::string highlighted;
        std::string text;
    };
    const auto draw_at = [&](int width) {
        auto panel = ftxui::vbox({ftxui::text("BANNER"), history.OnRender() | ftxui::flex});
        ftxui::Screen screen(width, kHeight);
        screen.SetSelectionStyle([](ftxui::Cell& cell) { cell.blink = true; });
        ftxui::Selection selection(press_x, press_y, last_x, last_y);
        ftxui::Render(screen, panel.get(), selection);
        Drawn drawn{.copied = selection.GetParts(), .text = strip_ansi(screen.ToString())};
        for (int y = 0; y < screen.dimy(); ++y) {
            for (int x = 0; x < screen.dimx(); ++x) {
                if (screen.CellAt(x, y).blink) drawn.highlighted += screen.CellAt(x, y).character;
            }
        }
        return drawn;
    };
    // GCC rejects any local variable, even a static one, in a default argument.
    const auto draw = [&] { return draw_at(kWidth); };

    const auto line = rendered_cell_of(draw().text, "STREAMED_LINE_10");
    REQUIRE(line.row > 1);

    SECTION("a finished selection follows its text and leaves the screen with it") {
        const bool backwards = GENERATE(false, true);
        const int from = line.column + (backwards ? 15 : 0);
        const int to = line.column + (backwards ? 0 : 15);
        mouse(ftxui::Mouse::Pressed, from, line.row);
        mouse(ftxui::Mouse::Moved, to, line.row);
        mouse(ftxui::Mouse::Released, to, line.row);
        CHECK(draw().highlighted == "STREAMED_LINE_10");

        messages = reply(14);
        const auto later = draw();
        CHECK(rendered_cell_of(later.text, "STREAMED_LINE_10").row == line.row - 4);
        CHECK(later.highlighted == "STREAMED_LINE_10");
        CHECK(later.copied == "STREAMED_LINE_10");

        messages = reply(30);
        const auto gone = draw();
        CHECK(gone.highlighted.empty());
        CHECK(rendered_cell_of(gone.text, "STREAMED_LINE_29").row > 0);

        history.ScrollUp(0.5f);
        // The rows it covered are laid out anew at another width.
        CHECK(draw_at(kWidth - 10).highlighted.empty());
    }

    SECTION("a drag keeps the text it started on, also once that is off the screen") {
        mouse(ftxui::Mouse::Pressed, line.column, line.row);
        messages = reply(20);
        const auto end = rendered_cell_of(draw().text, "STREAMED_LINE_19");
        REQUIRE(end.row > 0);
        mouse(ftxui::Mouse::Moved, end.column + 15, end.row);
        const auto dragged = draw();
        CHECK(dragged.copied.starts_with("STREAMED_LINE_10"));
        CHECK(dragged.copied.ends_with("STREAMED_LINE_19"));
        CHECK(dragged.highlighted.ends_with("STREAMED_LINE_19"));

        // Releasing without moving selects nothing new.
        messages = reply(22);
        static_cast<void>(draw());
        mouse(ftxui::Mouse::Released, end.column + 15, end.row);
        CHECK(draw().copied == dragged.copied);
    }

    SECTION("a drag that ends below the transcript does not grow with the reply") {
        mouse(ftxui::Mouse::Pressed, line.column, line.row);
        mouse(ftxui::Mouse::Released, 3, kHeight + 2);
        REQUIRE_THAT(draw().copied, Catch::Matchers::ContainsSubstring("STREAMED_LINE_11"));
        messages = reply(16);
        CHECK_THAT(draw().copied, !Catch::Matchers::ContainsSubstring("STREAMED_LINE_13"));
    }

    SECTION("a drag outside the transcript selects none of it") {
        mouse(ftxui::Mouse::Pressed, 0, 0);
        mouse(ftxui::Mouse::Released, 5, 0);
        CHECK(draw().copied == "BANNER");
    }
}

TEST_CASE("transcript selection cannot paint outside its viewport",
          "[tui][history_component][render_cache][selection][regression]") {
    std::atomic<size_t> tick{0};
    std::string long_message;
    for (int line = 0; line < 30; ++line) {
        long_message += "OFFSCREEN_TRANSCRIPT_LINE_" + std::to_string(line) + "\n";
    }
    auto messages = std::make_shared<const std::vector<tui::UiMessage>>(
        std::vector<tui::UiMessage>{
            tui::make_assistant_message(std::move(long_message), "", false)
        });
    tui::HistoryComponent history(
        std::function<tui::HistoryComponent::MessageSnapshot()>{
            [messages]() { return messages; }
        },
        tick,
        mock_options);

    constexpr int kWidth = 60;
    constexpr int kHeight = 8;
    auto panel = ftxui::vbox({
        ftxui::text("BANNER_MUST_STAY_VISIBLE"),
        history.OnRender() | ftxui::flex,
    });
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(kWidth),
                                        ftxui::Dimension::Fixed(kHeight));
    ftxui::Selection selection(0, 1, kWidth - 1, kHeight - 1);
    ftxui::Render(screen, panel.get(), selection);

    const auto rendered = strip_ansi(screen.ToString());
    REQUIRE(rendered.starts_with("BANNER_MUST_STAY_VISIBLE"));
    const auto first_transcript_line = rendered.find("OFFSCREEN_TRANSCRIPT_LINE_");
    REQUIRE(first_transcript_line != std::string::npos);
    REQUIRE(first_transcript_line > rendered.find('\n'));
}

TEST_CASE("HistoryComponent invalidates render cache when tool approval changes",
          "[tui][history_component][render_cache]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> messages;
    auto assistant = tui::make_assistant_message("", "", true);
    assistant.tools.push_back(tui::make_tool_activity(
        "tool-1", "read", R"({"path":"README.md"})", "Read README.md"));
    messages.push_back(std::move(assistant));

    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        mock_options);

    const auto before_approval = render_history_text(history);
    REQUIRE_THAT(before_approval,
                 !Catch::Matchers::ContainsSubstring("auto-approved"));

    // YOLO approval changes a pending tool in place. Pending tools do not run
    // the animation ticker, so this field must invalidate the content cache on
    // its own when MainApp wakes the UI.
    messages.front().tools.front().auto_approved = true;

    const auto after_approval = render_history_text(history);
    REQUIRE_THAT(after_approval,
                 Catch::Matchers::ContainsSubstring("auto-approved"));
}

namespace {

/// One assistant turn that changed a single text file, so its change box has a
/// row that can be toggled and an affordance that can be clicked.
std::vector<tui::UiMessage> messages_with_one_change() {
    auto answer = tui::make_assistant_message("All done.", "", false);
    answer.turn_changes.files = {
        core::changes::FileChange{
            .kind = core::changes::FileChangeKind::Modified,
            .path = "src/app.cpp",
            .diff = "--- a/src/app.cpp\n+++ b/src/app.cpp\n@@ -1 +1 @@\n-old-line\n+new-line\n",
            .added = 1,
            .deleted = 1,
        },
    };
    return {std::move(answer)};
}

void click(tui::HistoryComponent& history, RenderedCell cell) {
    ftxui::Mouse mouse;
    mouse.button = ftxui::Mouse::Left;
    mouse.motion = ftxui::Mouse::Pressed;
    mouse.x = cell.column;
    mouse.y = cell.row;
    REQUIRE(history.OnEvent(ftxui::Event::Mouse("", mouse)));
}

} // namespace

TEST_CASE("HistoryComponent sends an affordance click to the comparer, not to the row",
          "[tui][history_component][diff_comparer]") {
    std::atomic<size_t> tick{0};
    auto messages = messages_with_one_change();
    const std::string message_id = messages.front().id;

    tui::ConversationRenderOptions options;
    options.show_diff_comparer_affordance = true;
    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        [&options]() { return options; });

    std::vector<std::string> opened;
    history.SetFileChangeActionOpener(
        [&opened](std::string_view key) { opened.emplace_back(key); });

    const auto rendered = render_history_text(history);
    const auto affordance = rendered_cell_of(rendered, "\u2197");
    REQUIRE(affordance.row >= 0);
    click(history, affordance);

    REQUIRE(opened.size() == 1);
    CHECK(opened.front() == tui::turn_file_change_open_key(message_id, "src/app.cpp"));
    // The same click must not also have toggled the row open.
    CHECK_THAT(render_history_text(history),
               !Catch::Matchers::ContainsSubstring("new-line"));
}

TEST_CASE("HistoryComponent sends a document click to the pane, not to the comparer",
          "[tui][history_component][document]") {
    std::atomic<size_t> tick{0};
    auto messages = messages_with_one_change();
    const std::string message_id = messages.front().id;

    tui::ConversationRenderOptions options;
    options.show_diff_comparer_affordance = true;
    options.show_document_affordance = true;
    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        [&options]() { return options; });

    std::vector<std::string> opened;
    history.SetFileChangeActionOpener(
        [&opened](std::string_view key) { opened.emplace_back(key); });

    const auto rendered = render_history_text(history);
    const auto affordance = rendered_cell_of(rendered, "\u2261");
    REQUIRE(affordance.row >= 0);
    click(history, affordance);

    REQUIRE(opened.size() == 1);
    const auto ref = tui::parse_turn_file_change_open_key(opened.front());
    REQUIRE(ref.has_value());
    CHECK(ref->action == tui::FileChangeAction::view);
    CHECK(ref->message_id == message_id);
    CHECK(ref->path == "src/app.cpp");
    CHECK_THAT(render_history_text(history),
               !Catch::Matchers::ContainsSubstring("new-line"));
}

namespace {

/// One sent prompt and its answer: the prompt's bubble is the edit target.
std::vector<tui::UiMessage> messages_with_user_prompt() {
    return {tui::make_user_message("EDIT_THIS_PROMPT", ""),
            tui::make_assistant_message("done", "", false)};
}

ftxui::Mouse left_press(int x, int y, bool meta = false) {
    ftxui::Mouse mouse;
    mouse.button = ftxui::Mouse::Left;
    mouse.motion = ftxui::Mouse::Pressed;
    mouse.x = x;
    mouse.y = y;
    mouse.meta = meta;
    return mouse;
}

} // namespace

TEST_CASE("UserMessageClickTracker recognizes the edit gesture",
          "[tui][history_component][message_edit]") {
    using Clock = tui::UserMessageClickTracker::Clock;
    using namespace std::chrono_literals;
    const auto t0 = Clock::time_point{};
    const auto press = left_press(10, 4);

    tui::UserMessageClickTracker tracker;
    // The first press never edits: it may still become a selection.
    CHECK_FALSE(tracker.edit_press("user:a", press, t0));
    // A second press on the same cell within the window edits.
    CHECK(tracker.edit_press("user:a", press, t0 + 300ms));
    // The gesture consumed the press: the next one starts over.
    CHECK_FALSE(tracker.edit_press("user:a", press, t0 + 310ms));
    // Too late for a double-click: a new first press.
    CHECK_FALSE(tracker.edit_press("user:a", press, t0 + 800ms));
    // A different bubble starts over.
    CHECK_FALSE(tracker.edit_press("user:b", press, t0 + 820ms));
    // More than one column away is not a double-click.
    CHECK_FALSE(tracker.edit_press("user:b", left_press(13, 4), t0 + 830ms));
    // A drag between the presses is a selection, not a gesture.
    CHECK_FALSE(tracker.edit_press("user:c", press, t0 + 900ms));
    tracker.drag();
    CHECK_FALSE(tracker.edit_press("user:c", press, t0 + 910ms));
    // An Option-click says it outright.
    CHECK(tracker.edit_press("user:d", left_press(10, 4, /*meta=*/true), t0 + 950ms));
    // One column of slack is allowed, as on the thread tabs.
    CHECK_FALSE(tracker.edit_press("user:e", press, t0 + 1000ms));
    CHECK(tracker.edit_press("user:e", left_press(11, 4), t0 + 1050ms));
}

TEST_CASE("HistoryComponent opens the prompt editor on a double-click",
          "[tui][history_component][message_edit]") {
    std::atomic<size_t> tick{0};
    auto messages = messages_with_user_prompt();
    const std::string message_id = messages.front().id;
    tui::ConversationRenderOptions options;
    tui::HistoryComponent history(
        [&messages]() { return messages; }, tick, [&options]() { return options; });

    std::vector<std::string> opened;
    history.SetUserMessageEditOpener(
        [&opened](std::string_view key) { opened.emplace_back(key); });

    const auto rendered = render_history_text(history);
    const auto cell = rendered_cell_of(rendered, "EDIT_THIS_PROMPT");
    REQUIRE(cell.row >= 0);

    // The first press stays with FTXUI so a selection can still start.
    CHECK_FALSE(history.OnEvent(ftxui::Event::Mouse("", left_press(cell.column, cell.row))));
    CHECK(opened.empty());
    ftxui::Mouse released = left_press(cell.column, cell.row);
    released.motion = ftxui::Mouse::Released;
    CHECK_FALSE(history.OnEvent(ftxui::Event::Mouse("", released)));
    // A frame drawn between the presses (the app redraws on wake) must keep
    // the hitbox alive even when the card is served from the frame cache.
    static_cast<void>(render_history_text(history));
    CHECK(history.OnEvent(ftxui::Event::Mouse("", left_press(cell.column, cell.row))));
    REQUIRE(opened.size() == 1);
    CHECK(opened.front() == tui::user_message_hitbox_key(message_id));
    // The gesture is not a disclosure toggle: the transcript is unchanged.
    CHECK(render_history_text(history) == rendered);
}

TEST_CASE("HistoryComponent opens the prompt editor on an Option-click",
          "[tui][history_component][message_edit]") {
    std::atomic<size_t> tick{0};
    auto messages = messages_with_user_prompt();
    const std::string message_id = messages.front().id;
    tui::ConversationRenderOptions options;
    tui::HistoryComponent history(
        [&messages]() { return messages; }, tick, [&options]() { return options; });

    std::vector<std::string> opened;
    history.SetUserMessageEditOpener(
        [&opened](std::string_view key) { opened.emplace_back(key); });

    const auto rendered = render_history_text(history);
    const auto cell = rendered_cell_of(rendered, "EDIT_THIS_PROMPT");
    REQUIRE(cell.row >= 0);
    CHECK(history.OnEvent(ftxui::Event::Mouse(
        "", left_press(cell.column, cell.row, /*meta=*/true))));
    REQUIRE(opened.size() == 1);
    CHECK(opened.front() == tui::user_message_hitbox_key(message_id));
}

TEST_CASE("HistoryComponent leaves a single click and a drag on a prompt to selection",
          "[tui][history_component][message_edit]") {
    std::atomic<size_t> tick{0};
    auto messages = messages_with_user_prompt();
    tui::ConversationRenderOptions options;
    tui::HistoryComponent history(
        [&messages]() { return messages; }, tick, [&options]() { return options; });

    std::vector<std::string> opened;
    history.SetUserMessageEditOpener(
        [&opened](std::string_view key) { opened.emplace_back(key); });

    const auto rendered = render_history_text(history);
    const auto cell = rendered_cell_of(rendered, "EDIT_THIS_PROMPT");
    REQUIRE(cell.row >= 0);

    // A single click never edits.
    CHECK_FALSE(history.OnEvent(ftxui::Event::Mouse("", left_press(cell.column, cell.row))));
    ftxui::Mouse released = left_press(cell.column, cell.row);
    released.motion = ftxui::Mouse::Released;
    CHECK_FALSE(history.OnEvent(ftxui::Event::Mouse("", released)));
    CHECK(opened.empty());

    // A drag that returns to its start is still a selection: the moved
    // pointer cancelled the pending first press.
    ftxui::Mouse moved = left_press(cell.column + 3, cell.row);
    moved.motion = ftxui::Mouse::Moved;
    CHECK_FALSE(history.OnEvent(ftxui::Event::Mouse("", moved)));
    CHECK_FALSE(history.OnEvent(ftxui::Event::Mouse("", left_press(cell.column, cell.row))));
    CHECK(opened.empty());
}

TEST_CASE("HistoryComponent marks the prompt being edited",
          "[tui][history_component][message_edit]") {
    std::atomic<size_t> tick{0};
    auto messages = messages_with_user_prompt();
    tui::ConversationRenderOptions options;
    tui::HistoryComponent history(
        [&messages]() { return messages; }, tick, [&options]() { return options; });

    const auto plain = render_history_text(history);
    CHECK_THAT(plain, !Catch::Matchers::ContainsSubstring("✎ editing"));

    options.editing_user_message_id = messages.front().id;
    const auto marked = render_history_text(history);
    CHECK_THAT(marked, Catch::Matchers::ContainsSubstring("✎ editing"));
    CHECK_THAT(marked, Catch::Matchers::ContainsSubstring("EDIT_THIS_PROMPT"));

    // Ending the edit must rebuild the cached card without the mark.
    options.editing_user_message_id.clear();
    CHECK_THAT(render_history_text(history),
               !Catch::Matchers::ContainsSubstring("✎ editing"));
}

TEST_CASE("HistoryComponent leaves the pointer to what covers it",
          "[tui][history_component][regression]") {
    // FTXUI offers every mouse event to the transcript first; a popover over
    // it or a pane beside it must get the wheel and the clicks in its cells.
    std::atomic<size_t> tick{0};
    auto messages = messages_with_one_change();

    tui::ConversationRenderOptions options;
    options.show_diff_comparer_affordance = true;
    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        [&options]() { return options; });
    std::vector<std::string> opened;
    history.SetFileChangeActionOpener(
        [&opened](std::string_view key) { opened.emplace_back(key); });

    const auto affordance = rendered_cell_of(render_history_text(history), "\u2197");
    REQUIRE(affordance.row >= 0);
    bool covered = true;
    history.SetPointerCover([&covered](int, int) { return covered; });

    ftxui::Mouse wheel;
    wheel.button = ftxui::Mouse::WheelUp;
    wheel.motion = ftxui::Mouse::Pressed;
    wheel.x = affordance.column;
    wheel.y = affordance.row;
    ftxui::Mouse press = wheel;
    press.button = ftxui::Mouse::Left;

    CHECK_FALSE(history.OnEvent(ftxui::Event::Mouse("", wheel)));
    CHECK(history.IsAutoScrollFollowing());
    CHECK_FALSE(history.OnEvent(ftxui::Event::Mouse("", press)));
    CHECK(opened.empty());

    // The same cells answer again once nothing covers them.
    covered = false;
    CHECK(history.OnEvent(ftxui::Event::Mouse("", wheel)));
    CHECK_FALSE(history.IsAutoScrollFollowing());
    click(history, affordance);
    CHECK(opened.size() == 1);
}

TEST_CASE("HistoryComponent still toggles a change row clicked elsewhere",
          "[tui][history_component][diff_comparer]") {
    std::atomic<size_t> tick{0};
    auto messages = messages_with_one_change();

    tui::ConversationRenderOptions options;
    options.show_diff_comparer_affordance = true;
    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        [&options]() { return options; });

    bool opened = false;
    history.SetFileChangeActionOpener([&opened](std::string_view) { opened = true; });

    const auto rendered = render_history_text(history);
    const auto row = rendered_cell_of(rendered, "src/app.cpp");
    REQUIRE(row.row >= 0);
    click(history, row);

    CHECK_FALSE(opened);
    CHECK_THAT(render_history_text(history), Catch::Matchers::ContainsSubstring("new-line"));
}

TEST_CASE("HistoryComponent treats the gap before an affordance as the row",
          "[tui][history_component][diff_comparer]") {
    std::atomic<size_t> tick{0};
    auto messages = messages_with_one_change();

    tui::ConversationRenderOptions options;
    options.show_diff_comparer_affordance = true;
    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        [&options]() { return options; });

    bool opened = false;
    history.SetFileChangeActionOpener([&opened](std::string_view) { opened = true; });

    const auto rendered = render_history_text(history);
    auto gap = rendered_cell_of(rendered, "\u2197");
    REQUIRE(gap.column >= 1);
    --gap.column;
    click(history, gap);

    // Only the glyph opens the comparer; a near miss toggles the row instead.
    CHECK_FALSE(opened);
    CHECK_THAT(render_history_text(history), Catch::Matchers::ContainsSubstring("new-line"));
}

TEST_CASE("HistoryComponent expands the disclosures a host action names",
          "[tui][history_component][diff_comparer]") {
    std::atomic<size_t> tick{0};
    auto messages = messages_with_one_change();
    const std::string message_id = messages.front().id;

    tui::ConversationRenderOptions options;
    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        [&options]() { return options; });

    CHECK_THAT(render_history_text(history), !Catch::Matchers::ContainsSubstring("new-line"));

    history.ExpandDisclosures({tui::turn_file_change_key(message_id, "src/app.cpp")});

    CHECK_THAT(render_history_text(history), Catch::Matchers::ContainsSubstring("new-line"));
}

namespace {

ftxui::Event left_mouse(ftxui::Mouse::Motion motion, int x, int y) {
    ftxui::Mouse mouse;
    mouse.button = ftxui::Mouse::Left;
    mouse.motion = motion;
    mouse.x = x;
    mouse.y = y;
    return ftxui::Event::Mouse("", mouse);
}

} // namespace

TEST_CASE("A redraw notification never reaches the transcript as handled input",
          "[tui][history_component][selection][regression]") {
    // FTXUI cancels an in-progress mouse selection whenever the component tree
    // consumes an event, and it posts Event::Custom right after every selection
    // change. MainApp's root handler must therefore answer a notification with
    // `false`: answering `true` made a drag over a reply wipe itself between two
    // mouse moves, so no text could be selected out of the transcript. The tree
    // below mirrors MainApp's shape — the transcript next to a focused prompt
    // under the root handler, plus a modal that claims everything else.
    std::atomic<size_t> tick{0};
    auto messages = std::make_shared<const std::vector<tui::UiMessage>>(
        std::vector<tui::UiMessage>{
            tui::make_assistant_message("SELECT_THIS_EXACT_TEXT", "", false)});
    auto history = ftxui::Make<tui::HistoryComponent>(
        std::function<tui::HistoryComponent::MessageSnapshot()>{
            [messages]() { return messages; }
        },
        tick,
        mock_options);

    int modal_claims = 0;
    bool modal_open = true;
    // Focusable, like PromptInput: FTXUI moves a container's focus off a child
    // that cannot take it, which would hand the keys to the transcript.
    auto prompt = ftxui::Renderer([](bool) { return ftxui::text("Ask anything"); });
    auto root = ftxui::CatchEvent(prompt, [&](ftxui::Event event) {
        if (tui::is_refresh_notification(event)) {
            return false;
        }
        if (modal_open) {
            // The shape of the file-system picker, the conversation search panel
            // and the remote-activity panel: claim the event, then wake the UI,
            // which posts another notification.
            ++modal_claims;
            return true;
        }
        return false;
    });
    auto container = ftxui::Container::Vertical({history | ftxui::flex, root});
    prompt->TakeFocus();

    // Lay the tree out once: the render pass is what gives it focus, and it is
    // what publishes the transcript's own click hitboxes.
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(60),
                                        ftxui::Dimension::Fixed(8));
    auto drawn = container->Render();
    ftxui::Render(screen, drawn);

    // The dispatch path is live, so the checks below cannot pass by accident: a
    // modal does claim ordinary input.
    CHECK(container->OnEvent(ftxui::Event::ArrowDown));
    CHECK(modal_claims == 1);

    // A notification is not input. Claiming it would both cancel the selection
    // it announces and hand it to a modal that requeues it, spinning inside one
    // FTXUI task drain.
    CHECK_FALSE(container->OnEvent(ftxui::Event::Custom));
    CHECK(modal_claims == 1);

    // Neither may any step of a left-drag over a reply: FTXUI drives the
    // selection itself while the tree consumes none of it.
    modal_open = false;
    const auto cell = rendered_cell_of(strip_ansi(screen.ToString()), "SELECT_THIS");
    REQUIRE(cell.row >= 0);
    CHECK_FALSE(container->OnEvent(left_mouse(ftxui::Mouse::Pressed, cell.column, cell.row)));
    CHECK_FALSE(container->OnEvent(left_mouse(ftxui::Mouse::Moved, cell.column + 8, cell.row)));
    CHECK_FALSE(container->OnEvent(left_mouse(ftxui::Mouse::Released, cell.column + 8, cell.row)));
    CHECK(modal_claims == 1);
}

namespace {

void mouse(tui::HistoryComponent& history, RenderedCell cell, ftxui::Mouse::Motion motion) {
    ftxui::Mouse event;
    event.button = ftxui::Mouse::Left;
    event.motion = motion;
    event.x = cell.column;
    event.y = cell.row;
    std::ignore = history.OnEvent(ftxui::Event::Mouse("", event));
}

} // namespace

TEST_CASE("HistoryComponent opens a link clicked in a reply, not one dragged across",
          "[tui][history_component][document]") {
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> messages{tui::make_assistant_message(
        "The numbers are in [bench.md](/work/bench.md:3) now.", "", false)};
    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        []() { return tui::ConversationRenderOptions{}; });
    std::vector<std::string> opened;
    history.SetLinkOpener([&opened](std::string_view href) { opened.emplace_back(href); });

    const auto rendered = render_history_text(history);
    // The label alone: the path is what the click opens, not what is read.
    CHECK_FALSE(rendered.contains("/work/bench.md"));
    const auto link = rendered_cell_of(rendered, "bench.md");
    REQUIRE(link.row >= 0);

    mouse(history, link, ftxui::Mouse::Pressed);
    mouse(history, {.row = link.row, .column = link.column + 40}, ftxui::Mouse::Released);
    CHECK(opened.empty());

    // Selecting part of the label, back to where it started, is a drag too.
    mouse(history, link, ftxui::Mouse::Pressed);
    mouse(history, {.row = link.row, .column = link.column + 3}, ftxui::Mouse::Moved);
    mouse(history, link, ftxui::Mouse::Released);
    CHECK(opened.empty());

    mouse(history, link, ftxui::Mouse::Pressed);
    mouse(history, link, ftxui::Mouse::Released);
    REQUIRE(opened.size() == 1);
    CHECK(opened.front() == "/work/bench.md:3");
}

TEST_CASE("A link in a streaming reply opens from the replayed blocks above the tail",
          "[tui][history_component][document][render_cache]") {
    tui::markdown_reuse::clear();
    std::atomic<size_t> tick{0};
    std::vector<tui::UiMessage> messages{tui::make_assistant_message(
        "Intro with [bench.md](/work/bench.md:3).\n\n"
        "- item with [notes.md](/work/notes.md:9)\n\n"
        "- the last item",
        "", /*pending=*/true)};
    tui::HistoryComponent history(
        [&messages]() { return messages; },
        tick,
        []() { return tui::ConversationRenderOptions{}; });
    std::vector<std::string> opened;
    history.SetLinkOpener([&opened](std::string_view href) { opened.emplace_back(href); });

    // Each frame the tail grows; the blocks holding the links are replayed.
    std::string rendered;
    for (const std::string_view delta : {" grows", " and", " grows."}) {
        messages.back().text += delta;
        rendered = render_history_text(history);
    }
    CHECK(tui::markdown_reuse::stats().hits > 0);

    for (const auto& [label, href] : {std::pair{"bench.md", "/work/bench.md:3"},
                                      std::pair{"notes.md", "/work/notes.md:9"}}) {
        const auto link = rendered_cell_of(rendered, label);
        REQUIRE(link.row >= 0);
        opened.clear();
        mouse(history, link, ftxui::Mouse::Pressed);
        mouse(history, link, ftxui::Mouse::Released);
        REQUIRE(opened.size() == 1);
        CHECK(opened.front() == href);
    }
    tui::markdown_reuse::clear();
}

// ============================================================================
// Revealing one card (an opened bookmark)
// ============================================================================

namespace {

/// A long transcript whose answers are "answer 0" … "answer N-1".
std::vector<tui::UiMessage> numbered_transcript(int turns, std::string_view prefix = "answer") {
    std::vector<tui::UiMessage> messages;
    for (int i = 0; i < turns; ++i) {
        messages.push_back(tui::make_user_message(std::format("question {}", i), ""));
        messages.push_back(tui::make_assistant_message(
            std::format("{} {}\nsecond line\nthird line", prefix, i), "", false));
    }
    return messages;
}

/// The first line of @p screen that holds text, trimmed.
std::string first_text_line(const std::string& screen) {
    std::size_t start = 0;
    while (start < screen.size()) {
        const auto end = screen.find('\n', start);
        const auto line = std::string_view(screen).substr(start, end == std::string::npos ? end : end - start);
        const auto first = line.find_first_not_of(" \r");
        if (first != std::string_view::npos) return std::string(line.substr(first));
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return {};
}

} // namespace

TEST_CASE("RevealMessage scrolls the card to the top of the screen",
          "[tui][history_component][reveal]") {
    std::atomic<size_t> tick{0};
    const auto messages = numbered_transcript(60);
    tui::HistoryComponent history([&] { return messages; }, tick, mock_options);
    static_cast<void>(render_history_viewport(history, 80, 12));
    REQUIRE(history.IsAutoScrollFollowing());

    history.RevealMessage(messages[21].id);  // "answer 10"
    const auto screen = without_scrollbar(render_history_viewport(history, 80, 12));

    CHECK_THAT(first_text_line(screen), Catch::Matchers::ContainsSubstring("answer 10"));
    CHECK_FALSE(history.IsAutoScrollFollowing());
    // It stays where it was put: the next frame does not move it.
    CHECK(without_scrollbar(render_history_viewport(history, 80, 12)) == screen);
}

TEST_CASE("RevealMessage waits for the transcript that holds the card",
          "[tui][history_component][reveal]") {
    std::atomic<size_t> tick{0};
    auto shown = numbered_transcript(60, "old");
    const auto resumed = numbered_transcript(30, "resumed");
    tui::HistoryComponent history([&] { return shown; }, tick, mock_options);
    static_cast<void>(render_history_viewport(history, 80, 12));

    // Asked before the resumed conversation replaces the shown one.
    history.RevealMessage(resumed[9].id);  // "resumed 4"
    static_cast<void>(render_history_viewport(history, 80, 12));
    shown = resumed;
    const auto screen = without_scrollbar(render_history_viewport(history, 80, 12));

    CHECK_THAT(first_text_line(screen), Catch::Matchers::ContainsSubstring("resumed 4"));
}

TEST_CASE("Scrolling replaces a card still waiting to be revealed",
          "[tui][history_component][reveal]") {
    std::atomic<size_t> tick{0};
    const auto messages = numbered_transcript(60);
    tui::HistoryComponent history([&] { return messages; }, tick, mock_options);
    static_cast<void>(render_history_viewport(history, 80, 12));

    history.RevealMessage("no-such-card");
    history.ResetToBottom();
    const auto screen = render_history_viewport(history, 80, 12);

    CHECK(history.IsAutoScrollFollowing());
    CHECK_THAT(screen, Catch::Matchers::ContainsSubstring("answer 59"));
}

namespace {
/// Restores the host-terminal width quirk so a case cannot leak it into the
/// rest of the suite.
struct WidthQuirkGuard {
    bool previous = tui::apple_terminal_widths();
    explicit WidthQuirkGuard(bool enabled) { tui::set_apple_terminal_widths(enabled); }
    ~WidthQuirkGuard() { tui::set_apple_terminal_widths(previous); }
};

/// How many cells macOS Terminal.app advances for one rendered cell: it treats
/// U+FE0F as zero-width and never widens the base (fish-shell#8276), i.e. the
/// width of the cell without its emoji presentation selectors.
int apple_terminal_advance(std::string_view cell) {
    return ftxui::string_width(tui::strip_emoji_presentation(cell));
}

/// Columns the terminal's cursor drifts left of the model on one row, summed
/// over every cell before the row's right border. Zero means the border lands
/// where the layout put it.
int row_border_drift(const ftxui::Screen& screen, int y) {
    int right = -1;
    for (int x = screen.dimx() - 1; x >= 0; --x) {
        if (screen.CellAt(x, y).character == "│") {
            right = x;
            break;
        }
    }
    if (right < 0) return 0;
    int drift = 0;
    for (int x = 0; x < right; ++x) {
        const std::string& cell = screen.CellAt(x, y).character;
        drift += ftxui::string_width(cell) - apple_terminal_advance(cell);
    }
    return drift;
}
} // namespace

TEST_CASE("Apple Terminal width quirk keeps box borders on one column",
          "[tui][history_component][terminal_width]") {
    // The indexing-log shape from the field report: VS16 emoji lines mixed with
    // bare-emoji and plain lines inside one bordered shell card.
    tui::UiMessage msg;
    msg.type = tui::MessageType::ShellCommand;
    msg.id = "shell-1";
    msg.text = "index Downloads";
    msg.secondary_text =
        "⏭️ Source not being watched: Downloads\n"
        "📊 Existing index contains 6 unique files\n"
        "🗑️ Removed 1428 outdated/stale chunks\n"
        "⚠️ Truncated extracted text to 1000000 chars\n"
        "plain line without any emoji";
    msg.pending = false;
    msg.stopped = false;
    const std::vector<tui::UiMessage> messages{msg};

    const auto render = [&] {
        auto panel = tui::render_history_panel(messages, 0, mock_options());
        auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(60),
                                            ftxui::Dimension::Fit(panel));
        ftxui::Render(screen, panel);
        return screen;
    };

    {
        // Without the quirk the model and the terminal disagree: every VS16
        // line pulls the right border one column left of the plain lines.
        WidthQuirkGuard guard(false);
        const auto screen = render();
        bool drifted = false;
        for (int y = 0; y < screen.dimy(); ++y) {
            if (row_border_drift(screen, y) > 0) drifted = true;
        }
        REQUIRE(drifted);
    }
    {
        WidthQuirkGuard guard(true);
        const auto screen = render();
        bool saw_trash_base = false;
        for (int y = 0; y < screen.dimy(); ++y) {
            INFO("row " << y);
            REQUIRE(row_border_drift(screen, y) == 0);
            for (int x = 0; x < screen.dimx(); ++x) {
                const std::string& cell = screen.CellAt(x, y).character;
                REQUIRE(cell.find("\xEF\xB8\x8F") == std::string::npos);
                if (cell == "\U0001F5D1") saw_trash_base = true;
            }
        }
        // Stripping the selector must keep the emoji itself, not delete it.
        REQUIRE(saw_trash_base);
    }
}
