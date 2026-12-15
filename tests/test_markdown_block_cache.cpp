#include <catch2/catch_test_macros.hpp>

#include "tui/MarkdownBlockCache.hpp"
#include "tui/Conversation.hpp"
#include "tui/MarkdownRenderer.hpp"
#include "tui/ElementLayout.hpp"

#include <ftxui/dom/elements.hpp>
#include <ftxui/dom/node.hpp>
#include <ftxui/dom/selection.hpp>
#include <ftxui/screen/screen.hpp>

#include <algorithm>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

using namespace tui;

namespace {

const std::string kDocument =
    "# Title\n\n"
    "A paragraph with **bold**, *italic*, `code` and enough words to wrap across a "
    "narrow terminal more than once when it is laid out.\n\n"
    "- first item\n- second **item**\n\n"
    "1. one\n2. two\n\n"
    "> quoted text that also wraps when the terminal is narrow enough\n\n"
    "```cpp\nint main() { return 0; }\n```\n\n"
    "| a | b |\n|---|---|\n| 1 | 2 |\n\n"
    "---\n\n"
    "Last paragraph.";

/// Draws @p element at @p width x @p height under outer decorators, so a
/// replayed block must layer over what its parents drew like the real one.
std::string draw(ftxui::Element element, int width, int height) {
    element = ftxui::vbox({std::move(element)})
        | ftxui::bgcolor(ftxui::Color::RGB(20, 30, 40))
        | ftxui::color(ftxui::Color::Blue)
        | ftxui::bold;
    auto screen = ftxui::Screen(width, height);
    ftxui::Render(screen, element);
    return screen.ToString();
}

ftxui::Element render_in_scope(std::string_view owner, std::string_view markdown) {
    const MarkdownReuseScope scope(owner);
    return render_markdown(markdown);
}

/// Answers shaped like the ones models stream: links (web and file) in most
/// paragraphs, long loose and tight lists, ordered and nested lists, items
/// with continuation paragraphs, code, tables and quotes.
const std::vector<std::string> kStreamDocuments = {
    "## Findings\n\n"
    "The loop is in [Agent.cpp](/src/core/agent/Agent.cpp:3589) and the "
    "renderer in [the docs](https://example.com/render) explains **why**.\n\n"
    "- first item with a [link](https://a.example) and `code`\n\n"
    "- second item that is long enough to wrap across a narrow terminal width "
    "more than once, see [Conversation.cpp](/src/tui/Conversation.cpp:3394)\n\n"
    "- third item\n  continued on a soft line with *emphasis*\n\n"
    "  an indented paragraph inside the third item\n\n"
    "- fourth item\n\n"
    "Closing paragraph with [one](https://one.example) and [two](https://two.example).",

    "1. one [a](https://a.example)\n2. two\n3. three with a long tail that wraps "
    "when the terminal is narrow enough to force it\n"
    "   - nested bullet [b](https://b.example)\n"
    "   - another nested bullet\n"
    "4. four\n5. five\n\n"
    "```cpp\nint main() {\n    return 0;\n}\n```\n\n"
    "| col | link |\n|---|---|\n| 1 | [x](https://x.example) |\n| 2 | y |\n\n"
    "> quoted [ref](https://q.example) that wraps across the terminal width\n\n"
    "- a\n- b\n- c [c](https://c.example)\n- d\n- e",

    "Intro with [first](https://f.example).\n\n"
    "Heading\n-------\n\n"
    "- tight [l1](https://l1.example)\n- tight [l2](https://l2.example)\n"
    "- tight [l3](https://l3.example)\n- tight [l4](https://l4.example)\n\n"
    "Text after the list, then a rule.\n\n---\n\n"
    "Final [last](https://last.example) words.",
};

struct Frame {
    std::string screen;
    std::map<std::string, std::string> hitboxes;
};

std::string describe(const ftxui::Box& box) {
    return std::to_string(box.x_min) + "," + std::to_string(box.x_max) + ","
         + std::to_string(box.y_min) + "," + std::to_string(box.y_max);
}

/// Lays @p element out at its full height, as the transcript lays out a card,
/// with its top @p scrolled rows above an 18-row screen, and draws it there:
/// the rows and links above and below the screen are clipped.
std::string draw_clipped(ftxui::Element element, int width, int scrolled) {
    element = ftxui::vbox({std::move(element)})
        | ftxui::bgcolor(ftxui::Color::RGB(20, 30, 40))
        | ftxui::color(ftxui::Color::Blue);
    static_cast<void>(layout_element(element, width, 0, -scrolled));
    auto screen = ftxui::Screen(width, 18);
    element->Render(screen);
    return screen.ToString();
}

/// One frame of @p markdown with its links recorded, rendered inside a reuse
/// scope for @p owner, or from scratch when @p owner is empty.
Frame render_frame(std::string_view owner,
                   std::string_view markdown,
                   int width,
                   std::optional<std::size_t> selected = std::nullopt,
                   int scrolled = 4) {
    std::unordered_map<std::string, ftxui::Box> hitboxes;
    const MarkdownRenderOptions options{
        .links = {.hitboxes = &hitboxes, .scope = "scope", .selected = selected}};
    ftxui::Element element;
    if (owner.empty()) {
        element = render_markdown(markdown, options);
    } else {
        const MarkdownReuseScope scope(owner);
        element = render_markdown(markdown, options);
    }
    Frame frame{.screen = draw_clipped(std::move(element), width, scrolled), .hitboxes = {}};
    for (const auto& [key, box] : hitboxes) frame.hitboxes[key] = describe(box);
    return frame;
}

} // namespace

TEST_CASE("A replayed markdown block draws exactly what building it draws",
          "[markdown][block_cache]") {
    markdown_reuse::clear();
    for (const int width : {80, 33, 120}) {
        const auto expected = draw(render_markdown(kDocument), width, 40);
        // First render caches, the second replays every block.
        CHECK(draw(render_in_scope("card", kDocument), width, 40) == expected);
        const auto hits = markdown_reuse::stats().hits;
        CHECK(draw(render_in_scope("card", kDocument), width, 40) == expected);
        CHECK(markdown_reuse::stats().hits > hits);
    }
    markdown_reuse::clear();
}

TEST_CASE("Streaming rebuilds only the block that grew", "[markdown][block_cache]") {
    markdown_reuse::clear();
    std::string text = "First paragraph.\n\nSecond paragraph.\n\nThe tail";
    static_cast<void>(draw(render_in_scope("live", text), 60, 20));
    const auto before = markdown_reuse::stats();

    text += " keeps growing";
    const auto drawn = draw(render_in_scope("live", text), 60, 20);
    const auto after = markdown_reuse::stats();
    // Two paragraphs and the blank lines between them replay; the tail, the
    // block still growing, is never cached.
    CHECK(after.hits - before.hits == 4);
    CHECK(after.blocks == before.blocks);
    CHECK(drawn == draw(render_markdown(text), 60, 20));
    markdown_reuse::clear();
}

TEST_CASE("Markdown outside a reuse scope, or nested in a block, is never cached",
          "[markdown][block_cache]") {
    markdown_reuse::clear();
    static_cast<void>(draw(render_markdown(kDocument), 80, 40));
    CHECK(markdown_reuse::stats().blocks == 0);

    const MarkdownReuseScope scope("owner");
    {
        const markdown_reuse::BlockBuild building;
        static_cast<void>(draw(render_markdown(kDocument), 80, 40));
    }
    CHECK(markdown_reuse::stats().blocks == 0);
    markdown_reuse::clear();
}

TEST_CASE("Streamed markdown replays exactly what a fresh build draws and links",
          "[markdown][block_cache][streaming]") {
    markdown_reuse::clear();
    for (const auto& document : kStreamDocuments) {
        for (const int width : {80, 37}) {
            // Odd steps cut the text everywhere: mid-word, mid-link, between
            // a list item and the blank line that makes the list loose.
            for (std::size_t end = 1;; end = std::min(end + 7, document.size())) {
                const auto prefix = std::string_view(document).substr(0, end);
                INFO("width " << width << " prefix:\n" << prefix);
                const auto expected = render_frame("", prefix, width);
                // The first frame caches; the second replays.
                for (int pass = 0; pass < 2; ++pass) {
                    const auto actual = render_frame("live", prefix, width);
                    CHECK(actual.screen == expected.screen);
                    CHECK(actual.hitboxes == expected.hitboxes);
                }
                if (end == document.size()) break;
            }
            // A link selected from the keyboard is drawn wherever it is.
            for (const std::size_t selected : {0U, 2U, 5U}) {
                INFO("width " << width << " selected " << selected);
                const auto expected = render_frame("", document, width, selected);
                const auto actual = render_frame("live", document, width, selected);
                CHECK(actual.screen == expected.screen);
                CHECK(actual.hitboxes == expected.hitboxes);
            }
            markdown_reuse::forget("live");
        }
    }
    markdown_reuse::clear();
}

TEST_CASE("Blocks with links are replayed and still report where their links are",
          "[markdown][block_cache]") {
    markdown_reuse::clear();
    const std::string text =
        "Plain block.\n\nSee [the docs](https://example.com) now.\n\nTail.";
    for (int round = 0; round < 2; ++round) {
        std::unordered_map<std::string, ftxui::Box> hitboxes;
        ftxui::Element element;
        {
            const MarkdownReuseScope scope("linked");
            element = render_markdown(text, MarkdownRenderOptions{
                .links = {.hitboxes = &hitboxes, .scope = "s"}});
        }
        static_cast<void>(draw(std::move(element), 60, 10));
        // Every piece of the link (label, URL) reported where it was drawn.
        REQUIRE_FALSE(hitboxes.empty());
        for (const auto& [key, box] : hitboxes) {
            CHECK(parse_markdown_link_key(key).has_value());
            CHECK_FALSE(box.IsEmpty());
        }
    }
    // Everything but the last block is cached, the linked paragraph too.
    CHECK(markdown_reuse::stats().blocks == 4);
    markdown_reuse::clear();
}

TEST_CASE("A list still growing rebuilds only its last item", "[markdown][block_cache][streaming]") {
    markdown_reuse::clear();
    std::string text = "Intro.\n\n";
    for (int i = 0; i < 20; ++i) {
        text += "- item " + std::to_string(i) + " with a [link](https://example.com/"
              + std::to_string(i) + ")\n\n";
    }
    text += "- the last item";
    static_cast<void>(render_frame("list", text, 60));
    const auto before = markdown_reuse::stats();

    text += " grows";
    const auto frame = render_frame("list", text, 60);
    const auto after = markdown_reuse::stats();
    // The intro and its blank line, then the twenty finished items (each with
    // the blank line after it) replay; only the item still growing is built.
    CHECK(after.hits - before.hits == 22);
    CHECK(after.blocks == before.blocks);
    CHECK(frame.screen == render_frame("", text, 60).screen);
    CHECK(frame.hitboxes == render_frame("", text, 60).hitboxes);
    markdown_reuse::clear();
}

TEST_CASE("Selecting a replayed block copies the same text", "[markdown][block_cache][selection]") {
    markdown_reuse::clear();
    auto selected = [](ftxui::Element element) {
        ftxui::Selection selection(2, 0, 30, 6);
        auto screen = ftxui::Screen(50, 20);
        ftxui::Render(screen, element.get(), selection);
        return selection.GetParts();
    };
    const auto expected = selected(render_markdown(kDocument));
    static_cast<void>(selected(render_in_scope("sel", kDocument)));
    CHECK(selected(render_in_scope("sel", kDocument)) == expected);
    CHECK_FALSE(expected.empty());
    markdown_reuse::clear();
}

TEST_CASE("Only a streaming card keeps blocks, and only until it settles",
          "[markdown][block_cache][memory]") {
    markdown_reuse::clear();
    auto message = make_assistant_message(kDocument, "", /*pending=*/true);

    static_cast<void>(draw(render_history_message(message, 0, ConversationRenderOptions{}), 80, 60));
    const auto streaming = markdown_reuse::stats().blocks;
    CHECK(streaming > 0);

    // The stream ended: the transcript keeps the card's own raster now.
    message.pending = false;
    message.finalized = true;
    static_cast<void>(draw(render_history_message(message, 0, ConversationRenderOptions{}), 80, 60));
    CHECK(markdown_reuse::stats().blocks == 0);
    CHECK(markdown_reuse::stats().cells == 0);

    // A settled card never fills the cache.
    static_cast<void>(draw(render_history_message(message, 0, ConversationRenderOptions{}), 80, 60));
    CHECK(markdown_reuse::stats().blocks == 0);
    markdown_reuse::clear();
}

TEST_CASE("Forgetting one owner keeps the blocks of another", "[markdown][block_cache][memory]") {
    markdown_reuse::clear();
    static_cast<void>(draw(render_in_scope("first", kDocument), 80, 40));
    const auto first_only = markdown_reuse::stats().blocks;
    static_cast<void>(draw(render_in_scope("second", kDocument), 80, 40));
    REQUIRE(markdown_reuse::stats().blocks == 2 * first_only);

    markdown_reuse::forget("first");
    CHECK(markdown_reuse::stats().blocks == first_only);
    const auto hits = markdown_reuse::stats().hits;
    static_cast<void>(draw(render_in_scope("second", kDocument), 80, 40));
    CHECK(markdown_reuse::stats().hits - hits == first_only);
    markdown_reuse::clear();
}

TEST_CASE("An answer longer than the cache budget caches what fits and never thrashes",
          "[markdown][block_cache][memory]") {
    markdown_reuse::clear();
    std::string text;
    for (int i = 0; i < 700; ++i) {
        text += "Paragraph " + std::to_string(i) + " with a few words in it.\n\n";
    }
    text += "Tail.";
    const int width = 200;

    // The first frames admit blocks on an estimate and trim to the budget.
    static_cast<void>(draw(render_in_scope("long", text), width, 20));
    static_cast<void>(draw(render_in_scope("long", text), width, 20));
    const auto settled = markdown_reuse::stats();
    CHECK(settled.blocks > 0);
    CHECK(settled.cells <= settled.cell_budget);

    for (int round = 0; round < 3; ++round) {
        const auto before = markdown_reuse::stats();
        static_cast<void>(draw(render_in_scope("long", text), width, 20));
        const auto after = markdown_reuse::stats();
        // The same blocks hit every frame: nothing evicts the blocks the card
        // is about to use, so the lookups do not miss in a cycle.
        CHECK(after.hits - before.hits == settled.blocks);
        CHECK(after.blocks == settled.blocks);
        CHECK(after.cells <= settled.cell_budget);
    }

    // Another owner's build may evict the stale blocks to make room.
    static_cast<void>(draw(render_in_scope("other", kDocument), 80, 40));
    CHECK(markdown_reuse::stats().cells <= settled.cell_budget);
    markdown_reuse::clear();
}
