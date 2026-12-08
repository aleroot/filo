#include <catch2/catch_test_macros.hpp>

#include "tui/MarkdownBlockCache.hpp"
#include "tui/Conversation.hpp"
#include "tui/MarkdownRenderer.hpp"

#include <ftxui/dom/elements.hpp>
#include <ftxui/dom/node.hpp>
#include <ftxui/dom/selection.hpp>
#include <ftxui/screen/screen.hpp>

#include <string>
#include <unordered_map>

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

TEST_CASE("Blocks with links are built every time so their hitboxes stay live",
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
    // The plain paragraph and both blank lines are cached; neither the linked
    // paragraph nor the last block is.
    CHECK(markdown_reuse::stats().blocks == 3);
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
