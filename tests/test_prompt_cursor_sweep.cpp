// Every parser the prompt editor runs per frame takes the draft and the
// cursor. One of them threw std::out_of_range for a cursor just before a '/',
// and an exception during a frame aborts the whole TUI. These cases run each
// parser, and the completion it feeds, at every cursor position of hostile
// drafts, so a whole class of slicing bugs fails here instead of in a session.

#include <catch2/catch_test_macros.hpp>

#include "core/commands/CommandExecutor.hpp"
#include "core/commands/InlineCommands.hpp"
#include "core/context/ContextMentions.hpp"
#include "core/session/SessionReference.hpp"
#include "tui/PromptHighlights.hpp"

#include <cstddef>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {

using core::commands::InlineCommandCatalog;

InlineCommandCatalog make_catalog() {
    return InlineCommandCatalog({
        {
            .name = "/effort",
            .description = "Reasoning effort",
            .values = {{.value = "auto"}, {.value = "low"}, {.value = "high"}},
            .current_value = "auto",
        },
        {
            .name = "/yolo",
            .description = "Approve tool calls",
            .values = {{.value = "on"}, {.value = "off"}},
            .current_value = "off",
        },
    });
}

tui::PromptTokenSources make_sources(const InlineCommandCatalog& catalog) {
    return {
        .commands = &catalog,
        .classify_mention = [](const core::context::MentionToken& mention) {
            return mention.quoted ? core::context::MentionTarget::Missing
                                  : core::context::MentionTarget::File;
        },
        .conversation_title = [](const core::session::SessionReferenceToken&)
            -> std::optional<std::string> { return "A conversation"; },
        .ultrathink = true,
    };
}

template <typename Range>
void check_range(const Range& active, std::string_view draft) {
    CHECK(active.replace_begin <= active.replace_end);
    CHECK(active.replace_end <= draft.size());
}

// Runs every per-frame parser at @p cursor, then accepts whatever it offers.
void sweep(std::string_view draft, std::size_t cursor, const InlineCommandCatalog& catalog,
           const tui::PromptTokenSources& sources) {
    INFO("draft: \"" << draft << "\" cursor: " << cursor);
    REQUIRE_NOTHROW([&] {
        if (const auto inline_cmd =
                core::commands::find_active_inline_command(draft, cursor, catalog)) {
            check_range(*inline_cmd, draft);
            (void)core::commands::suggest_inline_commands(*inline_cmd, catalog, 8);
            (void)core::commands::apply_inline_completion(draft, *inline_cmd, "/effort");
        }
        if (const auto command = core::commands::find_active_command(draft, cursor)) {
            check_range(*command, draft);
            (void)core::commands::apply_command_completion(draft, *command, "/review");
        }
        if (const auto mention = core::context::find_active_mention(draft, cursor)) {
            check_range(*mention, draft);
            (void)core::context::apply_mention_completion(draft, *mention, "src/a b.cpp");
        }
        if (const auto reference = core::session::find_active_session_reference(draft, cursor)) {
            check_range(*reference, draft);
            (void)core::session::apply_session_reference_completion(draft, *reference, "a1b2c3d4");
        }
        for (const auto& token : tui::scan_prompt_tokens(draft, cursor, sources)) {
            CHECK(token.begin <= token.end);
            CHECK(token.end <= draft.size());
        }
        (void)core::commands::extract_inline_commands(draft, catalog);
        (void)core::context::scan_mentions(draft);
    }());
}

void sweep_every_cursor(std::string_view draft, const InlineCommandCatalog& catalog,
                        const tui::PromptTokenSources& sources) {
    // Past the end too: the editor's cursor is an int the parsers must clamp.
    for (std::size_t cursor = 0; cursor <= draft.size() + 2; ++cursor) {
        sweep(draft, cursor, catalog, sources);
    }
}

} // namespace

TEST_CASE("Prompt parsers survive every cursor position of tricky drafts",
          "[prompt-input][cursor-sweep]") {
    const auto catalog = make_catalog();
    const auto sources = make_sources(catalog);

    const std::vector<std::string> drafts = {
        "",
        "/",
        "//",
        " /",
        "/ ",
        "/ef",
        "/effort",
        "/effort ",
        "/effort high",
        "fix this /ef",
        "fix this /effort h and more",
        "fix /effort /yolo on",
        "a /",
        "a / b",
        "@",
        "@@",
        "@\"",
        "@\"src/a b.cpp\"",
        "@\"unterminated",
        "see @src/a.cpp, then",
        "#",
        "##",
        "# Heading",
        "see #a1b2c3d4.",
        "#-1",
        "!",
        "!ls /tmp",
        "`",
        "```\n/effort high\n```",
        "run `/ef` then /ef",
        "\t/effort\thigh\t",
        "line one\n/effort high\r\nline two",
        "ultrathink about /effort",
        "caf\xc3\xa9 /eff\xc3\xa9 @na\xc3\xafve #\xc3\xa9",
        "\xe2\x9c\x93/effort",
        "\xc3",  // a lone UTF-8 lead byte
    };
    for (const auto& draft : drafts) sweep_every_cursor(draft, catalog, sources);
}

TEST_CASE("Prompt parsers survive every cursor position of random drafts",
          "[prompt-input][cursor-sweep]") {
    const auto catalog = make_catalog();
    const auto sources = make_sources(catalog);

    // The bytes that steer these parsers, plus enough letters to complete a
    // name or a value. Fixed seed: a failure reproduces.
    constexpr std::string_view kAlphabet = "/@#!`\"' \t\nefortyhilgw.,\xc3\xa9";
    std::mt19937 rng(20261202);
    std::uniform_int_distribution<std::size_t> pick(0, kAlphabet.size() - 1);
    std::uniform_int_distribution<std::size_t> length(0, 12);

    for (int i = 0; i < 3000; ++i) {
        std::string draft(length(rng), ' ');
        for (auto& ch : draft) ch = kAlphabet[pick(rng)];
        sweep_every_cursor(draft, catalog, sources);
    }
}
