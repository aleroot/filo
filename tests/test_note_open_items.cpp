// Ported in large part from sleepytoken's own tests (src/sources/mod.rs and
// src/ideas.rs, MIT, © Erkam Yaman): the notebooks they describe are the ones
// the rules were written for. Where sleepytoken prefixes `(under "H") ` into the
// text, these tests check OpenItem::heading instead.

#include "core/notes/OpenItems.hpp"

#include <catch2/catch_test_macros.hpp>

#include <string>
#include <vector>

using core::notes::OpenItemKind;
using core::notes::idea_heading;
using core::notes::mark_item_done;
using core::notes::open_items;
using core::notes::starts_like_idea;

namespace {

std::vector<std::string> texts(std::string_view body, bool markdown_comments = true) {
    std::vector<std::string> out;
    for (auto& item : open_items(body, {.markdown_comments = markdown_comments})) {
        out.push_back(std::move(item.text));
    }
    return out;
}

using Texts = std::vector<std::string>;

} // namespace

TEST_CASE("Open items: unchecked boxes and marker lines", "[notes]") {
    const auto items = open_items(
        "# Plans\n- [ ] Write a Grok adapter for the task runner\n- [x] done thing that is long\n"
        "plain line we should do later in prose\nIdea: a menu bar app that shows tokens left\n"
        "```\n// TODO inside code is skipped\n```\n## Next steps\n- record the demo gif this week\n");
    REQUIRE(items.size() == 3);
    CHECK(items[0].text == "Write a Grok adapter for the task runner");
    CHECK(items[0].heading == "Plans");
    CHECK(items[0].line == 2);
    CHECK(items[0].kind == OpenItemKind::Checkbox);
    CHECK(items[1].text == "Idea: a menu bar app that shows tokens left");
    CHECK(items[1].kind == OpenItemKind::Marker);
    CHECK(items[2].text == "- record the demo gif this week");
    CHECK(items[2].heading == "Next steps");
    CHECK(items[2].kind == OpenItemKind::UnderHeading);
}

TEST_CASE("Open items: callouts and nested quotes", "[notes]") {
    const auto callout = open_items(
        "> [!todo] Later\n> - [ ] Add a weekly digest of finished tasks\n"
        "> Idea: a tiny menu bar token meter\n");
    REQUIRE(callout.size() == 2);
    CHECK(callout[0].text == "Add a weekly digest of finished tasks");
    CHECK(callout[0].line == 2);
    CHECK(callout[1].text == "Idea: a tiny menu bar token meter");

    CHECK(texts("> >- [ ] Add a weekly digest\n>> of finished tasks\n> > - [x] Ship it already\n"
                "> > Idea: a tiny menu bar token meter\n>> [!note] Later\n")
          == Texts{"Add a weekly digest of finished tasks", "Idea: a tiny menu bar token meter"});
}

TEST_CASE("Open items: every list marker, and closed boxes", "[notes]") {
    CHECK(texts("- [ ] Add a weekly digest of finished tasks\n+ [ ] Build a tiny menu bar token meter\n"
                "1. [ ] Write a changelog generator for my notes\n+ [x] Ship the release notes page\n"
                "2) [X] Record the demo video this week\n")
          == Texts{"Add a weekly digest of finished tasks", "Build a tiny menu bar token meter",
                   "Write a changelog generator for my notes"});

    // A cancelled box, as Obsidian writes it, is closed like a checked one.
    const auto items = open_items(
        "## Ideas\n- [ ] Add a weekly digest of finished tasks\n- [-] Port the whole app to Electron\n"
        "+ [-] Rewrite the notes parser in Go\n1. [-] Build a cloud sync service for notes\n");
    REQUIRE(items.size() == 1);
    CHECK(items[0].text == "Add a weekly digest of finished tasks");
    CHECK(items[0].heading == "Ideas");

    // A short box is not a task worth listing.
    CHECK(texts("- [ ] short\n").empty());
    // Ten digits are not a list marker; a date is not either.
    CHECK(texts("1234567890. [ ] Write the adapter today\n2026.12 was a year\n").empty());
}

TEST_CASE("Open items: comments hide their lines", "[notes]") {
    const auto items = open_items(
        "- [ ] Add a weekly digest of finished tasks\n%%\n- [ ] Port the whole app to Electron\n"
        "Idea: a cloud sync service\n%%\n<!--\n- [ ] Rewrite the notes parser in Go\n-->\n"
        "<!-- - [ ] An old task left in a one-line comment -->\n"
        "- [ ] Build a tiny menu bar token meter %% maybe as a widget %%\n"
        "- [ ] Record the demo video this week <!-- for the README\n- [ ] still in the comment -->\n"
        "```mermaid\n%% a mermaid comment, not an Obsidian one\n```\n"
        "Idea: a print layout for the report\n");
    REQUIRE(items.size() == 4);
    CHECK(items[0].text == "Add a weekly digest of finished tasks");
    CHECK(items[1].text == "Build a tiny menu bar token meter");
    CHECK(items[2].text == "Record the demo video this week");
    CHECK(items[3].text == "Idea: a print layout for the report");
    CHECK(items[3].line == 16);
}

TEST_CASE("Open items: comment marks in front matter, fences and plain text", "[notes]") {
    // A `<!--` in a YAML value does not hide the closing `---`.
    CHECK(texts("---\ntitle: \"HTML <!-- syntax\"\n---\n- [ ] Add export settings to the CLI\n")
          == Texts{"Add export settings to the CLI"});
    // A `%%` in a fence's info string does not outlive the fence.
    CHECK(texts("```mermaid %% label\ngraph TD\n```\nIdea: Add export settings\n")
          == Texts{"Idea: Add export settings"});
    // A comment left open does not run into the task as its continuation.
    CHECK(texts("- [ ] Write the specification <!-- hidden\nprivate continuation\n-->\n")
          == Texts{"Write the specification"});
    // Plain text has no comments.
    CHECK(texts("- [ ] Explain the <!-- opener in the guide\n- [ ] Add a 50%% discount banner\n",
                false)
          == Texts{"Explain the <!-- opener in the guide", "Add a 50%% discount banner"});
}

TEST_CASE("Open items: Logseq task markers are open and closed tasks", "[notes]") {
    const auto items = open_items(
        "- TODO Build a tool that renames screenshots by content\n"
        "- LATER Write a post about the task runner\n- NOW Record the demo video\n"
        "\t- DOING Port the parser to Rust\n- WAITING Hear back about the API access\n"
        "- DONE Ship the old landing page redesign\n- CANCELED Rewrite everything in Go\n"
        "- TODO: plain marker line stays an idea line\n"
        "- Todo list for the trip, written as prose\n- TODOS are not a marker here at all\n");
    Texts got;
    for (const auto& item : items) got.push_back(item.text);
    CHECK(got
          == Texts{"Build a tool that renames screenshots by content",
                   "Write a post about the task runner", "Record the demo video",
                   "Port the parser to Rust", "Hear back about the API access",
                   "- TODO: plain marker line stays an idea line"});
    CHECK(items[0].kind == OpenItemKind::LogseqTask);
    CHECK(items[5].kind == OpenItemKind::Marker);

    // Under an idea heading, a short task is listed as the line it was.
    const auto short_task = open_items("# TODO\n- TODO Fix bug\n");
    REQUIRE(short_task.size() == 1);
    CHECK(short_task[0].text == "- TODO Fix bug");
    CHECK(short_task[0].heading == "TODO");
}

TEST_CASE("Open items: tag lines keep the heading they sit under", "[notes]") {
    const auto items = open_items("## Ideas\n#work\n- a weekly digest of finished tasks by email\n");
    REQUIRE(items.size() == 1);
    CHECK(items[0].text == "- a weekly digest of finished tasks by email");
    CHECK(items[0].heading == "Ideas");

    // A tag right under an idea is not a heading, so it stays with that idea.
    const auto tagged =
        open_items("## Ideas\n- a browser extension that shows tokens left\n#project/sleepytoken\n");
    REQUIRE(tagged.size() == 1);
    CHECK(tagged[0].text.ends_with("tokens left #project/sleepytoken"));

    // Seven marks are not a heading, so the list keeps the heading before.
    CHECK(open_items("## Ideas\n####### seven marks\n- a weekly digest of finished tasks\n")
              .at(0)
              .heading
          == "Ideas");
}

TEST_CASE("Open items: setext headings and front matter", "[notes]") {
    for (const std::string underline : {"=====", "-----"}) {
        const auto items = open_items("Ideas\n" + underline
                                      + "\n\n- Add a weekly digest of finished tasks\n"
                                        "- Build a tiny menu bar token meter\n");
        REQUIRE(items.size() == 2);
        CHECK(items[0].heading == "Ideas");
        CHECK(items[0].text == "- Add a weekly digest of finished tasks");
        CHECK(items[1].line == 5);
    }

    const auto ruled = open_items("## Ideas\n\n---\n\n- Add a weekly digest of finished tasks\n");
    REQUIRE(ruled.size() == 1);
    CHECK(ruled[0].heading == "Ideas");

    CHECK(texts("---\ntags: plans\n---\n- Add a weekly digest of finished tasks\n").empty());
    // A `next:` key is front matter, not a `Next:` idea, and the closing `---` is skipped too.
    CHECK(texts("---\ndate: 2026-12-12\nprevious: \"[[2026-12-11]]\"\nnext: \"[[2026-12-13]]\"\n---\n"
                "Quiet day, mostly reviews.\n")
              .empty());
    CHECK(texts("---\ndate: 2026-12-12\nnext: \"[[2026-12-13]]\"\n---\n"
                "- [ ] Add a weekly digest of finished tasks\n")
          == Texts{"Add a weekly digest of finished tasks"});
    // Without a closing `---` the first line is a rule, not front matter.
    CHECK(texts("---\n- [ ] Add a weekly digest of finished tasks\n")
          == Texts{"Add a weekly digest of finished tasks"});
}

TEST_CASE("Open items: fenced examples are neither items nor continuations", "[notes]") {
    const char* cases[] = {
        "~~~~markdown\nIdea: example inside the tilde block\n```\nIdea: still in the tilde block\n~~~\n"
        "Idea: a short fence does not close the block\n~~~~ example\n"
        "Idea: a closing fence cannot have a language\n~~~~~",
        "````markdown\nIdea: example inside the backtick block\n```\nIdea: still in the backtick block\n````",
        "> ```markdown\n> - [ ] Example inside a quoted block\n> ```",
        "```markdown\n> ```\nIdea: still in the outer block\n```",
        "> ~~~\n> Idea: the fence ends with the quote",
    };
    for (const char* fence : cases) {
        INFO(fence);
        CHECK(texts(std::string("Idea: Add export settings\n") + fence + "\nIdea: Add a print layout")
              == Texts{"Idea: Add export settings", "Idea: Add a print layout"});
    }
}

TEST_CASE("Open items: inline backticks do not open a code fence", "[notes]") {
    CHECK(texts("```inline code here```\nIdea: Add a font picker\n") == Texts{"Idea: Add a font picker"});
}

TEST_CASE("Open items: continuation lines join the item", "[notes]") {
    const auto items = open_items(
        "- [ ] Write the weekly report\n  so the morning starts\n  with what was done\n  not this\n");
    REQUIRE(items.size() == 1);
    CHECK(items[0].text == "Write the weekly report so the morning starts with what was done");
}

TEST_CASE("Open items: idea lines and headings", "[notes]") {
    CHECK(starts_like_idea("Idea: a menu bar app"));
    CHECK(starts_like_idea("- **TODO:** add grok"));
    CHECK(starts_like_idea("+ TODO: add grok"));
    CHECK(starts_like_idea("1. Idea: a menu bar app"));
    CHECK(starts_like_idea("2) Idea: a menu bar app"));
    CHECK(starts_like_idea("Next steps - ship it"));
    CHECK(starts_like_idea("Follow-up: ask about the API"));
    CHECK(starts_like_idea("Open questions – who owns the cache"));
    CHECK_FALSE(starts_like_idea("Traces are examined later with the CLI:"));
    CHECK_FALSE(starts_like_idea("Ideally: not an idea word"));
    CHECK_FALSE(starts_like_idea("Todo list for the trip"));

    CHECK(idea_heading("Next steps"));
    CHECK_FALSE(idea_heading("Breaking Changes"));
    for (const char* heading : {"TODO", "TODOs", "To-do", "To-Do", "To-dos", "To do"}) {
        INFO(heading);
        CHECK(idea_heading(heading));
    }
    CHECK_FALSE(idea_heading("Todoist export"));
    CHECK(idea_heading("Project roadmap"));
}

TEST_CASE("Open items: Italian notes", "[notes]") {
    CHECK(starts_like_idea("Da fare: aggiornare la guida"));
    CHECK(starts_like_idea("- Prossimi passi: rilasciare la 2.0"));
    CHECK(starts_like_idea("Più avanti - provare il nuovo modello"));
    CHECK(idea_heading("Idee"));
    CHECK(idea_heading("Cose da fare"));
    CHECK_FALSE(idea_heading("Fare la spesa"));
    const auto items = open_items("## Prossimi passi\n- scrivere i test per le note\n");
    REQUIRE(items.size() == 1);
    CHECK(items[0].heading == "Prossimi passi");
}

TEST_CASE("Open items: long items are cut on a character boundary", "[notes]") {
    std::string body = "- [ ] ";
    for (int i = 0; i < 600; ++i) body += "è";
    const auto items = open_items(body);
    REQUIRE(items.size() == 1);
    // 499 two-byte characters and a three-byte ellipsis.
    CHECK(items[0].text.size() == 499 * 2 + 3);
    CHECK(items[0].text.ends_with("…"));

    std::string exact = "- [ ] ";
    for (int i = 0; i < 500; ++i) exact += 'a';
    CHECK(open_items(exact).at(0).text.size() == 500);
}

TEST_CASE("Open items: CRLF notes", "[notes]") {
    const auto items = open_items("# Plans\r\n- [ ] Write a Grok adapter for the task runner\r\n");
    REQUIRE(items.size() == 1);
    CHECK(items[0].text == "Write a Grok adapter for the task runner");
    CHECK(items[0].heading == "Plans");
}

TEST_CASE("Open items: marking one done changes only its mark", "[notes]") {
    const std::string body = "# Plans\r\n- [ ] Write the adapter\r\n> - TODO Port the parser\r\n- [x] Old\n";
    const auto box = mark_item_done(body, 2);
    REQUIRE(box.has_value());
    CHECK(*box == "# Plans\r\n- [x] Write the adapter\r\n> - TODO Port the parser\r\n- [x] Old\n");

    const auto task = mark_item_done(body, 3);
    REQUIRE(task.has_value());
    CHECK(*task == "# Plans\r\n- [ ] Write the adapter\r\n> - DONE Port the parser\r\n- [x] Old\n");

    CHECK_FALSE(mark_item_done(body, 1).has_value());  // a heading
    CHECK_FALSE(mark_item_done(body, 4).has_value());  // already done
    CHECK_FALSE(mark_item_done(body, 9).has_value());  // past the end
    CHECK_FALSE(mark_item_done(body, 0).has_value());
}
