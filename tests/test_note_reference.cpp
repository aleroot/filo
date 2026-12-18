#include "core/context/ContextMentions.hpp"
#include "core/notes/NoteReference.hpp"
#include "core/notes/NoteStore.hpp"

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <filesystem>
#include <format>
#include <random>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace core::notes;

namespace {

class TempDir {
public:
    TempDir()
        : path_(fs::temp_directory_path()
                / std::format("filo-note-ref-{}-{}-{}", ::getpid(), std::random_device{}(),
                              counter_.fetch_add(1))) {
        fs::create_directories(path_);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }
    [[nodiscard]] const fs::path& path() const { return path_; }

private:
    static inline std::atomic<int> counter_{0};
    fs::path path_;
};

Note make_note(const NoteStore& store, std::string title, std::string body) {
    auto note = store.create({.title = std::move(title), .body = std::move(body)});
    REQUIRE(note.has_value());
    return *note;
}

} // namespace

TEST_CASE("Note references: a name that is not one word is quoted", "[notes][note-reference]") {
    CHECK(note_reference_text("2026-12-14-grok") == "$2026-12-14-grok");
    CHECK(note_reference_text("projects/grok") == "$projects/grok");
    CHECK(note_reference_text("My plan") == "$\"My plan\"");
    CHECK(note_reference_text("ends.") == "$\"ends.\"");
    CHECK(note_reference_text("say \"hi\"") == "$\"say \\\"hi\\\"\"");
}

TEST_CASE("Note references: the picker opens on `$query`, not on prose or code",
          "[notes][note-reference]") {
    const std::string draft = "see $gro";
    const auto active = find_active_note_reference(draft, draft.size());
    REQUIRE(active.has_value());
    CHECK(active->replace_begin == 4);
    CHECK(active->query == "gro");

    CHECK_FALSE(find_active_note_reference("costs $ 5", 9).has_value());
    CHECK_FALSE(find_active_note_reference("a$b", 3).has_value());
    CHECK_FALSE(find_active_note_reference("run `echo $HO`", 13).has_value());
    // `#` and `$` pickers do not open on each other's sigil.
    CHECK_FALSE(find_active_note_reference("#abc", 4).has_value());
}

TEST_CASE("Note references: accepting a row inserts the id and a space", "[notes][note-reference]") {
    const std::string draft = "compare $gro, then";
    const auto active = find_active_note_reference(draft, 12);
    REQUIRE(active.has_value());
    const auto plain = apply_note_reference_completion(draft, *active, "2026-12-14-grok");
    CHECK(plain.text == "compare $2026-12-14-grok, then");
    CHECK(plain.cursor == std::string("compare $2026-12-14-grok, ").size());

    const auto quoted = apply_note_reference_completion("$my", *find_active_note_reference("$my", 3), "My plan");
    CHECK(quoted.text == "$\"My plan\" ");

    CHECK(note_reference_accepts_on_enter("gro", "2026-12-14-grok"));
    CHECK_FALSE(note_reference_accepts_on_enter("2026-12-14-grok", "2026-12-14-grok"));
}

TEST_CASE("Note references: sent tokens are found outside code only", "[notes][note-reference]") {
    const std::string prompt = "use $plan, $\"My plan\" and `$HOME` but not a$b";
    const auto spans = scan_note_references(prompt);
    REQUIRE(spans.size() == 2);
    CHECK(spans[0].token.target == "plan");
    CHECK(spans[0].token.trailing_suffix == ",");
    CHECK(prompt.substr(spans[0].begin, spans[0].end - spans[0].begin) == "$plan");
    CHECK(spans[1].token.target == "My plan");
    CHECK(spans[1].token.quoted);
}

TEST_CASE("Note references: the catalogue searches titles, ids and tags", "[notes][note-reference]") {
    TempDir dir;
    const NoteStore store(dir.path() / "notes");
    const auto grok = make_note(store, "Grok stream errors", "retry after output");
    const auto plan = make_note(store, "Release plan", "ship it");
    REQUIRE(store.update(plan.id, {.tags = std::vector<std::string>{"ops"}}).has_value());
    const auto old = make_note(store, "Old grok idea", "gone");
    REQUIRE(store.update(old.id, {.status = NoteStatus::Archived}).has_value());

    const auto notes = store.list();
    REQUIRE(notes.has_value());
    const NoteReferenceCatalogue catalogue(*notes);

    const auto by_title = catalogue.search("grok", 10);
    REQUIRE(by_title.size() == 1);  // the archived one is left out
    CHECK(by_title.front().id == grok.id);
    CHECK(by_title.front().title == "Grok stream errors");

    const auto by_tag = catalogue.search("ops", 10);
    REQUIRE(by_tag.size() == 1);
    CHECK(by_tag.front().id == plan.id);

    CHECK(catalogue.search("", 10).size() == 2);
    CHECK(catalogue.search("5", 10).empty());
    CHECK(catalogue.search("1.50", 10).empty());
    CHECK(catalogue.search(grok.id + " and then", 10).empty());

    CHECK(catalogue.resolve({.target = grok.id})->title == "Grok stream errors");
    CHECK(catalogue.resolve({.target = "release PLAN", .quoted = true})->id == plan.id);
    CHECK_FALSE(catalogue.resolve({.target = "release PLAN"}).has_value());
    CHECK(catalogue.resolve({.target = old.id}).has_value());  // archived, still named
}

TEST_CASE("Note references: a sent `$id` inlines the note, anything else stays text",
          "[notes][note-reference][context]") {
    TempDir dir;
    const NoteStore store(dir.path() / "notes");
    const auto note = make_note(store, "Grok stream errors", "Retry after output.");

    const std::string prompt = std::format("fix $HOME and ${}. Again ${}; `${}`", note.id, note.id, note.id);
    const auto expanded = core::context::expand_prompt(prompt, dir.path(), {.note_store = &store});

    CHECK(expanded.display_text.starts_with("fix $HOME and \n[Context for note $" + note.id));
    CHECK(expanded.display_text.contains("Grok stream errors"));
    CHECK(expanded.display_text.contains("Retry after output."));
    CHECK(expanded.display_text.contains("[/Context].\n Again $" + note.id + " (note included above);"));
    CHECK(expanded.display_text.ends_with("`$" + note.id + "`"));
    REQUIRE(expanded.explicit_path_mentions.size() == 1);
    CHECK(expanded.explicit_path_mentions.front() == note.path);

    const auto quoted = core::context::expand_prompt("read $\"grok STREAM errors\"", dir.path(),
                                                     {.note_store = &store});
    CHECK(quoted.display_text.contains("Retry after output."));

    const auto without_store = core::context::expand_prompt(prompt, dir.path());
    CHECK(without_store.display_text == prompt);
}

TEST_CASE("Note references: a prompt inlines a bounded number of notes", "[notes][note-reference][context]") {
    TempDir dir;
    const NoteStore store(dir.path() / "notes");
    const auto first = make_note(store, "First", "one");
    const auto second = make_note(store, "Second", "two");

    const auto expanded = core::context::expand_prompt(std::format("${} ${}", first.id, second.id), dir.path(),
                                                       {.note_store = &store, .max_note_references = 1});
    CHECK(expanded.display_text.contains("one"));
    CHECK_FALSE(expanded.display_text.contains("two"));
    CHECK(expanded.display_text.contains("$" + second.id + " [Note limit reached; read "));
}

TEST_CASE("Note references: a quoted title matches whatever its spacing", "[notes][note-reference]") {
    TempDir dir;
    const NoteStore store(dir.path() / "notes");
    const auto note = make_note(store, "Project  plan", "spaced");
    const NoteReferenceCatalogue catalogue(*store.list());

    const NoteReferenceToken token{.target = "project plan", .quoted = true};
    CHECK(catalogue.resolve(token)->id == note.id);
    CHECK(resolve_note_reference(store, token)->id == note.id);
}
