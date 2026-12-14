#include "core/notes/NoteStore.hpp"
#include "core/notes/OpenItems.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <format>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace core::notes;

namespace {

class TempDir {
public:
    TempDir()
        : path_(fs::temp_directory_path()
                / std::format("filo-notes-{}-{}-{}", ::getpid(), std::random_device{}(),
                              counter_.fetch_add(1))) {
        fs::create_directories(path_);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }
    [[nodiscard]] const fs::path& path() const { return path_; }
    fs::path write(const fs::path& name, const std::string& content) const {
        const auto file = path_ / name;
        fs::create_directories(file.parent_path());
        std::ofstream(file, std::ios::binary) << content;
        return file;
    }

private:
    fs::path path_;
    static inline std::atomic<int> counter_{0};
};

std::string slurp(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

} // namespace

TEST_CASE("Notes: a new note is a Markdown file with front matter", "[notes]") {
    TempDir dir;
    const NoteStore store(dir.path() / ".filo" / "notes");
    CHECK(store.list().value().empty());  // no folder yet: an empty notebook

    const auto note = store.create({.title = "Grok adapter: \"quoted\"",
                                    .body = "Build it.\n\n- [ ] Write the client\n",
                                    .source = "typed",
                                    .tags = {"providers", "deep work"}});
    REQUIRE(note.has_value());
    CHECK(note->title == "Grok adapter: \"quoted\"");
    CHECK(note->id.ends_with("-grok-adapter-quoted"));
    CHECK(note->id.size() == 10 + 1 + std::string("grok-adapter-quoted").size());
    CHECK(note->status == NoteStatus::Open);
    CHECK(note->tags == std::vector<std::string>{"providers", "deep work"});
    CHECK(note->body == "Build it.\n\n- [ ] Write the client");
    CHECK(note->problem.empty());
    CHECK(note->created.size() == 20);

    const auto text = slurp(note->path);
    CHECK(text.starts_with("---\ntitle: \"Grok adapter: \\\"quoted\\\"\"\n"));
    CHECK(text.ends_with("---\n\nBuild it.\n\n- [ ] Write the client\n"));

    // The same title again takes the next free name.
    const auto again = store.create({.title = "Grok adapter: \"quoted\"", .body = "x"});
    REQUIRE(again.has_value());
    CHECK(again->id == note->id + "-2");
    CHECK(store.list().value().size() == 2);
}

TEST_CASE("Notes: a note without a title is named after its text", "[notes]") {
    TempDir dir;
    const NoteStore store(dir.path());
    const auto from_heading = store.create({.body = "\n# Perché la cache scade\n\ntesto"});
    REQUIRE(from_heading.has_value());
    CHECK(from_heading->title == "Perché la cache scade");
    CHECK(from_heading->id.ends_with("-perche-la-cache-scade"));

    const auto from_line = store.create({.body = "just one line of text"});
    REQUIRE(from_line.has_value());
    CHECK(from_line->title == "just one line of text");

    CHECK_FALSE(store.create({.body = "  \n "}).has_value());
    const auto symbols = store.create({.title = "?!"});
    REQUIRE(symbols.has_value());
    CHECK(symbols->id.ends_with("-note"));
}

TEST_CASE("Notes: hand-written files are notes too", "[notes]") {
    TempDir dir;
    dir.write("plain.md", "# Shopping for the demo\n\n- [ ] microphone\n");
    dir.write("ideas/deep.markdown", "Some idea\n");
    dir.write(".trash/gone.md", "# Gone\n");
    dir.write("ignored.txt", "not a note");
    dir.write("a/b/c/d/too-deep.md", "# Too deep\n");
    dir.write("broken.md", "---\ntitle: [unclosed\n---\nbody\n");
    dir.write("unclosed.md", "---\ntitle: x\nbody without a closing line\n");
    const NoteStore store(dir.path());

    const auto notes = store.list();
    REQUIRE(notes.has_value());
    std::vector<std::string> ids;
    for (const auto& note : *notes) ids.push_back(note.id);
    std::ranges::sort(ids);
    CHECK(ids == std::vector<std::string>{"broken", "ideas/deep", "plain", "unclosed"});

    const auto plain = store.read("plain");
    REQUIRE(plain.has_value());
    CHECK(plain->title == "Shopping for the demo");
    CHECK(plain->problem.empty());
    CHECK_FALSE(plain->updated.empty());

    CHECK_FALSE(store.read("broken")->problem.empty());
    CHECK_FALSE(store.read("unclosed")->problem.empty());
    CHECK(store.read("ideas/deep")->title == "Some idea");

    // Ids cannot leave the notebook.
    CHECK_FALSE(store.read("../plain").has_value());
    CHECK_FALSE(store.read("/etc/passwd").has_value());
    CHECK_FALSE(store.read(".trash/gone").has_value());
    CHECK_FALSE(store.read("missing").has_value());
}

TEST_CASE("Notes: changes rewrite only the fields Filo manages", "[notes]") {
    TempDir dir;
    const std::string original =
        "---\r\n"
        "title: Mine\r\n"
        "aliases:\r\n"
        "  - first\r\n"
        "  - second\r\n"
        "tags:\r\n"
        "- old\r\n"
        "- older\r\n"
        "cssclass: wide # a comment kept as is\r\n"
        "---\r\n"
        "\r\n"
        "Body with   odd   spacing\r\n";
    dir.write("mine.md", original);
    const NoteStore store(dir.path());

    const auto updated = store.update("mine", {.status = NoteStatus::Done,
                                               .queued = true,
                                               .fork = std::string("f1"),
                                               .tags = std::vector<std::string>{"new"}});
    REQUIRE(updated.has_value());
    CHECK(updated->status == NoteStatus::Done);
    CHECK(updated->queued);
    CHECK(updated->fork == "f1");
    CHECK(updated->tags == std::vector<std::string>{"new"});
    CHECK(updated->title == "Mine");

    const auto text = slurp(dir.path() / "mine.md");
    CHECK(text.find("aliases:\r\n  - first\r\n  - second\r\n") != std::string::npos);
    CHECK(text.find("cssclass: wide # a comment kept as is\r\n") != std::string::npos);
    CHECK(text.find("- old") == std::string::npos);
    CHECK(text.find("tags: [\"new\"]\r\n") != std::string::npos);
    CHECK(text.find("status: done\r\n") != std::string::npos);
    CHECK(text.ends_with("---\r\n\r\nBody with   odd   spacing\r\n"));

    // Clearing a mark removes its line.
    const auto cleared = store.update("mine", {.queued = false, .fork = ""});
    REQUIRE(cleared.has_value());
    CHECK(slurp(dir.path() / "mine.md").find("queued:") == std::string::npos);
    CHECK(slurp(dir.path() / "mine.md").find("fork:") == std::string::npos);

    // A note without front matter gains a block; its text stays below it.
    dir.write("bare.md", "# Bare\n\ntext\n");
    REQUIRE(store.update("bare", {.status = NoteStatus::Archived}).has_value());
    const auto bare = slurp(dir.path() / "bare.md");
    CHECK(bare.starts_with("---\nstatus: archived\nupdated: "));
    CHECK(bare.ends_with("---\n\n# Bare\n\ntext\n"));
    CHECK(store.read("bare")->title == "Bare");

    // A broken front matter is not rewritten.
    dir.write("broken.md", "---\ntitle: [unclosed\n---\nbody\n");
    CHECK_FALSE(store.update("broken", {.status = NoteStatus::Done}).has_value());
    CHECK(slurp(dir.path() / "broken.md") == "---\ntitle: [unclosed\n---\nbody\n");
}

TEST_CASE("Notes: an edit never overwrites a change made meanwhile", "[notes]") {
    TempDir dir;
    const NoteStore store(dir.path());
    const auto note = store.create({.title = "Plan", .body = "first"});
    REQUIRE(note.has_value());

    auto edited = std::string("---\ntitle: \"Plan\"\nupdated: 2000-01-01T00:00:00Z\n---\n\nsecond\n");
    const auto saved = store.replace_text(note->id, edited, note->content_hash);
    REQUIRE(saved.has_value());
    CHECK(saved->body == "second");
    CHECK(saved->updated != "2000-01-01T00:00:00Z");

    // The file changed after `saved` was read: the next edit is kept aside.
    REQUIRE(store.update(note->id, {.status = NoteStatus::Done}).has_value());
    const auto conflict = store.replace_text(note->id, "lost?", saved->content_hash);
    REQUIRE_FALSE(conflict.has_value());
    CHECK(conflict.error().find(".conflict-") != std::string::npos);
    CHECK(store.read(note->id)->status == NoteStatus::Done);
    bool kept = false;
    for (const auto& entry : fs::directory_iterator(dir.path())) {
        if (entry.path().filename().string().find(".conflict-") != std::string::npos) {
            kept = slurp(entry.path()) == "lost?";
        }
    }
    CHECK(kept);
}

TEST_CASE("Notes: checking off an item", "[notes]") {
    TempDir dir;
    const NoteStore store(dir.path());
    const auto note = store.create({.title = "Tasks", .body = "- [ ] Write the weekly report\n- [x] Done"});
    REQUIRE(note.has_value());
    // Line 10: the first line after the 9-line front matter and the blank line.
    const auto text = slurp(note->path);
    std::size_t line = 1;
    for (std::size_t i = 0; i < text.find("- [ ] Write"); ++i) line += text[i] == '\n';
    // Another task on that line (the note changed since it was read) is left alone.
    CHECK_FALSE(store.complete_item(note->id, line, "Write the monthly report").has_value());
    const auto done = store.complete_item(note->id, line, "Write the weekly report");
    REQUIRE(done.has_value());
    CHECK(slurp(note->path).find("- [x] Write the weekly report") != std::string::npos);
    CHECK_FALSE(store.complete_item(note->id, line).has_value());
    CHECK_FALSE(store.complete_item(note->id, 1).has_value());
}

TEST_CASE("Notes: removing moves a note to the notebook's trash", "[notes]") {
    TempDir dir;
    const NoteStore store(dir.path());
    const auto note = store.create({.title = "Old", .body = "x"});
    REQUIRE(note.has_value());
    REQUIRE(store.remove(note->id).has_value());
    CHECK(store.list().value().empty());
    CHECK(fs::exists(dir.path() / ".trash" / (note->id + ".md")));
}

TEST_CASE("Notes: importing a document", "[notes]") {
    TempDir dir;
    const NoteStore store(dir.path() / "notes");
    const auto source = dir.write("docs/Design notes.md",
                                  "---\ntitle: Design\ntags: [arch]\n---\n\n# Design\n\nThe cache.\n");
    const auto whole = store.import_document(source, ImportMode::Whole);
    REQUIRE(whole.has_value());
    CHECK(whole->title == "Design");
    CHECK(whole->source == "import");
    CHECK(whole->origin == fs::weakly_canonical(source).string());
    CHECK(whole->tags == std::vector<std::string>{"arch"});
    CHECK(whole->body == "# Design\n\nThe cache.");

    CHECK_FALSE(store.import_document(dir.write("x.pdf", "%PDF"), ImportMode::Whole).has_value());
    CHECK_FALSE(store.import_document(dir.path() / "nope.md", ImportMode::Whole).has_value());
    CHECK_FALSE(store.import_document(dir.path() / "docs", ImportMode::Whole).has_value());
}

TEST_CASE("Notes: importing open items links each to its line", "[notes]") {
    TempDir dir;
    const NoteStore store(dir.path() / "notes");
    dir.write("vault/a.md", "# Ideas\n- a weekly digest of finished tasks\n- [x] closed one\n");
    dir.write("vault/sub/b.txt", "- [ ] Explain the <!-- opener in the guide\n");
    dir.write("vault/.obsidian/c.md", "- [ ] hidden config folder item\n");
    dir.write("vault/none.md", "nothing to do\n");

    const auto items = store.import_document(dir.path() / "vault", ImportMode::OpenItems);
    REQUIRE(items.has_value());
    CHECK(items->title == "Open items from vault (2 in 2 files)");
    CHECK(items->body.find("## a.md") != std::string::npos);
    CHECK(items->body.find("*Ideas*") != std::string::npos);
    CHECK(items->body.find("- [ ] a weekly digest of finished tasks ([a.md:2](") != std::string::npos);
    // Plain text keeps `<!--` literal.
    CHECK(items->body.find("Explain the <!-- opener in the guide") != std::string::npos);
    CHECK(items->body.find("hidden config") == std::string::npos);
    CHECK(items->body.find("closed one") == std::string::npos);

    CHECK_FALSE(store.import_document(dir.path() / "vault" / "none.md", ImportMode::OpenItems).has_value());
}

TEST_CASE("Notes: front matter helpers", "[notes]") {
    CHECK(yaml_quote("a \"b\" \\ c\nd\x01") == "\"a \\\"b\\\" \\\\ c\\nd\\x01\"");
    CHECK(note_slug("Ça va? À l'école — très bien!") == "ca-va-a-l-ecole-tres-bien");
    CHECK(note_slug(std::string(100, 'a')).size() == 48);

    // A value spanning lines is replaced whole; a missing key is appended.
    const auto text = set_front_matter_fields(
        "---\ntitle: >\n  folded\n  title\nkeep: 1\n---\nbody",
        {{"title", "\"New\""}, {"status", "done"}});
    CHECK(text == "---\ntitle: \"New\"\nkeep: 1\nstatus: done\n---\nbody");

    const auto parsed = parse_note(text, "fallback");
    CHECK(parsed.title == "New");
    CHECK(parsed.status == NoteStatus::Done);
    CHECK(parsed.body == "body");
    CHECK(parse_note("", "fallback").title == "fallback");
    CHECK_FALSE(parse_note("---\nstatus: maybe\n---\n", "x").problem.empty());
}

#include "core/scm/WorktreeSupport.hpp"

TEST_CASE("Notes: a worktree gets the project configuration but not the notebook", "[notes]") {
    TempDir dir;
    dir.write("repo/.filo/settings.json", "{}");
    dir.write("repo/.filo/agents/a.md", "agent");
    dir.write("repo/.filo/notes/big.md", std::string(9 * 1024 * 1024, 'x'));
    fs::create_directories(dir.path() / "worktree");
    core::scm::worktree::copy_project_config(dir.path() / "repo", dir.path() / "worktree");
    // The notebook alone is over the configuration bound, yet the rest is copied.
    CHECK(fs::exists(dir.path() / "worktree/.filo/settings.json"));
    CHECK(fs::exists(dir.path() / "worktree/.filo/agents/a.md"));
    CHECK_FALSE(fs::exists(dir.path() / "worktree/.filo/notes"));
}

TEST_CASE("Notes: an open item of the body maps to its line in the file", "[notes]") {
    TempDir dir;
    const NoteStore store(dir.path());
    const auto note = store.create({.title = "Lines", .body = "\n\nIntro\n- [ ] Write the weekly report\n"});
    REQUIRE(note.has_value());
    const auto items = open_items(note->body);
    REQUIRE(items.size() == 1);
    const auto file_line = items[0].line + note->body_line - 1;
    REQUIRE(store.complete_item(note->id, file_line).has_value());
    CHECK(store.read(note->id)->body.find("- [x] Write the weekly report") != std::string::npos);

    const auto bare = parse_note("\n\n# Title\n- [ ] item that is long enough\n", "x");
    CHECK(bare.body_line == 3);
}

TEST_CASE("Notes: ids stay inside the notebook and name one file", "[notes]") {
    TempDir dir;
    const NoteStore store(dir.path() / "notes");
    dir.write("outside/secret.md", "# Secret\n");
    dir.write("notes/plan.md", "# Plan md\n");
    dir.write("notes/plan.markdown", "# Plan markdown\n");
    fs::create_directory_symlink(dir.path() / "outside", dir.path() / "notes" / "linked");
    CHECK_FALSE(store.read("linked/secret").has_value());

    const auto notes = store.list().value();
    REQUIRE(notes.size() == 1);
    CHECK(notes[0].title == "Plan md");

    // A note too large to read back is never written.
    CHECK_FALSE(store.create({.title = "Huge", .body = std::string(kMaxNoteBytes, 'x')}).has_value());
}

TEST_CASE("Notes: documents imported together, a folder as its open items", "[notes]") {
    TempDir dir;
    const NoteStore store(dir.path() / "notebook");
    std::filesystem::create_directories(dir.path() / "vault");
    std::ofstream(dir.path() / "spec.md") << "# Export\n\nAdd an export button.\n";
    std::ofstream(dir.path() / "vault" / "week.md") << "- [ ] Ship the export\n";
    const auto imported = import_documents(
        store, {dir.path() / "spec.md", dir.path() / "vault", dir.path() / "missing.md"}, ImportMode::Whole, true);
    REQUIRE(imported.notes.size() == 2);
    CHECK(imported.notes[0].title == "Export");
    CHECK(imported.notes[0].queued);
    CHECK(imported.notes[1].body.find("Ship the export") != std::string::npos);
    CHECK(imported.errors.size() == 1);
}
