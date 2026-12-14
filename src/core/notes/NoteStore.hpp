#pragma once

// NoteStore — the project's notebook: Markdown files in <project>/.filo/notes.
//
// Notes are the user's own documents, so they are plain files rather than
// records in a store: an editor, a pager, git, a sync service, Obsidian and
// Filo's own read/grep tools all see the same thing. A note may carry a YAML
// front matter block with the fields below; a Markdown file dropped into the
// folder by hand, without one, is a note too.
//
//   ---
//   title: "Grok adapter"
//   created: 2026-12-14T04:30:00Z
//   updated: 2026-12-14T04:30:00Z
//   status: open                       # open | done | archived
//   source: answer                     # typed | answer | import
//   origin: "session 1b6f6da4"         # where it came from
//   asked: "How would we add Grok?"    # the prompt an answer replied to
//   tags: ["providers"]
//   queued: true                       # waiting for work mode
//   fork: "a1b2c3d4"                   # the fork work mode started for it
//   picked: "Unfinished, small"        # why work mode picked it on its own
//   work: whole                        # or items: overrides the list mode
//   ---
//
// A list note worked item by item records each item's fork on the item's
// own line, in a comment Markdown hides: `- [ ] Add Grok <!-- filo:fork=a1b2 -->`.
//
// Filo rewrites only the fields it manages, line by line: anything else in
// the front matter, and the body, stay byte for byte as the user wrote them.
//
// The notebook belongs to the repository, not to a checkout: a linked
// worktree (a fork's) reads and writes the main checkout's
// notebook (see for_workspace).

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::notes {

/// Where a project keeps its notes, relative to its root.
inline constexpr std::string_view kNotebookDirectory = ".filo/notes";
/// The largest note read: the same bound as the document pane.
inline constexpr std::size_t kMaxNoteBytes = 2 * 1024 * 1024;
/// Notes listed at most; the newest win.
inline constexpr std::size_t kMaxListedNotes = 5000;
/// How deep folders inside the notebook are searched for notes.
inline constexpr int kMaxNotebookDepth = 4;

enum class NoteStatus { Open, Done, Archived };

[[nodiscard]] std::string_view to_string(NoteStatus status) noexcept;
[[nodiscard]] std::optional<NoteStatus> parse_note_status(std::string_view text) noexcept;

struct Note {
    /// Absolute.
    std::filesystem::path path;
    /// The path inside the notebook without its extension: `2026-12-14-grok`
    /// or `projects/grok`.
    std::string id;
    std::string title;
    /// ISO 8601 UTC. Read from the file's time when the note does not say.
    std::string created;
    std::string updated;
    NoteStatus status = NoteStatus::Open;
    std::string source;
    std::string origin;
    std::string asked;
    std::vector<std::string> tags;
    /// Waiting for work mode to start it as a fork.
    bool queued = false;
    /// The fork work mode started for it; empty before.
    std::string fork;
    /// Why work mode picked the note on its own; empty when the user queued it.
    std::string picked;
    /// How work mode works the note, when the note says (`work: whole` or
    /// `work: items`); empty: as its shape and the list mode setting say.
    std::string work;
    /// The text after the front matter (all of it when there is none),
    /// without the blank lines around it.
    std::string body;
    /// One-based line of the file the body starts on: an open item found in
    /// the body at line N is on line N + body_line - 1 of the file.
    std::size_t body_line = 1;
    /// Why the note could not be read as written (a front matter error, too
    /// large): it is still listed, so it can be opened and fixed.
    std::string problem;
    /// Of the bytes read, so a later write can tell the file changed since.
    std::uint64_t content_hash = 0;
};

struct NoteDraft {
    std::string title;
    std::string body;
    std::string source = "typed";
    std::string origin = {};
    std::string asked = {};
    std::vector<std::string> tags = {};
    bool queued = false;
};

/// The managed fields one change sets; unset ones stay as they are.
struct NoteChange {
    std::optional<NoteStatus> status = std::nullopt;
    std::optional<bool> queued = std::nullopt;
    /// Empty removes the field.
    std::optional<std::string> fork = std::nullopt;
    std::optional<std::string> title = std::nullopt;
    std::optional<std::vector<std::string>> tags = std::nullopt;
    /// Empty removes the field.
    std::optional<std::string> picked = std::nullopt;
};

enum class ImportMode {
    /// One note holding the document.
    Whole,
    /// One note listing the document's open items, each linked to its line.
    /// A folder is read whole (Markdown and text files in it).
    OpenItems,
};

class NoteStore {
public:
    /// A notebook in @p directory, created on the first write.
    explicit NoteStore(std::filesystem::path directory);

    /// The notebook of the project @p workspace_primary belongs to: the main
    /// checkout's `.filo/notes` even from inside a linked worktree.
    [[nodiscard]] static NoteStore for_workspace(const std::filesystem::path& workspace_primary);

    [[nodiscard]] const std::filesystem::path& directory() const noexcept { return directory_; }

    /// Every note, most recently updated first. A missing folder is an empty
    /// notebook.
    [[nodiscard]] std::expected<std::vector<Note>, std::string> list() const;
    [[nodiscard]] std::expected<Note, std::string> read(std::string_view id) const;

    /// A new note named after the local date and its title.
    [[nodiscard]] std::expected<Note, std::string> create(const NoteDraft& draft) const;
    [[nodiscard]] std::expected<Note, std::string> update(std::string_view id,
                                                          const NoteChange& change) const;
    /// Replaces the whole file with @p text (an edit made in an editor). When
    /// the file changed since @p read_hash was read, nothing is overwritten:
    /// @p text is saved beside it as `<id>.conflict-<time>.md` and the error
    /// names that file.
    [[nodiscard]] std::expected<Note, std::string> replace_text(std::string_view id,
                                                                std::string_view text,
                                                                std::uint64_t read_hash) const;
    /// Marks the open item at one-based @p line done (`[ ]` → `[x]`). Fails
    /// when that line no longer holds an open item, or (when @p item_text is
    /// given) holds another one: the note changed since it was read.
    [[nodiscard]] std::expected<Note, std::string> complete_item(std::string_view id, std::size_t line,
                                                                 std::string_view item_text = {}) const;
    /// Records on the open item at one-based file @p line that fork
    /// @p fork_id works on it (see item_fork_marker). Fails when that line no
    /// longer holds an open item reading @p item_text.
    [[nodiscard]] std::expected<Note, std::string> mark_item(std::string_view id, std::size_t line,
                                                             std::string_view item_text,
                                                             std::string_view fork_id) const;
    /// Checks off the item fork @p fork_id worked on, wherever it moved.
    [[nodiscard]] std::expected<Note, std::string> complete_marked_item(std::string_view id,
                                                                        std::string_view fork_id) const;
    /// Moves the note to the system trash folder of the notebook
    /// (`.filo/notes/.trash`), from where it can be put back by hand.
    [[nodiscard]] std::expected<void, std::string> remove(std::string_view id) const;

    /// A note made from a document (Markdown or text) or, for open items, a
    /// folder of them.
    [[nodiscard]] std::expected<Note, std::string> import_document(
        const std::filesystem::path& source, ImportMode mode) const;

    /// The whole file as it would be written for @p draft (front matter and
    /// body). Exposed for tests and for editing a note before it exists.
    [[nodiscard]] static std::string render(const NoteDraft& draft,
                                            std::string_view created_at);

private:
    [[nodiscard]] std::expected<std::filesystem::path, std::string> path_of(
        std::string_view id) const;
    [[nodiscard]] std::expected<Note, std::string> load(const std::filesystem::path& path) const;
    [[nodiscard]] std::expected<Note, std::string> write_existing(
        const Note& current, std::string_view text) const;

    std::filesystem::path directory_;
};

/// What a set of documents became: the notes made, and why the others were not.
struct Imported {
    std::vector<Note> notes;
    std::vector<std::string> errors;
};

/// Imports each of @p paths (files dropped or named together): a file as
/// @p file_mode says, a folder as one note of its open items. With @p queue
/// the notes are queued for work mode too.
[[nodiscard]] Imported import_documents(const NoteStore& store, const std::vector<std::filesystem::path>& paths,
                                        ImportMode file_mode, bool queue);

/// Parses a note's text as the store does. @p fallback_title names a note
/// that has neither a title field nor a heading.
[[nodiscard]] Note parse_note(std::string_view text, std::string_view fallback_title);

/// @p text with the managed front matter fields in @p fields set (or, for a
/// nullopt value, removed); a block is added when the text has none. Values
/// are already rendered YAML. Every other byte is kept.
[[nodiscard]] std::string set_front_matter_fields(
    std::string_view text,
    const std::vector<std::pair<std::string, std::optional<std::string>>>& fields);

/// The fork a list item's line names (`<!-- filo:fork=ID -->`), if any.
[[nodiscard]] std::optional<std::string> item_fork_marker(std::string_view line);

/// @p line with its fork marker set to @p fork_id (empty: removed).
[[nodiscard]] std::string with_item_fork_marker(std::string_view line, std::string_view fork_id);

/// A YAML double-quoted scalar holding @p value.
[[nodiscard]] std::string yaml_quote(std::string_view value);

/// A file name part for @p title: lower case ASCII letters and digits joined
/// by `-`, common accented letters folded (`perché` → `perche`).
[[nodiscard]] std::string note_slug(std::string_view title);

/// The current UTC time as `YYYY-MM-DDTHH:MM:SSZ`.
[[nodiscard]] std::string now_iso8601();

} // namespace core::notes
