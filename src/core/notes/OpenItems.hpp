#pragma once

// Open items: the unfinished things a Markdown note asks for.
//
// Ported from sleepytoken (github.com/erkamyaman/sleepytoken, MIT,
// © Erkam Yaman): `ideas_in_lines` in src/sources/mod.rs and the idea
// patterns in src/ideas.rs. Its rules were shaped by real Obsidian, Logseq and
// plain-Markdown notebooks (front matter, quoted callouts, fences, comments,
// cancelled boxes), and its tests come along with them
// (tests/test_note_open_items.cpp). What differs here:
//   - the heading an item sits under is kept apart (OpenItem::heading)
//     instead of being prefixed into the text as `(under "H") `;
//   - each item says what made it an item (OpenItemKind) instead of carrying
//     a ranking weight: Filo shows items to the person who wrote them, it does
//     not rank them for an unattended picker;
//   - the idea words are English and Italian instead of English and Turkish;
//   - the patterns are matched by hand, without std::regex.

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::notes {

enum class OpenItemKind {
    /// `- [ ] text`: an unchecked task box.
    Checkbox,
    /// `- TODO text` (also DOING, LATER, NOW, WAITING): a Logseq task.
    LogseqTask,
    /// A line that starts like an idea: `Idea: …`, `TODO: …`, `Next: …`.
    Marker,
    /// A plain list item under a heading such as *Ideas* or *Next steps*.
    UnderHeading,
};

/// Longest item text kept, in characters: an item is a pointer into a note,
/// not a copy of it.
inline constexpr std::size_t kMaxOpenItemChars = 500;

struct OpenItem {
    /// Without the list marker or the task box. Up to two continuation lines
    /// are joined in, whitespace collapsed, cut to kMaxOpenItemChars with `…`.
    std::string text;
    /// The heading it sits under (outside quotes), or empty.
    std::string heading;
    /// One-based line of the item in the text it came from.
    std::size_t line = 0;
    OpenItemKind kind = OpenItemKind::Checkbox;
};

struct OpenItemOptions {
    /// Markdown hides `%% … %%` (Obsidian) and `<!-- … -->` comments. Plain
    /// text has none, so there they are literal characters.
    bool markdown_comments = true;
    /// A task box shorter than this is noise in a notebook (`- [ ] ok`).
    /// A work list read item by item wants every box, short ones included.
    std::size_t min_task_chars = 8;
};

/// The lines of @p text as Rust's str::lines sees them: split at `\n`, a
/// trailing `\r` dropped, no empty line after a final `\n`. Line N of an
/// OpenItem is element N - 1.
[[nodiscard]] std::vector<std::string_view> split_lines(std::string_view text);

/// The open items of @p text, in order.
[[nodiscard]] std::vector<OpenItem> open_items(std::string_view text,
                                               OpenItemOptions options = {});

/// True when @p line starts like an idea: an optional list marker, an idea
/// word (`Idea`, `TODO`, `Next steps`, `Da fare`, …) and then `:`, `-` or `–`.
[[nodiscard]] bool starts_like_idea(std::string_view line);

/// True when @p heading names a list of things to do (*Ideas*, *To-do*,
/// *Roadmap*, *Prossimi passi*, …), so its plain list items are open items.
[[nodiscard]] bool idea_heading(std::string_view heading);

/// @p text with the task at one-based @p line marked done: `[ ]` becomes
/// `[x]`, a Logseq marker becomes `DONE`. Every other byte is kept, line
/// endings included. nullopt when that line holds no open task box or Logseq
/// task (the note changed since its items were read).
[[nodiscard]] std::optional<std::string> mark_item_done(std::string_view text,
                                                        std::size_t line);

} // namespace core::notes
