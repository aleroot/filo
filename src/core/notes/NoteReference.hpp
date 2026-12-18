#pragma once

#include "NoteStore.hpp"
#include "../context/PromptReference.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

// ---------------------------------------------------------------------------
// Note references: the `$` syntax in a prompt.
//
// `@` names files, `#` conversations and `$` the project's notes. Typing `$`
// opens a picker that matches note titles, ids and tags; accepting a row
// inserts `$<id>` (`$"<id>"` when the id is not one word). On submit the token
// is replaced by the note's text.
//
// `$` is common in prose and code (`$5`, `$HOME`, `$PATH`), so a sent token
// only becomes a reference when it is exactly an existing note's id, or a
// quoted `$"id or title"`. Anything else is left untouched, and nothing is
// recognised inside fenced blocks or inline code.
// ---------------------------------------------------------------------------

namespace core::notes {

inline constexpr char kNoteReferenceSigil = '$';

using ActiveNoteReference = core::context::ActivePromptReference;
using NoteReferenceToken = core::context::PromptReferenceToken;
using NoteReferenceSpan = core::context::PromptReferenceSpan;

// ---- While typing: the picker ---------------------------------------------

[[nodiscard]] std::optional<ActiveNoteReference> find_active_note_reference(std::string_view input,
                                                                            std::size_t cursor);

/// `$<id>`, or `$"<id>"` when the id would not read back as one word.
[[nodiscard]] std::string note_reference_text(std::string_view id);

/// Replaces the active `$query` with note_reference_text(@p id) and a space,
/// and puts the cursor after the space.
[[nodiscard]] core::context::PromptReferenceCompletion apply_note_reference_completion(
    std::string_view input,
    const ActiveNoteReference& active,
    std::string_view id);

/// Whether Enter accepts the picker row for @p query (Tab always does): not
/// once the selected id is typed out, so Enter then sends.
[[nodiscard]] bool note_reference_accepts_on_enter(std::string_view query,
                                                   std::string_view selected_id) noexcept;

/// One `$` picker row.
struct NoteReferenceSuggestion {
    std::string id;
    std::string title;
    NoteStatus status = NoteStatus::Open;
    std::string updated;  ///< ISO 8601 UTC
    std::vector<std::string> tags;
};

/// The notes a `$` picker can offer, kept without their text so the
/// per-keystroke search does no I/O.
class NoteReferenceCatalogue {
public:
    NoteReferenceCatalogue() = default;
    /// @p notes in NoteStore::list() order (most recently updated first).
    explicit NoteReferenceCatalogue(const std::vector<Note>& notes);

    /// Rows for @p query: every term must match the title, id or a tag;
    /// ranking is id prefix, title prefix, every term at a word start of the
    /// title, then any match, with recency kept within a tier. Archived notes
    /// are left out. A number (`$5`, `$1.50`) and prose typed after an
    /// accepted `$<id>` yield nothing.
    [[nodiscard]] std::vector<NoteReferenceSuggestion> search(std::string_view query,
                                                              std::size_t max_results) const;

    /// The note @p token names, matched the way resolve_note_reference loads
    /// it, without touching the disk. Archived notes included.
    [[nodiscard]] std::optional<NoteReferenceSuggestion> resolve(const NoteReferenceToken& token) const;

    [[nodiscard]] std::size_t size() const noexcept { return rows_.size(); }

private:
    std::vector<NoteReferenceSuggestion> rows_;
};

// ---- On submit: resolution ------------------------------------------------

[[nodiscard]] std::optional<NoteReferenceToken> parse_note_reference_token(std::string_view input,
                                                                           std::size_t pos);

/// Every reference-shaped `$` token outside code, in order.
[[nodiscard]] std::vector<NoteReferenceSpan> scan_note_references(std::string_view input);

/// Loads the note @p token names: the note with that id, or for a quoted
/// token the most recently updated note with that title (case-insensitive).
[[nodiscard]] std::optional<Note> resolve_note_reference(const NoteStore& store,
                                                         const NoteReferenceToken& token);

} // namespace core::notes
