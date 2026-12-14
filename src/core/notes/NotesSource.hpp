#pragma once

// NotesSource — the notebook as a source of work-mode tasks.
//
// A queued note (`queued: true`) is a task the user wants done without
// watching. A note whose body is a list of task boxes (the week's work
// items) is worked as ListMode says: an item per fork, one after the other
// and each on the branch of the one before (InOrder), an item per fork side
// by side (Parallel), or the whole note in one fork (Whole). Each item
// records its fork on its own line (item_fork_marker) and is checked off
// when the fork delivers.
//
// Keys: `note:<id>` for a whole note, `note-item:<hash>:<id>` for an item,
// the hash of the item's text, so an item is found again after lines above
// it moved.

#include "NoteStore.hpp"
#include "core/utils/InterprocessFile.hpp"
#include "core/work/WorkRunner.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::notes {

/// How a queued note that is a list of task boxes is worked.
enum class ListMode {
    /// One fork per item, one at a time, each branching from the branch of
    /// the item before, so later items build on earlier ones.
    InOrder,
    /// One fork per item, as many at once as the fork limit lets, each from
    /// the checkout as it is.
    Parallel,
    /// One fork for the whole note.
    Whole,
};

[[nodiscard]] std::string_view to_string(ListMode mode) noexcept;
/// `work_list_mode` as typed; nullopt when it names no mode.
[[nodiscard]] std::optional<ListMode> parse_list_mode(std::string_view text) noexcept;

/// A list item a note asks for: an open task box or Logseq task.
struct ListItem {
    std::string text;
    /// One-based line in the note's file.
    std::size_t line = 0;
    /// The fork its line names; empty when no fork took it yet.
    std::string fork;
};

/// The open task boxes of @p note, in order, each with the fork its line
/// names. Items already checked off are not listed.
[[nodiscard]] std::vector<ListItem> list_items(const Note& note);

/// The forks the items of @p note name, done items included, in order.
[[nodiscard]] std::vector<std::string> item_forks(const Note& note);

/// Every fork @p notes name: each note's own and its items'.
[[nodiscard]] std::vector<std::string> forks_named(const std::vector<Note>& notes);

/// Whether @p note is worked item by item under @p mode: a work list has at
/// least two open task boxes and little else (prose lines fewer than half
/// its boxes). A spec, prose with boxes or boxes under a criteria heading
/// (Acceptance, Requirements, Definition of done, …), is worked whole. The
/// note's `work:` field (`items`, `whole`) overrides shape and @p mode.
[[nodiscard]] bool worked_by_item(const Note& note, ListMode mode);

/// The queued open notes, the longest waiting first.
[[nodiscard]] std::vector<Note> queued_notes(std::vector<Note> notes);

/// The task a queued note becomes, and the one an item of a list note
/// becomes; @p base is the branch the item starts from (empty: the
/// checkout).
[[nodiscard]] core::work::Task note_task(const Note& note);
[[nodiscard]] core::work::Task item_task(const Note& note, const ListItem& item, std::string base);

class NotesSource final : public core::work::TaskSource {
public:
    NotesSource(NoteStore store, ListMode mode);

    std::expected<void, std::string> open() override;
    void close() override;
    std::string location() const override;
    std::string backlog() override;
    std::expected<void, std::string> refresh() override;
    bool owns(std::string_view key) const override;
    std::vector<core::work::Task> ready(const std::map<std::string, core::fork::ForkView>& forks) override;
    std::expected<void, std::string> started(std::string_view key, std::string_view fork_id) override;
    std::expected<bool, std::string> done(std::string_view key, std::string_view fork_id) override;
    std::expected<std::vector<Pick>, std::string> pick(std::size_t at_most, const Ask& ask) override;
    std::expected<std::string, std::string> wrap_up(std::string_view title, std::string_view report) override;

    [[nodiscard]] const NoteStore& store() const noexcept { return store_; }

private:
    /// The note @p id as last read, read again when a write made it stale.
    [[nodiscard]] std::optional<Note> note(std::string_view id);

    NoteStore store_;
    ListMode mode_;
    std::optional<core::utils::InterprocessFileLock> lease_;
    std::vector<Note> notes_;
    bool stale_ = true;
};

} // namespace core::notes
