#pragma once

// Bookmarks: the conversations, and the replies inside them, a person wants to
// come back to. A bookmark marks a whole conversation unless it names one of
// its replies.
//
// They live beside the conversations, in `bookmarks.json` of the sessions
// directory, and not inside the saved conversations: a conversation open in
// another Filo process rewrites its own file at its next save, so a mark
// written there from here would be lost.
//
// A bookmarked conversation is never deleted by retention, as a named one is
// not; deleting a conversation deletes its bookmarks.

#include <cstddef>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace core::session {

/// One reply of a conversation: the text a turn ended with, as
/// core::notes::conversation_answers finds it.
struct BookmarkedReply {
    /// One-based position of the turn in the conversation when it was marked.
    std::size_t turn = 0;
    /// reply_fingerprint() of the reply: finds it again wherever it moved.
    std::string fingerprint;
    /// The reply's opening, shown in lists; it outlives a compaction that
    /// drops the reply from the conversation.
    std::string excerpt;
    /// What the user had asked.
    std::string prompt;

    /// What tells replies apart: their text and their turn, so a reply
    /// repeated word for word in another turn ("Done.") is another reply.
    [[nodiscard]] std::pair<std::string_view, std::size_t> identity() const noexcept {
        return {fingerprint, turn};
    }

    bool operator==(const BookmarkedReply&) const = default;
};

struct Bookmark {
    std::string session_id;
    /// What the user called it; empty shows the conversation's title.
    std::string label;
    /// The conversation's title when it was marked.
    std::string title;
    /// The conversation's project directory.
    std::string working_dir;
    /// ISO 8601.
    std::string created_at;
    /// nullopt: the whole conversation.
    std::optional<BookmarkedReply> reply;

    [[nodiscard]] bool marks_conversation() const noexcept { return !reply.has_value(); }
    /// Marks what @p other marks: the same conversation, or the same reply.
    [[nodiscard]] bool marks_same(const Bookmark& other) const {
        return session_id == other.session_id
            && reply.transform(&BookmarkedReply::identity) == other.reply.transform(&BookmarkedReply::identity);
    }

    bool operator==(const Bookmark&) const = default;
};

/// Identifies a reply by its text, ignoring the whitespace around it.
[[nodiscard]] std::string reply_fingerprint(std::string_view reply_text);

/// The opening of @p text on one line, for lists.
[[nodiscard]] std::string bookmark_excerpt(std::string_view text, std::size_t max_chars = 96);

/// What a bookmark is shown as: its label, else the reply's excerpt, else the
/// conversation's title, else its id.
[[nodiscard]] std::string bookmark_display_title(const Bookmark& bookmark);

/// Whether @p bookmark's conversation belongs to @p project, a directory
/// already canonical (SessionStore::canonicalize_working_dir).
[[nodiscard]] bool bookmark_in_project(const Bookmark& bookmark, const std::filesystem::path& project);

/// Orders @p bookmarks for a list: those of @p project first, then each
/// conversation's bookmark before its replies' (by turn), newest first.
void order_bookmarks(std::vector<Bookmark>& bookmarks, std::string_view project);

class BookmarkStore {
public:
    explicit BookmarkStore(std::filesystem::path file);

    /// The bookmarks of the conversations saved in @p sessions_dir.
    [[nodiscard]] static BookmarkStore in(const std::filesystem::path& sessions_dir);

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return file_; }

    /// Every bookmark, in the order they were made; empty when none was.
    /// An unreadable or malformed file is an error, never an empty list:
    /// retention must not mistake it for "nothing is bookmarked". An entry
    /// this build cannot read (a newer build's) is left out, but kept in the
    /// file and still keeps its conversation.
    [[nodiscard]] std::expected<std::vector<Bookmark>, std::string> list() const;

    /// Adds @p bookmark, or updates the one marking the same conversation or
    /// reply: it keeps its creation time (relabelling does not reorder) and,
    /// when @p bookmark has none, its label. Returns whether it was added.
    [[nodiscard]] std::expected<bool, std::string> put(Bookmark bookmark) const;

    /// Removes the bookmark marking what @p target marks (Bookmark::marks_same).
    /// Returns whether there was one.
    [[nodiscard]] std::expected<bool, std::string> remove(const Bookmark& target) const;

    /// Removes the bookmark marking what @p bookmark marks, or adds it when
    /// there is none, in one transaction. Returns whether it is now there.
    [[nodiscard]] std::expected<bool, std::string> toggle(Bookmark bookmark) const;

    /// Gives the bookmark marking what @p target marks @p label (empty
    /// clears it). False when there is no such bookmark (removed meanwhile):
    /// a label never brings one back.
    [[nodiscard]] std::expected<bool, std::string> relabel(const Bookmark& target, std::string label) const;

    /// Removes every bookmark of @p session_id, those this build cannot read
    /// included. Returns how many there were.
    [[nodiscard]] std::expected<std::size_t, std::string> forget_session(
        std::string_view session_id) const;

    /// Conversations with at least one bookmark.
    [[nodiscard]] std::expected<std::unordered_set<std::string>, std::string>
    bookmarked_sessions() const;

    /// Runs @p erase unless @p session_id has a bookmark, holding the lock
    /// that every change takes until it returns: a conversation cannot be
    /// bookmarked between the check and @p erase. Returns whether @p erase
    /// ran and succeeded. @p erase must not change bookmarks.
    [[nodiscard]] std::expected<bool, std::string> unless_bookmarked(
        std::string_view session_id, const std::function<bool()>& erase) const;

private:
    std::filesystem::path file_;
};

} // namespace core::session
