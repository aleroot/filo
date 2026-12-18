#pragma once

// The bookmarks panel (/bookmarks, /bookmark reply).
//
// Bookmarks mode lists every bookmarked conversation and reply, this
// project's first, each conversation's replies under it. Replies mode lists
// the replies of the visible conversation, newest first, so one can be
// bookmarked or unbookmarked.
//
// Owns the panel's state, pure key handling and rendering, like the prompts
// picker: MainApp loads the bookmarks into it, routes keys to
// handle_bookmarks_panel_event and performs the action it returns, so
// everything that touches the store or the conversation stays there.

#include "Conversation.hpp"
#include "core/notes/Answers.hpp"
#include "core/session/BookmarkStore.hpp"

#include <ftxui/component/event.hpp>
#include <ftxui/dom/elements.hpp>

#include <chrono>
#include <cstddef>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace tui {

/// A bookmark as the panel lists it.
struct BookmarkEntry {
    core::session::Bookmark bookmark;
    /// Its conversation's title now (a name given since, its first prompt).
    std::string conversation_title;
    /// Its conversation belongs to the project Filo runs in.
    bool in_project = false;
};

enum class BookmarksPanelMode {
    Bookmarks,
    /// Typing a bookmark's label.
    Label,
    Replies,
};

/// One line of the Bookmarks list: a bookmark, or the heading of a project
/// group (entry == nullopt).
struct BookmarksPanelRow {
    std::optional<std::size_t> entry = std::nullopt;
    std::string heading = {};
    /// A reply listed under its conversation's own bookmark.
    bool nested = false;
};

struct BookmarksPanelState {
    bool active = false;
    BookmarksPanelMode mode = BookmarksPanelMode::Bookmarks;
    /// Bookmarks mode: in list order (core::session::order_bookmarks).
    std::vector<BookmarkEntry> entries = {};
    std::vector<BookmarksPanelRow> rows = {};
    /// Replies mode: the visible conversation's replies, newest first, and
    /// those bookmarked (marked_reply_key).
    std::vector<core::notes::ConversationAnswer> replies = {};
    std::unordered_set<std::string> marked_replies = {};
    int selected = 0;
    std::string current_session = {};
    std::string label_buffer = {};
    std::string status_message = {};
};

enum class BookmarksPanelAction {
    None,
    Close,
    /// Open the bookmark: its conversation, scrolled to its reply.
    Open,
    /// Delete the bookmark (never its conversation).
    Remove,
    /// Give the bookmark `label` (empty clears it).
    Relabel,
    /// Bookmark `reply`, or remove its bookmark.
    ToggleReply,
};

struct BookmarksPanelEventResult {
    bool handled = false;
    BookmarksPanelAction action = BookmarksPanelAction::None;
    std::optional<core::session::Bookmark> bookmark = std::nullopt;
    std::optional<core::notes::ConversationAnswer> reply = std::nullopt;
    std::string label = {};
};

/// Opens the Bookmarks list on @p entries, already in list order.
void open_bookmarks_panel(BookmarksPanelState& state, std::vector<BookmarkEntry> entries,
                          std::string current_session);

/// Replaces the list after a change, keeping the cursor's place.
void reload_bookmarks_panel(BookmarksPanelState& state, std::vector<BookmarkEntry> entries);

/// Opens the replies of the visible conversation (@p replies newest first);
/// @p marked holds the marked_reply_key of those already bookmarked.
void open_reply_chooser(BookmarksPanelState& state,
                        std::vector<core::notes::ConversationAnswer> replies,
                        std::unordered_set<std::string> marked, std::string current_session);

[[nodiscard]] BookmarksPanelEventResult handle_bookmarks_panel_event(BookmarksPanelState& state,
                                                                     const ftxui::Event& event);

[[nodiscard]] ftxui::Element render_bookmarks_panel(
    const BookmarksPanelState& state,
    std::chrono::system_clock::time_point now = std::chrono::system_clock::now());

/// Identifies a bookmarked reply among a conversation's replies: its text
/// and its turn (core::session::BookmarkedReply::same_reply).
[[nodiscard]] std::string marked_reply_key(std::string_view fingerprint, std::size_t turn);

/// The transcript card showing the reply @p reply marks: the assistant card
/// whose text it is, in its own turn when the text occurs more than once.
/// nullopt when the transcript no longer holds it (it was compacted away).
[[nodiscard]] std::optional<std::string> find_bookmarked_reply(
    const std::vector<UiMessage>& transcript, const core::session::BookmarkedReply& reply);

} // namespace tui
