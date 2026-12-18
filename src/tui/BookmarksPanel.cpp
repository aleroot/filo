#include "BookmarksPanel.hpp"

#include "KeyInput.hpp"
#include "StringUtils.hpp"
#include "Text.hpp"
#include "TextLayout.hpp"
#include "TuiTheme.hpp"
#include "core/session/ThreadCatalog.hpp"
#include "core/utils/PathUtils.hpp"
#include "core/utils/StringUtils.hpp"

#include <algorithm>
#include <format>
#include <string_view>
#include <utility>

namespace tui {

using namespace ftxui;
using core::session::Bookmark;

namespace {

constexpr int kListRows = 10;
constexpr std::size_t kMaxPreviewLines = 6;
constexpr std::size_t kShortIdLength = 8;

constexpr std::string_view kCursor = " \xe2\x96\xb6 ";        // " ▶ "
constexpr std::string_view kNoCursor = "   ";
constexpr std::string_view kStar = "\xe2\x98\x85 ";           // "★ "
constexpr std::string_view kNoStar = "  ";
constexpr std::string_view kReply = "\xe2\x86\xb3 ";          // "↳ "
constexpr std::string_view kSeparator = " \xc2\xb7 ";         // " · "
constexpr std::string_view kCurrent = "\xe2\x97\x8f this conversation";  // "● this conversation"

std::string_view short_id(std::string_view id) {
    return id.substr(0, std::min(id.size(), kShortIdLength));
}

/// A typed character, multi-byte ones included; never a control key.
bool typed_character(const Event& event) {
    if (!event.is_character()) return false;
    const auto typed = event.character();
    return !typed.empty() && static_cast<unsigned char>(typed.front()) >= 0x20 && typed != "\x7F";
}

std::string join(const std::vector<std::string>& parts) {
    std::string out;
    for (const auto& part : parts) {
        if (part.empty()) continue;
        if (!out.empty()) out += kSeparator;
        out += part;
    }
    return out;
}

std::string workspace_label(std::string_view workspace, int width) {
    auto label = fit_path_column(core::utils::path::abbreviate_user_path(workspace), width);
    label.erase(label.find_last_not_of(' ') + 1);  // fit_path_column pads.
    return label;
}

std::string age_of(std::string_view iso, std::chrono::system_clock::time_point now) {
    return iso.empty() ? std::string{} : core::session::format_session_age(iso, now);
}

void build_rows(BookmarksPanelState& state) {
    state.rows.clear();
    const bool both_groups =
        std::ranges::any_of(state.entries, &BookmarkEntry::in_project)
        && !std::ranges::all_of(state.entries, &BookmarkEntry::in_project);
    std::optional<bool> group;
    for (std::size_t i = 0; i < state.entries.size(); ++i) {
        const auto& entry = state.entries[i];
        if (both_groups && group != entry.in_project) {
            group = entry.in_project;
            state.rows.push_back({.heading = entry.in_project ? "This project" : "Other projects"});
        }
        const bool nested = i > 0 && !entry.bookmark.marks_conversation()
            && state.entries[i - 1].bookmark.session_id == entry.bookmark.session_id;
        state.rows.push_back({.entry = i, .nested = nested});
    }
}

int row_count(const BookmarksPanelState& state) {
    return static_cast<int>(state.mode == BookmarksPanelMode::Replies ? state.replies.size()
                                                                      : state.rows.size());
}

bool is_heading(const BookmarksPanelState& state, int row) {
    return state.mode != BookmarksPanelMode::Replies
        && !state.rows[static_cast<std::size_t>(row)].entry.has_value();
}

/// Puts the cursor on a selectable row at or after (else before) it.
void clamp_selection(BookmarksPanelState& state) {
    const int count = row_count(state);
    if (count == 0) {
        state.selected = 0;
        return;
    }
    state.selected = std::clamp(state.selected, 0, count - 1);
    for (int i = state.selected; i < count; ++i) {
        if (!is_heading(state, i)) {
            state.selected = i;
            return;
        }
    }
    for (int i = state.selected; i >= 0; --i) {
        if (!is_heading(state, i)) {
            state.selected = i;
            return;
        }
    }
}

void step_selection(BookmarksPanelState& state, int step) {
    const int count = row_count(state);
    if (count == 0) return;
    int next = state.selected;
    do {
        next = (next + step + count) % count;
    } while (is_heading(state, next) && next != state.selected);
    state.selected = next;
}

const BookmarkEntry* selected_entry(const BookmarksPanelState& state) {
    if (state.mode == BookmarksPanelMode::Replies || state.rows.empty()) return nullptr;
    const auto& row = state.rows[static_cast<std::size_t>(
        std::clamp(state.selected, 0, static_cast<int>(state.rows.size()) - 1))];
    return row.entry ? &state.entries[*row.entry] : nullptr;
}

const core::notes::ConversationAnswer* selected_reply(const BookmarksPanelState& state) {
    if (state.mode != BookmarksPanelMode::Replies || state.replies.empty()) return nullptr;
    return &state.replies[static_cast<std::size_t>(
        std::clamp(state.selected, 0, static_cast<int>(state.replies.size()) - 1))];
}

// ── Rendering ───────────────────────────────────────────────────────────────

Element render_heading(std::string_view label) {
    return hbox({
        text(std::format("  {} ", label)) | bold | color(ColorTextSecondary),
        text(std::string(24, '-')) | color(ColorTextMuted) | dim,
        filler(),
    });
}

Element render_more(std::string_view arrow, int count, std::string_view where) {
    return hbox({
        text(std::format(" {} ", arrow)) | color(ColorYellowDark),
        text(std::format("{} more {}", count, where)) | color(ColorTextMuted) | dim,
    });
}

/// "● this conversation · ~/other/project · 3d ago".
std::string entry_details(const BookmarksPanelState& state, const BookmarkEntry& entry, bool nested,
                          std::chrono::system_clock::time_point now) {
    const auto& bookmark = entry.bookmark;
    std::vector<std::string> parts;
    if (bookmark.session_id == state.current_session && !nested) parts.emplace_back(kCurrent);
    if (bookmark.reply && !nested) parts.push_back(std::format("in {}", entry.conversation_title));
    if (bookmark.reply) parts.push_back(std::format("turn {}", bookmark.reply->turn));
    if (!entry.in_project && !bookmark.working_dir.empty() && !nested) {
        parts.push_back(workspace_label(bookmark.working_dir, 24));
    }
    parts.push_back(age_of(bookmark.created_at, now));
    return join(parts);
}

std::string entry_title(const BookmarkEntry& entry) {
    const auto& bookmark = entry.bookmark;
    if (!bookmark.label.empty() || bookmark.reply) return core::session::bookmark_display_title(bookmark);
    return entry.conversation_title.empty() ? core::session::bookmark_display_title(bookmark)
                                            : entry.conversation_title;
}

Element render_entry_row(const BookmarksPanelState& state, const BookmarksPanelRow& row, bool selected,
                         std::chrono::system_clock::time_point now) {
    const auto& entry = state.entries[*row.entry];
    const auto ink = [&](Color normal) { return selected ? Color{Color::Black} : normal; };
    const bool reply = !entry.bookmark.marks_conversation();

    Elements cells;
    cells.push_back(text(std::string(selected ? kCursor : kNoCursor)) | color(ink(Color::Default)));
    if (row.nested) cells.push_back(text("   "));
    cells.push_back(text(std::string(reply ? kReply : kStar))
                    | color(ink(reply ? Color{ColorTextMuted} : Color{ColorYellowBright})));
    auto title = elided_text(flatten_whitespace(entry_title(entry)))
        | color(ink(reply ? Color{ColorTextSecondary} : Color{ColorText}));
    if (!reply) title = title | bold;
    cells.push_back(std::move(title) | flex);
    if (const auto details = entry_details(state, entry, row.nested, now); !details.empty()) {
        cells.push_back(text("  " + details + " ") | color(ink(ColorTextMuted)));
    }
    auto line = hbox(std::move(cells));
    return selected ? line | bgcolor(FillYellowDark) : line;
}

Element render_reply_row(const BookmarksPanelState& state, std::size_t index, bool selected) {
    const auto& reply = state.replies[index];
    const auto ink = [&](Color normal) { return selected ? Color{Color::Black} : normal; };
    const bool marked = state.marked_replies.contains(
        marked_reply_key(core::session::reply_fingerprint(reply.answer), reply.turn));
    return hbox({
               text(std::string(selected ? kCursor : kNoCursor)) | color(ink(Color::Default)),
               text(std::string(marked ? kStar : kNoStar)) | color(ink(ColorYellowBright)),
               elided_text(flatten_whitespace(reply.answer)) | color(ink(ColorText)) | flex,
               text(std::format("  turn {} ", reply.turn)) | color(ink(ColorTextMuted)),
           })
        | (selected ? bgcolor(FillYellowDark) : nothing);
}

Elements render_list(const BookmarksPanelState& state, std::chrono::system_clock::time_point now) {
    const int total = row_count(state);
    const int start = std::max(0, std::min(state.selected - kListRows / 2, total - kListRows));
    const int end = std::min(start + kListRows, total);
    Elements lines;
    if (start > 0) lines.push_back(render_more("\xe2\x86\x91", start, "above"));
    for (int i = start; i < end; ++i) {
        const bool selected = i == state.selected;
        if (state.mode == BookmarksPanelMode::Replies) {
            lines.push_back(render_reply_row(state, static_cast<std::size_t>(i), selected));
            continue;
        }
        const auto& row = state.rows[static_cast<std::size_t>(i)];
        lines.push_back(row.entry ? render_entry_row(state, row, selected, now) : render_heading(row.heading));
    }
    if (end < total) lines.push_back(render_more("\xe2\x86\x93", total - end, "below"));
    return lines;
}

void push_body(Elements& lines, std::string_view body) {
    const auto split = split_lines_view(body);
    for (std::size_t i = 0; i < std::min(split.size(), kMaxPreviewLines); ++i) {
        lines.push_back(text("  " + std::string(split[i])) | color(ColorTextSecondary));
    }
    if (split.size() > kMaxPreviewLines) {
        lines.push_back(text(std::format("  \xe2\x80\xa6 {} more line(s)", split.size() - kMaxPreviewLines))
                        | color(ColorTextMuted) | dim);
    }
}

Elements render_preview(const BookmarksPanelState& state, std::chrono::system_clock::time_point now) {
    Elements lines;
    if (const auto* reply = selected_reply(state)) {
        lines.push_back(hbox({
            text(" REPLY ") | color(ColorTextMuted) | bold,
            text(std::format(" turn {}{}you asked: ", reply->turn, kSeparator)) | color(ColorTextMuted),
            elided_text(flatten_whitespace(reply->prompt)) | color(ColorTextSecondary) | flex,
        }));
        push_body(lines, reply->answer);
        return lines;
    }
    const auto* entry = selected_entry(state);
    if (!entry) return lines;
    const auto& bookmark = entry->bookmark;
    std::vector<std::string> parts{
        std::format("conversation {}", short_id(bookmark.session_id)),
        bookmark.working_dir.empty() ? std::string{} : workspace_label(bookmark.working_dir, 40),
        std::format("bookmarked {}", age_of(bookmark.created_at, now)),
    };
    lines.push_back(hbox({
        text(bookmark.reply ? " REPLY " : " CONVERSATION ") | color(ColorTextMuted) | bold,
        text(" " + join(parts)) | color(ColorTextMuted),
    }));
    if (!bookmark.label.empty() || bookmark.reply) {
        lines.push_back(text("  " + entry->conversation_title) | color(ColorText));
    }
    if (bookmark.reply) {
        if (!bookmark.reply->prompt.empty()) {
            lines.push_back(text("  You asked: " + bookmark.reply->prompt) | color(ColorTextMuted));
        }
        push_body(lines, bookmark.reply->excerpt);
    }
    return lines;
}

Element render_empty(const BookmarksPanelState& state) {
    if (state.mode == BookmarksPanelMode::Replies) {
        return vbox({
            text("  This conversation has no reply yet.") | color(ColorText),
            text("  /bookmark bookmarks the whole conversation.") | dim,
        });
    }
    return vbox({
        text("  No bookmarks yet.") | color(ColorText),
        text("  /bookmark marks this conversation; /bookmark reply one of its replies;") | dim,
        text("  B marks one in /sessions or /threads.") | dim,
    });
}

Element render_key_hints(const BookmarksPanelState& state) {
    switch (state.mode) {
    case BookmarksPanelMode::Label:
        return text(std::format(" Enter save{0}empty Enter clears{0}Esc cancel", kSeparator))
             | color(ColorTextMuted);
    case BookmarksPanelMode::Replies:
        return text(std::format(" \xe2\x86\x91\xe2\x86\x93 move{0}Enter bookmark / unbookmark{0}Esc close",
                                kSeparator))
             | color(ColorTextMuted);
    case BookmarksPanelMode::Bookmarks:
        break;
    }
    return text(std::format(" \xe2\x86\x91\xe2\x86\x93 move{0}Enter open{0}R label{0}Del remove bookmark{0}Esc close",
                            kSeparator))
         | color(ColorTextMuted);
}

} // namespace

// ── Public API ──────────────────────────────────────────────────────────────

void open_bookmarks_panel(BookmarksPanelState& state, std::vector<BookmarkEntry> entries,
                          std::string current_session) {
    state = BookmarksPanelState{
        .active = true,
        .mode = BookmarksPanelMode::Bookmarks,
        .entries = std::move(entries),
        .current_session = std::move(current_session),
    };
    build_rows(state);
    clamp_selection(state);
}

void reload_bookmarks_panel(BookmarksPanelState& state, std::vector<BookmarkEntry> entries) {
    state.entries = std::move(entries);
    state.mode = BookmarksPanelMode::Bookmarks;
    build_rows(state);
    clamp_selection(state);
}

void open_reply_chooser(BookmarksPanelState& state, std::vector<core::notes::ConversationAnswer> replies,
                        std::unordered_set<std::string> marked, std::string current_session) {
    state = BookmarksPanelState{
        .active = true,
        .mode = BookmarksPanelMode::Replies,
        .replies = std::move(replies),
        .marked_replies = std::move(marked),
        .current_session = std::move(current_session),
    };
}

BookmarksPanelEventResult handle_bookmarks_panel_event(BookmarksPanelState& state,
                                                       const Event& event) {
    using Action = BookmarksPanelAction;
    if (!state.active) return {};

    if (state.mode == BookmarksPanelMode::Label) {
        if (event == Event::Escape) {
            state.mode = BookmarksPanelMode::Bookmarks;
            state.label_buffer.clear();
        } else if (event == Event::Return) {
            BookmarksPanelEventResult result{.handled = true};
            if (const auto* entry = selected_entry(state)) {
                result.action = Action::Relabel;
                result.bookmark = entry->bookmark;
                result.label = core::utils::str::trim_ascii_copy(state.label_buffer);
            }
            state.mode = BookmarksPanelMode::Bookmarks;
            state.label_buffer.clear();
            return result;
        } else if (event == Event::Backspace) {
            erase_last_utf8_codepoint(state.label_buffer);
        } else if (typed_character(event)) {
            state.label_buffer += event.character();
        }
        return {.handled = true};
    }

    if (event == Event::Escape) return {.handled = true, .action = Action::Close};

    if (state.mode == BookmarksPanelMode::Replies) {
        if (event == Event::Return || event == Event::Character(' ')) {
            BookmarksPanelEventResult result{.handled = true};
            if (const auto* reply = selected_reply(state)) {
                result.action = Action::ToggleReply;
                result.reply = *reply;
            }
            return result;
        }
    } else {
        const auto on_entry = [&](Action action) {
            BookmarksPanelEventResult result{.handled = true};
            if (const auto* entry = selected_entry(state)) {
                result.action = action;
                result.bookmark = entry->bookmark;
            }
            return result;
        };
        if (event == Event::Return) return on_entry(Action::Open);
        if (event == Event::Backspace || event == Event::Delete) return on_entry(Action::Remove);
        if ((event == Event::Character('r') || event == Event::Character('R')) && selected_entry(state)) {
            state.mode = BookmarksPanelMode::Label;
            state.label_buffer = selected_entry(state)->bookmark.label;
            state.status_message.clear();
            return {.handled = true};
        }
    }

    state.status_message.clear();
    if (event == Event::ArrowUp) {
        step_selection(state, -1);
    } else if (event == Event::ArrowDown) {
        step_selection(state, 1);
    } else if (event == Event::PageUp) {
        state.selected -= kListRows;
        clamp_selection(state);
    } else if (event == Event::PageDown) {
        state.selected += kListRows;
        clamp_selection(state);
    }
    return {.handled = true};
}

Element render_bookmarks_panel(const BookmarksPanelState& state, std::chrono::system_clock::time_point now) {
    const bool replies = state.mode == BookmarksPanelMode::Replies;
    const auto count = replies ? state.replies.size() : state.entries.size();
    const auto summary = replies
        ? std::format("  {} repl{}{}{} bookmarked", count, count == 1 ? "y" : "ies", kSeparator,
                      state.marked_replies.size())
        : std::format("  {} bookmark{}", count, count == 1 ? "" : "s");

    Elements children;
    children.push_back(hbox({
        text(replies ? " BOOKMARK A REPLY " : " BOOKMARKS ") | bold | color(Color::Black)
            | bgcolor(FillYellowBright),
        text(summary) | color(ColorTextSecondary),
        filler(),
    }));
    children.push_back(separator());
    if (row_count(state) == 0) {
        children.push_back(render_empty(state));
    } else {
        children.push_back(vbox(render_list(state, now)));
        children.push_back(separator());
        children.push_back(vbox(render_preview(state, now)));
    }
    if (state.mode == BookmarksPanelMode::Label) {
        children.push_back(separator());
        children.push_back(hbox({
            text(" Label: ") | color(ColorYellowBright),
            text(state.label_buffer) | color(ColorText),
            text("\xe2\x96\x88") | color(ColorYellowBright),  // "█"
            filler(),
        }));
    } else if (!state.status_message.empty()) {
        children.push_back(separator());
        children.push_back(text("  " + state.status_message) | color(ColorQuestionCyan));
    }
    children.push_back(filler());
    children.push_back(separator());
    children.push_back(render_key_hints(state));

    return vbox(std::move(children)) | UiBorder(ColorYellowBright) | size(HEIGHT, GREATER_THAN, 16);
}

std::string marked_reply_key(std::string_view fingerprint, std::size_t turn) {
    return std::format("{}#{}", fingerprint, turn);
}

std::optional<std::string> find_bookmarked_reply(const std::vector<UiMessage>& transcript,
                                                 const core::session::BookmarkedReply& reply) {
    std::optional<std::string> found;
    std::size_t best_distance = 0;
    std::size_t turn = 0;
    for (const auto& message : transcript) {
        if (message.type == MessageType::User) {
            ++turn;
            continue;
        }
        if (message.type != MessageType::Assistant) continue;
        const bool matches =
            (!message.assistant_source_text.empty()
             && core::session::reply_fingerprint(message.assistant_source_text) == reply.fingerprint)
            || core::session::reply_fingerprint(message.text) == reply.fingerprint;
        if (!matches) continue;
        // Turns renumber when a compaction summarises earlier ones, so the
        // nearest turn with the same text wins. With the original gone, that
        // may be a later copy of it: the same words, which is what was kept.
        const auto distance = turn > reply.turn ? turn - reply.turn : reply.turn - turn;
        if (!found || distance < best_distance) {
            found = message.id;
            best_distance = distance;
        }
    }
    return found;
}

} // namespace tui
