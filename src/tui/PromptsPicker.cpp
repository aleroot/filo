#include "PromptsPicker.hpp"

#include "Constants.hpp"
#include "KeyInput.hpp"
#include "StringUtils.hpp"
#include "Text.hpp"
#include "TextLayout.hpp"
#include "TuiTheme.hpp"
#include "core/session/ThreadCatalog.hpp"
#include "core/utils/PathUtils.hpp"

#include <algorithm>
#include <format>
#include <string_view>
#include <utility>

namespace tui {

using namespace ftxui;
using core::history::PromptHistoryEntry;
using core::history::PromptKind;
using core::history::PromptNode;
using core::history::PromptRole;

namespace {

constexpr int kListRows = 10;
constexpr std::size_t kMaxPreviewLines = 6;
constexpr std::size_t kShortIdLength = 8;

// ── Glyphs ──────────────────────────────────────────────────────────────────
constexpr std::string_view kCursor = " \xe2\x96\xb6 ";        // " ▶ "
constexpr std::string_view kNoCursor = "   ";
constexpr std::string_view kExpanded = "\xe2\x96\xbe ";        // "▾ "
constexpr std::string_view kCollapsed = "\xe2\x96\xb8 ";       // "▸ "
constexpr std::string_view kLeaf = "\xe2\x80\xa2 ";            // "• "
constexpr std::string_view kBranch = "\xe2\x94\x9c\xe2\x94\x80 ";   // "├─ "
constexpr std::string_view kLastBranch = "\xe2\x94\x94\xe2\x94\x80 ";  // "└─ "
constexpr std::string_view kRail = "\xe2\x94\x82  ";           // "│  "
constexpr std::string_view kNoRail = "   ";
constexpr std::string_view kFork = "\xe2\x91\x82 ";            // "⑂ "
constexpr std::string_view kDraft = "\xe2\x9c\x8e ";           // "✎ "
constexpr std::string_view kCurrent = "\xe2\x97\x8f this thread";  // "● this thread"
constexpr std::string_view kSeparator = " \xc2\xb7 ";          // " · "
constexpr std::string_view kStar = "\xe2\x98\x85 ";              // "★ "

std::string_view short_id(std::string_view id) {
    return id.substr(0, std::min(id.size(), kShortIdLength));
}

const PromptHistoryEntry& entry_of(const PromptsCatalog& catalog, const PromptNode& node) {
    return catalog.records[node.entry];
}

/// The key a thread is expanded by: the session its first prompt was sent in.
const std::string& thread_key(const PromptsCatalog& catalog, const PromptNode& node) {
    return entry_of(catalog, node).session_id;
}

/// A node that starts a thread (as opposed to a follow-up in one).
bool starts_thread(const PromptNode& node) {
    return node.role != PromptRole::FollowUp;
}

/// A thread forked from another, whether or not its parent is listed.
bool starts_fork(const PromptNode& node, const PromptHistoryEntry& entry) {
    return node.role == PromptRole::Fork
        || (node.role == PromptRole::Initial && !entry.parent_session_id.empty());
}

// ── Rows ────────────────────────────────────────────────────────────────────

class RowBuilder {
public:
    RowBuilder(const PromptsCatalog& catalog, const std::unordered_set<std::string>& expanded)
        : catalog_(catalog), expanded_(expanded) {}

    std::vector<PromptsPickerRow> build() && {
        const auto& forest = catalog_.forest;
        for (std::size_t i = 0; i < forest.roots.size(); ++i) {
            if (i == forest.local_count) rows_.push_back(PromptsPickerRow{});  // heading
            add(forest.roots[i], 0, {}, true, std::nullopt);
        }
        return std::move(rows_);
    }

private:
    void add(const PromptNode& node, std::size_t depth, const std::string& rails, bool last,
             std::optional<std::size_t> parent_row) {
        PromptsPickerRow row{.node = &node, .depth = depth, .parent_row = parent_row};
        if (depth > 0) row.guide = rails + std::string(last ? kLastBranch : kBranch);
        row.expanded = row.expandable() && expanded_.contains(thread_key(catalog_, node));
        rows_.push_back(std::move(row));
        if (!rows_.back().expanded) return;

        const std::size_t index = rows_.size() - 1;
        // A child's tree guide starts under its parent's text.
        const std::string child_rails = depth == 0 ? std::string(2, ' ')
                                                   : rails + std::string(last ? kNoRail : kRail);
        for (std::size_t i = 0; i < node.children.size(); ++i) {
            add(node.children[i], depth + 1, child_rails, i + 1 == node.children.size(), index);
        }
    }

    const PromptsCatalog& catalog_;
    const std::unordered_set<std::string>& expanded_;
    std::vector<PromptsPickerRow> rows_;
};

const PromptsPickerRow* selected_row(const PromptsPickerState& state) {
    const auto& rows = *state.rows;
    if (state.selected < 0 || static_cast<std::size_t>(state.selected) >= rows.size()) return nullptr;
    const auto& row = rows[static_cast<std::size_t>(state.selected)];
    return row.is_heading() ? nullptr : &row;
}

/// Puts the cursor on a prompt: in range, and off the heading.
void clamp_selection(PromptsPickerState& state) {
    const int count = static_cast<int>(state.rows->size());
    state.selected = std::clamp(state.selected, 0, std::max(0, count - 1));
    if (count > 0 && (*state.rows)[static_cast<std::size_t>(state.selected)].is_heading()) {
        state.selected = state.selected + 1 < count ? state.selected + 1 : state.selected - 1;
    }
}

void rebuild_rows(PromptsPickerState& state) {
    state.rows = std::make_shared<const std::vector<PromptsPickerRow>>(
        RowBuilder(*state.catalog, state.expanded).build());
    clamp_selection(state);
}

/// Moves the cursor onto the row listing record @p entry; false when none does.
bool select_entry(PromptsPickerState& state, std::size_t entry) {
    const auto& rows = *state.rows;
    const auto it = std::ranges::find_if(rows, [&](const PromptsPickerRow& row) {
        return row.node && row.node->entry == entry;
    });
    if (it == rows.end()) return false;
    state.selected = static_cast<int>(it - rows.begin());
    return true;
}

void rebuild_catalog(PromptsPickerState& state, std::vector<PromptHistoryEntry> records) {
    auto catalog = std::make_shared<PromptsCatalog>();
    catalog->records = std::move(records);
    catalog->forest = core::history::build_prompt_tree(catalog->records, {
        .include_drafts = state.show_all,
        .include_commands = state.show_all,
        .current_session = state.current_session,
        .current_workspace = state.current_workspace,
        .only_sessions = state.bookmarked_only ? std::optional(state.bookmarked) : std::nullopt,
    });
    state.catalog = std::move(catalog);
    rebuild_rows(state);
}

/// Expands every thread on the way to @p session, and its own; true when
/// @p node's subtree holds it.
bool expand_towards(const PromptsCatalog& catalog, const PromptNode& node,
                    std::string_view session, std::unordered_set<std::string>& expanded) {
    bool found = thread_key(catalog, node) == session;
    for (const auto& child : node.children) {
        if (starts_thread(child) && expand_towards(catalog, child, session, expanded)) found = true;
    }
    if (found && !node.children.empty()) expanded.insert(thread_key(catalog, node));
    return found;
}

/// Moves the cursor one prompt up (-1) or down (+1), wrapping around.
void step_selection(PromptsPickerState& state, int step) {
    const int count = static_cast<int>(state.rows->size());
    if (count == 0) return;
    int next = state.selected;
    do {
        next = (next + step + count) % count;
    } while ((*state.rows)[static_cast<std::size_t>(next)].is_heading() && next != state.selected);
    state.selected = next;
}

/// Moves the cursor a page, stopping at either end.
void page_selection(PromptsPickerState& state, int delta) {
    state.selected += delta;
    clamp_selection(state);
}

void set_expanded(PromptsPickerState& state, const PromptsPickerRow& row, bool expanded) {
    const auto& key = thread_key(*state.catalog, *row.node);
    if (expanded) state.expanded.insert(key);
    else state.expanded.erase(key);
    rebuild_rows(state);  // Rows above the cursor do not move.
}

// ── Rendering ───────────────────────────────────────────────────────────────

std::string join(const std::vector<std::string>& parts) {
    std::string out;
    for (const auto& part : parts) {
        if (part.empty()) continue;
        if (!out.empty()) out += kSeparator;
        out += part;
    }
    return out;
}

std::string age_of(const PromptHistoryEntry& entry, std::chrono::system_clock::time_point now) {
    return entry.recorded_at.empty() ? std::string{}
                                     : core::session::format_session_age(entry.recorded_at, now);
}

std::string prompts_label(std::size_t count) {
    return std::format("{} prompt{}", count, count == 1 ? "" : "s");
}

/// A workspace as a detail: home-relative, its tail kept when too long.
std::string workspace_label(std::string_view workspace, int width) {
    auto label = fit_path_column(core::utils::path::abbreviate_user_path(workspace), width);
    label.erase(label.find_last_not_of(' ') + 1);  // fit_path_column pads.
    return label;
}

/// What a row says on its right: whose thread, how many prompts, how recent.
std::string row_details(const PromptsPickerState& state, const PromptsPickerRow& row,
                        std::chrono::system_clock::time_point now) {
    const auto& catalog = *state.catalog;
    const auto& node = *row.node;
    const auto& entry = entry_of(catalog, node);
    std::vector<std::string> parts;
    if (starts_thread(node) && !state.current_session.empty()
        && entry.session_id == state.current_session) {
        parts.emplace_back(kCurrent);
    }
    if (row.depth == 0 && !state.current_workspace.empty() && !entry.workspace.empty()
        && entry.workspace != state.current_workspace) {
        parts.push_back(workspace_label(entry.workspace, 24));
    }
    if (row.expandable()) parts.push_back(prompts_label(node.prompt_count));
    // A collapsed thread is as recent as its newest prompt.
    const auto& latest = row.expandable() && !row.expanded ? catalog.records[node.latest] : entry;
    parts.push_back(age_of(latest, now));
    return join(parts);
}

Element render_heading() {
    return hbox({
        text(std::string(kNoCursor)),
        text("\xe2\x94\x80\xe2\x94\x80 other workspaces \xe2\x94\x80\xe2\x94\x80") | color(ColorTextMuted),
        filler(),
    });
}

Element render_row(const PromptsPickerState& state, const PromptsPickerRow& row, bool selected,
                   std::chrono::system_clock::time_point now) {
    const auto& node = *row.node;
    const auto& entry = entry_of(*state.catalog, node);
    // On the highlighted row everything is drawn in black on the fill.
    const auto ink = [&](Color normal) { return selected ? Color{Color::Black} : normal; };

    Color text_color = row.depth == 0 ? Color{ColorText} : Color{ColorTextSecondary};
    if (core::history::is_command_entry(entry)) text_color = ColorPromptCommand;
    if (entry.kind == PromptKind::Draft) text_color = ColorTextMuted;

    Elements cells;
    cells.push_back(text(std::string(selected ? kCursor : kNoCursor)) | color(ink(Color::Default)));
    cells.push_back(text(row.guide) | color(ink(ColorTextMuted)));
    if (row.expandable()) {
        cells.push_back(text(std::string(row.expanded ? kExpanded : kCollapsed))
                        | color(ink(ColorYellowDark)));
    } else if (row.depth == 0) {
        cells.push_back(text(std::string(kLeaf)) | color(ink(ColorTextMuted)));
    }
    if (starts_fork(node, entry)) {
        cells.push_back(text(std::string(kFork)) | color(ink(ColorQuestionCyan)));
    }
    if (entry.kind == PromptKind::Draft) {
        cells.push_back(text(std::string(kDraft)) | color(ink(ColorTextMuted)));
    }
    if (starts_thread(node) && state.bookmarked.contains(entry.session_id)) {
        cells.push_back(text(std::string(kStar)) | color(ink(ColorYellowBright)));
    }
    auto prompt = elided_text(flatten_whitespace(entry.text)) | color(ink(text_color));
    if (row.depth == 0) prompt = prompt | bold;
    cells.push_back(std::move(prompt) | flex);
    if (const auto details = row_details(state, row, now); !details.empty()) {
        cells.push_back(text("  " + details + " ") | color(ink(ColorTextMuted)));
    }

    auto line = hbox(std::move(cells));
    return selected ? line | bgcolor(FillYellowDark) : line;
}

Elements render_list(const PromptsPickerState& state, std::chrono::system_clock::time_point now) {
    const auto& rows = *state.rows;
    const int total = static_cast<int>(rows.size());
    const int start = std::max(0, std::min(state.selected - kListRows / 2, total - kListRows));
    const int end = std::min(start + kListRows, total);

    Elements lines;
    const auto more = [&](std::string_view arrow, int count, std::string_view where) {
        lines.push_back(hbox({
            text(std::format(" {} ", arrow)) | color(ColorYellowDark),
            text(std::format("{} more {}", count, where)) | color(ColorTextMuted) | dim,
        }));
    };
    if (start > 0) more("\xe2\x86\x91", start, "above");
    for (int i = start; i < end; ++i) {
        const auto& row = rows[static_cast<std::size_t>(i)];
        lines.push_back(row.is_heading() ? render_heading()
                                         : render_row(state, row, i == state.selected, now));
    }
    if (end < total) more("\xe2\x86\x93", total - end, "below");
    return lines;
}

/// "follow-up · thread 1a2b3c4d · forked from 9f8e7d6c · 2h ago".
std::string preview_details(const PromptsPickerState& state, const PromptsPickerRow& row,
                            std::chrono::system_clock::time_point now) {
    const auto& node = *row.node;
    const auto& entry = entry_of(*state.catalog, node);
    std::vector<std::string> parts;
    parts.emplace_back(node.role == PromptRole::FollowUp ? "follow-up"
                       : starts_fork(node, entry)        ? "first prompt of a fork"
                                                         : "first prompt");
    if (entry.kind == PromptKind::Draft) parts.emplace_back("draft");
    if (core::history::is_command_entry(entry)) parts.emplace_back("command");
    if (!entry.session_id.empty()) parts.push_back(std::format("thread {}", short_id(entry.session_id)));
    if (!entry.parent_session_id.empty()) {
        parts.push_back(std::format("forked from {}", short_id(entry.parent_session_id)));
    }
    if (!entry.workspace.empty() && entry.workspace != state.current_workspace) {
        parts.push_back(workspace_label(entry.workspace, 32));
    }
    parts.push_back(age_of(entry, now));
    return join(parts);
}

Elements render_preview(const PromptsPickerState& state, std::chrono::system_clock::time_point now) {
    Elements lines;
    const auto* row = selected_row(state);
    if (!row) return lines;
    lines.push_back(hbox({
        text(" PREVIEW ") | color(ColorTextMuted) | bold,
        text(" " + preview_details(state, *row, now)) | color(ColorTextMuted),
    }));
    const auto body = split_lines_view(entry_of(*state.catalog, *row->node).text);
    for (std::size_t i = 0; i < std::min(body.size(), kMaxPreviewLines); ++i) {
        lines.push_back(text("  " + std::string(body[i])) | color(ColorTextSecondary));
    }
    if (body.size() > kMaxPreviewLines) {
        lines.push_back(text(std::format("  \xe2\x80\xa6 {} more line(s)", body.size() - kMaxPreviewLines))
                        | color(ColorTextMuted) | dim);
    }
    return lines;
}

Element render_empty(const PromptsPickerState& state) {
    if (state.bookmarked_only) {
        return vbox({
            text("  No bookmarked thread in the prompt history.") | color(ColorText),
            text("  B bookmarks the thread under the cursor; * lists every thread again.") | dim,
        });
    }
    const bool hidden_only = !state.catalog->records.empty() && !state.show_all;
    return vbox({
        text(hidden_only ? "  Only drafts and slash commands so far." : "  No prompt history yet.")
            | color(ColorText),
        text(hidden_only ? "  Tab lists them." : "  Prompts are saved automatically once you send a message.")
            | dim,
    });
}

Element render_key_hints(const PromptsPickerState& state) {
    return text(std::format(
               " \xe2\x86\x91\xe2\x86\x93 move{0}\xe2\x86\x90\xe2\x86\x92 fold{0}Enter insert{0}"
               "Ctrl+\xe2\x86\xb5 copy{0}Del delete{0}B bookmark{0}* {2}{0}Tab {1} drafts & commands{0}Esc close",
               kSeparator, state.show_all ? "hide" : "show",
               state.bookmarked_only ? "every thread" : "bookmarked only"))
         | color(ColorTextMuted);
}

} // namespace

// ── Public API ──────────────────────────────────────────────────────────────

std::string_view inline_prompts_token(std::string_view draft, std::size_t cursor) {
    constexpr std::string_view command = "/prompts";
    constexpr std::string_view spaces = " \t\r\n";
    if (cursor == 0 || cursor > draft.size()
        || (cursor < draft.size() && !spaces.contains(draft[cursor]))) return {};

    const auto before = draft.substr(0, cursor);
    const auto start = before.find_last_of(spaces) + 1;
    const auto token = before.substr(start);
    if (token.size() < 2 || !command.starts_with(token)) return {};
    if (before.substr(0, start).find_first_not_of(spaces) == std::string_view::npos
        && draft.find_first_not_of(spaces, cursor) == std::string_view::npos) return {};
    return token;
}

void PromptsPickerState::insert_selection(std::string& draft, int& cursor,
                                          std::string_view selection) const {
    const auto end = static_cast<std::size_t>(std::clamp(cursor, 0, static_cast<int>(draft.size())));
    const auto prefix = std::string_view(draft).substr(0, end);
    const auto count = prefix.ends_with(replace_token) ? replace_token.size() : 0;
    draft.replace(end - count, count, selection);
    cursor = static_cast<int>(end - count + selection.size());
}

void open_prompts_picker(PromptsPickerState& state, std::vector<PromptHistoryEntry> records,
                         std::string current_session, std::string current_workspace,
                         std::unordered_set<std::string> bookmarked) {
    state = PromptsPickerState{
        .active = true,
        .bookmarked = std::move(bookmarked),
        .current_session = std::move(current_session),
        .current_workspace = std::move(current_workspace),
    };
    rebuild_catalog(state, std::move(records));
    if (!state.current_session.empty()) {
        for (const auto& root : state.catalog->forest.roots) {
            if (expand_towards(*state.catalog, root, state.current_session, state.expanded)) break;
        }
        rebuild_rows(state);
    }
    state.selected = 0;
    clamp_selection(state);
}

void set_prompts_picker_bookmark(PromptsPickerState& state, const std::string& session_id,
                                 bool bookmarked) {
    if (bookmarked) state.bookmarked.insert(session_id);
    else state.bookmarked.erase(session_id);
    // Listing only the bookmarked threads, an unbookmarked one leaves the list.
    if (state.bookmarked_only) {
        auto records = state.catalog->records;
        rebuild_catalog(state, std::move(records));
    }
}

void reload_prompts_picker(PromptsPickerState& state, std::vector<PromptHistoryEntry> records) {
    // The cursor keeps its place: after a delete, on the prompt that followed.
    rebuild_catalog(state, std::move(records));
}

const PromptHistoryEntry* selected_prompt(const PromptsPickerState& state) {
    const auto* row = selected_row(state);
    return row ? &entry_of(*state.catalog, *row->node) : nullptr;
}

PromptsPickerEventResult handle_prompts_picker_event(PromptsPickerState& state,
                                                     const Event& event) {
    using Action = PromptsPickerAction;
    const auto on_prompt = [&](Action action) {
        PromptsPickerEventResult result{.handled = true};
        if (const auto* row = selected_row(state)) {
            result.action = action;
            result.entry = entry_of(*state.catalog, *row->node);
            result.index = row->node->entry;
        }
        return result;
    };

    if (event == Event::Escape) return {.handled = true, .action = Action::Close};
    if (event == Event::Return) return on_prompt(Action::Use);
    if (is_ctrl_enter_event(event)) return on_prompt(Action::Copy);
    if (event == Event::Backspace || event == Event::Delete) return on_prompt(Action::Delete);
    if (event == Event::Character('b') || event == Event::Character('B')) {
        return on_prompt(Action::ToggleBookmark);
    }

    state.status_message.clear();
    const auto* row = selected_row(state);
    if (event == Event::ArrowUp) {
        step_selection(state, -1);
    } else if (event == Event::ArrowDown) {
        step_selection(state, 1);
    } else if (event == Event::PageUp) {
        page_selection(state, -kListRows);
    } else if (event == Event::PageDown) {
        page_selection(state, kListRows);
    } else if (event == Event::ArrowRight && row && row->expandable()) {
        if (row->expanded) ++state.selected;  // Onto its first follow-up.
        else set_expanded(state, *row, true);
    } else if (event == Event::ArrowLeft && row) {
        if (row->expanded) set_expanded(state, *row, false);
        else if (row->parent_row) state.selected = static_cast<int>(*row->parent_row);
    } else if (event == Event::Character(' ') && row && row->expandable()) {
        set_expanded(state, *row, !row->expanded);
    } else if (event == Event::Character('*')) {
        std::optional<std::size_t> kept;
        if (row) kept = row->node->entry;
        state.bookmarked_only = !state.bookmarked_only;
        auto records = state.catalog->records;
        rebuild_catalog(state, std::move(records));
        if (!kept || !select_entry(state, *kept)) state.selected = 0;
        clamp_selection(state);
    } else if (event == Event::Tab) {
        std::optional<std::size_t> kept;
        if (row) kept = row->node->entry;
        state.show_all = !state.show_all;
        auto records = state.catalog->records;
        rebuild_catalog(state, std::move(records));
        if (kept) static_cast<void>(select_entry(state, *kept));
    }
    return {.handled = true};
}

Element render_prompts_picker(const PromptsPickerState& state,
                              std::chrono::system_clock::time_point now) {
    const auto& forest = state.catalog->forest;
    const auto summary = std::format("  {} thread{}{}{}", forest.roots.size(),
                                     forest.roots.size() == 1 ? "" : "s", kSeparator,
                                     prompts_label(forest.prompt_count));

    Elements children;
    children.push_back(hbox({
        text(" PROMPTS ") | bold | color(Color::Black) | bgcolor(FillYellowBright),
        text(summary) | color(ColorTextSecondary),
        text(state.show_all ? std::format("{}drafts & commands shown", kSeparator) : std::string{})
            | color(ColorTextMuted),
        text(state.bookmarked_only ? std::format("{}{}bookmarked only", kSeparator, kStar) : std::string{})
            | color(ColorYellowBright),
        filler(),
    }));
    children.push_back(separator());
    if (state.rows->empty()) {
        children.push_back(render_empty(state));
    } else {
        children.push_back(vbox(render_list(state, now)));
        children.push_back(separator());
        children.push_back(vbox(render_preview(state, now)));
    }
    if (!state.status_message.empty()) {
        children.push_back(separator());
        children.push_back(text("  " + state.status_message) | color(ColorQuestionCyan));
    }
    children.push_back(filler());
    children.push_back(separator());
    children.push_back(render_key_hints(state));

    return vbox(std::move(children)) | UiBorder(ColorYellowBright) | size(HEIGHT, GREATER_THAN, 20);
}

} // namespace tui
