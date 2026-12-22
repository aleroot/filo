#include "InlineLineEdit.hpp"

#include "KeyInput.hpp"

#include <algorithm>
#include <string_view>
#include <utility>

#include <ftxui/screen/string.hpp>

namespace tui {
namespace {

[[nodiscard]] bool is_continuation(char byte) {
    return (static_cast<unsigned char>(byte) & 0b1100'0000) == 0b1000'0000;
}

[[nodiscard]] std::size_t next_boundary(std::string_view text, std::size_t at) {
    if (at >= text.size()) return text.size();
    ++at;
    while (at < text.size() && is_continuation(text[at])) ++at;
    return at;
}

[[nodiscard]] std::size_t previous_boundary(std::string_view text, std::size_t at) {
    if (at == 0) return 0;
    --at;
    while (at > 0 && is_continuation(text[at])) --at;
    return at;
}

[[nodiscard]] bool is_insertable(std::string_view typed) {
    return !typed.empty() && std::ranges::none_of(typed, [](char byte) {
        const auto value = static_cast<unsigned char>(byte);
        return value < 0x20 || value == 0x7f;
    });
}

[[nodiscard]] bool is_space(char byte) { return byte == ' ' || byte == '\t'; }

void erase_range(InlineLineEdit& edit, std::size_t begin, std::size_t end) {
    edit.text.erase(begin, end - begin);
    edit.cursor = begin;
}

// Drops the selection, removing the text it covers. True when there was one.
bool erase_selection(InlineLineEdit& edit) {
    if (!edit.selected_all) return false;
    edit.selected_all = false;
    edit.text.clear();
    edit.cursor = 0;
    return true;
}

} // namespace

InlineLineEdit begin_inline_edit(std::string initial, std::size_t max_bytes) {
    // A longer name is kept whole: opening the field must not shorten it.
    const std::size_t limit = std::max(max_bytes, initial.size());
    InlineLineEdit edit{
        .text = std::move(initial),
        .cursor = 0,
        .selected_all = false,
        .max_bytes = limit,
    };
    edit.cursor = edit.text.size();
    edit.selected_all = !edit.text.empty();
    return edit;
}

InlineEditResult handle_inline_edit_event(InlineLineEdit& edit, const ftxui::Event& event) {
    using ftxui::Event;
    if (event == Event::Return) return InlineEditResult::Commit;
    if (event == Event::Escape || is_ctrl_c_event(event)) return InlineEditResult::Cancel;

    if (const std::string typed = event.is_character() ? event.character() : std::string{};
        is_insertable(typed)) {
        const std::size_t kept = edit.selected_all ? 0 : edit.text.size();
        if (kept + typed.size() > edit.max_bytes) return InlineEditResult::Edited;
        erase_selection(edit);
        edit.text.insert(edit.cursor, typed);
        edit.cursor += typed.size();
        return InlineEditResult::Edited;
    }
    if (event == Event::Backspace) {
        if (!erase_selection(edit) && edit.cursor > 0) {
            erase_range(edit, previous_boundary(edit.text, edit.cursor), edit.cursor);
        }
        return InlineEditResult::Edited;
    }
    if (event == Event::Delete) {
        if (!erase_selection(edit) && edit.cursor < edit.text.size()) {
            const auto end = next_boundary(edit.text, edit.cursor);
            edit.text.erase(edit.cursor, end - edit.cursor);
        }
        return InlineEditResult::Edited;
    }
    if (event == Event::ArrowLeft) {
        if (std::exchange(edit.selected_all, false)) {
            edit.cursor = 0;
        } else {
            edit.cursor = previous_boundary(edit.text, edit.cursor);
        }
        return InlineEditResult::Edited;
    }
    if (event == Event::ArrowRight) {
        if (std::exchange(edit.selected_all, false)) {
            edit.cursor = edit.text.size();
        } else {
            edit.cursor = next_boundary(edit.text, edit.cursor);
        }
        return InlineEditResult::Edited;
    }
    if (event == Event::Home || event == Event::CtrlA) {
        edit.selected_all = false;
        edit.cursor = 0;
        return InlineEditResult::Edited;
    }
    if (event == Event::End || event == Event::CtrlE) {
        edit.selected_all = false;
        edit.cursor = edit.text.size();
        return InlineEditResult::Edited;
    }
    if (event == Event::CtrlU) {
        if (!erase_selection(edit)) erase_range(edit, 0, edit.cursor);
        return InlineEditResult::Edited;
    }
    if (event == Event::CtrlK) {
        if (!erase_selection(edit)) edit.text.erase(edit.cursor);
        return InlineEditResult::Edited;
    }
    if (event == Event::CtrlW) {
        if (!erase_selection(edit)) {
            std::size_t begin = edit.cursor;
            while (begin > 0 && is_space(edit.text[begin - 1])) --begin;
            while (begin > 0 && !is_space(edit.text[begin - 1])) {
                begin = previous_boundary(edit.text, begin);
            }
            erase_range(edit, begin, edit.cursor);
        }
        return InlineEditResult::Edited;
    }
    return InlineEditResult::Ignored;
}

namespace {

// The first byte drawn: the field scrolls right until the text before the
// cursor and the cursor cell fit. A selection is drawn from the start.
[[nodiscard]] std::size_t first_visible_byte(const InlineLineEdit& edit, int width) {
    if (edit.selected_all) return 0;
    const std::string_view text_view = edit.text;
    // The cursor cell is as wide as the character under it (a space at the end).
    const int cursor_cells = edit.cursor < text_view.size()
        ? std::max(1, ftxui::string_width(std::string(text_view.substr(
              edit.cursor, next_boundary(text_view, edit.cursor) - edit.cursor))))
        : 1;
    std::size_t start = 0;
    while (start < edit.cursor
           && ftxui::string_width(std::string(text_view.substr(start, edit.cursor - start)))
                  > width - cursor_cells) {
        start = next_boundary(text_view, start);
    }
    return start;
}

} // namespace

void place_inline_edit_cursor(InlineLineEdit& edit, int column, int width) {
    const std::string_view text_view = edit.text;
    std::size_t at = first_visible_byte(edit, std::max(width, 1));
    edit.selected_all = false;
    int used = 0;
    while (at < text_view.size()) {
        const std::size_t next = next_boundary(text_view, at);
        const int cells = ftxui::string_width(std::string(text_view.substr(at, next - at)));
        if (used + cells > std::max(column, 0)) break;
        used += cells;
        at = next;
    }
    edit.cursor = at;
}

ftxui::Element render_inline_edit(const InlineLineEdit& edit,
                                  int width,
                                  const InlineEditStyle& style) {
    using namespace ftxui;
    const std::string_view text_view = edit.text;
    width = std::max(width, 1);
    if (edit.selected_all) {
        return hbox({text(edit.text) | style.selection}) | size(WIDTH, EQUAL, width);
    }
    const std::size_t start = first_visible_byte(edit, width);
    const std::size_t cursor_end = next_boundary(text_view, edit.cursor);
    const std::string under_cursor = edit.cursor < edit.text.size()
        ? std::string(text_view.substr(edit.cursor, cursor_end - edit.cursor))
        : std::string(" ");
    return hbox({
        text(std::string(text_view.substr(start, edit.cursor - start))),
        text(under_cursor) | style.cursor,
        // Only the text after the cursor gives way, so the cursor is drawn
        // where place_inline_edit_cursor expects it.
        text(std::string(text_view.substr(std::min(cursor_end, edit.text.size())))) | flex_shrink,
    }) | size(WIDTH, EQUAL, width);
}

} // namespace tui
