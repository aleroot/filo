#include "ThreadTabGestures.hpp"

#include "TuiTheme.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <utility>

namespace tui {

ThreadTabGesture ThreadTabClickTracker::press(std::string_view session_id,
                                              bool active,
                                              const ftxui::Mouse& mouse,
                                              Clock::time_point now) {
    using ftxui::Mouse;
    if (mouse.motion != Mouse::Pressed) return ThreadTabGesture::None;
    const bool left = mouse.button == Mouse::Left;
    if (mouse.button == Mouse::Right || (left && mouse.control)) {
        last_press_.reset();
        return ThreadTabGesture::Menu;
    }
    if (!left) return ThreadTabGesture::None;
    if (mouse.meta) {
        last_press_.reset();
        return ThreadTabGesture::Rename;
    }
    if (!active) {
        // A press that switches tabs never starts a double-click.
        last_press_.reset();
        return ThreadTabGesture::Select;
    }
    if (last_press_ && last_session_id_ == session_id && now - *last_press_ <= kDoubleClickWindow
        && std::abs(mouse.x - last_x_) <= 1 && mouse.y == last_y_) {
        last_press_.reset();
        return ThreadTabGesture::Rename;
    }
    last_session_id_ = std::string(session_id);
    last_x_ = mouse.x;
    last_y_ = mouse.y;
    last_press_ = now;
    return ThreadTabGesture::Select;
}

void open_thread_tab_menu(ThreadTabMenuState& state,
                          std::string session_id,
                          bool bookmarked,
                          std::optional<std::string> close_blocked) {
    state = ThreadTabMenuState{
        .active = true,
        .session_id = std::move(session_id),
        .items = {
            {.action = ThreadTabMenuAction::Rename, .label = "Rename", .key = 'r'},
            {.action = ThreadTabMenuAction::Bookmark,
             .label = bookmarked ? "Remove bookmark" : "Bookmark",
             .key = 'b'},
            {.action = ThreadTabMenuAction::Close,
             .label = "Close",
             .key = 'c',
             .enabled = !close_blocked.has_value(),
             .note = close_blocked.value_or(std::string{})},
        },
        .selected = 0,
    };
}

namespace {

[[nodiscard]] ThreadTabMenuEventResult choose(ThreadTabMenuState& state, int index) {
    if (index < 0 || index >= static_cast<int>(state.items.size())) return {};
    const auto& item = state.items[static_cast<std::size_t>(index)];
    if (!item.enabled) return {};
    state.selected = index;
    const auto action = item.action;
    state.active = false;
    return {.consumed = true, .chosen = action};
}

[[nodiscard]] int row_at(const std::vector<ftxui::Box>& row_boxes, int x, int y) {
    for (std::size_t i = 0; i < row_boxes.size(); ++i) {
        if (row_boxes[i].Contain(x, y)) return static_cast<int>(i);
    }
    return -1;
}

} // namespace

ThreadTabMenuEventResult handle_thread_tab_menu_event(ThreadTabMenuState& state,
                                                      const ftxui::Event& event,
                                                      const ftxui::Box& menu_box,
                                                      const std::vector<ftxui::Box>& row_boxes) {
    using ftxui::Event;
    using ftxui::Mouse;
    if (!state.active) return {.consumed = false};
    const int count = static_cast<int>(state.items.size());

    if (event.is_mouse()) {
        const auto mouse = ftxui::Event(event).mouse();
        const bool press = mouse.motion == Mouse::Pressed
            && (mouse.button == Mouse::Left || mouse.button == Mouse::Right
                || mouse.button == Mouse::Middle);
        if (!menu_box.Contain(mouse.x, mouse.y)) {
            if (!press) return {.consumed = false};
            state.active = false;
            return {.consumed = false};
        }
        const int row = row_at(row_boxes, mouse.x, mouse.y);
        if (row >= 0 && mouse.motion == Mouse::Moved) state.selected = row;
        if (row >= 0 && press && mouse.button == Mouse::Left) return choose(state, row);
        return {};
    }

    if (event == Event::Escape) {
        state.active = false;
        return {};
    }
    if (count > 0 && (event == Event::ArrowUp || event == Event::ArrowDown)) {
        const int step = event == Event::ArrowUp ? count - 1 : 1;
        int next = std::clamp(state.selected, 0, count - 1);
        for (int tries = 0; tries < count; ++tries) {
            next = (next + step) % count;
            if (state.items[static_cast<std::size_t>(next)].enabled) break;
        }
        state.selected = next;
        return {};
    }
    if (event == Event::Return) return choose(state, state.selected);
    if (event.is_character() && event.character().size() == 1) {
        const auto typed = static_cast<char>(
            std::tolower(static_cast<unsigned char>(event.character()[0])));
        for (int i = 0; i < count; ++i) {
            if (state.items[static_cast<std::size_t>(i)].key == typed) return choose(state, i);
        }
    }
    return {};
}

ftxui::Element render_thread_tab_menu(const ThreadTabMenuState& state,
                                      std::vector<ftxui::Box>* row_boxes) {
    using namespace ftxui;
    if (row_boxes) {
        row_boxes->assign(state.items.size(), Box{});
    }
    Elements rows;
    for (std::size_t i = 0; i < state.items.size(); ++i) {
        const auto& item = state.items[i];
        const bool selected = static_cast<int>(i) == state.selected;
        const std::string trailing = item.enabled
            ? std::string(1, static_cast<char>(std::toupper(static_cast<unsigned char>(item.key))))
            : item.note;
        const bool highlighted = selected && item.enabled;
        const Color label_color = !item.enabled ? static_cast<Color>(ColorTextMuted)
                                : highlighted   ? Color::Black
                                                : static_cast<Color>(ColorText);
        const Color trailing_color = highlighted ? Color::Black
                                                 : static_cast<Color>(ColorTextMuted);
        auto row = hbox({
            text(" " + item.label + " ") | color(label_color),
            filler(),
            text(" " + trailing + " ") | color(trailing_color),
        });
        if (highlighted) {
            row = std::move(row) | bgcolor(FillYellowDark) | bold;
        }
        if (row_boxes) {
            row = std::move(row) | reflect((*row_boxes)[i]);
        }
        rows.push_back(std::move(row));
    }
    rows.push_back(separator() | color(graphic(ColorYellowDark)));
    rows.push_back(text(" \u2191\u2193 Enter \u00b7 Esc ") | color(ColorTextMuted));
    return vbox(std::move(rows)) | UiBorder(ColorYellowDark);
}

} // namespace tui
