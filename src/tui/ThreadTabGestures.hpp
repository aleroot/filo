#pragma once

// Mouse gestures on the banner's thread tabs, and the small menu a right-click
// opens under a tab. Pure state and event handling; MainApp wires the actions.

#include <chrono>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <ftxui/component/event.hpp>
#include <ftxui/component/mouse.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/box.hpp>

namespace tui {

enum class ThreadTabGesture {
    None,
    Select,  ///< A plain click: show the tab.
    Rename,  ///< A double-click or an Option-click: edit its name in place.
    Menu,    ///< A right-click or a Ctrl-click (macOS): open the tab menu.
};

/// Terminals report presses, never double-clicks: two left presses on the
/// same cell of the same tab within kDoubleClickWindow make one. Only a tab
/// that was already showing at the first press is renamed: clicking a hidden
/// tab, then clicking it again because it seemed slow, just shows it.
class ThreadTabClickTracker {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr auto kDoubleClickWindow = std::chrono::milliseconds(400);

    /// The gesture a press on the tab of @p session_id makes; @p active is
    /// true when that tab is the one showing.
    [[nodiscard]] ThreadTabGesture press(std::string_view session_id,
                                         bool active,
                                         const ftxui::Mouse& mouse,
                                         Clock::time_point now);

    /// A press anywhere else: the next press on a tab starts over.
    void forget() { last_press_.reset(); }

private:
    std::string last_session_id_;
    int last_x_ = 0;
    int last_y_ = 0;
    std::optional<Clock::time_point> last_press_;
};

enum class ThreadTabMenuAction { Rename, Bookmark, Close };

struct ThreadTabMenuItem {
    ThreadTabMenuAction action = ThreadTabMenuAction::Rename;
    std::string label;
    /// The letter that picks the item (shown at the right of its row).
    char key = 'r';
    bool enabled = true;
    /// Why a disabled item is disabled, shown in place of its key.
    std::string note = {};
};

struct ThreadTabMenuState {
    bool active = false;
    std::string session_id;
    std::vector<ThreadTabMenuItem> items;
    int selected = 0;
};

/// Opens the menu of the tab of @p session_id: Rename, Bookmark (or Remove
/// bookmark when @p bookmarked) and Close, disabled with @p close_blocked as
/// its note when closing would be refused.
void open_thread_tab_menu(ThreadTabMenuState& state,
                          std::string session_id,
                          bool bookmarked,
                          std::optional<std::string> close_blocked);

struct ThreadTabMenuEventResult {
    /// False only for a press outside the menu: it closes the menu and goes
    /// on to whatever was clicked.
    bool consumed = true;
    std::optional<ThreadTabMenuAction> chosen = std::nullopt;
};

/// One event while the menu is open. Keys: Up/Down, Enter, the item letters,
/// Esc. Mouse: hovering a row selects it, a press on it picks it, a press
/// outside @p menu_box closes the menu. Every other key is swallowed.
[[nodiscard]] ThreadTabMenuEventResult handle_thread_tab_menu_event(
    ThreadTabMenuState& state,
    const ftxui::Event& event,
    const ftxui::Box& menu_box,
    const std::vector<ftxui::Box>& row_boxes);

/// The menu panel; @p row_boxes receives where each item was drawn.
[[nodiscard]] ftxui::Element render_thread_tab_menu(const ThreadTabMenuState& state,
                                                    std::vector<ftxui::Box>* row_boxes);

} // namespace tui
