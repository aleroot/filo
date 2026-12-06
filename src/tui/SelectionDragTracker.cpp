#include "SelectionDragTracker.hpp"

namespace tui {

void SelectionDragTracker::observe(ftxui::Event event) {
    if (!event.is_mouse()) {
        return;
    }
    const auto& mouse = event.mouse();
    if (mouse.button != ftxui::Mouse::Left) {
        return;
    }

    switch (mouse.motion) {
        case ftxui::Mouse::Pressed:
            pressed_ = true;
            dragged_ = false;
            press_x_ = mouse.x;
            press_y_ = mouse.y;
            break;
        case ftxui::Mouse::Moved:
            // A move is only part of a drag while the button is down; the
            // terminal reports bare motion with no button at all.
            if (pressed_ && (mouse.x != press_x_ || mouse.y != press_y_)) {
                dragged_ = true;
            }
            break;
        case ftxui::Mouse::Released:
            pressed_ = false;
            break;
    }
}

} // namespace tui
