#include "MouseWheel.hpp"

#include <ftxui/component/mouse.hpp>

namespace tui {

int wheel_direction(ftxui::Event event) {
    if (!event.is_mouse()) {
        return 0;
    }
    switch (event.mouse().button) {
        case ftxui::Mouse::WheelUp:   return -1;
        case ftxui::Mouse::WheelDown: return 1;
        default:                      return 0;
    }
}

bool WheelStepGate::admit(int direction, Clock::time_point now) {
    const bool new_gesture = !last_notch_.has_value()
        || direction != direction_
        || now - *last_notch_ > kGestureGap;
    last_notch_ = now;
    direction_ = direction;
    return new_gesture;
}

} // namespace tui
