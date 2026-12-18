#pragma once

#include <chrono>
#include <optional>

#include <ftxui/component/event.hpp>

namespace tui {

/// -1 for a wheel notch up, +1 for one down, 0 for any other event.
[[nodiscard]] int wheel_direction(ftxui::Event event);

/// Turns a wheel gesture into one step. A trackpad swipe or a Magic Mouse
/// flick delivers dozens of notches, then keeps sending them while momentum
/// fades, and the terminal reports none of that phase: stepping on each notch
/// would race through a list. The gate admits the first notch of a gesture
/// only. A gesture ends after kGestureGap without notches, or when the
/// direction reverses.
class WheelStepGate {
public:
    using Clock = std::chrono::steady_clock;

    /// Measured on a MacBook trackpad in Terminal.app: notches within a swipe
    /// came at most 100 ms apart, and the last ones of a fading momentum tail
    /// up to 150 ms apart.
    static constexpr auto kGestureGap = std::chrono::milliseconds(250);

    /// Whether the notch in @p direction arriving at @p now starts a gesture.
    [[nodiscard]] bool admit(int direction, Clock::time_point now);

private:
    std::optional<Clock::time_point> last_notch_;
    int direction_ = 0;
};

} // namespace tui
