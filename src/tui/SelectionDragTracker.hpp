#pragma once

#include <ftxui/component/event.hpp>

namespace tui {

/// Tracks whether a left-button press turned into a drag.
///
/// FTXUI finalises a selection on every left release, including one that never
/// moved: the cell under the pointer becomes a one-cell selection whose text is
/// exactly the character that cell shows. Copying whatever the selection
/// reports would therefore put a single letter into the clipboard on every
/// plain click, so only a press the pointer actually left is a selection.
///
/// Feed it every event the UI thread dispatches; `dragged()` then answers
/// whether the selection FTXUI just finalised came from a drag. It stays true
/// after the release on purpose: the selection-change callback runs once the
/// release has already been dispatched.
class SelectionDragTracker {
public:
    void observe(ftxui::Event event);

    /// True once the pointer left the cell it was pressed on.
    [[nodiscard]] bool dragged() const { return dragged_; }

private:
    bool pressed_ = false;
    bool dragged_ = false;
    int press_x_ = 0;
    int press_y_ = 0;
};

} // namespace tui
