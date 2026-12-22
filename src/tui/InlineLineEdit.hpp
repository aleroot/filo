#pragma once

#include <cstddef>
#include <string>

#include <ftxui/component/event.hpp>
#include <ftxui/dom/elements.hpp>

namespace tui {

/// The longest thread name the rename fields accept, in bytes.
inline constexpr std::size_t kThreadNameMaxBytes = 64;

/// A one-line text field drawn inside another element (a thread tab, a picker
/// row). It owns no focus: the caller routes keys to it while it is open. The
/// cursor is a byte offset that always sits on a UTF-8 code point boundary.
struct InlineLineEdit {
    std::string text;
    std::size_t cursor = 0;
    /// Set when the field opens: the first character typed replaces the whole
    /// text, Left/Right drop the selection at its start/end.
    bool selected_all = false;
    std::size_t max_bytes = kThreadNameMaxBytes;
};

/// Opens a field on @p initial with all of it selected and the cursor at its
/// end. Typing stops at @p max_bytes, or at the size of a longer @p initial.
[[nodiscard]] InlineLineEdit begin_inline_edit(std::string initial,
                                               std::size_t max_bytes = kThreadNameMaxBytes);

enum class InlineEditResult {
    Ignored,  ///< Not a key the field uses.
    Edited,   ///< Text, cursor or selection changed (or the key was a no-op).
    Commit,   ///< Enter.
    Cancel,   ///< Esc or Ctrl+C.
};

/// Applies one key: characters (any UTF-8, never control characters),
/// Backspace/Delete, Left/Right, Home/End and Ctrl+A/E, Ctrl+U/K/W.
[[nodiscard]] InlineEditResult handle_inline_edit_event(InlineLineEdit& edit,
                                                        const ftxui::Event& event);

/// Moves the cursor to the character drawn at @p column (0 = the field's
/// first cell) of the field as render_inline_edit draws it @p width columns
/// wide, dropping the selection: a click in the field.
void place_inline_edit_cursor(InlineLineEdit& edit, int column, int width);

/// How the selection and the cursor cell are marked. The default inverts
/// them, which reads well only on the terminal's own background.
struct InlineEditStyle {
    ftxui::Decorator selection = ftxui::inverted;
    ftxui::Decorator cursor = ftxui::inverted;
};

/// The field @p width columns wide: the selection or the cursor cell marked
/// by @p style, the text scrolled so the cursor stays visible. The text's
/// colours come from the caller.
[[nodiscard]] ftxui::Element render_inline_edit(const InlineLineEdit& edit,
                                                int width,
                                                const InlineEditStyle& style = {});

} // namespace tui
