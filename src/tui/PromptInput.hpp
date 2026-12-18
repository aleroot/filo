#pragma once

#include <cstddef>
#include <functional>
#include <string_view>
#include <vector>

#include <ftxui/component/component.hpp>
#include <ftxui/component/component_options.hpp>
#include <ftxui/dom/elements.hpp>

namespace tui {

/// A stretch of the input drawn with @p style. Styles may change colours and
/// attributes but never the text, so every glyph keeps its cell and the cursor
/// and mouse mapping stay those of the plain text.
struct PromptInputSpan {
    std::size_t begin = 0;  ///< byte offset into the content
    std::size_t end = 0;    ///< one past the last byte
    ftxui::Decorator style;
};

/// Supplies the spans for @p content with the cursor at @p cursor. Called on
/// every frame, so it should memoize. Spans may come in any order; one that
/// overlaps an earlier span is dropped.
using PromptInputStyler =
    std::function<std::vector<PromptInputSpan>(std::string_view content, std::size_t cursor)>;

/// The most text rows the input may show before it scrolls. Asked on every
/// frame, so the cap can follow the terminal size and live settings.
using PromptInputMaxLines = std::function<int()>;

/// The wheel turned over the input with no draft rows left to scroll that
/// way: @p direction is -1 for up, +1 for down. Returns whether it used the
/// notch; an unused one is left to whatever sits behind the input.
using PromptInputOverscroll = std::function<bool(int direction)>;

/// Text rows the main prompt may grow to on a terminal @p terminal_rows tall
/// when the whole prompt box (text plus kPromptBoxChromeRows) may take
/// @p height_percent of it. Never less than kPromptInputMinVisibleLines and
/// never so many that kPromptInputReservedRows no longer fit, the latter
/// winning on a terminal too short for both; always at least 1.
[[nodiscard]] int prompt_input_max_visible_lines(int terminal_rows, int height_percent);

/// @p max_lines unset caps the input at kPromptInputMaxVisibleLines rows.
/// The wheel over the input scrolls a draft taller than the cap one row per
/// notch, then hands further notches to @p overscroll.
ftxui::Component PromptInput(ftxui::StringRef content,
                             ftxui::StringRef placeholder,
                             ftxui::InputOption option = {},
                             PromptInputStyler styler = {},
                             PromptInputMaxLines max_lines = {},
                             PromptInputOverscroll overscroll = {});

} // namespace tui
