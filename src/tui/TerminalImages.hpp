#pragma once

#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/box.hpp>
#include <ftxui/screen/screen.hpp>

#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace tui {

struct DocumentImage;

/// How the terminal draws a picture at its own resolution. Without one, the
/// document pane draws pictures with half-block characters, two coloured dots
/// a cell, which any colour terminal shows (Terminal.app included).
enum class TerminalImageProtocol {
    none,
    /// kitty's graphics protocol with Unicode placeholders (kitty, Ghostty):
    /// the picture is sent once and its cells are ordinary text.
    kitty,
    /// iTerm2's inline images (iTerm2, WezTerm): the picture is painted over
    /// its cells and sent again whenever they were drawn over.
    iterm2,
};

/// The protocol of the terminal @p env (a getenv) describes. Only terminals
/// that say who they are get one; tmux and screen get none, since they pass
/// such escapes on only when configured to. kitty's needs @p true_color:
/// a placeholder's colour carries the picture's id. FILO_TERMINAL_IMAGES =
/// blocks | kitty | iterm2 overrides the guess.
[[nodiscard]] TerminalImageProtocol detect_terminal_image_protocol(
    const std::function<std::optional<std::string>(const char*)>& env, bool true_color);

/// Set by the TUI at startup; none, the default, keeps half blocks.
void set_terminal_image_protocol(TerminalImageProtocol protocol) noexcept;
[[nodiscard]] TerminalImageProtocol terminal_image_protocol() noexcept;

/// A character cell in pixels; zeros when the terminal does not say.
struct CellPixelSize {
    int width = 0;
    int height = 0;
};

/// From TIOCGWINSZ on stdout.
[[nodiscard]] CellPixelSize query_cell_pixel_size();

/// The frame's root. Every picture is first drawn in half blocks; once the
/// whole frame is drawn, the cells of a picture that nothing covers are
/// handed to the protocol. With iTerm2's, a picture anything covers stays in
/// half blocks. Only the UI thread renders it.
[[nodiscard]] ftxui::Element with_terminal_images(
    ftxui::Element root, std::function<CellPixelSize()> cell_size = query_cell_pixel_size);

/// The terminal was lent to another program (an editor, a login, Ctrl+Z) and
/// may have lost what it was sent: send every picture again. Any thread.
void forget_terminal_images() noexcept;

/// @p body, then forget_terminal_images(): for App::WithRestoredIO.
[[nodiscard]] std::function<void()> lending_terminal(std::function<void()> body);

/// Escapes that free the pictures the terminal still keeps, to write once
/// the last frame is drawn. Empty when there are none.
[[nodiscard]] std::string release_terminal_images();

/// For a picture node: @p draw_blocks draws @p image in half blocks inside
/// @p box; inside with_terminal_images, under a protocol, the picture is also
/// offered to it.
void draw_picture(ftxui::Screen& screen, const ftxui::Box& box,
                  const std::shared_ptr<const DocumentImage>& image,
                  const std::function<void()>& draw_blocks);

} // namespace tui
