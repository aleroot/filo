#pragma once

#include "Conversation.hpp"

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace tui {

std::string to_lower_ascii(std::string_view input);
std::string_view trim_ascii(std::string_view input);
std::string compact_single_line(std::string_view input, std::size_t max_len = 96);
bool visibility_setting_enabled(std::string_view value, bool fallback = true);

bool starts_with_line_break(std::string_view text);
bool ends_with_line_break(std::string_view text);

std::string normalize_newlines(std::string input);
/// @p input made safe to draw: CR and CRLF become LF, other control bytes
/// but tab are dropped, and so is every byte of malformed UTF-8. On terminals
/// with the Apple Terminal width quirk the emoji presentation selectors are
/// removed as well (see set_apple_terminal_widths).
std::string sanitize_terminal_text(std::string_view input);

/// macOS Terminal.app draws a base+U+FE0F sequence two cells wide but advances
/// the cursor by the base's width alone: it treats the variation selector as
/// zero-width and never widens the base (fish-shell#8276). ftxui models the
/// sequence as two cells, so everything drawn after such an emoji lands one
/// column off and box borders stagger per line. Detected once at startup.
void set_apple_terminal_widths(bool enabled) noexcept;
bool apple_terminal_widths() noexcept;
[[nodiscard]] bool detect_apple_terminal_widths(
    const std::function<std::optional<std::string>(const char*)>& env);

/// Removes U+FE0F (emoji presentation selector) codepoints, leaving every
/// other byte untouched.
[[nodiscard]] std::string strip_emoji_presentation(std::string_view input);
/// Display-only rewrite of @p input for the host terminal: U+FE0F removed when
/// apple_terminal_widths(), an exact copy otherwise. Stored and session text is
/// never rewritten, so copy and replay keep the provider's exact bytes.
[[nodiscard]] std::string display_text(std::string_view input);
/// display_text without a copy when no rewrite is needed: the result views
/// @p input unless the quirk applies, in which case it views @p scratch.
[[nodiscard]] std::string_view display_text_view(std::string_view input,
                                                 std::string& scratch);
bool erase_last_utf8_codepoint(std::string& text);

std::string flatten_whitespace(std::string_view input);
std::string search_role_label(MessageType type);
std::string search_text_for_message(const UiMessage& msg);
std::string build_search_snippet(std::string_view text,
                                 std::size_t match_pos,
                                 std::size_t query_len);

} // namespace tui
