#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace core::utils::utf8 {

/// Writes the UTF-8 encoding of @p code_point (at most U+10FFFF) to @p out and
/// returns its length, 1 to 4 bytes. Validating the code point is the caller's
/// job: surrogates are encoded as given.
[[nodiscard]] constexpr std::size_t encode(char32_t code_point, char out[4]) noexcept {
    if (code_point < 0x80) {
        out[0] = static_cast<char>(code_point);
        return 1;
    }
    if (code_point < 0x800) {
        out[0] = static_cast<char>(0xC0 | (code_point >> 6));
        out[1] = static_cast<char>(0x80 | (code_point & 0x3F));
        return 2;
    }
    if (code_point < 0x10000) {
        out[0] = static_cast<char>(0xE0 | (code_point >> 12));
        out[1] = static_cast<char>(0x80 | ((code_point >> 6) & 0x3F));
        out[2] = static_cast<char>(0x80 | (code_point & 0x3F));
        return 3;
    }
    out[0] = static_cast<char>(0xF0 | (code_point >> 18));
    out[1] = static_cast<char>(0x80 | ((code_point >> 12) & 0x3F));
    out[2] = static_cast<char>(0x80 | ((code_point >> 6) & 0x3F));
    out[3] = static_cast<char>(0x80 | (code_point & 0x3F));
    return 4;
}

/// Appends the UTF-8 encoding of @p code_point to @p out; see @ref encode.
inline void append(std::string& out, char32_t code_point) {
    char bytes[4];
    out.append(bytes, encode(code_point, bytes));
}

/// Whether @p byte continues a character instead of starting one.
[[nodiscard]] constexpr bool is_continuation(char byte) noexcept {
    return (static_cast<unsigned char>(byte) & 0xC0U) == 0x80U;
}

/// Stands for what @ref keep_start and @ref keep_end cut off.
inline constexpr std::string_view kCutMark = "[... cut ...]";

/// The start of @p text, cut between characters and marked, in at most
/// @p max_bytes (which must hold the mark); all of it when it fits.
[[nodiscard]] inline std::string keep_start(std::string_view text, std::size_t max_bytes) {
    if (text.size() <= max_bytes) return std::string(text);
    std::size_t end = max_bytes - kCutMark.size();
    while (end > 0 && is_continuation(text[end])) --end;
    std::string out(text.substr(0, end));
    out += kCutMark;
    return out;
}

/// The end of @p text, as @ref keep_start keeps its start.
[[nodiscard]] inline std::string keep_end(std::string_view text, std::size_t max_bytes) {
    if (text.size() <= max_bytes) return std::string(text);
    std::size_t start = text.size() - (max_bytes - kCutMark.size());
    while (start < text.size() && is_continuation(text[start])) ++start;
    std::string out(kCutMark);
    out += text.substr(start);
    return out;
}

} // namespace core::utils::utf8
