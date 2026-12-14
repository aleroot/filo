#pragma once

#include "AsciiUtils.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace core::utils::str {

class CaseInsensitiveAsciiSearcher {
public:
    explicit CaseInsensitiveAsciiSearcher(std::string_view needle)
        : needle_(needle) {
        skip_.fill(needle_.size());
        for (std::size_t i = 0; i + 1 < needle_.size(); ++i) {
            skip_[folded_index(needle_[i])] = needle_.size() - i - 1;
        }
    }

    [[nodiscard]] std::size_t find(std::string_view haystack,
                                   std::size_t from = 0) const noexcept {
        if (needle_.empty()) return std::min(from, haystack.size());
        if (from >= haystack.size() || needle_.size() > haystack.size() - from) {
            return std::string_view::npos;
        }

        if (needle_.size() == 1) {
            const auto wanted = folded_index(needle_.front());
            for (std::size_t i = from; i < haystack.size(); ++i) {
                if (folded_index(haystack[i]) == wanted) return i;
            }
            return std::string_view::npos;
        }

        const std::size_t last_start = haystack.size() - needle_.size();
        for (std::size_t start = from; start <= last_start;) {
            std::size_t index = needle_.size();
            while (index > 0
                   && core::utils::ascii::to_lower(haystack[start + index - 1])
                       == core::utils::ascii::to_lower(needle_[index - 1])) {
                --index;
            }
            if (index == 0) return start;
            start += skip_[folded_index(haystack[start + needle_.size() - 1])];
        }
        return std::string_view::npos;
    }

private:
    [[nodiscard]] static constexpr unsigned char folded_index(char ch) noexcept {
        return static_cast<unsigned char>(core::utils::ascii::to_lower(ch));
    }

    std::string_view needle_;
    std::array<std::size_t, 256> skip_{};
};

[[nodiscard]] inline std::string to_lower_ascii_copy(std::string_view value) {
    std::string out(value);
    std::ranges::transform(
        out,
        out.begin(),
        [](char ch) { return core::utils::ascii::to_lower(ch); });
    return out;
}

[[nodiscard]] inline std::string_view trim_ascii_view(std::string_view value) {
    while (!value.empty()
           && core::utils::ascii::is_space(
               static_cast<unsigned char>(value.front()))) {
        value.remove_prefix(1);
    }
    while (!value.empty()
           && core::utils::ascii::is_space(
               static_cast<unsigned char>(value.back()))) {
        value.remove_suffix(1);
    }
    return value;
}

[[nodiscard]] inline std::string trim_ascii_copy(std::string_view value) {
    return std::string(trim_ascii_view(value));
}

/// At most @p max_chars characters of @p text on one line: runs of white
/// space become one space, and a longer text is cut on a character boundary
/// (UTF-8) and ends in `…`, which counts as one of the @p max_chars.
[[nodiscard]] inline std::string one_line(std::string_view text, std::size_t max_chars) {
    std::string out;
    std::size_t chars = 0;
    std::size_t last_fit = 0;  // bytes of out holding max_chars - 1 characters
    bool space = false;
    for (const char c : text) {
        if (core::utils::ascii::is_space(static_cast<unsigned char>(c))) {
            space = !out.empty();
            continue;
        }
        if ((static_cast<unsigned char>(c) & 0xC0U) != 0x80U) {  // a new character
            const std::size_t adding = space ? 2 : 1;
            for (std::size_t i = 0; i < adding; ++i) {
                if (chars + 1 == max_chars) last_fit = out.size();
                if (++chars > max_chars) {
                    out.resize(last_fit);
                    while (!out.empty() && out.back() == ' ') out.pop_back();
                    if (max_chars > 0) out += "…";
                    return out;
                }
                if (i == 0 && space) out += ' ';
            }
            space = false;
        }
        out += c;
    }
    return out;
}

/// The 64-bit FNV-1a hash of @p text.
[[nodiscard]] constexpr std::uint64_t fnv1a64(std::string_view text) noexcept {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const char c : text) {
        hash ^= static_cast<unsigned char>(c);
        hash *= 1099511628211ULL;
    }
    return hash;
}

/// @p value without its leading characters from @p chars.
[[nodiscard]] constexpr std::string_view trim_left_view(std::string_view value,
                                                        std::string_view chars) noexcept {
    const auto start = value.find_first_not_of(chars);
    return start == std::string_view::npos ? std::string_view{} : value.substr(start);
}

/// @p value without its trailing characters from @p chars.
[[nodiscard]] constexpr std::string_view trim_right_view(std::string_view value,
                                                         std::string_view chars) noexcept {
    const auto end = value.find_last_not_of(chars);
    return end == std::string_view::npos ? std::string_view{} : value.substr(0, end + 1);
}

/// @p value without leading and trailing characters from @p chars, for
/// callers whose notion of white space is narrower than trim_ascii_view's.
[[nodiscard]] constexpr std::string_view trim_view(std::string_view value,
                                                   std::string_view chars) noexcept {
    return trim_right_view(trim_left_view(value, chars), chars);
}

/// Collapses runs of ASCII whitespace into one space and trims both ends, in
/// place: the result is never longer than the input.
inline void collapse_ascii_whitespace(std::string& value) noexcept {
    std::size_t write = 0;
    bool previous_space = true;
    for (const unsigned char ch : value) {
        if (core::utils::ascii::is_space(ch)) {
            if (!previous_space) value[write++] = ' ';
            previous_space = true;
            continue;
        }
        value[write++] = static_cast<char>(ch);
        previous_space = false;
    }
    if (write > 0 && value[write - 1] == ' ') --write;
    value.resize(write);
}

[[nodiscard]] inline std::string collapse_ascii_whitespace_copy(std::string_view value) {
    std::string out(value);
    collapse_ascii_whitespace(out);
    return out;
}

[[nodiscard]] inline bool contains_case_insensitive(std::string_view haystack,
                                                    std::string_view needle) noexcept {
    return CaseInsensitiveAsciiSearcher(needle).find(haystack) != std::string_view::npos;
}

[[nodiscard]] inline std::optional<std::size_t>
find_case_insensitive(std::string_view haystack, std::string_view needle) {
    if (needle.empty()) return std::nullopt;
    const auto pos = CaseInsensitiveAsciiSearcher(needle).find(haystack);
    if (pos == std::string::npos) return std::nullopt;
    return pos;
}

[[nodiscard]] inline std::string trim_trailing(std::string_view value, char ch) {
    std::size_t end = value.size();
    while (end > 0 && value[end - 1] == ch) --end;
    return std::string(value.substr(0, end));
}

[[nodiscard]] inline std::string trim_trailing_slashes(std::string_view value) {
    return trim_trailing(value, '/');
}

/// Escapes the five XML special characters, so @p value is safe as element
/// text and inside a single- or double-quoted attribute.
[[nodiscard]] inline std::string escape_xml(std::string_view value) {
    std::string escaped;
    escaped.reserve(value.size());
    for (const char ch : value) {
        switch (ch) {
        case '&': escaped += "&amp;"; break;
        case '<': escaped += "&lt;"; break;
        case '>': escaped += "&gt;"; break;
        case '"': escaped += "&quot;"; break;
        case '\'': escaped += "&apos;"; break;
        default: escaped += ch; break;
        }
    }
    return escaped;
}

/// Appends @p part to @p text, after @p separator when @p text is not empty;
/// an empty part adds nothing.
inline void append_separated(std::string& text, std::string_view part, std::string_view separator) {
    if (part.empty()) return;
    if (!text.empty()) text += separator;
    text += part;
}

} // namespace core::utils::str
