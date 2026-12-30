#include "ReplyLoopGuard.hpp"

// Ported from MiniMax Code (packages/agent-core/src/pi-turn-runner/
// llm-reply-loop-guard.ts), itself ported in part from an MIT-licensed project.
//
// MIT License
//
// Copyright (c) 2026 MiniMax Code
// Copyright (c) 2026 yetone
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// The paragraph reading of reasoning (ParagraphRun) is ported from oh-my-pi
// (can1357/oh-my-pi packages/ai/src/utils/thinking-loop.ts, ThinkingLoopDetector's
// semantic heuristics and its calibrated thresholds).
//
// MIT License
//
// Copyright (c) 2025 Mario Zechner
// Copyright (c) 2025-2026 Can Bölük
// Copyright (c) 2026 Stencil Labs, Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "core/utils/JsonText.hpp"

#include "uni_algo/case.h"
#include "uni_algo/conv.h"
#include "uni_algo/prop.h"

#include <algorithm>
#include <array>
#include <format>
#include <regex>
#include <tuple>
#include <utility>

namespace core::llm {
namespace {

/// How much of a unit tells it apart.
constexpr std::size_t kUnitKept = 256;
/// Units cut at kLoopUnitMost in a row, each the same few words, that are a loop.
constexpr std::size_t kRunOnUnits = 3;
/// Most different words a run-on loop has.
constexpr std::size_t kRunOnDistinct = 8;
/// Characters of a unit quoted in the message.
constexpr std::size_t kQuotedChars = 40;

// oh-my-pi's paragraph thresholds, calibrated there on a real loop transcript,
// 13.5k non-loop thinking blocks (near-duplicates) and 536k reasoning blocks
// (stalls) with no false positive.
/// Code points a paragraph with no blank line is cut at.
constexpr std::size_t kParagraphMost = 700;
/// Normalized length below which a paragraph is too short to compare.
constexpr std::size_t kParagraphLeast = 60;
/// Recent paragraphs compared with a new one.
constexpr std::size_t kParagraphWindow = 16;
/// Word-trigram Jaccard at or above which two paragraphs are the same one.
constexpr double kRestatedSimilarity = 0.8;
/// Paragraphs read before a paragraph loop may be reported.
constexpr std::size_t kParagraphWarmUp = 8;
/// The same paragraph this many times in the window is a loop.
constexpr std::size_t kRestatedCluster = 4;
/// Recent paragraphs whose words a new one is compared with.
constexpr std::size_t kNoveltyWindow = 8;
/// Share of new words at or below which a paragraph recycles recent wording.
constexpr double kStallNovelty = 0.2;
/// Recycling paragraphs in a row, naming nothing new, that are a loop.
constexpr std::size_t kStallRun = 8;

/// Unicode 15.1 Extended_Pictographic (emoji-data.txt), which uni-algo does
/// not expose.
constexpr std::array<std::pair<char32_t, char32_t>, 78> kPictographic{{
    {0x00A9, 0x00A9}, {0x00AE, 0x00AE}, {0x203C, 0x203C}, {0x2049, 0x2049},
    {0x2122, 0x2122}, {0x2139, 0x2139}, {0x2194, 0x2199}, {0x21A9, 0x21AA},
    {0x231A, 0x231B}, {0x2328, 0x2328}, {0x2388, 0x2388}, {0x23CF, 0x23CF},
    {0x23E9, 0x23F3}, {0x23F8, 0x23FA}, {0x24C2, 0x24C2}, {0x25AA, 0x25AB},
    {0x25B6, 0x25B6}, {0x25C0, 0x25C0}, {0x25FB, 0x25FE}, {0x2600, 0x2605},
    {0x2607, 0x2612}, {0x2614, 0x2685}, {0x2690, 0x2705}, {0x2708, 0x2712},
    {0x2714, 0x2714}, {0x2716, 0x2716}, {0x271D, 0x271D}, {0x2721, 0x2721},
    {0x2728, 0x2728}, {0x2733, 0x2734}, {0x2744, 0x2744}, {0x2747, 0x2747},
    {0x274C, 0x274C}, {0x274E, 0x274E}, {0x2753, 0x2755}, {0x2757, 0x2757},
    {0x2763, 0x2767}, {0x2795, 0x2797}, {0x27A1, 0x27A1}, {0x27B0, 0x27B0},
    {0x27BF, 0x27BF}, {0x2934, 0x2935}, {0x2B05, 0x2B07}, {0x2B1B, 0x2B1C},
    {0x2B50, 0x2B50}, {0x2B55, 0x2B55}, {0x3030, 0x3030}, {0x303D, 0x303D},
    {0x3297, 0x3297}, {0x3299, 0x3299}, {0x1F000, 0x1F0FF}, {0x1F10D, 0x1F10F},
    {0x1F12F, 0x1F12F}, {0x1F16C, 0x1F171}, {0x1F17E, 0x1F17F}, {0x1F18E, 0x1F18E},
    {0x1F191, 0x1F19A}, {0x1F1AD, 0x1F1E5}, {0x1F201, 0x1F20F}, {0x1F21A, 0x1F21A},
    {0x1F22F, 0x1F22F}, {0x1F232, 0x1F23A}, {0x1F23C, 0x1F23F}, {0x1F249, 0x1F3FA},
    {0x1F400, 0x1F53D}, {0x1F546, 0x1F64F}, {0x1F680, 0x1F6FF}, {0x1F774, 0x1F77F},
    {0x1F7D5, 0x1F7FF}, {0x1F80C, 0x1F80F}, {0x1F848, 0x1F84F}, {0x1F85A, 0x1F85F},
    {0x1F888, 0x1F88F}, {0x1F8AE, 0x1F8FF}, {0x1F90C, 0x1F93A}, {0x1F93C, 0x1F945},
    {0x1F947, 0x1FAFF}, {0x1FC00, 0x1FFFD},
}};

[[nodiscard]] bool is_pictograph(char32_t c) noexcept {
    const auto it = std::ranges::upper_bound(kPictographic, c, {},
        [](const auto& range) { return range.first; });
    return it != kPictographic.begin() && c <= std::prev(it)->second;
}

[[nodiscard]] bool is_letter(char32_t c) noexcept {
    return una::codepoint::prop{c}.General_Category_L();
}

[[nodiscard]] bool is_digit(char32_t c) noexcept {
    return una::codepoint::prop{c}.General_Category_Nd();
}

[[nodiscard]] bool is_letter_or_digit(char32_t c) noexcept {
    return is_letter(c) || is_digit(c);
}

[[nodiscard]] bool is_word_char(char32_t c) noexcept {
    return c == U'_' || is_letter_or_digit(c);
}

/// JavaScript's `\s`: Unicode White_Space plus the byte-order mark.
[[nodiscard]] bool is_space(char32_t c) noexcept {
    return c == 0xFEFF || una::codepoint::is_whitespace(c);
}

[[nodiscard]] std::u32string_view trim(std::u32string_view s) noexcept {
    while (!s.empty() && is_space(s.front())) s.remove_prefix(1);
    while (!s.empty() && is_space(s.back())) s.remove_suffix(1);
    return s;
}

[[nodiscard]] bool is_unit_tail(char32_t c) noexcept {
    return std::u32string_view(U".!?。！？,，;；:：…").find(c) != std::u32string_view::npos || is_space(c);
}

[[nodiscard]] std::string lowercase(std::u32string_view s) {
    return una::cases::to_lowercase_utf8(una::utf32to8(s));
}

/// A run of letters with no digit in it (Now, Writing, 好), not 0x00, v2 or a hash.
[[nodiscard]] bool has_word(std::u32string_view s) noexcept {
    bool letters = false;
    bool digits = false;
    for (std::size_t i = 0; i <= s.size(); ++i) {
        const char32_t c = i < s.size() ? s[i] : U' ';
        if (is_word_char(c)) {
            letters = letters || is_letter(c);
            digits = digits || is_digit(c);
            continue;
        }
        if (letters && !digits) return true;
        letters = false;
        digits = false;
    }
    return false;
}

[[nodiscard]] bool has_word_or_emoji(std::u32string_view s) noexcept {
    return has_word(s) || std::ranges::any_of(s, is_pictograph);
}

/// What tells a unit apart, and whether it counts: its words, without case or
/// its closing stop. A unit with no word and no emoji is no sentence.
[[nodiscard]] std::optional<std::string> unit_key(std::u32string_view raw) {
    auto s = trim(raw);
    while (!s.empty() && is_unit_tail(s.back())) s.remove_suffix(1);
    if (!has_word_or_emoji(s)) return std::nullopt;
    return lowercase(s.substr(0, kUnitKept));
}

[[nodiscard]] std::string quoted_unit(std::u32string_view raw) {
    const auto trimmed = trim(raw);
    if (trimmed.size() <= kQuotedChars) return una::utf32to8(trimmed);
    return una::utf32to8(trimmed.substr(0, kQuotedChars)) + "…";
}

/// Length of the complete UTF-8 prefix of @p bytes; the rest waits for the
/// next chunk.
[[nodiscard]] std::size_t complete_utf8_prefix(std::string_view bytes) noexcept {
    const std::size_t lookback = std::min<std::size_t>(bytes.size(), 3);
    for (std::size_t back = 1; back <= lookback; ++back) {
        const auto byte = static_cast<unsigned char>(bytes[bytes.size() - back]);
        if ((byte & 0xC0) == 0x80) continue;
        const std::size_t length = byte >= 0xF0 ? 4 : byte >= 0xE0 ? 3 : byte >= 0xC0 ? 2 : 1;
        return length > back ? bytes.size() - back : bytes.size();
    }
    return bytes.size();
}

/// Appends @p utf8 to @p pending and takes the whole code points it now
/// starts with; a code point split across chunks waits for the next one.
[[nodiscard]] std::u32string take_code_points(std::string& pending, std::string_view utf8) {
    pending += utf8;
    const std::size_t complete = complete_utf8_prefix(pending);
    std::u32string text = una::utf8to32u(std::string_view(pending).substr(0, complete));
    pending.erase(0, complete);
    return text;
}

[[nodiscard]] std::size_t utf8_length(char32_t c) noexcept {
    return c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : 4;
}

[[nodiscard]] std::size_t utf8_length(std::u32string_view s) noexcept {
    std::size_t n = 0;
    for (const char32_t c : s) n += utf8_length(c);
    return n;
}

/// Scripts written without spaces between words (Han, kana, Thai, Lao, Khmer,
/// Myanmar): their runs are read as character bigrams.
[[nodiscard]] bool is_unspaced(char32_t c) noexcept {
    return (c >= 0x0E00 && c <= 0x0EFF)       // Thai, Lao
        || (c >= 0x1000 && c <= 0x109F)       // Myanmar
        || (c >= 0x1780 && c <= 0x17FF)       // Khmer
        || (c >= 0x19E0 && c <= 0x19FF)       // Khmer symbols
        || (c >= 0x2E80 && c <= 0x2FDF)       // CJK radicals
        || c == 0x3005 || c == 0x3007
        || (c >= 0x3021 && c <= 0x3029)
        || (c >= 0x3038 && c <= 0x303B)
        || (c >= 0x3041 && c <= 0x30FF)       // Hiragana, Katakana
        || (c >= 0x31F0 && c <= 0x31FF)
        || (c >= 0x3400 && c <= 0x4DBF)
        || (c >= 0x4E00 && c <= 0x9FFF)
        || (c >= 0xA9E0 && c <= 0xA9FF)       // Myanmar extended-B
        || (c >= 0xAA60 && c <= 0xAA7F)       // Myanmar extended-A
        || (c >= 0xF900 && c <= 0xFAFF)
        || (c >= 0xFF66 && c <= 0xFF9F)       // Halfwidth Katakana
        || (c >= 0x20000 && c <= 0x323AF);
}

[[nodiscard]] bool is_token_char(char32_t c) noexcept {
    const una::codepoint::prop p{c};
    return p.General_Category_L() || p.General_Category_M() || p.General_Category_N();
}

/// Lines of @p s (without their line feeds).
[[nodiscard]] std::vector<std::u32string_view> lines_of(std::u32string_view s) {
    std::vector<std::u32string_view> lines;
    for (std::size_t at = 0;;) {
        const std::size_t end = s.find(U'\n', at);
        lines.push_back(s.substr(at, end == std::u32string_view::npos ? std::u32string_view::npos : end - at));
        if (end == std::u32string_view::npos) return lines;
        at = end + 1;
    }
}

[[nodiscard]] std::u32string_view skip_blanks(std::u32string_view s) noexcept {
    while (!s.empty() && (s.front() == U' ' || s.front() == U'\t')) s.remove_prefix(1);
    return s;
}

/// A summarizer's title: `## Heading` or a whole line in bold (`**Checking**`).
[[nodiscard]] bool is_title_line(std::u32string_view line) noexcept {
    auto s = skip_blanks(line);
    std::size_t hashes = 0;
    while (hashes < s.size() && s[hashes] == U'#') ++hashes;
    if (hashes >= 1 && hashes <= 6 && hashes < s.size() && (s[hashes] == U' ' || s[hashes] == U'\t')) return true;
    while (!s.empty() && (s.back() == U' ' || s.back() == U'\t')) s.remove_suffix(1);
    for (std::size_t stars = 2; stars <= 3; ++stars) {
        const std::u32string marks(stars, U'*');
        if (s.size() > 2 * stars && s.starts_with(marks) && s.ends_with(marks)) return true;
    }
    return false;
}

/// A line shaped like code: a fence, an indented line that is not a nested
/// list item, or a line ending in a block, statement or markup delimiter.
/// JSON records end their lines in `{`, `,` or `}`, so they are code here too.
[[nodiscard]] bool is_code_line(std::u32string_view line) noexcept {
    if (skip_blanks(line).starts_with(U"```")) return true;
    if (line.starts_with(U"  ") || line.starts_with(U'\t')) {
        auto rest = skip_blanks(line);
        std::size_t marker = 0;
        if (!rest.empty() && (rest.front() == U'-' || rest.front() == U'*' || rest.front() == U'+')) {
            marker = 1;
        } else {
            while (marker < rest.size() && rest[marker] >= U'0' && rest[marker] <= U'9') ++marker;
            marker = marker > 0 && marker < rest.size() && (rest[marker] == U'.' || rest[marker] == U')')
                ? marker + 1 : 0;
        }
        const bool list_item = marker > 0 && marker < rest.size()
            && (rest[marker] == U' ' || rest[marker] == U'\t');
        if (!list_item) return true;
    }
    auto end = line;
    while (!end.empty() && (end.back() == U' ' || end.back() == U'\t')) end.remove_suffix(1);
    return !end.empty() && std::u32string_view(U"{}[]();,>").find(end.back()) != std::u32string_view::npos;
}

/// A markdown table: most of its lines lead with a pipe and hold two.
[[nodiscard]] bool is_table(std::u32string_view segment) {
    std::size_t lines = 0;
    std::size_t rows = 0;
    for (const auto line : lines_of(segment)) {
        if (trim(line).empty()) continue;
        ++lines;
        if (skip_blanks(line).starts_with(U'|') && std::ranges::count(line, U'|') >= 2) ++rows;
    }
    return lines >= 2 && rows * 10 >= lines * 6;
}

/// Lowercased words of @p segment, numbers dropped; runs of an unspaced
/// script become overlapping character bigrams.
[[nodiscard]] std::vector<std::string> paragraph_words(std::u32string_view segment) {
    const std::u32string lower = una::utf8to32u(una::cases::to_lowercase_utf8(una::utf32to8(segment)));
    std::vector<std::string> words;
    for (std::size_t i = 0; i < lower.size();) {
        if (is_unspaced(lower[i])) {
            std::size_t end = i;
            while (end < lower.size() && is_unspaced(lower[end])) ++end;
            if (end - i == 1) words.push_back(una::utf32to8(lower.substr(i, 1)));
            for (std::size_t k = i + 1; k < end; ++k) words.push_back(una::utf32to8(lower.substr(k - 1, 2)));
            i = end;
        } else if (is_token_char(lower[i])) {
            std::size_t end = i;
            bool letter = false;
            while (end < lower.size() && is_token_char(lower[end]) && !is_unspaced(lower[end])) {
                letter = letter || is_letter(lower[end]);
                ++end;
            }
            if (letter) words.push_back(una::utf32to8(lower.substr(i, end - i)));
            i = end;
        } else {
            ++i;
        }
    }
    return words;
}

[[nodiscard]] double jaccard(const std::unordered_set<std::string>& a,
                             const std::unordered_set<std::string>& b) noexcept {
    if (a.empty() || b.empty()) return 0;
    const auto& [small, large] = a.size() < b.size() ? std::tie(a, b) : std::tie(b, a);
    std::size_t shared = 0;
    for (const auto& x : small) shared += large.contains(x) ? 1 : 0;
    return static_cast<double>(shared) / static_cast<double>(a.size() + b.size() - shared);
}

/// Concrete things a paragraph names: a code span, a file name or dotted
/// member, a path, a snake, camel or Pascal identifier. Bare numbers,
/// abbreviations and decimals ("Step 2", "i.e.", "1.2") are not.
[[nodiscard]] std::unordered_set<std::string> anchors_of(const std::string& utf8) {
    static const std::regex anchor(
        R"(`[^`]+`|\b\w{2,}\.[a-zA-Z]\w{0,4}\b|[\w-]+(?:/[\w-]+){2,}|\b\w+_\w+\b|\b[a-z]+[A-Z]\w*\b|\b[A-Z][a-z]+[A-Z]\w*\b)",
        std::regex::ECMAScript | std::regex::optimize);
    std::unordered_set<std::string> anchors;
    for (auto it = std::sregex_iterator(utf8.begin(), utf8.end(), anchor); it != std::sregex_iterator(); ++it) {
        std::string found = it->str();
        std::erase(found, '`');
        // `Foo`, Foo and FOO are one reference.
        std::ranges::transform(found, found.begin(), [](unsigned char c) {
            return static_cast<char>(c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c);
        });
        anchors.insert(std::move(found));
    }
    return anchors;
}

} // namespace

std::string reply_loop_description(const ReplyLoopTrip& trip) {
    const std::string_view what = trip.reasoning ? "reasoning" : "text";
    std::string quoted;
    for (std::size_t i = 0; i < std::min<std::size_t>(trip.units.size(), 6); ++i) {
        if (!quoted.empty()) quoted += ' ';
        quoted += '"' + core::utils::escape_json_string(trip.units[i]) + '"';
    }
    if (trip.units.size() > 6) quoted += " …";
    switch (trip.shape) {
    case ReplyLoopShape::RunOn:
        return std::format(
            "the model's {} was stuck in a loop, its last {} characters the same few words over "
            "and over without a break ({})",
            what, trip.window, quoted);
    case ReplyLoopShape::Restated:
        return std::format(
            "the model's {} was stuck in a loop, restating one paragraph {} times in its last {} "
            "with only its wording changed ({})",
            what, trip.window, kParagraphWindow, quoted);
    case ReplyLoopShape::Stalled:
        return std::format(
            "the model's {} was stuck in a loop, {} paragraphs in a row reusing the same words "
            "without naming anything new ({})",
            what, trip.window, quoted);
    case ReplyLoopShape::Window:
        break;
    }
    return std::format(
        "the model's {} was stuck in a loop, its last {} lines and sentences all among the same {} ({})",
        what, trip.window, trip.units.size(), quoted);
}

std::string reply_loop_message(const ReplyLoopTrip& trip) {
    return "The reply was stopped: " + reply_loop_description(trip)
        + ", and would have run on to its output limit. Ask again.";
}

std::optional<std::vector<std::string>> run_on_words(std::u32string_view s) {
    const bool worded = has_word_or_emoji(s);
    // Otherwise marks alone (`>>>`, `⇒ ⇒`, `✗ ✗`): no letter or digit, and not blank.
    if (!worded && (std::ranges::any_of(s, is_letter_or_digit)
                    || std::ranges::all_of(s, is_space))) {
        return std::nullopt;
    }
    // One piece repeated: a word or a few with no space between.
    for (std::size_t p = 1; p <= 64 && 4 * p <= s.size(); ++p) {
        std::size_t i = p;
        while (i < s.size() && s[i] == s[i - p]) ++i;
        if (i == s.size()) {
            return std::vector{una::utf32to8(trim(s.substr(0, std::min(3 * p, s.size()))))};
        }
    }
    if (!worded) return std::nullopt;
    std::vector<std::pair<std::string, std::size_t>> counts;
    std::size_t words = 0;
    for (std::size_t i = 0; i < s.size();) {
        std::size_t end = i;
        if (is_word_char(s[i])) {
            while (end < s.size() && is_word_char(s[end])) ++end;
        } else if (is_pictograph(s[i])) {
            end = i + 1;
        } else {
            ++i;
            continue;
        }
        ++words;
        auto word = lowercase(s.substr(i, end - i));
        auto found = std::ranges::find(counts, word, &std::pair<std::string, std::size_t>::first);
        if (found == counts.end()) {
            counts.emplace_back(std::move(word), 1);
            if (counts.size() > kRunOnDistinct) return std::nullopt;
        } else {
            ++found->second;
        }
        i = end;
    }
    // A few long words: not read as a loop.
    if (words * 32 < s.size()) return std::nullopt;
    std::ranges::stable_sort(counts, std::ranges::greater{}, &std::pair<std::string, std::size_t>::second);
    std::vector<std::string> result;
    for (auto& [word, count] : counts) result.push_back(std::move(word));
    return result;
}

std::optional<ReplyLoopTrip> ReplyLoopGuard::feed(const StreamChunk& chunk) {
    if (!chunk.reasoning_content.empty()) {
        auto trip = reasoning_.add(chunk.reasoning_content);
        if (auto paragraph = paragraphs_.add(chunk.reasoning_content); !trip) trip = std::move(paragraph);
        if (trip) {
            trip->reasoning = true;
            return trip;
        }
    }
    if (!chunk.content.empty()) return text_.add(chunk.content);
    return std::nullopt;
}

void ReplyLoopGuard::reset() {
    reasoning_.reset();
    text_.reset();
    paragraphs_.reset();
}

void ReplyLoopGuard::UnitRun::reset() {
    *this = UnitRun{};
}

std::optional<ReplyLoopTrip> ReplyLoopGuard::UnitRun::add(std::string_view utf8) {
    const std::u32string text = take_code_points(pending_, utf8);
    for (const char32_t c : text) {
        const std::size_t at = consumed_;
        consumed_ += utf8_length(c);
        if (c == U'\n' || (stop_ && is_space(c))) {
            if (auto trip = end()) return trip;
            continue;
        }
        if (cur_.empty()) cur_start_ = at;
        cur_ += c;
        if (c == U'.' || c == U'!' || c == U'?') {
            // A sentence's stop, not a list's number (1.) or a decimal.
            stop_ = lettered_;
        } else if (c == U'。' || c == U'！' || c == U'？') {
            if (auto trip = end()) return trip;
            continue;
        } else {
            stop_ = false;
            lettered_ = lettered_ || is_letter(c);
        }
        if (cur_.size() >= kLoopUnitMost) {
            if (auto words = run_on_words(cur_)) {
                if (run_on_ == 0) run_on_start_ = cur_start_;
                if (++run_on_ >= kRunOnUnits) {
                    return ReplyLoopTrip{.shape = ReplyLoopShape::RunOn,
                                         .units = std::move(*words),
                                         .window = run_on_ * kLoopUnitMost,
                                         .loop_start = run_on_start_};
                }
            } else {
                run_on_ = 0;
            }
            if (auto trip = end()) return trip;
        }
    }
    return std::nullopt;
}

/// Takes the unit written so far; says whether the window has become a loop with it.
std::optional<ReplyLoopTrip> ReplyLoopGuard::UnitRun::end() {
    const std::u32string raw = std::move(cur_);
    cur_.clear();
    // A break; a long unit before it that still runs on keeps the count.
    if (raw.size() < kLoopUnitMost
        && (raw.size() < kLoopUnitMost / 8 || !run_on_words(raw))) {
        run_on_ = 0;
    }
    stop_ = false;
    lettered_ = false;
    auto key = unit_key(raw);
    if (!key) return std::nullopt;
    const std::size_t slot = n_ % kLoopWindow;
    if (n_ >= kLoopWindow) {
        if (const auto old = counts_.find(ring_[slot]); old != counts_.end() && --old->second.n == 0) {
            counts_.erase(old);
        }
    }
    ring_[slot] = *key;
    starts_[slot] = cur_start_;
    auto [entry, inserted] = counts_.try_emplace(std::move(*key));
    if (inserted) entry->second = Count{.n = 0, .text = quoted_unit(raw), .at = n_};
    ++entry->second.n;
    ++n_;
    if (n_ < kLoopWindow || counts_.size() > kLoopDistinct) return std::nullopt;
    std::vector<const Count*> all;
    all.reserve(counts_.size());
    for (const auto& [unit, count] : counts_) all.push_back(&count);
    std::ranges::sort(all, [](const Count* a, const Count* b) {
        return a->n != b->n ? a->n > b->n : a->at < b->at;
    });
    ReplyLoopTrip trip{.window = kLoopWindow, .loop_start = starts_[n_ % kLoopWindow]};
    for (const auto* count : all) trip.units.push_back(count->text);
    return trip;
}

void ReplyLoopGuard::ParagraphRun::reset() {
    *this = ParagraphRun{};
}

std::optional<ReplyLoopTrip> ReplyLoopGuard::ParagraphRun::add(std::string_view utf8) {
    pending_ += take_code_points(pending_bytes_, utf8);
    while (true) {
        // A paragraph ends at a blank line, or is cut when it runs on.
        std::size_t cut = std::u32string::npos;
        std::size_t next = 0;
        for (std::size_t i = pending_.find(U'\n'); i != std::u32string::npos; i = pending_.find(U'\n', i + 1)) {
            std::size_t last_break = std::u32string::npos;
            for (std::size_t j = i + 1; j < pending_.size() && is_space(pending_[j]); ++j) {
                if (pending_[j] == U'\n') last_break = j;
            }
            if (last_break != std::u32string::npos) {
                cut = i;
                next = last_break + 1;
                break;
            }
        }
        if (cut == std::u32string::npos) {
            if (pending_.size() <= kParagraphMost) return std::nullopt;
            cut = kParagraphMost;
            next = kParagraphMost;
        }
        const std::u32string raw = pending_.substr(0, cut);
        const std::size_t at = pending_at_;
        pending_at_ += utf8_length(std::u32string_view(pending_).substr(0, next));
        pending_.erase(0, next);
        // A long paragraph is read in pieces that stay comparable.
        std::size_t piece_at = at;
        for (std::size_t start = 0; start < raw.size(); start += kParagraphMost) {
            const auto piece = std::u32string_view(raw).substr(start, kParagraphMost);
            if (auto trip = segment(piece, piece_at)) return trip;
            piece_at += utf8_length(piece);
        }
    }
}

std::optional<ReplyLoopTrip> ReplyLoopGuard::ParagraphRun::segment(std::u32string_view raw, std::size_t at) {
    // Titles ("**Checking the parser**") change with every thought and would
    // hide a loop by looking new; code lines are not reasoning.
    std::u32string untitled;
    bool any_text = false;
    std::u32string body;
    for (const auto line : lines_of(raw)) {
        if (is_title_line(line)) continue;
        any_text = any_text || !trim(line).empty();
        if (is_code_line(line)) continue;
        body += line;
        body += U'\n';
    }
    if (!any_text) {
        // A bare title heads the next paragraph: a loop starting there starts at it.
        if (!title_at_) title_at_ = at;
        return std::nullopt;
    }
    const std::size_t start = title_at_.value_or(at);
    title_at_.reset();
    const auto words = paragraph_words(body);
    std::size_t normalized = words.empty() ? 0 : words.size() - 1;
    for (const auto& word : words) normalized += una::utf8to32u(word).size();
    if (normalized < kParagraphLeast) return std::nullopt;
    // Table rows differ only in data and would read as the same paragraph.
    if (is_table(body)) return std::nullopt;

    // Restated: the same paragraph with its wording drifting.
    Seen seen{.trigrams = {}, .at = start};
    if (words.size() < 3) {
        std::string joined;
        for (const auto& word : words) joined += (joined.empty() ? "" : " ") + word;
        seen.trigrams.insert(std::move(joined));
    } else {
        for (std::size_t i = 0; i + 3 <= words.size(); ++i) {
            seen.trigrams.insert(words[i] + ' ' + words[i + 1] + ' ' + words[i + 2]);
        }
    }
    std::size_t cluster = 1;
    std::size_t cluster_at = start;
    for (const auto& earlier : recent_) {
        if (jaccard(seen.trigrams, earlier.trigrams) < kRestatedSimilarity) continue;
        if (cluster == 1) cluster_at = earlier.at;
        ++cluster;
    }

    // Stalled: recent words reshuffled, and no reference not named lately.
    std::unordered_set<std::string> vocabulary(words.begin(), words.end());
    std::size_t unseen = 0;
    bool any_prior = false;
    for (const auto& word : vocabulary) {
        bool known = false;
        for (const auto& prior : recent_words_) {
            any_prior = any_prior || !prior.empty();
            if (prior.contains(word)) {
                known = true;
                break;
            }
        }
        unseen += known ? 0 : 1;
    }
    const double novelty = !any_prior ? 1.0 : static_cast<double>(unseen) / static_cast<double>(vocabulary.size());
    auto anchors = anchors_of(una::utf32to8(body));
    const bool new_anchor = std::ranges::any_of(anchors, [&](const std::string& anchor) {
        return std::ranges::none_of(recent_anchors_, [&](const auto& seen_anchors) {
            return seen_anchors.contains(anchor);
        });
    });
    if (novelty <= kStallNovelty && !new_anchor) {
        if (stall_run_++ == 0) stall_at_ = start;
    } else {
        stall_run_ = 0;
    }

    recent_.push_back(std::move(seen));
    if (recent_.size() > kParagraphWindow) recent_.pop_front();
    recent_words_.push_back(std::move(vocabulary));
    if (recent_words_.size() > kNoveltyWindow) recent_words_.pop_front();
    recent_anchors_.push_back(std::move(anchors));
    if (recent_anchors_.size() > kNoveltyWindow) recent_anchors_.pop_front();
    ++count_;

    if (count_ < kParagraphWarmUp) return std::nullopt;
    if (cluster >= kRestatedCluster) {
        return ReplyLoopTrip{.shape = ReplyLoopShape::Restated,
                             .units = {quoted_unit(raw)},
                             .window = cluster,
                             .loop_start = cluster_at};
    }
    if (stall_run_ >= kStallRun) {
        return ReplyLoopTrip{.shape = ReplyLoopShape::Stalled,
                             .units = {quoted_unit(raw)},
                             .window = stall_run_,
                             .loop_start = stall_at_};
    }
    return std::nullopt;
}

} // namespace core::llm
