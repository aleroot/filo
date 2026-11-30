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

#include "core/utils/JsonUtils.hpp"

#include "uni_algo/case.h"
#include "uni_algo/conv.h"
#include "uni_algo/prop.h"

#include <algorithm>
#include <array>
#include <format>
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

} // namespace

std::string reply_loop_message(const ReplyLoopTrip& trip) {
    const std::string_view what = trip.reasoning ? "reasoning" : "text";
    std::string quoted;
    for (std::size_t i = 0; i < std::min<std::size_t>(trip.units.size(), 6); ++i) {
        if (!quoted.empty()) quoted += ' ';
        quoted += '"' + core::utils::escape_json_string(trip.units[i]) + '"';
    }
    if (trip.units.size() > 6) quoted += " …";
    if (trip.run_on) {
        return std::format(
            "The reply was stopped: the model's {} was stuck in a loop, its last {} characters "
            "the same few words over and over without a break ({}), and would have run on to its "
            "output limit. Ask again.",
            what, trip.window, quoted);
    }
    return std::format(
        "The reply was stopped: the model's {} was stuck in a loop, its last {} lines and "
        "sentences all among the same {} ({}), and would have run on to its output limit. Ask again.",
        what, trip.window, trip.units.size(), quoted);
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
        if (auto trip = reasoning_.add(chunk.reasoning_content)) {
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
}

void ReplyLoopGuard::UnitRun::reset() {
    *this = UnitRun{};
}

std::optional<ReplyLoopTrip> ReplyLoopGuard::UnitRun::add(std::string_view utf8) {
    pending_ += utf8;
    const std::size_t complete = complete_utf8_prefix(pending_);
    const std::u32string text = una::utf8to32u(std::string_view(pending_).substr(0, complete));
    pending_.erase(0, complete);
    for (const char32_t c : text) {
        if (c == U'\n' || (stop_ && is_space(c))) {
            if (auto trip = end()) return trip;
            continue;
        }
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
                if (++run_on_ >= kRunOnUnits) {
                    return ReplyLoopTrip{.units = std::move(*words),
                                         .window = run_on_ * kLoopUnitMost,
                                         .run_on = true};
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
    ReplyLoopTrip trip{.window = kLoopWindow};
    for (const auto* count : all) trip.units.push_back(count->text);
    return trip;
}

} // namespace core::llm
