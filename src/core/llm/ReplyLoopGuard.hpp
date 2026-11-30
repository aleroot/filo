#pragma once

/**
 * @file ReplyLoopGuard.hpp
 * @brief Stops a reply whose reasoning or text has fallen into a loop.
 *
 * A model can fall into a loop it never leaves: its reasoning goes on as
 * "Now." "Writing." "Go." "Let me write." "OK." … with a word or two changing
 * between rounds, until the reply's output limit. Ending such a reply early
 * saves the whole output budget and the user's wait.
 *
 * Ported from MiniMax Code's `llm-reply-loop-guard.ts` (MiniMax-AI/minimax-code
 * 0.8.0); the license notice is in ReplyLoopGuard.cpp.
 *
 * Each channel (reasoning, answer text) is cut into units: its lines and
 * sentences. A loop is a full window of kLoopWindow units holding no more than
 * kLoopDistinct different ones. Code, tables, lists and logs differ line to
 * line in their names, numbers and cells, and a unit with no word and no emoji
 * (a brace, a rule, a row of hex) is not counted. A loop with no break in it
 * ("mcp mcp mcp …") is read on its own once a unit grows to kUnitMost
 * characters. Lengths are counted in code points, where the original counts
 * UTF-16 units.
 */

#include "Models.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace core::llm {

/// Units of a channel looked at.
inline constexpr std::size_t kLoopWindow = 256;
/// Most different units a full window may hold and still be a loop.
inline constexpr std::size_t kLoopDistinct = 16;
/// Characters a unit grows without a break before it is taken whole.
inline constexpr std::size_t kLoopUnitMost = 4096;

struct ReplyLoopTrip {
    bool reasoning = false;
    /// The different units, most frequent first (at most 40 characters each),
    /// or a run-on loop's words.
    std::vector<std::string> units;
    /// Units in the window, or a run-on loop's length in characters.
    std::size_t window = 0;
    /// The loop had no break.
    bool run_on = false;
};

/// What the user and the transcript are told of a loop. Quotes at most six
/// short units.
[[nodiscard]] std::string reply_loop_message(const ReplyLoopTrip& trip);

/// Words, emoji or marks a run-on piece repeats; nullopt when it is not one
/// (prose, code, JSON, base64 and table rows have many different words).
[[nodiscard]] std::optional<std::vector<std::string>> run_on_words(std::u32string_view text);

/// Reads one reply's stream; one guard per attempt.
class ReplyLoopGuard {
public:
    /// Feeds a chunk's reasoning and text; the trip that ends the reply.
    [[nodiscard]] std::optional<ReplyLoopTrip> feed(const StreamChunk& chunk);
    /// Forgets everything, for a new attempt.
    void reset();

private:
    class UnitRun {
    public:
        [[nodiscard]] std::optional<ReplyLoopTrip> add(std::string_view utf8);
        void reset();

    private:
        struct Count {
            std::size_t n = 0;
            std::string text;
            std::size_t at = 0;
        };
        [[nodiscard]] std::optional<ReplyLoopTrip> end();

        std::string pending_;  ///< Bytes of a code point split across chunks.
        std::u32string cur_;
        bool stop_ = false;
        bool lettered_ = false;
        std::vector<std::string> ring_ = std::vector<std::string>(kLoopWindow);
        std::size_t n_ = 0;
        std::unordered_map<std::string, Count> counts_;
        std::size_t run_on_ = 0;
    };

    UnitRun reasoning_;
    UnitRun text_;
};

} // namespace core::llm
