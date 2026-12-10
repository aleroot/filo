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
 *
 * Reasoning is also read as paragraphs, after oh-my-pi's thinking-loop guard
 * (can1357/oh-my-pi packages/ai/src/utils/thinking-loop.ts, MIT; notice in
 * ReplyLoopGuard.cpp). It catches what the unit window cannot: a paragraph
 * restated with its wording drifting, so every sentence differs, and filler
 * that reshuffles the same words without naming anything new. oh-my-pi turns
 * it on for MiniMax's own hosts because M3, M3.1-Flash and M4 fall into those
 * loops at high efforts.
 */

#include "Models.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace core::llm {

/// Units of a channel looked at.
inline constexpr std::size_t kLoopWindow = 256;
/// Most different units a full window may hold and still be a loop.
inline constexpr std::size_t kLoopDistinct = 16;
/// Characters a unit grows without a break before it is taken whole.
inline constexpr std::size_t kLoopUnitMost = 4096;

/// How a loop showed itself.
enum class ReplyLoopShape : std::uint8_t {
    /// A full window of units, all among a few.
    Window,
    /// The same few words with no break.
    RunOn,
    /// Reasoning paragraphs restated with small changes in wording.
    Restated,
    /// Reasoning paragraphs that reuse recent words and name nothing new.
    Stalled,
};

struct ReplyLoopTrip {
    bool reasoning = false;
    ReplyLoopShape shape = ReplyLoopShape::Window;
    /// The different units, most frequent first (at most 40 characters each),
    /// a run-on loop's words, or the paragraph that completed a paragraph loop.
    std::vector<std::string> units;
    /// Units in the window, a run-on loop's length in characters, or the
    /// paragraphs of a paragraph loop.
    std::size_t window = 0;
    /// Bytes of the channel (since the last reset) written before the loop
    /// began: what came before it is the model's last progress.
    std::size_t loop_start = 0;
};

/// What happened, as a clause: "the model's reasoning was stuck in a loop, …".
/// Quotes at most six short units.
[[nodiscard]] std::string reply_loop_description(const ReplyLoopTrip& trip);
/// What the user and the transcript are told of a loop that ended the reply.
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
        /// Where each windowed unit starts, in bytes (parallel to ring_).
        std::vector<std::size_t> starts_ = std::vector<std::size_t>(kLoopWindow);
        std::size_t n_ = 0;
        std::unordered_map<std::string, Count> counts_;
        std::size_t run_on_ = 0;
        std::size_t run_on_start_ = 0;
        std::size_t consumed_ = 0;   ///< Bytes read so far.
        std::size_t cur_start_ = 0;  ///< Where cur_ starts, in bytes.
    };

    /// Reasoning read as paragraphs (oh-my-pi's semantic heuristics).
    class ParagraphRun {
    public:
        [[nodiscard]] std::optional<ReplyLoopTrip> add(std::string_view utf8);
        void reset();

    private:
        [[nodiscard]] std::optional<ReplyLoopTrip> segment(std::u32string_view raw, std::size_t at);

        struct Seen {
            std::unordered_set<std::string> trigrams;
            std::size_t at = 0;
        };

        std::string pending_bytes_;  ///< Bytes of a code point split across chunks.
        std::u32string pending_;
        std::size_t pending_at_ = 0;  ///< Where pending_ starts, in bytes.
        std::deque<Seen> recent_;
        std::deque<std::unordered_set<std::string>> recent_words_;
        std::deque<std::unordered_set<std::string>> recent_anchors_;
        std::size_t count_ = 0;
        std::size_t stall_run_ = 0;
        std::size_t stall_at_ = 0;
        std::optional<std::size_t> title_at_;
    };

    UnitRun reasoning_;
    UnitRun text_;
    ParagraphRun paragraphs_;
};

} // namespace core::llm
