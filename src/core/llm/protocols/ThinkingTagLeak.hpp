#pragma once

/**
 * @file ThinkingTagLeak.hpp
 * @brief Qwen Code's defence against thinking that leaks into the answer.
 *
 * Hybrid-thinking models sometimes bypass the reasoning channel and write
 * their thinking as literal `<think>` / `<thinking>` tags inside `content`
 * (Qwen Code issue #6666). Qwen Code (openaiContentGenerator/converter.ts,
 * trailing-thinking-tag-filter.ts, taggedThinkingParser.ts, pipeline.ts)
 * answers that in three ways, which this guard ports:
 *
 * - An answer that opens with a thinking tag is held until it resolves. A
 *   balanced block, or text that turns out not to be a tag, is released as
 *   written; an unclosed block, or a tag right after structured reasoning,
 *   is a leak.
 * - On qwen3 models a tagged block that follows structured reasoning is
 *   parsed as more reasoning; left unclosed at the end, it is a leak.
 * - An orphan `</think>` line at the very end of a finished answer is
 *   removed, unless the answer shows it may be quoting markup.
 *
 * A leak is retried, like Qwen Code's PROTOCOL_TAG_LEAK (two retries). While
 * the verdict is open nothing is released, so a retry has nothing visible to
 * take back. When the retries are spent, what was held is released as the
 * model wrote it: the turn ends with the model's own text rather than an
 * error.
 */

#include "ApiProtocol.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::llm::protocols {

/// Removes an orphan closing thinking tag from the end of a finished answer
/// (Qwen Code TrailingThinkingTagFilter). Holds at most a short tail.
class TrailingThinkingTagFilter {
public:
    /// Text to release now. @p final releases or resolves everything held;
    /// @p completed says the answer finished normally, so a held closing tag
    /// line is dropped rather than released.
    [[nodiscard]] std::string parse(std::string_view text, bool final, bool completed);
    /// Hands back a hold that is whitespace only.
    [[nodiscard]] std::string drain_whitespace();
    /// True when the last resolution removed a closing tag.
    bool stripped_tag = false;

private:
    std::string release_all(std::string text);
    void note_released(std::string_view text);

    std::string pending_;
    bool has_visible_text_ = false;
    bool literal_content_ = false;
    std::string marker_tail_;
    std::string emitted_tail_;
    bool previous_line_blank_ = true;
    bool current_line_blank_ = true;
    int line_indent_ = 0;
};

/// Splits `<think>…</think>` spans out of streamed text (Qwen Code
/// TaggedThinkingParser): a binary text/thought toggle, so
/// `<think>…</thinking>` closes too.
class TaggedThinkingParser {
public:
    struct Output {
        std::string text;
        std::string thought;
    };
    [[nodiscard]] Output parse(std::string_view chunk, bool final);
    [[nodiscard]] bool has_unclosed_thought() const noexcept { return thought_mode_; }

private:
    bool thought_mode_ = false;
    std::string buffer_;
};

class ThinkingTagLeakGuard {
public:
    /// Qwen Code retries PROTOCOL_TAG_LEAK twice (llm-chat.ts
    /// INVALID_STREAM_RETRY_CONFIG.protocolTagLeakMaxRetries).
    static constexpr int kMaxLeakRetries = 2;
    static constexpr std::string_view kLeakErrorType = "protocol_tag_leak";

    /// The request being served: qwen3 models parse a tagged block that
    /// follows structured reasoning as reasoning, which is labelled with
    /// @p reasoning_protocol like the protocol's own reasoning.
    void configure(std::string_view model, std::string_view reasoning_protocol);

    /// Filters one parsed event in place. @p pending_tool_calls reports tool
    /// calls the protocol is still assembling outside the chunks. A leak
    /// becomes a retryable stream error while retries remain; after that the
    /// guard steps aside and releases what it held.
    void apply(ParseResult& result, bool pending_tool_calls = false);

    /// Forgets the abandoned attempt. The retry count survives.
    void reset_attempt();

private:
    struct Candidate {
        std::string text;
        std::string closing_tag; ///< "think" / "thinking" for a held closing tag.
    };

    /// Whether the event leaked; otherwise @p out holds what to release.
    [[nodiscard]] bool filter_chunk(StreamChunk chunk, bool finish, std::string_view finish_reason,
                                    bool pending_tool_calls, std::vector<StreamChunk>& out);
    [[nodiscard]] bool finish_stream(std::vector<StreamChunk>& out);
    void release_held(std::vector<StreamChunk>& out);

    bool tagged_after_reasoning_ = false;
    std::string reasoning_protocol_;
    int leak_retries_ = 0;
    bool stepped_aside_ = false;

    // Attempt state.
    bool finish_seen_ = false;
    bool has_structured_reasoning_ = false;
    bool tag_in_reasoning_ = false;
    bool has_visible_content_ = false;
    bool at_visible_line_start_ = false;
    bool tool_calls_seen_ = false;
    std::string reasoning_tail_;
    std::optional<Candidate> pending_;
    std::optional<TaggedThinkingParser> parser_;
    std::optional<TrailingThinkingTagFilter> trailing_;
    std::vector<StreamChunk> held_;
    /// Chunks as they arrived that nothing has been released for yet: what a
    /// guard that steps aside hands over verbatim.
    std::vector<StreamChunk> unreleased_raw_;
};

namespace thinking_tags {
// Exposed for tests: Qwen Code's classifier of an answer's opening text.
enum class PrefixState { Clean, Pending, Suspicious, Leaked };
[[nodiscard]] PrefixState classify_prefix(std::string_view text, bool stream_finished);
[[nodiscard]] bool can_be_standalone_tag_prefix(std::string_view text);
} // namespace thinking_tags

} // namespace core::llm::protocols
