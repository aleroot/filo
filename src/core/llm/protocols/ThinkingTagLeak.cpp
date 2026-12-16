#include "ThinkingTagLeak.hpp"

#include <algorithm>
#include <array>
#include <utility>

namespace core::llm::protocols {

namespace {

constexpr std::size_t kMaxCandidateLength = 128;     // converter.ts MAX_THINKING_TAG_CANDIDATE_LENGTH
constexpr std::size_t kMaxPendingLength = 128;       // trailing filter MAX_PENDING_LENGTH
constexpr std::size_t kEmittedTailLength = 12;       // trailing filter EMITTED_TAIL_LENGTH
constexpr std::size_t kMarkerTailLength = 12;
// Longer than any tag with its padding ("</thinking >" and spaces).
constexpr std::size_t kReasoningTailLength = 32;

// JavaScript's \s, restricted to ASCII: every tag character is ASCII.
[[nodiscard]] bool is_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}
// [^\S\r\n]: whitespace that does not end a line.
[[nodiscard]] bool is_line_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\f' || c == '\v';
}

[[nodiscard]] char lower(char c) noexcept {
    return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
}

[[nodiscard]] std::string to_lower(std::string_view text) {
    std::string out(text);
    for (char& c : out) c = lower(c);
    return out;
}

[[nodiscard]] bool starts_with_ci(std::string_view text, std::size_t pos, std::string_view literal) noexcept {
    if (pos > text.size() || text.size() - pos < literal.size()) return false;
    for (std::size_t i = 0; i < literal.size(); ++i) {
        if (lower(text[pos + i]) != literal[i]) return false;
    }
    return true;
}

[[nodiscard]] std::size_t skip(std::string_view text, std::size_t pos, bool (*space)(char) noexcept) noexcept {
    while (pos < text.size() && space(text[pos])) ++pos;
    return pos;
}

[[nodiscard]] std::string_view trim_start(std::string_view text) noexcept {
    return text.substr(skip(text, 0, is_space));
}

[[nodiscard]] bool has_non_space(std::string_view text) noexcept {
    return std::ranges::any_of(text, [](char c) { return !is_space(c); });
}

struct Tag {
    std::size_t end = 0;
    bool closing = false;
    std::string_view name; ///< "think" or "thinking"
};

/// `<\/?think(?:ing)?SPACE*>` at @p pos, case-insensitive.
[[nodiscard]] std::optional<Tag> tag_at(std::string_view text, std::size_t pos,
                                        bool (*space)(char) noexcept = is_space) noexcept {
    if (pos >= text.size() || text[pos] != '<') return std::nullopt;
    std::size_t i = pos + 1;
    const bool closing = i < text.size() && text[i] == '/';
    if (closing) ++i;
    if (!starts_with_ci(text, i, "think")) return std::nullopt;
    i += 5;
    // The optional group is greedy: `ing` first, then without it.
    for (const std::string_view suffix : {std::string_view("ing"), std::string_view()}) {
        if (!starts_with_ci(text, i, suffix)) continue;
        const std::size_t close = skip(text, i + suffix.size(), space);
        if (close < text.size() && text[close] == '>') {
            return Tag{close + 1, closing, suffix.empty() ? "think" : "thinking"};
        }
    }
    return std::nullopt;
}

/// THINKING_TAG_PATTERN: the first tag at or after @p from.
[[nodiscard]] std::optional<Tag> find_tag(std::string_view text, std::size_t from = 0) noexcept {
    for (std::size_t i = text.find('<', from); i != std::string_view::npos; i = text.find('<', i + 1)) {
        if (auto tag = tag_at(text, i)) return tag;
    }
    return std::nullopt;
}

[[nodiscard]] bool contains_closing_tag(std::string_view text) noexcept {
    for (std::size_t i = text.find("</"); i != std::string_view::npos; i = text.find("</", i + 1)) {
        if (tag_at(text, i)) return true;
    }
    return false;
}

/// LEADING_THINKING_TAG_PATTERN `^\s*<\/?think(?:ing)?\s*>`.
[[nodiscard]] std::optional<Tag> leading_tag(std::string_view text) noexcept {
    return tag_at(text, skip(text, 0, is_space));
}

/// `^\s*<\/?(think|thinking)\s*>\s*$` with the wanted direction.
[[nodiscard]] std::optional<std::string_view> standalone_tag(std::string_view text, bool closing) noexcept {
    const auto tag = leading_tag(text);
    if (!tag || tag->closing != closing || skip(text, tag->end, is_space) != text.size()) {
        return std::nullopt;
    }
    return tag->name;
}

/// CLOSING_THINKING_TAG_PATTERN: a closing tag that starts a line.
[[nodiscard]] bool closing_tag_starts_line(std::string_view text) noexcept {
    for (std::size_t i = text.find('\n'); i != std::string_view::npos; i = text.find('\n', i + 1)) {
        const auto tag = tag_at(text, skip(text, i + 1, is_line_space), is_line_space);
        if (tag && tag->closing) return true;
    }
    return false;
}

/// LEADING_CLOSING_THINKING_TAG_PATTERN.
[[nodiscard]] bool leading_closing_tag(std::string_view text) noexcept {
    const auto tag = tag_at(text, skip(text, 0, is_line_space), is_line_space);
    return tag && tag->closing;
}

/// The trailing filter's CLOSING_TAG_LINE: `\r?\n[ \t]*</(think|thinking)[ \t]*>[ \t\r\n]*$`.
struct ClosingLine {
    std::size_t index = 0;
    std::string_view name;
};

[[nodiscard]] std::optional<ClosingLine> closing_tag_line(std::string_view text) noexcept {
    constexpr auto blank = [](char c) noexcept { return c == ' ' || c == '\t'; };
    const auto rest_matches = [&](std::size_t pos) -> std::optional<std::string_view> {
        while (pos < text.size() && blank(text[pos])) ++pos;
        if (!starts_with_ci(text, pos, "</think")) return std::nullopt;
        pos += 7;
        for (const std::string_view suffix : {std::string_view(), std::string_view("ing")}) {
            if (!starts_with_ci(text, pos, suffix)) continue;
            std::size_t close = pos + suffix.size();
            while (close < text.size() && blank(text[close])) ++close;
            if (close >= text.size() || text[close] != '>') continue;
            const bool tail = std::ranges::all_of(text.substr(close + 1), [](char c) {
                return c == ' ' || c == '\t' || c == '\r' || c == '\n';
            });
            if (tail) return suffix.empty() ? std::string_view("think") : std::string_view("thinking");
        }
        return std::nullopt;
    };
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\r' && i + 1 < text.size() && text[i + 1] == '\n') {
            if (auto name = rest_matches(i + 2)) return ClosingLine{i, *name};
        } else if (text[i] == '\n') {
            if (auto name = rest_matches(i + 1)) return ClosingLine{i, *name};
        }
    }
    return std::nullopt;
}

/// LITERAL_OPENING_MARKUP: markup other than a thinking-tag fragment.
[[nodiscard]] bool literal_opening_markup(std::string_view text) noexcept {
    constexpr std::array<std::string_view, 6> kPartial{"t", "th", "thi", "thin", "thinki", "thinkin"};
    for (std::size_t i = text.find('<'); i != std::string_view::npos; i = text.find('<', i + 1)) {
        if (i + 1 >= text.size()) continue;
        const char next = lower(text[i + 1]);
        if (!((next >= 'a' && next <= 'z') || next == '!' || next == '?')) continue;
        const std::string_view after = text.substr(i + 1);
        bool fragment = false;
        for (const auto partial : kPartial) {
            if (!starts_with_ci(after, 0, partial)) continue;
            const std::size_t end = skip(after, partial.size(), is_space);
            if (end == after.size() || after[end] == '<') {
                fragment = true;
                break;
            }
        }
        fragment = fragment
            || (after.size() == 5 && starts_with_ci(after, 0, "think"))
            || (after.size() == 8 && starts_with_ci(after, 0, "thinking"));
        if (!fragment) return true;
    }
    return false;
}

/// `.replace(/\s+$/, ' ').slice(-12)`.
[[nodiscard]] std::string marker_tail(std::string text) {
    std::size_t end = text.size();
    while (end > 0 && is_space(text[end - 1])) --end;
    if (end < text.size()) {
        text.resize(end);
        text += ' ';
    }
    if (text.size() > kMarkerTailLength) text.erase(0, text.size() - kMarkerTailLength);
    return text;
}

[[nodiscard]] bool has_content(const StreamChunk& chunk) noexcept {
    return !chunk.content.empty() || !chunk.reasoning_content.empty() || !chunk.tools.empty()
        || !chunk.continuation_items.empty() || chunk.is_final;
}

} // namespace

namespace thinking_tags {

bool can_be_standalone_tag_prefix(std::string_view text) {
    const std::string candidate = to_lower(trim_start(text));
    if (candidate.empty()) return true;
    constexpr std::array<std::string_view, 4> kTags{"<think", "<thinking", "</think", "</thinking"};
    return std::ranges::any_of(kTags, [&](std::string_view tag) {
        if (tag.starts_with(candidate)) return true;
        if (!std::string_view(candidate).starts_with(tag)) return false;
        // `^\s*(?:>\s*)?$` over what follows the tag name.
        const std::string_view rest = std::string_view(candidate).substr(tag.size());
        std::size_t i = skip(rest, 0, is_space);
        if (i < rest.size() && rest[i] == '>') i = skip(rest, i + 1, is_space);
        return i == rest.size();
    });
}

PrefixState classify_prefix(std::string_view text, bool stream_finished) {
    const std::string lowered = to_lower(trim_start(text));
    std::string_view rest = lowered;
    if (rest.empty()) return PrefixState::Clean;

    // A tag's length, std::nullopt for "could still become one" (null in
    // Qwen Code), and npos for "not this tag" (undefined).
    static constexpr std::size_t kNoTag = std::string_view::npos;
    const auto consume_tag = [](std::string_view value, bool closing) -> std::optional<std::size_t> {
        if (const auto tag = leading_tag(value)) {
            return tag->closing == closing ? std::optional<std::size_t>(tag->end) : kNoTag;
        }
        if (!can_be_standalone_tag_prefix(value)) return kNoTag;
        if (value.empty() || value == "<") return std::nullopt;
        return closing == value.starts_with("</") ? std::nullopt : std::optional<std::size_t>(kNoTag);
    };

    for (const bool closing : {false, true, false}) {
        const auto length = consume_tag(rest, closing);
        if (!length) return PrefixState::Pending;
        if (*length == kNoTag) {
            if (!closing) return PrefixState::Clean;
            break;
        }
        rest = trim_start(rest.substr(*length));
        if (closing && rest.empty()) return PrefixState::Clean;
        // An opening tag followed by ordinary text is a literal only if a
        // closing tag still balances it; without one it is the unclosed
        // block production leaks look like (issue #6666).
        if (!closing && has_non_space(rest) && !contains_closing_tag(rest)) {
            return stream_finished ? PrefixState::Leaked : PrefixState::Pending;
        }
    }

    int depth = 1;
    bool nested_opening = false;
    while (const auto tag = find_tag(rest)) {
        depth += tag->closing ? -1 : 1;
        if (depth == 0) return PrefixState::Clean;
        nested_opening = nested_opening || !tag->closing;
        rest = rest.substr(tag->end);
    }
    if (!nested_opening) return PrefixState::Pending;
    return stream_finished ? PrefixState::Leaked : PrefixState::Suspicious;
}

} // namespace thinking_tags

// ─────────────────────────────────────────────────────────────────────────────
// TrailingThinkingTagFilter
// ─────────────────────────────────────────────────────────────────────────────

std::string TrailingThinkingTagFilter::parse(std::string_view text, bool final, bool completed) {
    // Once literal content is latched, every call releases everything.
    if (literal_content_) return release_all(pending_ + std::string(text));
    // Mid-line text with no markup, line break or fence character cannot
    // change a tag, latch or line state.
    if (pending_.empty() && !current_line_blank_
        && text.find_first_of("\n\r<`~") == std::string_view::npos
        && marker_tail_.find('<') == std::string::npos
        && emitted_tail_.find('<') == std::string::npos) {
        marker_tail_ = marker_tail(marker_tail_ + std::string(text));
        return release_all(std::string(text));
    }
    pending_ += text;
    const std::string markers = marker_tail_ + std::string(text);
    // Bare closing tags are ambiguous in code or tagged examples: keep those
    // answers verbatim rather than guess which occurrence was intended.
    literal_content_ = literal_content_ || markers.find('`') != std::string::npos
        || markers.find("~~~") != std::string::npos || literal_opening_markup(markers);
    marker_tail_ = marker_tail(markers);
    for (const char c : text) {
        if (c == '\n') {
            previous_line_blank_ = current_line_blank_;
            current_line_blank_ = true;
            line_indent_ = 0;
        } else if (current_line_blank_ && (c == ' ' || c == '\t' || c == '\r')) {
            if (c != '\r') {
                line_indent_ = std::min(4, line_indent_ + (c == '\t' ? 4 - line_indent_ % 4 : 1));
            }
        } else {
            // Indented code cannot interrupt a paragraph.
            literal_content_ = literal_content_
                || (current_line_blank_ && previous_line_blank_ && line_indent_ >= 4);
            current_line_blank_ = false;
        }
    }

    const auto closing = closing_tag_line(pending_);
    std::ptrdiff_t candidate_start = closing
        ? static_cast<std::ptrdiff_t>(closing->index)
        : (pending_.rfind('\n') == std::string::npos
               ? -1 : static_cast<std::ptrdiff_t>(pending_.rfind('\n')));
    if (!closing && pending_.ends_with('\r')) {
        candidate_start = std::max(candidate_start, static_cast<std::ptrdiff_t>(pending_.size()) - 1);
    } else if (!closing && candidate_start >= 1 && pending_[static_cast<std::size_t>(candidate_start) - 1] == '\r') {
        --candidate_start;
    }
    if (!closing && candidate_start >= 0) {
        const std::string candidate =
            to_lower(trim_start(std::string_view(pending_).substr(static_cast<std::size_t>(candidate_start))));
        const bool tag_prefix = std::string_view("</think>").starts_with(candidate)
            || std::string_view("</thinking>").starts_with(candidate);
        // `^<\/(?:think|thinking)[ \t]*>?[ \t\r\n]*$`
        bool tag_line = false;
        if (candidate.starts_with("</think")) {
            for (const std::size_t name_end : {std::size_t{7}, std::size_t{10}}) {
                if (name_end == 10 && !candidate.starts_with("</thinking")) continue;
                std::size_t i = name_end;
                while (i < candidate.size() && (candidate[i] == ' ' || candidate[i] == '\t')) ++i;
                if (i < candidate.size() && candidate[i] == '>') ++i;
                while (i < candidate.size()
                       && (candidate[i] == ' ' || candidate[i] == '\t' || candidate[i] == '\r'
                           || candidate[i] == '\n')) {
                    ++i;
                }
                tag_line = tag_line || i == candidate.size();
            }
        }
        if (!tag_prefix && !tag_line) candidate_start = -1;
    }

    const std::string prefix = candidate_start >= 0
        ? pending_.substr(0, static_cast<std::size_t>(candidate_start)) : pending_;
    // Closing markup already released makes a later suffix ambiguous.
    literal_content_ = literal_content_ || (emitted_tail_ + prefix).find("</") != std::string::npos;
    const bool eligible = !literal_content_ && candidate_start >= 0
        && (has_visible_text_ || has_non_space(prefix))
        && pending_.size() - static_cast<std::size_t>(candidate_start) <= kMaxPendingLength;
    if (eligible && (!final || (completed && closing))) {
        if (final && closing) stripped_tag = true;
        pending_ = final ? std::string() : pending_.substr(static_cast<std::size_t>(candidate_start));
        has_visible_text_ = has_visible_text_ || has_non_space(prefix);
        note_released(prefix);
        return prefix;
    }

    std::string result = std::exchange(pending_, {});
    literal_content_ = literal_content_ || (emitted_tail_ + result).find("</") != std::string::npos;
    has_visible_text_ = has_visible_text_ || has_non_space(result);
    note_released(result);
    return result;
}

std::string TrailingThinkingTagFilter::drain_whitespace() {
    if (pending_.empty() || has_non_space(pending_)) return {};
    std::string held = std::exchange(pending_, {});
    note_released(held);
    return held;
}

std::string TrailingThinkingTagFilter::release_all(std::string text) {
    pending_.clear();
    has_visible_text_ = has_visible_text_ || has_non_space(text);
    note_released(text);
    return text;
}

void TrailingThinkingTagFilter::note_released(std::string_view text) {
    emitted_tail_ += text;
    if (emitted_tail_.size() > kEmittedTailLength) {
        emitted_tail_.erase(0, emitted_tail_.size() - kEmittedTailLength);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// TaggedThinkingParser
// ─────────────────────────────────────────────────────────────────────────────

TaggedThinkingParser::Output TaggedThinkingParser::parse(std::string_view chunk, bool final) {
    static constexpr std::array<std::string_view, 2> kOpen{"<think>", "<thinking>"};
    static constexpr std::array<std::string_view, 2> kClose{"</think>", "</thinking>"};
    static constexpr std::size_t kMaxTag = 11;

    buffer_ += chunk;
    const std::string lowered = to_lower(buffer_);
    Output out;
    std::string segment;
    const auto append = [&] {
        if (segment.empty()) return;
        (thought_mode_ ? out.thought : out.text) += segment;
        segment.clear();
    };

    std::size_t i = 0;
    while (i < buffer_.size()) {
        const auto& tags = thought_mode_ ? kClose : kOpen;
        const auto matched = std::ranges::find_if(tags, [&](std::string_view tag) {
            return std::string_view(lowered).substr(i).starts_with(tag);
        });
        if (matched != tags.end()) {
            append();
            thought_mode_ = !thought_mode_;
            i += matched->size();
            continue;
        }
        const std::string_view remaining = std::string_view(lowered).substr(i);
        if (!final && remaining.size() <= kMaxTag
            && std::ranges::any_of(tags, [&](std::string_view tag) { return tag.starts_with(remaining); })) {
            break;
        }
        segment += buffer_[i];
        ++i;
    }
    append();
    buffer_.erase(0, i);
    return out;
}

// ─────────────────────────────────────────────────────────────────────────────
// ThinkingTagLeakGuard
// ─────────────────────────────────────────────────────────────────────────────

void ThinkingTagLeakGuard::configure(std::string_view model, std::string_view reasoning_protocol) {
    // default.ts isQwen3Model: any id containing "qwen3".
    tagged_after_reasoning_ = to_lower(model).find("qwen3") != std::string::npos;
    reasoning_protocol_ = std::string(reasoning_protocol);
}

void ThinkingTagLeakGuard::reset_attempt() {
    finish_seen_ = false;
    has_structured_reasoning_ = false;
    tag_in_reasoning_ = false;
    has_visible_content_ = false;
    at_visible_line_start_ = false;
    tool_calls_seen_ = false;
    reasoning_tail_.clear();
    pending_.reset();
    parser_.reset();
    trailing_.reset();
    held_.clear();
    unreleased_raw_.clear();
}

void ThinkingTagLeakGuard::release_held(std::vector<StreamChunk>& out) {
    for (auto& chunk : held_) out.push_back(std::move(chunk));
    held_.clear();
}

bool ThinkingTagLeakGuard::filter_chunk(StreamChunk chunk, bool finish, std::string_view finish_reason,
                                        bool pending_tool_calls, std::vector<StreamChunk>& out) {
    const std::string_view reasoning = chunk.reasoning_content;
    // A tag can be split across reasoning deltas: look at it with the tail
    // of what came before.
    const std::string reasoning_window = reasoning_tail_ + std::string(reasoning);
    if (find_tag(reasoning_window)) tag_in_reasoning_ = true;
    reasoning_tail_ = reasoning_window.substr(reasoning_window.size() - std::min<std::size_t>(
        reasoning_window.size(), kReasoningTailLength));
    if (!chunk.tools.empty()) tool_calls_seen_ = true;
    // completedNormally: a STOP-equivalent finish whose reasoning carried no tag.
    const std::string reason = to_lower(finish_reason);
    const bool completed = (reason.empty() || reason == "stop" || reason == "tool_use"
                            || reason == "tool_calls" || reason == "function_call")
        && !find_tag(reasoning);

    const std::string text = std::exchange(chunk.content, {});
    std::string visible;
    std::string thought;
    if (!text.empty() || finish) {
        const std::string candidate = (pending_ ? pending_->text : std::string()) + text;
        const auto lead = leading_tag(candidate);
        if (tagged_after_reasoning_ && (has_structured_reasoning_ || !reasoning.empty()) && lead
            && !lead->closing) {
            // A tagged block after structured reasoning is more reasoning.
            if (!parser_) parser_.emplace();
            pending_.reset();
            const std::string drained = trailing_ ? trailing_->drain_whitespace() : std::string();
            auto parsed = parser_->parse(drained + candidate, finish);
            visible = std::move(parsed.text);
            thought = std::move(parsed.thought);
        } else if (parser_) {
            auto parsed = parser_->parse(text, finish);
            visible = std::move(parsed.text);
            thought = std::move(parsed.thought);
        } else {
            if (!trailing_) trailing_.emplace();
            visible = trailing_->parse(text, finish || tag_in_reasoning_, completed && !tag_in_reasoning_);
            trailing_->stripped_tag = false;
        }
    }
    if (finish && tagged_after_reasoning_ && parser_ && parser_->has_unclosed_thought()) return true;
    if (!reasoning.empty()) has_structured_reasoning_ = true;
    if (!thought.empty()) {
        chunk.reasoning_content += thought;
        if (chunk.reasoning_protocol.empty()) chunk.reasoning_protocol = reasoning_protocol_;
    }

    const std::optional<Candidate> prior = pending_;
    // A held closing tag the trailing filter releases again is not a second
    // tag. An undecided prefix is never dropped: the model may repeat it.
    const auto replayed_closing = standalone_tag(visible, /*closing=*/true);
    if (prior && !prior->closing_tag.empty() && replayed_closing
        && to_lower(*replayed_closing) == prior->closing_tag) {
        visible.clear();
    }
    const std::string combined = (prior ? prior->text : std::string()) + visible;
    const bool structured = has_structured_reasoning_;
    using thinking_tags::PrefixState;
    const PrefixState state = structured || has_visible_content_
        ? PrefixState::Clean : thinking_tags::classify_prefix(combined, finish);
    const bool can_start = !has_visible_content_ && !visible.empty()
        && ((structured && thinking_tags::can_be_standalone_tag_prefix(combined))
            || state != PrefixState::Clean);

    if (prior || can_start) {
        const auto closing_name = standalone_tag(combined, /*closing=*/true);
        const bool opening = standalone_tag(combined, /*closing=*/false).has_value();
        const bool possible = thinking_tags::can_be_standalone_tag_prefix(combined)
            || state == PrefixState::Pending || state == PrefixState::Suspicious;
        const bool finished_whitespace = finish && !closing_name && !has_non_space(combined);
        const auto lead = leading_tag(combined);
        const bool confirmed_opening = lead && !lead->closing;
        const std::size_t trimmed_length = trim_start(combined).size();
        // The length cap releases undecided prefixes so ordinary content is
        // not held forever; a complete opening tag stays held until it closes.
        const bool release_content_only = state == PrefixState::Pending && !confirmed_opening
            && (finish || trimmed_length > kMaxCandidateLength);

        if (state == PrefixState::Leaked) return true;
        if (opening && structured) return true;
        if (prior && !prior->closing_tag.empty() && !closing_name) return true;

        if (finished_whitespace || release_content_only) {
            visible = combined;
            pending_.reset();
        } else if (possible) {
            if (!confirmed_opening && !closing_name && trimmed_length > kMaxCandidateLength) return true;
            pending_ = closing_name
                ? Candidate{"</" + to_lower(*closing_name) + ">", to_lower(*closing_name)}
                : Candidate{combined, {}};
            visible.clear();
            if (finish && !closing_name) return true;
        } else if (prior) {
            visible = combined;
            pending_.reset();
        }
    }

    const bool leaked_tag = structured
        && ((!has_visible_content_ && leading_tag(visible))
            || (tag_in_reasoning_
                && (closing_tag_starts_line(visible)
                    || (at_visible_line_start_ && leading_closing_tag(visible)))));
    if (has_non_space(visible)) has_visible_content_ = true;
    if (!visible.empty() && tag_in_reasoning_) {
        const std::size_t line_break = visible.rfind('\n');
        const std::string_view suffix = line_break == std::string::npos
            ? std::string_view(visible) : std::string_view(visible).substr(line_break + 1);
        at_visible_line_start_ = (line_break != std::string::npos || at_visible_line_start_)
            && std::ranges::all_of(suffix, is_line_space);
    }
    if (leaked_tag) return true;

    // A lone closing tag after reasoning is tolerated only on a clean
    // tool-call finish; anything else is a leak.
    if (finish && pending_ && !pending_->closing_tag.empty()) {
        if (tag_in_reasoning_ || (reason != "tool_use" && reason != "tool_calls")
            || !(pending_tool_calls || tool_calls_seen_)) {
            return true;
        }
        pending_.reset();
    }

    chunk.content = std::move(visible);
    // Reasoning that carried tags, or a held candidate, makes the whole turn
    // untrusted until it finishes.
    const bool hold = !finish && (tag_in_reasoning_ || pending_.has_value());
    if (hold) {
        if (has_content(chunk)) held_.push_back(std::move(chunk));
    } else {
        release_held(out);
        if (has_content(chunk)) out.push_back(std::move(chunk));
    }
    return false;
}

bool ThinkingTagLeakGuard::finish_stream(std::vector<StreamChunk>& out) {
    if (pending_ && pending_->closing_tag.empty() && !has_non_space(pending_->text)) {
        pending_.reset();
        release_held(out);
    } else if (pending_ || (tagged_after_reasoning_ && parser_ && parser_->has_unclosed_thought())) {
        return true;
    }
    const bool was_holding = !held_.empty();
    release_held(out);
    // A stream that ended without a finish reason still owes the tail the
    // trailing filter holds, unless that tail belongs to a held turn.
    if (!finish_seen_ && !tag_in_reasoning_ && !was_holding && !parser_ && trailing_) {
        std::string tail = trailing_->parse({}, true, true);
        trailing_->stripped_tag = false;
        if (!tail.empty()) out.push_back(StreamChunk{.content = std::move(tail)});
    }
    return false;
}

void ThinkingTagLeakGuard::apply(ParseResult& result, bool pending_tool_calls) {
    if (stepped_aside_ || result.stream_error) return;
    const bool finish = !result.stop_reason.empty() && !finish_seen_;
    // Raw chunks stay recorded until nothing of theirs is held any more.
    const auto settle_raw = [&] {
        if (held_.empty() && !pending_) unreleased_raw_.clear();
    };

    std::vector<StreamChunk> out;
    bool leaked = false;
    if (result.chunks.empty()) {
        if (finish) leaked = filter_chunk({}, true, result.stop_reason, pending_tool_calls, out);
    } else {
        for (std::size_t i = 0; i < result.chunks.size() && !leaked; ++i) {
            const bool last = i + 1 == result.chunks.size();
            unreleased_raw_.push_back(result.chunks[i]);
            leaked = filter_chunk(std::move(result.chunks[i]), finish && last,
                                  last ? std::string_view(result.stop_reason) : std::string_view(),
                                  pending_tool_calls, out);
            if (!leaked) settle_raw();
        }
    }
    if (finish) finish_seen_ = true;
    if (!leaked && result.done) leaked = finish_stream(out);

    if (!leaked) {
        settle_raw();
        result.chunks = std::move(out);
        return;
    }
    if (leak_retries_ < kMaxLeakRetries) {
        ++leak_retries_;
        result.chunks.clear();
        result.done = false;
        result.stream_error = true;
        result.retryable_stream_error = true;
        result.stream_error_type = std::string(kLeakErrorType);
        result.stream_error_message = "Model response leaked thinking tags.";
        return;
    }
    // Retries spent: hand over what the model wrote, as it wrote it.
    stepped_aside_ = true;
    result.chunks = std::exchange(unreleased_raw_, {});
    held_.clear();
}

} // namespace core::llm::protocols
