#include "PromptReference.hpp"

#include "MentionSyntax.hpp"
#include "PromptCode.hpp"
#include "../utils/AsciiUtils.hpp"
#include "../utils/StringUtils.hpp"

#include <algorithm>

namespace core::context {

namespace {

namespace ascii = core::utils::ascii;

[[nodiscard]] constexpr bool is_space(char ch) noexcept {
    return ascii::is_space(static_cast<unsigned char>(ch));
}

[[nodiscard]] bool is_sigil_at_boundary(std::string_view input, std::size_t pos, char sigil) noexcept {
    return input[pos] == sigil && is_mention_boundary(input, pos);
}

[[nodiscard]] std::size_t end_of_word(std::string_view input, std::size_t from) noexcept {
    while (from < input.size() && !is_space(input[from])) ++from;
    return from;
}

[[nodiscard]] std::size_t quoted_end(std::string_view input, std::size_t start) noexcept {
    for (std::size_t at = start; at < input.size(); ++at) {
        if (input[at] == '\n' || input[at] == '\r') return at;
        if (input[at] == '\\' && at + 1 < input.size()
            && (input[at + 1] == '"' || input[at + 1] == '\\')) {
            ++at;
        } else if (input[at] == '"') {
            return at;
        }
    }
    return input.size();
}

[[nodiscard]] std::string unescape_name(std::string_view value) {
    std::string out;
    for (std::size_t at = 0; at < value.size(); ++at) {
        if (value[at] == '\\' && at + 1 < value.size()
            && (value[at + 1] == '"' || value[at + 1] == '\\')) ++at;
        out.push_back(value[at]);
    }
    return out;
}

} // namespace

std::optional<ActivePromptReference> find_active_prompt_reference(std::string_view input,
                                                                  std::size_t cursor,
                                                                  char sigil) {
    cursor = std::min(cursor, input.size());
    // A title search is a few words; scanning further back would revive a
    // sigil from an earlier sentence.
    constexpr std::size_t kMaxQueryBytes = 80;

    // A sigil inside a quoted name belongs to that name, not a nested picker.
    std::optional<std::size_t> quoted_start;
    const auto newline = input.substr(0, cursor).rfind('\n');
    const auto line_start = newline == std::string_view::npos ? 0 : newline + 1;
    for (std::size_t at = line_start; at < cursor; ++at) {
        if (!is_sigil_at_boundary(input, at, sigil) || at + 1 >= input.size()
            || input[at + 1] != '"') continue;
        const auto close = quoted_end(input, at + 2);
        const bool closed = close < input.size() && input[close] == '"';
        if (cursor <= close + (closed ? 1 : 0)) {
            quoted_start = at;
            break;
        }
        at = close;
    }

    for (std::size_t pos = cursor; pos-- > 0;) {
        if (input[pos] == '\n' || cursor - pos > kMaxQueryBytes + 1) return std::nullopt;
        if (quoted_start && pos != *quoted_start) continue;
        if (!is_sigil_at_boundary(input, pos, sigil)) continue;

        // The nearest sigil decides: `# Heading`, `##` and `#word ` never open.
        std::string_view query = input.substr(pos + 1, cursor - pos - 1);
        if (!query.empty()
            && (is_space(query.front()) || query.front() == sigil || is_space(query.back()))) {
            return std::nullopt;
        }
        if (is_inside_prompt_code(input, pos)) return std::nullopt;

        std::size_t end = end_of_word(input, cursor);
        if (pos + 1 < input.size() && input[pos + 1] == '"') {
            const auto close = quoted_end(input, pos + 2);
            const bool closed = close < input.size() && input[close] == '"';
            if (cursor > close + (closed ? 1 : 0)) return std::nullopt;
            end = close + (closed ? 1 : 0);
        } else {
            while (end > pos + 1 && is_trailing_mention_punctuation(input[end - 1])) --end;
            if (cursor > end) query = input.substr(pos + 1, end - pos - 1);
        }

        return ActivePromptReference{
            .replace_begin = pos,
            .replace_end = end,
            .query = std::string(query),
        };
    }
    return std::nullopt;
}

std::string prompt_reference_text(char sigil, std::string_view name) {
    const bool reads_as_one_word = !name.empty() && name.front() != '"'
        && !is_trailing_mention_punctuation(name.back())
        && std::ranges::none_of(name, is_space);
    std::string out(1, sigil);
    if (reads_as_one_word) {
        out.append(name);
        return out;
    }
    out.push_back('"');
    for (const char ch : name) {
        if (ch == '"' || ch == '\\') out.push_back('\\');
        out.push_back(ch);
    }
    out.push_back('"');
    return out;
}

PromptReferenceCompletion apply_prompt_reference_completion(std::string_view input,
                                                            const ActivePromptReference& active,
                                                            char sigil,
                                                            std::string_view name) {
    const std::size_t begin = std::min(active.replace_begin, input.size());
    std::size_t end = std::clamp(active.replace_end, begin, input.size());

    PromptReferenceCompletion out;
    out.text.reserve(input.size() + name.size() + 4);
    out.text.append(input.substr(0, begin));
    out.text.append(prompt_reference_text(sigil, name));
    // Sentence punctuation belongs to the surrounding draft. Keep it beside
    // the name, and put the separator/cursor after it.
    while (end < input.size() && is_trailing_mention_punctuation(input[end])) {
        out.text.push_back(input[end++]);
    }
    out.cursor = out.text.size() + 1;  // past the space that follows the name
    // A following space closes the picker (see find_active_prompt_reference).
    if (end >= input.size() || input[end] != ' ') out.text.push_back(' ');
    out.text.append(input.substr(end));
    return out;
}

std::optional<PromptReferenceToken> parse_prompt_reference_token(std::string_view input,
                                                                 std::size_t pos,
                                                                 char sigil,
                                                                 PromptReferenceNamePredicate is_name) {
    if (pos >= input.size() || !is_sigil_at_boundary(input, pos, sigil)) return std::nullopt;

    const std::size_t start = pos + 1;
    if (start < input.size() && input[start] == '"') {
        const std::size_t close = quoted_end(input, start + 1);
        if (close >= input.size() || input[close] != '"') return std::nullopt;
        std::string target = core::utils::str::trim_ascii_copy(
            unescape_name(input.substr(start + 1, close - start - 1)));
        if (target.empty()) return std::nullopt;
        return PromptReferenceToken{.target = std::move(target), .quoted = true, .end = close + 1};
    }

    const std::size_t end = end_of_word(input, start);
    std::size_t name_end = end;
    while (name_end > start && is_trailing_mention_punctuation(input[name_end - 1])) {
        --name_end;
    }

    const std::string_view name = input.substr(start, name_end - start);
    if (name.empty() || !is_name(name)) return std::nullopt;
    return PromptReferenceToken{
        .target = std::string(name),
        .quoted = false,
        .end = end,
        .trailing_suffix = std::string(input.substr(name_end, end - name_end)),
    };
}

std::vector<PromptReferenceSpan> scan_prompt_references(std::string_view input,
                                                        char sigil,
                                                        PromptReferenceNamePredicate is_name) {
    std::vector<PromptReferenceSpan> spans;
    PromptCodeCursor code(input);
    for (std::size_t at = input.find(sigil); at != std::string_view::npos;
         at = input.find(sigil, at + 1)) {
        if (code.contains(at)) {
            at = code.end_at(at) - 1;
            continue;
        }
        auto token = parse_prompt_reference_token(input, at, sigil, is_name);
        if (!token.has_value()) continue;
        const std::size_t end = token->end - token->trailing_suffix.size();
        spans.push_back({.begin = at, .end = end, .token = std::move(*token)});
        at = spans.back().token.end - 1;
    }
    return spans;
}

std::vector<std::string> prompt_reference_terms(std::string_view query) {
    std::vector<std::string> terms;
    std::string current;
    const auto flush = [&] {
        if (!current.empty()) terms.push_back(core::utils::str::to_lower_ascii_copy(current));
        current.clear();
    };
    for (const char ch : unescape_name(query)) {
        if (is_space(ch) || ch == '"') {
            flush();
        } else {
            current.push_back(ch);
        }
    }
    flush();
    return terms;
}

} // namespace core::context
