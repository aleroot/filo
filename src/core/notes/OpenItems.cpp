#include "OpenItems.hpp"

#include "core/utils/StringUtils.hpp"

#include <algorithm>
#include <array>
#include <utility>

namespace core::notes {
namespace {

using core::utils::str::trim_ascii_view;

[[nodiscard]] constexpr bool is_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

[[nodiscard]] std::string_view trim_start(std::string_view text) noexcept {
    while (!text.empty() && is_space(text.front())) text.remove_prefix(1);
    return text;
}

[[nodiscard]] constexpr char lower(char c) noexcept {
    return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
}

[[nodiscard]] constexpr bool is_digit(char c) noexcept { return c >= '0' && c <= '9'; }

/// A word character for a `\b` boundary. Every byte of a multi-byte UTF-8
/// character counts, as the letters they encode would.
[[nodiscard]] constexpr bool is_word(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || is_digit(c) || c == '_'
        || static_cast<unsigned char>(c) >= 0x80;
}

/// @p text starts with @p word, ASCII case ignored, and the word ends there.
[[nodiscard]] bool starts_with_word(std::string_view text, std::string_view word) noexcept {
    if (text.size() < word.size()) return false;
    for (std::size_t i = 0; i < word.size(); ++i) {
        if (lower(text[i]) != word[i]) return false;
    }
    return text.size() == word.size() || !is_word(text[word.size()]);
}

/// Nested blockquote marks, with or without spaces between them.
[[nodiscard]] std::pair<std::size_t, std::string_view> blockquote(std::string_view line) noexcept {
    std::size_t depth = 0;
    while (!line.empty() && line.front() == '>') {
        ++depth;
        line = trim_start(line.substr(1));
    }
    return {depth, line};
}

struct Fence {
    std::string_view marker;
    std::string_view info;
};

/// A code fence: three or more backticks or tildes. A backtick fence's info
/// string cannot hold a backtick, so ```` ```inline``` ```` opens nothing.
[[nodiscard]] std::optional<Fence> code_fence(std::string_view line) noexcept {
    if (line.empty() || (line.front() != '`' && line.front() != '~')) return std::nullopt;
    const char marker = line.front();
    std::size_t width = 0;
    while (width < line.size() && line[width] == marker) ++width;
    const auto info = line.substr(width);
    if (width < 3 || (marker == '`' && info.find('`') != std::string_view::npos)) {
        return std::nullopt;
    }
    return Fence{line.substr(0, width), info};
}

/// The text of an ATX heading: 1 to 6 `#`, then a space or the end of the
/// line. `#work` and `#project/x` are Obsidian or Logseq tags, not headings.
[[nodiscard]] std::optional<std::string_view> heading_text(std::string_view line) noexcept {
    std::size_t marks = 0;
    while (marks < line.size() && line[marks] == '#') ++marks;
    const auto rest = line.substr(marks);
    if (marks < 1 || marks > 6) return std::nullopt;
    if (!rest.empty() && rest.front() != ' ' && rest.front() != '\t') return std::nullopt;
    return trim_ascii_view(rest);
}

/// What follows a list marker (`-`, `*`, `+`, `1.` or `1)`) and its space.
[[nodiscard]] std::optional<std::string_view> after_list_marker(std::string_view line) noexcept {
    std::size_t digits = 0;
    while (digits < line.size() && is_digit(line[digits])) ++digits;
    std::string_view rest;
    if (digits == 0) {
        if (line.empty() || (line.front() != '-' && line.front() != '*' && line.front() != '+')) {
            return std::nullopt;
        }
        rest = line.substr(1);
    } else if (digits <= 9) {
        rest = line.substr(digits);
        if (rest.empty() || (rest.front() != '.' && rest.front() != ')')) return std::nullopt;
        rest.remove_prefix(1);
    } else {
        return std::nullopt;
    }
    if (rest.empty() || (rest.front() != ' ' && rest.front() != '\t')) return std::nullopt;
    return trim_start(rest);
}

/// The text of @p line outside comments, and the closing mark of a comment
/// still open at its end. @p open is the mark of a comment an earlier line
/// left open.
[[nodiscard]] std::pair<std::string, std::string_view> outside_comments(std::string_view line,
                                                                        std::string_view open) {
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 2> kComments{{
        {"%%", "%%"},
        {"<!--", "-->"},
    }};
    std::string out;
    std::string_view rest = line;
    while (true) {
        if (!open.empty()) {
            const auto end = rest.find(open);
            if (end == std::string_view::npos) return {std::move(out), open};
            rest.remove_prefix(end + open.size());
            open = {};
            continue;
        }
        std::size_t first = std::string_view::npos;
        const std::pair<std::string_view, std::string_view>* found = nullptr;
        for (const auto& comment : kComments) {
            const auto at = rest.find(comment.first);
            if (at < first) {
                first = at;
                found = &comment;
            }
        }
        if (found == nullptr) {
            out += rest;
            return {std::move(out), {}};
        }
        out += rest.substr(0, first);
        rest.remove_prefix(first + found->first.size());
        open = found->second;
    }
}

constexpr std::array<std::string_view, 5> kLogseqOpen{"TODO", "DOING", "LATER", "NOW", "WAITING"};
constexpr std::array<std::string_view, 3> kLogseqClosed{"DONE", "CANCELED", "CANCELLED"};

/// What follows a Logseq marker from @p markers: the marker in capitals, as
/// Logseq writes it, then a space. Returns the marker's length and the rest.
template <std::size_t N>
[[nodiscard]] std::optional<std::pair<std::size_t, std::string_view>> logseq_marker(
    std::string_view rest, const std::array<std::string_view, N>& markers) noexcept {
    for (const auto marker : markers) {
        if (!rest.starts_with(marker)) continue;
        const auto after = rest.substr(marker.size());
        if (!after.empty() && (after.front() == ' ' || after.front() == '\t')) {
            return std::pair{marker.size(), after};
        }
    }
    return std::nullopt;
}

/// Whitespace collapsed and at most kMaxOpenItemChars characters, the last
/// one an ellipsis when cut. Counts UTF-8 characters, never splits one.
[[nodiscard]] std::string cut(std::string_view text) {
    std::string clean;
    clean.reserve(text.size());
    bool pending_space = false;
    for (const char c : text) {
        if (is_space(c)) {
            pending_space = !clean.empty();
            continue;
        }
        if (pending_space) clean += ' ';
        pending_space = false;
        clean += c;
    }
    std::size_t chars = 0;
    for (std::size_t i = 0; i < clean.size(); ++i) {
        if ((static_cast<unsigned char>(clean[i]) & 0xC0U) == 0x80U) continue;
        if (chars == kMaxOpenItemChars - 1) {
            // Is there more than this one last character?
            std::size_t next = i + 1;
            while (next < clean.size() && (static_cast<unsigned char>(clean[next]) & 0xC0U) == 0x80U) {
                ++next;
            }
            if (next >= clean.size()) return clean;
            clean.resize(i);
            clean += "…";
            return clean;
        }
        ++chars;
    }
    return clean;
}

/// Idea words a line may start with, lower case, longest spelling first so
/// `next steps` is tried before `next`.
constexpr std::string_view kIdeaWords[] = {
    "next steps", "next step", "next", "todo", "ideas", "idea", "idee", "later", "someday",
    "follow-ups", "follow ups", "followups", "follow-up", "follow up", "followup", "backlog",
    "not done", "wishlist", "open questions", "open question",
    // Italian.
    "da fare", "prossimi passi", "prossimo passo", "più avanti", "in sospeso",
};

/// Words that make a heading an idea heading, found anywhere in it.
constexpr std::string_view kIdeaHeadingWords[] = {
    "ideas", "idea", "to-dos", "to dos", "todos", "to-do", "to do", "todo", "next steps",
    "next step", "later", "someday", "backlog", "wishlist", "follow-ups", "follow ups",
    "followups", "follow-up", "follow up", "followup", "not done", "open questions",
    "open question", "roadmap", "plans", "plan",
    // Italian.
    "idee", "cose da fare", "da fare", "prossimi passi", "prossimo passo", "in sospeso",
    "piani",
};

} // namespace

std::vector<std::string_view> split_lines(std::string_view text) {
    std::vector<std::string_view> lines;
    while (!text.empty()) {
        const auto end = text.find('\n');
        auto line = text.substr(0, end);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        lines.push_back(line);
        if (end == std::string_view::npos) break;
        text.remove_prefix(end + 1);
    }
    return lines;
}

bool starts_like_idea(std::string_view line) {
    // Optional list marker: `-`/`*`/`+` or digits then `.`/`)`, then whitespace.
    std::string_view rest = line;
    if (!rest.empty() && (rest.front() == '-' || rest.front() == '*' || rest.front() == '+')
        && rest.size() > 1 && is_space(rest[1])) {
        rest = trim_start(rest.substr(1));
    } else {
        std::size_t digits = 0;
        while (digits < rest.size() && is_digit(rest[digits])) ++digits;
        if (digits > 0 && digits + 1 < rest.size()
            && (rest[digits] == '.' || rest[digits] == ')') && is_space(rest[digits + 1])) {
            rest = trim_start(rest.substr(digits + 1));
        }
    }
    const auto strip_emphasis = [](std::string_view text) {
        if (text.starts_with("**") || text.starts_with("__")) text.remove_prefix(2);
        return text;
    };
    rest = strip_emphasis(rest);
    for (const auto word : kIdeaWords) {
        if (!starts_with_word(rest, word)) continue;
        auto after = trim_start(rest.substr(word.size()));
        after = trim_start(strip_emphasis(after));
        if (after.starts_with(':') || after.starts_with('-') || after.starts_with("–")) return true;
    }
    return false;
}

bool idea_heading(std::string_view heading) {
    for (std::size_t at = 0; at < heading.size(); ++at) {
        if (at > 0 && is_word(heading[at - 1])) continue;
        const auto rest = heading.substr(at);
        for (const auto word : kIdeaHeadingWords) {
            if (starts_with_word(rest, word)) return true;
        }
    }
    return false;
}

std::vector<OpenItem> open_items(std::string_view text, OpenItemOptions options) {
    const bool comments = options.markdown_comments;
    const auto lines = split_lines(text);
    std::vector<OpenItem> out;
    std::string heading;
    struct OpenFence {
        std::size_t depth;
        std::string marker;
    };
    std::optional<OpenFence> open_fence;
    std::string_view open_comment;
    bool skip_next = false;
    bool front_matter = !lines.empty() && trim_ascii_view(lines.front()) == "---"
        && std::any_of(lines.begin() + 1, lines.end(),
                       [](std::string_view line) { return trim_ascii_view(line) == "---"; });

    for (std::size_t i = 0; i < lines.size(); ++i) {
        const auto raw = lines[i];
        if (skip_next) {
            skip_next = false;
            continue;
        }
        // Front matter and fences are read from the raw line, so a `%%` or
        // `<!--` in a YAML value or a fence's info string opens no comment.
        if (front_matter) {
            if (i > 0 && trim_ascii_view(raw) == "---") front_matter = false;
            continue;
        }
        const auto [depth, quoted] = blockquote(trim_ascii_view(raw));
        const auto fence = code_fence(quoted);
        // A quoted fence ends with its quote. Deeper quote marks inside it are literal.
        if (open_fence && depth >= open_fence->depth) {
            if (depth == open_fence->depth && fence && fence->info.empty()
                && fence->marker.starts_with(open_fence->marker)) {
                open_fence.reset();
            }
            continue;
        }
        open_fence.reset();
        if (open_comment.empty() && fence) {
            open_fence = OpenFence{depth, std::string(fence->marker)};
            continue;
        }
        std::string visible;
        std::string_view line = quoted;
        if (comments
            && (!open_comment.empty() || quoted.find("%%") != std::string_view::npos
                || quoted.find("<!--") != std::string_view::npos)) {
            std::tie(visible, open_comment) = outside_comments(quoted, open_comment);
            line = trim_ascii_view(visible);
        }
        if (const auto inner = code_fence(line)) {
            open_fence = OpenFence{depth, std::string(inner->marker)};
            continue;
        }
        if (line.empty()) continue;
        // A heading inside a quote must not change the surrounding note's heading.
        if (depth == 0) {
            if (const auto h = heading_text(line)) {
                heading = std::string(*h);
                continue;
            }
        }
        const bool is_setext = depth == 0 && !after_list_marker(line) && i + 1 < lines.size()
            && [&] {
                   const auto next = trim_ascii_view(lines[i + 1]);
                   return !next.empty()
                       && (std::ranges::all_of(next, [](char c) { return c == '='; })
                           || std::ranges::all_of(next, [](char c) { return c == '-'; }));
               }();
        if (is_setext) {
            heading = std::string(line);
            skip_next = true;
            continue;
        }

        const auto item = after_list_marker(line);
        std::optional<std::string_view> unchecked;
        OpenItemKind kind = OpenItemKind::Checkbox;
        if (item) {
            if (item->starts_with("[ ]")) {
                unchecked = trim_ascii_view(item->substr(3));
            } else if (const auto task = logseq_marker(*item, kLogseqOpen);
                       task && trim_ascii_view(task->second).size() >= 8) {
                // A short Logseq task is left to the line rules below, so it
                // still counts under a heading like `# TODO`.
                unchecked = trim_ascii_view(task->second);
                kind = OpenItemKind::LogseqTask;
            }
        }
        // `[-]` is a cancelled task (Obsidian): closed, like a checked box.
        // Logseq's DONE and CANCELED blocks are closed the same way.
        const bool checked = item
            && (item->starts_with("[x]") || item->starts_with("[X]") || item->starts_with("[-]")
                || logseq_marker(*item, kLogseqClosed));
        const bool list_item = item && !checked;
        if (unchecked) {
            if (unchecked->size() < std::max<std::size_t>(options.min_task_chars, 1)) continue;
        } else if (starts_like_idea(line)) {
            kind = OpenItemKind::Marker;
        } else if (list_item && idea_heading(heading) && line.size() >= 12) {
            kind = OpenItemKind::UnderHeading;
        } else {
            continue;
        }

        std::string item_text(unchecked.value_or(line));
        // A comment left open on this line hides the lines after it.
        const std::size_t continues = open_comment.empty() ? 2 : 0;
        for (std::size_t j = i + 1; j < lines.size() && j <= i + continues; ++j) {
            const auto [next_depth, next] = blockquote(trim_ascii_view(lines[j]));
            if (next_depth != depth || next.empty() || (depth > 0 && next.starts_with("[!"))
                || (comments
                    && (next.find("%%") != std::string_view::npos
                        || next.find("<!--") != std::string_view::npos))
                || heading_text(next) || after_list_marker(next) || code_fence(next)
                || starts_like_idea(next)) {
                break;
            }
            item_text += ' ';
            item_text += next;
        }
        out.push_back(OpenItem{
            .text = cut(item_text),
            .heading = heading,
            .line = i + 1,
            .kind = kind,
        });
    }
    return out;
}

std::optional<std::string> mark_item_done(std::string_view text, std::size_t line) {
    if (line == 0) return std::nullopt;
    std::size_t begin = 0;
    for (std::size_t current = 1; current < line; ++current) {
        const auto end = text.find('\n', begin);
        if (end == std::string_view::npos) return std::nullopt;
        begin = end + 1;
    }
    if (begin >= text.size()) return std::nullopt;
    const auto end = std::min(text.find('\n', begin), text.size());
    const std::string_view raw = text.substr(begin, end - begin);

    // Find where the list item's content starts within the raw line, past
    // indentation and quote marks, keeping offsets into @p text.
    std::string_view rest = trim_start(raw);
    while (!rest.empty() && rest.front() == '>') rest = trim_start(rest.substr(1));
    const auto item = after_list_marker(rest);
    if (!item) return std::nullopt;
    const auto offset = static_cast<std::size_t>(item->data() - text.data());

    std::string result(text);
    if (item->starts_with("[ ]")) {
        result[offset + 1] = 'x';
        return result;
    }
    if (const auto task = logseq_marker(*item, kLogseqOpen)) {
        result.replace(offset, task->first, "DONE");
        return result;
    }
    return std::nullopt;
}

} // namespace core::notes
