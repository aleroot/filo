#include "PatchTargets.hpp"

#include <algorithm>
#include <cctype>
#include <format>
#include <optional>
#include <ranges>
#include <string>
#include <vector>

namespace core::tools {
namespace {

std::string trim_ascii(std::string_view input) {
    std::size_t start = 0;
    while (start < input.size()
           && std::isspace(static_cast<unsigned char>(input[start])) != 0) {
        ++start;
    }

    std::size_t end = input.size();
    while (end > start
           && std::isspace(static_cast<unsigned char>(input[end - 1])) != 0) {
        --end;
    }
    return std::string(input.substr(start, end - start));
}

std::optional<std::string> extract_patch_path(std::string_view line) {
    if (!(line.starts_with("--- ") || line.starts_with("+++ "))) {
        return std::nullopt;
    }

    std::string raw = trim_ascii(line.substr(4));
    if (raw.empty()) {
        return std::nullopt;
    }

    const auto tab_pos = raw.find('\t');
    if (tab_pos != std::string::npos) {
        raw.erase(tab_pos);
        raw = trim_ascii(raw);
    }

    if (raw == "/dev/null") {
        return std::nullopt;
    }

    if ((raw.starts_with("a/") || raw.starts_with("b/")) && raw.size() > 2) {
        raw.erase(0, 2);
    }

    if (raw.size() >= 2 && raw.front() == '"' && raw.back() == '"') {
        raw = raw.substr(1, raw.size() - 2);
    }

    if (raw.empty()) {
        return std::nullopt;
    }
    return raw;
}

struct Line {
    std::string_view text; ///< Without its line ending.
    bool cr = false;       ///< Whether the line ending was "\r\n".
};

[[nodiscard]] std::vector<Line> split_lines(std::string_view text) {
    std::vector<Line> lines;
    while (!text.empty()) {
        const auto newline = text.find('\n');
        auto line = text.substr(0, newline == std::string_view::npos ? text.size() : newline);
        const bool cr = line.ends_with('\r');
        if (cr) line.remove_suffix(1);
        lines.push_back({line, cr});
        if (newline == std::string_view::npos) break;
        text.remove_prefix(newline + 1);
    }
    return lines;
}

[[nodiscard]] std::string_view trim_trailing(std::string_view line) noexcept {
    while (!line.empty() && (line.back() == ' ' || line.back() == '\t')) line.remove_suffix(1);
    return line;
}

[[nodiscard]] bool is_codex_envelope(std::string_view text) noexcept {
    bool any = false;
    bool codex = false;
    for (const auto& line : split_lines(text)) {
        if (any) break;
        if (trim_trailing(line.text).empty()) continue;
        any = true;
        codex = trim_trailing(line.text) == "*** Begin Patch";
    }
    return codex;
}

[[nodiscard]] std::optional<std::string> codex_path(std::string_view line, std::string_view prefix) {
    const auto trimmed = trim_trailing(line);
    if (!trimmed.starts_with(prefix)) return std::nullopt;
    auto path = trim_ascii(trimmed.substr(prefix.size()));
    if (path.empty()) return std::nullopt;
    return path;
}

std::vector<std::string> codex_target_paths(std::string_view patch_text) {
    std::vector<std::string> paths;
    for (const auto& line : split_lines(patch_text)) {
        for (const auto prefix : {
                 std::string_view{"*** Update File: "},
                 std::string_view{"*** Add File: "},
                 std::string_view{"*** Delete File: "},
                 std::string_view{"*** Move to: "}}) {
            if (auto path = codex_path(line.text, prefix)) {
                paths.push_back(std::move(*path));
                break;
            }
        }
    }
    return paths;
}

enum class HunkSide { None, Old, New, Both, Meta };

[[nodiscard]] HunkSide hunk_side(std::string_view line) noexcept {
    if (line.starts_with("\\")) return HunkSide::Meta;
    if (line.empty() || line.front() == ' ') return HunkSide::Both;
    if (line.front() == '-' && !line.starts_with("--- ")) return HunkSide::Old;
    if (line.front() == '+' && !line.starts_with("+++ ")) return HunkSide::New;
    return HunkSide::None;
}

struct HunkHeader {
    int old_start = 0;
    int old_count = 1;
    int new_start = 0;
    int new_count = 1;
    std::string_view tail; ///< What follows the closing "@@", e.g. a function name.

    /// The same hunk, with the counts its body was found to have.
    [[nodiscard]] std::string recounted(int old_lines, int new_lines) const {
        return std::format("@@ -{},{} +{},{} @@{}", old_start, old_lines, new_start, new_lines, tail);
    }
};

/// A hunk header "@@ -old +new @@tail", or nullopt when the line is not one
/// with line numbers: a bare "@@" has nothing to recount from.
[[nodiscard]] std::optional<HunkHeader> parse_hunk_header(std::string_view line) {
    if (!line.starts_with("@@ ")) return std::nullopt;
    auto rest = line.substr(3);
    // A line number or count too large for an int is not a hunk header.
    constexpr int kMaxNumber = 1'000'000'000;
    const auto number = [&]() -> std::optional<int> {
        if (rest.empty() || std::isdigit(static_cast<unsigned char>(rest.front())) == 0) {
            return std::nullopt;
        }
        int value = 0;
        std::size_t index = 0;
        while (index < rest.size() && std::isdigit(static_cast<unsigned char>(rest[index])) != 0) {
            if (value > kMaxNumber / 10) return std::nullopt;
            value = value * 10 + (rest[index] - '0');
            ++index;
        }
        if (value > kMaxNumber) return std::nullopt;
        rest.remove_prefix(index);
        return value;
    };
    const auto range = [&](char sign, int& start, int& count) {
        if (rest.empty() || rest.front() != sign) return false;
        rest.remove_prefix(1);
        const auto parsed_start = number();
        if (!parsed_start) return false;
        start = *parsed_start;
        count = 1;
        if (!rest.empty() && rest.front() == ',') {
            rest.remove_prefix(1);
            const auto parsed_count = number();
            if (!parsed_count) return false;
            count = *parsed_count;
        }
        return true;
    };
    HunkHeader header;
    if (!range('-', header.old_start, header.old_count)
        || rest.empty() || rest.front() != ' ') return std::nullopt;
    rest.remove_prefix(1);
    if (!range('+', header.new_start, header.new_count) || !rest.starts_with(" @@")) return std::nullopt;
    header.tail = rest.substr(3);
    return header;
}

/// The first line at or after @p from that cannot belong to a hunk body.
[[nodiscard]] std::size_t hunk_body_end(const std::vector<Line>& lines, std::size_t from) {
    std::size_t end = from;
    while (end < lines.size() && hunk_side(lines[end].text) != HunkSide::None) ++end;
    return end;
}

/// Whether @p line could be part of a hunk: a body line, or one that reads
/// like a hunk or file header.
[[nodiscard]] bool could_be_hunk_line(std::string_view line) noexcept {
    return hunk_side(line) != HunkSide::None
        || line.starts_with("@@") || line.starts_with("--- ") || line.starts_with("+++ ");
}

/// Whether a hunk body that ends at @p at is followed by something patch(1)
/// reads as outside that hunk: the next hunk, a file header, a "diff" or
/// "Index:" line, or trailing text that no hunk line follows. A body that
/// stops anywhere else was cut short, and must not be recounted.
[[nodiscard]] bool ends_at_recognised_boundary(const std::vector<Line>& lines, std::size_t at) {
    if (at >= lines.size()) return true;
    const auto stop = lines[at].text;
    if (stop.starts_with("@@") || stop.starts_with("diff ") || stop.starts_with("Index: ")) return true;
    if (stop.starts_with("--- ") && at + 1 < lines.size() && lines[at + 1].text.starts_with("+++ ")) {
        return true;
    }
    return std::all_of(lines.begin() + static_cast<std::ptrdiff_t>(at), lines.end(),
                       [](const Line& line) { return !could_be_hunk_line(line.text); });
}

/// Old-file and new-file lines of the body in [from, to).
[[nodiscard]] HunkHeader count_hunk_body(const std::vector<Line>& lines,
                                         std::size_t from,
                                         std::size_t to) {
    HunkHeader body{.old_count = 0, .new_count = 0};
    for (std::size_t j = from; j < to; ++j) {
        const auto side = hunk_side(lines[j].text);
        if (side == HunkSide::Old || side == HunkSide::Both) ++body.old_count;
        if (side == HunkSide::New || side == HunkSide::Both) ++body.new_count;
    }
    return body;
}

} // namespace

std::vector<std::string> patch_target_paths(std::string_view patch_text) {
    if (is_codex_patch(patch_text)) return codex_target_paths(patch_text);

    std::vector<std::string> paths;
    for (const auto& line : split_lines(patch_text)) {
        if (auto path = extract_patch_path(line.text)) paths.push_back(std::move(*path));
    }
    return paths;
}

bool is_codex_patch(std::string_view patch_text) noexcept {
    return is_codex_envelope(patch_text);
}

std::vector<PatchMove> patch_moves(std::string_view patch_text) {
    std::vector<PatchMove> moves;
    if (!is_codex_patch(patch_text)) return moves;
    std::optional<std::string> updated;
    for (const auto& line : split_lines(patch_text)) {
        if (auto path = codex_path(line.text, "*** Update File: ")) {
            updated = std::move(path);
        } else if (auto to = codex_path(line.text, "*** Move to: "); to && updated) {
            if (*to != *updated) moves.push_back({std::move(*updated), std::move(*to)});
            updated.reset();
        } else {
            updated.reset();
        }
    }
    return moves;
}

std::optional<std::string> unified_diff_diagnostic(std::string_view patch_text) {
    if (is_codex_patch(patch_text)) return std::nullopt;

    const auto lines = split_lines(patch_text);

    std::string file;
    int hunk_index = 0;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (lines[i].text.starts_with("+++ ")) {
            if (auto path = extract_patch_path(lines[i].text)) file = std::move(*path);
            hunk_index = 0;
            continue;
        }
        if (!lines[i].text.starts_with("@@ ")) continue;
        const auto counts = parse_hunk_header(lines[i].text);
        if (!counts) return std::string{"Malformed unified diff: a hunk header is not '@@ -old +new @@'."};
        ++hunk_index;

        int old_seen = 0;
        int new_seen = 0;
        std::size_t j = i + 1;
        auto mismatch = [&](int old_lines, int new_lines) {
            const auto where = file.empty()
                ? std::format("hunk {}", hunk_index)
                : std::format("hunk {} of {}", hunk_index, file);
            return std::format(
                "Malformed unified diff in {}: it declares {} old lines and {} new lines, "
                "but the body has {} old lines and {} new lines.",
                where, counts->old_count, counts->new_count, old_lines, new_lines);
        };
        for (; j < lines.size(); ++j) {
            const auto side = hunk_side(lines[j].text);
            if (side == HunkSide::Meta) continue;
            if (side == HunkSide::None) break;
            if (side == HunkSide::Old || side == HunkSide::Both) ++old_seen;
            if (side == HunkSide::New || side == HunkSide::Both) ++new_seen;
            if (old_seen > counts->old_count || new_seen > counts->new_count) {
                return mismatch(old_seen, new_seen);
            }
            if (old_seen == counts->old_count && new_seen == counts->new_count) {
                std::size_t look = j + 1;
                while (look < lines.size() && hunk_side(lines[look].text) == HunkSide::Meta) ++look;
                if (look < lines.size()) {
                    const auto extra = hunk_side(lines[look].text);
                    if (extra == HunkSide::Old || extra == HunkSide::New || extra == HunkSide::Both) {
                        const auto extra_old = old_seen + (extra == HunkSide::New ? 0 : 1);
                        const auto extra_new = new_seen + (extra == HunkSide::Old ? 0 : 1);
                        return mismatch(extra_old, extra_new);
                    }
                }
                j = look;
                break;
            }
        }
        if (old_seen != counts->old_count || new_seen != counts->new_count) {
            return mismatch(old_seen, new_seen);
        }
        if (j > i) i = j - 1;
    }
    return std::nullopt;
}

std::string repair_unified_hunk_counts(std::string_view patch_text) {
    if (is_codex_patch(patch_text)) return std::string(patch_text);

    const auto lines = split_lines(patch_text);
    std::string out;
    out.reserve(patch_text.size() + 64);
    const auto emit = [&](std::string_view text, bool cr) {
        out.append(text);
        if (cr) out += '\r';
        out += '\n';
    };

    for (std::size_t i = 0; i < lines.size(); ++i) {
        const auto& header_line = lines[i];
        const auto header = parse_hunk_header(header_line.text);
        if (!header) {
            emit(header_line.text, header_line.cr);
            continue;
        }
        const std::size_t end = hunk_body_end(lines, i + 1);
        if (!ends_at_recognised_boundary(lines, end)) return std::string(patch_text);
        // A blank line inside a body is a context line whose leading space
        // was lost; blank lines that end it separate it from what follows.
        std::size_t body_end = end;
        while (body_end > i + 1 && lines[body_end - 1].text.empty()) --body_end;

        const HunkHeader body = count_hunk_body(lines, i + 1, body_end);
        if (body.old_count == header->old_count && body.new_count == header->new_count) {
            emit(header_line.text, header_line.cr);
        } else {
            // Only a new file's hunk may match no line of the old file: any
            // other would be applied at its line number alone.
            if (body.old_count == 0 && header->old_start != 0) return std::string(patch_text);
            emit(header->recounted(body.old_count, body.new_count), header_line.cr);
        }
        for (std::size_t j = i + 1; j < body_end; ++j) {
            const auto& line = lines[j];
            emit(line.text.empty() ? std::string_view(" ") : line.text, line.cr);
        }
        i = end - 1;
    }
    if (!patch_text.ends_with('\n') && !out.empty()) out.pop_back();
    return out;
}

std::optional<std::string> unified_diff_as_envelope(std::string_view patch_text) {
    if (is_codex_patch(patch_text)) return std::nullopt;
    const auto lines = split_lines(patch_text);
    // Only diffs whose every hunk is bare: line numbers are what tells a
    // numbered hunk's repeated context apart, and an envelope drops them, so
    // a numbered or mixed diff is left to patch(1).
    const auto is_hunk = [](const Line& line) { return line.text.starts_with("@@"); };
    const auto numbered = [](const Line& line) { return parse_hunk_header(line.text).has_value(); };
    if (std::ranges::none_of(lines, is_hunk)
        || std::ranges::any_of(lines | std::views::filter(is_hunk), numbered)) {
        return std::nullopt;
    }

    enum class Mode { BeforeFirstFile, Add, Update };
    std::vector<std::string> seen_paths;
    Mode mode = Mode::BeforeFirstFile;
    bool in_hunk = false;
    bool any_file = false;
    // Blank lines are held back: inside a body they are empty context lines,
    // after it they only separate it from what follows.
    std::size_t pending_blanks = 0;
    std::string out = "*** Begin Patch\n";
    const auto end_hunk = [&] {
        in_hunk = false;
        pending_blanks = 0;
    };
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const auto text = lines[i].text;
        if (text.starts_with("--- ") && i + 1 < lines.size() && lines[i + 1].text.starts_with("+++ ")) {
            // Without line counts a removed "-- x" beside an added "++ y"
            // reads like a header. Inside a hunk, a header is certain only
            // after a `diff` line, or a blank line before a git-style pair
            // (a/ and b/ paths, or /dev/null).
            const auto git_style = [](std::string_view header) {
                header.remove_prefix(4);
                return header.starts_with("a/") || header.starts_with("b/")
                    || header.starts_with("/dev/null");
            };
            if (in_hunk && !(i > 0 && lines[i - 1].text.starts_with("diff "))
                && !(pending_blanks > 0 && git_style(text) && git_style(lines[i + 1].text))) {
                return std::nullopt;
            }
            end_hunk();
            const auto old_path = extract_patch_path(text);
            const auto new_path = extract_patch_path(lines[i + 1].text);
            ++i;
            if (!old_path && !new_path) return std::nullopt;
            // A path named twice is a hunk body line read as a header.
            const auto& path = old_path ? *old_path : *new_path;
            if (std::ranges::find(seen_paths, path) != seen_paths.end()) return std::nullopt;
            seen_paths.push_back(path);
            any_file = true;
            if (!old_path) {
                out += std::format("*** Add File: {}\n", *new_path);
                mode = Mode::Add;
            } else if (!new_path) {
                // An envelope deletes without checking the removed lines, so
                // a stale deletion would remove a file it no longer matches.
                return std::nullopt;
            } else {
                out += std::format("*** Update File: {}\n", *old_path);
                if (*new_path != *old_path) out += std::format("*** Move to: {}\n", *new_path);
                mode = Mode::Update;
            }
            continue;
        }
        if (mode == Mode::BeforeFirstFile) continue;
        if (text.starts_with("@@")) {
            end_hunk();
            in_hunk = true;
            // An added file's body needs no header in an envelope.
            if (mode == Mode::Update) {
                out += trim_trailing(text);
                out += '\n';
            }
            continue;
        }
        if (!in_hunk) continue;
        const auto side = hunk_side(text);
        // "\ No newline at end of file" sets the final bytes, which an
        // envelope cannot express.
        if (side == HunkSide::Meta) return std::nullopt;
        if (side == HunkSide::None) {
            // A body cut short (a removed "-- x" line reads as a file
            // header) must not be applied in part.
            if (!ends_at_recognised_boundary(lines, i)) return std::nullopt;
            end_hunk();
            continue;
        }
        if (text.empty()) {
            ++pending_blanks;
            continue;
        }
        if (mode == Mode::Add && side != HunkSide::New) return std::nullopt;
        for (; pending_blanks > 0; --pending_blanks) out += mode == Mode::Add ? "+\n" : " \n";
        out.append(text);
        out += '\n';
    }
    if (!any_file) return std::nullopt;
    out += "*** End Patch\n";
    return out;
}

} // namespace core::tools
