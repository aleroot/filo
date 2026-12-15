#include "AgentIgnore.hpp"

#include "SessionWorkspace.hpp"
#include "../context/SessionContext.hpp"
#include "../utils/JsonUtils.hpp"
#include "../utils/PathUtils.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <format>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>

namespace core::workspace {

namespace {

[[nodiscard]] bool is_space(char ch) noexcept {
    return std::isspace(static_cast<unsigned char>(ch)) != 0;
}

[[nodiscard]] std::string strip_unescaped_trailing_space(std::string line) {
    while (!line.empty() && is_space(line.back())) {
        std::size_t slash_count = 0;
        for (std::size_t i = line.size() - 1; i > 0 && line[i - 1] == '\\'; --i) {
            ++slash_count;
        }
        if ((slash_count % 2) == 1) {
            break;
        }
        line.pop_back();
    }
    return line;
}

bool unescape_leading_marker(std::string& line) {
    if (line.size() >= 2
        && line.front() == '\\'
        && (line[1] == '#' || line[1] == '!')) {
        line.erase(line.begin());
        return true;
    }
    return false;
}

[[nodiscard]] std::vector<std::string> split_segments(std::string_view path) {
    std::vector<std::string> segments;
    std::size_t start = 0;
    while (start <= path.size()) {
        const std::size_t slash = path.find('/', start);
        const std::size_t end = slash == std::string_view::npos ? path.size() : slash;
        if (end > start) {
            segments.emplace_back(path.substr(start, end - start));
        }
        if (slash == std::string_view::npos) {
            break;
        }
        start = slash + 1;
    }
    return segments;
}

[[nodiscard]] std::optional<detail::AgentIgnoreRule> parse_rule(std::string line) {
    if (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }
    line = strip_unescaped_trailing_space(std::move(line));
    if (line.empty()) {
        return std::nullopt;
    }

    const bool escaped_leading_marker = unescape_leading_marker(line);
    if (line.empty() || (!escaped_leading_marker && line.front() == '#')) {
        return std::nullopt;
    }

    detail::AgentIgnoreRule rule;
    if (line.front() == '!') {
        rule.negated = true;
        line.erase(line.begin());
        unescape_leading_marker(line);
    }
    if (line.empty()) {
        return std::nullopt;
    }

    const bool had_leading_slash = line.front() == '/';
    while (!line.empty() && line.front() == '/') {
        line.erase(line.begin());
    }
    if (line.empty()) {
        return std::nullopt;
    }

    if (line.back() == '/') {
        rule.directory_only = true;
        while (!line.empty() && line.back() == '/') {
            line.pop_back();
        }
    }
    if (line.empty()) {
        return std::nullopt;
    }

    std::replace(line.begin(), line.end(), '\\', '/');
    rule.pattern = std::move(line);
    using Match = detail::AgentIgnoreRule::Match;
    if (!had_leading_slash && !rule.pattern.contains('/')) {
        // Classify once when loading the rules, not for each path component.
        const std::string_view pattern = rule.pattern;
        if (pattern.find_first_of("*?[") == std::string_view::npos) {
            rule.match = Match::Literal;
        } else if (pattern.starts_with('*')
                   && pattern.substr(1).find_first_of("*?[") == std::string_view::npos) {
            rule.match = Match::Suffix;
        } else {
            rule.match = Match::BasenameGlob;
        }
    } else {
        rule.segments = split_segments(rule.pattern);
        if (rule.segments.empty()) return std::nullopt;
        rule.match = std::ranges::contains(rule.segments, std::string_view("**"))
            ? Match::RecursivePath : Match::Path;
    }
    return rule;
}

/// The bracket expression opening at `pattern[open]`, read as git reads one:
/// `!` or `^` negates, a leading `]` is literal, `a-z` is a range and `\`
/// escapes. Returns where the pattern continues and whether `ch` is in the
/// set, or nullopt when the bracket never closes and so is a literal '['.
[[nodiscard]] std::optional<std::pair<std::size_t, bool>> match_bracket(
    std::string_view pattern, std::size_t open, char ch) {
    std::size_t i = open + 1;
    const bool negated = i < pattern.size() && (pattern[i] == '!' || pattern[i] == '^');
    if (negated) ++i;
    const auto escaped = [&](std::size_t& at) {
        if (pattern[at] == '\\' && at + 1 < pattern.size()) ++at;
        return static_cast<unsigned char>(pattern[at++]);
    };
    const auto c = static_cast<unsigned char>(ch);
    bool matched = false;
    for (bool first = true; i < pattern.size() && (first || pattern[i] != ']'); first = false) {
        const auto low = escaped(i);
        auto high = low;
        if (i + 1 < pattern.size() && pattern[i] == '-' && pattern[i + 1] != ']') {
            ++i;
            high = escaped(i);
        }
        matched |= low <= c && c <= high;
    }
    if (i >= pattern.size()) return std::nullopt;
    return std::pair{i + 1, matched != negated};
}

/// Where the pattern continues if its element at `p` matches `ch`.
[[nodiscard]] std::optional<std::size_t> match_one(std::string_view pattern,
                                                   std::size_t p, char ch) {
    if (p >= pattern.size()) return std::nullopt;
    if (pattern[p] == '?') return p + 1;
    if (pattern[p] == '[') {
        if (const auto bracket = match_bracket(pattern, p, ch)) {
            return bracket->second ? std::optional(bracket->first) : std::nullopt;
        }
    }
    if (pattern[p] == '\\' && p + 1 < pattern.size()) ++p;
    return pattern[p] == ch ? std::optional(p + 1) : std::nullopt;
}

[[nodiscard]] bool wildcard_match_segment(std::string_view pattern,
                                          std::string_view value) {
    std::size_t p = 0;
    std::size_t v = 0;
    std::size_t star = std::string_view::npos;
    std::size_t star_value = 0;

    while (v < value.size()) {
        if (p < pattern.size() && pattern[p] == '*') {
            star = p++;
            star_value = v;
            continue;
        }

        if (const auto next = match_one(pattern, p, value[v])) {
            p = *next;
            ++v;
            continue;
        }

        if (star != std::string_view::npos) {
            p = star + 1;
            v = ++star_value;
            continue;
        }

        return false;
    }

    while (p < pattern.size() && pattern[p] == '*') {
        ++p;
    }
    return p == pattern.size();
}

/// Segments of a path, viewing the string they were split from.
using Segments = std::span<const std::string_view>;

/// Splits once; empty segments (doubled or edge slashes) are dropped.
[[nodiscard]] std::vector<std::string_view> split_views(std::string_view path) {
    return path | std::views::split('/')
        | std::views::filter([](auto segment) { return !segment.empty(); })
        | std::views::transform([](auto segment) { return std::string_view(segment); })
        | std::ranges::to<std::vector>();
}

[[nodiscard]] bool match_segments(const std::vector<std::string>& pattern,
                                  std::size_t pattern_index,
                                  Segments path,
                                  std::size_t path_index) {
    if (pattern_index == pattern.size()) {
        return path_index == path.size();
    }

    if (pattern[pattern_index] == "**") {
        if (pattern_index + 1 == pattern.size()) {
            return true;
        }
        for (std::size_t next = path_index; next <= path.size(); ++next) {
            if (match_segments(pattern, pattern_index + 1, path, next)) {
                return true;
            }
        }
        return false;
    }

    if (path_index == path.size()) {
        return false;
    }
    return wildcard_match_segment(pattern[pattern_index], path[path_index])
        && match_segments(pattern, pattern_index + 1, path, path_index + 1);
}

[[nodiscard]] bool pattern_may_match_descendant_under(
    const std::vector<std::string>& pattern,
    std::size_t pattern_index,
    Segments directory,
    std::size_t directory_index) {
    if (directory_index == directory.size()) {
        if (pattern_index == pattern.size()) {
            return false;
        }
        return true;
    }

    if (pattern_index == pattern.size()) {
        return false;
    }

    if (pattern[pattern_index] == "**") {
        return pattern_may_match_descendant_under(
                   pattern,
                   pattern_index + 1,
                   directory,
                   directory_index)
            || pattern_may_match_descendant_under(
                   pattern,
                   pattern_index,
                   directory,
                   directory_index + 1);
    }

    return wildcard_match_segment(pattern[pattern_index], directory[directory_index])
        && pattern_may_match_descendant_under(
            pattern,
            pattern_index + 1,
            directory,
            directory_index + 1);
}

[[nodiscard]] bool negated_rule_may_reinclude_descendant(
    const detail::AgentIgnoreRule& rule,
    Segments directory) {
    if (!rule.negated) {
        return false;
    }
    if (rule.segments.empty()) {
        return true;
    }
    return pattern_may_match_descendant_under(rule.segments, 0, directory, 0);
}

/// Whether `rule` matches the path or any of its ancestors: candidate n is
/// the first n segments, a directory unless it is the path itself.
[[nodiscard]] bool rule_matches(const detail::AgentIgnoreRule& rule,
                                Segments segments,
                                AgentIgnorePathKind kind) {
    if (segments.empty()) return false;
    if (rule.directory_only && kind == AgentIgnorePathKind::File) {
        segments = segments.first(segments.size() - 1);
    }
    using Match = detail::AgentIgnoreRule::Match;
    switch (rule.match) {
    case Match::Literal:
        return std::ranges::contains(segments, std::string_view(rule.pattern));
    case Match::Suffix: {
        const auto suffix = std::string_view(rule.pattern).substr(1);
        return std::ranges::any_of(segments, [suffix](auto name) { return name.ends_with(suffix); });
    }
    case Match::BasenameGlob:
        return std::ranges::any_of(segments, [&](auto name) {
            return wildcard_match_segment(rule.pattern, name);
        });
    case Match::Path:
        // Without ** only one ancestor can have the matching depth.
        return segments.size() >= rule.segments.size()
            && match_segments(rule.segments, 0, segments.first(rule.segments.size()), 0);
    case Match::RecursivePath:
        for (std::size_t n = 1; n <= segments.size(); ++n) {
            if (match_segments(rule.segments, 0, segments.first(n), 0)) return true;
        }
        return false;
    }
    return false;
}

// The last matching rule wins. Pruning must also consider any later
// exceptions that could match a descendant of this directory.
[[nodiscard]] auto last_match(const std::vector<detail::AgentIgnoreRule>& rules,
                              Segments segments, AgentIgnorePathKind kind) {
    return std::ranges::find_if(rules | std::views::reverse, [&](const auto& rule) {
        return rule_matches(rule, segments, kind);
    });
}

/// Both paths are normalized. Borrow the suffix instead of normalizing and
/// splitting the absolute paths again for every entry in a directory walk.
[[nodiscard]] std::string_view relative_path_view(const std::filesystem::path& path,
                                                  const std::filesystem::path& root) {
    auto relative = std::string_view(path.native()).substr(root.native().size());
    if (relative.starts_with('/')) relative.remove_prefix(1);
    return relative;
}

[[nodiscard]] std::vector<detail::AgentIgnoreRule> load_rules(
    const std::filesystem::path& ignore_file) {
    std::ifstream input(ignore_file);
    if (!input) {
        return {};
    }

    std::vector<detail::AgentIgnoreRule> rules;
    std::string line;
    while (std::getline(input, line)) {
        if (auto rule = parse_rule(std::move(line))) {
            rules.push_back(std::move(*rule));
        }
    }
    return rules;
}

} // namespace

AgentIgnoreMatcher::AgentIgnoreMatcher(std::vector<detail::AgentIgnoreRootPolicy> policies)
    : policies_(std::move(policies)) {}

AgentIgnoreMatcher AgentIgnoreMatcher::load_for_root(
    const std::filesystem::path& root) {
    if (root.empty()) {
        return AgentIgnoreMatcher({});
    }
    return load_for_roots({root});
}

AgentIgnoreMatcher AgentIgnoreMatcher::load_for_roots(
    const std::vector<std::filesystem::path>& roots) {
    return load_for_roots(roots, {".agentignore"});
}

AgentIgnoreMatcher AgentIgnoreMatcher::load_for_roots(
    const std::vector<std::filesystem::path>& roots,
    std::initializer_list<std::string_view> ignore_files) {
    std::vector<detail::AgentIgnoreRootPolicy> policies;
    policies.reserve(roots.size());

    std::vector<std::filesystem::path> seen;
    for (const auto& root : roots) {
        if (root.empty()) {
            continue;
        }
        const auto normalized_root = SessionWorkspace::normalize_path(root);
        if (std::ranges::find(seen, normalized_root) != seen.end()) {
            continue;
        }
        seen.push_back(normalized_root);

        std::vector<detail::AgentIgnoreRule> rules;
        for (auto name : ignore_files) {
            auto loaded = load_rules(normalized_root / name);
            rules.insert(rules.end(), std::make_move_iterator(loaded.begin()), std::make_move_iterator(loaded.end()));
        }
        if (!rules.empty()) {
            policies.push_back(detail::AgentIgnoreRootPolicy{
                .root = normalized_root,
                .rules = std::move(rules),
            });
        }
    }

    std::ranges::sort(policies, [](const detail::AgentIgnoreRootPolicy& lhs,
                                   const detail::AgentIgnoreRootPolicy& rhs) {
        return lhs.root.generic_string().size() > rhs.root.generic_string().size();
    });
    return AgentIgnoreMatcher(std::move(policies));
}

AgentIgnoreMatcher AgentIgnoreMatcher::load_for_context(
    const core::context::SessionContext& context) {
    std::vector<std::filesystem::path> roots;
    const auto& workspace = context.workspace_view();
    if (!workspace.primary().empty()) {
        roots.push_back(workspace.primary());
    }
    for (const auto& additional : workspace.additional()) {
        roots.push_back(additional);
    }
    return load_for_roots(roots);
}

bool AgentIgnoreMatcher::empty() const noexcept {
    return policies_.empty();
}

bool AgentIgnoreMatcher::is_ignored(const std::filesystem::path& path,
                                    AgentIgnorePathKind kind) const {
    if (policies_.empty() || path.empty()) {
        return false;
    }
    return is_ignored_normalized(SessionWorkspace::normalize_path(path), kind);
}

bool AgentIgnoreMatcher::is_ignored_normalized(const std::filesystem::path& normalized,
                                               AgentIgnorePathKind kind) const {
    if (policies_.empty() || normalized.empty()) {
        return false;
    }

    for (const auto& policy : policies_) {
        if (!core::utils::path::normalized_within(normalized, policy.root)) {
            continue;
        }

        const auto relative_path = relative_path_view(normalized, policy.root);
        if (relative_path.empty() || relative_path == ".") {
            return false;
        }

        const auto segments = split_views(relative_path);
        const auto match = last_match(policy.rules, segments, kind);
        return match != policy.rules.rend() && !match->negated;
    }

    return false;
}

bool AgentIgnoreMatcher::can_prune_directory(
    const std::filesystem::path& path) const {
    if (policies_.empty() || path.empty()) {
        return false;
    }
    return can_prune_normalized_directory(SessionWorkspace::normalize_path(path));
}

bool AgentIgnoreMatcher::can_prune_normalized_directory(
    const std::filesystem::path& normalized) const {
    if (policies_.empty() || normalized.empty()) {
        return false;
    }
    for (const auto& policy : policies_) {
        if (!core::utils::path::normalized_within(normalized, policy.root)) {
            continue;
        }

        const auto relative_path = relative_path_view(normalized, policy.root);
        if (relative_path.empty() || relative_path == ".") {
            return false;
        }

        const auto segments = split_views(relative_path);
        const auto match = last_match(policy.rules, segments, AgentIgnorePathKind::Directory);
        if (match == policy.rules.rend() || match->negated) return false;
        return std::none_of(match.base(), policy.rules.end(), [&](const auto& rule) {
            return negated_rule_may_reinclude_descendant(rule, segments);
        });
    }

    return false;
}

std::string format_agent_ignore_error(std::string_view path,
                                      std::string_view source) {
    return std::format(
        "Path '{}' is excluded by {}",
        core::utils::escape_json_string(path),
        core::utils::escape_json_string(source));
}

} // namespace core::workspace
