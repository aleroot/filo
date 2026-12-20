#include "ManagedToolPolicy.hpp"

#include "CommandPolicy.hpp"
#include "core/tools/PatchTargets.hpp"
#include "core/tools/ToolNames.hpp"
#include "core/tools/read/ReadTypes.hpp"
#include "core/utils/AsciiUtils.hpp"
#include "core/utils/JsonUtils.hpp"
#include "core/utils/StringUtils.hpp"
#include "core/workspace/SessionWorkspace.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fnmatch.h>
#include <functional>
#include <optional>
#include <vector>

namespace core::permissions {
namespace {

namespace fs = std::filesystem;
using core::tools::names::canonical_alias;

struct Rule {
    std::string tool;
    std::optional<std::string> specifier;
};

Rule parse_rule(std::string_view text) {
    const auto trimmed = core::utils::str::trim_ascii_copy(text);
    const auto open = trimmed.find('(');
    if (open == std::string_view::npos || !trimmed.ends_with(')')) {
        return {.tool = std::string(trimmed)};
    }
    return {.tool = std::string(core::utils::str::trim_ascii_copy(trimmed.substr(0, open))),
            .specifier = std::string(trimmed.substr(open + 1, trimmed.size() - open - 2))};
}

bool glob(std::string_view pattern, std::string_view value, int flags = 0) {
    return ::fnmatch(std::string(pattern).c_str(), std::string(value).c_str(), flags) == 0;
}

bool is_http_url(std::string_view value) {
    const auto scheme = value.find("://");
    return scheme != std::string_view::npos
        && (core::utils::ascii::iequals(value.substr(0, scheme), "http")
            || core::utils::ascii::iequals(value.substr(0, scheme), "https"));
}

bool is_network_read(std::string_view tool, std::string_view args) {
    if (canonical_alias(tool) != core::tools::names::kRead) return false;
    const auto options = core::tools::read::parse_options(args);
    if (!options) return is_http_url(core::utils::json::string_field(args, "path"));
    return std::ranges::any_of(options->paths, [](const std::string& path) {
        return is_http_url(path);
    });
}

bool is_local_read(std::string_view tool, std::string_view args) {
    if (canonical_alias(tool) != core::tools::names::kRead) return false;
    const auto options = core::tools::read::parse_options(args);
    if (!options) return !is_http_url(core::utils::json::string_field(args, "path"));
    return std::ranges::any_of(options->paths, [](const std::string& path) {
        return !path.contains("://");
    });
}

bool tool_matches(const Rule& rule, std::string_view tool, std::string_view args) {
    const auto canonical = canonical_alias(tool);
    // Claude tool names are case-sensitive. Native aliases are canonicalized
    // separately so Filo's read_file/shell/patch aliases cannot evade a rule.
    if (rule.tool == tool || rule.tool == canonical) return true;
    if (rule.tool.find_first_of("*?") != std::string::npos
        && glob(rule.tool, tool)) {
        return true;
    }
    if (rule.tool == "Bash") {
        return canonical == core::tools::names::kRunTerminalCommand;
    }
    if (rule.tool == "Read") {
        if (rule.specifier
            && core::tools::names::is_file_modification_tool(canonical)) {
            // Claude deliberately applies Read(path) denials to writes too.
            return true;
        }
        return core::tools::names::is_read_search_list_tool(canonical)
            && (canonical != core::tools::names::kRead || is_local_read(canonical, args));
    }
    if (rule.tool == "Edit") {
        // Claude's Edit rules also cover Write and its other mutation tools.
        return core::tools::names::is_file_modification_tool(canonical);
    }
    if (rule.tool == "Write") return canonical == core::tools::names::kWriteFile;
    if (rule.tool == "WebFetch") {
        return canonical == core::tools::names::kFetchUrl || tool == "web_fetch"
            || is_network_read(canonical, args);
    }
    if (rule.tool == "WebSearch") {
        return canonical == core::tools::names::kWebSearch
            || canonical == core::tools::names::kWebRun;
    }
    if (rule.tool == "Task" || rule.tool == "Agent") {
        return core::tools::names::is_subagent_tool(canonical)
            || canonical == core::tools::names::kFork;
    }
    if (rule.tool == "TodoWrite") return canonical == core::tools::names::kWriteTodos;
    return false;
}

std::string command_text(const ShellCommand& command) {
    std::string result;
    for (const auto& word : command) {
        if (!result.empty()) result.push_back(' ');
        result += word.text;
    }
    return result;
}

bool shell_glob(std::string_view pattern, std::string_view command) {
    if (glob(pattern, command)) return true;
    // Claude's sole trailing " *" wildcard also admits the bare command:
    // Bash(ls *) matches both `ls` and `ls -la`, but never `lsof`.
    if (pattern.ends_with(" *")
        && pattern.find_first_of('*') == pattern.size() - 1) {
        return command == pattern.substr(0, pattern.size() - 2);
    }
    return false;
}

bool shell_matches(std::string_view pattern, std::string_view args) {
    // A trailing :* is Bash prefix syntax, exactly equivalent to " *".
    std::string normalized(pattern);
    if (normalized.ends_with(":*")) normalized[normalized.size() - 2] = ' ';
    pattern = normalized;
    const auto raw = core::utils::json::string_field(args, "command");
    if (raw.empty()) return true;  // A malformed terminal call fails closed.
    if (shell_glob(pattern, raw)) return true;

    // Reuse Filo's parser and wrapper table: command substitution is visited,
    // and `timeout 5 git commit` is judged as the git command it wraps.
    const auto parsed = command_policy().commands(raw);
    if (!parsed) return true;  // Unsupported shell syntax is indeterminate.
    for (const auto& command : *parsed) {
        if (command.empty()) continue;
        if (shell_glob(pattern, command_text(command))) return true;
        const auto separator = pattern.find_first_of(" :");
        const auto program = pattern.substr(0, separator);
        if (!program.empty() && command.front().is_literal()
            && !glob(program, command.front().text)) {
            continue;
        }
        // A runtime expansion can hide either the program or a decisive
        // argument. It is a potential match, not proof that the rule is safe.
        if (std::ranges::any_of(command, [](const ShellWord& word) {
                return word.expands;
            })) {
            return true;
        }
    }
    return false;
}

std::vector<std::string_view> split_path(std::string_view path) {
    std::vector<std::string_view> parts;
    while (!path.empty()) {
        const auto slash = path.find('/');
        auto part = path.substr(0, slash);
        if (!part.empty()) parts.push_back(part);
        if (slash == std::string_view::npos) break;
        path.remove_prefix(slash + 1);
    }
    return parts;
}

bool segmented_glob(const std::vector<std::string_view>& pattern,
                    const std::vector<std::string_view>& value) {
    // Dynamic programming keeps repeated ** segments linear in the table size
    // instead of backtracking exponentially on an organization-supplied rule.
    std::vector<unsigned char> matches((pattern.size() + 1) * (value.size() + 1));
    const auto at = [&](std::size_t p, std::size_t v) -> unsigned char& {
        return matches[p * (value.size() + 1) + v];
    };
    at(pattern.size(), value.size()) = 1;
    for (std::size_t p = pattern.size(); p-- > 0;) {
        for (std::size_t v = value.size() + 1; v-- > 0;) {
            if (pattern[p] == "**") {
                at(p, v) = at(p + 1, v)
                    || (v < value.size() && at(p, v + 1));
            } else {
                at(p, v) = v < value.size()
                    && glob(pattern[p], value[v], FNM_PATHNAME)
                    && at(p + 1, v + 1);
            }
        }
    }
    return at(0, 0) != 0;
}

bool relative_to(const fs::path& target, const fs::path& base, fs::path& relative) {
    relative = target.lexically_relative(base);
    if (relative.empty()) return target == base;
    const auto first = relative.begin();
    return first != relative.end() && *first != "..";
}

bool path_glob_at(std::string_view pattern, const fs::path& target,
                  const fs::path& anchor, bool match_nested_directory) {
    const auto normalized_target = core::workspace::SessionWorkspace::normalize_path(target);
    const auto normalized_anchor = core::workspace::SessionWorkspace::normalize_path(anchor);
    fs::path relative;
    if (!relative_to(normalized_target, normalized_anchor, relative)) return false;
    const auto value = relative.generic_string();

    // Gitignore patterns without a slash match a name at any depth. Matching
    // a directory also covers everything beneath it, as Claude documents.
    if (!pattern.contains('/')) {
        for (const auto component : split_path(value)) {
            if (glob(pattern, component, FNM_PATHNAME)) return true;
        }
        return false;
    }

    const auto pattern_parts = split_path(pattern);
    const auto value_parts = split_path(value);
    const auto matches_from = [&](std::size_t start) {
        const std::vector<std::string_view> suffix(value_parts.begin() + start, value_parts.end());
        if (segmented_glob(pattern_parts, suffix)) return true;
        // A matched parent directory includes all of its contents.
        for (std::size_t count = 1; count < suffix.size(); ++count) {
            const std::vector<std::string_view> parent(suffix.begin(), suffix.begin() + count);
            if (segmented_glob(pattern_parts, parent)) return true;
        }
        return false;
    };
    if (matches_from(0)) return true;
    // Claude intentionally gives deny/ask rules such as Read(secrets/**)
    // wider matching than allow rules: the named directory may be nested.
    if (match_nested_directory) {
        for (std::size_t start = 1; start < value_parts.size(); ++start) {
            if (matches_from(start)) return true;
        }
    }
    return false;
}

bool path_glob(std::string_view pattern, const fs::path& target,
               const std::vector<fs::path>& workspace_roots) {
    if (pattern.empty()) return false;
    if (pattern.size() > 4096 || target.native().size() > 4096) return true;

    std::vector<fs::path> anchors = workspace_roots.empty()
        ? std::vector<fs::path>{fs::current_path()}
        : workspace_roots;
    const auto primary = core::workspace::SessionWorkspace::normalize_path(anchors.front());
    bool nested_directory_rule = false;
    if (pattern.starts_with("//")) {
        anchors = {primary.root_path()};
        pattern.remove_prefix(2);
    } else if (pattern.starts_with("~/")) {
        const char* home = std::getenv("HOME");
        if (!home || !*home) return true;  // Unknown expansion: fail closed.
        anchors = {fs::path(home)};
        pattern.remove_prefix(2);
    } else if (pattern.starts_with('/')) {
        // Claude anchors one slash to the settings source. Server-managed
        // settings have no local directory, so the active workspace is the
        // only meaningful project-relative anchor.
        anchors = {primary};
        pattern.remove_prefix(1);
    } else if (pattern.starts_with("./")) {
        anchors = {primary};
        pattern.remove_prefix(2);
    } else {
        // A relative one-directory/** deny or ask matches that directory at
        // any depth. Bare relative patterns also anchor at additional roots.
        nested_directory_rule = pattern.ends_with("/**")
            && pattern.substr(0, pattern.size() - 3).find('/') == std::string_view::npos;
    }
    while (pattern.ends_with('/')) pattern.remove_suffix(1);
    if (pattern.empty()) return false;

    return std::ranges::any_of(anchors, [&](const fs::path& anchor) {
        return path_glob_at(pattern, target, anchor, nested_directory_rule);
    });
}

fs::path resolve_from(const fs::path& base, std::string_view value) {
    const fs::path path(value);
    return core::workspace::SessionWorkspace::normalize_path(
        path.is_absolute() ? path : base / path);
}

bool file_matches(std::string_view pattern, std::string_view tool,
                  std::string_view args, const std::vector<fs::path>& workspace_roots) {
    const auto canonical = canonical_alias(tool);
    const fs::path base = workspace_roots.empty()
        ? fs::current_path()
        : workspace_roots.front();
    std::vector<fs::path> targets;

    if (canonical == core::tools::names::kRead) {
        const auto options = core::tools::read::parse_options(args);
        if (options) {
            for (const auto& path : options->paths) {
                if (!path.contains("://")) targets.push_back(resolve_from(base, path));
            }
        }
    } else if (canonical == core::tools::names::kApplyPatch) {
        const auto patch = core::utils::json::string_field(args, "patch");
        const auto working_dir = core::utils::json::string_field(args, "working_dir");
        const auto patch_base = working_dir.empty() ? base : resolve_from(base, working_dir);
        for (const auto& path : core::tools::patch_target_paths(patch)) {
            targets.push_back(resolve_from(patch_base, path));
        }
    } else {
        for (const auto* key : {"path", "file_path", "dir_path", "source", "destination"}) {
            const auto value = core::utils::json::string_field(args, key);
            if (!value.empty()) targets.push_back(resolve_from(base, value));
        }
    }

    return std::ranges::any_of(targets, [&](const fs::path& target) {
        return path_glob(pattern, target, workspace_roots);
    });
}

std::optional<std::string> url_host(std::string_view url) {
    const auto scheme = url.find("://");
    if (scheme == std::string_view::npos) return std::nullopt;
    if (!core::utils::ascii::iequals(url.substr(0, scheme), "http")
        && !core::utils::ascii::iequals(url.substr(0, scheme), "https")) {
        return std::nullopt;
    }
    auto authority = url.substr(scheme + 3);
    authority = authority.substr(0, authority.find_first_of("/?#"));
    if (const auto at = authority.rfind('@'); at != std::string_view::npos) {
        authority.remove_prefix(at + 1);
    }
    std::string host;
    if (authority.starts_with('[')) {
        const auto close = authority.find(']');
        if (close == std::string_view::npos) return std::nullopt;
        host = core::utils::str::to_lower_ascii_copy(authority.substr(1, close - 1));
    } else {
        host = core::utils::str::to_lower_ascii_copy(authority.substr(0, authority.find(':')));
    }
    if (host.ends_with('.')) host.pop_back();
    if (host.empty()) return std::nullopt;
    return host;
}

bool domain_glob(std::string_view pattern, std::string_view host) {
    if (pattern == "*") return true;
    if (pattern.starts_with("*.")) {
        const auto suffix = pattern.substr(1);
        return host.size() > suffix.size() && host.ends_with(suffix);
    }
    if (pattern.size() > 1024 || host.size() > 1024) return true;

    // '*' and '?' never cross a DNS label boundary.
    const std::size_t columns = host.size() + 1;
    std::vector<signed char> memo((pattern.size() + 1) * columns, -1);
    const std::function<bool(std::size_t, std::size_t)> match = [&](std::size_t p, std::size_t h) {
        auto& cached = memo[p * columns + h];
        if (cached >= 0) return cached == 1;
        bool result = false;
        if (p == pattern.size()) {
            result = h == host.size();
        } else if (pattern[p] == '*') {
            result = match(p + 1, h)
                || (h < host.size() && host[h] != '.' && match(p, h + 1));
        } else if (h < host.size()
                   && (pattern[p] == host[h] || (pattern[p] == '?' && host[h] != '.'))) {
            result = match(p + 1, h + 1);
        }
        cached = result ? 1 : 0;
        return result;
    };
    return match(0, 0);
}

bool web_matches(std::string_view specifier, std::string_view tool, std::string_view args) {
    if (!specifier.starts_with("domain:")) return true;  // Unknown rules fail closed.
    auto pattern = core::utils::str::to_lower_ascii_copy(specifier.substr(7));
    if (pattern.ends_with('.')) pattern.pop_back();
    if (pattern.empty()) return true;

    std::vector<std::string> urls;
    if (canonical_alias(tool) == core::tools::names::kRead) {
        const auto options = core::tools::read::parse_options(args);
        if (options) {
            for (const auto& path : options->paths) {
                if (is_http_url(path)) urls.push_back(path);
            }
        }
    } else {
        auto url = core::utils::json::string_field(args, "url");
        if (url.empty()) url = core::utils::json::string_field(args, "path");
        if (!url.empty()) urls.push_back(std::move(url));
    }
    if (urls.empty()) return true;
    return std::ranges::any_of(urls, [&](const std::string& url) {
        const auto host = url_host(url);
        return !host || domain_glob(pattern, *host);
    });
}

bool is_path_rule(const Rule& rule) {
    return rule.tool == "Read" || rule.tool == "Edit";
}

bool specifier_matches(Rule rule, std::string_view tool, std::string_view args,
                       const std::vector<fs::path>& workspace_roots) {
    if (!rule.specifier) return true;
    if (rule.tool == "Bash") return shell_matches(*rule.specifier, args);
    if (is_path_rule(rule)) return file_matches(*rule.specifier, tool, args, workspace_roots);
    // Claude intentionally gives Write(path), Glob(path), and Grep(path) no
    // matches; Edit(path) and Read(path) are the respective rules to use.
    if (rule.tool == "Write") return false;
    if (rule.tool == "WebFetch") return web_matches(*rule.specifier, tool, args);
    // This evaluator handles only deny/ask, never allow. An unfamiliar
    // specifier on an otherwise matching tool is therefore conservatively a
    // potential match instead of silently disabling an organization rule.
    return true;
}

bool rule_matches(Rule rule, std::string_view tool, std::string_view args,
                  const std::vector<fs::path>& workspace_roots, bool& negated) {
    negated = false;
    if (rule.specifier && is_path_rule(rule) && rule.specifier->starts_with('!')) {
        rule.specifier = rule.specifier->substr(1);
        negated = true;
    }
    if (rule.tool.empty() || !tool_matches(rule, tool, args)) return false;
    return specifier_matches(std::move(rule), tool, args, workspace_roots);
}

std::optional<std::string> matching_rule(
    const std::vector<std::string>& rules, std::string_view tool,
    std::string_view args, const std::vector<fs::path>& workspace_roots) {
    std::optional<std::string> matched;
    for (const auto& text : rules) {
        bool negated = false;
        if (rule_matches(parse_rule(text), tool, args, workspace_roots, negated)) {
            if (negated) matched.reset();
            else matched = text;
        }
    }
    return matched;
}

} // namespace

ManagedPermissionResult evaluate_managed_permission(
    const core::config::RemoteConfiguration& policy,
    std::string_view tool_name,
    std::string_view tool_args_json,
    const std::vector<std::filesystem::path>& workspace_roots) {
    if (const auto rule = matching_rule(
            policy.permission_deny, tool_name, tool_args_json, workspace_roots)) {
        return {.decision = ManagedPermissionDecision::Deny, .rule = *rule};
    }
    if (const auto rule = matching_rule(
            policy.permission_ask, tool_name, tool_args_json, workspace_roots)) {
        return {.decision = ManagedPermissionDecision::Ask, .rule = *rule};
    }
    return {};
}

} // namespace core::permissions
