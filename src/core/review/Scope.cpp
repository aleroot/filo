#include "Scope.hpp"

#include <filesystem>
#include <optional>
#include <utility>

namespace core::review {
namespace {

// A scope entry as a worktree-relative path: "" is the whole worktree, and
// nullopt means the entry lies outside it.
[[nodiscard]] std::optional<std::string> scope_relative(std::string_view entry,
                                                        std::string_view worktree_root) {
    namespace fs = std::filesystem;
    fs::path path = fs::path(std::string(entry)).lexically_normal();
    if (path.is_absolute()) {
        if (worktree_root.empty()) return std::nullopt;
        path = path.lexically_relative(fs::path(std::string(worktree_root)).lexically_normal());
        if (path.empty()) return std::nullopt;
    }
    std::string relative = path.generic_string();
    while (!relative.empty() && relative.back() == '/') relative.pop_back();
    if (relative == ".") relative.clear();
    if (relative == ".." || relative.starts_with("../")) return std::nullopt;
    return relative;
}

[[nodiscard]] bool path_in_scope(std::string_view path, std::string_view scope) {
    if (path.empty()) return false;
    return scope.empty()
        || path == scope
        || (path.size() > scope.size() && path.starts_with(scope)
            && path[scope.size()] == '/');
}

} // namespace

ScopedFiles apply_scope(std::vector<FileChange> files,
                        std::span<const std::string> scope,
                        std::string_view worktree_root,
                        bool exact_files) {
    ScopedFiles out;
    if (scope.empty()) {
        out.files = std::move(files);
        return out;
    }
    std::vector<std::optional<std::string>> entries;
    entries.reserve(scope.size());
    for (const auto& entry : scope) entries.push_back(scope_relative(entry, worktree_root));
    std::vector<bool> matched(scope.size(), false);
    for (auto& file : files) {
        bool keep = false;
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if (!entries[i].has_value()) continue;
            const bool selected = exact_files
                ? file.path == *entries[i]
                : path_in_scope(file.path, *entries[i])
                    || path_in_scope(file.old_path, *entries[i]);
            if (selected) {
                matched[i] = true;
                keep = true;
            }
        }
        if (keep) {
            out.files.push_back(std::move(file));
        } else {
            ++out.outside;
        }
    }
    for (std::size_t i = 0; i < scope.size(); ++i) {
        if (!matched[i]) out.unmatched.push_back(scope[i]);
    }
    return out;
}

} // namespace core::review
