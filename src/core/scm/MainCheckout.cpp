#include "MainCheckout.hpp"

#include "core/utils/StringUtils.hpp"
#include "core/workspace/SessionWorkspace.hpp"

#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

namespace core::scm {

namespace {

using core::workspace::SessionWorkspace;

/// The first line of @p file, trimmed; empty when it cannot be read.
[[nodiscard]] std::string first_line(const std::filesystem::path& file) {
    std::ifstream in(file);
    std::string line;
    if (!in || !std::getline(in, line)) return {};
    return core::utils::str::trim_ascii_copy(line);
}

/// @p path read relative to @p base when it is relative.
[[nodiscard]] std::filesystem::path resolved(const std::filesystem::path& base,
                                             const std::filesystem::path& path) {
    return SessionWorkspace::normalize_path(path.is_relative() ? base / path : path);
}

/// The checkout @p common_dir's config names in core.worktree (its last
/// setting, as git reads it); empty when it names none.
[[nodiscard]] std::filesystem::path configured_worktree(const std::filesystem::path& common_dir) {
    std::ifstream in(common_dir / "config");
    std::string line;
    std::string worktree;
    bool in_core = false;
    while (std::getline(in, line)) {
        const auto text = core::utils::str::trim_ascii_copy(line);
        if (text.starts_with('[')) {
            in_core = core::utils::str::to_lower_ascii_copy(text) == "[core]";
            continue;
        }
        const auto equals = text.find('=');
        if (!in_core || equals == std::string::npos) continue;
        const auto key = core::utils::str::trim_ascii_copy(std::string_view(text).substr(0, equals));
        if (core::utils::str::to_lower_ascii_copy(key) != "worktree") continue;
        auto value = core::utils::str::trim_ascii_copy(std::string_view(text).substr(equals + 1));
        // Git quotes a value only when it must; a path is otherwise as written.
        if (value.size() >= 2 && value.front() == '"' && value.back() == '"') {
            value = value.substr(1, value.size() - 2);
        }
        worktree = std::move(value);
    }
    return worktree.empty() ? std::filesystem::path{} : resolved(common_dir, worktree);
}

/// The main checkout of the linked worktree whose top is @p root, if it is
/// one: its `.git` file names the worktree's git directory, whose
/// `commondir` names the repository's `.git`, inside the main checkout.
[[nodiscard]] std::optional<std::filesystem::path> main_of(const std::filesystem::path& root) {
    constexpr std::string_view kGitdir = "gitdir:";
    const auto pointer = first_line(root / ".git");
    if (!pointer.starts_with(kGitdir)) return std::nullopt;
    const auto git_dir = resolved(
        root, core::utils::str::trim_ascii_copy(std::string_view(pointer).substr(kGitdir.size())));
    // A submodule's git directory has no commondir: it is no worktree.
    const auto common = first_line(git_dir / "commondir");
    if (common.empty()) return std::nullopt;
    const auto common_dir = resolved(git_dir, common);
    std::error_code ec;
    // A common directory named .git sits in its main checkout. A submodule's
    // names its checkout in core.worktree. Otherwise (a bare repository, or
    // --separate-git-dir, which records no checkout) the worktree stays its
    // own project.
    const auto main = common_dir.filename() == ".git" ? common_dir.parent_path()
                                                      : configured_worktree(common_dir);
    if (main.empty() || !std::filesystem::is_directory(main, ec)) return std::nullopt;
    return main;
}

} // namespace

std::filesystem::path in_main_checkout(const std::filesystem::path& directory) {
    const auto normalized = SessionWorkspace::normalize_path(directory);
    for (auto candidate = normalized; !candidate.empty(); candidate = candidate.parent_path()) {
        std::error_code ec;
        const auto status = std::filesystem::status(candidate / ".git", ec);
        if (!ec && std::filesystem::exists(status)) {
            if (!std::filesystem::is_regular_file(status)) return directory;
            const auto main = main_of(candidate);
            if (!main) return directory;
            const auto relative = normalized.lexically_relative(candidate);
            return relative.empty() || relative == "." ? *main : *main / relative;
        }
        if (candidate == candidate.parent_path()) break;
    }
    return directory;
}

} // namespace core::scm
