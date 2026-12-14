#include "WorktreeSupport.hpp"

#include "../utils/ShellCommand.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <string_view>
#include <system_error>
#include <vector>

namespace core::scm::worktree {

CommandResult run(const std::string& command, std::size_t max_output, Stderr stderr_output) {
    CommandResult result;
    const std::string full =
        command + (stderr_output == Stderr::merged ? " 2>&1" : " 2>/dev/null");
    const auto outcome = core::utils::process::run_shell_command(
        full, {}, [&](std::string_view chunk) {
            const std::size_t remaining =
                max_output - std::min(max_output, result.output.size());
            const std::size_t kept = std::min(chunk.size(), remaining);
            result.output.append(chunk.data(), kept);
            result.truncated = result.truncated || kept != chunk.size();
        });
    result.exit_code = outcome.exit_code;
    return result;
}

std::string quote(std::string_view value) {
    std::string out;
    out.reserve(value.size() + 2);
    out.push_back('\'');
    for (const char ch : value) {
        if (ch == '\'')
            out += "'\\''";
        else
            out.push_back(ch);
    }
    out.push_back('\'');
    return out;
}

std::string git(const std::filesystem::path& root, std::string_view args) {
    return "git -C " + quote(root.string()) + " " + std::string(args);
}

std::string sanitize(std::string_view label) {
    std::string out;
    for (const unsigned char ch : label) {
        if (std::isalnum(ch))
            out.push_back(static_cast<char>(std::tolower(ch)));
        else if (!out.empty() && out.back() != '-')
            out.push_back('-');
        if (out.size() >= 24)
            break;
    }
    while (!out.empty() && out.back() == '-')
        out.pop_back();
    return out.empty() ? std::string("worker") : out;
}

void copy_project_config(const std::filesystem::path& repository,
                         const std::filesystem::path& worktree_root) {
    constexpr std::uintmax_t kMaxBytes = 8ULL * 1024 * 1024;
    // The notebook is the user's documents, not configuration: a worktree
    // reads the main checkout's (core::notes::NoteStore::for_workspace), and
    // a growing notebook must not push the configuration past the bound.
    constexpr std::string_view kSkipped = "notes";
    std::error_code ec;
    const auto source = repository / ".filo";
    if (!std::filesystem::is_directory(source, ec))
        return;

    std::vector<std::filesystem::path> entries;
    std::uintmax_t total = 0;
    for (std::filesystem::directory_iterator top(
             source, std::filesystem::directory_options::skip_permission_denied, ec),
         end;
         top != end && !ec; top.increment(ec)) {
        if (top->path().filename() == kSkipped)
            continue;
        entries.push_back(top->path());
        if (top->is_regular_file(ec)) {
            total += top->file_size(ec);
            continue;
        }
        if (!top->is_directory(ec) || top->is_symlink(ec))
            continue;
        for (std::filesystem::recursive_directory_iterator it(
                 top->path(), std::filesystem::directory_options::skip_permission_denied, ec),
             inner_end;
             it != inner_end && !ec; it.increment(ec)) {
            if (it->is_regular_file(ec))
                total += it->file_size(ec);
            if (total > kMaxBytes)
                return;
        }
        if (total > kMaxBytes)
            return;
    }
    if (ec || total > kMaxBytes)
        return;
    std::filesystem::create_directories(worktree_root / ".filo", ec);
    for (const auto& entry : entries) {
        std::filesystem::copy(entry, worktree_root / ".filo" / entry.filename(),
                              std::filesystem::copy_options::recursive |
                                  std::filesystem::copy_options::overwrite_existing |
                                  std::filesystem::copy_options::skip_symlinks,
                              ec);
    }
}

void apply_uncommitted_changes(const std::filesystem::path& repository,
                               const std::filesystem::path& worktree_root) {
    // A larger diff (big binaries) is not worth buffering and replaying: the
    // copy starts clean from HEAD instead.
    constexpr std::size_t kMaxSeedBytes = 32 * 1024 * 1024;
    const auto dirty = run(git(repository,
        "--no-pager diff --no-ext-diff --no-textconv --no-color --binary "
        "--src-prefix=a/ --dst-prefix=b/ HEAD --"),
        kMaxSeedBytes, Stderr::discarded);
    if (dirty.exit_code != 0 || dirty.output.empty() || dirty.truncated)
        return;
    std::error_code ec;
    const auto patch_file = worktree_root / ".filo-seed.patch";
    {
        std::ofstream out(patch_file, std::ios::binary);
        out << dirty.output;
    }
    static_cast<void>(run(git(worktree_root, "apply --whitespace=nowarn " +
                                                 quote(patch_file.string()))));
    std::filesystem::remove(patch_file, ec);
}

} // namespace core::scm::worktree
