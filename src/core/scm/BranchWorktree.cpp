#include "BranchWorktree.hpp"

#include "WorktreeSupport.hpp"
#include "../landrun/LandrunSettings.hpp"
#include "../utils/StringUtils.hpp"
#include "../workspace/SessionWorkspace.hpp"

#include <format>
#include <system_error>

namespace core::scm {

std::filesystem::path checkout_root(const std::filesystem::path& directory) {
    std::error_code ec;
    if (directory.empty() || !std::filesystem::is_directory(directory, ec)) return {};
    const auto result = worktree::run(worktree::git(directory, "rev-parse --show-toplevel"));
    if (result.exit_code != 0) return {};
    const auto top = core::utils::str::trim_ascii_copy(result.output);
    if (top.empty()) return {};
    return core::workspace::SessionWorkspace::normalize_path(top);
}

bool worktrees_available() {
    return !core::landrun::LandrunSettings::instance().enabled();
}

std::expected<void, std::string> add_branch_worktree(const std::filesystem::path& repository,
                                                     const std::filesystem::path& root,
                                                     std::string_view branch,
                                                     std::string_view base) {
    if (!worktrees_available()) {
        return std::unexpected("Worktrees are unavailable while the sandbox is on.");
    }
    // The branch starts from a commit id, so a remote-tracking base does not
    // become the branch's upstream (a plain `git push` would then aim at it).
    // `--end-of-options` keeps a base that starts with '-' a revision, and
    // stderr stays out of the id (an ambiguous name is warned about there).
    constexpr std::size_t kMaxCommitIdBytes = 256;
    const auto resolved = worktree::run(
        worktree::git(repository,
                      "rev-parse --verify --quiet --end-of-options "
                          + worktree::quote(std::format(
                              "{}^{{commit}}", base.empty() ? std::string_view("HEAD") : base))),
        kMaxCommitIdBytes, worktree::Stderr::discarded);
    const auto start = core::utils::str::trim_ascii_copy(resolved.output);
    if (resolved.exit_code != 0 || start.empty()) {
        if (base.empty()) {
            return std::unexpected(std::format(
                "{} has no commit yet, so there is nothing to branch a worktree from.",
                repository.string()));
        }
        return std::unexpected(std::format(
            "'{}' is not a commit of {}. Name a branch, tag or commit it has; fetch first if "
            "it is a remote branch the checkout has not seen yet.",
            base, repository.string()));
    }
    std::error_code ec;
    if (std::filesystem::exists(root, ec)) {
        return std::unexpected(std::format("{} already exists.", root.string()));
    }
    // Checked here, not left to `-b`, so a failed add below can only have
    // created the branch itself and may delete it.
    if (worktree::run(worktree::git(repository, "rev-parse --verify --quiet "
                                        + worktree::quote(std::format("refs/heads/{}", branch))))
            .exit_code == 0) {
        return std::unexpected(std::format("Branch {} already exists.", branch));
    }
    std::filesystem::create_directories(root.parent_path(), ec);
    if (ec) {
        return std::unexpected(std::format("Could not create {}: {}",
                                           root.parent_path().string(), ec.message()));
    }
    const auto added = worktree::run(worktree::git(
        repository, std::format("worktree add --quiet -b {} {} {}",
                                worktree::quote(branch), worktree::quote(root.string()),
                                worktree::quote(start))));
    if (added.exit_code != 0) {
        // `-b` makes the branch before the checkout, which may still fail
        // (a checkout filter, a full disk).
        remove_branch_worktree(repository, root, branch);
        return std::unexpected(std::format(
            "git could not add the worktree: {}",
            core::utils::str::trim_ascii_copy(added.output)));
    }
    if (base.empty()) {
        // The patch first: a tracked `.filo/` file the copy already changed
        // would make it fail to apply.
        worktree::apply_uncommitted_changes(repository, root);
        worktree::copy_project_config(repository, root);
    } else if (worktree::run(worktree::git(root, "check-ignore --quiet .filo/")).exit_code == 0) {
        // A branch from a base carries none of this checkout's work. Filo's
        // configuration is copied only where the base ignores it, so it
        // cannot end up in the branch's commits.
        worktree::copy_project_config(repository, root);
    }
    return {};
}

void remove_branch_worktree(const std::filesystem::path& repository,
                            const std::filesystem::path& root,
                            std::string_view branch) {
    std::error_code ec;
    static_cast<void>(worktree::run(worktree::git(
        repository, "worktree remove --force " + worktree::quote(root.string()))));
    std::filesystem::remove_all(root, ec);
    static_cast<void>(worktree::run(worktree::git(repository, "worktree prune")));
    static_cast<void>(worktree::run(worktree::git(
        repository, "branch -D " + worktree::quote(branch))));
}

} // namespace core::scm
