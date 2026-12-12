#include "BranchWorktree.hpp"

#include "MainCheckout.hpp"
#include "WorktreeSupport.hpp"
#include "../landrun/LandrunSettings.hpp"
#include "../utils/StringUtils.hpp"
#include "../workspace/SessionWorkspace.hpp"

#include <atomic>
#include <chrono>
#include <format>
#include <limits>
#include <system_error>

#include <unistd.h>

namespace core::scm {

std::string start_tree_ref(std::string_view branch) {
    return std::format("refs/filo/start/{}", branch);
}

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

bool remove_branch_worktree(const std::filesystem::path& repository,
                            const std::filesystem::path& root,
                            std::string_view branch) {
    std::error_code ec;
    static_cast<void>(worktree::run(worktree::git(
        repository, "update-ref -d " + worktree::quote(start_tree_ref(branch)))));
    static_cast<void>(worktree::run(worktree::git(
        repository, "worktree remove --force " + worktree::quote(root.string()))));
    std::filesystem::remove_all(root, ec);
    static_cast<void>(worktree::run(worktree::git(repository, "worktree prune")));
    static_cast<void>(worktree::run(worktree::git(
        repository, "branch -D " + worktree::quote(branch))));
    // Gone only when verified gone: show-ref exits 1 for a missing ref, and
    // anything else (an unreadable repository) proves nothing.
    const bool branch_gone =
        worktree::run(worktree::git(repository, "show-ref --verify --quiet "
                                        + worktree::quote(std::format("refs/heads/{}", branch))))
            .exit_code == 1;
    ec.clear();
    const bool root_gone = !std::filesystem::exists(root, ec) && !ec;
    return root_gone && branch_gone;
}

namespace {

using worktree::git;
using worktree::quote;
using worktree::run;
using worktree::Stderr;

constexpr std::size_t kMaxIdBytes = 256;

/// A path no other call uses, inside the git directory of the worktree at
/// @p root: private to the user's checkout rather than in the shared temp
/// directory, since it holds the fork's work. Empty when git cannot say.
[[nodiscard]] std::filesystem::path scratch_path(const std::filesystem::path& root,
                                                 std::string_view what) {
    static std::atomic_uint64_t counter{0};
    const auto name = std::format("filo-{}-{}-{}-{}", what, ::getpid(),
                                  std::chrono::steady_clock::now().time_since_epoch().count(),
                                  counter.fetch_add(1, std::memory_order_relaxed));
    const auto located = run(git(root, "rev-parse --git-path " + quote(name)), 4096,
                             Stderr::discarded);
    if (located.exit_code != 0) return {};
    std::filesystem::path path = core::utils::str::trim_ascii_copy(located.output);
    return path.is_relative() ? root / path : path;
}

/// Removes a scratch file when it goes out of scope.
struct Scratch {
    std::filesystem::path path;
    ~Scratch() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

[[nodiscard]] std::string trimmed(std::string_view text) {
    return core::utils::str::trim_ascii_copy(text);
}

/// The object @p revision names in @p repository; empty when none.
[[nodiscard]] std::string object_id(const std::filesystem::path& repository,
                                    std::string_view revision) {
    const auto resolved = run(git(repository, "rev-parse --verify --quiet --end-of-options "
                                                  + quote(revision)),
                              kMaxIdBytes, Stderr::discarded);
    return resolved.exit_code == 0 ? trimmed(resolved.output) : std::string{};
}

/// The repository-relative files that differ between two tree-ish ids, as
/// git names them (NUL-separated, so any file name survives).
[[nodiscard]] std::expected<std::vector<std::string>, std::string> changed_files(
    const std::filesystem::path& repository, std::string_view from, std::string_view to) {
    const auto listed = run(git(repository, std::format("--no-pager diff --name-only -z "
                                                        "--no-renames --ignore-submodules=none "
                                                        "--end-of-options {} {}",
                                                        quote(from), quote(to))),
                            std::numeric_limits<std::size_t>::max(), Stderr::discarded);
    if (listed.exit_code != 0) {
        return std::unexpected(std::format("git could not compare {} with {}.", from, to));
    }
    std::vector<std::string> files;
    std::string_view rest = listed.output;
    while (!rest.empty()) {
        const auto end = rest.find('\0');
        if (end != 0) files.emplace_back(rest.substr(0, end));
        rest = end == std::string_view::npos ? std::string_view{} : rest.substr(end + 1);
    }
    return files;
}

[[nodiscard]] std::expected<Landed, std::string> land_changes(
    const std::filesystem::path& repository, const std::filesystem::path& root,
    std::string_view branch, std::string_view start_tree) {
    std::string start(start_tree);
    if (start.empty()) {
        const auto base = run(git(repository, "merge-base HEAD " + quote(branch)), kMaxIdBytes,
                              Stderr::discarded);
        start = base.exit_code == 0 ? trimmed(base.output) : std::string{};
        if (start.empty()) {
            return std::unexpected(std::format(
                "{} shares no commit with {}, so there is nothing to compare the fork's work "
                "with.", branch, repository.string()));
        }
    }
    const auto current = worktree_tree(root);
    if (!current) return std::unexpected(current.error());
    auto files = changed_files(root, start, *current);
    if (!files) return std::unexpected(files.error());
    // `add` records a submodule's commit, not what was left uncommitted
    // inside it: that work would stay behind in a worktree about to go.
    const auto inside = run(git(root, "submodule foreach --quiet --recursive "
                                      "'git status --porcelain --untracked-files=all'"),
                            4096, Stderr::discarded);
    if (inside.exit_code != 0) {
        return std::unexpected(std::format(
            "git could not check the submodules of {} for uncommitted work, so nothing was "
            "landed.", root.string()));
    }
    if (!trimmed(inside.output).empty()) {
        return std::unexpected(
            "The fork left uncommitted work inside a submodule, which landing cannot carry. "
            "Have the fork commit it in the submodule first.");
    }
    if (files->empty()) return Landed{};
    // A patch carries a submodule's new commit, but `apply` without an index
    // drops it while reporting success.
    const auto raw = run(git(root, std::format("--no-pager diff --raw --no-renames "
                                               "--ignore-submodules=none --end-of-options {} {}",
                                               quote(start), quote(*current))),
                         std::numeric_limits<std::size_t>::max(), Stderr::discarded);
    if (raw.output.find(" 160000 ") != std::string::npos
        || raw.output.starts_with(":160000 ")
        || raw.output.find("\n:160000 ") != std::string::npos) {
        return std::unexpected(
            "The fork changed which commit a submodule points to, which uncommitted changes "
            "cannot carry. Have the fork commit its work and land it with land_as merge.");
    }

    const Scratch patch{scratch_path(root, "land.patch")};
    if (patch.path.empty()) return std::unexpected("git could not name a place for the patch.");
    if (run(git(root, std::format("--no-pager diff --binary --no-ext-diff --no-textconv "
                                  "--no-color --src-prefix=a/ --dst-prefix=b/ --end-of-options "
                                  "{} {} > {}",
                                  quote(start), quote(*current), quote(patch.path.string()))),
            0, Stderr::discarded)
            .exit_code != 0) {
        return std::unexpected("git could not write the fork's changes as a patch.");
    }
    // `apply` changes nothing unless every hunk applies, so a refusal leaves
    // the checkout as it was.
    const auto applied = run(git(repository, "apply --whitespace=nowarn "
                                                 + quote(patch.path.string())));
    if (applied.exit_code != 0) {
        return std::unexpected(std::format(
            "The fork's changes do not apply cleanly to {}, so none were applied: {}",
            repository.string(), trimmed(applied.output)));
    }
    return Landed{.files = std::move(*files)};
}

[[nodiscard]] std::expected<Landed, std::string> land_merge(
    const std::filesystem::path& repository, const std::filesystem::path& root,
    std::string_view branch) {
    // Every change counts, whatever the user's status settings hide.
    const auto status = run(git(root, "status --porcelain --untracked-files=all "
                                      "--ignore-submodules=none"),
                            4096, Stderr::discarded);
    if (status.exit_code != 0) {
        return std::unexpected(std::format("git could not read {}.", root.string()));
    }
    if (!trimmed(status.output).empty()) {
        return std::unexpected(std::format(
            "The fork's worktree has uncommitted changes, which a merge would leave behind:\n"
            "{}\nLand it as changes, which takes them too, or have the fork commit them.",
            trimmed(status.output)));
    }
    const auto before = object_id(repository, "HEAD");
    if (before.empty()) {
        return std::unexpected(std::format("{} has no commit to merge into.", repository.string()));
    }
    // A merge the user has under way is theirs: never started, nor aborted, here.
    if (!object_id(repository, "MERGE_HEAD").empty()) {
        return std::unexpected(std::format(
            "{} is in the middle of a merge. Finish or abort it first.", repository.string()));
    }
    const auto merged = run(git(repository, "merge --no-ff --no-edit " + quote(branch)));
    if (merged.exit_code != 0) {
        const bool started = !object_id(repository, "MERGE_HEAD").empty();
        const bool aborted = started && run(git(repository, "merge --abort")).exit_code == 0;
        return std::unexpected(std::format(
            "git could not merge {} into {}{}: {}", branch, repository.string(),
            !started  ? ""
            : aborted ? ", so the merge was aborted and the checkout is as it was"
                      : ", and aborting the merge failed too: the checkout needs the user to "
                        "resolve or abort it",
            trimmed(merged.output)));
    }
    const auto after = object_id(repository, "HEAD");
    if (after == before) return Landed{};
    auto files = changed_files(repository, before, after);
    if (!files) return std::unexpected(files.error());
    return Landed{.files = std::move(*files), .merge_commit = after};
}

} // namespace

std::expected<std::string, std::string> worktree_tree(const std::filesystem::path& root) {
    const auto located = run(git(root, "rev-parse --git-path index"), 4096, Stderr::discarded);
    if (located.exit_code != 0) {
        return std::unexpected(std::format("{} is not a git worktree.", root.string()));
    }
    std::filesystem::path index = trimmed(located.output);
    if (index.is_relative()) index = root / index;
    // A copy of the worktree's index keeps what git knows of unchanged files,
    // so `add` hashes only what changed.
    const Scratch scratch{scratch_path(root, "index")};
    if (scratch.path.empty()) {
        return std::unexpected(std::format("{} is not a git worktree.", root.string()));
    }
    std::error_code ec;
    if (std::filesystem::exists(index, ec)) {
        std::filesystem::copy_file(index, scratch.path,
                                   std::filesystem::copy_options::overwrite_existing, ec);
        if (ec) {
            return std::unexpected(std::format("Could not copy {}: {}", index.string(),
                                               ec.message()));
        }
    }
    const auto with_scratch = "GIT_INDEX_FILE=" + quote(scratch.path.string()) + " ";
    const auto added = run(with_scratch + git(root, "add --all"));
    if (added.exit_code != 0) {
        return std::unexpected(std::format("git could not read the files of {}: {}",
                                           root.string(), trimmed(added.output)));
    }
    const auto tree = run(with_scratch + git(root, "write-tree"), kMaxIdBytes, Stderr::discarded);
    const auto id = trimmed(tree.output);
    if (tree.exit_code != 0 || id.empty()) {
        return std::unexpected(std::format("git could not record the files of {}.",
                                           root.string()));
    }
    return id;
}

std::expected<BranchWorktreeLocation, std::string> locate_branch_worktree(
    const std::filesystem::path& directory,
    std::string_view branch,
    const std::filesystem::path& repository) {
    const auto gone = [&] {
        return std::unexpected(std::format(
            "The fork's worktree, {}, is gone or no longer on {}, so there is nothing to land.",
            directory.string(), branch));
    };
    std::filesystem::path within = directory;
    std::error_code ec;
    while (!within.empty() && !std::filesystem::is_directory(within, ec)
           && within != within.parent_path()) {
        within = within.parent_path();
    }
    const auto root = checkout_root(within);
    if (root.empty()) return gone();
    const auto on_branch = run(git(root, "symbolic-ref --quiet --short HEAD"), kMaxIdBytes,
                               Stderr::discarded);
    if (on_branch.exit_code != 0 || trimmed(on_branch.output) != branch) return gone();
    const auto target = core::workspace::SessionWorkspace::normalize_path(
        repository.empty() ? in_main_checkout(root) : repository);
    const auto common_dir = [](const std::filesystem::path& checkout) {
        const auto found = run(git(checkout, "rev-parse --path-format=absolute --git-common-dir"),
                               4096, Stderr::discarded);
        return found.exit_code == 0
            ? core::workspace::SessionWorkspace::normalize_path(trimmed(found.output))
            : std::filesystem::path{};
    };
    const auto shared = common_dir(root);
    if (target == root || shared.empty() || shared != common_dir(target)) return gone();
    return BranchWorktreeLocation{.root = root, .repository = target};
}

std::expected<std::string, std::string> pin_start_tree(const std::filesystem::path& repository,
                                                      const std::filesystem::path& root,
                                                      std::string_view branch) {
    auto tree = worktree_tree(root);
    if (!tree) return tree;
    const auto pinned = run(git(repository, std::format("update-ref {} {}",
                                                        quote(start_tree_ref(branch)),
                                                        quote(*tree))));
    if (pinned.exit_code != 0) {
        return std::unexpected(std::format("git could not keep the worktree's starting point: {}",
                                           trimmed(pinned.output)));
    }
    return tree;
}

std::expected<Landed, std::string> land_branch_worktree(const std::filesystem::path& repository,
                                                        const std::filesystem::path& root,
                                                        std::string_view branch,
                                                        std::string_view start_tree,
                                                        LandAs how) {
    std::error_code ec;
    if (!std::filesystem::is_directory(root, ec)) {
        return std::unexpected(std::format(
            "The fork's worktree {} is gone, so there is nothing left to land.", root.string()));
    }
    return how == LandAs::merge ? land_merge(repository, root, branch)
                                : land_changes(repository, root, branch, start_tree);
}

} // namespace core::scm
