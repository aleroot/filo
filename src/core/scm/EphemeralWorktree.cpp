#include "EphemeralWorktree.hpp"
#include "WorktreeSupport.hpp"
#include "../landrun/LandrunSettings.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <system_error>
#include <utility>

#include <unistd.h>

namespace core::scm {

namespace {

using worktree::git;
using worktree::quote;
using worktree::run;

std::string unique_suffix() {
  static std::atomic_uint64_t counter{0};
  const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
  return std::to_string(static_cast<std::uint64_t>(now)) + "-" +
         std::to_string(counter.fetch_add(1, std::memory_order_relaxed)) + "-" +
         std::to_string(static_cast<std::uint64_t>(::getpid()));
}

// Commits are made with an explicit identity so the worktree works even when
// the machine has no configured user, and never runs repository hooks.
constexpr std::string_view kCommitFlags =
    "-c user.email=boost@filo.local -c user.name=Filo "
    "-c commit.gpgsign=false -c core.hooksPath=/dev/null";

} // namespace

EphemeralWorktree::EphemeralWorktree(EphemeralWorktree &&other) noexcept
    : repository_root_(std::move(other.repository_root_)),
      root_(std::move(other.root_)) {
  other.root_.clear();
}

EphemeralWorktree &
EphemeralWorktree::operator=(EphemeralWorktree &&other) noexcept {
  if (this != &other) {
    release();
    repository_root_ = std::move(other.repository_root_);
    root_ = std::move(other.root_);
    other.root_.clear();
  }
  return *this;
}

EphemeralWorktree::~EphemeralWorktree() { release(); }

std::optional<EphemeralWorktree>
EphemeralWorktree::create(const std::filesystem::path &repository_root,
                          std::string_view label) {
  // Worktree creation can run repository-defined checkout filters and hooks.
  // This implementation launches Git on the host, outside Landrun, so it must
  // not run while the user has requested process confinement.
  if (core::landrun::LandrunSettings::instance().enabled())
    return std::nullopt;
  std::error_code ec;
  if (repository_root.empty() ||
      !std::filesystem::is_directory(repository_root, ec))
    return std::nullopt;

  // A repository without a commit has nothing to branch a worktree from.
  if (run(git(repository_root, "rev-parse --verify --quiet HEAD")).exit_code != 0)
    return std::nullopt;

  const auto base = std::filesystem::temp_directory_path(ec);
  if (ec)
    return std::nullopt;
  const auto root =
      base / ("filo-boost-" + worktree::sanitize(label) + "-" + unique_suffix());
  if (std::filesystem::exists(root, ec))
    return std::nullopt;

  if (run(git(repository_root,
              "worktree add --detach --quiet " + quote(root.string()) + " HEAD"))
          .exit_code != 0) {
    std::filesystem::remove_all(root, ec);
    return std::nullopt;
  }
  EphemeralWorktree worktree(repository_root, root);

  // Filo's own configuration (gitignored, so not checked out) lets the copy
  // find its verification recipes; it stays ignored, so it never appears in
  // the candidate diff. The candidate starts from the user's real state: the
  // uncommitted tracked changes are seeded, then committed as the baseline.
  worktree::apply_uncommitted_changes(repository_root, root);
  worktree::copy_project_config(repository_root, root);

  // Snapshot the seeded state as a commit so patch() is exactly the worker's
  // own change, including any file it adds.
  if (run(git(root, "add -A")).exit_code != 0 ||
      run(git(root, std::string(kCommitFlags) +
                        " commit --quiet --allow-empty --no-verify "
                        "-m filo-boost-baseline"))
              .exit_code != 0) {
    return std::nullopt; // destructor removes the worktree
  }
  return worktree;
}

std::optional<std::string>
EphemeralWorktree::patch(std::size_t limit) const {
  if (!valid())
    return std::nullopt;
  if (run(git(root_, "add -A")).exit_code != 0)
    return std::nullopt;
  auto diff = run(git(root_, "--no-pager diff --no-ext-diff --no-textconv "
                             "--no-color --cached HEAD --"),
                  limit);
  if (diff.exit_code != 0)
    return std::nullopt;
  if (diff.truncated)
    diff.output +=
        "\n[Candidate diff truncated: inspect the worktree change set before "
        "adopting it wholesale.]\n";
  return diff.output;
}

void EphemeralWorktree::release() noexcept {
  if (root_.empty())
    return;
  std::error_code ec;
  const auto root = std::exchange(root_, {});
  static_cast<void>(run(git(repository_root_,
                            "worktree remove --force " + quote(root.string()))));
  std::filesystem::remove_all(root, ec);
  static_cast<void>(run(git(repository_root_, "worktree prune")));
}

} // namespace core::scm
