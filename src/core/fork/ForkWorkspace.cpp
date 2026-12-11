#include "ForkWorkspace.hpp"

#include "core/workspace/SessionWorkspace.hpp"

#include <algorithm>
#include <format>
#include <optional>
#include <string_view>
#include <system_error>
#include <utility>

namespace core::fork {

namespace {

using core::workspace::SessionWorkspace;

[[nodiscard]] bool inside(const std::filesystem::path& root,
                          const std::filesystem::path& target) {
    return !root.empty() && !target.empty() && SessionWorkspace::is_subpath(root, target);
}

/// Why no worktree can be made for @p facts, if one cannot.
[[nodiscard]] std::optional<std::string_view> worktree_unavailable(const IsolationFacts& facts) {
    if (facts.repository.empty()) {
        return "The fork's directory is not in a git repository, so it cannot have a worktree.";
    }
    if (!facts.worktrees_available) return "Worktrees are unavailable while the sandbox is on.";
    return std::nullopt;
}

} // namespace

ForkScope fork_workspace(const core::workspace::WorkspaceSnapshot& parent,
                         const std::filesystem::path& working_dir,
                         const std::filesystem::path& replaced) {
    ForkScope scope{.snapshot = parent};
    auto& snapshot = scope.snapshot;
    snapshot.primary = working_dir;
    snapshot.additional.clear();
    for (const auto& root : core::workspace::ordered_roots(parent)) {
        if (root == working_dir || inside(replaced, root)) continue;
        if (!std::ranges::contains(snapshot.additional, root)) {
            snapshot.additional.push_back(root);
        }
    }
    std::erase_if(snapshot.attached_files, [&](const auto& file) {
        return !std::ranges::contains(snapshot.additional, file);
    });
    ++snapshot.version;

    scope.confined = replaced.empty()
        || std::ranges::none_of(core::workspace::ordered_roots(snapshot),
                                [&](const auto& root) { return inside(root, replaced); });
    return scope;
}

std::optional<core::workspace::WorkspaceSnapshot> reopened_workspace(
    const core::workspace::WorkspaceSnapshot& current, const Origin& origin,
    const std::filesystem::path& working_dir) {
    std::error_code ec;
    if (working_dir.empty() || !std::filesystem::is_directory(working_dir, ec)) {
        return std::nullopt;
    }
    const auto replaced = origin.replaced_checkout.empty()
        ? std::filesystem::path{}
        : SessionWorkspace::normalize_path(origin.replaced_checkout);
    return fork_workspace(current, SessionWorkspace::normalize_path(working_dir), replaced)
        .snapshot;
}

std::expected<IsolationChoice, std::string> choose_isolation(const IsolationFacts& facts) {
    if (!facts.base.empty()) {
        if (facts.requested == Isolation::shared) {
            return std::unexpected(std::format(
                "A fork from base '{}' works on a new branch in its own worktree; a shared "
                "checkout stays on the commit it has. Leave out 'isolation', or leave out "
                "'base' to share the checkout.",
                facts.base));
        }
        if (auto reason = worktree_unavailable(facts)) {
            return std::unexpected(std::format(
                "{} Leave out 'base' to share the checkout.", *reason));
        }
        return IsolationChoice{
            .isolation = Isolation::worktree,
            .reason = std::format(
                "Own worktree on a new branch from {}, without this checkout's uncommitted "
                "changes.",
                facts.base),
        };
    }
    const bool repository = !facts.repository.empty();
    switch (facts.requested) {
        case Isolation::shared:
            return IsolationChoice{
                .isolation = Isolation::shared,
                .reason = facts.shares_with_writer
                    ? "Shared checkout, as requested; another thread also writes here."
                    : "Shared checkout, as requested.",
            };
        case Isolation::worktree:
            if (auto reason = worktree_unavailable(facts)) {
                return std::unexpected(std::format("{} Use isolation \"shared\".", *reason));
            }
            return IsolationChoice{
                .isolation = Isolation::worktree,
                .reason = "Own worktree, as requested.",
            };
        case Isolation::automatic:
            break;
    }
    if (!repository) {
        return IsolationChoice{
            .isolation = Isolation::shared,
            .reason = "Shared checkout: the directory is not in a git repository.",
        };
    }
    if (!facts.shares_with_writer) {
        return IsolationChoice{
            .isolation = Isolation::shared,
            .reason = "Shared checkout: no other thread writes in this repository.",
        };
    }
    if (!facts.worktrees_available) {
        return IsolationChoice{
            .isolation = Isolation::shared,
            .reason = "Shared checkout: another thread writes in this repository, but "
                      "worktrees are unavailable while the sandbox is on.",
        };
    }
    return IsolationChoice{
        .isolation = Isolation::worktree,
        .reason = std::format("Own worktree: another thread already writes in {}.",
                              facts.repository.filename().string()),
    };
}

} // namespace core::fork
