#pragma once

#include "Workspace.hpp"

#include <algorithm>
#include <ranges>
#include <cstddef>
#include <filesystem>
#include <system_error>
#include <vector>

namespace core::workspace {

/**
 * The workspace's roots in precedence order: the primary first, then each
 * additional root in the order it was granted, empties dropped.
 *
 * This is *the* rule for "walk the workspace", shared by every subsystem that
 * discovers per-project content — steering files, skills, and anything added
 * later. Duplicating it is how a secondary root ends up winning a collision the
 * primary should have won.
 *
 * Index 0 is the primary whenever the list is non-empty. Consumers whose
 * precedence is "last one wins" (skill discovery) therefore iterate in order and
 * let the primary overwrite; consumers whose precedence is "first one wins"
 * (steering fallback) stop at the first root that can answer.
 *
 * Pure and lexical: nothing is resolved through the filesystem and no global
 * state is touched.
 */
[[nodiscard]] inline std::vector<std::filesystem::path> ordered_roots(
    const std::filesystem::path& primary,
    const std::vector<std::filesystem::path>& additional = {}) {
    std::vector<std::filesystem::path> roots;
    roots.reserve(additional.size() + 1);
    if (!primary.empty()) {
        roots.push_back(primary);
    }
    for (const auto& dir : additional) {
        if (!dir.empty()) {
            roots.push_back(dir);
        }
    }
    return roots;
}

[[nodiscard]] inline std::vector<std::filesystem::path> ordered_roots(
    const WorkspaceSnapshot& snapshot) {
    return ordered_roots(snapshot.primary, snapshot.additional);
}

/**
 * True when the additional entry @p path is an attached file rather than a
 * workspace root. The grant-time record is authoritative, so an attachment
 * stays one after its file disappears; entries without a record (roots
 * composed outside SessionWorkspace) fall back to probing the filesystem.
 */
[[nodiscard]] inline bool is_attached_file(const WorkspaceSnapshot& snapshot,
                                           const std::filesystem::path& path) {
    if (std::ranges::contains(snapshot.attached_files, path)) {
        return true;
    }
    std::error_code ec;
    return std::filesystem::is_regular_file(path, ec) && !ec;
}

/**
 * The additional entries that are workspace roots, in grant order, i.e.
 * `additional` without attached files. Prompt text and workspace discovery
 * use this: an attachment is already named in the message that carried it,
 * and repeating it in the system prompt would change the cached prefix on
 * every attachment.
 */
[[nodiscard]] inline std::vector<std::filesystem::path> additional_directories(
    const WorkspaceSnapshot& snapshot) {
    std::vector<std::filesystem::path> directories;
    directories.reserve(snapshot.additional.size());
    for (const auto& path : snapshot.additional) {
        if (!path.empty() && !is_attached_file(snapshot, path)) {
            directories.push_back(path);
        }
    }
    return directories;
}

class SessionWorkspace {
public:
    explicit SessionWorkspace(WorkspaceSnapshot snapshot)
        : snapshot_(normalize_snapshot(std::move(snapshot))) {}

    [[nodiscard]] const WorkspaceSnapshot& snapshot() const noexcept { return snapshot_; }
    [[nodiscard]] const std::filesystem::path& primary() const noexcept { return snapshot_.primary; }
    [[nodiscard]] const std::vector<std::filesystem::path>& additional() const noexcept {
        return snapshot_.additional;
    }
    /// See the free additional_directories().
    [[nodiscard]] std::vector<std::filesystem::path> additional_directories() const {
        return core::workspace::additional_directories(snapshot_);
    }
    /// A fresh conversation inherits project directories and sandbox scope,
    /// but attachments belong to the conversation that granted them.
    [[nodiscard]] SessionWorkspace without_attachments() const {
        auto snapshot = snapshot_;
        snapshot.additional = additional_directories();
        snapshot.attached_files.clear();
        return SessionWorkspace(std::move(snapshot));
    }
    [[nodiscard]] bool enforce() const noexcept { return snapshot_.enforce; }
    [[nodiscard]] std::uint64_t version() const noexcept { return snapshot_.version; }

    /// This workspace's roots in precedence order; see the free ordered_roots().
    [[nodiscard]] std::vector<std::filesystem::path> ordered_roots() const {
        return core::workspace::ordered_roots(snapshot_);
    }

    /// ordered_roots().size() without building the list, for callers that only
    /// need to know how many roots a per-root rule has to consider.
    [[nodiscard]] std::size_t root_count() const noexcept {
        return (snapshot_.primary.empty() ? 0 : 1) + snapshot_.additional.size();
    }

    [[nodiscard]] std::filesystem::path resolve_path(
        const std::filesystem::path& target_path) const
    {
        if (target_path.empty()) {
            return target_path;
        }

        if (target_path.is_absolute()) {
            return normalize_path(target_path);
        }

        if (!snapshot_.primary.empty()) {
            return normalize_path(snapshot_.primary / target_path);
        }

        return normalize_path(target_path);
    }

    /**
     * True when tools may read @p target_path.
     *
     * Scope is the union of the project roots and the readable half of the
     * session scratch scope.
     */
    [[nodiscard]] bool allows_read(const std::filesystem::path& target_path) const {
        if (!snapshot_.enforce) {
            return true;
        }
        const auto resolved_target = resolve_path(target_path);
        return is_within_project_roots(resolved_target)
            || snapshot_.scratch.allows_read(resolved_target)
            || snapshot_.extensions.allows_read(resolved_target);
    }

    /**
     * True when tools may create, modify, or remove @p target_path.
     *
     * Project roots are writable whenever they are readable; whether a *tool*
     * may mutate at all is a separate question answered by the sandbox
     * capability check (see core::tools::landrun_allows_tool). Scratch, by
     * contrast, can be readable without being writable, because that is what
     * landrun's read-only mode actually grants the shell.
     */
    [[nodiscard]] bool allows_write(const std::filesystem::path& target_path) const {
        if (!snapshot_.enforce) {
            return true;
        }
        const auto resolved_target = resolve_path(target_path);
        return is_within_project_roots(resolved_target)
            || snapshot_.scratch.allows_write(resolved_target);
    }

    /// Lexical scope check for a path that is already weakly_canonical (or a
    /// non-symlink child of one). Skips the realpath that allows_read pays.
    [[nodiscard]] bool allows_canonical_read(const std::filesystem::path& canonical) const {
        if (!snapshot_.enforce) {
            return true;
        }
        return is_within_project_roots(canonical)
            || snapshot_.scratch.allows_read_normalized(canonical)
            || snapshot_.extensions.allows_read_normalized(canonical);
    }

    [[nodiscard]] bool allows_canonical_write(const std::filesystem::path& canonical) const {
        if (!snapshot_.enforce) {
            return true;
        }
        return is_within_project_roots(canonical)
            || snapshot_.scratch.allows_write_normalized(canonical);
    }

    /**
     * True when @p target_path is in scope only because of the scratch scope.
     *
     * Lets callers tell "in scope because the user opened this project" apart
     * from "in scope because it is scratch", which matters for presentation and
     * for repo-relative logic that is meaningless outside a project root.
     */
    [[nodiscard]] bool is_scratch_path(const std::filesystem::path& target_path) const {
        const auto resolved_target = resolve_path(target_path);
        return !is_within_project_roots(resolved_target)
            && snapshot_.scratch.allows_read(resolved_target);
    }

    [[nodiscard]] const FileAccessScope& scratch() const noexcept {
        return snapshot_.scratch;
    }
    /// Read-only skill and plugin bundle roots; see WorkspaceSnapshot::extensions.
    [[nodiscard]] const FileAccessScope& extensions() const noexcept {
        return snapshot_.extensions;
    }

    // Extends an enforced workspace with existing absolute files or
    // directories. Validation, normalization, de-duplication, and versioning
    // live here so every caller observes the same workspace invariants.
    std::size_t add_additional_paths(
        const std::vector<std::filesystem::path>& paths) {
        std::size_t added = 0;
        for (const auto& path : paths) {
            if (path.empty() || !path.is_absolute()) {
                continue;
            }

            const auto normalized = normalize_path(path);
            std::error_code ec;
            const bool is_file = std::filesystem::is_regular_file(normalized, ec);
            ec.clear();
            const bool is_directory = std::filesystem::is_directory(normalized, ec);
            if ((!is_file && !is_directory) || allows_read(normalized)) {
                continue;
            }

            if (is_directory) {
                std::erase_if(snapshot_.additional, [&](const auto& existing) {
                    return is_subpath(normalized, existing);
                });
            }
            snapshot_.additional.push_back(normalized);
            if (is_file) {
                snapshot_.attached_files.push_back(normalized);
            }
            ++added;
        }

        if (added > 0) {
            prune_attached_files(snapshot_);
            ++snapshot_.version;
        }
        return added;
    }

    // Remove only an explicit directory grant. Never touch files on disk.
    bool remove_additional_directory(const std::filesystem::path& directory) {
        const auto root = resolve_path(directory);
        if (root == snapshot_.primary || is_attached_file(snapshot_, root)
            || std::erase(snapshot_.additional, root) == 0) {
            return false;
        }
        ++snapshot_.version;
        return true;
    }

    // Replaces the primary workspace root in place. Validates that the new
    // root exists as a directory before normalizing and applying it, and
    // drops any additional roots that are now redundant (nested under the
    // new primary), mirroring add_additional_paths' de-duplication. Returns
    // false (leaving the snapshot untouched) when the candidate is empty,
    // not a directory, or identical to the current primary.
    bool set_primary(const std::filesystem::path& new_primary) {
        if (new_primary.empty()) {
            return false;
        }

        std::error_code ec;
        if (!std::filesystem::is_directory(new_primary, ec)) {
            return false;
        }

        const auto normalized = normalize_path(new_primary);
        if (normalized == snapshot_.primary) {
            return false;
        }

        snapshot_.primary = normalized;
        std::erase_if(snapshot_.additional, [&](const auto& existing) {
            return is_subpath(normalized, existing);
        });
        prune_attached_files(snapshot_);
        ++snapshot_.version;
        return true;
    }

    /**
     * True when @p target is @p root itself or sits inside it.
     *
     * Purely lexical: both operands are normalized but never resolved through
     * the filesystem, so this stays usable for roots that may not exist yet.
     * Public because workspace composition outside this class (the CLI's
     * `-w/--work-dir` resolver) has to apply the same containment rule that
     * set_primary() and add_additional_paths() apply here.
     */
    [[nodiscard]] static bool is_subpath(const std::filesystem::path& root,
                                        const std::filesystem::path& target) {
        const auto normalized_root = root.lexically_normal();
        const auto normalized_target = target.lexically_normal();

        auto root_it = normalized_root.begin();
        auto target_it = normalized_target.begin();
        while (root_it != normalized_root.end() && target_it != normalized_target.end()) {
            if (*root_it != *target_it) {
                return false;
            }
            ++root_it;
            ++target_it;
        }
        return root_it == normalized_root.end();
    }

    [[nodiscard]] static WorkspaceSnapshot normalize_snapshot(WorkspaceSnapshot snapshot) {
        snapshot.primary = snapshot.primary.empty()
            ? std::filesystem::path{}
            : normalize_path(snapshot.primary);

        for (auto& dir : snapshot.additional) {
            if (!dir.empty()) {
                dir = normalize_path(dir);
            }
        }

        snapshot.additional.erase(
            std::remove_if(
                snapshot.additional.begin(),
                snapshot.additional.end(),
                [](const auto& path) { return path.empty(); }),
            snapshot.additional.end());

        // An additional root that *is* the primary grants nothing and would be
        // rendered to the model as a second, identical workspace line, so it is
        // dropped here rather than at every construction site. Roots merely
        // nested under the primary are left alone: they are redundant for path
        // enforcement but callers such as the landrun policy compiler treat the
        // explicit list as meaningful, and de-duplicating them is the job of the
        // code that composes the snapshot (see core::cli::resolve_work_dirs).
        if (!snapshot.primary.empty()) {
            snapshot.additional.erase(
                std::remove_if(
                    snapshot.additional.begin(),
                    snapshot.additional.end(),
                    [&](const auto& path) { return path == snapshot.primary; }),
                snapshot.additional.end());
        }

        for (auto& file : snapshot.attached_files) {
            if (!file.empty()) {
                file = normalize_path(file);
            }
        }
        prune_attached_files(snapshot);

        // The scratch roots are normalized but *not* resolved through the
        // filesystem. Several of them (the sandbox's runtime root, the host
        // TMPDIR) may not exist yet when the snapshot is built, and
        // weakly_canonical() resolves a nonexistent path differently from a
        // probe taken later under that same root. Lexical normalization keeps
        // roots and probes on the same footing.
        snapshot.scratch.normalize();
        snapshot.extensions.normalize();

        return snapshot;
    }

    [[nodiscard]] static std::filesystem::path normalize_path(const std::filesystem::path& path) {
        std::error_code ec;
        auto normalized = std::filesystem::weakly_canonical(path, ec);
        if (!ec) {
            return follow_missing_links(normalized.lexically_normal());
        }

        ec.clear();
        normalized = std::filesystem::absolute(path, ec);
        if (!ec) {
            return normalized.lexically_normal();
        }

        return path.lexically_normal();
    }

private:
    // weakly_canonical() keeps a link whose target does not exist, but a write
    // follows it and creates that target. The scope checks must see the target.
    static std::filesystem::path follow_missing_links(std::filesystem::path path) {
        constexpr int kMaxLinks = 40;
        std::error_code ec;
        for (int links = 0; links < kMaxLinks && !std::filesystem::exists(path, ec); ++links) {
            std::filesystem::path next;
            std::filesystem::path prefix;
            for (auto part = path.begin(); part != path.end(); ++part) {
                prefix /= *part;
                if (!next.empty()) {
                    next /= *part;
                } else if (std::filesystem::is_symlink(prefix, ec)) {
                    next = prefix.parent_path() / std::filesystem::read_symlink(prefix, ec);
                }
            }
            if (next.empty()) break;
            next = std::filesystem::weakly_canonical(next, ec);
            if (ec) break;
            path = next.lexically_normal();
        }
        return path;
    }

    // Keeps attached_files a duplicate-free subset of additional, so every
    // path that stops being a root also stops being an attachment.
    static void prune_attached_files(WorkspaceSnapshot& snapshot) {
        std::vector<std::filesystem::path> kept;
        for (auto& file : snapshot.attached_files) {
            if (std::ranges::contains(snapshot.additional, file)
                && !std::ranges::contains(kept, file)) {
                kept.push_back(std::move(file));
            }
        }
        snapshot.attached_files = std::move(kept);
    }

    [[nodiscard]] bool is_within_project_roots(
        const std::filesystem::path& resolved_target) const {
        if (!snapshot_.primary.empty() && is_subpath(snapshot_.primary, resolved_target)) {
            return true;
        }
        return std::ranges::any_of(
            snapshot_.additional,
            [&](const auto& additional) { return is_subpath(additional, resolved_target); });
    }

    WorkspaceSnapshot snapshot_;
};

/**
 * The workspace a process with several sessions shows to remote clients.
 * @p active keeps its primary, enforcement, and scratch scope; every project
 * root of @p sessions joins as an additional directory, in session order.
 * Attachments stay with the session that granted them.
 */
[[nodiscard]] inline WorkspaceSnapshot merged_workspace(
    const SessionWorkspace& active,
    const std::vector<SessionWorkspace>& sessions) {
    auto merged = active.without_attachments().snapshot();
    for (const auto& session : sessions) {
        for (auto& root : session.without_attachments().ordered_roots()) {
            if (root != merged.primary && !std::ranges::contains(merged.additional, root)) {
                merged.additional.push_back(std::move(root));
            }
        }
    }
    return merged;
}

} // namespace core::workspace
