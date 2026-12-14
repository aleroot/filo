#pragma once

// The vocabulary of a model-started fork: a new thread that begins as a copy
// of the conversation that started it, works on its own, and reports back.
//
// Plain values with no dependencies beyond the standard library, so the
// session layer can persist them (SessionData::forks) and the tool, the
// ledger and the host can share them without depending on each other.

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::fork {

/// How much of the parent conversation a fork starts with.
enum class Inheritance {
    /// Every replayable message, tool calls and results included. With the
    /// same workspace and model the first request re-reads the parent's
    /// prompt cache.
    full,
    /// The user's messages and the parent's final answers only.
    answers,
    /// Nothing: the assignment alone.
    none,
};

/// Where a fork writes.
enum class Isolation {
    /// A worktree when another writer already works in the same repository,
    /// else the shared checkout.
    automatic,
    /// The checkout the parent sees.
    shared,
    /// A git worktree on a branch of its own.
    worktree,
};

/// How a fork's assignment ended, as the fork (or its absence) reports it.
enum class Outcome {
    done,
    blocked,
    /// The fork's conversation no longer exists, so it can never deliver.
    abandoned,
};

/// How a fork's work joins the checkout its worktree stands in for.
enum class Landing {
    /// As uncommitted changes, for the user to review.
    changes,
    /// By merging the fork's branch.
    merge,
};

/// What a fork hands back to the thread that started it.
struct Delivery {
    Outcome outcome = Outcome::done;
    std::string summary = {};
    /// Branch, commits, pull request: whatever the parent needs to find the work.
    std::string artifacts = {};
    /// How the fork checked its work.
    std::string verification = {};
    /// ISO 8601.
    std::string delivered_at = {};
    /// Counts the fork's deliveries from 1, so a later one is news even
    /// within the same second. 0 for a fork that never delivered.
    std::uint64_t revision = 0;
};

/// What a fork records about the thread that started it.
struct Origin {
    std::string parent_id;
    std::string title;
    std::string group;
    /// The prompt-cache key the fork shares with its parent; empty when its
    /// prompt differs from the parent's, so there is nothing to share.
    std::string cache_key = {};
    /// The checkout the fork's worktree stands in for; empty in the shared
    /// checkout. A reopened fork stays out of it, as it did when it started.
    std::string replaced_checkout = {};
    std::optional<Delivery> delivery = std::nullopt;
};

/// What a parent records about a fork it started.
struct Child {
    std::string session_id;
    std::string title;
    std::string group;
    std::string working_dir = {};
    /// The worktree branch; empty in the shared checkout.
    std::string branch = {};
    std::string created_at = {};
    /// True once the parent heard a delivery of this fork, and the
    /// `revision` of the last one it heard.
    bool announced = false;
    std::uint64_t announced_revision = 0;
    /// The tree the worktree's files made when the fork started, so landing
    /// takes the fork's work alone; empty in the shared checkout and for
    /// forks started before it was recorded.
    std::string start_tree = {};
    /// The checkout the worktree stands in for, where landing brings the
    /// fork's work; empty in the shared checkout and for forks started before
    /// it was recorded (their repository's main checkout).
    std::string checkout = {};
    /// The parent landed the fork's work in its checkout, and its worktree
    /// and branch are gone.
    bool landed = false;
    /// StartOrder::key; empty for forks the model started.
    std::string key = {};
};

/// Forks the parent joins together: it hears from them once all delivered.
struct Group {
    std::string name;
    /// What the parent does when the group joins. Empty: it is only told.
    std::string then = {};
    bool joined = false;
};

/// Everything a session knows about forks: where it came from, if it is a
/// fork, and the forks it started.
struct Lineage {
    std::optional<Origin> origin = std::nullopt;
    std::vector<Child> children = {};
    std::vector<Group> groups = {};

    [[nodiscard]] bool empty() const noexcept {
        return !origin.has_value() && children.empty() && groups.empty();
    }
};

[[nodiscard]] constexpr std::string_view to_string(Inheritance value) noexcept {
    switch (value) {
        case Inheritance::full:    return "full";
        case Inheritance::answers: return "answers";
        case Inheritance::none:    return "none";
    }
    return "full";
}

[[nodiscard]] constexpr std::string_view to_string(Isolation value) noexcept {
    switch (value) {
        case Isolation::automatic: return "auto";
        case Isolation::shared:    return "shared";
        case Isolation::worktree:  return "worktree";
    }
    return "auto";
}

[[nodiscard]] constexpr std::string_view to_string(Outcome value) noexcept {
    switch (value) {
        case Outcome::done:      return "done";
        case Outcome::blocked:   return "blocked";
        case Outcome::abandoned: return "abandoned";
    }
    return "done";
}

[[nodiscard]] constexpr std::string_view to_string(Landing value) noexcept {
    switch (value) {
        case Landing::changes: return "changes";
        case Landing::merge:   return "merge";
    }
    return "changes";
}

[[nodiscard]] constexpr std::optional<Landing> parse_landing(std::string_view text) noexcept {
    if (text == "changes") return Landing::changes;
    if (text == "merge") return Landing::merge;
    return std::nullopt;
}

[[nodiscard]] constexpr std::optional<Inheritance> parse_inheritance(std::string_view text) noexcept {
    if (text == "full") return Inheritance::full;
    if (text == "answers") return Inheritance::answers;
    if (text == "none") return Inheritance::none;
    return std::nullopt;
}

[[nodiscard]] constexpr std::optional<Isolation> parse_isolation(std::string_view text) noexcept {
    if (text == "auto") return Isolation::automatic;
    if (text == "shared") return Isolation::shared;
    if (text == "worktree") return Isolation::worktree;
    return std::nullopt;
}

[[nodiscard]] constexpr std::optional<Outcome> parse_outcome(std::string_view text) noexcept {
    if (text == "done") return Outcome::done;
    if (text == "blocked") return Outcome::blocked;
    if (text == "abandoned") return Outcome::abandoned;
    return std::nullopt;
}

} // namespace core::fork
