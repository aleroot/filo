#include "core/history/PromptTree.hpp"

#include <algorithm>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace core::history {

namespace {

/// The listed entries of each session, and the forks each session started.
class ThreadIndex {
public:
    ThreadIndex(std::span<const PromptHistoryEntry> records, const PromptTreeOptions& options)
        : records_(records) {
        for (std::size_t i = 0; i < records.size(); ++i) {
            const auto& entry = records[i];
            if (!options.include_drafts && entry.kind == PromptKind::Draft) continue;
            if (!options.include_commands && is_command_entry(entry)) continue;
            if (options.only_sessions && !options.only_sessions->contains(entry.session_id)) continue;
            if (entry.session_id.empty()) {
                standalone_.push_back(i);
                continue;
            }
            auto [it, inserted] = sessions_.try_emplace(entry.session_id);
            if (inserted) order_.push_back(entry.session_id);
            it->second.push_back(i);
        }
        for (const auto& session : order_) {
            if (const auto* parent = listed_parent(session)) forks_[*parent].push_back(session);
        }
    }

    /// Every top-level node: threads that are not a listed thread's fork,
    /// then entries without a session.
    std::vector<PromptNode> roots() {
        std::vector<PromptNode> result;
        for (const auto& session : order_) {
            if (!listed_parent(session)) result.push_back(build(session, PromptRole::Initial));
        }
        // Forks whose parents fork from them form a cycle no root reaches;
        // each still has to be listed somewhere.
        for (const auto& session : order_) {
            if (!built_.contains(session)) result.push_back(build(session, PromptRole::Initial));
        }
        for (const auto index : standalone_) {
            result.push_back(PromptNode{.entry = index, .role = PromptRole::Initial});
        }
        return result;
    }

private:
    /// The listed thread @p session was forked from (the first parent its
    /// entries name), or null when it stands at the top level.
    const std::string* listed_parent(const std::string& session) const {
        for (const auto index : sessions_.at(session)) {
            const auto& parent = records_[index].parent_session_id;
            if (parent.empty()) continue;
            return parent != session && sessions_.contains(parent) ? &parent : nullptr;
        }
        return nullptr;
    }

    PromptNode build(const std::string& session, PromptRole role) {
        built_.insert(session);
        const auto& entries = sessions_.at(session);
        PromptNode node{.entry = entries.front(), .role = role};
        for (auto it = std::next(entries.begin()); it != entries.end(); ++it) {
            node.children.push_back(PromptNode{.entry = *it, .role = PromptRole::FollowUp});
        }
        if (const auto forks = forks_.find(session); forks != forks_.end()) {
            for (const auto& fork : forks->second) {
                if (!built_.contains(fork)) node.children.push_back(build(fork, PromptRole::Fork));
            }
            std::ranges::sort(node.children, {}, &PromptNode::entry);
        }
        return node;
    }

    std::span<const PromptHistoryEntry> records_;
    std::unordered_map<std::string, std::vector<std::size_t>> sessions_;
    std::vector<std::string> order_;  ///< Sessions by first listed entry.
    std::unordered_map<std::string, std::vector<std::string>> forks_;
    std::vector<std::size_t> standalone_;
    std::unordered_set<std::string> built_;
};

/// Fills `latest` and `prompt_count` bottom-up; returns the prompt count.
std::size_t summarize(PromptNode& node) {
    node.latest = node.entry;
    node.prompt_count = 1;
    for (auto& child : node.children) {
        node.prompt_count += summarize(child);
        node.latest = std::max(node.latest, child.latest);
    }
    return node.prompt_count;
}

bool holds_session(const PromptNode& node, std::span<const PromptHistoryEntry> records,
                   std::string_view session) {
    if (records[node.entry].session_id == session) return true;
    return std::ranges::any_of(node.children, [&](const PromptNode& child) {
        return holds_session(child, records, session);
    });
}

} // namespace

bool is_command_entry(const PromptHistoryEntry& entry) noexcept {
    return entry.text.starts_with('/');
}

PromptForest build_prompt_tree(std::span<const PromptHistoryEntry> records,
                               const PromptTreeOptions& options) {
    // The current thread, then the current workspace's, then the rest.
    enum class Group : std::uint8_t { Current, Local, Other };
    const auto group_of = [&](const PromptNode& root) {
        if (!options.current_session.empty() && holds_session(root, records, options.current_session)) {
            return Group::Current;
        }
        return options.current_workspace.empty()
                || records[root.entry].workspace == options.current_workspace
            ? Group::Local : Group::Other;
    };

    PromptForest forest;
    std::vector<std::pair<Group, PromptNode>> grouped;
    for (auto& root : ThreadIndex(records, options).roots()) {
        forest.prompt_count += summarize(root);
        grouped.emplace_back(group_of(root), std::move(root));
    }
    // Each group newest first.
    std::ranges::stable_sort(grouped, [](const auto& a, const auto& b) {
        return std::tuple(a.first, b.second.latest) < std::tuple(b.first, a.second.latest);
    });
    for (auto& [group, root] : grouped) {
        if (group != Group::Other) ++forest.local_count;
        forest.roots.push_back(std::move(root));
    }
    return forest;
}

} // namespace core::history
