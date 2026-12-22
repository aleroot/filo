#include "MemoryRelevance.hpp"

#include "../utils/TextRelevance.hpp"

#include "uni_algo/ranges_grapheme.h"

#include <algorithm>
#include <string>

namespace core::memory {
namespace {

/// Bound on the text memories are ranked against, in graphemes so the cut can
/// never split a character. The opening prompt plus its attachments is where the
/// identifiers worth matching live; ranking against more only dilutes the
/// weights, and an unbounded query would make the score depend on how much file
/// content happened to be attached.
constexpr std::size_t kMaxQueryGraphemes = 4000;

[[nodiscard]] std::string bounded_prefix(std::string_view text) {
    std::string bounded;
    std::size_t graphemes = 0;
    for (const std::string_view cluster : text | una::views::grapheme::utf8) {
        if (graphemes++ == kMaxQueryGraphemes) break;
        bounded += cluster;
    }
    return bounded;
}

} // namespace

bool prompt_precedes(const MemoryEntry& lhs, const MemoryEntry& rhs) noexcept {
    if (lhs.last_used_at != rhs.last_used_at) return lhs.last_used_at > rhs.last_used_at;
    if (lhs.created_at != rhs.created_at) return lhs.created_at > rhs.created_at;
    return lhs.id < rhs.id;
}

std::vector<std::size_t> rank_memories(std::span<const MemoryEntry> candidates,
                                       std::string_view query) {
    std::vector<std::size_t> order(candidates.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    const auto by_recency = [&](std::size_t lhs, std::size_t rhs) {
        return prompt_precedes(candidates[lhs], candidates[rhs]);
    };

    const core::utils::Bm25Query bm25(query);
    if (bm25.empty() || candidates.empty()) {
        std::ranges::sort(order, by_recency);
        return order;
    }
    std::vector<std::string_view> documents;
    documents.reserve(candidates.size());
    for (const auto& candidate : candidates) documents.emplace_back(candidate.content);
    const auto score = bm25.score(documents);

    std::ranges::sort(order, [&](std::size_t lhs, std::size_t rhs) {
        if (score[lhs] != score[rhs]) return score[lhs] > score[rhs];
        return by_recency(lhs, rhs);
    });
    return order;
}

bool is_user_preference(const MemoryEntry& entry) {
    return entry.content.size() <= 320 && std::ranges::contains(entry.tags, std::string_view{"user-preference"});
}

std::vector<std::size_t> select_memories(std::span<const MemoryEntry> candidates,
                                         std::string_view query,
                                         std::size_t max_entries,
                                         std::size_t max_block_chars,
                                         bool prioritize_preference) {
    if (max_entries == 0) return {};
    std::vector<std::size_t> chosen;
    chosen.reserve(std::min(max_entries, candidates.size()));
    std::size_t used = 0;
    auto order = rank_memories(candidates, query);
    // Keep the strongest task match. Give one short, explicit preference
    // the next available slot, even in a project with thousands of facts.
    if (prioritize_preference && order.size() > 1) {
        const auto best = std::ranges::find_if(order, [&](auto i) {
            return is_user_preference(candidates[i]);
        });
        if (best != order.begin() && best != order.end())
            std::rotate(order.begin() + 1, best, best + 1);
    }
    for (const std::size_t index : order) {
        if (chosen.size() == max_entries) break;
        const std::size_t size = candidates[index].content.size();
        if (max_block_chars != 0 && !chosen.empty() && used + size > max_block_chars) {
            continue;  // A shorter memory further down still fits; do not stop here.
        }
        chosen.push_back(index);
        used += size;
    }
    return chosen;
}

std::string conversation_relevance_query(
    std::span<const core::llm::Message> conversation) {
    for (const auto& message : conversation) {
        if (message.role != "user" || message.synthetic) continue;
        // The expanded content, not input_text: attachments are part of what the
        // user put in front of the agent, and they carry file paths and symbols.
        const std::string_view text = !message.content.empty()
            ? std::string_view(message.content)
            : std::string_view(message.input_text);
        if (text.empty()) continue;
        return bounded_prefix(text);
    }
    return {};
}

} // namespace core::memory
