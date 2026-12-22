#include "MemorySystem.hpp"

#include <algorithm>
#include <utility>

namespace core::memory {

MemorySystem::MemorySystem()
    : MemorySystem(MemoryStore{}, std::make_shared<NullToolRecoveryMemory>()) {}

MemorySystem::MemorySystem(MemoryStore store,
                           std::shared_ptr<ToolRecoveryMemory> tool_recovery,
                           std::shared_ptr<const UserInsights> insights)
    : store_(std::move(store))
    // MemoryStore is a path handle: the background service copies it and
    // both talk to the same on-disk file under the store's own lock.
    , background_(store_)
    , tool_recovery_(tool_recovery
          ? std::move(tool_recovery)
          : std::make_shared<NullToolRecoveryMemory>())
    , insights_(std::move(insights)) {}

SemanticPromptProjection MemorySystem::semantic_prompt_projection(
    const core::context::SessionContext& context,
    const PromptProjection& projection,
    bool allow_auto_capture) const {
    if (!context.memory_policy.use_memories) return {};
    std::string error;
    auto state = semantic(context).load_for_prompt(projection, &error);
    if (!error.empty()) return {};

    SemanticPromptProjection result;
    if (insights_ && state.settings.enabled && state.settings.insights && projection.max_entries) {
        // The memory budget covers content, excluding labels and capture instructions.
        // Preserve the best match even when it alone exceeds the budget.
        const auto limit = projection.max_block_chars;
        const auto first = state.entries.empty() ? 0 : state.entries.front().content.size();
        const auto available = limit ? limit - std::min(first, limit) : std::string::npos;
        // Observe availability before the read can start a background scan.
        // If it completes during the read, the card may already be present.
        const bool cold = !insights_->ready();
        auto card = insights_->card(state.settings.hidden_insights, available);
        result.block = std::move(card.general);
        result.workflows = std::move(card.workflows);
        result.awaiting_insights = cold && !card.bytes;
        if (limit && card.bytes) {
            auto remaining = limit - card.bytes;
            state.unselected_entries += std::erase_if(state.entries, [&](const MemoryEntry& entry) {
                if (entry.content.size() > remaining) return true;
                remaining -= entry.content.size();
                return false;
            });
        }
    }
    result.block += build_memory_prompt_block(state, projection.max_entries,
        allow_auto_capture && context.memory_policy.generate_memories, projection.tools);
    if (!result.block.empty()) {
        result.recalled_entry_ids.reserve(state.entries.size());
        for (const auto& entry : state.entries) {
            result.recalled_entry_ids.push_back(entry.id);
        }
    }
    return result;
}

SemanticPromptProjection MemorySystem::semantic_prompt_projection(
    const core::context::SessionContext& context,
    std::span<const core::llm::Message> conversation,
    bool allow_auto_capture) const {
    return semantic_prompt_projection(
        context,
        PromptProjection{.relevance_query = conversation_relevance_query(conversation)},
        allow_auto_capture);
}

bool MemorySystem::record_prompt_recall(
    const core::context::SessionContext& context,
    const std::vector<std::string>& entry_ids,
    std::string* error) const {
    return semantic(context).record_prompt_recall(entry_ids, error);
}

std::string MemorySystem::semantic_prompt_block(
    const core::context::SessionContext& context,
    const PromptProjection& projection,
    bool allow_auto_capture) const {
    return semantic_prompt_projection(context, projection,
                                      allow_auto_capture).block;
}

std::shared_ptr<MemorySystem> make_memory_system(MemoryConfig config) {
    MemoryStore store;
    auto insights = std::make_shared<const UserInsights>(
        core::session::SessionStore{core::session::SessionStore::default_sessions_dir()}, store.path());
    return std::make_shared<MemorySystem>(
        std::move(store), make_tool_recovery_memory(config.tool_recovery), std::move(insights));
}

std::shared_ptr<MemorySystem> make_memory_system(
    std::shared_ptr<ToolRecoveryMemory> tool_recovery) {
    return std::make_shared<MemorySystem>(MemoryStore{}, std::move(tool_recovery));
}

} // namespace core::memory
