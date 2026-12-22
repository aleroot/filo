#pragma once

#include "MemoryBackgroundService.hpp"
#include "MemoryRelevance.hpp"
#include "MemoryStore.hpp"
#include "ToolRecoveryMemory.hpp"
#include "UserInsights.hpp"

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace core::memory {

/**
 * Construction options for the process/session memory substrate.
 *
 * New memory kinds add fields here. They do not add Agent constructor
 * parameters and they do not become a singleton.
 */
struct MemoryConfig {
    bool tool_recovery = true;
};

struct SemanticPromptProjection {
    std::string block;
    std::vector<std::string> recalled_entry_ids;
    bool awaiting_insights = false;
    core::session::WorkflowHints workflows;
};

/**
 * Composition handle for Filo's long-term memory substrate.
 *
 * This is a Facade over typed memory ports, not a generic "IMemory" bag and
 * not a service locator. Each port has its own invariants, persistence, and
 * consumers:
 *
 *   semantic()      — MemoryStore: facts, preferences, user-authored notes
 *   insights       — UserInsights: what the user keeps asking for, derived
 *                    from their conversations (prompt projection only)
 *   tool_recovery() — ToolRecoveryMemory: fail→success lessons about tools
 *   background()    — MemoryBackgroundService: consolidation / review
 *
 * New memory kinds (episodic trajectories, skill habits) are added as
 * additional typed accessors here. They do not inherit a common
 * record/recall interface: the CoALA taxonomy exists because those stores
 * are *not* interchangeable.
 *
 * Ownership: execution roots (TUI, daemon, prompter) construct one
 * MemorySystem and pass the same shared_ptr into Agent, MemoryTool,
 * ContextBuilder, /memory commands, and delegated workers. Tests inject
 * fakes through the port-wrapping factory. There is no process-global
 * instance.
 */
class MemorySystem {
public:
    /// Default: the process's semantic store + inert tool-recovery.
    /// Used by tests and embedders that do not opt into persistence.
    MemorySystem();

    /// Full construction. A null `tool_recovery` becomes NullToolRecoveryMemory
    /// so callers never need a null check on the port.
    /// Null `insights` leaves the [Insights] header out of the prompt.
    MemorySystem(MemoryStore store,
                 std::shared_ptr<ToolRecoveryMemory> tool_recovery,
                 std::shared_ptr<const UserInsights> insights = nullptr);

    MemorySystem(const MemorySystem&) = delete;
    MemorySystem& operator=(const MemorySystem&) = delete;
    MemorySystem(MemorySystem&&) noexcept = default;
    MemorySystem& operator=(MemorySystem&&) noexcept = default;
    ~MemorySystem() = default;

    [[nodiscard]] MemoryStore& semantic() noexcept { return store_; }
    [[nodiscard]] const MemoryStore& semantic() const noexcept { return store_; }
    [[nodiscard]] MemoryStore semantic(const core::context::SessionContext& context) const {
        return store_.for_context(context);
    }

    [[nodiscard]] MemoryBackgroundService& background() noexcept {
        return background_;
    }
    [[nodiscard]] const MemoryBackgroundService& background() const noexcept {
        return background_;
    }

    [[nodiscard]] ToolRecoveryMemory& tool_recovery() noexcept {
        return *tool_recovery_;
    }

    [[nodiscard]] bool insights_ready() const { return insights_ && insights_->ready(); }

    [[nodiscard]] std::string audit_insights(const MemorySettings& settings) const {
        return insights_ ? insights_->audit(settings.hidden_insights)
                         : "Insights are unavailable in this session.";
    }

    /// Prompt projection of semantic memories. ContextBuilder (and any other
    /// prompt assembler) should call this rather than constructing a store.
    /// `projection.relevance_query` decides which memories win the block's
    /// entry and character budgets; leave it empty for recency order.
    [[nodiscard]] SemanticPromptProjection semantic_prompt_projection(
        const core::context::SessionContext& context,
        const PromptProjection& projection = {},
        bool allow_auto_capture = true) const;

    /// Same projection, ranked against a conversation instead of a caller-built
    /// query: the ranking text is memory policy, so it is derived here (see
    /// conversation_relevance_query) rather than assembled by the caller.
    [[nodiscard]] SemanticPromptProjection semantic_prompt_projection(
        const core::context::SessionContext& context,
        std::span<const core::llm::Message> conversation,
        bool allow_auto_capture = true) const;

    /// Counts one recall for the ids a submitted request actually carried
    /// (SemanticPromptProjection::recalled_entry_ids), keeping recall
    /// bookkeeping paired with the projection that produced the ids.
    [[nodiscard]] bool record_prompt_recall(
        const core::context::SessionContext& context,
        const std::vector<std::string>& entry_ids,
        std::string* error = nullptr) const;

    /// Text-only convenience for callers that do not need to record which
    /// memories were included in a submitted model request.
    [[nodiscard]] std::string semantic_prompt_block(
        const core::context::SessionContext& context,
        const PromptProjection& projection = {},
        bool allow_auto_capture = true) const;

private:
    MemoryStore store_;
    MemoryBackgroundService background_;
    std::shared_ptr<ToolRecoveryMemory> tool_recovery_;
    std::shared_ptr<const UserInsights> insights_;
};

/// Execution-root factory. Semantic memory uses the store this process chose
/// (process_memory_location(): the default file, a --memory file, or off) so
/// /memory, MemoryTool, and the prompt stay aligned when they share this system.
[[nodiscard]] std::shared_ptr<MemorySystem> make_memory_system(
    MemoryConfig config = {});

/// Test/embedder factory: wrap an already-built tool-recovery port.
[[nodiscard]] std::shared_ptr<MemorySystem> make_memory_system(
    std::shared_ptr<ToolRecoveryMemory> tool_recovery);

} // namespace core::memory
