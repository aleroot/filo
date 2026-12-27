#pragma once

/**
 * @file PromptState.hpp
 * @brief The prompt one conversation carries, and what it told the model.
 *
 * A provider caches the prompt ahead of the whole conversation, so its text
 * changes only when something it describes does. What changes while the
 * conversation runs (the settings, the task state, the repository) reaches
 * the model as a message instead: this remembers what the model was last
 * told, and writes the update when that no longer holds.
 *
 * Not synchronised: its owner guards it with the lock that guards the
 * conversation the prompt opens.
 */

#include "SessionUpdate.hpp"
#include "../context/ContextBuilder.hpp"
#include "../context/PromptFraming.hpp"
#include "../context/SessionContext.hpp"
#include "../llm/Models.hpp"
#include "../session/RecurringPrompts.hpp"
#include "../tools/ToolSelection.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace core::memory {
class MemorySystem;
}

namespace core::agent {

/// What the stable prompt is written from, besides its framing.
struct PromptSources {
    const core::context::SessionContext& session;
    AgentMode mode;
    const core::tools::ToolSelection& tools;
    /// Memories are ranked against it.
    const std::vector<core::llm::Message>& conversation;
    const core::memory::MemorySystem& memory;
};

class PromptState {
public:
    using RenderTaskState = std::function<std::string()>;

    /// The frozen prompt (memory block included) and what the conversation
    /// was told. A fork that takes it starts with the same bytes.
    struct Seed {
        /// How the prompt is written for the current model and mode
        /// (context::prompt_framing_for).
        std::shared_ptr<const core::context::PromptFraming> framing;
        core::context::PromptPlan plan;
        /// @c plan, rendered.
        std::string prefix;
        /// The memories @c plan recalls.
        std::vector<std::string> memory_entry_ids;
        core::session::WorkflowHints workflows;
        /// The session settings @c plan describes.
        SessionSettings settings;
        /// The session settings the model was last told about: by the prompt
        /// of the first request it saw, then by [Session Update] messages.
        /// Unset until that request, and again once the conversation is
        /// replaced, compacted or rewound, when the next prompt tells it.
        std::optional<SessionSettings> announced_settings;
        /// The task state the prompt carries: the live one when the first
        /// request is built, then frozen. Unset like announced_settings,
        /// but kept by a rewind.
        std::optional<std::string> task_state;
        /// The task state the model was last told about, by the prompt or by
        /// the latest [Task State Update].
        std::string announced_task_state;
    };

    [[nodiscard]] const Seed& seed() const noexcept { return frozen_; }
    /// Takes @p seed as the prompt until something changes it.
    void adopt(Seed seed);

    [[nodiscard]] const std::shared_ptr<const core::context::PromptFraming>& framing() const noexcept {
        return frozen_.framing;
    }
    /// Writes the prompt as @p framing does from its next refresh on. False
    /// when it already is written that way.
    [[nodiscard]] bool reframe(std::shared_ptr<const core::context::PromptFraming> framing);

    /// The stable prompt no longer describes the session: the next refresh
    /// writes it again.
    void invalidate() noexcept { stale_ = true; }
    /// Writes the stable prompt when it is stale or was never written.
    void refresh(const PromptSources& sources);
    [[nodiscard]] bool written() const noexcept { return !frozen_.prefix.empty(); }
    /// The prompt was written before the user's insights were scanned.
    [[nodiscard]] bool awaiting_insights() const noexcept { return awaiting_insights_; }

    /// The plan a turn's requests carry: the stable prompt, then what the
    /// conversation holds. It tells the model its settings when nothing has.
    [[nodiscard]] core::context::PromptPlan open_request_plan(
        std::string conversation_summary, std::string task_state);
    /// The task state the prompt carries, frozen by the first call.
    [[nodiscard]] const std::string& task_state(const RenderTaskState& render);

    /// The messages that tell the model what changed since it was last told;
    /// nullopt when nothing did, or when the prompt has yet to tell it.
    [[nodiscard]] std::optional<core::llm::Message> session_update(
        const core::context::SessionContext& session, AgentMode mode);
    [[nodiscard]] std::optional<core::llm::Message> task_state_update(const RenderTaskState& render);
    /// Repository facts are never in the prompt: the first are told whole.
    [[nodiscard]] std::optional<core::llm::Message> project_facts_update(
        std::optional<core::context::ProjectFactsSnapshot> current);

    /// What the model was told belongs to the conversation that told it: one
    /// that was replaced or compacted is told afresh.
    void forget_announced() noexcept;
    /// A rewind may have dropped the update that told the settings.
    void forget_announced_settings() noexcept { frozen_.announced_settings.reset(); }
    /// Takes up the repository facts a loaded conversation was last told.
    void restore_project_facts(std::span<const core::llm::Message> conversation);

private:
    Seed frozen_;
    bool stale_ = true;
    bool awaiting_insights_ = false;
    std::optional<core::context::ProjectFactsSnapshot> project_facts_;
};

} // namespace core::agent
