#pragma once

/**
 * @file PromptState.hpp
 * @brief The prompt one conversation carries, and what it told the model.
 *
 * A provider caches the prompt ahead of the whole conversation, so its text
 * changes only when something it describes does. What changes while the
 * conversation runs (the settings, the task state, the repository) reaches
 * the model as a message instead: this remembers what the model was last
 * told, and writes the update when that no longer holds. Whoever changes
 * something the prompt describes picks how the model learns of it: outdate()
 * when a message tells it, invalidate() when only a new prompt can.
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
#include <string_view>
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

/// The session settings @p plan itself states: the project's instructions and
/// skills.
[[nodiscard]] SessionSettings describe_project(const core::context::PromptPlan& plan);

class PromptState {
public:
    using RenderTaskState = std::function<std::string()>;

    /// An update message, and what the model knows once it read it.
    struct Announcement {
        std::string message;
        SessionSettings settings;
        std::string task_state;
    };

    /// The frozen prompt (memory block included) and what the conversation
    /// was told. A fork that takes it starts with the same bytes.
    struct Seed {
        /// How the prompt is written for the current model and mode
        /// (context::prompt_framing_for).
        std::shared_ptr<const core::context::PromptFraming> framing;
        /// The provider and model @c framing is for.
        std::string target;
        core::context::PromptPlan plan;
        /// @c plan, rendered.
        std::string prefix;
        /// The memories @c plan recalls.
        std::vector<std::string> memory_entry_ids;
        core::session::WorkflowHints workflows;
        /// The built-in tools @c plan names.
        core::tools::ToolSelection tools;
        /// The session settings @c plan describes.
        SessionSettings settings;
        /// The session settings the model was last told about: by the prompt
        /// of the first request it saw, then by [Session Update] messages.
        /// Unset until that request, and again once the conversation is
        /// replaced or compacted, when the next prompt tells it.
        std::optional<SessionSettings> announced_settings;
        /// The task state the prompt carries: the live one when the first
        /// request is built, then frozen. Unset like announced_settings.
        std::optional<std::string> task_state;
        /// The task state the model was last told about, by the prompt or by
        /// the latest [Task State Update].
        std::string announced_task_state;
        /// The updates told since the prompt, oldest first.
        std::vector<Announcement> announcements;
        /// A request of this conversation carried @c plan as it is now.
        bool carried = false;
        /// Something @c plan describes changed after a request carried it, and
        /// a message told the model.
        bool outdated = false;
        /// It was written before the user's insights were scanned.
        bool awaiting_insights = false;
    };

    [[nodiscard]] const Seed& seed() const noexcept { return frozen_; }
    /// Takes @p seed as the prompt until something changes it.
    void adopt(Seed seed);

    [[nodiscard]] const std::shared_ptr<const core::context::PromptFraming>& framing() const noexcept {
        return frozen_.framing;
    }
    /// Writes the prompt as @p framing does for @p target, the provider and
    /// model that read it. False when it already is written that way. Another
    /// target has none of the conversation cached and reads a new prompt at
    /// once. For the same one, whose mode or catalog card changed, the prompt
    /// is only outdated.
    [[nodiscard]] bool reframe(std::shared_ptr<const core::context::PromptFraming> framing,
                               std::string target);

    /// What a prompt written again says about memories. Their order follows
    /// the conversation, so recalling them again changes the prompt even when
    /// nothing else did.
    enum class Memories { Keep, RecallAgain };
    /// The next refresh writes the stable prompt again, which costs the
    /// provider's cache of the whole conversation. A conversation the model
    /// has not been told about always recalls its memories again.
    void invalidate(Memories memories) noexcept;
    /// What the stable prompt describes changed, and a message tells a model
    /// that already read it. It is written again when that costs nothing: at
    /// the next refresh before a request carried it, else once the
    /// conversation is replaced or compacted.
    void outdate() noexcept;
    /// Writes the stable prompt when it is stale or was never written.
    void refresh(const PromptSources& sources);
    [[nodiscard]] bool written() const noexcept { return !frozen_.prefix.empty(); }
    [[nodiscard]] bool awaiting_insights() const noexcept { return frozen_.awaiting_insights; }
    /// The scan is done: takes the workflow hints, which prompts carry one at
    /// a time, and the rest too when no request has carried the prompt yet.
    void take_insights(const PromptSources& sources);

    /// Keeps the prompt of a conversation another one is about to replace for
    /// a while (a review unit), if a request carried it.
    void set_aside();
    /// Takes that prompt up again, byte for byte. False when there is none, or
    /// when what it recalls was invalidated meanwhile.
    [[nodiscard]] bool bring_back();

    /// The prompt the provider may have cached, for another process to resume
    /// the conversation with. Empty when no request carried the current one.
    [[nodiscard]] std::string saved() const;
    /// Takes up what saved() returned when @p conversation was saved, in place
    /// of the prompt just written, for the same provider and model. False,
    /// changing nothing, when that one names other tools or another project.
    /// New settings reach the model as an update. New instructions (the
    /// model's catalog card, which a starting process has yet to fetch, or
    /// another version of Filo) wait until the prompt is written again.
    [[nodiscard]] bool resume(std::string_view saved,
                              std::span<const core::llm::Message> conversation);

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
    /// The same for the settings alone: nothing is left of the conversation.
    void forget_announced_settings() noexcept;
    /// A rewind may have dropped updates: the model knows what the last one
    /// left in @p conversation told it, or else what its prompt states.
    void rewind_announced(std::span<const core::llm::Message> conversation);
    /// Takes up the repository facts a loaded conversation was last told, if
    /// any.
    void restore_project_facts(std::span<const core::llm::Message> conversation);

private:
    /// The builder for the project portion of the prompt: mode, framing and
    /// project context, without the memory block or the tool selection.
    [[nodiscard]] core::context::ContextBuilder project_builder(
        const core::context::SessionContext& session, AgentMode mode) const;
    /// The provider may hold the conversation under this very prompt.
    [[nodiscard]] bool cached() const noexcept { return frozen_.carried && !stale_; }
    /// The message that tells the model @p content, on record as told.
    [[nodiscard]] core::llm::Message announce(std::string content);

    Seed frozen_;
    std::optional<Seed> set_aside_;
    bool stale_ = true;
    bool recall_again_ = true;
    /// The project's instructions and skills may have changed since the prompt
    /// was written, in another process.
    bool recheck_project_ = false;
    std::optional<core::context::ProjectFactsSnapshot> project_facts_;
};

} // namespace core::agent
