#pragma once

/**
 * @file ToolOffer.hpp
 * @brief Which tools one request of a conversation declares.
 *
 * Starts from the registry, adds the tools the conversation serves itself,
 * and takes out what the turn, its mode or its model does not allow. Reads
 * nothing of the Agent: what differs between requests comes in a
 * ToolOfferScope.
 */

#include "../context/SessionContext.hpp"
#include "../llm/Advisor.hpp"
#include "../llm/Models.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>

namespace core::context {
class PromptFraming;
}
namespace core::llm::advisor {
class ConversationAdvisor;
}
namespace core::tools {
class ToolManager;
}

namespace core::agent {

class SubagentOrchestrator;
class ToolDispatcher;

/// What decides the tools of one request.
struct ToolOfferScope {
    core::context::SessionContext session;
    /// The window of the model the request goes to; bounds the tools it
    /// declares up front (core::tools::offer_deferred_tools).
    std::size_t context_window_tokens = 0;
    /// The mode forbids changes (PLAN, RESEARCH).
    bool read_only = false;
    /// The turn may call the named tool.
    std::function<bool(std::string_view)> allows;
    /// Memory failed repeatedly and is gone for the rest of the turn.
    bool without_memory = false;
    /// The turn's model plans for a cheaper one.
    bool plan_handoff = false;
    std::optional<core::llm::AdvisorBinding> advisor;
    /// How the prompt is written for the model; it decides which harness
    /// tools the model was trained to call.
    std::shared_ptr<const core::context::PromptFraming> framing;
};

class ToolOffer {
public:
    ToolOffer(const core::tools::ToolManager& registry,
              const SubagentOrchestrator& orchestrator,
              const ToolDispatcher& dispatcher,
              const core::llm::advisor::ConversationAdvisor& advisor) noexcept
        : registry_(registry), orchestrator_(orchestrator), dispatcher_(dispatcher), advisor_(advisor) {}

    /// Fills @p request, whose model and messages are set, with its tools.
    void declare(core::llm::ChatRequest& request, const ToolOfferScope& scope) const;

private:
    /// The tools the conversation serves itself.
    void add_conversation_tools(core::llm::ChatRequest& request, const ToolOfferScope& scope) const;

    const core::tools::ToolManager& registry_;
    const SubagentOrchestrator& orchestrator_;
    const ToolDispatcher& dispatcher_;
    const core::llm::advisor::ConversationAdvisor& advisor_;
};

} // namespace core::agent
