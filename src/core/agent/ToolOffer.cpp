#include "ToolOffer.hpp"

#include "SubagentOrchestrator.hpp"
#include "ToolBatch.hpp"
#include "ToolDispatcher.hpp"
#include "../context/PromptFraming.hpp"
#include "../llm/advisor/ConversationAdvisor.hpp"
#include "../tools/CodexWebRun.hpp"
#include "../tools/SelectTools.hpp"
#include "../tools/ToolManager.hpp"
#include "../tools/ToolNames.hpp"

#include <string>
#include <utility>

namespace core::agent {

namespace names = core::tools::names;

void ToolOffer::declare(core::llm::ChatRequest& request, const ToolOfferScope& scope) const {
    request.tools = registry_.get_all_tools(scope.session.transport);
    // The turn's advisor, in the shape its host runs it: one for all of the
    // turn's steps, so its tool list does not change under it. A tool it adds
    // goes through the turn's tool filter like every other.
    advisor_.declare(request, scope.advisor);
    std::erase_if(request.tools, [&](const core::llm::Tool& tool) {
        return !scope.allows(tool.function.name)
            || (scope.without_memory && tool.function.name == names::kMemory);
    });
    add_conversation_tools(request, scope);
    // Codex's web.run takes web_search's place where the model was
    // trained on it; turning web_search off turns it off too.
    if (const auto web = scope.framing ? scope.framing->standalone_web_search() : std::nullopt) {
        for (auto& tool : request.tools) {
            if (tool.function.name != names::kWebSearch) continue;
            tool.function = core::tools::web_run_definition(request.model, web->literature_search);
        }
    }
    // A read-only mode offers no tool that writes, nor the handoff to a model
    // that would.
    if (scope.read_only) {
        std::erase_if(request.tools, [](const core::llm::Tool& tool) {
            return is_withheld_when_read_only(tool.function.name);
        });
    }
    // After every filter, so select_tools lists only tools this request may offer.
    core::tools::offer_deferred_tools(
        request, scope.allows(names::kSelectTools), scope.context_window_tokens);
}

void ToolOffer::add_conversation_tools(
    core::llm::ChatRequest& request, const ToolOfferScope& scope) const {
    const auto add = [&](const std::string& name) {
        if (!scope.allows(name)) return;
        if (auto definition = dispatcher_.definition(name)) {
            request.tools.push_back(core::llm::Tool{.function = std::move(*definition)});
        }
    };
    // Names the roots of this request's session, which the live one may have
    // left behind.
    if (scope.allows(SubagentOrchestrator::kTaskToolName)) {
        request.tools.push_back(
            orchestrator_.task_tool_definition(scope.session.workspace_view().ordered_roots()));
    }
    add(std::string(names::kWriteTodos));
    add(std::string(names::kReadToolResult));
    add(std::string(names::kReview));
    if (scope.plan_handoff && scope.allows(names::kExitPlanMode)
        && scope.allows(names::kEnterPlanMode)) {
        add(std::string(names::kExitPlanMode));
        add(std::string(names::kEnterPlanMode));
    }
    // The framing decides which of these its prompt makes sense of.
    if (!scope.framing) return;
    for (const auto& name : scope.framing->harness_tools()) add(name);
}

} // namespace core::agent
