#include "AdvisorHosts.hpp"

#include "../../tools/ToolNames.hpp"
#include "../AdvisorSupport.hpp"

#include <algorithm>
#include <format>

namespace core::llm::advisor {
namespace {

[[nodiscard]] std::string_view model_name(std::string_view model) {
    return model.empty() ? std::string_view("This model") : model;
}

} // namespace

// ---------------------------------------------------------------------------
// ProviderAdvisorHost
// ---------------------------------------------------------------------------

std::expected<AdvisorBinding, std::string> ProviderAdvisorHost::take(
    const AdvisorTurn& turn, const AdvisorSelection& selection) const {
    // Another provider's model is not this provider's to run.
    if (!selection.provider.empty() && selection.provider != turn.provider_name) {
        return std::unexpected(std::string{});
    }
    const auto support = turn.provider.advisor_support();
    if (!support) return std::unexpected(std::string{});
    const AdvisorSpec spec{.model = selection.model};
    if (!support->supports(turn.model, spec)) {
        return std::unexpected(support->unsupported_reason(turn.model, spec));
    }
    return AdvisorBinding{.host = AdvisorHost::Provider, .model = selection.model};
}

std::string ProviderAdvisorHost::unavailable_on(const AdvisorTurn& turn,
                                                const AdvisorBinding& binding) const {
    const auto support = turn.provider.advisor_support();
    if (support && support->supports(turn.model, AdvisorSpec{.model = binding.model})) return {};
    return std::format("{} does not accept {} as an advisor.", turn.model, binding.model);
}

void ProviderAdvisorHost::declare(ChatRequest& request, const AdvisorBinding& binding) const {
    request.advisor = AdvisorSpec{.model = binding.model};
}

// ---------------------------------------------------------------------------
// FiloAdvisorHost
// ---------------------------------------------------------------------------

core::tools::ToolDefinition FiloAdvisorHost::tool_definition() {
    namespace names = core::tools::names;
    return {
        .name = std::string(names::kAdvisor),
        .title = std::string(names::kAdvisorTitle),
        .description =
            "Consult your advisor: a stronger model that reads this whole "
            "conversation (the user's requests, your messages, your tool calls and "
            "their results) and answers with guidance. It cannot run tools or see "
            "anything the conversation does not show. Call it before you commit to "
            "an approach on substantial or ambiguous work, when you are stuck or an "
            "approach failed twice, and before you declare a complex task done. Do "
            "not call it for routine steps. Ask a precise question and include what "
            "the conversation does not show: your hypothesis, the options you are "
            "weighing. Weigh the advice against the evidence; you stay responsible "
            "for the result. A consultation takes a while and reads the whole "
            "conversation, so make each one count.",
        .input_schema =
            R"({"type":"object","properties":{)"
            R"("question":{"type":"string","description":"What you need advice on: the decision, the options, what you tried and what you expect. Up to 8000 bytes."})"
            R"(},"required":["question"],"additionalProperties":false})",
        .annotations = {
            .read_only_hint = true,
            .idempotent_hint = false,
        },
        .agent_only = true,
    };
}

std::expected<AdvisorBinding, std::string> FiloAdvisorHost::take(
    const AdvisorTurn& turn, const AdvisorSelection& selection) const {
    if (auto reason = unavailable_on(turn, {}); !reason.empty()) return std::unexpected(reason);
    return AdvisorBinding{
        .host = AdvisorHost::Filo,
        // The provider is named even when it is the executor's: the advisor
        // stays where it was chosen if the conversation moves to another
        // provider.
        .provider = selection.provider.empty() ? std::string(turn.provider_name)
                                               : selection.provider,
        .model = selection.model,
    };
}

std::string FiloAdvisorHost::unavailable_on(const AdvisorTurn& turn,
                                            const AdvisorBinding&) const {
    if (turn.provider.capabilities().supports_tool_calls) return {};
    return std::format("{} cannot call tools, so it cannot consult an advisor.",
                       model_name(turn.model));
}

void FiloAdvisorHost::declare(ChatRequest& request, const AdvisorBinding&) const {
    // Declared once, whatever the model: see tool_definition().
    const bool declared = std::ranges::any_of(request.tools, [](const Tool& tool) {
        return tool.function.name == core::tools::names::kAdvisor;
    });
    if (!declared) request.tools.push_back(Tool{.function = tool_definition()});
}

} // namespace core::llm::advisor
