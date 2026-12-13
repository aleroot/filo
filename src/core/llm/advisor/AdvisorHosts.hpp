#pragma once

#include "AdvisorService.hpp"

#include "../../tools/Tool.hpp"

namespace core::llm::advisor {

/**
 * @brief The executor's provider, running the advisor inside the turn.
 *
 * Takes a selection on the executor's own provider whose capability
 * (IAdvisorSupport) accepts the pairing. The provider's adapter renders the
 * advisor into the request, so this host knows no vendor's rules.
 */
class ProviderAdvisorHost final : public IAdvisorHost {
public:
    [[nodiscard]] AdvisorHost kind() const noexcept override { return AdvisorHost::Provider; }
    [[nodiscard]] std::expected<AdvisorBinding, std::string> take(
        const AdvisorTurn& turn, const AdvisorSelection& selection) const override;
    [[nodiscard]] std::string unavailable_on(const AdvisorTurn& turn,
                                             const AdvisorBinding& binding) const override;
    void declare(ChatRequest& request, const AdvisorBinding& binding) const override;
};

/**
 * @brief Filo, running the advisor as a tool the executor calls.
 *
 * Takes any selection, on any provider, for an executor that can call tools.
 * The executor's `advisor` tool runs one consultation: the advisor model
 * reads a briefing of the conversation (AdvisorBriefing) and answers.
 */
class FiloAdvisorHost final : public IAdvisorHost {
public:
    /// The executor's side of the advisor. It names no model, so switching
    /// from one advisor Filo runs to another never changes the request's tool
    /// list (and never invalidates the executor's prompt cache).
    [[nodiscard]] static core::tools::ToolDefinition tool_definition();

    [[nodiscard]] AdvisorHost kind() const noexcept override { return AdvisorHost::Filo; }
    [[nodiscard]] std::expected<AdvisorBinding, std::string> take(
        const AdvisorTurn& turn, const AdvisorSelection& selection) const override;
    [[nodiscard]] std::string unavailable_on(const AdvisorTurn& turn,
                                             const AdvisorBinding& binding) const override;
    void declare(ChatRequest& request, const AdvisorBinding& binding) const override;
};

} // namespace core::llm::advisor
