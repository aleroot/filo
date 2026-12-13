#pragma once

#include "AdvisorService.hpp"

#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace core::llm::advisor {

/**
 * @brief The advisor one conversation runs, from turn to turn.
 *
 * Each turn asks the host chain who runs the advisor the session wants, and
 * keeps the conversation's declaration stable where the executor's wire needs
 * it: the advisor is declared in the request's tools, and a provider that
 * binds its reasoning to the request prefix loses that reasoning when the
 * tools change, so a change waits for the provider's word that it can absorb
 * one. A change between two advisors Filo runs edits nothing and always goes
 * through.
 *
 * Thread-safe: turns, a provider's refusal and a cleared history may arrive
 * from different threads.
 */
class ConversationAdvisor {
public:
    explicit ConversationAdvisor(const AdvisorHostChain& chain = AdvisorHostChain::standard())
        : chain_(chain) {}

    /// The advisor @p turn runs, given what the session asks for
    /// (@p selection, empty for none) and the conversation so far.
    [[nodiscard]] AdvisorPlan plan_turn(const AdvisorTurn& turn,
                                        std::string_view selection,
                                        std::span<const Message> conversation);

    /// Puts the turn's advisor on @p request.
    void declare(ChatRequest& request, const std::optional<AdvisorBinding>& binding) const {
        chain_.declare(request, binding);
    }

    /// The provider refused to run the conversation's advisor. The
    /// conversation goes on without one and does not ask again until it is
    /// reset. Filo does not run it in the provider's place: the refusal may be
    /// the account's own decision.
    void provider_refused();

    /// A new conversation (cleared or compacted): its tools may change again,
    /// and a refused advisor may be asked for once more.
    void reset();

    /// The advisor the conversation declares, once one has been declared.
    [[nodiscard]] std::optional<AdvisorBinding> in_use() const;

    /// True the first time @p refusal is to be told, false for a repeat, so
    /// a refusal that holds turn after turn is reported once.
    [[nodiscard]] bool first_report_of(std::string_view refusal);

private:
    const AdvisorHostChain& chain_;
    mutable std::mutex mutex_;
    std::optional<AdvisorBinding> declared_;
    bool refused_ = false;
    std::string reported_;
};

} // namespace core::llm::advisor
