#pragma once

#include "../Advisor.hpp"
#include "../LLMProvider.hpp"
#include "../Models.hpp"

#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::llm::advisor {

/// What a selection names: a model, and the provider it runs on when the
/// selection names one ("openai/gpt-6.2-sol"). An empty provider is the
/// executor's.
struct AdvisorSelection {
    std::string provider = {};
    std::string model = {};
};

/// Whether a provider with this name exists, configured or registered.
using ProviderExists = std::function<bool(std::string_view)>;

/// True for a provider the configuration names or the session registered.
[[nodiscard]] bool provider_exists(std::string_view name);

/**
 * @brief Splits "provider/model" from a selection.
 *
 * The text before the first '/' names a provider only when @p exists knows
 * it, so a model id that carries a slash of its own ("mlx-community/Qwen3")
 * stays a model on the executor's provider. Empty for an empty selection or
 * one that names a provider but no model.
 */
[[nodiscard]] std::optional<AdvisorSelection> split_selection(
    std::string_view selection,
    const ProviderExists& exists = provider_exists);

/// The turn an advisor would serve: the executor's provider and model.
struct AdvisorTurn {
    const LLMProvider& provider;
    /// The provider's configured name; empty when it has none.
    std::string_view provider_name = {};
    std::string_view model = {};
};

/**
 * @brief One link of the advisor chain: a way to run an advisor.
 *
 * A host either takes a selection, binding the advisor to itself, or passes
 * with the reason it cannot run it, and the chain asks the next host. A
 * binding remembers which host took it, so every later question about the
 * binding goes back to that host: whether it still runs on the model a turn
 * runs on, and how a request declares it.
 */
class IAdvisorHost {
public:
    virtual ~IAdvisorHost() = default;

    /// Which host this is; the kind every binding it takes carries.
    [[nodiscard]] virtual AdvisorHost kind() const noexcept = 0;

    /// The binding when this host runs @p selection for @p turn; otherwise
    /// why it passes.
    [[nodiscard]] virtual std::expected<AdvisorBinding, std::string> take(
        const AdvisorTurn& turn, const AdvisorSelection& selection) const = 0;

    /// Why @p binding, which this host took, does not run on @p turn; empty
    /// when it does. A conversation keeps its advisor across turns, and the
    /// model a turn runs on can change under it.
    [[nodiscard]] virtual std::string unavailable_on(const AdvisorTurn& turn,
                                                     const AdvisorBinding& binding) const = 0;

    /// Puts @p binding on @p request, in the shape this host runs it.
    virtual void declare(ChatRequest& request, const AdvisorBinding& binding) const = 0;
};

/**
 * @brief The hosts that may run an advisor, asked in order.
 *
 * The standard chain asks the executor's provider first: an advisor it runs
 * itself shares the turn and its prompt cache, and costs no extra prompt.
 * Filo comes next and runs any other advisor on any provider. A host added
 * later (a local model server with an advisor of its own, say) is one more
 * link; nothing that uses the chain changes.
 */
class AdvisorHostChain {
public:
    explicit AdvisorHostChain(std::vector<std::shared_ptr<const IAdvisorHost>> hosts);

    /// The executor's provider, then Filo.
    [[nodiscard]] static const AdvisorHostChain& standard();

    /// The first host that takes @p selection; the refusal says why none did.
    [[nodiscard]] AdvisorPlan resolve(const AdvisorTurn& turn,
                                      std::string_view selection,
                                      const ProviderExists& exists = provider_exists) const;

    /// Why @p binding does not run on @p turn; empty when it does.
    [[nodiscard]] std::string unavailable_on(const AdvisorTurn& turn,
                                             const AdvisorBinding& binding) const;

    /// Puts @p binding, when there is one, on @p request.
    void declare(ChatRequest& request, const std::optional<AdvisorBinding>& binding) const;

private:
    [[nodiscard]] const IAdvisorHost* host_of(AdvisorHost kind) const noexcept;

    std::vector<std::shared_ptr<const IAdvisorHost>> hosts_;
};

} // namespace core::llm::advisor
