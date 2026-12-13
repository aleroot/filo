#include "AdvisorService.hpp"

#include "AdvisorHosts.hpp"

#include "../../config/ConfigManager.hpp"
#include "../../utils/StringUtils.hpp"
#include "../ProviderManager.hpp"

#include <format>

namespace core::llm::advisor {

bool provider_exists(std::string_view name) {
    if (name.empty()) return false;
    const std::string key(name);
    if (ProviderManager::get_instance().has_provider(key)) return true;
    return core::config::ConfigManager::get_instance().get_config().providers.contains(key);
}

std::optional<AdvisorSelection> split_selection(std::string_view selection,
                                                const ProviderExists& exists) {
    if (selection.empty()) return std::nullopt;
    if (const auto slash = selection.find('/'); slash != std::string_view::npos) {
        const auto provider = selection.substr(0, slash);
        if (exists && exists(provider)) {
            const auto model = selection.substr(slash + 1);
            if (model.empty()) return std::nullopt;
            return AdvisorSelection{.provider = std::string(provider),
                                    .model = std::string(model)};
        }
    }
    return AdvisorSelection{.model = std::string(selection)};
}

AdvisorHostChain::AdvisorHostChain(std::vector<std::shared_ptr<const IAdvisorHost>> hosts)
    : hosts_(std::move(hosts)) {}

const AdvisorHostChain& AdvisorHostChain::standard() {
    static const AdvisorHostChain chain({
        std::make_shared<ProviderAdvisorHost>(),
        std::make_shared<FiloAdvisorHost>(),
    });
    return chain;
}

AdvisorPlan AdvisorHostChain::resolve(const AdvisorTurn& turn,
                                      std::string_view selection,
                                      const ProviderExists& exists) const {
    AdvisorPlan plan;
    if (selection.empty()) return plan;
    const auto chosen = split_selection(selection, exists);
    if (!chosen) {
        plan.refusal = std::format("'{}' names no advisor model.", selection);
        return plan;
    }
    for (const auto& host : hosts_) {
        auto taken = host->take(turn, *chosen);
        if (taken) {
            plan.binding = std::move(*taken);
            plan.refusal.clear();
            return plan;
        }
        core::utils::str::append_separated(plan.refusal, taken.error(), " ");
    }
    return plan;
}

std::string AdvisorHostChain::unavailable_on(const AdvisorTurn& turn,
                                             const AdvisorBinding& binding) const {
    const auto* host = host_of(binding.host);
    if (!host) return std::format("Nothing here can run {} any more.", binding.label());
    return host->unavailable_on(turn, binding);
}

void AdvisorHostChain::declare(ChatRequest& request,
                               const std::optional<AdvisorBinding>& binding) const {
    if (!binding) return;
    if (const auto* host = host_of(binding->host)) host->declare(request, *binding);
}

const IAdvisorHost* AdvisorHostChain::host_of(AdvisorHost kind) const noexcept {
    for (const auto& host : hosts_) {
        if (host->kind() == kind) return host.get();
    }
    return nullptr;
}

} // namespace core::llm::advisor
