#include "ModelChainHealth.hpp"

#include "../LLMProvider.hpp"

#include <format>
#include <string>

namespace core::llm::routing {

ProviderHealthRegistry& model_chain_health() {
    static ProviderHealthRegistry registry;
    return registry;
}

void observe_model_chain_provider(std::string_view name, const core::llm::LLMProvider& provider) {
    if (name.empty()) return;
    model_chain_health().observe_rate_limit(name, provider.get_last_rate_limit_info(),
                                            ProviderHealthRegistry::Clock::now());
}

std::string model_chain_cooldown(std::string_view provider) {
    const auto now = ProviderHealthRegistry::Clock::now();
    const auto snapshot = model_chain_health().snapshot(provider);
    if (snapshot.kind != CooldownKind::RateLimit || snapshot.available(now)) return {};
    return std::format("{} is {}; skipped until it resumes in {}.", provider, snapshot.reason,
                       format_wait_duration(snapshot.cooldown_remaining(now)));
}

core::config::CandidateCheck model_chain_cooldowns() {
    return [](const core::config::ModelCandidate& candidate) {
        return model_chain_cooldown(candidate.provider);
    };
}

} // namespace core::llm::routing
