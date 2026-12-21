#include "ModelChainHealth.hpp"


#include <format>
#include <string>

namespace core::llm::routing {

ProviderHealthRegistry& model_chain_health() {
    static ProviderHealthRegistry registry;
    return registry;
}

void observe_model_chain_provider(std::string_view name,
                                  const std::optional<core::llm::protocols::RateLimitInfo>& heard) {
    if (name.empty() || !heard) return;
    model_chain_health().observe_rate_limit(name, *heard, ProviderHealthRegistry::Clock::now());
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

std::string model_chain_run_limit(std::string_view provider,
                                  const std::optional<core::llm::protocols::RateLimitInfo>& heard) {
    if (!heard || !rate_limit_cooldown_deadline(*heard, ProviderHealthRegistry::Clock::now())) return {};
    if (auto cooldown = model_chain_cooldown(provider); !cooldown.empty()) return cooldown;
    return std::format("{} is rate limited.", provider);
}

std::string model_chain_skip_reason(const core::config::ModelCandidate& candidate) {
    if (!candidate.usable()) return candidate.problem;
    if (candidate.conversation) return {};
    return model_chain_cooldown(candidate.provider);
}

} // namespace core::llm::routing
