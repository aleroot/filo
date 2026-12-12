#pragma once

#include "ProviderHealth.hpp"

#include "../../config/ModelChain.hpp"

#include <string>
#include <string_view>

namespace core::llm {
class LLMProvider;
}

namespace core::llm::routing {

/// What the subagent model chains (reviews, task workers, memory
/// maintenance) learned about their providers in this process: a provider
/// that reported a rate limit, an exhausted plan quota included, is passed
/// over until it resets, so every new review or task does not pay a failed
/// request to find out again.
[[nodiscard]] ProviderHealthRegistry& model_chain_health();

/// Records what @p provider, serving the configured provider @p name,
/// reported on its last response: a rate limit starts a cooldown until the
/// reset it named, a normal answer ends one.
void observe_model_chain_provider(std::string_view name, const core::llm::LLMProvider& provider);

/// Why @p provider is passed over now (a rate limit it reported, and when it
/// resumes), or empty when it is not.
[[nodiscard]] std::string model_chain_cooldown(std::string_view provider);

/// The check resolve_model_chain takes: a candidate whose provider is cooling
/// down is passed over, saying why and when it resumes.
[[nodiscard]] core::config::CandidateCheck model_chain_cooldowns();

} // namespace core::llm::routing
