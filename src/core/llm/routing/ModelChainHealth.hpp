#pragma once

#include "ProviderHealth.hpp"

#include "../../config/ModelChain.hpp"

#include <optional>
#include <string>
#include <string_view>

namespace core::llm::routing {

/// What the subagent model chains (reviews, task workers, memory
/// maintenance) learned about their providers in this process: a provider
/// that reported a rate limit, an exhausted plan quota included, is passed
/// over until it resets, so every new review or task does not pay a failed
/// request to find out again.
[[nodiscard]] ProviderHealthRegistry& model_chain_health();

/// Records what the configured provider @p name reported on a run's own
/// requests (Agent::last_turn_rate_limit): a rate limit or an exhausted
/// quota starts a cooldown until the reset it named, a normal answer ends
/// one. A run that heard nothing (nullopt) changes nothing, so neither an
/// older report nor a quota read is taken for its outcome.
void observe_model_chain_provider(std::string_view name,
                                  const std::optional<core::llm::protocols::RateLimitInfo>& heard);

/// Why @p provider is passed over now (a rate limit it reported, and when it
/// resumes), or empty when it is not.
[[nodiscard]] std::string model_chain_cooldown(std::string_view provider);

/// The check resolve_model_chain takes: a candidate whose provider is cooling
/// down is passed over, saying why and when it resumes.
[[nodiscard]] core::config::CandidateCheck model_chain_cooldowns();

/// Why a run on the configured provider @p provider stopped at a limit,
/// from what the run itself heard (@p heard, as observed): its cooldown, or
/// empty when its own report names no limit. Another run's report on the
/// same provider does not decide it.
[[nodiscard]] std::string model_chain_run_limit(
    std::string_view provider, const std::optional<core::llm::protocols::RateLimitInfo>& heard);

/// Why @p candidate cannot take over now, asked again each time a chain
/// moves on: its own problem, or a cooldown its provider entered after the
/// chain was resolved. A model that just ran out of quota takes the other
/// models on its provider with it, since a plan's quota is the provider's.
/// The conversation's own model is never passed over. Empty when it can.
[[nodiscard]] std::string model_chain_skip_reason(const core::config::ModelCandidate& candidate);

} // namespace core::llm::routing
