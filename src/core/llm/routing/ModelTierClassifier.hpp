#pragma once

#include "AutoClassifier.hpp"

#include "../Models.hpp"

#include <atomic>
#include <chrono>
#include <memory>
#include <optional>
#include <string_view>

namespace core::llm {
class LLMProvider;
}

namespace core::llm::routing {

/// The request that asks a model for a turn's tier. @p previous_reply is the
/// assistant message the user answers: "ok, proceed" is only as big as the
/// plan it approves.
[[nodiscard]] ChatRequest tier_classification_request(std::string_view prompt,
                                                      std::string_view previous_reply);

/// The tier a classifier answered with, or nothing when the answer is not
/// exactly one tier name: a model that answered the user's message instead
/// must not route the turn.
[[nodiscard]] std::optional<Tier> parse_tier_answer(std::string_view answer) noexcept;

/// Asks @p provider for the tier of a turn. Empty when the request fails, the
/// answer is not a tier, no answer came within @p timeout, or @p stop was set.
/// Giving up never waits for the provider: an instance the caller made for
/// this call (@p owns_provider) is cancelled, a shared one is left to finish
/// on its own and its answer is dropped.
[[nodiscard]] std::optional<Tier> classify_tier_with_model(std::shared_ptr<LLMProvider> provider,
                                                           bool owns_provider,
                                                           ChatRequest request,
                                                           std::chrono::milliseconds timeout,
                                                           const std::atomic<bool>& stop);

} // namespace core::llm::routing
