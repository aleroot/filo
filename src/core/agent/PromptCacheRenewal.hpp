#pragma once

/**
 * @file PromptCacheRenewal.hpp
 * @brief Renews a provider's prompt cache by sending its request once more.
 */

#include "../llm/LLMProvider.hpp"

#include <string>

namespace core::agent {

/// How a renewal went.
struct PromptCacheRefresh {
    bool refreshed = false;
    core::llm::TokenUsage usage = {};
    std::string error = {};
};

/// Sends @p request once more on @p worker and stops it at its first output:
/// the provider read the prompt, which renews its cache lifetime, and
/// generating the rest would only cost tokens. The request goes unthreaded,
/// so a replay cut at its first output never consumes the conversation's
/// server-side thread. @p worker should be a fork apart from the
/// conversation's provider, so a prompt sent meanwhile is not disturbed.
[[nodiscard]] PromptCacheRefresh replay_to_first_output(core::llm::LLMProvider& worker,
                                                        const core::llm::ChatRequest& request);

} // namespace core::agent
