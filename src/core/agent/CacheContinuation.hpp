#pragma once

/**
 * @file CacheContinuation.hpp
 * @brief What can continue a request the provider still holds in its cache.
 *
 * A summary or a keep-warm replay is cheapest as a continuation of the
 * conversation's last request: the provider reads the prefix back from its
 * cache. That works only while what followed the request can be appended to
 * it as it stands.
 */

#include "../llm/Models.hpp"

#include <optional>
#include <vector>

namespace core::agent {

/// The messages the history gained after a cached request of
/// @p request_size messages, when they are only its final answer, so a
/// further user message can continue that request. Empty otherwise: an
/// unanswered request, a pending tool call, or a request that no longer
/// leads up to the history.
[[nodiscard]] std::optional<std::vector<core::llm::Message>> final_answer_after(
    const std::vector<core::llm::Message>& history, std::size_t request_size);

/// What followed the first @p request_size messages when a further user
/// message can continue that request: it was answered, and every tool call
/// since has its result.
[[nodiscard]] std::optional<std::vector<core::llm::Message>> settled_messages_after(
    const std::vector<core::llm::Message>& history, std::size_t request_size);

} // namespace core::agent
