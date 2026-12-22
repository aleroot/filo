#pragma once

#include "LLMProvider.hpp"
#include "Models.hpp"

#include <chrono>
#include <cstddef>
#include <expected>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace core::llm {

/**
 * @brief The instance a request beside the conversation's own runs on.
 *
 * A provider instance carries one request's state (its cancel flag, the
 * response in flight, a WebSocket), so a side request (a review, an advisor
 * consultation, an evidence read) takes a parallel instance whenever the
 * provider can fork one. A provider that cannot fork serves its requests one
 * at a time anyway.
 */
[[nodiscard]] std::shared_ptr<LLMProvider> parallel_instance(std::shared_ptr<LLMProvider> provider);

/**
 * @brief The provider a side request runs on, by name.
 *
 * The session's own provider (@p session_provider_name, or an empty @p name)
 * gives a parallel instance of @p session_provider. Another provider gives a
 * parallel instance of the one the session opened, else a fresh instance from
 * the configuration, and only as a last resort the session's shared instance:
 * stopping a side request must not stop a request another conversation sent.
 */
[[nodiscard]] std::expected<std::shared_ptr<LLMProvider>, std::string> side_request_provider(
    std::string_view name,
    const std::shared_ptr<LLMProvider>& session_provider,
    std::string_view session_provider_name);

struct SideRequestOptions {
    /// Polled while the request runs; true stops it.
    std::function<bool()> cancelled = {};
    /// The longest the request may run.
    std::chrono::milliseconds timeout = std::chrono::minutes(5);
    /// The most text kept. Longer text is cut on a character boundary and
    /// the outcome says it overflowed.
    std::size_t max_output_bytes = 64 * 1024;
};

/// What a side request returned.
struct SideRequestOutcome {
    std::string output = {};
    /// What the provider said when it failed.
    std::string error = {};
    bool failed = false;
    /// The provider finished the response.
    bool terminal = false;
    bool overflowed = false;
    /// The model answered with tool calls, which a side request never offers.
    bool called_tools = false;
    /// Cancelled, or past the timeout.
    bool stopped = false;
    /// The provider returned. Only then are `usage` and `estimate_cost` read:
    /// a request abandoned past its grace period belongs to nobody any more.
    bool settled = true;
    TokenUsage usage = {};
    bool estimate_cost = false;
    /// The speed the response was served at, for its price.
    Speed speed = Speed::Standard;

    /// A complete answer: neither stopped nor failed, finished, in bounds,
    /// and without tool calls.
    [[nodiscard]] bool complete() const noexcept {
        return !stopped && !failed && terminal && !overflowed && !called_tools;
    }
};

/**
 * @brief Runs one request beside the conversation, to its end.
 *
 * The request runs on a thread of its own, so `cancelled` is honoured while
 * the provider still waits for its first byte, and a provider that ignores
 * cancel() is abandoned after a short grace period instead of holding the
 * caller.
 */
[[nodiscard]] SideRequestOutcome run_side_request(const std::shared_ptr<LLMProvider>& provider,
                                                  ChatRequest request,
                                                  const SideRequestOptions& options);

} // namespace core::llm
