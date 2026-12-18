#pragma once

#include "protocols/ApiProtocol.hpp"

#include <mutex>
#include <optional>
#include <string>
#include <string_view>

namespace core::llm {

/**
 * The response an endpoint is serving for one provider's stream, and what the
 * endpoint answered when it was asked to stop it.
 *
 * The stream records what the endpoint names; cancel() reads it from another
 * thread. Each request starts with a clean record: the response of an earlier
 * turn must not be named by this one's cancel.
 */
class ResponseInterrupts {
public:
    void begin_request();

    /// The endpoint's handle for the response it is serving.
    void observe_response(std::string_view response_id);

    /// The endpoint answered an interrupt. Its answer names the response it
    /// stopped: an answer about another response says nothing about this one.
    void observe_answer(std::string_view response_id, protocols::InterruptOutcome outcome);

    /// The response to ask the endpoint to stop. The endpoint is told once:
    /// nullopt when nothing is in flight or that response was already named.
    [[nodiscard]] std::optional<std::string> claim();

    [[nodiscard]] protocols::InterruptOutcome outcome() const;

private:
    mutable std::mutex mutex_;
    std::string in_flight_;
    std::string interrupted_;
    protocols::InterruptOutcome outcome_ = protocols::InterruptOutcome::None;
};

} // namespace core::llm
