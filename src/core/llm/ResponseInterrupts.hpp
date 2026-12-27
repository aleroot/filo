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
 * The stream records what the endpoint names; cancel() and
 * end_response_early() read it from another thread. Each request starts with a
 * clean record: the response of an earlier turn must not be named by this
 * one's.
 */
class ResponseInterrupts {
public:
    void begin_request();

    /// Whether the answer now streaming may be ended early for its caller.
    void set_can_end_early(bool can);

    /// The endpoint's handle for the response it is serving.
    void observe_response(std::string_view response_id);

    /// The endpoint answered an interrupt. Its answer names the response it
    /// stopped: an answer about another response says nothing about this one.
    void observe_answer(std::string_view response_id, protocols::InterruptOutcome outcome);

    /// The response to ask the endpoint to stop. The endpoint is told once:
    /// nullopt when nothing is in flight or that response was already named.
    [[nodiscard]] std::optional<std::string> claim();

    /// Asks for the response to end early. The wish outlives this call: a
    /// response the endpoint has not named yet is claimed once it does.
    void want_early_end();

    /// As claim(), for a response that is wanted to end early and can.
    [[nodiscard]] std::optional<std::string> claim_early_end();

    [[nodiscard]] protocols::InterruptOutcome outcome() const;

private:
    [[nodiscard]] std::optional<std::string> claim_unlocked();

    mutable std::mutex mutex_;
    std::string in_flight_;
    std::string interrupted_;
    bool can_end_early_ = false;
    bool early_end_wanted_ = false;
    protocols::InterruptOutcome outcome_ = protocols::InterruptOutcome::None;
};

} // namespace core::llm
