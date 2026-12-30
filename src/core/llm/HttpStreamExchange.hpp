#pragma once

#include "HttpEndpoint.hpp"
#include "Models.hpp"
#include "ResponseInterrupts.hpp"
#include "protocols/ApiProtocol.hpp"
#include "../auth/ICredentialSource.hpp"

#include <cpr/cprtypes.h>

#include <atomic>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace core::auth {
class ReauthenticationRequired;
}

namespace core::llm {

namespace transport {
class ProviderEgress;
class WebSocketLane;
}

/// A request ready for the wire, with the protocol session that shaped it.
struct WireRequest {
    std::unique_ptr<protocols::ApiProtocolBase> protocol;
    /// Empty when the protocol speaks WebSocket: that lane serializes its own
    /// frame, and HTTPS serializes only if it is needed.
    std::string payload;
    std::string delimiter;
    std::string url;
    cpr::Header headers;
    ChatRequest request;
    core::auth::AuthInfo auth;
    /// Why a request that asked for fast mode is sent at standard speed
    /// (settle_speed); empty when it goes as asked.
    std::string speed_note;
    std::string speed_cause;
};

/// Why a fast request is sent at standard speed: the note for the user, and
/// its cause without the parts that change between requests.
struct SpeedDowngrade {
    std::string note;
    std::string cause;
    [[nodiscard]] bool empty() const noexcept { return note.empty(); }
};

/// Gives @p request a speed: its own, else the protocol's default, and
/// standard where the model cannot run fast at @p base_url or the provider
/// refused it lately (FastModeGate). Returns why a fast request was
/// downgraded, empty when it was not.
[[nodiscard]] SpeedDowngrade settle_speed(ChatRequest& request,
                                          const protocols::ApiProtocolBase& protocol,
                                          std::string_view base_url);

/// Shapes @p request for @p endpoint's wire with a fresh session of
/// @p protocol, signed with what its credentials hold now. Requests the
/// protocol needs on the way (media uploads, context) go through
/// @p requester.
[[nodiscard]] WireRequest prepare_wire_request(
    ChatRequest request,
    const HttpEndpoint& endpoint,
    const protocols::ApiProtocolBase& protocol,
    const std::atomic_bool& cancelled,
    const protocols::ProtocolRequester& requester);

/// The chunk that asks the user to sign in again.
[[nodiscard]] StreamChunk reauthentication_chunk(
    const core::auth::ReauthenticationRequired& error, bool retry_safe);

/// Sends the frame that asks the endpoint to stop the response it is serving.
void send_interrupt(const protocols::ApiProtocolBase& protocol, transport::WebSocketLane& websocket,
                    std::string_view response_id);

/// What a stream exchange borrows from its provider for the length of the
/// call.
struct StreamExchangeContext {
    const HttpEndpoint& endpoint;
    transport::WebSocketLane& websocket;
    transport::ProviderEgress& egress;
    ResponseInterrupts& interrupts;
    const std::atomic_bool& cancelled;
    std::function<void(const TokenUsage&)> report_usage;
    std::function<void(const protocols::RateLimitInfo&)> report_rate_limit;
    /// Whether the caller continues a turn the endpoint left open
    /// (ChatRequest::continue_open_turns).
    bool continue_open_turns = false;
};

/**
 * Sends @p wire and streams its answer to @p callback.
 *
 * The request goes over the provider's WebSocket lane when the protocol
 * speaks it, and over HTTPS otherwise or once that lane fails. Both follow
 * the endpoint's retry policy; a retry retracts the provisional output with
 * an attempt reset. Every outcome ends in a final or an error chunk, and the
 * call never throws.
 */
void stream_exchange(const StreamExchangeContext& context, WireRequest wire,
                     std::function<void(const StreamChunk&)> callback);

} // namespace core::llm
