#pragma once

#include "Models.hpp"
#include "ResponseInterrupts.hpp"
#include "protocols/ApiProtocol.hpp"
#include "transport/StreamResilience.hpp"
#include "../auth/ICredentialSource.hpp"

#include <cpr/cpr.h>

#include <atomic>
#include <cstdint>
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
};

/// Shapes @p request for the wire with a fresh session of @p protocol, signed
/// with what @p credentials hold now. Requests the protocol needs on the way
/// (media uploads, context) go through @p requester.
[[nodiscard]] WireRequest prepare_wire_request(
    ChatRequest request,
    std::string_view base_url,
    const std::shared_ptr<core::auth::ICredentialSource>& credentials,
    const protocols::ApiProtocolBase& protocol,
    const std::atomic_bool& cancelled,
    const protocols::ProtocolRequester& requester);

/// The chunk that asks the user to sign in again.
[[nodiscard]] StreamChunk reauthentication_chunk(
    const core::auth::ReauthenticationRequired& error, bool retry_safe);

/// The provider state one exchange works with. Everything referenced
/// outlives the exchange.
struct StreamExchangeContext {
    const std::string& base_url;
    const std::shared_ptr<core::auth::ICredentialSource>& credentials;
    /// A default (empty) policy defers to the protocol's own.
    transport::HttpStreamResiliencePolicy configured;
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
 * Sends one prepared request and streams its answer to a callback.
 *
 * The request goes over the provider's WebSocket lane when the protocol
 * speaks it, and over HTTPS otherwise or once that lane fails. Both follow
 * the provider's retry policy; a retry retracts the provisional output with
 * an attempt reset. Every outcome ends in a final or an error chunk, and
 * run() never throws.
 */
class HttpStreamExchange {
public:
    using Callback = std::function<void(const StreamChunk&)>;

    HttpStreamExchange(StreamExchangeContext context, WireRequest wire, Callback callback);
    ~HttpStreamExchange();

    HttpStreamExchange(const HttpStreamExchange&) = delete;
    HttpStreamExchange& operator=(const HttpStreamExchange&) = delete;

    void run();

private:
    struct WebSocketTarget;
    struct WebSocketAttempt;
    struct HttpAttempt;
    enum class WebSocketStep { Finished, NextFrame, Reconnect, UseHttp };
    enum class HttpStep { Again, Stop };

    // WebSocket lane.
    /// True when the request finished on the lane; false to go over HTTPS.
    [[nodiscard]] bool stream_over_websocket();
    [[nodiscard]] std::optional<WebSocketTarget> websocket_target();
    [[nodiscard]] WebSocketAttempt attempt_websocket(
        const WebSocketTarget& target, const protocols::WebSocketRequestFrame& frame);
    [[nodiscard]] WebSocketStep settle_websocket_attempt(
        WebSocketAttempt& attempt, const WebSocketTarget& target,
        protocols::WebSocketRequestFrame& frame, transport::RetryController& retries,
        bool& reconnected_stale_socket);
    /// Forgets this request's continuation state. It deliberately leaves the
    /// transport alone: stream_text() already drops a connection that failed,
    /// while it still owns it, and a reset() issued after it has returned
    /// could abort another caller's stream that has since taken over.
    void abandon_websocket();

    // HTTPS.
    void stream_over_http();
    [[nodiscard]] HttpAttempt attempt_http(bool encode_body);
    void forward_http_event(std::string_view event, HttpAttempt& attempt);
    [[nodiscard]] HttpStep settle_http_attempt(
        HttpAttempt& attempt, transport::RetryController& retries,
        bool& encode_body, int& protocol_rebuilds);
    [[nodiscard]] std::optional<HttpStep> resend_rejected_request(
        const HttpAttempt& attempt, const protocols::HttpResponse& response,
        bool& encode_body, int& protocol_rebuilds);
    [[nodiscard]] std::optional<HttpStep> settle_stream_failure(
        const HttpAttempt& attempt, transport::RetryController& retries);
    [[nodiscard]] std::optional<HttpStep> recover_authentication(
        const HttpAttempt& attempt, std::string_view response_body);
    void report_http_outcome(const HttpAttempt& attempt,
                             const protocols::HttpResponse& response, bool transport_failed);
    /// Waits out @p retry and readies the next attempt; Stop when cancelled.
    [[nodiscard]] HttpStep prepare_retry(const transport::RetrySchedule& retry);
    /// Serializes the request again after the protocol changed it.
    [[nodiscard]] HttpStep resend_rebuilt_request();

    // Shared.
    void read_auth();
    void prepare_http_headers();
    void emit_retry_reset(const transport::RetrySchedule& retry, std::string_view reason);
    void enrich_rate_limit(const cpr::Header& request_headers,
                           const protocols::HttpResponse& response);
    /// Carries the turn's routing token, and settles a turn the endpoint left
    /// open that this caller does not continue.
    void observe_turn(protocols::ParseResult& parsed);
    [[nodiscard]] bool cancelled() const noexcept;

    StreamExchangeContext context_;
    std::unique_ptr<protocols::ApiProtocolBase> protocol_;
    std::string payload_;
    std::string delimiter_;
    std::string url_;
    cpr::Header headers_;
    ChatRequest request_;
    core::auth::AuthInfo auth_;
    Callback callback_;
    transport::StreamTimeoutPolicy timeouts_;
    transport::RetryPolicy retries_;
    bool attempted_auth_recovery_ = false;
};

} // namespace core::llm
