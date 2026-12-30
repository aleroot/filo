#include "HttpStreamExchange.hpp"

#include "protocols/ProviderLimits.hpp"
#include "transport/CurlWebSocketTransport.hpp"
#include "transport/EventStreamFramer.hpp"
#include "transport/HttpHeaderUtils.hpp"
#include "transport/ProviderEgress.hpp"
#include "transport/StreamResilience.hpp"
#include "transport/WebSocketLane.hpp"
#include "../auth/OAuthErrors.hpp"
#include "../logging/Logger.hpp"
#include "../net/NetworkTraffic.hpp"
#include "../utils/HtmlText.hpp"
#include "../utils/StringUtils.hpp"
#include "../utils/UriUtils.hpp"

#include <cpr/cpr.h>
#include <curl/curl.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <expected>
#include <format>
#include <utility>

namespace core::llm {

namespace {

using Callback = std::function<void(const StreamChunk&)>;

// CPR does not populate Response::text when a streaming write callback is
// installed. Preserve a bounded prefix so non-2xx JSON error bodies remain
// available to protocol-specific error formatters without buffering a
// successful streaming response in full.
constexpr std::size_t kMaxResponseBodyCaptureBytes = 64 * 1024;

// Protocol rebuilds after a rejected request shape; each one moves the
// protocol closer to its plain request, and this bounds them anyway.
constexpr int kMaxProtocolRebuilds = 4;

[[nodiscard]] TokenUsage token_usage_from(const protocols::ParseResult& result) noexcept {
    return TokenUsage{
        .prompt_tokens = result.prompt_tokens,
        .completion_tokens = result.completion_tokens,
        .total_tokens = result.prompt_tokens + result.completion_tokens,
        .cached_prompt_tokens = result.cached_prompt_tokens,
        .cache_creation_prompt_tokens = result.cache_creation_prompt_tokens,
        .reasoning_tokens = result.reasoning_tokens,
    };
}

// A refusal from something in front of the API (a proxy, a gateway, a
// captive portal) is an HTML page: its styles and scripts would fill the
// transcript, so the formatter reads only the page's text.
[[nodiscard]] std::string error_message(const protocols::ApiProtocolBase& protocol,
                                        const protocols::HttpResponse& response) {
    const auto content_type = response.headers.find("Content-Type");
    if (!core::utils::html::is_html_document(
            content_type == response.headers.end() ? std::string_view{} : content_type->second,
            response.body)) {
        return protocol.format_error_message(response);
    }
    const std::string text = core::utils::html::to_text(std::string(response.body));
    return protocol.format_error_message({response.status_code, text, response.headers});
}

// A turn the provider left open can only be continued by a caller that
// asked for it (an agent's step loop). Any other caller keeps what it
// always got: a finished answer stays finished, and a partial one ends in
// the error the protocol names for it.
void settle_open_turn(protocols::ParseResult& result, bool continue_open_turns) {
    if (continue_open_turns || result.open_turn == OpenTurn::None) return;
    result.open_turn = OpenTurn::None;
    result.open_turn_guidance.clear();
    result.open_turn_guidance_item.reset();
    if (!result.open_turn_error.empty()) {
        result.chunks.push_back(StreamChunk::make_error(std::move(result.open_turn_error)));
    }
}

/// The final chunk of an event that closed the response without one.
[[nodiscard]] StreamChunk final_chunk_of(const protocols::ParseResult& result) {
    auto chunk = StreamChunk::make_final(
        result.stop_reason, result.incomplete_tool_call, result.open_turn,
        result.open_turn_guidance, result.open_turn_guidance_item);
    chunk.server_tool_pending = result.server_tool_pending;
    return chunk;
}

// ---------------------------------------------------------------------------
// Records
// ---------------------------------------------------------------------------

/// Where and how a request reaches the endpoint's WebSocket.
struct WebSocketTarget {
    std::string url;
    protocols::WebSocketRequestFrame frame;
    cpr::Header headers;
    std::string connection_key;
};

/// What one request has spent on the WebSocket lane.
struct WebSocketRetryState {
    transport::RetryController retries;
    // A socket kept open between requests may have been closed by the
    // server meanwhile. codex-rs checks is_closed() and opens a new one
    // before sending (client.rs websocket_connection); a close that only
    // surfaces on use gets the same single fresh connection here, without
    // spending a retry.
    bool reconnected_stale_socket = false;
    // An incremental request names the response it continues. When the
    // endpoint no longer knows that response, the request is sent once more
    // with its full input, also without spending a retry.
    bool resent_full_input = false;
};

// A continuation is a new user turn after a plain text prefix. Never
// insert it across a tool boundary, including calls still inside the parser.
struct AnswerProgress {
    using Output = transport::StreamOutputState;
    Output output = Output::None;
    bool text = false;
    bool blocked = false;

    void observe(const protocols::ParseResult& event) {
        blocked |= event.blocks_text_resume || !event.stop_reason.empty()
            || event.incomplete_tool_call || event.server_tool_pending;
    }

    void observe(const StreamChunk& chunk) {
        text |= !chunk.content.empty() && !chunk.is_error;
        blocked |= !chunk.tools.empty() || chunk.advisor_event.has_value();
        // Thinking is retractable on an HTTP retry. Answer text and tools
        // are visible until a protocol explicitly permits a full reset.
        if (!chunk.content.empty() || !chunk.tools.empty()) output = Output::Visible;
        else if (!chunk.reasoning_content.empty() && output == Output::None) output = Output::ThinkingOnly;
    }

    [[nodiscard]] bool emitted() const noexcept { return output != Output::None; }
    [[nodiscard]] bool resumable() const noexcept { return text && !blocked; }
};

/// What one WebSocket attempt saw. The transport's message callback writes
/// it while the attempt runs, so it stays where it was made.
struct WebSocketAttempt {
    WebSocketAttempt() = default;
    WebSocketAttempt(const WebSocketAttempt&) = delete("the transport's callback holds it");
    WebSocketAttempt& operator=(const WebSocketAttempt&) = delete("the transport's callback holds it");

    transport::WebSocketStreamResult result;
    /// Held until stream_text() has returned and the response is committed.
    std::optional<StreamChunk> terminal_chunk;
    AnswerProgress answer;
    bool output_emitted = false;
    bool stream_error = false;
    bool retryable = false;
    transport::AttemptTiming timing;
    int32_t retry_after = 0;
    std::string error_message;
    /// The rate limit or exhausted quota the failed stream named, if any.
    std::optional<protocols::RateLimitInfo> stream_limit;
};

/// The limit a failed stream named, from the protocol's own report or the
/// error's class; nullopt when it failed for another reason.
[[nodiscard]] std::optional<protocols::RateLimitInfo> named_limit(const protocols::ParseResult& parsed) {
    if (!parsed.rate_limit.is_rate_limited && !protocols::names_rate_limit(parsed.stream_error_type)) {
        return std::nullopt;
    }
    return parsed.rate_limit;
}

/// Whether @p attempt failed because the endpoint refused the response
/// @p frame continued ("Invalid `previous_response_id`",
/// previous_response_not_found) before producing anything.
[[nodiscard]] bool lost_continuation(const WebSocketAttempt& attempt,
                                     const protocols::WebSocketRequestFrame& frame) {
    return attempt.stream_error && !attempt.output_emitted
        && frame.payload.find(R"("previous_response_id")") != std::string::npos
        && (attempt.error_message.find("previous_response_id") != std::string::npos
            || attempt.error_message.find("previous_response_not_found") != std::string::npos
            || attempt.error_message.find("Previous response") != std::string::npos);
}

/// Whether the request failed before a connection existed: the host did not
/// resolve or refused the connection.
[[nodiscard]] bool connection_never_established(cpr::ErrorCode code) noexcept {
    return code == cpr::ErrorCode::COULDNT_RESOLVE_HOST
        || code == cpr::ErrorCode::COULDNT_RESOLVE_PROXY
        || code == cpr::ErrorCode::COULDNT_CONNECT;
}

std::string_view connection_failure_label(cpr::ErrorCode code) {
    switch (code) {
        case cpr::ErrorCode::COULDNT_RESOLVE_HOST: return "DNS lookup failed";
        case cpr::ErrorCode::COULDNT_RESOLVE_PROXY: return "Proxy DNS lookup failed";
        case cpr::ErrorCode::COULDNT_CONNECT: return "Connection failed";
        case cpr::ErrorCode::OPERATION_TIMEDOUT: return "Connection timed out";
        case cpr::ErrorCode::SSL_CONNECT_ERROR: return "TLS handshake failed";
        case cpr::ErrorCode::PEER_FAILED_VERIFICATION: return "TLS verification failed";
        default: return "Connection interrupted";
    }
}

/// What one request has spent over HTTPS.
struct HttpRetryState {
    transport::RetryController retries;
    transport::UnreachableRetry unreachable;
    /// Cleared once the server rejects an encoded body, so it is resent plain.
    bool encode_body = true;
    bool fresh_connection = false;
    int protocol_rebuilds = 0;
};

/// What one HTTPS attempt saw. The session's callbacks write it while the
/// attempt runs, so it stays where it was made.
struct HttpAttempt {
    HttpAttempt(transport::StreamTimeoutPolicy timeouts, std::string delimiter)
        : watchdog(timeouts), framer(std::move(delimiter)) {}
    HttpAttempt(const HttpAttempt&) = delete("the session's callbacks hold it");
    HttpAttempt& operator=(const HttpAttempt&) = delete("the session's callbacks hold it");

    cpr::Response response;
    std::optional<bool> reused;
    std::string body_capture;
    /// The status line seen while streaming; events of an error body are not
    /// parsed.
    int streamed_status = 0;
    std::optional<protocols::EncodedRequestBody> encoded_body;
    transport::StreamWatchdog watchdog;
    transport::EventStreamFramer framer;

    bool done_signalled = false;
    bool stream_started = false;
    bool stream_error_seen = false;
    bool stream_error_retryable = false;
    int32_t stream_retry_after = 0;
    std::string stream_error_type;
    std::string stream_error_message;
    /// The rate limit or exhausted quota the failed stream named, if any.
    std::optional<protocols::RateLimitInfo> stream_limit;
    AnswerProgress answer;
    /// The reason the provider closed the attempt with, empty while the
    /// attempt is still running.
    std::string finish_reason;

    [[nodiscard]] std::string_view body() const noexcept {
        return response.text.empty() ? std::string_view(body_capture)
                                     : std::string_view(response.text);
    }
    [[nodiscard]] bool timed_out() const noexcept {
        return watchdog.timeout_kind() != transport::StreamTimeoutKind::None;
    }
    /// An error status is the provider's answer even when its body stalled or
    /// was cut: hiding it would skip the sign-in and rate-limit handling.
    [[nodiscard]] bool transport_failed() const noexcept {
        return (timed_out() || response.error.code != cpr::ErrorCode::OK) && !done_signalled
            && response.status_code < 400;
    }
};

// ---------------------------------------------------------------------------
// Describe a failed attempt from local facts only. CPR maps curl errors to
// its own enum, so use its symbolic name and identify the code domain.
transport::FailureInfo failure_info(const HttpAttempt& attempt) {
    const auto& r = attempt.response;
    const auto timeout = transport::timeout_log_label(attempt.watchdog.timeout_kind());
    transport::FailureInfo info{
        .transport = "http",
        .cause = !timeout.empty() ? std::string(timeout)
            : attempt.stream_error_seen ? "provider_error"
            : r.error ? std::to_string(r.error.code)
            : r.status_code != 200 ? "http_status" : "incomplete_stream",
        .status = r.status_code,
        .code = static_cast<long>(r.error.code),
        .code_domain = "cpr",
        .reused = attempt.reused,
        .output = attempt.answer.emitted(),
    };
    attempt.watchdog.timing().measure(info);
    return info;
}

transport::FailureInfo failure_info(const WebSocketAttempt& attempt) {
    const auto& r = attempt.result;
    transport::FailureInfo info{
        .transport = "websocket",
        .cause = attempt.stream_error ? "provider_error"
            : r.pong_timeout ? "pong_timeout" : r.idle_timeout ? "idle_timeout"
            : r.http_status >= 400 ? "handshake_rejected"
            : !r.request_sent ? "connect_failed" : "stream_interrupted",
        .status = r.http_status,
        .code = r.native_code,
#if defined(FILO_WEBSOCKET_NATIVE_APPLE)
        .code_domain = "foundation",
#else
        .code_domain = "curl",
#endif
        .reused = r.connection_reused,
        .output = attempt.output_emitted,
    };
    attempt.timing.measure(info);
    return info;
}

StreamChunk diagnosed(StreamChunk chunk, transport::FailureInfo info, std::string_view action) {
    info.action = chunk.transport_cut ? "return_prefix" : action;
    chunk.failure_info = std::make_shared<const transport::FailureInfo>(std::move(info));
    return chunk;
}

// Exchange
// ---------------------------------------------------------------------------

class Exchange {
public:
    Exchange(const StreamExchangeContext& context, WireRequest wire, Callback callback);
    Exchange(const Exchange&) = delete("borrows the provider's state for one call");
    Exchange& operator=(const Exchange&) = delete("borrows the provider's state for one call");

    void run();

private:
    enum class WebSocketStep { Finished, NextFrame, Reconnect, UseHttp };
    enum class HttpStep { Again, Stop };

    // WebSocket lane.
    /// True when the request finished on the lane; false to go over HTTPS.
    [[nodiscard]] bool stream_over_websocket();
    [[nodiscard]] std::optional<WebSocketTarget> websocket_target();
    void send_websocket(WebSocketAttempt& attempt, const WebSocketTarget& target,
                        const protocols::WebSocketRequestFrame& frame);
    [[nodiscard]] WebSocketStep settle_websocket_attempt(
        WebSocketAttempt& attempt, const WebSocketTarget& target,
        protocols::WebSocketRequestFrame& frame, WebSocketRetryState& state);
    [[nodiscard]] std::optional<WebSocketStep> finish_websocket_response(
        const WebSocketAttempt& attempt, const WebSocketTarget& target,
        protocols::WebSocketRequestFrame& frame);
    [[nodiscard]] std::optional<WebSocketStep> reconnect_websocket(
        const WebSocketAttempt& attempt, WebSocketRetryState& state);
    [[nodiscard]] WebSocketStep fail_or_retry_websocket(
        const WebSocketAttempt& attempt, const protocols::WebSocketRequestFrame& frame,
        WebSocketRetryState& state);
    [[nodiscard]] WebSocketStep fall_back_to_http(int32_t retry_after);
    /// Forgets this request's continuation state. It deliberately leaves the
    /// transport alone: stream_text() already drops a connection that failed,
    /// while it still owns it, and a reset() issued after it has returned
    /// could abort another caller's stream that has since taken over.
    void abandon_websocket();

    // HTTPS.
    void stream_over_http();
    /// Sends one attempt; the error is the network policy's refusal.
    [[nodiscard]] std::expected<void, std::string> send_http(HttpAttempt& attempt, const HttpRetryState& state);
    void forward_http_event(std::string_view event, HttpAttempt& attempt);
    void forward_http_result(protocols::ParseResult result, HttpAttempt& attempt);
    [[nodiscard]] HttpStep settle_http_attempt(HttpAttempt& attempt, HttpRetryState& state);
    [[nodiscard]] std::optional<HttpStep> resend_rejected_request(
        const HttpAttempt& attempt, const protocols::HttpResponse& response, HttpRetryState& state);
    [[nodiscard]] std::optional<HttpStep> settle_stream_failure(
        const HttpAttempt& attempt, HttpRetryState& state);
    [[nodiscard]] std::optional<HttpStep> wait_for_network(
        const HttpAttempt& attempt, HttpRetryState& state);
    [[nodiscard]] std::optional<HttpStep> retry_transport_failure(
        const HttpAttempt& attempt, HttpRetryState& state);
    [[nodiscard]] std::optional<HttpStep> recover_authentication(const HttpAttempt& attempt);
    [[nodiscard]] std::optional<HttpStep> retry_http_status(
        const HttpAttempt& attempt, const protocols::HttpResponse& response, HttpRetryState& state);
    void report_http_outcome(const HttpAttempt& attempt, const protocols::HttpResponse& response);
    /// Waits out @p retry and readies the next attempt; Stop when cancelled.
    [[nodiscard]] HttpStep prepare_retry(const transport::RetrySchedule& retry);
    /// Serializes the request again after the protocol or the credentials
    /// changed it.
    [[nodiscard]] HttpStep resend_rebuilt_request();

    // Shared.
    void read_auth();
    void prepare_http_headers();
    void emit_retry_reset(const transport::RetrySchedule& retry, std::string_view reason,
                          transport::FailureInfo info);
    void enrich_rate_limit(const cpr::Header& request_headers,
                           const protocols::HttpResponse& response);
    /// Carries the turn's routing token, and settles a turn the endpoint left
    /// open that this caller does not continue.
    void observe_turn(protocols::ParseResult& parsed);
    /// Hands @p chunk to the caller, stamping a final one with the speed the
    /// response ran at.
    void deliver(const StreamChunk& chunk);
    /// Sends a fast request the provider refused fast mode for again at
    /// standard speed, remembering the refusal (FastModeGate).
    [[nodiscard]] std::optional<HttpStep> resend_at_standard_speed(
        const protocols::HttpResponse& response);
    /// Whether @p response refused fast mode for this request; if so the
    /// request drops to standard speed and the refusal is remembered.
    [[nodiscard]] bool refuse_fast_mode(const protocols::HttpResponse& response);
    [[nodiscard]] bool cancelled() const noexcept;

    const StreamExchangeContext& context_;
    const HttpEndpoint& endpoint_;
    std::unique_ptr<protocols::ApiProtocolBase> protocol_;
    std::string payload_;
    std::string delimiter_;
    std::string url_;
    cpr::Header headers_;
    ChatRequest request_;
    core::auth::AuthInfo auth_;
    /// The caller's callback, reached through deliver().
    Callback caller_;
    Callback callback_;
    /// What the response said about its speed, and why a fast request runs
    /// at standard speed.
    std::optional<Speed> served_speed_;
    std::string speed_note_;
    std::string speed_cause_;
    transport::StreamTimeoutPolicy timeouts_;
    transport::RetryPolicy retries_;
    bool attempted_auth_recovery_ = false;
};

Exchange::Exchange(const StreamExchangeContext& context, WireRequest wire, Callback callback)
    : context_(context)
    , endpoint_(context.endpoint)
    , protocol_(std::move(wire.protocol))
    , payload_(std::move(wire.payload))
    , delimiter_(std::move(wire.delimiter))
    , url_(std::move(wire.url))
    , headers_(std::move(wire.headers))
    , request_(std::move(wire.request))
    , auth_(std::move(wire.auth))
    , caller_(std::move(callback))
    , callback_([this](const StreamChunk& chunk) { deliver(chunk); })
    , speed_note_(std::move(wire.speed_note))
    , speed_cause_(std::move(wire.speed_cause))
    , timeouts_(endpoint_.transport.timeouts == transport::StreamTimeoutPolicy{}
                    ? protocol_->stream_timeouts() : endpoint_.transport.timeouts)
    , retries_(endpoint_.transport.retries == transport::RetryPolicy{}
                   ? protocol_->stream_retry_policy() : endpoint_.transport.retries) {}

bool Exchange::cancelled() const noexcept {
    return context_.cancelled.load(std::memory_order_acquire);
}

void Exchange::run() {
    try {
        if (cancelled()) {
            callback_(StreamChunk::make_final());
            return;
        }
        // Both transports use the provider's bounded retry policy. Retrying
        // retracts provisional text, tools, and encrypted continuation state.
        if (context_.websocket.available() && protocol_->supports_websocket_transport()) {
            if (stream_over_websocket()) return;
            // HTTP always starts from complete history and current credentials.
            payload_ = protocol_->serialize(request_);
            prepare_http_headers();
        }
        if (payload_.empty()) payload_ = protocol_->serialize(request_);
        stream_over_http();
    } catch (const core::auth::ReauthenticationRequired& error) {
        abandon_websocket();
        callback_(reauthentication_chunk(error, /*retry_safe=*/true));
    } catch (const std::exception& e) {
        abandon_websocket();
        core::logging::error("[HTTP] Unhandled streaming exception: {}", e.what());
        callback_(StreamChunk::make_error(std::string("\n[Internal streaming error: ") + e.what() + "]"));
    } catch (...) {
        abandon_websocket();
        core::logging::error("[HTTP] Unhandled streaming exception: unknown exception");
        callback_(StreamChunk::make_error("\n[Internal streaming error: unknown exception]"));
    }
}

void Exchange::abandon_websocket() {
    if (protocol_->supports_websocket_transport()) {
        protocol_->abandon_websocket_request(request_);
    }
}

void Exchange::read_auth() {
    if (endpoint_.credentials) {
        auth_ = endpoint_.credentials->get_auth();
        request_.auth_properties = auth_.properties;
    }
}

void Exchange::prepare_http_headers() {
    headers_ = protocol_->build_headers(auth_);
    headers_["Accept"] = "text/event-stream";
    protocol_->prepare_headers(headers_, request_, endpoint_.base_url);
    url_ = core::utils::uri::append_query_params(
        protocol_->build_url(endpoint_.base_url, request_.model), auth_.query_params);
}

void Exchange::emit_retry_reset(const transport::RetrySchedule& retry, std::string_view reason,
                                transport::FailureInfo info) {
    callback_(diagnosed(StreamChunk::make_attempt_reset(std::format(
        "[{} retrying after {} ({}/{})]",
        protocol_->name(), reason, retry.attempt, retry.max_retries)), std::move(info), "retry"));
}

void Exchange::enrich_rate_limit(const cpr::Header& request_headers,
                                 const protocols::HttpResponse& response) {
    try {
        protocol_->enrich_rate_limit(endpoint_.base_url, request_headers, response);
    } catch (const std::exception& e) {
        core::logging::warn("Protocol '{}' rate-limit enrichment failed: {}",
                            protocol_->name(), e.what());
    } catch (...) {
        core::logging::warn("Protocol '{}' rate-limit enrichment failed: unknown exception",
                            protocol_->name());
    }
}

void Exchange::observe_turn(protocols::ParseResult& parsed) {
    // The endpoint named the routing token of the turn: the next request of
    // the same turn carries it back. The protocol that understands the token
    // decides where it lives.
    if (!parsed.turn_state.empty()) protocol_->observe_turn_state(request_, parsed.turn_state);
    if (parsed.served_speed) served_speed_ = parsed.served_speed;
    settle_open_turn(parsed, context_.continue_open_turns);
}

void Exchange::deliver(const StreamChunk& chunk) {
    // A restarted attempt is served anew: what the abandoned one reported
    // says nothing about the next.
    if (chunk.reset_attempt) served_speed_.reset();
    if (!chunk.is_final || chunk.is_error || chunk.speed) {
        caller_(chunk);
        return;
    }
    // The provider's report wins; one that reports nothing ran as sent.
    auto stamped = chunk;
    const Speed sent = request_.speed.value_or(Speed::Standard);
    const Speed served = served_speed_.value_or(sent);
    std::string note = speed_note_;
    std::string cause = speed_cause_;
    if (note.empty() && sent == Speed::Fast && served != Speed::Fast) {
        note = "the provider served this request at standard speed";
        cause = note;
    }
    stamped.speed = SpeedOutcome{.served = served, .note = std::move(note), .cause = std::move(cause)};
    caller_(stamped);
}

std::optional<Exchange::HttpStep> Exchange::resend_at_standard_speed(
    const protocols::HttpResponse& response) {
    if (!refuse_fast_mode(response)) return std::nullopt;
    return resend_rebuilt_request();
}

bool Exchange::refuse_fast_mode(const protocols::HttpResponse& response) {
    if (request_.speed != Speed::Fast) return false;
    const auto rejection = protocol_->fast_mode_rejection(response);
    if (!rejection) return false;
    FastModeGate::instance().record(FastModeGate::key(endpoint_.base_url, request_.model), *rejection);
    request_.speed = Speed::Standard;
    speed_note_ = rejection->reason.empty() ? std::string("the provider refused fast mode")
                                            : rejection->reason;
    speed_cause_ = speed_note_;
    core::logging::warn("[HTTP] {} refused fast mode for {} (HTTP {}): {}; sending at standard speed",
                        protocol_->name(), request_.model, response.status_code, speed_note_);
    return true;
}

// ---------------------------------------------------------------------------
// WebSocket lane
// ---------------------------------------------------------------------------

bool Exchange::stream_over_websocket() {
    WebSocketRetryState state{.retries = transport::RetryController(retries_)};
    while (true) {
        auto target = websocket_target();
        if (!target) return false;
        auto frame = std::move(target->frame);
        auto step = WebSocketStep::UseHttp;
        while (!frame.payload.empty()) {
            WebSocketAttempt attempt;
            send_websocket(attempt, *target, frame);
            step = settle_websocket_attempt(attempt, *target, frame, state);
            if (step != WebSocketStep::NextFrame) break;
        }
        if (step == WebSocketStep::Finished) return true;
        if (step != WebSocketStep::Reconnect) return false;
    }
}

std::optional<WebSocketTarget> Exchange::websocket_target() {
    try {
        WebSocketTarget target;
        target.url = protocol_->build_websocket_url(endpoint_.base_url, request_.model);
        if (target.url.empty() || !transport::CurlWebSocketTransport::runtime_supports_url(target.url)) {
            return std::nullopt;
        }
        target.headers = protocol_->build_headers(auth_);
        protocol_->prepare_websocket_headers(target.headers, request_, endpoint_.base_url);
        target.connection_key =
            protocol_->websocket_connection_key(target.url, target.headers, request_);
        if (!context_.websocket.client().matches_connection(target.connection_key)) {
            protocol_->abandon_websocket_request(request_);
        }
        target.frame = protocol_->initial_websocket_request_frame(request_);
        if (target.frame.payload.empty()) {
            protocol_->abandon_websocket_request(request_);
            return std::nullopt;
        }
        return target;
    } catch (const std::exception& e) {
        core::logging::debug("[WebSocket] Failed to prepare request: {}", e.what());
        abandon_websocket();
        return std::nullopt;
    }
}

void Exchange::send_websocket(WebSocketAttempt& attempt, const WebSocketTarget& target,
                              const protocols::WebSocketRequestFrame& frame) {
    auto& client = context_.websocket.client();
    context_.report_usage(TokenUsage{});
    // Only while the answer itself streams: a request that cannot go on from
    // an interrupted response, and a warm-up frame, have nothing to end early.
    context_.interrupts.set_can_end_early(!frame.suppress_output && context_.continue_open_turns
                                          && protocol_->can_end_response_early(request_));
    attempt.result = client.stream_text(
        target.url, target.connection_key, target.headers, frame.payload,
        [&](std::string_view event) {
            attempt.timing.observe();
            // A failed generation leaves the socket in an unknown state, so it
            // is dropped here, while this stream still owns the transport. The
            // reset makes stream_text() report Aborted; stream_error decides
            // what happens next.
            const auto end_failed_generation = [&] {
                client.reset();
                return true;
            };
            auto parsed = protocol_->parse_event(event);
            observe_turn(parsed);
            const bool answered = parsed.interrupt_outcome != protocols::InterruptOutcome::None;
            if (answered) {
                context_.interrupts.observe_answer(parsed.response_id, parsed.interrupt_outcome);
            } else {
                // The endpoint's handle for the response it is serving: a
                // cancel can name it.
                context_.interrupts.observe_response(parsed.response_id);
                // A response that already ended needs no interrupt.
                if (!parsed.done) {
                    if (const auto response_id = context_.interrupts.claim_early_end()) {
                        send_interrupt(*protocol_, context_.websocket, *response_id);
                    }
                }
            }
            if (cancelled()) {
                // The turn is over: only the endpoint's answer to the
                // interrupt matters now.
                return parsed.done || attempt.terminal_chunk.has_value() || answered;
            }
            if (parsed.stream_error) {
                attempt.stream_error = true;
                attempt.retryable = parsed.retryable_stream_error;
                attempt.retry_after = parsed.rate_limit.retry_after;
                attempt.stream_limit = named_limit(parsed);
                attempt.error_message = std::move(parsed.stream_error_message);
                return end_failed_generation();
            }
            if (!frame.suppress_output) {
                attempt.answer.observe(parsed);
                if (parsed.prompt_tokens > 0 || parsed.completion_tokens > 0) {
                    context_.report_usage(token_usage_from(parsed));
                }
                for (const auto& chunk : parsed.chunks) {
                    attempt.answer.observe(chunk);
                    attempt.output_emitted |= attempt.answer.emitted() || !chunk.continuation_items.empty();
                    // Held until stream_text() has returned and the response
                    // is committed: an is_final callback may reset the
                    // transport (which would abort an uncommitted response)
                    // or chain the next request (refused as Busy while this
                    // stream still owns the socket).
                    if (chunk.is_final) {
                        attempt.terminal_chunk = chunk;
                    } else {
                        callback_(chunk);
                    }
                }
                if (parsed.done && !attempt.terminal_chunk) {
                    attempt.terminal_chunk = final_chunk_of(parsed);
                }
            } else {
                for (const auto& chunk : parsed.chunks) {
                    if (chunk.is_error) {
                        attempt.stream_error = true;
                        attempt.error_message = chunk.content;
                    }
                }
            }
            if (attempt.stream_error) return end_failed_generation();
            return parsed.done || attempt.terminal_chunk.has_value();
        },
        &context_.cancelled, timeouts_.inactivity);
    context_.interrupts.set_can_end_early(false);
}

Exchange::WebSocketStep Exchange::settle_websocket_attempt(
    WebSocketAttempt& attempt, const WebSocketTarget& target,
    protocols::WebSocketRequestFrame& frame, WebSocketRetryState& state) {
    const auto& result = attempt.result;
    if (result.status == transport::WebSocketStreamResult::Status::Busy) {
        // Re-entered from inside this transport's own callback; the outer
        // stream owns the socket. Nothing was sent, so this request goes over
        // HTTPS and the transport stays enabled.
        abandon_websocket();
        protocol_ = protocol_->clone();
        return WebSocketStep::UseHttp;
    }
    protocol_->observe_response_headers(result.response_headers, request_);
    if (const auto step = finish_websocket_response(attempt, target, frame)) return *step;

    // The attempt failed.
    abandon_websocket();
    if (attempt.error_message.empty()) attempt.error_message = result.message;
    attempt.retry_after =
        std::max(attempt.retry_after, transport::retry_after_seconds(result.response_headers));
    if (lost_continuation(attempt, frame) && !state.resent_full_input) {
        // abandon_websocket() forgot the continuation, so the next frame
        // carries the whole input.
        core::logging::debug("[WebSocket] Continued response refused ({}); resending full input",
                             attempt.error_message);
        state.resent_full_input = true;
        protocol_ = protocol_->clone();
        return WebSocketStep::Reconnect;
    }
    if (const auto step = reconnect_websocket(attempt, state)) return *step;
    // A frame refused for its fast tier goes again at standard speed, as it
    // does over HTTPS, before anything of it was shown.
    if (request_.speed == Speed::Fast && !attempt.output_emitted) {
        // The socket's own status is the handshake's (101): an error event
        // inside the stream is a refused request.
        const protocols::HttpResponse refusal{
            .status_code = result.http_status >= 400 ? static_cast<int>(result.http_status) : 400,
            .body = attempt.error_message,
            .headers = result.response_headers,
        };
        if (refuse_fast_mode(refusal)) {
            abandon_websocket();
            protocol_ = protocol_->clone();
            return WebSocketStep::Reconnect;
        }
    }
    return fail_or_retry_websocket(attempt, frame, state);
}

std::optional<Exchange::WebSocketStep> Exchange::finish_websocket_response(
    const WebSocketAttempt& attempt, const WebSocketTarget& target,
    protocols::WebSocketRequestFrame& frame) {
    const auto& result = attempt.result;
    if (cancelled()) {
        abandon_websocket();
        // The endpoint refused to stop the response: the user asked for
        // something that did not happen.
        if (context_.interrupts.outcome() == protocols::InterruptOutcome::Rejected) {
            callback_(StreamChunk::make_error("\n[The endpoint refused to stop the response.]"));
        }
        callback_(attempt.terminal_chunk.value_or(StreamChunk::make_final()));
        return WebSocketStep::Finished;
    }
    if (attempt.stream_error) return std::nullopt;
    if (result.status == transport::WebSocketStreamResult::Status::Aborted) {
        // reset_conversation_state() ran while this was in flight. The
        // response belongs to discarded state: committing it would chain the
        // new conversation onto it, and retrying it would resend history the
        // owner has already replaced.
        abandon_websocket();
        callback_(StreamChunk::make_error(
            "\n[WebSocket stream was reset before the response completed]"));
        return WebSocketStep::Finished;
    }
    if (!result.completed()) return std::nullopt;
    if (frame.suppress_output) {
        frame = protocol_->next_websocket_request_frame(request_, frame);
        return WebSocketStep::NextFrame;
    }
    const protocols::HttpResponse response{200, "", result.response_headers};
    protocol_->on_response(response);
    enrich_rate_limit(target.headers, response);
    context_.report_rate_limit(protocol_->last_rate_limit());
    callback_(attempt.terminal_chunk.value_or(StreamChunk::make_final()));
    return WebSocketStep::Finished;
}

std::optional<Exchange::WebSocketStep> Exchange::reconnect_websocket(
    const WebSocketAttempt& attempt, WebSocketRetryState& state) {
    const auto& result = attempt.result;
    // A socket found closed on reuse gets a silent reconnect. A socket
    // that spent a whole deadline waiting must use the visible retry budget.
    if (result.connection_reused && !attempt.timing.last() && !attempt.stream_error
        && !result.pong_timeout && !result.idle_timeout
        && result.status == transport::WebSocketStreamResult::Status::StreamFailed
        && !state.reconnected_stale_socket) {
        core::logging::debug("[WebSocket] Reused connection failed before any event ({}); reconnecting",
                             result.message);
        state.reconnected_stale_socket = true;
        protocol_ = protocol_->clone();
        return WebSocketStep::Reconnect;
    }
    if (result.http_status == 401 && !attempted_auth_recovery_ && endpoint_.credentials) {
        attempted_auth_recovery_ = true;
        if (endpoint_.credentials->refresh_on_auth_failure()) {
            read_auth();
            protocol_ = protocol_->clone();
            return WebSocketStep::Reconnect;
        }
    }
    return std::nullopt;
}

Exchange::WebSocketStep Exchange::fail_or_retry_websocket(
    const WebSocketAttempt& attempt, const protocols::WebSocketRequestFrame& frame,
    WebSocketRetryState& state) {
    const auto& result = attempt.result;
    const auto fail = [&](std::string message) {
        // A limit the socket reported is the provider's rate-limit state, as
        // a refusal over HTTPS is: callers that pass a provider over until
        // it resets read it there.
        auto heard = attempt.stream_limit;
        if (!heard) {
            heard = protocols::http_error_limit(
                {static_cast<int>(result.http_status), {}, result.response_headers});
        }
        if (heard) context_.report_rate_limit(protocols::with_limit(protocol_->last_rate_limit(), *heard));
        auto failure = StreamChunk::make_error(std::move(message));
        failure.transport_cut = !attempt.stream_error && attempt.answer.resumable()
            && result.status == transport::WebSocketStreamResult::Status::StreamFailed;
        callback_(diagnosed(std::move(failure), failure_info(attempt), "stop"));
        return WebSocketStep::Finished;
    };
    const auto label = attempt.stream_error
        ? (attempt.stream_limit ? "Provider limit"
           : attempt.retryable ? "Provider error" : "Provider rejected request")
        : (result.http_status >= 400 ? "WebSocket handshake rejected" : "WebSocket interrupted");
    const auto message = std::format("\n[{}: {}]", label, attempt.error_message);
    if (transport::retry_vetoed(result.response_headers)
        || (attempt.stream_error && !attempt.retryable)) {
        return fail(message);
    }
    // A server deadline too far off to wait for ends the request on either
    // transport, as it does over HTTPS.
    if (state.retries.exceeds_server_delay_limit(std::chrono::seconds(attempt.retry_after))) {
        return fail(std::format("\n[{}: {} (retry after {} s)]",
                                label, attempt.error_message, attempt.retry_after));
    }
    // A warmup that failed while streaming, or an unsupported handshake, goes
    // directly to HTTP: no generated model output has been committed. A
    // failed connection is transient like a failed stream — codex-rs retries
    // ConnectionFailed with backoff before it falls back — so one refused
    // handshake must not disable the transport for the provider's whole
    // lifetime.
    const bool connect_failed =
        result.status == transport::WebSocketStreamResult::Status::ConnectFailed;
    if ((result.request_sent && !frame.suppress_output) || connect_failed) {
        // A restart after output requires an explicit protocol opt-in:
        // only those callers can retract the provisional response.
        const auto retry = state.retries.schedule(
            !attempt.stream_error || attempt.retryable,
            attempt.output_emitted ? transport::StreamOutputState::Visible
                                   : transport::StreamOutputState::None,
            std::chrono::seconds(attempt.retry_after));
        if (retry) {
            emit_retry_reset(*retry, attempt.stream_error ? "a provider error"
                : result.pong_timeout ? "a missed WebSocket pong"
                : result.idle_timeout ? "a WebSocket idle timeout" : "a WebSocket failure",
                failure_info(attempt));
            if (!transport::wait_for_retry(retry->delay, context_.cancelled)) {
                callback_(StreamChunk::make_final());
                return WebSocketStep::Finished;
            }
            protocol_ = protocol_->clone();
            // Re-read credentials after backoff; a refreshed token must
            // establish a new connection with full input.
            read_auth();
            return WebSocketStep::Reconnect;
        }
        if (attempt.output_emitted && retries_.retry_only_before_output) {
            return fail(message);
        }
        callback_(diagnosed(StreamChunk::make_attempt_reset("[WebSocket retries exhausted; continuing over HTTPS]"),
                             failure_info(attempt), "fallback"));
    }
    return fall_back_to_http(attempt.retry_after);
}

Exchange::WebSocketStep Exchange::fall_back_to_http(int32_t retry_after) {
    // Handshake errors and warmups can carry server advice too. A transport
    // switch must not bypass its deadline.
    if (!transport::wait_for_retry(std::chrono::seconds(retry_after), context_.cancelled)) {
        callback_(StreamChunk::make_final());
        return WebSocketStep::Finished;
    }
    context_.websocket.disable();
    protocol_ = protocol_->clone();
    return WebSocketStep::UseHttp;
}

// ---------------------------------------------------------------------------
// HTTPS
// ---------------------------------------------------------------------------

void Exchange::stream_over_http() {
    HttpRetryState state{.retries = transport::RetryController(retries_)};
    while (true) {
        HttpAttempt attempt(timeouts_, delimiter_);
        if (const auto sent = send_http(attempt, state); !sent) {
            callback_(StreamChunk::make_error("\n[" + sent.error() + "]"));
            callback_(StreamChunk::make_final());
            return;
        }
        if (cancelled()) {
            if (!attempt.done_signalled) callback_(StreamChunk::make_final());
            return;
        }
        if (settle_http_attempt(attempt, state) == HttpStep::Stop) return;
        // A retry after a broken transfer must not pick up a sibling
        // connection left on the same dead path in the pool.
        state.fresh_connection = attempt.transport_failed();
    }
}

std::expected<void, std::string> Exchange::send_http(HttpAttempt& attempt, const HttpRetryState& state) {
    // Only the wire bytes change; `payload_` stays the retry source.
    if (state.encode_body) attempt.encoded_body = protocol_->encode_request_body(payload_, url_);
    if (attempt.encoded_body) {
        headers_["Content-Encoding"] = attempt.encoded_body->content_encoding;
    } else {
        headers_.erase("Content-Encoding");
    }
    const std::string_view wire_body = attempt.encoded_body
        ? std::string_view(attempt.encoded_body->bytes)
        : std::string_view(payload_);

    uint64_t response_bytes_received = 0;
    const uint64_t request_bytes_sent = static_cast<uint64_t>(wire_body.size())
        + core::net::estimated_http_header_bytes(headers_);
    cpr::Header response_headers_seen;
    bool observed_transport_headers = false;

    // Prevent stale usage from previous requests if this request does not
    // emit a usage chunk.
    context_.report_usage(TokenUsage{});

    // Declared first: the session must release the connections before the
    // lease hands them to the next request.
    auto connections = context_.egress.connections(url_);
    cpr::Session session;
    connections.attach(session);
    // Bound DNS, TCP and TLS independently of the model's thinking time.
    session.SetConnectTimeout(cpr::ConnectTimeout{15'000});
    if (state.fresh_connection) {
        curl_easy_setopt(session.GetCurlHolder()->handle, CURLOPT_FRESH_CONNECT, 1L);
    }
    session.SetUrl(cpr::Url{url_});
    session.SetHeader(headers_);
    if (protocol_->stream_over_http1()) {
        session.SetHttpVersion(cpr::HttpVersion{cpr::HttpVersionCode::VERSION_1_1});
    }
    // A view, not a copy: payload_ outlives the session, and both cpr::Body
    // and curl's COPYPOSTFIELDS would duplicate a body that grows with the
    // whole conversation.
    session.SetBodyView(cpr::BodyView{wire_body});
    session.SetProgressCallback(cpr::ProgressCallback(
        [this, &attempt](cpr::cpr_pf_arg_t, cpr::cpr_pf_arg_t, cpr::cpr_pf_arg_t,
                         cpr::cpr_pf_arg_t, intptr_t) -> bool {
            if (cancelled()) return false;
            return attempt.watchdog.poll();
        }));
    session.SetHeaderCallback(cpr::HeaderCallback(
        [&](std::string_view line, intptr_t) -> bool {
            if (!attempt.watchdog.observe_activity()) return false;
            response_bytes_received += static_cast<uint64_t>(line.size());
            if (const auto status = transport::parse_status_line(line)) {
                attempt.streamed_status = *status;
                response_headers_seen.clear();
                observed_transport_headers = false;
                return true;
            }
            if (core::utils::str::trim_ascii_view(line).empty()) {
                if (!observed_transport_headers) {
                    observed_transport_headers = true;
                    protocol_->observe_response_headers(response_headers_seen, request_);
                }
                return true;
            }
            if (auto header = transport::parse_header_line(line); header.has_value()) {
                response_headers_seen[std::move(header->first)] = std::move(header->second);
            }
            return true;
        }));
    attempt.body_capture.reserve(1024);
    session.SetWriteCallback(cpr::WriteCallback(
        [&](std::string_view data, intptr_t) -> bool {
            if (cancelled()) return false;
            if (!attempt.watchdog.observe_activity()) return false;
            response_bytes_received += static_cast<uint64_t>(data.size());
            if (attempt.body_capture.size() < kMaxResponseBodyCaptureBytes) {
                const std::size_t remaining =
                    kMaxResponseBodyCaptureBytes - attempt.body_capture.size();
                attempt.body_capture.append(data.substr(0, remaining));
            }
            attempt.framer.append(data);
            while (!attempt.done_signalled) {
                const auto event = attempt.framer.next_event();
                if (!event) break;
                forward_http_event(*event, attempt);
            }
            attempt.framer.compact();
            return !attempt.stream_error_seen && !cancelled();
        }));

    if (auto refusal = context_.egress.admit(session)) return std::unexpected(std::move(*refusal));
    attempt.response = session.Post();
    if (attempt.response.status_code > 0) {
        long opened = 0;
        if (curl_easy_getinfo(session.GetCurlHolder()->handle, CURLINFO_NUM_CONNECTS, &opened) == CURLE_OK) {
            attempt.reused = opened == 0;
        }
    }
    // CPR's custom header callback can leave Response::header empty. Give
    // protocol lifecycle/retry hooks the headers we collected.
    for (const auto& [key, value] : response_headers_seen) {
        attempt.response.header.try_emplace(key, value);
    }
    core::net::NetworkTrafficStats::get_instance().record(core::net::NetworkTraffic{
        .bytes_sent = (attempt.response.status_code != 0 || observed_transport_headers
                       || response_bytes_received > 0)
            ? request_bytes_sent
            : 0,
        .bytes_received = response_bytes_received,
    });
    return {};
}

void Exchange::forward_http_event(std::string_view event, HttpAttempt& attempt) {
    if (event.empty() || attempt.streamed_status >= 400) return;
    forward_http_result(protocol_->parse_event(event), attempt);
}

void Exchange::forward_http_result(protocols::ParseResult result, HttpAttempt& attempt) {
    observe_turn(result);
    // The endpoint's handle for the response it is serving: a cancel can
    // name it.
    context_.interrupts.observe_response(result.response_id);

    attempt.answer.observe(result);
    attempt.stream_started = attempt.stream_started || result.stream_started;
    if (!result.stop_reason.empty()) {
        // The provider closed the attempt with this reason: a stream that
        // ends after it lost its terminal event, not its answer.
        attempt.finish_reason = result.stop_reason;
    }
    if (result.stream_error) {
        attempt.stream_error_seen = true;
        attempt.stream_error_retryable = result.retryable_stream_error;
        attempt.stream_limit = named_limit(result);
        attempt.stream_error_type = std::move(result.stream_error_type);
        attempt.stream_error_message = std::move(result.stream_error_message);
        attempt.stream_retry_after = result.rate_limit.retry_after;
        attempt.done_signalled = true;
        return;
    }

    // Report token usage before forwarding any chunk, so that
    // get_last_usage() is populated before callers observe is_final — a
    // terminal error chunk included.
    if (result.prompt_tokens > 0 || result.completion_tokens > 0) {
        context_.report_usage(token_usage_from(result));
    }

    bool has_terminal_chunk = false;
    for (auto& chunk : result.chunks) {
        attempt.answer.observe(chunk);
        callback_(chunk);
        if (chunk.is_final) has_terminal_chunk = true;
    }

    if (has_terminal_chunk) {
        attempt.done_signalled = true;
        return;
    }
    if (result.done) {
        attempt.done_signalled = true;
        // Chat Completions names the reason on the chunk before `[DONE]`, but
        // the turn is closed by this one: without it a reply cut at the output
        // limit reads as finished.
        if (result.stop_reason.empty()) result.stop_reason = attempt.finish_reason;
        callback_(final_chunk_of(result));
    }
}

Exchange::HttpStep Exchange::settle_http_attempt(HttpAttempt& attempt, HttpRetryState& state) {
    if (!attempt.done_signalled && !attempt.transport_failed()) {
        // Some providers close the stream without a trailing delimiter. Parse
        // any non-whitespace remainder as one final event.
        const std::string_view remainder = attempt.framer.remainder();
        if (remainder.find_first_not_of(" \t\r\n") != std::string_view::npos) {
            forward_http_event(remainder, attempt);
        }
    }
    const auto& r = attempt.response;
    // Only a body that ended by itself: a broken one may have lost the rest.
    if (!attempt.done_signalled && r.status_code == 200 && !attempt.transport_failed()
        && !cancelled()) {
        forward_http_result(protocol_->close_stream(), attempt);
    }
    if (r.status_code != 200) {
        core::logging::debug("[HTTP] Response status={}, body={}", r.status_code,
                             attempt.body().substr(0, 500));
    }

    // Fire the response lifecycle hook. Protocols use this to extract
    // rate-limit headers, update metrics, or prepare any per-response state.
    // Preserve the historical empty body for successful streaming responses;
    // the bounded callback capture exists only to recover diagnostic bodies
    // that CPR otherwise drops on HTTP failures.
    const std::string_view lifecycle_body =
        r.status_code == 200 ? std::string_view(r.text) : attempt.body();
    const protocols::HttpResponse response{static_cast<int>(r.status_code), lifecycle_body, r.header};
    protocol_->observe_response_headers(r.header, request_);
    protocol_->on_response(response);

    const auto step = resend_rejected_request(attempt, response, state)
        .or_else([&] { return settle_stream_failure(attempt, state); })
        .or_else([&] { return wait_for_network(attempt, state); })
        .or_else([&] { return retry_transport_failure(attempt, state); })
        .or_else([&] { return recover_authentication(attempt); })
        .or_else([&] { return retry_http_status(attempt, response, state); });
    if (step) return *step;
    report_http_outcome(attempt, response);
    return HttpStep::Stop;
}

std::optional<Exchange::HttpStep> Exchange::resend_rejected_request(
    const HttpAttempt& attempt, const protocols::HttpResponse& response, HttpRetryState& state) {
    if (attempt.answer.emitted()) return std::nullopt;
    if (attempt.encoded_body && protocol_->rejects_encoded_body(response)) {
        core::logging::warn("[HTTP] {} rejected the {} request body (HTTP {}); resending it unencoded",
                            protocol_->name(), attempt.encoded_body->content_encoding,
                            response.status_code);
        state.encode_body = false;
        return HttpStep::Again;
    }
    if (response.status_code != 200) {
        if (auto step = resend_at_standard_speed(response)) return step;
    }
    if (response.status_code != 200 && state.protocol_rebuilds < kMaxProtocolRebuilds
        && protocol_->rebuilds_after_rejection(response)) {
        ++state.protocol_rebuilds;
        core::logging::info("[HTTP] {} rebuilt a request the server rejected (HTTP {}); sending it again",
                            protocol_->name(), response.status_code);
        // The protocol may have dropped something the server refused. The
        // client is told what the rebuilt request no longer carries.
        for (const auto& notice : protocol_->rejection_notice()) callback_(notice);
        return resend_rebuilt_request();
    }
    return std::nullopt;
}

std::optional<Exchange::HttpStep> Exchange::settle_stream_failure(
    const HttpAttempt& attempt, HttpRetryState& state) {
    const auto& r = attempt.response;
    const bool incomplete_required_stream = protocol_->requires_terminal_event()
        && r.status_code == 200 && !attempt.done_signalled && !attempt.stream_error_seen
        && !attempt.timed_out();
    if (!attempt.stream_error_seen && !incomplete_required_stream) return std::nullopt;

    // The provider's own finish reason says whether the answer closed. A
    // stream that ended after it did lost the terminal event, not the answer
    // — the protocol may still be holding back what it only releases at that
    // event, so the turn ends with the failure the transport saw, and there
    // is nothing to continue.
    const bool answer_closed = !attempt.finish_reason.empty();
    const bool retryable = !transport::retry_vetoed(r.header)
        && (incomplete_required_stream || attempt.stream_error_retryable);
    const auto rate_limit_info = attempt.stream_limit
        ? protocols::with_limit(protocol_->last_rate_limit(), *attempt.stream_limit)
        : protocol_->last_rate_limit();
    if (const auto retry = state.retries.schedule(
            retryable, attempt.answer.output,
            std::chrono::seconds(std::max(rate_limit_info.retry_after, attempt.stream_retry_after)))) {
        core::logging::warn(
            "[HTTP] Retrying {} stream failure type='{}' message='{}' attempt={}/{}",
            protocol_->name(),
            incomplete_required_stream ? "incomplete_stream" : attempt.stream_error_type,
            incomplete_required_stream
                ? (attempt.stream_started ? "stream ended before terminal event"
                                          : "stream ended before start event")
                : attempt.stream_error_message,
            retry->attempt, retry->max_retries);
        emit_retry_reset(*retry, incomplete_required_stream ? "an incomplete stream"
                                                            : "a generation failure", failure_info(attempt));
        return prepare_retry(*retry);
    }

    std::string message;
    if (incomplete_required_stream) {
        message = answer_closed
            ? std::format("\n[{} stream ended without its terminal event; the answer was already complete]",
                          protocol_->name())
            : std::format("\n[{} stream ended before the terminal event; response may be incomplete]",
                          protocol_->name());
    } else {
        message = "\n[" + std::string(protocol_->name()) + " stream error";
        if (!attempt.stream_error_type.empty()) {
            message += ": ";
            message += attempt.stream_error_type;
        }
        if (!attempt.stream_error_message.empty()) {
            message += " - ";
            message += attempt.stream_error_message;
        }
        message += "]";
    }
    context_.report_rate_limit(rate_limit_info);
    auto failure = StreamChunk::make_error(std::move(message));
    // The answer had already started when the stream was lost: what arrived
    // is a prefix the model can be asked to continue. The agent owns the
    // conversation and owns that recovery; other callers still see the
    // failure.
    failure.transport_cut = incomplete_required_stream && attempt.answer.resumable();
    callback_(diagnosed(std::move(failure), failure_info(attempt), "stop"));
    return HttpStep::Stop;
}

std::optional<Exchange::HttpStep> Exchange::wait_for_network(
    const HttpAttempt& attempt, HttpRetryState& state) {
    // No connection was made, so nothing was sent or billed: wait for the
    // network instead of spending the few quick retries meant for a provider
    // that answered badly. A local server that refuses the connection is not
    // running, and waiting will not start it.
    const auto& error = attempt.response.error;
    if (attempt.stream_started || attempt.answer.emitted() || attempt.timed_out()
        || !connection_never_established(error.code)
        || core::utils::uri::is_loopback_http_url(url_)) {
        return std::nullopt;
    }
    const auto delay = state.unreachable.next();
    if (!delay) return std::nullopt;
    core::logging::warn("[HTTP] Provider unreachable '{}'; retrying in {} ms (attempt {})",
                        error.message, delay->count(), state.unreachable.attempts());
    callback_(diagnosed(StreamChunk::make_attempt_reset(std::format(
        "[{} · {}. Retrying in {} s]", protocol_->name(), connection_failure_label(error.code),
        std::chrono::duration_cast<std::chrono::seconds>(*delay).count())), failure_info(attempt), "wait"));
    return prepare_retry(transport::RetrySchedule{
        .attempt = state.unreachable.attempts(), .delay = *delay});
}

std::optional<Exchange::HttpStep> Exchange::retry_transport_failure(
    const HttpAttempt& attempt, HttpRetryState& state) {
    const auto& r = attempt.response;
    const auto retry = state.retries.schedule(
        attempt.transport_failed() && !transport::retry_vetoed(r.header), attempt.answer.output);
    if (!retry) return std::nullopt;
    const std::string_view timeout_label =
        transport::timeout_log_label(attempt.watchdog.timeout_kind());
    core::logging::warn("[HTTP] Retrying transport failure '{}' attempt={}/{}",
                        timeout_label.empty() ? std::string_view(r.error.message) : timeout_label,
                        retry->attempt, retry->max_retries);
    const auto reason = timeout_label.empty() ? connection_failure_label(r.error.code) : timeout_label;
    emit_retry_reset(*retry, reason, failure_info(attempt));
    return prepare_retry(*retry);
}

std::optional<Exchange::HttpStep> Exchange::recover_authentication(const HttpAttempt& attempt) {
    // One forced credential refresh on auth failures (OAuth providers).
    const auto status = attempt.response.status_code;
    const bool oauth_revoked_403 = status == 403
        && attempt.body().find("OAuth token has been revoked") != std::string_view::npos;
    if ((status != 401 && !oauth_revoked_403) || attempted_auth_recovery_ || !endpoint_.credentials) {
        return std::nullopt;
    }
    attempted_auth_recovery_ = true;
    try {
        if (!endpoint_.credentials->refresh_on_auth_failure()) return std::nullopt;
        read_auth();
        const auto step = resend_rebuilt_request();
        if (step == HttpStep::Again) {
            core::logging::info("OAuth credentials refreshed after an authentication failure; "
                                "retrying the request");
        }
        return step;
    } catch (const core::auth::ReauthenticationRequired& error) {
        core::logging::warn("OAuth session for '{}' requires sign-in: {}",
                            error.provider_id(), error.what());
        callback_(reauthentication_chunk(error, /*retry_safe=*/!attempt.stream_started));
        return HttpStep::Stop;
    } catch (const std::exception& error) {
        core::logging::warn("Credential refresh retry failed: {}", error.what());
        return std::nullopt;
    }
}

std::optional<Exchange::HttpStep> Exchange::retry_http_status(
    const HttpAttempt& attempt, const protocols::HttpResponse& response, HttpRetryState& state) {
    // Protocols own status-code semantics (including permanent quota failures
    // that deliberately bypass retries).
    if (attempt.transport_failed() || response.status_code == 200) return std::nullopt;
    const auto retry = state.retries.schedule(
        protocol_->is_retryable(response), attempt.answer.output,
        std::chrono::seconds(protocol_->last_rate_limit().retry_after));
    if (!retry) return std::nullopt;
    emit_retry_reset(*retry, std::format("HTTP {}", response.status_code), failure_info(attempt));
    return prepare_retry(*retry);
}

void Exchange::report_http_outcome(const HttpAttempt& attempt,
                                   const protocols::HttpResponse& response) {
    enrich_rate_limit(headers_, response);
    // Cached for the status bar, and read by the callers that pass a
    // provider over until its limit resets: a refusal that names a limit
    // (429, 402, an error class) is one whatever the protocol's headers say.
    const auto state = protocol_->last_rate_limit();
    const auto refused = attempt.transport_failed() ? std::nullopt : protocols::http_error_limit(response);
    context_.report_rate_limit(refused ? protocols::with_limit(state, *refused) : state);

    const auto& r = attempt.response;
    if (attempt.transport_failed()) {
        const std::string_view timeout_message =
            transport::timeout_user_message(attempt.watchdog.timeout_kind());
        const std::string transport_message =
            timeout_message.empty() ? r.error.message : std::string(timeout_message);
        core::logging::error("[HTTP] Connection error: {}", transport_message);
        auto failure = StreamChunk::make_error(std::format("\n[{}: {}]",
            attempt.timed_out() ? "Response timeout" : connection_failure_label(r.error.code), transport_message));
        // Continue a prefix, never replay a visible answer. A lifetime cap,
        // closed answer or provider rejection cannot be resumed this way.
        failure.transport_cut = attempt.watchdog.timeout_kind() == transport::StreamTimeoutKind::Inactivity
            && attempt.streamed_status == 200 && attempt.answer.resumable();
        callback_(diagnosed(std::move(failure), failure_info(attempt), "stop"));
    } else if (r.status_code != 200) {
        core::logging::error("[HTTP] {} error status={}", protocol_->name(), r.status_code);
        auto failure = StreamChunk::make_error("\n" + error_message(*protocol_, response));
        failure.context_overflow = protocol_->is_context_overflow(response);
        callback_(diagnosed(std::move(failure), failure_info(attempt), "stop"));
    } else if (!attempt.done_signalled) {
        callback_(StreamChunk::make_final(attempt.finish_reason));
    }
}

Exchange::HttpStep Exchange::prepare_retry(const transport::RetrySchedule& retry) {
    if (!transport::wait_for_retry(retry.delay, context_.cancelled)) {
        callback_(StreamChunk::make_final());
        return HttpStep::Stop;
    }
    protocol_->reset_attempt_state();
    prepare_http_headers();
    return HttpStep::Again;
}

Exchange::HttpStep Exchange::resend_rebuilt_request() {
    protocol_->reset_attempt_state();
    payload_ = protocol_->serialize(request_);
    prepare_http_headers();
    if (cancelled()) {
        callback_(StreamChunk::make_final());
        return HttpStep::Stop;
    }
    return HttpStep::Again;
}

} // namespace

WireRequest prepare_wire_request(
    ChatRequest request,
    const HttpEndpoint& endpoint,
    const protocols::ApiProtocolBase& protocol,
    const std::atomic_bool& cancelled,
    const protocols::ProtocolRequester& requester) {
    WireRequest wire;
    wire.protocol = protocol.clone();
    if (endpoint.credentials) wire.auth = endpoint.credentials->get_auth();

    request.auth_properties = wire.auth.properties;
    fit_tool_result_media(request, wire.protocol->tool_result_media());
    conform_tool_ids(request.messages, wire.protocol->tool_id_format());
    wire.protocol->prepare_request(request);
    wire.protocol->prepare_media_uploads(request, endpoint.base_url, wire.auth, requester);
    wire.protocol->prepare_context(request, endpoint.base_url, wire.auth,
        [&] { return cancelled.load(std::memory_order_acquire); }, requester);
    auto downgrade = settle_speed(request, *wire.protocol, endpoint.base_url);
    wire.speed_note = std::move(downgrade.note);
    wire.speed_cause = std::move(downgrade.cause);
    // The WebSocket path serializes its own frame. Avoid holding a second
    // complete encoded history for an HTTP fallback that may never run.
    if (!wire.protocol->supports_websocket_transport()) {
        wire.payload = wire.protocol->serialize(request);
    }
    wire.delimiter = std::string(wire.protocol->event_delimiter());
    wire.url = core::utils::uri::append_query_params(
        wire.protocol->build_url(endpoint.base_url, request.model), wire.auth.query_params);
    wire.headers = wire.protocol->build_headers(wire.auth);
    wire.headers["Accept"] = "text/event-stream";
    wire.protocol->prepare_headers(wire.headers, request, endpoint.base_url);
    wire.request = std::move(request);
    return wire;
}

SpeedDowngrade settle_speed(ChatRequest& request,
                            const protocols::ApiProtocolBase& protocol,
                            std::string_view base_url) {
    if (!request.speed) request.speed = protocol.default_speed(request);
    if (*request.speed != Speed::Fast) return {};
    SpeedDowngrade downgrade;
    if (const auto support = protocol.fast_mode_support(request, base_url); !support.available) {
        downgrade = {.note = support.reason, .cause = support.reason};
    } else if (const auto state = FastModeGate::instance().state(
                   FastModeGate::key(base_url, request.model));
               !state.open()) {
        downgrade = {.note = gate_note(state), .cause = state.reason};
    } else {
        return {};
    }
    request.speed = Speed::Standard;
    if (downgrade.note.empty()) downgrade.note = "fast mode unavailable";
    return downgrade;
}

StreamChunk reauthentication_chunk(const core::auth::ReauthenticationRequired& error,
                                   bool retry_safe) {
    // The reason reaches places with no recovery panel: prompter output
    // and a subagent's result.
    const std::string_view reason = error.what();
    return StreamChunk::make_authentication_error(
        reason.empty() ? std::string("\n[Authentication required.]\n")
                       : std::format("\n[Authentication required: {}]\n", reason),
        AuthenticationRecoveryRequest{
            .provider_id = std::string(error.provider_id()),
            .reason = error.what(),
            .retry_safe = retry_safe,
        });
}

void send_interrupt(const protocols::ApiProtocolBase& protocol, transport::WebSocketLane& websocket,
                    std::string_view response_id) {
    if (const auto frame = protocol.interrupt_request(response_id)) {
        websocket.client().send_text(*frame);
    }
}

void stream_exchange(const StreamExchangeContext& context, WireRequest wire, Callback callback) {
    Exchange(context, std::move(wire), std::move(callback)).run();
}

} // namespace core::llm
