#include "HttpStreamExchange.hpp"

#include "transport/CurlWebSocketTransport.hpp"
#include "transport/EventStreamFramer.hpp"
#include "transport/HttpHeaderUtils.hpp"
#include "transport/ProviderEgress.hpp"
#include "transport/WebSocketLane.hpp"
#include "../auth/OAuthErrors.hpp"
#include "../logging/Logger.hpp"
#include "../net/NetworkTraffic.hpp"
#include "../utils/StringUtils.hpp"
#include "../utils/UriUtils.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <format>
#include <utility>

namespace core::llm {

namespace {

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

} // namespace

WireRequest prepare_wire_request(
    ChatRequest request,
    std::string_view base_url,
    const std::shared_ptr<core::auth::ICredentialSource>& credentials,
    const protocols::ApiProtocolBase& protocol,
    const std::atomic_bool& cancelled,
    const protocols::ProtocolRequester& requester) {
    WireRequest wire;
    wire.protocol = protocol.clone();
    if (credentials) wire.auth = credentials->get_auth();

    request.auth_properties = wire.auth.properties;
    fit_tool_result_media(request, wire.protocol->tool_result_media());
    conform_tool_ids(request.messages, wire.protocol->tool_id_format());
    wire.protocol->prepare_request(request);
    wire.protocol->prepare_media_uploads(request, base_url, wire.auth, requester);
    wire.protocol->prepare_context(request, base_url, wire.auth,
        [&] { return cancelled.load(std::memory_order_acquire); }, requester);
    // The WebSocket path serializes its own frame. Avoid holding a second
    // complete encoded history for an HTTP fallback that may never run.
    if (!wire.protocol->supports_websocket_transport()) {
        wire.payload = wire.protocol->serialize(request);
    }
    wire.delimiter = std::string(wire.protocol->event_delimiter());
    wire.url = core::utils::uri::append_query_params(
        wire.protocol->build_url(base_url, request.model), wire.auth.query_params);
    wire.headers = wire.protocol->build_headers(wire.auth);
    wire.headers["Accept"] = "text/event-stream";
    wire.protocol->prepare_headers(wire.headers, request, base_url);
    wire.request = std::move(request);
    return wire;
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

// ---------------------------------------------------------------------------
// Attempt records
// ---------------------------------------------------------------------------

struct HttpStreamExchange::WebSocketTarget {
    std::string url;
    protocols::WebSocketRequestFrame frame;
    cpr::Header headers;
    std::string connection_key;
};

struct HttpStreamExchange::WebSocketAttempt {
    transport::WebSocketStreamResult result;
    /// Held until stream_text() has returned and the response is committed.
    std::optional<StreamChunk> terminal_chunk;
    bool output_emitted = false;
    bool stream_error = false;
    bool retryable = false;
    bool received_event = false;
    int32_t retry_after = 0;
    std::string error_message;
};

struct HttpStreamExchange::HttpAttempt {
    HttpAttempt(transport::StreamTimeoutPolicy timeouts, std::string delimiter)
        : watchdog(timeouts), framer(std::move(delimiter)) {}

    cpr::Response response;
    std::string body_capture;
    /// The status line seen while streaming; events of an error body are not
    /// parsed.
    int streamed_status = 0;
    std::optional<std::string> refusal;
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
    bool output_emitted = false;
    /// Tracks what the attempt delivered: the agent can retract the model's
    /// thinking on an attempt reset, but not answer text.
    transport::StreamOutputState output_state = transport::StreamOutputState::None;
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
};

// ---------------------------------------------------------------------------
// Exchange
// ---------------------------------------------------------------------------

HttpStreamExchange::HttpStreamExchange(StreamExchangeContext context, WireRequest wire,
                                       Callback callback)
    : context_(std::move(context))
    , protocol_(std::move(wire.protocol))
    , payload_(std::move(wire.payload))
    , delimiter_(std::move(wire.delimiter))
    , url_(std::move(wire.url))
    , headers_(std::move(wire.headers))
    , request_(std::move(wire.request))
    , auth_(std::move(wire.auth))
    , callback_(std::move(callback))
    , timeouts_(context_.configured.timeouts == transport::StreamTimeoutPolicy{}
                    ? protocol_->stream_timeouts() : context_.configured.timeouts)
    , retries_(context_.configured.retries == transport::RetryPolicy{}
                   ? protocol_->stream_retry_policy() : context_.configured.retries) {}

HttpStreamExchange::~HttpStreamExchange() = default;

bool HttpStreamExchange::cancelled() const noexcept {
    return context_.cancelled.load(std::memory_order_acquire);
}

void HttpStreamExchange::run() {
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

void HttpStreamExchange::abandon_websocket() {
    if (protocol_->supports_websocket_transport()) {
        protocol_->abandon_websocket_request(request_);
    }
}

void HttpStreamExchange::read_auth() {
    if (context_.credentials) {
        auth_ = context_.credentials->get_auth();
        request_.auth_properties = auth_.properties;
    }
}

void HttpStreamExchange::prepare_http_headers() {
    headers_ = protocol_->build_headers(auth_);
    headers_["Accept"] = "text/event-stream";
    protocol_->prepare_headers(headers_, request_, context_.base_url);
    url_ = core::utils::uri::append_query_params(
        protocol_->build_url(context_.base_url, request_.model), auth_.query_params);
}

void HttpStreamExchange::emit_retry_reset(const transport::RetrySchedule& retry,
                                          std::string_view reason) {
    callback_(StreamChunk::make_attempt_reset(std::format(
        "[{} retrying after {} ({}/{})]",
        protocol_->name(), reason, retry.attempt, retry.max_retries)));
}

void HttpStreamExchange::enrich_rate_limit(const cpr::Header& request_headers,
                                           const protocols::HttpResponse& response) {
    try {
        protocol_->enrich_rate_limit(context_.base_url, request_headers, response);
    } catch (const std::exception& e) {
        core::logging::warn("Protocol '{}' rate-limit enrichment failed: {}",
                            protocol_->name(), e.what());
    } catch (...) {
        core::logging::warn("Protocol '{}' rate-limit enrichment failed: unknown exception",
                            protocol_->name());
    }
}

void HttpStreamExchange::observe_turn(protocols::ParseResult& parsed) {
    // The endpoint named the routing token of the turn: the next request of
    // the same turn carries it back. The protocol that understands the token
    // decides where it lives.
    if (!parsed.turn_state.empty()) protocol_->observe_turn_state(request_, parsed.turn_state);
    settle_open_turn(parsed, context_.continue_open_turns);
}

// ---------------------------------------------------------------------------
// WebSocket lane
// ---------------------------------------------------------------------------

bool HttpStreamExchange::stream_over_websocket() {
    transport::RetryController retries(retries_);
    // A socket kept open between requests may have been closed by the server
    // meanwhile. codex-rs checks is_closed() and opens a new one before
    // sending (client.rs websocket_connection); a close that only surfaces on
    // use gets the same single fresh connection here, without spending a
    // retry.
    bool reconnected_stale_socket = false;
    while (true) {
        auto target = websocket_target();
        if (!target) return false;
        auto frame = std::move(target->frame);
        auto step = WebSocketStep::UseHttp;
        while (!frame.payload.empty()) {
            auto attempt = attempt_websocket(*target, frame);
            step = settle_websocket_attempt(attempt, *target, frame, retries,
                                            reconnected_stale_socket);
            if (step != WebSocketStep::NextFrame) break;
        }
        if (step == WebSocketStep::Finished) return true;
        if (step != WebSocketStep::Reconnect) return false;
    }
}

std::optional<HttpStreamExchange::WebSocketTarget> HttpStreamExchange::websocket_target() {
    try {
        WebSocketTarget target;
        target.url = protocol_->build_websocket_url(context_.base_url, request_.model);
        if (target.url.empty() || !transport::CurlWebSocketTransport::runtime_supports_url(target.url)) {
            return std::nullopt;
        }
        target.headers = protocol_->build_headers(auth_);
        protocol_->prepare_websocket_headers(target.headers, request_, context_.base_url);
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

HttpStreamExchange::WebSocketAttempt HttpStreamExchange::attempt_websocket(
    const WebSocketTarget& target, const protocols::WebSocketRequestFrame& frame) {
    WebSocketAttempt attempt;
    auto& client = context_.websocket.client();
    context_.report_usage(TokenUsage{});
    attempt.result = client.stream_text(
        target.url, target.connection_key, target.headers, frame.payload,
        [&](std::string_view event) {
            attempt.received_event = true;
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
                attempt.error_message = std::move(parsed.stream_error_message);
                return end_failed_generation();
            }
            if (!frame.suppress_output) {
                if (parsed.prompt_tokens > 0 || parsed.completion_tokens > 0) {
                    context_.report_usage(token_usage_from(parsed));
                }
                for (const auto& chunk : parsed.chunks) {
                    attempt.output_emitted |= !chunk.content.empty()
                        || !chunk.reasoning_content.empty() || !chunk.tools.empty()
                        || !chunk.continuation_items.empty();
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
    return attempt;
}

HttpStreamExchange::WebSocketStep HttpStreamExchange::settle_websocket_attempt(
    WebSocketAttempt& attempt, const WebSocketTarget& target,
    protocols::WebSocketRequestFrame& frame, transport::RetryController& retries,
    bool& reconnected_stale_socket) {
    using Status = transport::WebSocketStreamResult::Status;
    const auto& result = attempt.result;
    if (result.status == Status::Busy) {
        // Re-entered from inside this transport's own callback; the outer
        // stream owns the socket. Nothing was sent, so this request goes over
        // HTTPS and the transport stays enabled.
        abandon_websocket();
        protocol_ = protocol_->clone();
        return WebSocketStep::UseHttp;
    }
    protocol_->observe_response_headers(result.response_headers, request_);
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
    if (result.status == Status::Aborted && !attempt.stream_error) {
        // reset_conversation_state() ran while this was in flight. The
        // response belongs to discarded state: committing it would chain the
        // new conversation onto it, and retrying it would resend history the
        // owner has already replaced.
        abandon_websocket();
        callback_(StreamChunk::make_error(
            "\n[WebSocket stream was reset before the response completed]"));
        return WebSocketStep::Finished;
    }
    if (result.completed() && !attempt.stream_error) {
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
    abandon_websocket();
    if (result.connection_reused && !attempt.received_event && !attempt.stream_error
        && result.status == Status::StreamFailed && !reconnected_stale_socket) {
        core::logging::debug("[WebSocket] Reused connection failed before any event ({}); reconnecting",
                             result.message);
        reconnected_stale_socket = true;
        protocol_ = protocol_->clone();
        return WebSocketStep::Reconnect;
    }
    if (result.http_status == 401 && !attempted_auth_recovery_ && context_.credentials) {
        attempted_auth_recovery_ = true;
        if (context_.credentials->refresh_on_auth_failure()) {
            read_auth();
            protocol_ = protocol_->clone();
            return WebSocketStep::Reconnect;
        }
    }
    if (attempt.error_message.empty()) attempt.error_message = result.message;
    const int32_t retry_after =
        std::max(attempt.retry_after, transport::retry_after_seconds(result.response_headers));
    const bool veto = transport::retry_vetoed(result.response_headers);
    if (veto || (attempt.stream_error && !attempt.retryable)) {
        callback_(StreamChunk::make_error("\n[WebSocket stream failed: " + attempt.error_message + "]"));
        return WebSocketStep::Finished;
    }
    // A server deadline too far off to wait for ends the request on either
    // transport, as it does over HTTPS.
    if (retries.exceeds_server_delay_limit(std::chrono::seconds(retry_after))) {
        callback_(StreamChunk::make_error(std::format(
            "\n[WebSocket stream failed: {} (retry after {} s)]", attempt.error_message, retry_after)));
        return WebSocketStep::Finished;
    }
    // A warmup that failed while streaming, or an unsupported handshake, goes
    // directly to HTTP: no generated model output has been committed. A
    // failed connection is transient like a failed stream — codex-rs retries
    // ConnectionFailed with backoff before it falls back — so one refused
    // handshake must not disable the transport for the provider's whole
    // lifetime.
    const bool connect_failed = result.status == Status::ConnectFailed;
    if ((result.request_sent && !frame.suppress_output) || connect_failed) {
        // A WebSocket response is committed server-side: the endpoint keeps
        // serving it after the socket drops, so any delivered output blocks a
        // restart here.
        const auto retry = retries.schedule(
            !attempt.stream_error || attempt.retryable,
            attempt.output_emitted ? transport::StreamOutputState::Visible
                                   : transport::StreamOutputState::None,
            std::chrono::seconds(retry_after));
        if (retry) {
            emit_retry_reset(*retry, "a WebSocket failure");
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
            callback_(StreamChunk::make_error("\n[WebSocket stream failed: " + attempt.error_message + "]"));
            return WebSocketStep::Finished;
        }
        callback_(StreamChunk::make_attempt_reset("[WebSocket retries exhausted; continuing over HTTPS]"));
    }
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

void HttpStreamExchange::stream_over_http() {
    transport::RetryController retries(retries_);
    // Cleared once the server rejects an encoded body, so it is resent plain.
    bool encode_body = true;
    int protocol_rebuilds = 0;
    while (true) {
        auto attempt = attempt_http(encode_body);
        if (attempt.refusal) {
            callback_(StreamChunk::make_error("\n[" + *attempt.refusal + "]"));
            callback_(StreamChunk::make_final());
            return;
        }
        if (cancelled()) {
            if (!attempt.done_signalled) callback_(StreamChunk::make_final());
            return;
        }
        if (settle_http_attempt(attempt, retries, encode_body, protocol_rebuilds) == HttpStep::Stop) {
            return;
        }
    }
}

HttpStreamExchange::HttpAttempt HttpStreamExchange::attempt_http(bool encode_body) {
    HttpAttempt attempt(timeouts_, delimiter_);

    // Only the wire bytes change; `payload_` stays the retry source.
    if (encode_body) attempt.encoded_body = protocol_->encode_request_body(payload_, url_);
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
    const auto connections = context_.egress.connections(url_);
    cpr::Session session;
    connections.attach(session);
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

    if (auto refusal = context_.egress.admit(session)) {
        attempt.refusal = std::move(refusal);
        return attempt;
    }
    attempt.response = session.Post();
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
    return attempt;
}

void HttpStreamExchange::forward_http_event(std::string_view event, HttpAttempt& attempt) {
    if (event.empty() || attempt.streamed_status >= 400) return;
    protocols::ParseResult result = protocol_->parse_event(event);
    observe_turn(result);
    // The endpoint's handle for the response it is serving: a cancel can
    // name it.
    context_.interrupts.observe_response(result.response_id);

    attempt.stream_started = attempt.stream_started || result.stream_started;
    if (!result.stop_reason.empty()) {
        // The provider closed the attempt with this reason: a stream that
        // ends after it lost its terminal event, not its answer.
        attempt.finish_reason = result.stop_reason;
    }
    if (result.stream_error) {
        attempt.stream_error_seen = true;
        attempt.stream_error_retryable = result.retryable_stream_error;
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
        if (!chunk.content.empty() || !chunk.reasoning_content.empty() || !chunk.tools.empty()) {
            attempt.output_emitted = true;
        }
        // Answer text and tool calls cannot be taken back, so a retry would
        // duplicate them. The model's thinking can: the attempt reset drops
        // it. A cut stream during the thinking phase is therefore replayable,
        // exactly as Qwen Code replays it when a gateway closes a long-lived
        // SSE connection mid-thinking.
        if (!chunk.content.empty() || !chunk.tools.empty()) {
            attempt.output_state = transport::StreamOutputState::Visible;
        } else if (!chunk.reasoning_content.empty()
                   && attempt.output_state == transport::StreamOutputState::None) {
            attempt.output_state = transport::StreamOutputState::ThinkingOnly;
        }
        callback_(chunk);
        if (chunk.is_final) has_terminal_chunk = true;
    }

    if (has_terminal_chunk) {
        attempt.done_signalled = true;
        return;
    }
    if (result.done) {
        attempt.done_signalled = true;
        callback_(final_chunk_of(result));
    }
}

HttpStreamExchange::HttpStep HttpStreamExchange::settle_http_attempt(
    HttpAttempt& attempt, transport::RetryController& retries,
    bool& encode_body, int& protocol_rebuilds) {
    if (!attempt.done_signalled) {
        // Some providers close the stream without a trailing delimiter. Parse
        // any non-whitespace remainder as one final event.
        const std::string_view remainder = attempt.framer.remainder();
        if (remainder.find_first_not_of(" \t\r\n") != std::string_view::npos) {
            forward_http_event(remainder, attempt);
        }
    }
    const auto& r = attempt.response;
    const std::string_view response_body = attempt.body();
    if (r.status_code != 200) {
        core::logging::debug("[HTTP] Response status={}, body={}", r.status_code,
                             response_body.substr(0, 500));
    }

    // Fire the response lifecycle hook. Protocols use this to extract
    // rate-limit headers, update metrics, or prepare any per-response state.
    // Preserve the historical empty body for successful streaming responses;
    // the bounded callback capture exists only to recover diagnostic bodies
    // that CPR otherwise drops on HTTP failures.
    const std::string_view lifecycle_body =
        r.status_code == 200 ? std::string_view(r.text) : response_body;
    const protocols::HttpResponse http_resp{static_cast<int>(r.status_code), lifecycle_body, r.header};
    protocol_->observe_response_headers(r.header, request_);
    protocol_->on_response(http_resp);

    if (auto step = resend_rejected_request(attempt, http_resp, encode_body, protocol_rebuilds)) {
        return *step;
    }
    if (auto step = settle_stream_failure(attempt, retries)) return *step;

    const bool transport_failed =
        (attempt.timed_out() || r.error.code != cpr::ErrorCode::OK) && !attempt.done_signalled;
    if (const auto retry = retries.schedule(transport_failed && !transport::retry_vetoed(r.header),
                                            attempt.output_state)) {
        const std::string_view timeout_label =
            transport::timeout_log_label(attempt.watchdog.timeout_kind());
        core::logging::warn("[HTTP] Retrying transport failure '{}' attempt={}/{}",
                            timeout_label.empty() ? std::string_view(r.error.message) : timeout_label,
                            retry->attempt, retry->max_retries);
        emit_retry_reset(*retry, "a transport failure");
        return prepare_retry(*retry);
    }

    if (auto step = recover_authentication(attempt, response_body)) return *step;

    // Protocols own status-code semantics (including permanent quota failures
    // that deliberately bypass retries).
    if (const auto retry = retries.schedule(
            protocol_->is_retryable(http_resp), attempt.output_state,
            std::chrono::seconds(protocol_->last_rate_limit().retry_after))) {
        emit_retry_reset(*retry, std::format("HTTP {}", r.status_code));
        return prepare_retry(*retry);
    }

    report_http_outcome(attempt, http_resp, transport_failed);
    return HttpStep::Stop;
}

std::optional<HttpStreamExchange::HttpStep> HttpStreamExchange::resend_rejected_request(
    const HttpAttempt& attempt, const protocols::HttpResponse& response,
    bool& encode_body, int& protocol_rebuilds) {
    if (attempt.output_emitted) return std::nullopt;
    if (attempt.encoded_body && protocol_->rejects_encoded_body(response)) {
        core::logging::warn("[HTTP] {} rejected the {} request body (HTTP {}); resending it unencoded",
                            protocol_->name(), attempt.encoded_body->content_encoding,
                            response.status_code);
        encode_body = false;
        return HttpStep::Again;
    }
    if (response.status_code != 200 && protocol_rebuilds < kMaxProtocolRebuilds
        && protocol_->rebuilds_after_rejection(response)) {
        ++protocol_rebuilds;
        core::logging::info("[HTTP] {} rebuilt a request the server rejected (HTTP {}); sending it again",
                            protocol_->name(), response.status_code);
        // The protocol may have dropped something the server refused. The
        // client is told what the rebuilt request no longer carries.
        for (const auto& notice : protocol_->rejection_notice()) callback_(notice);
        return resend_rebuilt_request();
    }
    return std::nullopt;
}

std::optional<HttpStreamExchange::HttpStep> HttpStreamExchange::settle_stream_failure(
    const HttpAttempt& attempt, transport::RetryController& retries) {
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
    const auto rate_limit_info = protocol_->last_rate_limit();
    if (const auto retry = retries.schedule(
            retryable, attempt.output_state,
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
                                                            : "a generation failure");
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
    failure.transport_cut = incomplete_required_stream && !answer_closed
        && attempt.output_state == transport::StreamOutputState::Visible;
    callback_(std::move(failure));
    return HttpStep::Stop;
}

std::optional<HttpStreamExchange::HttpStep> HttpStreamExchange::recover_authentication(
    const HttpAttempt& attempt, std::string_view response_body) {
    // One forced credential refresh on auth failures (OAuth providers).
    const auto status = attempt.response.status_code;
    const bool oauth_revoked_403 = status == 403
        && response_body.find("OAuth token has been revoked") != std::string_view::npos;
    if ((status != 401 && !oauth_revoked_403) || attempted_auth_recovery_ || !context_.credentials) {
        return std::nullopt;
    }
    attempted_auth_recovery_ = true;
    try {
        if (!context_.credentials->refresh_on_auth_failure()) return std::nullopt;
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

void HttpStreamExchange::report_http_outcome(const HttpAttempt& attempt,
                                             const protocols::HttpResponse& response,
                                             bool transport_failed) {
    enrich_rate_limit(headers_, response);
    // Cached for the status bar.
    context_.report_rate_limit(protocol_->last_rate_limit());

    const auto& r = attempt.response;
    if (transport_failed) {
        const std::string_view timeout_message =
            transport::timeout_user_message(attempt.watchdog.timeout_kind());
        const std::string transport_message =
            timeout_message.empty() ? r.error.message : std::string(timeout_message);
        core::logging::error("[HTTP] Connection error: {}", transport_message);
        callback_(StreamChunk::make_error(
            "\n[Error connecting to " + url_ + ": " + transport_message + "]"));
    } else if (r.status_code != 200) {
        core::logging::error("[HTTP] Error status={} url={}", r.status_code, url_);
        auto failure = StreamChunk::make_error("\n" + protocol_->format_error_message(response));
        failure.context_overflow = protocol_->is_context_overflow(response);
        callback_(std::move(failure));
    } else if (!attempt.done_signalled) {
        callback_(StreamChunk::make_final());
    }
}

HttpStreamExchange::HttpStep HttpStreamExchange::prepare_retry(const transport::RetrySchedule& retry) {
    if (!transport::wait_for_retry(retry.delay, context_.cancelled)) {
        callback_(StreamChunk::make_final());
        return HttpStep::Stop;
    }
    protocol_->reset_attempt_state();
    prepare_http_headers();
    return HttpStep::Again;
}

HttpStreamExchange::HttpStep HttpStreamExchange::resend_rebuilt_request() {
    protocol_->reset_attempt_state();
    payload_ = protocol_->serialize(request_);
    prepare_http_headers();
    if (cancelled()) {
        callback_(StreamChunk::make_final());
        return HttpStep::Stop;
    }
    return HttpStep::Again;
}

} // namespace core::llm
