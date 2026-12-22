#include "MimoProtocol.hpp"

#include "../MimoModelTraits.hpp"
#include "../ReasoningEffortResolution.hpp"
#include "../StrictToolPolicy.hpp"
#include "core/logging/Logger.hpp"
#include "core/version/Version.hpp"
#include "../../utils/JsonUtils.hpp"

#include <simdjson.h>

namespace core::llm::protocols {
namespace {

/// The most base64 one recording or video may take.
constexpr std::uintmax_t kMaxBase64Bytes = 50ULL * 1024ULL * 1024ULL;

/// Gateway error payload: `{"error":{"code":…,"type":…,"message":…,"param":…}}`.
struct MimoGatewayError {
    std::string code;
    std::string type;
    std::string message;
    std::string param;

    [[nodiscard]] bool empty() const noexcept {
        return code.empty() && message.empty() && param.empty();
    }

    /// The OpenAI-compatible billing code MiMo Code treats as terminal.
    [[nodiscard]] bool quota_exhausted() const noexcept {
        return code == "insufficient_quota" || type == "insufficient_quota";
    }
};

[[nodiscard]] std::string field_to_string(simdjson::dom::element element) {
    std::string_view text;
    if (element.get(text) == simdjson::SUCCESS) return std::string(text);

    std::int64_t number = 0;
    if (element.get(number) == simdjson::SUCCESS) {
        return std::to_string(number);
    }
    return {};
}

[[nodiscard]] MimoGatewayError parse_gateway_error(std::string_view body) {
    MimoGatewayError parsed;
    if (body.empty()) return parsed;

    thread_local simdjson::dom::parser parser;
    const core::utils::json::ParserRetentionGuard parser_guard{parser};
    simdjson::padded_string padded(body);
    simdjson::dom::element document;
    if (parser.parse(padded).get(document) != simdjson::SUCCESS) return parsed;

    simdjson::dom::element error;
    if (document["error"].get(error) != simdjson::SUCCESS) {
        // Some gateway responses put the message at the top level.
        if (simdjson::dom::element message;
            document["message"].get(message) == simdjson::SUCCESS) {
            parsed.message = field_to_string(message);
        }
        return parsed;
    }

    if (simdjson::dom::element code; error["code"].get(code) == simdjson::SUCCESS) {
        parsed.code = field_to_string(code);
    }
    if (simdjson::dom::element type; error["type"].get(type) == simdjson::SUCCESS) {
        parsed.type = field_to_string(type);
    }
    if (simdjson::dom::element message;
        error["message"].get(message) == simdjson::SUCCESS) {
        parsed.message = field_to_string(message);
    }
    if (simdjson::dom::element param;
        error["param"].get(param) == simdjson::SUCCESS) {
        parsed.param = field_to_string(param);
    }
    return parsed;
}

/**
 * Compose the human-readable half of a gateway error.
 *
 * The gateway leaves `error.message` generic and puts the actionable reason in
 * `error.param`, so both are surfaced when they differ.
 */
[[nodiscard]] std::string describe(const MimoGatewayError& error) {
    std::string base(mimo_gateway_code_label(error.code));
    if (base.empty()) base = error.message;
    if (base.empty()) return error.param;
    if (!error.param.empty() && error.param != base) {
        return base + ": " + error.param;
    }
    return base;
}

/**
 * Whether a MiMo request should think.
 *
 * Precedence: the request's own effort, then a JSON-object helper call (reader,
 * review) that names none, then the provider's configured default. Off
 * spellings disable thinking; any other level leaves it on. Structured helper
 * calls default to off for the reason MiMo Code's web-search call does:
 * reasoning counts against `max_completion_tokens`, so their small budget
 * would be spent thinking and truncate the JSON the caller waits for.
 */
[[nodiscard]] bool thinking_enabled(const ChatRequest& req) {
    if (!req.effort.empty()) return !is_reasoning_off_effort(req.effort);
    return !req.response_format.is_structured();
}

} // namespace

std::string MimoProtocol::serialize(const ChatRequest& req) const {
    // Sampling is sent only when configured, so the gateway's own defaults
    // apply, as in MiMo Code since XiaomiMiMo/MiMo-Code#2799.
    Serializer::Options options = serializer_options();
    options.strict_tools = configured_strict_tool_dialect(
        ToolSchemaWire::OpenAI, req.model);
    // Prefix caching is automatic and a hit costs 1/120 of a miss, so the
    // per-turn state (goal, todos, facts) trails the conversation instead of
    // invalidating it from the top. MiMo's chat template renders a system
    // message at any position.
    options.system_prompt_layout = Serializer::SystemPromptLayout::DynamicTail;
    // The documented budget field; it includes reasoning tokens.
    options.max_tokens_field = "max_completion_tokens";
    // MiMo models are interleaved-reasoning models: the reference client
    // replays `reasoning_content` on every assistant message, present even
    // when empty. Omitting it on a follow-up turn is what a tool loop does,
    // so this is load-bearing for multi-step agent work.
    options.reasoning_content_policy =
        Serializer::ReasoningContentPolicy::EveryAssistant;
    options.reasoning_protocol = std::string(name());

    std::string payload = Serializer::serialize(req, options);
    if (payload.ends_with('}')) {
        payload.pop_back();
        // Thinking is on by default; only the opt-out goes on the wire.
        if (is_mimo_model(req.model)
            && !thinking_enabled(req)) {
            payload += R"(,"thinking":{"type":"disabled"})";
        }
        append_extra_fields(payload, req);
        if ((stream_usage_ || req.stream_include_usage) && req.stream) {
            payload += R"(,"stream_options":{"include_usage":true})";
        }
        payload += '}';
    }
    return payload;
}

AudioInputPolicy MimoProtocol::audio_input() const noexcept {
    // Audio understanding guide: a base64 recording is at most 50 MB.
    return {
        .formats = {AudioFormat::Wav, AudioFormat::Mp3, AudioFormat::Flac, AudioFormat::M4a,
                    AudioFormat::Ogg},
        .max_part_bytes = kMaxBase64Bytes / 4 * 3,
        .max_request_bytes = kMaxRequestAudioBytes,
    };
}

std::uintmax_t MimoProtocol::max_inline_video_bytes() const noexcept {
    return kMaxBase64Bytes / 4 * 3;
}

ReasoningCapabilities MimoProtocol::reasoning_capabilities(
    std::string_view model) const noexcept {
    if (!is_mimo_model(model)) return {};
    return ReasoningCapabilities(ReasoningCapability::ToggleOnly)
        | ReasoningCapability::Disable;
}

bool MimoProtocol::is_retryable(const HttpResponse& response) const noexcept {
    if (response.status_code == 429) {
        try {
            // A rate limit and an exhausted plan share HTTP 429; only the
            // billing code tells them apart.
            if (parse_gateway_error(response.body).quota_exhausted()) return false;
        } catch (...) {
            // An unreadable body cannot prove exhaustion; fall back to status.
        }
    }
    return OpenAIProtocol::is_retryable(response);
}

cpr::Header MimoProtocol::build_headers(
    const core::auth::AuthInfo& auth) const {
    cpr::Header headers = OpenAIProtocol::build_headers(auth);
    // The MiMo gateway attributes Token Plan traffic by client source, the
    // same value the reference MiMo Code client sends.
    headers["X-Mimo-Source"] = "mimocode-cli";
    headers["User-Agent"] = std::string(core::version::user_agent);
    return headers;
}

void MimoProtocol::prepare_headers(cpr::Header& headers,
                                   const ChatRequest& request,
                                   std::string_view base_url) {
    if (!request.session_id.empty()) headers["x-session-affinity"] = request.session_id;
    usage_prefetch_.drop();
    if (!usage_->available(base_url, headers)) return;
    usage_prefetch_.start([usage = usage_, base = std::string(base_url), headers] {
        return usage->read(base, headers);
    });
}

void MimoProtocol::on_response(const HttpResponse& response) {
    OpenAIProtocol::on_response(response);
    rate_limit_ = OpenAIProtocol::last_rate_limit();
}

void MimoProtocol::merge_usage(RateLimitInfo usage) {
    rate_limit_.usage_windows = std::move(usage.usage_windows);
    rate_limit_.subscription = std::move(usage.subscription);
    rate_limit_.subscription_ends_at = usage.subscription_ends_at;
    rate_limit_.is_rate_limited |= usage.is_rate_limited;
}

void MimoProtocol::enrich_rate_limit(std::string_view base_url,
                                     const cpr::Header& request_headers,
                                     const HttpResponse&) {
    if (!usage_->available(base_url, request_headers)) return;
    if (auto usage = usage_prefetch_.take([&] { return usage_->read(base_url, request_headers); })) {
        merge_usage(std::move(*usage));
    }
}

QuotaReading MimoProtocol::refresh_rate_limit(std::string_view base_url,
                                              const cpr::Header& request_headers,
                                              std::string_view) {
    if (!usage_->available(base_url, request_headers)) return QuotaReading::Unavailable;
    auto usage = usage_->read(base_url, request_headers);
    if (!usage) return QuotaReading::Failed;
    merge_usage(std::move(*usage));
    return QuotaReading::Read;
}

std::string MimoProtocol::format_error_message(
    const HttpResponse& response) const {
    const MimoGatewayError error = parse_gateway_error(response.body);
    const std::string detail = error.empty() ? std::string() : describe(error);

    switch (response.status_code) {
        case 400:
            // Moderation and risk-control blocks are reported as plain 400s;
            // the code is the only thing that tells them apart.
            if (!mimo_gateway_code_label(error.code).empty()) {
                return "[MiMo API Error 400: " + detail + "]";
            }
            // /models lists UltraSpeed on every plan key, but only the Pro
            // and Max tiers serve it; other keys get this 400.
            if (constexpr std::string_view kUnsupported = "Unsupported model ";
                error.message.starts_with(kUnsupported)
                && is_mimo_upper_tier_model(
                    std::string_view(error.message).substr(kUnsupported.size()))) {
                return "[MiMo API Error 400: " + detail
                       + ". The Token Plan serves this model only on the Pro "
                         "and Max tiers; pick mimo-v2.6-pro, upgrade the plan, "
                         "or use it through pay-as-you-go.]";
            }
            break;
        case 401:
            return "[MiMo API Error 401: Authentication failed. "
                   "For Token Plan, confirm the key begins with 'tp-' or 'ttp-' "
                   "and select the exact Base URL shown on its Token Plan page. "
                   "Token Plan and pay-as-you-go ('sk-') keys cannot be mixed. "
                   "Run `filo --auth xiaomi` to replace the saved key.]";
        case 402:
            return "[MiMo API Error 402: Payment required. "
                   + (detail.empty()
                          ? std::string("Your Token Plan quota may be exhausted; "
                                        "check https://platform.xiaomimimo.com.")
                          : detail)
                   + "]";
        case 403:
            return "[MiMo API Error 403: Permission denied. "
                   + (detail.empty()
                          ? std::string("This key may not have access to the "
                                        "requested model or regional gateway.")
                          : detail)
                   + "]";
        case 429:
            if (error.quota_exhausted()) {
                return "[MiMo API Error 429: Token Plan quota exhausted. "
                       "Top up or upgrade the plan at "
                       + mimo_platform_url() + "/console/plan-manage, or switch "
                       "to a pay-as-you-go provider.]";
            }
            return "[MiMo API Error 429: Rate limited or Token Plan quota "
                   "exhausted. "
                   + (detail.empty()
                          ? std::string("Wait and retry, or review plan usage at "
                                        "https://platform.xiaomimimo.com.")
                          : detail)
                   + "]";
        default:
            break;
    }

    if (!detail.empty()) {
        return "[MiMo API Error " + std::to_string(response.status_code)
               + ": " + detail + "]";
    }
    return OpenAIProtocol::format_error_message(response);
}

} // namespace core::llm::protocols
