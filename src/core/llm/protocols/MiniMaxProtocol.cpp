#include "MiniMaxProtocol.hpp"
#include "MiniMaxImage.hpp"
#include "MiniMaxPromptCache.hpp"
#include "SseUtils.hpp"
#include "../MiniMaxModelTraits.hpp"
#include "../catalog/MiniMaxModelCatalogProvider.hpp"
#include "../ReasoningEffortResolution.hpp"
#include "../transport/HttpHeaderUtils.hpp"
#include "../providers/MiniMaxRequestBudget.hpp"
#include "core/auth/MiniMaxClientIdentity.hpp"
#include "core/logging/Logger.hpp"
#include "core/utils/DetachedWorkTracker.hpp"
#include "core/utils/JsonUtils.hpp"
#include "core/utils/StringUtils.hpp"
#include <simdjson.h>
#include <algorithm>
#include <stdexcept>
#include <charconv>
#include <future>
#include <memory>
#include <thread>
#include <limits>

namespace core::llm::protocols {
namespace {

struct MiniMaxError {
    int code = 0;
    std::string message;
};

int positive_code(std::string_view text) {
    int code = 0;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), code);
    return ec == std::errc{} && end == text.data() + text.size() && code > 0 ? code : 0;
}

MiniMaxError parse_error(std::string_view body) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded(body);
    simdjson::dom::element doc;
    MiniMaxError error;
    if (parser.parse(padded).get(doc) != simdjson::SUCCESS) return error;
    simdjson::dom::element node;
    if (doc["error"].get(node) != simdjson::SUCCESS) node = doc;
    const auto code_from = [](simdjson::dom::element node, std::string_view key) {
        int64_t numeric = 0;
        if (node[key].get(numeric) == simdjson::SUCCESS) {
            return numeric > 0 && numeric <= std::numeric_limits<int>::max() ? static_cast<int>(numeric) : 0;
        }
        std::string_view text;
        if (node[key].get(text) == simdjson::SUCCESS) {
            return positive_code(text);
        }
        return 0;
    };
    error.code = code_from(node, "code");
    std::string_view message;
    if (node["message"].get(message) == simdjson::SUCCESS) error.message = message;
    simdjson::dom::element base;
    if (doc["base_resp"].get(base) == simdjson::SUCCESS) {
        if (const int code = code_from(base, "status_code"); code > 0) {
            error.code = code;
            if (base["status_msg"].get(message) == simdjson::SUCCESS) error.message = message;
        }
    }
    // Messages errors sometimes embed the business code in the message.
    if (!error.code && error.message.ends_with(')')) {
        const auto open = error.message.rfind('(');
        if (open != std::string::npos) {
            error.code = positive_code(std::string_view(error.message).substr(
                open + 1, error.message.size() - open - 2));
        }
    }
    return error;
}
/// The M Plan's own limits: its quota ran out (2056, 2067), or its request
/// rate did (2062). Both lift at a reset, so they are rate limits.
bool plan_limit(int code) {
    return code == 2056 || code == 2067 || code == 2062;
}
bool transient(int code) {
    return code == 1000 || code == 1001 || code == 1002 || code == 1024
        || code == 1033 || code == 1041 || code == 1045 || code == 2045
        || code == 2046 || code == 2047 || code == 2062 || code == 2064 || code == 2066;
}
std::string_view guidance(int code, int http_status) {
    switch (code) {
    case 1004: case 2049: return "Check your MiniMax key and account region.";
    case 2056: case 2067: return "M Plan usage exhausted; wait for reset or manage your plan/credits.";
    case 2057: return "Use your M Plan Subscription Key, not a pay-as-you-go API key.";
    case 2061: case 2068: return "This model is not included in your plan.";
    case 2062: return "M Plan request rate limited; reduce request frequency or concurrency.";
    case 2069: return "This model was retired; select an available MiniMax model.";
    case 2022: return "This model does not exist or is not available to this key.";
    case 1008: case 2053: return "MiniMax balance or credits are insufficient.";
    case 1026: return "MiniMax's content filter rejected the input; rephrase the request.";
    case 1027: return "MiniMax's content filter rejected the output; rephrase the request.";
    case 1039: return "MiniMax token limit reached; retry shortly or compact the conversation.";
    case 1042: return "The input contains too many invisible or illegal characters.";
    case 1046: return "MiniMax rejected an identity claim in the prompt.";
    case 2013: case 2014: return "MiniMax rejected the request parameters.";
    default: break;
    }
    if (http_status == 401 || http_status == 403) {
        return "MiniMax rejected the key; run `filo --auth minimax` to replace it.";
    }
    return {};
}

/// Only an effort the model accepts reaches the wire, and a short output
/// budget lowers it so thinking cannot consume the whole answer (see
/// minimax_effort_ceiling).
std::string budgeted_effort(const std::vector<std::string>& supported, std::string effort,
                            std::optional<int> max_tokens) {
    if (std::ranges::find(supported, effort) == supported.end()) effort = "max";
    if (!max_tokens) return effort;
    const auto ceiling = minimax_effort_ceiling(*max_tokens);
    const auto rank = [&](std::string_view value) {
        return std::ranges::find(supported, value) - supported.begin();
    };
    return !ceiling.empty() && rank(ceiling) < rank(effort) ? std::string(ceiling) : effort;
}

} // namespace

int minimax_error_code(std::string_view body) {
    try { return parse_error(body).code; } catch (...) { return 0; }
}

std::string describe_minimax_error(int http_status, std::string_view body) {
    MiniMaxError error;
    try { error = parse_error(body); } catch (...) {}
    std::string message = "MiniMax error " + std::to_string(error.code ? error.code : http_status);
    if (const auto hint = guidance(error.code, http_status); !hint.empty()) message += ": " + std::string(hint);
    if (!error.message.empty()) message += " " + error.message;
    return message;
}

MiniMaxProtocol::MiniMaxProtocol(bool subscription,
                               std::shared_ptr<IMiniMaxUsageSource> usage, int context_window)
    // MiniMax speaks Anthropic's shape but has no Anthropic server tools, so
    // it offers no advisor capability.
    : AnthropicProtocol(kMiniMaxOutputLimit, nullptr), context_window_(context_window), subscription_(subscription),
      usage_(usage ? std::move(usage) : make_minimax_usage_source()) {
    // 0 keeps each model's working default. The explicit choices are the
    // windows MiniMax Code offers.
    if (context_window_ != 0 && !is_minimax_context_window_choice(context_window_)) {
        throw std::invalid_argument("MiniMax context_window must be 400000, 512000 or 1000000.");
    }
}

std::string MiniMaxProtocol::model_id(std::string_view model) const { return canonical_minimax_model(model); }

void MiniMaxProtocol::prepare_request(ChatRequest& req) {
    req.model = model_id(req.model);
    const auto info = minimax_model_info(req.model);
    if (!info || (subscription_ && !is_minimax_plan_model(req.model))) {
        throw std::invalid_argument("Select a supported MiniMax model for this provider.");
    }
    quota_model_ = req.model;
    // JSON-object callers (reader, review) instruct and validate JSON
    // themselves, as with every other Messages endpoint. A schema is a
    // guarantee MiniMax does not document, so it is refused rather than faked.
    if (req.response_format.type == ResponseFormat::Type::JsonSchema) {
        throw std::invalid_argument("MiniMax does not support JSON-schema output; use JSON-object output and validate it.");
    }
    prepare_minimax_images(req);
    req.max_tokens = std::clamp(req.max_tokens.value_or(kMiniMaxOutputLimit), 1, kMiniMaxOutputLimit);
}

void MiniMaxProtocol::prepare_context(ChatRequest& req, std::string_view base_url,
                                     const core::auth::AuthInfo& auth,
                                     const std::function<bool()>& cancelled,
                                     const ProtocolRequester& requester) {
    // Exact counting pays for its extra round trip only for large histories.
    // The request goes to the same configured endpoint, with no redirect or
    // cross-origin fallback. Failure retains the conservative local budget.
    if (cancelled && cancelled()) return;
    const int selected = minimax_working_context_window(req.model, context_window_);
    const int context_window = req.catalog_context_window && *req.catalog_context_window > 0
        ? std::min(selected, *req.catalog_context_window) : selected;
    std::size_t counted = 0;
    if (providers::MiniMaxRequestBudget::estimate_request(req) >= static_cast<std::size_t>(context_window / 3)) {
        try {
            // Request-only tool flags are refused by the count endpoint.
            const auto payload = serialize_payload(req, /*eager_tool_input=*/false);
            simdjson::dom::parser parser;
            simdjson::padded_string padded(payload);
            simdjson::dom::object document;
            if (parser.parse(padded).get_object().get(document) != simdjson::SUCCESS) throw std::runtime_error("Invalid token-count request");
            std::string body = "{";
            for (const auto field : document) {
                // MiniMax Code counts with the request's own thinking and tool
                // choice (`messages-count-tokens-payload.ts`).
                if (field.key != "model" && field.key != "messages" && field.key != "system" && field.key != "tools"
                    && field.key != "thinking" && field.key != "tool_choice") continue;
                if (body.size() > 1) body += ',';
                body += '"' + std::string(field.key) + "\":" + simdjson::to_string(field.value);
            }
            body += '}';
            auto headers = build_headers(auth);
            prepare_headers(headers, req, base_url);
            // The provider performs the request, so the count is decided like
            // every other request this call makes. Without one the local
            // estimate below is used.
            if (requester) {
                const auto response = requester(protocols::ProtocolRequest{
                    .url = build_url(base_url, req.model) + "/count_tokens",
                    .headers = headers,
                    .body = std::move(body),
                    .timeout = std::chrono::milliseconds{3000},
                    .connect_timeout = std::chrono::milliseconds{500},
                    .max_response_bytes = 16 * 1024,
                });
                if (response.status_code == 200 && response.error.empty()) {
                    simdjson::padded_string result(response.body);
                    simdjson::dom::element value;
                    int64_t tokens = 0;
                    if (parser.parse(result).get(value) == simdjson::SUCCESS
                        && value["input_tokens"].get(tokens) == simdjson::SUCCESS && tokens > 0) {
                        counted = static_cast<std::size_t>(tokens);
                    } else {
                        core::logging::warn(
                            "[MiniMax] Token count response lacked positive input_tokens; using local estimate");
                    }
                } else if (!response.error.empty()) {
                    core::logging::warn(
                        "[MiniMax] Token count transport failed: {}; using local estimate",
                        response.error);
                } else if (const int code = minimax_error_code(response.body); code > 0) {
                    // Provider messages can echo request content. Log only the
                    // numeric diagnostics, never the response body.
                    core::logging::warn(
                        "[MiniMax] Token count failed (HTTP {}, error {}); using local estimate",
                        response.status_code, code);
                } else {
                    core::logging::warn(
                        "[MiniMax] Token count failed (HTTP {}); using local estimate",
                        response.status_code);
                }
            }
        } catch (...) {
            core::logging::warn(
                "[MiniMax] Token counting raised an exception; using local estimate");
        }
    }
    if (cancelled && cancelled()) return;
    // Apply the budget once: exact counts must be able to admit histories that
    // the fallback estimate overstates and restore the requested output room.
    providers::MiniMaxRequestBudget::prepare(req, context_window, counted);
}

std::string MiniMaxProtocol::serialize(const ChatRequest& req) const {
    return serialize_payload(req, /*eager_tool_input=*/true);
}

std::string MiniMaxProtocol::serialize_payload(const ChatRequest& req, bool eager_tool_input) const {
    const auto info = minimax_model_info(req.model);
    if (!info) throw std::invalid_argument("Unknown MiniMax model policy.");
    AnthropicSerializationOptions options;
    // MiniMax Code streams tool arguments as generated (pi-ai
    // `supportsEagerToolInputStreaming`, on for MiniMax).
    options.eager_tool_input = eager_tool_input;
    options.image_urls = true;
    // DeepSeek-Flash takes text and images only; the serializer turns a video
    // part into a note instead of a block.
    options.videos = info->supports(ModelCapability::VideoInput);
    options.max_inline_video_bytes = kMiniMaxVideoMaxBytes;
    options.extra_fields = [&](std::string& payload, const ChatRequest& request) {
        if (info->wire.thinking_always_on) {
            const auto configured = core::utils::str::to_lower_ascii_copy(
                core::utils::str::trim_ascii_copy(request.effort));
            // No selection uses the catalog default as MiniMax Code does: M4
            // sends its `default_effort` (max) explicitly, while Flash's
            // `default` sends no output_config and leaves it to the server.
            // A short output budget still caps either.
            const bool unselected = configured.empty() || configured == "auto" || configured == "default";
            const auto& catalog_default = info->reasoning.catalog_default_effort;
            const bool server_default = unselected && !catalog_default;
            const auto effective = server_default
                ? std::string(request.max_tokens ? minimax_effort_ceiling(*request.max_tokens) : std::string_view{})
                : budgeted_effort(info->reasoning.supported_efforts,
                                  unselected ? *catalog_default
                                             : resolve_reasoning_effort(configured, info->reasoning.effort).effective,
                                  request.max_tokens);
            payload += R"(,"thinking":{"type":"adaptive"})";
            if (!effective.empty()) {
                payload += R"(,"output_config":{"effort":")";
                payload += core::utils::escape_json_string(effective);
                payload += R"("})";
            }
        } else {
            // M3 has no effort levels. MiniMax Code starts it thinking; an
            // explicit off is the only selection that omits the field. A tiny
            // output budget still drops it, because thinking counts toward
            // max_tokens and can finish the turn before any answer text.
            const bool disabled = is_reasoning_off_effort(request.effort);
            const bool fits = !request.max_tokens
                || minimax_effort_ceiling(*request.max_tokens) != "low";
            if (!disabled && fits) payload += R"(,"thinking":{"type":"adaptive"})";
        }
    };
    auto payload = AnthropicSerializer::serialize(req, kMiniMaxOutputLimit, options);
    if (req.cache_prefix) add_minimax_cache_breakpoints(payload, req.request_local_messages);
    if (payload.size() > kMiniMaxRequestBodyLimit) throw std::invalid_argument("MiniMax request exceeds the 64 MiB body limit.");
    return payload;
}

cpr::Header MiniMaxProtocol::build_headers(const core::auth::AuthInfo& auth) const {
    auto headers = AnthropicProtocol::build_headers(auth);
    const auto key = transport::find_header(headers, "x-api-key");
    if (key && ((subscription_ && key->starts_with("sk-api-")) || (!subscription_ && key->starts_with("sk-cp-")))) {
        throw std::invalid_argument("MiniMax key type does not match this provider; select M Plan or API access explicitly.");
    }
    core::auth::minimax_code::apply_identity_headers(headers, {});
    return headers;
}

void MiniMaxProtocol::prepare_headers(cpr::Header& headers, const ChatRequest& request,
                                      std::string_view base_url) {
    if (!request.session_id.empty()) {
        headers[std::string(core::auth::minimax_code::kSessionIdHeader)] = request.session_id;
    }
    // The quota reading is shown after the reply, and an expired one costs a
    // 0.6-1 s round trip. Taken while the model generates, it no longer
    // delays the turn's tool calls.
    // Every attempt starts its own reading: a retry may come after up to 30 s
    // of backoff, and the reading must describe the reply it accompanies. The
    // worker is detached and reports through a promise, so a request that is
    // cancelled or fails never waits for the quota endpoint.
    if (subscription_ && usage_) {
        quota_prefetch_ = {};
        try {
            auto reading = std::make_shared<std::promise<std::optional<RateLimitInfo>>>();
            auto future = reading->get_future();
            std::thread(core::utils::DetachedWorkTracker::track(
                [reading, usage = usage_, base = std::string(base_url), headers,
                 model = quota_model_] {
                try {
                    reading->set_value(usage->read(base, headers, model));
                } catch (...) {
                    reading->set_exception(std::current_exception());
                }
            })).detach();
            quota_prefetch_ = std::move(future);
        } catch (...) { /* enrich_rate_limit reads it instead. */ }
    }
}

transport::RetryPolicy MiniMaxProtocol::stream_retry_policy() const noexcept {
    // Plan rate limits (2062), cluster load (2064) and 529 overloads recover on
    // the provider's clock: a 1 s base spends the whole budget inside the
    // window that refused the request. MiniMax Code 0.8.5 waits 5 s doubling
    // to 30 s, ten times, and gives the whole retry sequence five minutes of
    // wall clock (DEFAULT_LLM_RETRY_POLICY in llm-retry.ts): slow failing
    // attempts must not stretch the sequence without end.
    transport::RetryPolicy policy;
    policy.max_retries = 10;
    policy.initial_backoff = std::chrono::seconds(5);
    policy.maximum_backoff = std::chrono::seconds(30);
    policy.max_elapsed = std::chrono::seconds(300);
    return policy;
}
ReasoningCapabilities MiniMaxProtocol::reasoning_capabilities(std::string_view model) const noexcept {
    try { if (auto info = minimax_model_info(model)) return info->reasoning.effort; } catch (...) {}
    return {};
}

PromptCacheProfile MiniMaxProtocol::prompt_cache_profile(std::string_view model) const noexcept {
    try {
        // A live M4 request read its prefix after more than nine minutes;
        // MiniMax does not publish a lifetime and other models may differ.
        if (canonical_minimax_model(model) == kMiniMaxM4Model) {
            return PromptCacheProfile::estimated(std::chrono::minutes{9});
        }
    } catch (...) {
    }
    return ApiProtocolBase::prompt_cache_profile(model);
}

std::unique_ptr<ModelCatalogProvider> MiniMaxProtocol::model_catalog(std::string_view provider) const {
    return std::make_unique<MiniMaxModelCatalogProvider>(std::string(provider), subscription_, context_window_);
}
ParseResult MiniMaxProtocol::parse_event(std::string_view raw_event) {
    sse::ParsedEventView event;
    const bool parsed = sse::parse_event_payload(raw_event, event);
    if (parsed && event.event == "message_start") {
        saw_message_start_ = true;
    } else if (parsed && event.event.empty()) {
        // Some streams put the event name only in the JSON `type` field.
        simdjson::dom::parser parser;
        simdjson::padded_string padded(event.data);
        simdjson::dom::element doc;
        std::string_view type;
        if (parser.parse(padded).get(doc) == simdjson::SUCCESS
            && doc["type"].get(type) == simdjson::SUCCESS && type == "message_start") {
            saw_message_start_ = true;
        }
    }
    if (parsed
        && (event.event == "error" || event.data.find("\"error\"") != std::string_view::npos
            || event.data.find("\"base_resp\"") != std::string_view::npos)) {
        const auto error = parse_error(event.data);
        if (error.code) {
            ParseResult failed;
            failed.stream_error = true;
            failed.retryable_stream_error = transient(error.code);
            failed.rate_limit.is_rate_limited = plan_limit(error.code);
            failed.stream_error_message = format_error_message({400, event.data, {}});
            return failed;
        }
    }
    auto result = AnthropicProtocol::parse_event(raw_event);
    // MiniMax Code rejects a message that starts and stops without ever
    // reporting why. The initial empty reason would otherwise look like success.
    if (result.done && saw_message_start_ && result.stop_reason.empty() && !result.stream_error) {
        result.stream_error = true;
        result.retryable_stream_error = true;
        result.stream_error_message =
            "MiniMax stream ended without stop_reason; the reply was cut short.";
        result.done = false;
        result.chunks.clear();
    }
    return result;
}
std::unique_ptr<ApiProtocolBase> MiniMaxProtocol::clone() const {
    return std::make_unique<MiniMaxProtocol>(subscription_, usage_, context_window_);
}
void MiniMaxProtocol::on_response(const HttpResponse& response) {
    rate_limit_ = {};
    rate_limit_.is_rate_limited = response.status_code == 429
        || (response.status_code != 200 && plan_limit(minimax_error_code(response.body)));
    rate_limit_.retry_after = transport::retry_after_seconds(response.headers);
}
void MiniMaxProtocol::enrich_rate_limit(std::string_view base_url, const cpr::Header& headers,
                                      const HttpResponse&) {
    if (subscription_ && usage_) {
        try { if (auto snapshot = quota_prefetch_.valid() ? quota_prefetch_.get()
                                                          : usage_->read(base_url, headers, quota_model_)) {
            snapshot->is_rate_limited |= rate_limit_.is_rate_limited;
            snapshot->retry_after = rate_limit_.retry_after;
            rate_limit_ = std::move(*snapshot);
        } } catch (...) {}
    }
}
QuotaReading MiniMaxProtocol::refresh_rate_limit(std::string_view base_url, const cpr::Header& headers,
                                         std::string_view model) {
    if (!subscription_ || !usage_) return QuotaReading::Unavailable;
    auto snapshot = usage_->read(base_url, headers, model_id(model));
    if (!snapshot) return QuotaReading::Failed;
    rate_limit_ = std::move(*snapshot);
    return QuotaReading::Read;
}
std::string MiniMaxProtocol::format_error_message(const HttpResponse& response) const {
    return describe_minimax_error(response.status_code, response.body);
}
bool MiniMaxProtocol::is_retryable(const HttpResponse& response) const noexcept {
    if (transport::retry_vetoed(response.headers)) return false;
    try { const auto error = parse_error(response.body); if (error.code) return transient(error.code); } catch (...) { return false; }
    return response.status_code == 429 || response.status_code == 500 || response.status_code == 502
        || response.status_code == 503 || response.status_code == 504 || response.status_code == 529;
}
void MiniMaxProtocol::reset_state() {
    AnthropicProtocol::reset_state();
    rate_limit_ = {};
    saw_message_start_ = false;
}
} // namespace core::llm::protocols
