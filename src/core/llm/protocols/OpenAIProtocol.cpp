#include "OpenAIProtocol.hpp"
#include "ProviderLimits.hpp"
#include "OpenAIUsage.hpp"
#include "SseUtils.hpp"
#include "core/utils/AsciiUtils.hpp"
#include "../Models.hpp"
#include "../OpenAIEndpointUtils.hpp"
#include "../StrictToolPolicy.hpp"
#include "../../logging/Logger.hpp"
#include "core/utils/TimeUtils.hpp"
#include "core/utils/JsonUtils.hpp"
#include <simdjson.h>
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <optional>

namespace core::llm::protocols {

namespace {

struct ReasoningFamily {
    std::string_view prefix;
    ReasoningCapabilities capabilities;
};

constexpr auto kEffort = ReasoningCapabilities{ReasoningCapability::Effort};

// Effort levels each OpenAI family accepts on the wire. The first matching
// prefix wins, so more specific prefixes come first. GPT-6 dropped `none` and
// `minimal`: the API answers 400 "Supported values are: 'low', 'medium',
// 'high', 'xhigh', and 'max'".
constexpr std::array kReasoningFamilies{
    ReasoningFamily{"gpt-5.6", kEffort | ReasoningCapability::XHighEffort
                                   | ReasoningCapability::MaxEffort
                                   | ReasoningCapability::Disable},
    ReasoningFamily{"gpt-5.", kEffort | ReasoningCapability::XHighEffort},
    ReasoningFamily{"gpt-5", kEffort | ReasoningCapability::MinimalEffort},
    ReasoningFamily{"gpt-6", kEffort | ReasoningCapability::XHighEffort
                                 | ReasoningCapability::MaxEffort},
    ReasoningFamily{"o1", kEffort},
    ReasoningFamily{"o3", kEffort},
    ReasoningFamily{"o4", kEffort},
};

} // namespace

ReasoningCapabilities openai_reasoning_capabilities(std::string_view model) noexcept {
    for (const auto& family : kReasoningFamilies) {
        if (core::utils::ascii::istarts_with(model, family.prefix)) {
            return family.capabilities;
        }
    }
    return {};
}

namespace {

[[nodiscard]] std::string lower_ascii(std::string_view value) {
    std::string lowered;
    lowered.reserve(value.size());
    for (const char ch : value) {
        lowered.push_back(static_cast<char>(
            std::tolower(static_cast<unsigned char>(ch))));
    }
    return lowered;
}

[[nodiscard]] std::optional<std::string_view>
find_header_case_insensitive(const cpr::Header& headers, std::string_view key) {
    if (const auto it = headers.find(std::string(key)); it != headers.end()) {
        return it->second;
    }

    const std::string key_lower = lower_ascii(key);
    for (const auto& [k, v] : headers) {
        if (k.size() != key_lower.size()) continue;
        bool equal = true;
        for (std::size_t i = 0; i < k.size(); ++i) {
            const char lhs = static_cast<char>(
                std::tolower(static_cast<unsigned char>(k[i])));
            if (lhs != key_lower[i]) {
                equal = false;
                break;
            }
        }
        if (equal) return v;
    }
    return std::nullopt;
}

[[nodiscard]] int32_t parse_int_header_case_insensitive(const cpr::Header& headers,
                                                        std::string_view key) noexcept {
    const auto value = find_header_case_insensitive(headers, key);
    if (!value.has_value() || value->empty()) return 0;
    try {
        return static_cast<int32_t>(std::stoi(std::string(*value)));
    } catch (...) {
        return 0;
    }
}

[[nodiscard]] RateLimitInfo parse_openai_compatible_rate_limit_headers(
    const cpr::Header& headers,
    int response_status_code) noexcept {
    RateLimitInfo info;

    info.requests_limit =
        parse_int_header_case_insensitive(headers, "x-ratelimit-limit-requests");
    info.requests_remaining =
        parse_int_header_case_insensitive(headers, "x-ratelimit-remaining-requests");
    if (auto r_reset = find_header_case_insensitive(headers, "x-ratelimit-reset-requests")) {
        info.requests_reset = core::utils::time::parse_timestamp_or_duration(*r_reset);
    }
    info.tokens_limit =
        parse_int_header_case_insensitive(headers, "x-ratelimit-limit-tokens");
    info.tokens_remaining =
        parse_int_header_case_insensitive(headers, "x-ratelimit-remaining-tokens");
    if (auto t_reset = find_header_case_insensitive(headers, "x-ratelimit-reset-tokens")) {
        info.tokens_reset = core::utils::time::parse_timestamp_or_duration(*t_reset);
    }
    info.retry_after = parse_int_header_case_insensitive(headers, "retry-after");
    info.is_rate_limited = (response_status_code == 429 || info.retry_after > 0);

    if (info.requests_limit > 0 && info.requests_remaining == 0 && !info.is_rate_limited) {
        info.requests_remaining = info.requests_limit;
    }
    if (info.tokens_limit > 0 && info.tokens_remaining == 0 && !info.is_rate_limited) {
        info.tokens_remaining = info.tokens_limit;
    }

    return info;
}

} // namespace

std::string normalize_openai_reasoning_effort(
    std::string_view requested,
    ReasoningCapabilities capabilities) {
    std::string effort = lower_ascii(requested);
    std::erase_if(effort, [](unsigned char ch) {
        return std::isspace(ch);
    });
    if (effort == "auto" || effort == "unset" || effort == "default") {
        return {};
    }
    if (effort == "off" || effort == "none" || effort == "disabled") {
        if (capabilities.supports(ReasoningCapability::Disable)) return "none";
        if (capabilities.supports(ReasoningCapability::MinimalEffort)) return "minimal";
        return {};
    }
    if (effort == "minimal") {
        return capabilities.supports(ReasoningCapability::MinimalEffort)
            ? "minimal"
            : "low";
    }
    if (effort == "low" || effort == "medium" || effort == "high") {
        return effort;
    }
    if (effort == "xhigh") {
        return capabilities.supports(ReasoningCapability::XHighEffort)
            ? "xhigh"
            : "high";
    }
    if (effort == "max") {
        if (capabilities.supports(ReasoningCapability::MaxEffort)) return "max";
        if (capabilities.supports(ReasoningCapability::XHighEffort)) return "xhigh";
        return "high";
    }
    // `ultra` is a client-side selection (Codex adds proactive delegation to
    // it), never a wire value: the API rejects it with "Invalid value: 'ultra'".
    if (effort == "ultra") {
        if (capabilities.supports(ReasoningCapability::MaxEffort)) return "max";
        if (capabilities.supports(ReasoningCapability::XHighEffort)) return "xhigh";
        return "high";
    }
    return {};
}

// ─────────────────────────────────────────────────────────────────────────────
// parse_openai_sse_chunk — shared pure parser for any OpenAI-compatible stream
// ─────────────────────────────────────────────────────────────────────────────

OpenAIChatChunk
parse_openai_sse_chunk(std::string_view json_str) {
    if (json_str.empty()) {
        return {};
    }

    thread_local simdjson::dom::parser parser;
    const core::utils::json::ParserRetentionGuard parser_guard{parser};
    simdjson::padded_string ps(json_str);
    simdjson::dom::element doc;
    if (parser.parse(ps).get(doc) != simdjson::SUCCESS) {
        return {};
    }

    simdjson::dom::array choices;
    if (doc["choices"].get(choices) != simdjson::SUCCESS) {
        return {};
    }
    std::string              content_str;
    std::vector<ToolCall>    tools;
    std::string              reasoning;
    std::string              finish_reason;

    for (simdjson::dom::element choice : choices) {
        // The provider states the finish reason with the chunk that closes
        // the attempt. Read it before the delta: the closing chunk often
        // carries an empty delta.
        std::string_view reason;
        if (finish_reason.empty()
            && choice["finish_reason"].get(reason) == simdjson::SUCCESS
            && !reason.empty()) {
            finish_reason = std::string(reason);
        }

        simdjson::dom::object delta;
        if (choice["delta"].get(delta) != simdjson::SUCCESS) {
            continue;
        }

        std::string_view content;
        if (delta["content"].get(content) == simdjson::SUCCESS) {
            content_str = std::string(content);
        }

        // OpenAI-compatible thinking models (DeepSeek-R1, Qwen-thinking via
        // OpenRouter, etc.) stream chain-of-thought as delta.reasoning_content.
        // Capture it so the TUI reasoning disclosure lights up for these models.
        std::string_view reasoning_delta;
        if (delta["reasoning_content"].get(reasoning_delta) == simdjson::SUCCESS
            && !reasoning_delta.empty()) {
            reasoning.append(reasoning_delta.data(), reasoning_delta.size());
        }

        simdjson::dom::array tool_calls_arr;
        if (delta["tool_calls"].get(tool_calls_arr) == simdjson::SUCCESS) {
            for (simdjson::dom::element tc : tool_calls_arr) {
                ToolCall call;
                int64_t index_v;
                if (tc["index"].get(index_v) == simdjson::SUCCESS)
                    call.index = static_cast<int>(index_v);
                std::string_view id_v;
                if (tc["id"].get(id_v) == simdjson::SUCCESS)
                    call.id = std::string(id_v);
                std::string_view type_v;
                if (tc["type"].get(type_v) == simdjson::SUCCESS)
                    call.type = std::string(type_v);
                simdjson::dom::object func;
                if (tc["function"].get(func) == simdjson::SUCCESS) {
                    std::string_view name_v;
                    if (func["name"].get(name_v) == simdjson::SUCCESS)
                        call.function.name = std::string(name_v);
                    std::string_view args_v;
                    if (func["arguments"].get(args_v) == simdjson::SUCCESS)
                        call.function.arguments = std::string(args_v);
                }
                tools.push_back(std::move(call));
            }
        }
    }

    return {std::move(content_str), std::move(tools), std::move(reasoning),
            std::move(finish_reason)};
}

// ─────────────────────────────────────────────────────────────────────────────
// OpenAIProtocol
// ─────────────────────────────────────────────────────────────────────────────

std::string map_openai_finish_reason(std::string_view reason) {
    if (reason == "length") return "max_tokens";
    if (reason == "tool_calls") return "tool_use";
    if (reason == "content_filter") return "refusal";
    return std::string(reason);
}

AudioInputPolicy OpenAIProtocol::audio_input() const noexcept {
    return {
        .formats = {AudioFormat::Wav, AudioFormat::Mp3},
        .max_part_bytes = kMaxLocalAudioBytes,
        .max_request_bytes = kMaxRequestAudioBytes,
    };
}

Serializer::Options OpenAIProtocol::serializer_options() const {
    Serializer::Options options;
    options.audio = audio_input();
    options.audio_shape = audio_part_shape();
    options.max_inline_video_bytes = max_inline_video_bytes();
    return options;
}

std::string OpenAIProtocol::serialize(const ChatRequest& req) const {
    Serializer::Options options = serializer_options();
    options.system_prompt_layout = system_prompt_layout_;
    options.strict_tools = configured_strict_tool_dialect(
        ToolSchemaWire::OpenAI, req.model);
    std::string payload = Serializer::serialize(req, options);

    if (payload.ends_with('}')) {
        payload.pop_back();
        const auto capabilities = reasoning_capabilities(req.model);
        if (capabilities.supports_effort()) {
            const std::string effort = normalize_openai_reasoning_effort(
                req.effort, capabilities);
            if (!effort.empty()) {
                payload += R"(,"reasoning_effort":")";
                payload += core::utils::escape_json_string(effort);
                payload += '"';
            }
        }
        append_extra_fields(payload, req);
        if ((stream_usage_ || req.stream_include_usage) && req.stream) {
            payload += R"(,"stream_options":{"include_usage":true})";
        }
        payload += '}';
    }

    return payload;
}

cpr::Header OpenAIProtocol::build_headers(const core::auth::AuthInfo& auth) const {
    cpr::Header headers{
        {"Content-Type", "application/json"},
        {"Accept",       "text/event-stream"},
    };
    for (const auto& [k, v] : auth.headers) {
        headers[k] = v;
    }

    return headers;
}

std::string OpenAIProtocol::build_url(std::string_view base_url,
                                      std::string_view model) const {
    if (openai_endpoint::is_azure_openai_base_url(base_url)) {
        const char* api_version_env = std::getenv("AZURE_OPENAI_API_VERSION");
        const std::string api_version = (api_version_env && api_version_env[0] != '\0')
            ? std::string(api_version_env)
            : "2024-12-01-preview";
        return openai_endpoint::build_azure_chat_completions_url(
            base_url,
            model,
            api_version);
    }
    std::string normalized(base_url);
    while (!normalized.empty() && normalized.back() == '/') {
        normalized.pop_back();
    }
    return normalized + "/chat/completions";
}

ParseResult OpenAIProtocol::parse_event(std::string_view raw_event) {
    sse::ParsedEventView parsed;
    if (!sse::parse_event_payload(raw_event, parsed)) return {};
    const std::string_view json_sv = parsed.data;

    if (parsed.is_done) {
        ParseResult r;
        r.done = true;
        return r;
    }
    // Compatible servers (OpenRouter, DeepSeek, vLLM, ...) report a failure
    // that starts after the 200 as a data:{"error":{...}} chunk.
    if (auto failure = json_stream_error(json_sv)) return std::move(*failure);

    ParseResult result;

    // Extract usage from stream_options chunk (choices array will be empty).
    {
        thread_local simdjson::dom::parser usage_parser;
        const core::utils::json::ParserRetentionGuard usage_parser_guard{usage_parser};
        simdjson::padded_string ps(json_sv);
        simdjson::dom::element doc;
        if (usage_parser.parse(ps).get(doc) == simdjson::SUCCESS) {
            simdjson::dom::object usage_obj;
            if (doc["usage"].get(usage_obj) == simdjson::SUCCESS) {
                (void)parse_openai_usage(usage_obj, result);
            }
        }
    }

    auto [content, tools, reasoning, finish_reason] =
        parse_openai_sse_chunk(json_sv);
    // The provider states the finish reason with the chunk that closes the
    // attempt. It travels on the same channel Anthropic already uses, so the
    // transport can tell a stream that lost its terminal event from one that
    // lost its answer — for every provider that reports the reason.
    if (!finish_reason.empty() && result.stop_reason.empty()) {
        result.stop_reason = map_openai_finish_reason(finish_reason);
    }
    if (!content.empty() || !tools.empty() || !reasoning.empty()) {
        // Combine content, tool calls, and reasoning into a single chunk. The
        // Agent routes each field independently; keeping them together also
        // lets subclasses augment this result without creating a duplicate
        // reasoning-only chunk.
        StreamChunk chunk;
        chunk.content           = std::move(content);
        chunk.tools             = std::move(tools);
        chunk.reasoning_content = std::move(reasoning);
        if (!chunk.reasoning_content.empty()) {
            chunk.reasoning_protocol = std::string(name());
        }
        result.chunks.push_back(std::move(chunk));
    }

    return result;
}

void OpenAIProtocol::on_response(const HttpResponse& response) {
    last_rate_limit_ =
        parse_openai_compatible_rate_limit_headers(response.headers, response.status_code);
}

bool OpenAIProtocol::is_retryable(
    const HttpResponse& response) const noexcept {
    return is_openai_retryable_status(response.status_code);
}

} // namespace core::llm::protocols
