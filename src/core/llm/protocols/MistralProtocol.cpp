#include "MistralProtocol.hpp"

#include "SseUtils.hpp"
#include "../MistralModelTraits.hpp"
#include "../StrictToolPolicy.hpp"
#include "core/version/Version.hpp"
#include "core/utils/JsonUtils.hpp"

#include <simdjson.h>

namespace core::llm::protocols {
namespace {

/// Vibe's request shaping for the model: its own sampling where it picks it,
/// temperature 1 while a reasoning model thinks, and no more images than the
/// model takes in one request (the oldest give way, as in Vibe's
/// _keep_recent_images).
[[nodiscard]] ChatRequest apply_mistral_model_traits(ChatRequest req) {
    if (const std::size_t images = count_image_inputs(req),
        limit = mistral_max_request_images(req.model);
        images > limit) {
        evict_oldest_image_inputs(req, images - limit);
    }
    const auto traits = find_mistral_model_traits(req.model);
    if (!traits) return req;

    if (traits->picks_own_sampling) {
        req.temperature.reset();
    } else if (const std::string_view effort = mistral_wire_effort(req.model, req.effort);
               !effort.empty() && effort != "none") {
        req.temperature = 1.0F;
    }
    return req;
}

[[nodiscard]] std::string extract_error_message(std::string_view body) {
    if (body.empty()) return {};

    thread_local simdjson::dom::parser parser;
    const core::utils::json::ParserRetentionGuard parser_guard{parser};
    simdjson::padded_string padded(body);
    simdjson::dom::element document;
    if (parser.parse(padded).get(document) != simdjson::SUCCESS) return {};

    std::string_view message;
    if (document["error"]["message"].get(message) == simdjson::SUCCESS
        || document["message"].get(message) == simdjson::SUCCESS) {
        return std::string(message);
    }
    return {};
}

} // namespace

std::string MistralProtocol::serialize(const ChatRequest& req) const {
    const ChatRequest adjusted = apply_mistral_model_traits(req);

    Serializer::Options options = serializer_options();
    options.strict_tools = configured_strict_tool_dialect(
        ToolSchemaWire::OpenAI, adjusted.model);
    // Earlier reasoning goes back to any model known to reason, its own
    // effort aside (Vibe's takes_reasoning_input).
    if (!mistral_reasoning_capabilities(adjusted.model).empty()) {
        options.reasoning_layout = Serializer::ReasoningContentLayout::ThinkingBlocks;
        options.reasoning_protocol = std::string(name());
    }

    std::string payload = Serializer::serialize(adjusted, options);
    if (payload.ends_with('}')) {
        payload.pop_back();
        append_extra_fields(payload, adjusted);
        if ((stream_usage_ || adjusted.stream_include_usage) && adjusted.stream) {
            payload += R"(,"stream_options":{"include_usage":true})";
        }
        payload += '}';
    }
    return payload;
}

void MistralProtocol::append_extra_fields(std::string& payload,
                                          const ChatRequest& req) const {
    const std::string_view effort = mistral_wire_effort(req.model, req.effort);
    if (effort.empty()) return;

    payload += R"(,"reasoning_effort":")";
    payload += effort;
    payload += '"';
}

ReasoningCapabilities MistralProtocol::reasoning_capabilities(
    std::string_view model) const noexcept {
    return mistral_reasoning_capabilities(model);
}

cpr::Header MistralProtocol::build_headers(
    const core::auth::AuthInfo& auth) const {
    cpr::Header headers = OpenAIProtocol::build_headers(auth);
    headers["User-Agent"] = std::string(core::version::user_agent);
    // An account sign-in's ID token names a user, not a tenant: the platform
    // gateway takes the tenant from these headers (Vibe's OidcTenant.headers).
    const auto property = [&](std::string_view key) -> std::string_view {
        const auto it = auth.properties.find(std::string(key));
        return it == auth.properties.end() ? std::string_view{} : std::string_view(it->second);
    };
    if (property("oauth") != "1") return headers;
    for (const auto& [key, header] : {std::pair{"organization_id", "x-external-organization-id"},
                                      std::pair{"workspace_id", "x-external-workspace-id"}}) {
        if (const auto value = property(key); !value.empty()) headers[header] = std::string(value);
    }
    return headers;
}

std::string MistralProtocol::format_error_message(
    const HttpResponse& response) const {
    const std::string api_message = extract_error_message(response.body);
    const std::string detail = api_message.empty()
        ? std::string(response.body)
        : api_message;

    switch (response.status_code) {
        case 401:
            return "[Mistral API Error 401: Authentication failed. "
                   "Run `filo --auth mistral` to sign in with your Mistral "
                   "account, or check MISTRAL_API_KEY (`filo --auth mistral-api`).]";
        case 402:
            return "[Mistral API Error 402: Payment required. "
                   "Your Vibe plan's weekly included usage, or your account's credit, "
                   "may be used up. Enable pay-as-you-go at admin.mistral.ai or wait "
                   "for the weekly reset.]";
        case 403:
            return "[Mistral API Error 403: Permission denied. "
                   + (detail.empty()
                          ? std::string("This key may not have access to the requested model.")
                          : detail)
                   + "]";
        case 429:
            return "[Mistral API Error 429: Rate limited or quota exhausted. "
                   + (detail.empty()
                          ? std::string("Wait and retry, or check remaining plan usage.")
                          : detail)
                   + "]";
        case 500:
        case 502:
        case 503:
        case 504:
            return "[Mistral API Error " + std::to_string(response.status_code)
                   + ": Transient upstream failure"
                   + (detail.empty() ? std::string{"]"} : (": " + detail + "]"));
        default:
            break;
    }

    if (!detail.empty()) {
        return "[Mistral API Error " + std::to_string(response.status_code)
               + ": " + detail + "]";
    }
    return OpenAIProtocol::format_error_message(response);
}

ParseResult MistralProtocol::parse_event(std::string_view raw_event) {
    // Preserve the shared OpenAI-compatible handling for string content, tool
    // calls, usage, and terminal events.
    ParseResult result = OpenAIProtocol::parse_event(raw_event);
    if (result.done) return result;

    sse::ParsedEventView parsed;
    if (!sse::parse_event_payload(raw_event, parsed) || parsed.is_done) return result;

    thread_local simdjson::dom::parser parser;
    const core::utils::json::ParserRetentionGuard parser_guard{parser};
    simdjson::padded_string padded(parsed.data);
    simdjson::dom::element document;
    if (parser.parse(padded).get(document) != simdjson::SUCCESS) return result;

    std::string content;
    std::string reasoning;
    simdjson::dom::array choices;
    if (document["choices"].get(choices) != simdjson::SUCCESS) return result;

    for (simdjson::dom::element choice : choices) {
        simdjson::dom::object delta;
        if (choice["delta"].get(delta) != simdjson::SUCCESS) continue;

        // Note: delta.reasoning_content is already captured by the base
        // OpenAIProtocol::parse_event call above (combined into the front
        // chunk's reasoning_content), so it is not re-parsed here. This loop
        // only handles Mistral's typed content blocks.

        // Current Mistral models can stream typed content blocks.  This is the
        // wire representation consumed by mistral-vibe's ThinkChunk/TextChunk
        // mapper and is not part of the generic OpenAI protocol.
        simdjson::dom::array blocks;
        if (delta["content"].get(blocks) != simdjson::SUCCESS) continue;
        for (simdjson::dom::element block : blocks) {
            std::string_view type;
            if (block["type"].get(type) != simdjson::SUCCESS) continue;

            if (type == "text") {
                std::string_view text;
                if (block["text"].get(text) == simdjson::SUCCESS) content.append(text);
                continue;
            }
            if (type != "thinking") continue;

            simdjson::dom::array thinking_blocks;
            if (block["thinking"].get(thinking_blocks) != simdjson::SUCCESS) continue;
            for (simdjson::dom::element thinking_block : thinking_blocks) {
                std::string_view text;
                if (thinking_block["text"].get(text) == simdjson::SUCCESS) {
                    reasoning.append(text);
                } else if (thinking_block.get(text) == simdjson::SUCCESS) {
                    reasoning.append(text);
                }
            }
        }
    }

    if (content.empty() && reasoning.empty()) return result;
    if (result.chunks.empty()) result.chunks.emplace_back();
    result.chunks.front().content += content;
    result.chunks.front().reasoning_content += reasoning;
    if (!result.chunks.front().reasoning_content.empty()) {
        result.chunks.front().reasoning_protocol = std::string(name());
    }
    return result;
}

} // namespace core::llm::protocols
