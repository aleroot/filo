#include "GeminiProtocol.hpp"
#include "GeminiToolRelay.hpp"
#include "ProviderLimits.hpp"
#include "SseUtils.hpp"
#include "../Models.hpp"
#include "../../utils/AsciiUtils.hpp"
#include "../../utils/JsonUtils.hpp"
#include "../../utils/StringUtils.hpp"
#include "../../tools/ToolSchema.hpp"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <simdjson.h>
#include <utility>

namespace core::llm::protocols {

namespace {

std::atomic_uint64_t g_gemini_call_counter{0};

/// (call id, signature) pairs this assistant turn recorded; only items that
/// survived HttpLLMProvider's provenance filter (same model and endpoint)
/// are still on the message.
[[nodiscard]] std::vector<std::pair<std::string, std::string>>
recorded_thought_signatures(const Message& msg) {
    std::vector<std::pair<std::string, std::string>> signatures;
    for (const auto& item : msg.continuation_items) {
        if (item.provider != "gemini" || item.kind != kThoughtSignatureContinuationKind) continue;
        simdjson::dom::parser parser;
        simdjson::padded_string padded(item.payload);
        simdjson::dom::object object;
        std::string_view call_id;
        std::string_view signature;
        if (parser.parse(padded).get(object) == simdjson::SUCCESS
            && object["call_id"].get(call_id) == simdjson::SUCCESS
            && object["signature"].get(signature) == simdjson::SUCCESS
            && !signature.empty()) {
            signatures.emplace_back(call_id, signature);
        }
    }
    return signatures;
}

/// Call id under which a signature found on a thought part is recorded: an
/// Anthropic model signs its thinking rather than a call or the reply text.
constexpr std::string_view kThinkingSignatureCallId = "#thought";

/// The signature for the first part after a turn's thinking: the one the
/// model put on its text (recorded under an empty call id), else, when the
/// turn's thinking is replayed, the one it put on that thinking.
[[nodiscard]] const std::pair<std::string, std::string>*
turn_signature(const std::vector<std::pair<std::string, std::string>>& signatures,
               bool with_thinking) {
    for (const auto& entry : signatures) {
        if (entry.first.empty()) return &entry;
    }
    if (!with_thinking) return nullptr;
    for (const auto& entry : signatures) {
        if (entry.first == kThinkingSignatureCallId) return &entry;
    }
    return nullptr;
}

/// One `{"text":…}` part, carrying the turn's signature (see turn_signature)
/// when there is one.
void append_text_part(std::string& payload, std::string_view text,
                      const std::vector<std::pair<std::string, std::string>>& signatures,
                      bool with_thinking) {
    payload += R"({"text":")";
    payload += core::utils::escape_json_string(text);
    payload += '"';
    if (const auto* signed_text = turn_signature(signatures, with_thinking)) {
        payload += R"(,"thoughtSignature":")";
        payload += core::utils::escape_json_string(signed_text->second);
        payload += '"';
    }
    payload += '}';
}

[[nodiscard]] bool gemini_model_requires_property_ordering(std::string_view model) {
    return model.starts_with("gemini-2.0");
}

[[nodiscard]] std::string_view stable_gemini_pro_model() {
    return "gemini-2.5-pro";
}

[[nodiscard]] std::string_view stable_gemini_flash_model() {
    return "gemini-2.5-flash";
}

[[nodiscard]] std::string_view stable_gemini_flash_lite_model() {
    return "gemini-2.5-flash-lite";
}

[[nodiscard]] std::string_view preview_gemini_pro_model() {
    return "gemini-3.1-pro-preview";
}

[[nodiscard]] std::string_view preview_gemini_flash_model() {
    return "gemini-3-flash-preview";
}

[[nodiscard]] std::string_view preview_gemini_flash_lite_model() {
    return "gemini-3.1-flash-lite-preview";
}

[[nodiscard]] std::string format_json_double(double value) {
    char buffer[64];
    const auto [ptr, ec] = std::to_chars(
        buffer,
        buffer + sizeof(buffer),
        value,
        std::chars_format::general);
    if (ec == std::errc{}) {
        return std::string(buffer, ptr);
    }
    return std::to_string(value);
}

void append_json_escaped_string(std::string& out, std::string_view value) {
    out.push_back('"');
    out += core::utils::escape_json_string(value);
    out.push_back('"');
}

void append_schema_json(std::string& out,
                        simdjson::dom::element element,
                        bool inject_property_ordering);

void append_schema_object(std::string& out,
                          simdjson::dom::object object,
                          bool inject_property_ordering) {
    out.push_back('{');
    bool first = true;
    bool has_property_ordering = false;
    std::vector<std::string> property_order;

    simdjson::dom::object properties_obj;
    const bool has_properties =
        object["properties"].get(properties_obj) == simdjson::SUCCESS;
    if (inject_property_ordering && has_properties) {
        for (auto property : properties_obj) {
            property_order.push_back(std::string(property.key));
        }
    }

    for (auto field : object) {
        const std::string_view key = field.key;
        if (!first) out.push_back(',');
        first = false;

        append_json_escaped_string(out, key);
        out.push_back(':');

        if (key == "propertyOrdering") {
            has_property_ordering = true;
        }

        if (key == "properties") {
            simdjson::dom::object props;
            if (field.value.get(props) == simdjson::SUCCESS) {
                out.push_back('{');
                bool first_prop = true;
                for (auto prop : props) {
                    if (!first_prop) out.push_back(',');
                    first_prop = false;
                    append_json_escaped_string(out, prop.key);
                    out.push_back(':');
                    append_schema_json(out, prop.value, inject_property_ordering);
                }
                out.push_back('}');
                continue;
            }
        }

        append_schema_json(out, field.value, inject_property_ordering);
    }

    if (inject_property_ordering && has_properties && !has_property_ordering) {
        if (!first) out.push_back(',');
        append_json_escaped_string(out, "propertyOrdering");
        out.push_back(':');
        out.push_back('[');
        for (std::size_t i = 0; i < property_order.size(); ++i) {
            if (i > 0) out.push_back(',');
            append_json_escaped_string(out, property_order[i]);
        }
        out.push_back(']');
    }

    out.push_back('}');
}

void append_schema_array(std::string& out,
                         simdjson::dom::array array,
                         bool inject_property_ordering) {
    out.push_back('[');
    bool first = true;
    for (auto entry : array) {
        if (!first) out.push_back(',');
        first = false;
        append_schema_json(out, entry, inject_property_ordering);
    }
    out.push_back(']');
}

void append_schema_json(std::string& out,
                        simdjson::dom::element element,
                        bool inject_property_ordering) {
    if (element.is_null()) {
        out += "null";
        return;
    }

    std::string_view string_value;
    if (element.get(string_value) == simdjson::SUCCESS) {
        append_json_escaped_string(out, string_value);
        return;
    }

    bool bool_value = false;
    if (element.get(bool_value) == simdjson::SUCCESS) {
        out += bool_value ? "true" : "false";
        return;
    }

    int64_t int_value = 0;
    if (element.get(int_value) == simdjson::SUCCESS) {
        out += std::to_string(int_value);
        return;
    }

    uint64_t uint_value = 0;
    if (element.get(uint_value) == simdjson::SUCCESS) {
        out += std::to_string(uint_value);
        return;
    }

    double double_value = 0.0;
    if (element.get(double_value) == simdjson::SUCCESS) {
        out += format_json_double(double_value);
        return;
    }

    simdjson::dom::array array;
    if (element.get(array) == simdjson::SUCCESS) {
        append_schema_array(out, array, inject_property_ordering);
        return;
    }

    simdjson::dom::object object;
    if (element.get(object) == simdjson::SUCCESS) {
        append_schema_object(out, object, inject_property_ordering);
        return;
    }

    out += simdjson::minify(element);
}

[[nodiscard]] std::string serialize_gemini_response_schema(std::string_view raw_schema,
                                                           bool inject_property_ordering) {
    const std::string trimmed = core::utils::str::trim_ascii_copy(raw_schema);
    if (trimmed.empty()) {
        return R"({"type":"object"})";
    }

    try {
        simdjson::dom::parser parser;
        simdjson::padded_string padded(trimmed.data(), trimmed.size());
        simdjson::dom::element doc = parser.parse(padded);
        std::string out;
        out.reserve(trimmed.size() + 64);
        append_schema_json(out, doc, inject_property_ordering);
        return out;
    } catch (...) {
        return trimmed;
    }
}

} // namespace

std::string normalize_requested_gemini_model(std::string_view raw_model) {
    std::string normalized = core::utils::str::trim_ascii_copy(raw_model);
    if (normalized.empty()) {
        return normalized;
    }

    const std::string lowered = core::utils::str::to_lower_ascii_copy(normalized);

    if (lowered == "auto-gemini-2.5") {
        return std::string(stable_gemini_pro_model());
    }
    if (lowered == "auto-gemini-3") {
        return std::string(preview_gemini_pro_model());
    }
    if (lowered == "gemini-pro-latest") {
        return std::string(stable_gemini_pro_model());
    }
    if (lowered == "gemini-flash-latest") {
        return std::string(stable_gemini_flash_model());
    }
    if (lowered == "gemini-flash-lite-latest") {
        return std::string(stable_gemini_flash_lite_model());
    }

    // Accept the current concrete model strings directly once alias handling
    // has had a chance to rewrite documented `*-latest` variants.
    if (lowered.starts_with("gemini-")) {
        return normalized;
    }

    // `auto` is reserved globally by Filo's router selection, but if a caller
    // explicitly routes to Gemini (for example `gemini/auto`) we still accept it.
    if (lowered == "auto" || lowered == "pro") {
        return std::string(preview_gemini_pro_model());
    }
    if (lowered == "flash") {
        return std::string(preview_gemini_flash_model());
    }
    if (lowered == "flash-lite") {
        return std::string(preview_gemini_flash_lite_model());
    }

    return normalized;
}

// ─────────────────────────────────────────────────────────────────────────────
// serialize_gemini_request
// ─────────────────────────────────────────────────────────────────────────────

namespace {

/// The media type Gemini's audio guide names: `audio/mp3` for MP3, the
/// canonical type for the rest.
[[nodiscard]] std::string gemini_audio_mime(const ContentPart& part) {
    const auto format = audio_part_format(part);
    if (!format) return audio_part_mime(part);
    return *format == AudioFormat::Mp3 ? std::string("audio/mp3")
                                       : std::string(audio_format_mime(*format));
}

} // namespace

std::string serialize_gemini_request(const ChatRequest& req,
                                      const std::string& default_model,
                                      const GeminiRequestExtras* extras) {
    const std::string normalized_effective_model = normalize_requested_gemini_model(
        req.model.empty() ? std::string_view(default_model) : std::string_view(req.model));
    const std::string_view effective_model = normalized_effective_model;
    std::string payload;
    payload.reserve(estimated_request_bytes(req));
    payload += "{";
    // Where each top-level field starts, so the hub order can be assembled.
    const std::size_t system_at = payload.size();

    // System instruction (top-level, not a content turn).
    std::string system_prompt;
    std::vector<Message> filtered_messages;
    for (const auto& msg : req.messages) {
        if (msg.role == "system") {
            system_prompt += msg.content + "\n";
        } else {
            filtered_messages.push_back(msg);
        }
    }
    const AudioRefusals audio_refusals = request_has_audio_input(req)
        ? plan_audio_refusals(filtered_messages, extras ? extras->audio : AudioInputPolicy{})
        : AudioRefusals{};

    if (!system_prompt.empty()) {
        payload += R"("systemInstruction":{)";
        if (extras && !extras->system_instruction_role.empty()) {
            payload += R"("role":")" +
                       core::utils::escape_json_string(extras->system_instruction_role) +
                       R"(",)";
        }
        payload += R"("parts":[{"text":")" +
                   core::utils::escape_json_string(system_prompt) +
                   R"("}]},)";
    }

    const std::size_t tools_at = payload.size();
    // Tools (Gemini uses functionDeclarations with uppercase type names).
    if (!req.tools.empty()) {
        // One element holding every declaration, as the Antigravity hub sends.
        payload += R"("tools":[{"functionDeclarations":[)";
        const auto append_declaration = [&](const core::tools::ToolDefinition& def) {
            payload += R"({"name":")";
            payload += core::utils::escape_json_string(def.name);
            payload += R"(","description":")";
            payload += core::utils::escape_json_string(def.description);
            payload += R"(","parameters":)";
            payload += serialize_gemini_response_schema(
                core::tools::schema::canonical_input_schema(def),
                gemini_model_requires_property_ordering(effective_model));
            payload += '}';
        };
        for (size_t i = 0; i < req.tools.size(); ++i) {
            if (i > 0) payload += ',';
            append_declaration(req.tools[i].function);
        }
        if (req.tool_declarations_replayed) {
            payload += ',';
            append_declaration(gemini_tool_relay::declaration().function);
        }
        payload += "]}],";
    }

    const std::size_t config_at = payload.size();
    // generationConfig (temperature, maxOutputTokens).
    payload += R"("generationConfig":{)";
    bool has_config = false;
    if (req.temperature.has_value()) {
        payload += R"("temperature":)" + std::to_string(req.temperature.value());
        has_config = true;
    }
    std::optional<int> max_output_tokens = req.max_tokens;
    if (extras && extras->max_output_tokens_cap.has_value()) {
        max_output_tokens = max_output_tokens.has_value()
            ? std::min(*max_output_tokens, *extras->max_output_tokens_cap)
            : *extras->max_output_tokens_cap;
    }
    if (max_output_tokens.has_value()) {
        if (has_config) payload += ',';
        payload += R"("maxOutputTokens":)" + std::to_string(*max_output_tokens);
        has_config = true;
    }
    if (extras && (extras->include_thoughts || !extras->thinking_level.empty())) {
        if (has_config) payload += ',';
        payload += R"("thinkingConfig":{)";
        bool first_thinking = true;
        if (extras->include_thoughts) {
            payload += R"("includeThoughts":true)";
            first_thinking = false;
        }
        if (!extras->thinking_level.empty()) {
            if (!first_thinking) payload += ',';
            payload += R"("thinkingLevel":)";
            if (std::ranges::all_of(extras->thinking_level,
                                    [](unsigned char c) { return std::isdigit(c) != 0; })) {
                payload += extras->thinking_level;
            } else {
                append_json_escaped_string(payload, extras->thinking_level);
            }
        }
        payload += '}';
        has_config = true;
    }
    if (req.response_format.is_structured()) {
        if (has_config) payload += ',';
        payload += R"("responseMimeType":"application/json")";
        has_config = true;
        if (req.response_format.type == ResponseFormat::Type::JsonSchema) {
            payload += R"(,"responseJsonSchema":)";
            payload += serialize_gemini_response_schema(
                req.response_format.schema,
                gemini_model_requires_property_ordering(effective_model));
        }
    }
    payload += "},";

    const std::size_t contents_at = payload.size();
    // Contents (the conversation).
    payload += R"("contents":[)";
    gemini_tool_relay::Routing routing(req);
    // Tool changes waiting for the content they follow to close.
    std::string tool_changes;
    for (size_t i = 0; i < filtered_messages.size(); ++i) {
        const auto& msg = filtered_messages[i];
        const bool tool_result = msg.role == "tool";
        std::string role = msg.role;
        if (role == "assistant") role = "model";
        // Tool results ride on a `model` turn: Gemini has no "function" role
        // and rejects it with `INVALID_ARGUMENT: Role 'function' is not
        // supported` (valid roles are SYSTEM/USER/MODEL/...), and the native
        // Cloud Code Assist clients send `functionResponse` parts as `model`
        // (the Antigravity hub: as `user` for Anthropic models).
        if (tool_result) role = extras ? extras->tool_result_role : "model";
        // The results of one turn's calls share a single content, as the
        // Antigravity hub and Gemini's function-calling docs send them.
        const bool joins_results = tool_result && i > 0 && filtered_messages[i - 1].role == "tool";
        const bool results_follow = tool_result && i + 1 < filtered_messages.size()
            && filtered_messages[i + 1].role == "tool";

        if (joins_results) {
            payload += ',';
        } else {
            payload += R"({"role":")";
            payload += core::utils::escape_json_string(role);
            payload += R"(","parts":[)";
        }

        const auto signatures = recorded_thought_signatures(msg);
        // The model's signed thinking leads its turn (see
        // replay_signed_thoughts); the signature itself goes on the part
        // after it.
        const bool replay_thinking = !tool_result && msg.role == "assistant" && extras
            && extras->replay_signed_thoughts && !msg.reasoning_content.empty()
            && msg.reasoning_protocol == "gemini" && !signatures.empty()
            && (!msg.content.empty() || !msg.tool_calls.empty());
        if (replay_thinking) {
            payload += R"({"text":")";
            payload += core::utils::escape_json_string(msg.reasoning_content);
            payload += R"(","thought":true},)";
        }

        if (tool_result) {
            payload += R"({"functionResponse":{)";
            // The id pairs the result with its call when a turn issued several
            // calls of the same tool.
            if (!msg.tool_call_id.empty()) {
                payload += R"("id":")";
                payload += core::utils::escape_json_string(msg.tool_call_id);
                payload += R"(",)";
            }
            payload += R"("name":")";
            payload += core::utils::escape_json_string(routing.wire_name(msg.name));
            // Google's own clients (the Antigravity hub, gemini-cli) wrap the
            // tool's output as `{"output": …}`.
            payload += R"(","response":{"output":)";
            // Tool output is often JSON, but denials and failures are plain
            // text. Preserve valid JSON values; encode all other results as a
            // JSON string so one tool error cannot corrupt the next request.
            if (core::utils::json::is_valid(msg.content)) {
                payload += msg.content;
            } else {
                payload += '"';
                payload += core::utils::escape_json_string(msg.content);
                payload += '"';
            }
            // Media the tool returned (an image `read` opened) rides in the
            // response's own `parts`, as the Antigravity hub sends it; only a
            // protocol that keeps media on tool messages leaves any here.
            std::string media;
            std::string unavailable;
            for (const auto& part : msg.content_parts) {
                if (part.type == ContentPartType::Text) continue;
                const auto encoded = audio_refusals.contains(&part) ? std::nullopt : encode_media_part(part);
                if (!encoded.has_value() || encoded->is_url_reference()) {
                    if (!unavailable.empty()) unavailable += ' ';
                    unavailable += audio_refusals.contains(&part)
                        ? audio_refusals.at(&part)
                        : unavailable_media_attachment_text(part.type, media_reference(part));
                    continue;
                }
                if (!media.empty()) media += ',';
                media += R"({"inlineData":{"mimeType":")";
                media += core::utils::escape_json_string(
                    part.type == ContentPartType::Audio ? gemini_audio_mime(part) : encoded->mime_type);
                media += R"(","data":")";
                media += core::utils::escape_json_string(encoded->base64_data);
                media += R"("}})";
            }
            if (!unavailable.empty()) {
                payload += R"(,"note":")";
                payload += core::utils::escape_json_string(unavailable);
                payload += '"';
            }
            payload += '}';
            if (!media.empty()) {
                payload += R"(,"parts":[)";
                payload += media;
                payload += ']';
            }
            payload += "}}";
        } else if (!msg.tool_calls.empty()) {
            // Text the model wrote before its calls belongs to the same turn.
            if (!msg.content.empty()) {
                append_text_part(payload, msg.content, signatures, replay_thinking);
                payload += ',';
            }
            for (size_t j = 0; j < msg.tool_calls.size(); ++j) {
                const auto& tc = msg.tool_calls[j];
                payload += '{';
                const auto own = std::find_if(signatures.begin(), signatures.end(),
                    [&](const auto& entry) { return entry.first == tc.id; });
                // Without text, the turn's own signature (an Anthropic model
                // signs its thinking) goes on the first call.
                const auto* recorded = own != signatures.end() ? &*own
                    : j == 0 && msg.content.empty() ? turn_signature(signatures, replay_thinking)
                    : nullptr;
                const bool sign_call = extras && (extras->skip_thought_signature_on_all_calls
                    || (j == 0 && extras->skip_thought_signature_on_first_call));
                if (recorded != nullptr) {
                    payload += R"("thoughtSignature":")";
                    payload += core::utils::escape_json_string(recorded->second);
                    payload += R"(",)";
                } else if (sign_call) {
                    payload += R"("thoughtSignature":")";
                    payload += kSkipThoughtSignatureValidator;
                    payload += R"(",)";
                }
                payload += R"("functionCall":{)";
                if (!tc.id.empty()) {
                    payload += R"("id":")";
                    payload += core::utils::escape_json_string(tc.id);
                    payload += R"(",)";
                }
                payload += R"("name":")";
                payload += core::utils::escape_json_string(routing.wire_name(tc.function.name));
                payload += R"(","args":)";
                payload += routing.wire_arguments(tc.function);
                payload += "}}";
                if (j < msg.tool_calls.size() - 1) payload += ',';
            }
        } else if (!msg.content_parts.empty()) {
            bool first_part = true;
            for (const auto& part : msg.content_parts) {
                if (part.type == ContentPartType::Text) {
                    if (part.text.empty()) continue;
                    if (!first_part) payload += ',';
                    payload += R"({"text":")";
                    payload += core::utils::escape_json_string(part.text);
                    payload += R"("})";
                    first_part = false;
                    continue;
                }

                if (!first_part) payload += ',';
                first_part = false;
                if (const auto refused = audio_refusals.find(&part); refused != audio_refusals.end()) {
                    payload += R"({"text":")";
                    payload += core::utils::escape_json_string(refused->second);
                    payload += R"("})";
                    continue;
                }
                if (const auto encoded = encode_media_part(part);
                    encoded.has_value() && !encoded->is_url_reference()) {
                    payload += R"({"inlineData":{"mimeType":")";
                    payload += core::utils::escape_json_string(
                        part.type == ContentPartType::Audio ? gemini_audio_mime(part) : encoded->mime_type);
                    payload += R"(","data":")";
                    payload += core::utils::escape_json_string(encoded->base64_data);
                    payload += R"("}})";
                } else {
                    payload += R"({"text":")";
                    payload += core::utils::escape_json_string(
                        unavailable_media_attachment_text(part.type, media_reference(part)));
                    payload += R"("})";
                }
            }
        } else {
            append_text_part(payload, msg.content, signatures, replay_thinking);
        }

        if (const auto& change = msg.tool_declarations;
            req.tool_declarations_replayed && !change.baseline && !change.empty()) {
            if (!tool_changes.empty()) tool_changes += '\n';
            tool_changes += gemini_tool_relay::change_notice(change);
            routing.apply(change);
        }
        if (results_follow) continue;
        payload += "]}";
        if (!tool_changes.empty()) {
            payload += R"(,{"role":"user","parts":[{"text":")";
            payload += core::utils::escape_json_string(tool_changes);
            payload += R"("}]})";
            tool_changes.clear();
        }
        if (i < filtered_messages.size() - 1) payload += ',';
    }
    payload += ']';
    const std::size_t session_at = payload.size();
    if (extras) {
        if (!extras->session_id.empty()) {
            payload += R"(,"sessionId":")";
            payload += core::utils::escape_json_string(extras->session_id);
            payload += '"';
        }
    }
    const std::size_t labels_at = payload.size();
    if (extras && !extras->labels_json.empty()) {
        payload += R"(,"labels":)";
        payload += extras->labels_json;
    }
    if (!extras || !extras->hub_field_order) {
        payload += '}';
        return payload;
    }

    // The fields above end in ',' up to `contents`, and start with one after
    // it; reassemble them comma-separated in the hub's order.
    const std::string_view built = payload;
    const auto field = [&](std::size_t from, std::size_t to) {
        std::string_view text = built.substr(from, to - from);
        if (!text.empty() && text.front() == ',') text.remove_prefix(1);
        if (!text.empty() && text.back() == ',') text.remove_suffix(1);
        return text;
    };
    std::string ordered;
    ordered.reserve(payload.size() + 1);
    ordered += '{';
    for (const std::string_view text : {field(contents_at, session_at), field(system_at, tools_at),
                                        field(tools_at, config_at), field(labels_at, payload.size()),
                                        field(config_at, contents_at), field(session_at, labels_at)}) {
        if (text.empty()) continue;
        if (ordered.size() > 1) ordered += ',';
        ordered += text;
    }
    ordered += '}';
    return ordered;
}

// ─────────────────────────────────────────────────────────────────────────────
// parse_gemini_sse_chunk
// ─────────────────────────────────────────────────────────────────────────────

GeminiChunkParts parse_gemini_sse_chunk(std::string_view json_sv) {
    GeminiChunkParts parsed;
    if (json_sv.empty()) return parsed;

    simdjson::dom::parser parser;
    simdjson::padded_string padded(json_sv.data(), json_sv.size());
    simdjson::dom::element doc;
    if (parser.parse(padded).get(doc) != simdjson::SUCCESS) return parsed;

    std::string_view reason;
    if (doc["promptFeedback"]["blockReason"].get(reason) == simdjson::SUCCESS && !reason.empty()) {
        parsed.finish_reason = kGeminiPromptBlocked;
        parsed.finish_message = reason;
    }

    simdjson::dom::array candidates;
    if (doc["candidates"].get(candidates) != simdjson::SUCCESS) return parsed;

    for (auto candidate : candidates) {
        if (candidate["finishReason"].get(reason) == simdjson::SUCCESS && !reason.empty()) {
            parsed.finish_reason = reason;
            std::string_view message;
            if (candidate["finishMessage"].get(message) == simdjson::SUCCESS) {
                parsed.finish_message = message;
            }
        }

        simdjson::dom::array parts;
        if (candidate["content"]["parts"].get(parts) != simdjson::SUCCESS) continue;

        for (auto part : parts) {
            std::string_view text_v;
            if (part["text"].get(text_v) == simdjson::SUCCESS) {
                // `"thought": true` marks a thinking summary; it is reasoning,
                // not answer text, and must never reach the transcript.
                bool is_thought = false;
                [[maybe_unused]] const auto thought_err = part["thought"].get(is_thought);
                if (is_thought) parsed.reasoning.append(text_v);
                else            parsed.content.append(text_v);
                // A reply's text can be signed too, usually on its last,
                // empty chunk; the hub replays it on the text part, keyed
                // here by an empty call id. A signed thought (an Anthropic
                // model's thinking) is kept apart: only a replay that sends
                // the thinking back uses it.
                std::string_view signature_v;
                if (part["thoughtSignature"].get(signature_v) == simdjson::SUCCESS
                    && !signature_v.empty()) {
                    parsed.signatures.push_back(ContinuationItem{
                        .provider = "gemini",
                        .kind = std::string(kThoughtSignatureContinuationKind),
                        .payload = R"({"call_id":")"
                            + std::string(is_thought ? kThinkingSignatureCallId : "")
                            + R"(","signature":")"
                            + core::utils::escape_json_string(signature_v) + "\"}",
                    });
                }
                continue;
            }

            simdjson::dom::object function_call;
            if (part["functionCall"].get(function_call) == simdjson::SUCCESS) {
                ToolCall call;
                // Cloud Code Assist names each call; the matching
                // `functionResponse` echoes that id back.
                std::string_view id_v;
                call.id = function_call["id"].get(id_v) == simdjson::SUCCESS && !id_v.empty()
                    ? std::string(id_v)
                    : "call_gemini_" + std::to_string(++g_gemini_call_counter);
                call.type = "function";

                std::string_view name_v;
                if (function_call["name"].get(name_v) == simdjson::SUCCESS)
                    call.function.name = std::string(name_v);

                simdjson::dom::element args_el;
                if (function_call["args"].get(args_el) == simdjson::SUCCESS)
                    call.function.arguments = simdjson::minify(args_el);
                gemini_tool_relay::unwrap(call.function);

                std::string_view signature_v;
                if (part["thoughtSignature"].get(signature_v) == simdjson::SUCCESS
                    && !signature_v.empty()) {
                    parsed.signatures.push_back(ContinuationItem{
                        .provider = "gemini",
                        .kind = std::string(kThoughtSignatureContinuationKind),
                        .payload = R"({"call_id":")" + core::utils::escape_json_string(call.id)
                            + R"(","signature":")"
                            + core::utils::escape_json_string(signature_v) + "\"}",
                    });
                }

                parsed.tools.push_back(std::move(call));
            }
        }
    }

    return parsed;
}

GeminiUsageMetadata extract_gemini_usage_metadata(std::string_view json_sv) {
    GeminiUsageMetadata usage;
    if (json_sv.empty()) return usage;

    simdjson::dom::parser parser;
    simdjson::padded_string padded(json_sv.data(), json_sv.size());
    simdjson::dom::element doc;
    if (parser.parse(padded).get(doc) != simdjson::SUCCESS) {
        return usage;
    }

    int64_t prompt = 0;
    int64_t completion = 0;
    [[maybe_unused]] auto prompt_err =
        doc["usageMetadata"]["promptTokenCount"].get(prompt);
    [[maybe_unused]] auto completion_err =
        doc["usageMetadata"]["candidatesTokenCount"].get(completion);
    if (completion <= 0) {
        [[maybe_unused]] auto output_err =
            doc["usageMetadata"]["outputTokenCount"].get(completion);
    }

    int64_t thoughts = 0;
    [[maybe_unused]] auto thoughts_err =
        doc["usageMetadata"]["thoughtsTokenCount"].get(thoughts);
    if (thoughts < 0) thoughts = 0;
    if (completion < 0) completion = 0;

    int64_t cached = 0;
    [[maybe_unused]] auto cached_err =
        doc["usageMetadata"]["cachedContentTokenCount"].get(cached);

    usage.prompt_tokens = prompt > 0 ? static_cast<int32_t>(prompt) : 0;
    usage.completion_tokens = static_cast<int32_t>(completion + thoughts);
    usage.reasoning_tokens = static_cast<int32_t>(thoughts);
    usage.cached_prompt_tokens = cached > 0 ? static_cast<int32_t>(cached) : 0;
    return usage;
}

// ─────────────────────────────────────────────────────────────────────────────
// GeminiProtocol
// ─────────────────────────────────────────────────────────────────────────────

void GeminiProtocol::prepare_request(ChatRequest& request) {
    if (request.model.empty()) return;
    request.model = model_id(request.model);
}

std::string GeminiProtocol::model_id(std::string_view model) const {
    return normalize_requested_gemini_model(model);
}

namespace {

/// Whether the reply, or the prompt, was stopped by a content filter.
[[nodiscard]] bool is_content_filter_reason(std::string_view reason) noexcept {
    return reason == "SAFETY" || reason == "PROHIBITED_CONTENT" || reason == "RECITATION"
        || reason == "BLOCKLIST" || reason == "SPII" || reason == kGeminiPromptBlocked;
}

} // namespace

void GeminiReplyEnd::observe(GeminiChunkParts& parts) {
    if (parts.finish_reason.empty()) return;
    reason_ = std::move(parts.finish_reason);
    message_ = std::move(parts.finish_message);
}

void GeminiReplyEnd::reset() {
    reason_.clear();
    message_.clear();
}

ParseResult GeminiReplyEnd::close() {
    ParseResult result;
    if (reason_.empty()) return result;
    const std::string reason = std::exchange(reason_, {});
    const std::string message = std::exchange(message_, {});
    const std::string detail = message.empty() ? std::string() : ": " + message;

    result.done = true;
    result.stop_reason = reason == "MAX_TOKENS" ? std::string("max_tokens")
                                                : core::utils::str::to_lower_ascii_copy(reason);
    if (reason == "MALFORMED_FUNCTION_CALL" || reason == "UNEXPECTED_TOOL_CALL") {
        result.open_turn = OpenTurn::Unfinished;
        result.open_turn_guidance =
            "Error: A response attempt was discarded because it contained an improperly formatted "
            "function call" + detail + "\nPlease use a properly formatted function call";
    } else if (is_content_filter_reason(reason)) {
        result.open_turn = OpenTurn::ContentFiltered;
        result.open_turn_guidance =
            "Error: A response attempt was blocked by content safety filters" + detail
            + "\nPlease provide a response that complies with content policies, or briefly explain "
              "to the user why you cannot help with this request";
    } else if (reason == "OTHER" || reason == "MALFORMED_RESPONSE"
               || reason == "TOO_MANY_TOOL_CALLS") {
        // The hub drops what arrived and sends the same request again. Filo
        // keeps it, and the API refuses a request ending with a model turn.
        result.open_turn = OpenTurn::Interrupted;
        result.open_turn_guidance =
            "Error: The provider stopped the response early" + detail
            + "\nPlease continue from where it stopped, without repeating what you already said";
    }
    if (result.open_turn != OpenTurn::None) {
        result.open_turn_error = "\n[Gemini ended the response early: " + reason + detail + "]";
    }
    return result;
}

void read_gemini_response(std::string_view response_json, GeminiReplyEnd& end,
                          ParseResult& result) {
    auto parts = parse_gemini_sse_chunk(response_json);
    end.observe(parts);

    const GeminiUsageMetadata usage = extract_gemini_usage_metadata(response_json);
    result.prompt_tokens = usage.prompt_tokens;
    result.completion_tokens = usage.completion_tokens;
    result.reasoning_tokens = usage.reasoning_tokens;
    result.cached_prompt_tokens = usage.cached_prompt_tokens;

    if (parts.content.empty() && parts.reasoning.empty() && parts.tools.empty()
        && parts.signatures.empty()) {
        return;
    }
    StreamChunk chunk;
    chunk.content = std::move(parts.content);
    if (!parts.reasoning.empty()) {
        chunk.reasoning_content = std::move(parts.reasoning);
        chunk.reasoning_protocol = "gemini";
    }
    chunk.tools = std::move(parts.tools);
    chunk.continuation_items = std::move(parts.signatures);
    result.chunks.push_back(std::move(chunk));
}

AudioInputPolicy gemini_audio_input() noexcept {
    // ai.google.dev audio understanding: inline data counts toward a 20 MB
    // request. Recordings get 16 MB of it as base64, leaving the rest for the
    // conversation and any images.
    constexpr std::uintmax_t kAudioBase64Bytes = 16ULL * 1000ULL * 1000ULL;
    constexpr std::uintmax_t kDecodedAudioBytes = kAudioBase64Bytes / 4 * 3;
    return {
        .formats = {AudioFormat::Wav, AudioFormat::Mp3, AudioFormat::Aiff, AudioFormat::Aac,
                    AudioFormat::Ogg, AudioFormat::Flac},
        .max_part_bytes = kDecodedAudioBytes,
        .max_request_bytes = kDecodedAudioBytes,
    };
}

PromptCacheProfile gemini_prompt_cache_profile(std::string_view model) noexcept {
    auto profile = PromptCacheProfile::estimated(kEstimatedPromptCacheTtl);
    profile.continuation_reads = true;
    profile.keyed_by_effort = core::utils::ascii::istarts_with(model, "gemini-");
    // As ordinary text and calls (GeminiToolRelay.hpp).
    profile.tool_changes_in_conversation = true;
    profile.tool_changes_need_catalog = false;
    return profile;
}

AudioInputPolicy GeminiProtocol::audio_input() const noexcept {
    return gemini_audio_input();
}

std::string GeminiProtocol::serialize(const ChatRequest& req) const {
    const GeminiRequestExtras extras{.audio = audio_input()};
    return serialize_gemini_request(req, req.model, &extras);
}

cpr::Header GeminiProtocol::build_headers(const core::auth::AuthInfo& auth) const {
    cpr::Header headers{{"Content-Type", "application/json"}};
    for (const auto& [k, v] : auth.headers) {
        headers[k] = v;
    }
    return headers;
}

std::string GeminiProtocol::build_url(std::string_view base_url,
                                       std::string_view model) const {
    const std::string normalized_model = normalize_requested_gemini_model(model);
    return std::string(base_url)
         + "/v1beta/models/"
         + normalized_model
         + ":streamGenerateContent?alt=sse";
}

ParseResult GeminiProtocol::parse_event(std::string_view raw_event) {
    sse::ParsedEventView parsed;
    if (!sse::parse_event_payload(raw_event, parsed)) return {};
    const std::string_view json_sv = parsed.data;

    if (parsed.is_done) {
        ParseResult r = reply_end_.close();
        r.done = true;
        return r;
    }
    // A failure after the 200 (RESOURCE_EXHAUSTED included) arrives as a
    // data:{"error":{code,status,message}} event.
    if (auto failure = json_stream_error(json_sv)) return std::move(*failure);

    ParseResult result;
    read_gemini_response(json_sv, reply_end_, result);
    return result;
}

} // namespace core::llm::protocols
