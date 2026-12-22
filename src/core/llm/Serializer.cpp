#include "Models.hpp"
#include "AudioInput.hpp"

#include "../tools/ToolSchema.hpp"
#include "../utils/JsonUtils.hpp"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <iterator>

namespace core::llm {
namespace {

[[nodiscard]] std::string text_part(std::string_view text) {
    return R"({"type":"text","text":")" + core::utils::escape_json_string(text) + R"("})";
}

/// One Chat Completions `input_audio` part, or the text saying why the
/// recording is not sent.
[[nodiscard]] std::string audio_part(const ContentPart& part,
                                     Serializer::AudioPartShape shape,
                                     const AudioRefusals& refusals) {
    if (const auto refused = refusals.find(&part); refused != refusals.end()) {
        return text_part(refused->second);
    }
    const auto format = audio_part_format(part);
    const auto encoded = encode_media_part(part);
    if (!format || !encoded || encoded->base64_data.empty()) {
        return text_part(unavailable_media_attachment_text(part.type, media_reference(part)));
    }
    std::string serialized = R"({"type":"input_audio","input_audio":{"data":")";
    if (shape == Serializer::AudioPartShape::DataUrl) {
        serialized += make_data_url(audio_format_mime(*format), encoded->base64_data);
        serialized += R"("}})";
    } else {
        serialized += encoded->base64_data;
        serialized += R"(","format":")";
        serialized += audio_format_name(*format);
        serialized += R"("}})";
    }
    return serialized;
}

} // namespace

std::string Serializer::serialize_tool(const Tool& tool, const Options& options) {
    if (options.serialize_tool_override) {
        if (auto serialized = options.serialize_tool_override(tool); serialized.has_value()) {
            return std::move(*serialized);
        }
    }
    const auto& def = tool.function;
    std::string serialized_tool = R"({"type":")" + tool.type + R"(","function":{"name":")" + core::utils::escape_json_string(def.name) + R"(","description":")" + core::utils::escape_json_string(def.description) + R"(","parameters":)";
    const std::string canonical_schema =
        core::tools::schema::canonical_input_schema(def);
    const auto strict_schema = options.strict_tools.has_value()
        ? core::tools::schema::strict_input_schema(
              canonical_schema, *options.strict_tools)
        : std::nullopt;
    const std::string_view schema = strict_schema.has_value()
        ? std::string_view(*strict_schema)
        : std::string_view(canonical_schema);
    serialized_tool += options.transform_tool_schema
        ? options.transform_tool_schema(schema, false)
        : std::string(schema);
    if (strict_schema.has_value()) {
        serialized_tool += R"(,"strict":true)";
    }
    serialized_tool += "}}";
    return serialized_tool;
}

void Serializer::append_tool_declaration_messages(std::string& payload,
                                                  const ToolDeclarationChange& change,
                                                  const Options& options) {
    if (change.baseline) return;
    if (!change.removed.empty()) {
        payload += R"(,{"role":"system","unload_tools":[)";
        for (std::size_t i = 0; i < change.removed.size(); ++i) {
            if (i > 0) payload += ',';
            payload += '"';
            payload += core::utils::escape_json_string(change.removed[i]);
            payload += '"';
        }
        payload += "]}";
    }
    if (!change.declared.empty()) {
        payload += R"(,{"role":"system","tools":[)";
        for (std::size_t i = 0; i < change.declared.size(); ++i) {
            if (i > 0) payload += ',';
            payload += serialize_tool(change.declared[i], options);
        }
        payload += "]}";
    }
}

std::string Serializer::serialize(const ChatRequest& req) {
    return serialize(req, Options{});
}

std::string Serializer::serialize(const ChatRequest& req, const Options& options) {
    const AudioRefusals audio_refusals = request_has_audio_input(req)
        ? plan_audio_refusals(req.messages, options.audio)
        : AudioRefusals{};
    std::string payload;
    payload.reserve(estimated_request_bytes(req));
    payload += R"({"model":")";
    payload += core::utils::escape_json_string(req.model);
    payload += R"(","stream":)";
    payload += req.stream ? "true" : "false";

    // C++26 optimization: Use std::to_chars when available (faster than std::to_string).
    if (req.temperature.has_value()) {
        payload += R"(,"temperature":)";
        // Note: C++26 adds floating-point to_chars; use snprintf as high-performance fallback
        char tmp[32];
        int n = std::snprintf(tmp, sizeof(tmp), "%.6g", req.temperature.value());
        if (n > 0 && n < static_cast<int>(sizeof(tmp))) {
            payload.append(tmp, n);
        }
    }
    if (req.max_tokens.has_value()) {
        payload += R"(,")";
        payload += core::utils::escape_json_string(options.max_tokens_field);
        payload += R"(":)";
        char tmp[32];
        auto [ptr, _] = std::to_chars(tmp, tmp + sizeof(tmp), req.max_tokens.value());
        payload.append(tmp, ptr);
    }

    // Response format (JSON mode / structured outputs)
    if (req.response_format.is_structured()) {
        payload += R"(,"response_format":{"type":")";
        payload += req.response_format.to_string();
        payload += '"';
        if (req.response_format.type == ResponseFormat::Type::JsonSchema && !req.response_format.schema.empty()) {
            payload += R"(,"schema":)" + req.response_format.schema;
        }
        payload += "}";
    }

    if (!req.tools.empty()) {
        payload += R"(,"tools":[)";
        for (size_t i = 0; i < req.tools.size(); ++i) {
            std::string serialized_tool = serialize_tool(req.tools[i], options);
            if (options.prompt_cache.last_tool && i + 1 == req.tools.size()
                && serialized_tool.ends_with('}')) {
                serialized_tool.pop_back();
                serialized_tool += R"(,"cache_control":{"type":"ephemeral"}})";
            }
            payload += serialized_tool;
            if (i < req.tools.size() - 1) payload += ",";
        }
        payload += "]";
    }

    payload += R"(,"messages":[)";
    // When the request carries a structured prompt plan, the plan owns the
    // system prompt (mirroring AnthropicProtocol::append_system_field).
    // Keep all layers in one leading message unless the protocol supports
    // moving Dynamic layers behind the conversation for prefix caching.
    // System-role messages are legacy carriers of the same content.
    const bool plan_owns_system = !req.prompt_plan.empty();
    const bool split_system = options.system_prompt_layout
        == SystemPromptLayout::DynamicTail;
    const std::string plan_system = plan_owns_system
        ? (split_system
               ? req.prompt_plan.render_through(
                     core::context::PromptStability::Session)
               : req.prompt_plan.render())
        : std::string{};
    const std::string plan_dynamic = plan_owns_system && split_system
        ? req.prompt_plan.render_from(
              core::context::PromptStability::Dynamic)
        : std::string{};
    const auto append_system_message = [&](std::string_view content,
                                          bool cache_message) {
        payload += R"({"role":"system")";
        if (cache_message) {
            payload += R"(,"content":[{"type":"text","text":")";
            payload += core::utils::escape_json_string(content);
            payload += R"(","cache_control":{"type":"ephemeral"}}])";
        } else {
            payload += R"(,"content":")";
            payload += core::utils::escape_json_string(content);
            payload += '"';
        }
        payload += '}';
    };
    const auto first_system = std::ranges::find_if(
        req.messages, [](const Message& message) {
            return message.role == "system";
        });
    const std::size_t first_system_index = first_system == req.messages.end()
        ? req.messages.size()
        : static_cast<std::size_t>(std::distance(req.messages.begin(), first_system));
    bool wrote_message = false;
    if (!plan_system.empty()) {
        append_system_message(
            plan_system, options.prompt_cache.first_system_message);
        wrote_message = true;
    }
    const auto latest_cacheable = req.latest_cacheable_message();
    for (size_t i = 0; i < req.messages.size(); ++i) {
        if (plan_owns_system && req.messages[i].role == "system") continue;
        if (wrote_message) payload += ',';
        wrote_message = true;
        const bool cache_message =
            (options.prompt_cache.first_system_message
             && !plan_owns_system
             && i == first_system_index)
            || (options.prompt_cache.latest_message
                && latest_cacheable == i);
        payload += R"({"role":")";
        payload += core::utils::escape_json_string(req.messages[i].role);
        payload += "\"";

        if (!req.messages[i].name.empty()) {
            payload += R"(,"name":")" + core::utils::escape_json_string(req.messages[i].name) + "\"";
        }
        if (!req.messages[i].tool_call_id.empty()) {
            payload += R"(,"tool_call_id":")" + core::utils::escape_json_string(req.messages[i].tool_call_id) + "\"";
        }

        // Vendor extension: only replay reasoning owned by this wire
        // protocol. Legacy messages have no provenance and retain the old
        // behavior for backward-compatible session resumes. When a
        // provider requires a structurally present field (Kimi preserved
        // thinking), foreign reasoning is replaced with an empty value.
        const bool reasoning_owned =
            req.messages[i].reasoning_protocol.empty()
            || (!options.reasoning_protocol.empty()
                && req.messages[i].reasoning_protocol
                    == options.reasoning_protocol);
        const bool emit_thinking_blocks =
            options.reasoning_layout == ReasoningContentLayout::ThinkingBlocks
            && req.messages[i].role == "assistant"
            && reasoning_owned
            && !req.messages[i].reasoning_content.empty();

        if (emit_thinking_blocks) {
            payload += R"(,"content":[{"type":"thinking","thinking":[{"type":"text","text":")";
            payload += core::utils::escape_json_string(
                req.messages[i].reasoning_content);
            payload += "\"}]";
            payload += '}';
            if (!req.messages[i].content.empty()) {
                payload += R"(,{"type":"text","text":")";
                payload += core::utils::escape_json_string(req.messages[i].content);
                payload += "\"}";
            }
            payload += ']';
        } else if (!req.messages[i].content_parts.empty()) {
            std::vector<std::string> serialized_parts;
            serialized_parts.reserve(req.messages[i].content_parts.size() + 1);
            bool has_text_part = false;
            for (const auto& part : req.messages[i].content_parts) {
                if (part.type == ContentPartType::Text && !part.text.empty()) {
                    has_text_part = true;
                    break;
                }
            }
            if (!has_text_part && !req.messages[i].content.empty()
                && req.messages[i].content
                    != render_content_parts_as_text(req.messages[i].content_parts)) {
                serialized_parts.push_back(
                    R"({"type":"text","text":")"
                    + core::utils::escape_json_string(req.messages[i].content)
                    + R"("})");
            }
            for (const auto& part : req.messages[i].content_parts) {
                if (part.type == ContentPartType::Text) {
                    if (part.text.empty()) continue;
                    serialized_parts.push_back(
                        R"({"type":"text","text":")"
                        + core::utils::escape_json_string(part.text)
                        + R"("})");
                    continue;
                }

                if (part.type == ContentPartType::Audio) {
                    serialized_parts.push_back(
                        audio_part(part, options.audio_shape, audio_refusals));
                    continue;
                }
                if (const auto encoded = encode_media_part(part, options.max_inline_video_bytes);
                    encoded.has_value()) {
                    std::string serialized_part;
                    const std::string_view kind = media_kind(encoded->type);
                    serialized_part += R"({"type":")";
                    serialized_part += kind;
                    serialized_part += R"(_url",")";
                    serialized_part += kind;
                    serialized_part += R"(_url":{"url":")";
                    serialized_part += core::utils::escape_json_string(encoded->data_url());
                    serialized_part += R"(")";
                    if (!encoded->media_id.empty()) {
                        serialized_part += R"(,"id":")";
                        serialized_part += core::utils::escape_json_string(encoded->media_id);
                        serialized_part += R"(")";
                    }
                    if (encoded->type == ContentPartType::Image) {
                        serialized_part += R"(,"detail":")";
                        serialized_part += core::utils::escape_json_string(encoded->detail);
                        serialized_part += R"(")";
                    }
                    serialized_part += "}}";
                    serialized_parts.push_back(std::move(serialized_part));
                } else {
                    serialized_parts.push_back(
                        R"({"type":"text","text":")"
                        + core::utils::escape_json_string(
                            unavailable_media_attachment_text(
                                part.type, media_reference(part)))
                        + R"("})");
                }
            }
            if (serialized_parts.empty()) {
                serialized_parts.push_back(
                    R"({"type":"text","text":")"
                    + core::utils::escape_json_string(req.messages[i].content)
                    + R"("})");
            }
            if (cache_message && serialized_parts.back().ends_with('}')) {
                serialized_parts.back().pop_back();
                serialized_parts.back() +=
                    R"(,"cache_control":{"type":"ephemeral"}})";
            }
            payload += R"(,"content":[)";
            for (std::size_t part_index = 0;
                 part_index < serialized_parts.size(); ++part_index) {
                if (part_index != 0) payload += ',';
                payload += serialized_parts[part_index];
            }
            payload += "]";
        } else if (!req.messages[i].content.empty()) {
            if (cache_message) {
                payload += R"(,"content":[{"type":"text","text":")"
                    + core::utils::escape_json_string(req.messages[i].content)
                    + R"(","cache_control":{"type":"ephemeral"}}])";
            } else {
                payload += R"(,"content":")"
                    + core::utils::escape_json_string(req.messages[i].content)
                    + "\"";
            }
        } else if (req.messages[i].role == "assistant"
                   && (options.empty_assistant_content_policy
                           == EmptyAssistantContentPolicy::EmptyString
                       || (options.empty_assistant_content_policy
                               == EmptyAssistantContentPolicy::EmptyStringWhenReasoning
                           && !req.messages[i].reasoning_content.empty()))) {
            payload += R"(,"content":"")";
        } else {
            // `content` is nullable for an assistant tool call, but the
            // field itself is still required by OpenAI-compatible APIs.
            payload += R"(,"content":null)";
        }

        if (!req.messages[i].tool_calls.empty()) {
            payload += R"(,"tool_calls":[)";
            for (size_t j = 0; j < req.messages[i].tool_calls.size(); ++j) {
                const auto& tc = req.messages[i].tool_calls[j];
                // Always "function": this shape carries a `function` object, and a
                // Responses custom (freeform) call kept as type "custom" makes
                // Kimi refuse the whole request ("tokenization failed").
                payload += R"({"id":")" + core::utils::escape_json_string(tc.id) + R"(","type":"function","function":{"name":")" + core::utils::escape_json_string(tc.function.name) + R"(","arguments":")" + core::utils::escape_json_string(tc.function.arguments) + R"("}})";
                if (j < req.messages[i].tool_calls.size() - 1) payload += ",";
            }
            payload += "]";
        }

        const bool emit_non_empty_reasoning =
            options.reasoning_layout == ReasoningContentLayout::SiblingField
            && options.reasoning_content_policy
                == ReasoningContentPolicy::NonEmptyOwned
            && reasoning_owned
            && !req.messages[i].reasoning_content.empty();
        const bool emit_required_assistant_reasoning =
            options.reasoning_layout == ReasoningContentLayout::SiblingField
            && options.reasoning_content_policy
                == ReasoningContentPolicy::EveryAssistant
            && req.messages[i].role == "assistant";
        if (emit_non_empty_reasoning || emit_required_assistant_reasoning) {
            const std::string_view reasoning = reasoning_owned
                ? std::string_view{req.messages[i].reasoning_content}
                : std::string_view{};
            payload += ",\"reasoning_content\":\""
                + core::utils::escape_json_string(reasoning) + "\"";
        }

        payload += "}";
        if (req.tool_declarations_replayed) {
            append_tool_declaration_messages(
                payload, req.messages[i].tool_declarations, options);
        }
    }
    // The dynamic tail goes last so its churn never moves the bytes the
    // prefix cache matches on. It carries no cache anchor: it changes on
    // most turns, so caching through it would only waste cache storage.
    if (!plan_dynamic.empty()) {
        if (wrote_message) payload += ',';
        append_system_message(plan_dynamic, false);
    }
    payload += "]}";
    return payload;
}

} // namespace core::llm
