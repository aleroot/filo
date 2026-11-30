#include "QwenSubscriptionProtocol.hpp"

#include "core/llm/ModelCatalogProvider.hpp"
#include "core/llm/ModelRegistry.hpp"
#include "core/llm/QwenModelTraits.hpp"
#include "core/llm/QwenSubscription.hpp"
#include "core/llm/StrictToolPolicy.hpp"
#include "core/llm/catalog/QwenSubscriptionModelCatalogProvider.hpp"
#include "core/llm/providers/QwenRequestBudget.hpp"
#include "core/utils/JsonWriter.hpp"
#include "core/version/Version.hpp"

#include <simdjson.h>

#include <algorithm>
#include <chrono>
#include <initializer_list>
#include <vector>

namespace core::llm::protocols {

namespace subscription = core::llm::qwen_subscription;

namespace {

using core::utils::JsonWriter;

void write_relaxed_schema(JsonWriter& writer, simdjson::dom::element element);

[[nodiscard]] bool is_one_of(std::string_view key, std::initializer_list<std::string_view> keys) {
    return std::ranges::find(keys, key) != keys.end();
}

void write_relaxed_object(JsonWriter& writer, simdjson::dom::object object) {
    simdjson::dom::object properties;
    const bool has_properties = object["properties"].get(properties) == simdjson::SUCCESS;
    std::vector<std::string_view> required;
    if (simdjson::dom::array list; object["required"].get(list) == simdjson::SUCCESS) {
        for (const auto item : list) {
            if (std::string_view name; item.get(name) == simdjson::SUCCESS) required.push_back(name);
        }
    }
    bool has_optional = false;
    bool has_empty_properties = has_properties;
    if (has_properties) {
        for (const auto field : properties) {
            has_empty_properties = false;
            has_optional = has_optional || std::ranges::find(required, field.key) == required.end();
        }
    }
    bool can_be_object = true;
    if (simdjson::dom::element type; object["type"].get(type) == simdjson::SUCCESS) {
        std::string_view single;
        simdjson::dom::array several;
        if (type.get(single) == simdjson::SUCCESS) {
            can_be_object = single == "object";
        } else if (type.get(several) == simdjson::SUCCESS) {
            can_be_object = std::ranges::any_of(several, [](simdjson::dom::element item) {
                std::string_view name;
                return item.get(name) == simdjson::SUCCESS && name == "object";
            });
        }
    }
    const bool has_no_declared_properties = has_empty_properties
        || (can_be_object && object["properties"].error() == simdjson::NO_SUCH_FIELD);

    auto scope = writer.object();
    bool first = true;
    for (const auto field : object) {
        const std::string_view key = field.key;
        if (is_one_of(key, {"$schema", "$id", "uniqueItems"})) continue;
        if (key == "properties" && has_empty_properties) continue;
        if (is_one_of(key, {"minLength", "maxLength", "minItems", "maxItems"})) {
            double limit = 0;
            if (field.value.get(limit) == simdjson::SUCCESS && limit >= 1999) continue;
        }
        if (key == "additionalProperties" && (has_optional || has_no_declared_properties)) {
            if (bool open = true; field.value.get(open) == simdjson::SUCCESS && !open) continue;
        }
        if (!first) writer.comma();
        first = false;
        writer.key(key);
        simdjson::dom::object map;
        if (is_one_of(key, {"const", "default", "enum", "example", "examples"})) {
            writer.raw(simdjson::to_string(field.value));
        } else if (is_one_of(key, {"properties", "patternProperties", "$defs", "definitions",
                                   "dependencies", "dependentSchemas", "dependentRequired"})
                   && field.value.get(map) == simdjson::SUCCESS) {
            // Name -> schema maps: a property literally named like a keyword survives.
            auto entries = writer.object();
            bool first_entry = true;
            for (const auto entry : map) {
                if (!first_entry) writer.comma();
                first_entry = false;
                writer.key(entry.key);
                write_relaxed_schema(writer, entry.value);
            }
        } else {
            write_relaxed_schema(writer, field.value);
        }
    }
}

void write_relaxed_schema(JsonWriter& writer, simdjson::dom::element element) {
    simdjson::dom::object object;
    simdjson::dom::array array;
    if (element.get(object) == simdjson::SUCCESS) {
        write_relaxed_object(writer, object);
    } else if (element.get(array) == simdjson::SUCCESS) {
        auto scope = writer.array();
        bool first = true;
        for (const auto item : array) {
            if (!first) writer.comma();
            first = false;
            write_relaxed_schema(writer, item);
        }
    } else {
        writer.raw(simdjson::to_string(element));
    }
}

/// Qwen Code's wire relaxation for OpenAI-compatible tool schemas
/// (schemaConverter.ts relaxSchemaForFunctionCalling, #7315). Gateways that
/// enforce OpenAI's structured-output contract promote every property to
/// required when a level says `additionalProperties:false`, which would force
/// the model to fill every optional argument. Local validation still enforces
/// the source schema.
[[nodiscard]] std::string relax_tool_schema(std::string_view schema, bool /*root_is_property*/) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded(schema);
    simdjson::dom::element root;
    if (parser.parse(padded).get(root) != simdjson::SUCCESS) return std::string(schema);
    JsonWriter writer(schema.size());
    write_relaxed_schema(writer, root);
    return std::move(writer).take();
}

} // namespace

ReasoningCapabilities QwenSubscriptionProtocol::reasoning_capabilities(
    std::string_view model) const noexcept {
    // Qwen4-Max: low/high/xhigh budgets, medium shares the high budget and
    // max falls back to xhigh.
    if (qwen_model_is_qwen4_max(model)) {
        return ReasoningCapability::Effort | ReasoningCapability::Disable
            | ReasoningCapability::MapsMinimalToLow | ReasoningCapability::MapsMediumToHigh
            | ReasoningCapability::XHighEffort;
    }
    // Off plus three budgets. xhigh lands on the high budget and max, which
    // is not offered, falls back to high as well.
    return ReasoningCapability::Effort | ReasoningCapability::Disable
        | ReasoningCapability::MapsMinimalToLow | ReasoningCapability::MapsXHighToHigh;
}

std::string QwenSubscriptionProtocol::serialize(const ChatRequest& req) const {
    Serializer::Options options;
    options.strict_tools = configured_strict_tool_dialect(ToolSchemaWire::OpenAI, req.model);
    if (!options.strict_tools) options.transform_tool_schema = relax_tool_schema;
    // Qwen replays its own thinking across tool turns and expects `content:""`
    // rather than null on a tool-call-only assistant turn.
    options.reasoning_content_policy = Serializer::ReasoningContentPolicy::NonEmptyOwned;
    options.reasoning_protocol = std::string(name());
    options.empty_assistant_content_policy =
        qwen_model_requires_nonnull_assistant_content(req.model)
        ? Serializer::EmptyAssistantContentPolicy::EmptyString
        : Serializer::EmptyAssistantContentPolicy::EmptyStringWhenReasoning;

    const std::string_view effort = req.effort.empty()
        ? std::string_view(default_effort_) : std::string_view(req.effort);
    const auto budget = subscription::thinking_budget(effort, req.model);
    std::string payload;
    if (const int cap = qwen_non_thinking_output_limit(req.model);
        !budget && cap > 0 && req.max_tokens && *req.max_tokens > cap) {
        ChatRequest bounded = req;
        bounded.max_tokens = cap;
        payload = Serializer::serialize(bounded, options);
    } else {
        payload = Serializer::serialize(req, options);
    }
    if (!payload.ends_with('}')) return payload;
    payload.pop_back();

    if (budget) {
        payload += R"(,"enable_thinking":true,"thinking_budget":)" + std::to_string(*budget);
    } else {
        payload += R"(,"enable_thinking":false)";
    }
    if (req.stream) payload += R"(,"stream_options":{"include_usage":true})";
    payload += '}';
    return payload;
}

void QwenSubscriptionProtocol::prepare_request(ChatRequest& request) {
    // Qwen Code clamps every main-turn request so prompt + max_tokens stays
    // inside the window (tokenLimits.ts clampOutputTokensToWindow); the
    // DashScope route already applies the same budget.
    ModelInfo model;
    model.context_window = request.catalog_context_window.value_or(0);
    providers::QwenRequestBudget::prepare(request, model.context_window > 0 ? &model : nullptr);
}

cpr::Header QwenSubscriptionProtocol::build_headers(const core::auth::AuthInfo& auth) const {
    cpr::Header headers = OpenAIProtocol::build_headers(auth);
    headers["User-Agent"] = std::string(core::version::user_agent);
    return headers;
}

std::string QwenSubscriptionProtocol::format_error_message(const HttpResponse& response) const {
    if (response.status_code == 401) return std::string(subscription::kSignInRequiredMessage);
    const std::int64_t now = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    if (auto message = subscription::gateway_error_message(
            response.status_code, response.body, now)) {
        if (response.status_code == 402) return *message;
        return "Qwen Subscription request failed (HTTP "
            + std::to_string(response.status_code) + "): " + *message;
    }
    if (response.status_code == 429) return "Qwen Subscription: too many requests. Please try again later.";
    return "Qwen Subscription request failed (HTTP " + std::to_string(response.status_code) + ").";
}

std::unique_ptr<ModelCatalogProvider> QwenSubscriptionProtocol::model_catalog(
    std::string_view provider_name) const {
    return std::make_unique<QwenSubscriptionModelCatalogProvider>(std::string(provider_name));
}

} // namespace core::llm::protocols
