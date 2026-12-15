#include "RequestFingerprint.hpp"

#include "../utils/JsonWriter.hpp"

#include <algorithm>
#include <functional>
#include <string_view>

namespace core::agent {

namespace {

class Hasher {
public:
    Hasher& add(std::string_view value) noexcept {
        // Length first, so ("ab","c") and ("a","bc") never collide by shape.
        mix(value.size());
        mix(std::hash<std::string_view>{}(value));
        return *this;
    }

    Hasher& add(std::uint64_t value) noexcept {
        mix(value);
        return *this;
    }

    [[nodiscard]] std::uint64_t value() const noexcept { return state_; }

private:
    void mix(std::uint64_t value) noexcept {
        state_ ^= value + 0x9e3779b97f4a7c15ULL + (state_ << 6) + (state_ >> 2);
    }

    std::uint64_t state_ = 0xcbf29ce484222325ULL;
};

[[nodiscard]] std::uint64_t hash_message(const core::llm::Message& message) {
    Hasher hash;
    hash.add(message.role).add(message.content).add(message.name).add(message.tool_call_id);
    hash.add(message.tool_calls.size());
    for (const auto& call : message.tool_calls) {
        hash.add(call.id).add(call.function.name).add(call.function.arguments);
    }
    hash.add(message.reasoning_content).add(message.reasoning_protocol);
    hash.add(message.content_parts.size());
    for (const auto& part : message.content_parts) {
        hash.add(static_cast<std::uint64_t>(part.type)).add(part.text).add(part.media_file())
            .add(part.url).add(part.media_id).add(part.mime_type).add(part.detail);
    }
    hash.add(message.continuation_items.size());
    for (const auto& item : message.continuation_items) {
        hash.add(item.provider).add(item.kind).add(item.payload)
            .add(item.origin_model).add(item.origin_service);
    }
    return hash.value();
}

} // namespace

RequestFingerprint fingerprint(const core::llm::ChatRequest& request) {
    core::llm::ChatRequest tools_only;
    tools_only.tools = request.tools;
    return fingerprint(request, core::llm::Serializer::serialize(tools_only));
}

RequestFingerprint fingerprint(const core::llm::ChatRequest& request,
                               std::string_view tools_json) {
    RequestFingerprint result;

    Hasher settings;
    settings.add(request.model).add(request.effort)
        .add(static_cast<std::uint64_t>(request.max_tokens.value_or(-1)))
        .add(request.temperature.has_value()
                 ? static_cast<std::uint64_t>(*request.temperature * 1000.0f) : ~0ULL)
        .add(request.response_format.to_string()).add(request.response_format.schema)
        .add(static_cast<std::uint64_t>(request.prompt_cache_scope))
        .add(request.service_tier);
    if (request.advisor.has_value()) {
        settings.add(request.advisor->model)
            .add(static_cast<std::uint64_t>(request.advisor->max_uses))
            .add(static_cast<std::uint64_t>(request.advisor->max_output_tokens));
    }
    result.settings = settings.value();

    result.tools = Hasher{}.add(tools_json).value();

    if (!request.prompt_plan.empty()) {
        for (const auto& layer : request.prompt_plan.layers()) {
            result.system.emplace_back(layer.name, Hasher{}.add(layer.content).value());
        }
    }
    for (const auto& message : request.messages) {
        if (message.role == "system") {
            // The plan owns the system prompt; its rendered copy adds nothing.
            if (request.prompt_plan.empty()) {
                result.system.emplace_back("system", Hasher{}.add(message.content).value());
            }
            continue;
        }
        result.messages.push_back(hash_message(message));
    }
    return result;
}

std::string describe_prefix_change(const RequestFingerprint* previous,
                                   const RequestFingerprint& current) {
    core::utils::JsonWriter json(256);
    {
        auto object = json.object();
        json.kv_num("messages", current.messages.size());
        if (previous == nullptr) {
            json.comma().kv_bool("first", true);
        } else {
            const auto shared = std::min(previous->messages.size(), current.messages.size());
            const auto kept = static_cast<std::size_t>(
                std::ranges::mismatch(previous->messages.begin(),
                                      previous->messages.begin() + static_cast<std::ptrdiff_t>(shared),
                                      current.messages.begin(),
                                      current.messages.begin() + static_cast<std::ptrdiff_t>(shared))
                    .in1
                - previous->messages.begin());
            json.comma().kv_num("previous_messages", previous->messages.size());
            json.comma().kv_num("kept_messages", kept);
            json.comma().key("changed");
            auto changed = json.array();
            bool any = false;
            const auto name = [&](std::string_view part) {
                if (any) json.comma();
                json.str(part);
                any = true;
            };
            if (previous->settings != current.settings) name("settings");
            if (previous->tools != current.tools) name("tools");
            const auto layers = std::max(previous->system.size(), current.system.size());
            for (std::size_t i = 0; i < layers; ++i) {
                const auto* before = i < previous->system.size() ? &previous->system[i] : nullptr;
                const auto* after = i < current.system.size() ? &current.system[i] : nullptr;
                if (before && after && *before == *after) continue;
                name("system:" + (after ? after->first : before->first));
            }
        }
    }
    return std::move(json).take();
}

} // namespace core::agent
