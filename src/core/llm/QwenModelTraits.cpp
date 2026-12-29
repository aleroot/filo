#include "QwenModelTraits.hpp"
#include "ModelRegistry.hpp"

#include "core/utils/StringUtils.hpp"
#include "core/utils/UriUtils.hpp"
#include "core/utils/AsciiUtils.hpp"

#include <array>
#include <limits>

namespace core::llm {

namespace {

struct Entry { std::string_view id; int context; bool vision; };
constexpr std::array kCodingPlanModels{
    Entry{"qwen3.5-plus", 1000000, true},
    Entry{"qwen3.6-plus", 1000000, true},
    Entry{"qwen3.7-plus", 1000000, true},
    Entry{"qwen3-coder-plus", 1000000, false},
    Entry{"qwen3-coder-next", 262144, false},
    Entry{"qwen3-max-2026-01-23", 262144, false},
    Entry{"glm-5", 202752, false},
    Entry{"glm-4.7", 202752, false},
    Entry{"kimi-k2.5", 262144, true},
    Entry{"MiniMax-M2.5", 196608, false},
};

// Qwen Code v0.26.1's ModelStudio/QwenCloud presets. These describe the
// deployment, not the vendor's native API. Zero output means unadvertised.
struct HostedEntry { std::string_view id; int context; int output; bool vision; };
constexpr std::array kHostedModels{
    HostedEntry{"deepseek-v4-pro", 1000000, 0, false},
    HostedEntry{"deepseek-v4-pro-0813", 1000000, 0, false},
    HostedEntry{"deepseek-v4-flash-0731", 1000000, 0, false},
    HostedEntry{"deepseek-v4.1-flash", 1000000, 0, true},
    HostedEntry{"deepseek-v4.1-flash-1017", 1000000, 0, true},
    HostedEntry{"glm-5.3", 1000000, 0, false},
    HostedEntry{"glm-5.2", 1000000, 0, false},
    HostedEntry{"MiniMax-M2.5", 196608, 32768, false},
};

[[nodiscard]] std::string wire_id(std::string_view model) {
    auto id = core::utils::str::to_lower_ascii_copy(core::utils::str::trim_ascii_view(model));
    if (const auto slash = id.rfind('/'); slash != std::string::npos) id.erase(0, slash + 1);
    return id;
}

[[nodiscard]] const HostedEntry* hosted_entry(std::string_view model) {
    const auto id = wire_id(model);
    for (const auto& entry : kHostedModels) {
        if (core::utils::ascii::iequals(id, entry.id)) return &entry;
    }
    return nullptr;
}

template <std::size_t N>
bool matches_host(std::string_view url, const std::array<std::string_view, N>& hosts) {
    const auto host = core::utils::uri::extract_http_host(url);
    if (!host) return false;
    for (const auto allowed : hosts) {
        if (core::utils::ascii::iequals(*host, allowed)) return true;
    }
    return false;
}

[[nodiscard]] bool is_qwen_chat_model(std::string_view model_id) {
    const std::string lowered = core::utils::str::to_lower_ascii_copy(
        core::utils::str::trim_ascii_view(model_id));
    return is_qwen_text_model(model_id) || lowered == "coder-model";
}

} // namespace

std::vector<int> qwen_model_generation(std::string_view model_id) {
    const std::string lowered = core::utils::str::to_lower_ascii_copy(
        core::utils::str::trim_ascii_view(model_id));
    if (!lowered.starts_with("qwen")) return {};

    std::size_t pos = 4;
    std::vector<int> generation;
    while (pos < lowered.size()) {
        if (lowered[pos] < '0' || lowered[pos] > '9') break;
        int component = 0;
        while (pos < lowered.size() && lowered[pos] >= '0' && lowered[pos] <= '9') {
            if (component <= (std::numeric_limits<int>::max() - 9) / 10) {
                component = component * 10 + (lowered[pos] - '0');
            }
            ++pos;
        }
        generation.push_back(component);
        if (pos >= lowered.size() || lowered[pos] != '.') break;
        ++pos;
    }
    return generation;
}

bool is_qwen_text_model(std::string_view model_id) {
    const std::string lowered = core::utils::str::to_lower_ascii_copy(
        core::utils::str::trim_ascii_view(model_id));
    return lowered.starts_with("qwen")
        && lowered.find("image") == std::string::npos
        && lowered.find("audio") == std::string::npos
        && lowered.find("embedding") == std::string::npos
        && lowered.find("rerank") == std::string::npos;
}

std::vector<ModelInfo> qwen_coding_plan_fallback_models() {
    // Endpoint-local cards: do not register these under another vendor's
    // global model identity. Live endpoint discovery always wins.
    std::vector<ModelInfo> models;
    for (const auto& entry : kCodingPlanModels) {
        ModelInfo model;
        if (const auto existing = ModelRegistry::instance().lookup(entry.id)) model = *existing;
        model.canonical_id = entry.id;
        model.display_name = entry.id;
        model.provider = "qwen";
        model.context_window = entry.context;
        const int cap = qwen_endpoint_output_limit(entry.id);
        if (cap > 0) model.max_output_tokens = cap;
        else if (model.max_output_tokens <= 0) model.max_output_tokens = 32000;
        model.reasoning = {};
        model.wire = {};
        model.capabilities = static_cast<uint32_t>(ModelCapability::TextInput)
            | static_cast<uint32_t>(ModelCapability::TextOutput)
            | static_cast<uint32_t>(ModelCapability::Streaming)
            | static_cast<uint32_t>(ModelCapability::SystemPrompts)
            | static_cast<uint32_t>(ModelCapability::FunctionCalling);
        if (entry.vision) {
            model.capabilities |= static_cast<uint32_t>(ModelCapability::Vision)
                | static_cast<uint32_t>(ModelCapability::VideoInput);
        }
        if (!entry.id.starts_with("qwen3-coder")) {
            model.capabilities |= static_cast<uint32_t>(ModelCapability::Reasoning);
        }
        models.push_back(std::move(model));
    }
    return models;
}

std::optional<ModelInfo> qwen_hosted_model_info(std::string_view model) {
    if (const auto* entry = hosted_entry(model)) {
        ModelInfo info;
        info.canonical_id = std::string(model);
        info.display_name = std::string(entry->id);
        info.provider = "qwen";
        info.context_window = entry->context;
        info.max_output_tokens = entry->output;
        info.capabilities = static_cast<uint32_t>(ModelCapability::TextInput)
            | static_cast<uint32_t>(ModelCapability::TextOutput)
            | static_cast<uint32_t>(ModelCapability::Streaming)
            | static_cast<uint32_t>(ModelCapability::SystemPrompts)
            | static_cast<uint32_t>(ModelCapability::FunctionCalling)
            | static_cast<uint32_t>(ModelCapability::Reasoning);
        if (entry->vision) info.capabilities |= static_cast<uint32_t>(ModelCapability::Vision);
        // Reasoning wire policy belongs to the Qwen protocol. Do not inherit
        // native-vendor reasoning fields or assume absent capabilities false.
        return info;
    }
    return std::nullopt;
}

int qwen_endpoint_output_limit(std::string_view model) {
    if (const auto* entry = hosted_entry(model)) return entry->output;
    // Thinking and the answer share this cap. 131072 is the non-thinking max.
    if (qwen_model_is_qwen4_max(model)) return 262144;
    return 0;
}

int qwen_non_thinking_output_limit(std::string_view model) {
    // Qwen Code QWEN4_NON_THINKING_OUTPUT_CAP: with thinking off the gateway
    // rejects max_tokens above 131072.
    return qwen_model_is_qwen4_max(model) ? 131072 : 0;
}

bool qwen_model_is_qwen4_max(std::string_view model) {
    return wire_id(model).starts_with("qwen4-max");
}

bool qwen_model_has_qwen4_native_efforts(std::string_view model) {
    // Matched on the raw id, as Qwen Code does: a vendor prefix is another route.
    const std::string id = core::utils::str::to_lower_ascii_copy(core::utils::str::trim_ascii_view(model));
    return id.starts_with("qwen4-max") || id.starts_with("qwen4-35b");
}

int qwen_endpoint_context_window(std::string_view model) {
    if (const auto* entry = hosted_entry(model)) return entry->context;
    const auto id = wire_id(model);
    for (const auto& entry : kCodingPlanModels) {
        const auto canonical = core::utils::str::to_lower_ascii_copy(entry.id);
        if (id == canonical || (id.starts_with(canonical) && id.size() > canonical.size()
                                && id[canonical.size()] == '-')) return entry.context;
    }
    return id.starts_with("qwen") || id == "coder-model" ? get_max_context_size(id) : 0;
}

bool is_qwen_token_plan_endpoint(std::string_view url) {
    return matches_host(url, std::array<std::string_view, 4>{
        "token-plan.ap-southeast-1.maas.aliyuncs.com",
        "token-plan.cn-beijing.maas.aliyuncs.com",
        "token-plan.maas.qwencloudapi.com",
        "token-plan.maas.qianwenaiapi.com"});
}

bool is_qwen_coding_plan_endpoint(std::string_view url) {
    return matches_host(url, std::array<std::string_view, 2>{
        "coding.dashscope.aliyuncs.com", "coding-intl.dashscope.aliyuncs.com"});
}

bool is_qwencloud_endpoint(std::string_view url) {
    return matches_host(url, std::array<std::string_view, 4>{
        "maas.qwencloudapi.com", "maas.qianwenaiapi.com",
        "token-plan.maas.qwencloudapi.com", "token-plan.maas.qianwenaiapi.com"});
}

bool is_qwen_standard_endpoint(std::string_view url) {
    return matches_host(url, std::array<std::string_view, 5>{
        "dashscope.aliyuncs.com", "dashscope-intl.aliyuncs.com", "dashscope-us.aliyuncs.com",
        "maas.qwencloudapi.com", "maas.qianwenaiapi.com"});
}

bool qwen_model_window_is_commercial(std::string_view model) {
    std::string id = wire_id(model);
    // Ollama and LM Studio tags (`qwen3.6:35b`) follow the model name.
    if (const auto colon = id.find(':'); colon != std::string::npos) id.resize(colon);
    const bool qwen3_point = id.size() > 6 && id.starts_with("qwen3.")
        && id[6] >= '0' && id[6] <= '9';
    return qwen3_point || id.starts_with("qwen4") || id.starts_with("qwen3-coder-plus")
        || id.starts_with("qwen3-coder-flash") || id == "qwen-plus-latest"
        || id == "qwen-flash-latest" || id.starts_with("qwen-latest-series-")
        || id == "coder-model";
}

bool is_qwen_commercial_endpoint(std::string_view url) {
    if (core::utils::str::trim_ascii_view(url).empty()) return true;
    const auto host = core::utils::uri::extract_http_host(url);
    if (!host) return true;
    const std::string lowered = core::utils::str::to_lower_ascii_copy(*host);
    const auto at_or_under = [&](std::string_view domain) {
        return lowered == domain
            || (lowered.size() > domain.size() && lowered.ends_with(domain)
                && lowered[lowered.size() - domain.size() - 1] == '.');
    };
    for (const std::string_view domain : {
             "dashscope.aliyuncs.com", "dashscope-intl.aliyuncs.com", "dashscope-us.aliyuncs.com",
             "maas.qwencloudapi.com", "maas.qianwenaiapi.com", "qwen.ai"}) {
        if (at_or_under(domain)) return true;
    }
    for (const std::string_view suffix : {
             ".maas.aliyuncs.com", ".alibaba-inc.com", ".aliyun-inc.com", ".alicloudapi.com"}) {
        if (lowered.ends_with(suffix)) return true;
    }
    return false;
}

bool is_dashscope_tool_stream_endpoint(std::string_view url) {
    if (!core::utils::ascii::istarts_with(url, "https://")) return false;
    const auto host = core::utils::uri::extract_http_host(url);
    if (!host) return false;
    const auto lowered = core::utils::str::to_lower_ascii_copy(*host);
    if (!matches_host(url, std::array<std::string_view, 4>{
            "dashscope.aliyuncs.com", "dashscope-intl.aliyuncs.com", "dashscope-us.aliyuncs.com",
            "cn-hongkong.dashscope.aliyuncs.com"})
        && !lowered.ends_with(".maas.aliyuncs.com")) {
        return false;
    }
    const auto rest = url.substr(std::string_view("https://").size());
    const auto path_start = rest.find_first_of("/?#");
    if (path_start == std::string_view::npos || rest[path_start] != '/') return false;
    auto path = rest.substr(path_start, rest.find_first_of("?#", path_start) - path_start);
    if (path.ends_with('/')) path.remove_suffix(1);
    return path == "/compatible-mode/v1";
}

bool qwen_model_streams_tool_arguments(std::string_view model) {
    const auto id = wire_id(model);
    for (const std::string_view family : {"qwen4-max", "qwen3.8-max", "qwen3.8-flash", "qwen3.7-plus"}) {
        if (id == family || (id.starts_with(family) && id.size() > family.size()
                             && id[family.size()] == '-')) return true;
    }
    return false;
}

bool qwen_model_supports_high_resolution_images(std::string_view model_id) {
    // Qwen Code's isVisionModel list (dashscope.ts): the flag raises the
    // per-image token cap on the VL/plus families. qwen3.8-max/flash and
    // qwen4-max understand images but ignore the flag (live Token Plan probe
    // 2026-12-13: identical image_tokens with and without it), and the
    // reference deliberately leaves them — and qwen3.8-plus — off the list.
    const std::string lowered = core::utils::str::to_lower_ascii_copy(
        core::utils::str::trim_ascii_view(model_id));
    if (lowered == "coder-model") return true;
    static constexpr std::array<std::string_view, 5> kPrefixes{
        "qwen-vl",
        "qwen3-vl-plus",
        "qwen3.5-plus",
        "qwen3.6-plus",
        "qwen3.7-plus",
    };
    for (const auto prefix : kPrefixes) {
        if (lowered.starts_with(prefix)) return true;
    }
    return false;
}

bool qwen_model_requires_nonnull_assistant_content(
    std::string_view model_id) {
    // Qwen's documented Chat Completions function-calling transcript uses
    // `content:""` alongside assistant `tool_calls`. The Qwen chat family
    // includes Qwen Code's `coder-model` alias and excludes third-party
    // models served by DashScope.
    return is_qwen_chat_model(model_id);
}

bool qwen_model_supports_tool_choice_none(std::string_view model_id) {
    return is_qwen_chat_model(model_id);
}

bool qwen_model_supports_vision(std::string_view model_id) {
    const std::string lowered = core::utils::str::to_lower_ascii_copy(
        core::utils::str::trim_ascii_view(model_id));
    if (lowered == "coder-model") return true;
    static constexpr std::array<std::string_view, 9> kPrefixes{
        "qwen-vl",
        "qwen3-vl",
        "qwen3.5-plus",
        "qwen3.6-plus",
        "qwen3.7-plus",
        "qwen3.8-plus",
        "qwen3.8-flash",
        "qwen3.8-max",
        // Qwen4-Max understands images and video. The prefix covers dated and
        // preview suffixes without claiming every future qwen4 variant does.
        "qwen4-max",
    };
    for (const auto prefix : kPrefixes) {
        if (lowered.starts_with(prefix)) return true;
    }
    return false;
}

bool qwen_model_supports_token_plan_hosted_tools(
    std::string_view model_id) {
    const std::vector<int> generation = qwen_model_generation(model_id);
    if (generation >= std::vector<int>{3, 7}) return true;
    if (generation != std::vector<int>{3, 6}) return false;

    const std::string lowered =
        core::utils::str::to_lower_ascii_copy(model_id);
    return lowered.find("-max") != std::string::npos
        || lowered.find("-plus") != std::string::npos
        || lowered.find("-flash") != std::string::npos;
}

bool qwen_model_supports_tiered_effort(std::string_view model_id) {
    const std::string lowered = core::utils::str::to_lower_ascii_copy(
        core::utils::str::trim_ascii_view(model_id));
    // Qwen Code (modalityDefaults.ts isTieredEffortQwenPrefix) gives every
    // qwen4 variant and the invite-only latest-series previews the same
    // tiered `reasoning_effort` contract as Qwen 3.8.
    return lowered.starts_with("qwen3.8-max")
        || lowered.starts_with("qwen3.8-flash")
        || lowered.starts_with("qwen4")
        || lowered.starts_with("qwen-latest-series-invite-");
}

} // namespace core::llm
