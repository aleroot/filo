#include "KimiProtocol.hpp"
#include "ProviderLimits.hpp"
#include "OpenAIUsage.hpp"
#include "SseUtils.hpp"
#include "../KimiModelTraits.hpp"
#include "../KimiUsageResets.hpp"
#include "../MediaWindow.hpp"
#include "../ModelRegistry.hpp"
#include "../../auth/KimiOAuthFlow.hpp"
#include "../../auth/KimiSessionStore.hpp"
#include "../../logging/Logger.hpp"
#include "../../tools/ToolSchema.hpp"
#include "../../utils/JsonUtils.hpp"
#include "../../utils/MimeUtils.hpp"
#include "../../utils/JsonWriter.hpp"
#include "../../utils/StringUtils.hpp"
#include "../../utils/AsciiUtils.hpp"
#include "../../utils/TimeUtils.hpp"
#include <simdjson.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace core::llm::protocols {

namespace {

[[nodiscard]] ReasoningCapabilities kimi_reasoning_capabilities(
    std::string_view model) noexcept {
    using core::utils::ascii::iequals;
    using core::utils::ascii::istarts_with;

    if (is_kimi_k3_model(model)) {
        return ReasoningCapability::Effort
            | ReasoningCapability::MaxEffort
            | ReasoningCapability::Required;
    }

    const bool required = iequals(model, "kimi-k2.7-code")
        || iequals(model, "kimi-k2.7-code-highspeed")
        || is_kimi_code_model(model);
    const bool supported = required
        || istarts_with(model, "kimi-k2")
        || core::utils::str::contains_case_insensitive(model, "thinking");
    if (!supported) return {};

    ReasoningCapabilities features{ReasoningCapability::Effort};
    features = features | (required
        ? ReasoningCapability::Required
        : ReasoningCapability::Disable);
    return features;
}

[[nodiscard]] std::string normalize_kimi_effort(std::string_view raw_effort);

enum class KimiThinkingDialect {
    None,
    PublicK3Effort,
    ThinkingObject,
};

struct KimiThinkingRequestPolicy {
    bool supported = false;
    bool enabled = false;
    bool preserve_history = false;
    /// The effort goes on the wire (K3, or a catalog that lists levels).
    bool send_effort = false;
    std::string effort;
    KimiThinkingDialect dialect = KimiThinkingDialect::None;
};

/// Strength order of the effort words Kimi catalogs use.
[[nodiscard]] int kimi_effort_rank(std::string_view effort) noexcept {
    constexpr std::array<std::string_view, 5> kOrder{"low", "medium", "high", "xhigh", "max"};
    const auto it = std::ranges::find(kOrder, effort);
    return it == kOrder.end() ? -1 : static_cast<int>(it - kOrder.begin());
}

/// `effort` as one of the levels the live catalog lists for the model: the
/// level itself, else the weakest listed level above it, else the strongest
/// listed. The endpoint rejects an unlisted level with a bare
/// "Invalid request Error" (k3.1-pro and kimi-for-coding list low/high/max).
[[nodiscard]] std::string snap_kimi_effort(std::string effort,
                                           const std::vector<std::string>& listed) {
    if (listed.empty() || std::ranges::find(listed, effort) != listed.end()) return effort;
    const int wanted = kimi_effort_rank(effort);
    std::string above;
    std::string strongest;
    for (const auto& level : listed) {
        const int rank = kimi_effort_rank(level);
        if (rank < 0) continue;
        if (rank > wanted && (above.empty() || rank < kimi_effort_rank(above))) above = level;
        if (strongest.empty() || rank > kimi_effort_rank(strongest)) strongest = level;
    }
    if (!above.empty()) return above;
    return strongest.empty() ? effort : strongest;
}

[[nodiscard]] KimiThinkingRequestPolicy resolve_kimi_thinking_policy(
    const ChatRequest& req) {
    // The serving endpoint's catalog is the authority on what a model takes:
    // kimi-code sends the levels it lists and, with none chosen, its default
    // ("cloud-recommended default thinking effort").
    const ModelReasoningProfile* catalog =
        req.catalog_reasoning && req.catalog_reasoning->complete
            ? &*req.catalog_reasoning : nullptr;
    const ReasoningCapabilities capabilities = catalog && catalog->effort.supports_effort()
        ? catalog->effort
        : kimi_reasoning_capabilities(req.model);
    if (!capabilities.supports_effort()) return {};
    const std::vector<std::string> listed =
        catalog ? catalog->supported_efforts : std::vector<std::string>{};
    const std::string catalog_default = catalog && catalog->catalog_default_effort
        ? normalize_kimi_effort(*catalog->catalog_default_effort) : std::string{};

    KimiThinkingRequestPolicy policy;
    policy.supported = true;

    if (is_kimi_k3_model(req.model)) {
        policy.enabled = true;
        policy.preserve_history = true;
        policy.send_effort = true;
        policy.effort = normalize_kimi_effort(req.effort);
        if (policy.effort.empty() || policy.effort == "off") {
            policy.effort = !catalog_default.empty() ? catalog_default
                : is_kimi_public_k3_model(req.model) ? "max" : "high";
        } else if (listed.empty() && policy.effort == "medium") {
            policy.effort = "high";
        }
        policy.effort = snap_kimi_effort(std::move(policy.effort), listed);
        policy.dialect = is_kimi_public_k3_model(req.model)
            ? KimiThinkingDialect::PublicK3Effort
            : KimiThinkingDialect::ThinkingObject;
        return policy;
    }

    policy.effort = normalize_kimi_effort(req.effort);
    if (capabilities.supports(ReasoningCapability::Required)
        && (policy.effort.empty() || policy.effort == "off")) {
        policy.effort = catalog_default.empty() ? "high" : catalog_default;
    }
    if (policy.effort.empty()) {
        return policy;
    }

    policy.dialect = KimiThinkingDialect::ThinkingObject;
    policy.enabled = policy.effort != "off";
    // K2.x thinking is switched by type alone and can reject an effort field;
    // a model whose catalog lists levels (kimi-for-coding, K2.8) takes one.
    policy.send_effort = policy.enabled && !listed.empty();
    if (policy.send_effort) policy.effort = snap_kimi_effort(std::move(policy.effort), listed);
    // append_kimi_thinking emits keep:"all" whenever thinking is enabled.
    // Keep message serialization derived from the same decision so the top-
    // level mode and assistant transcript can never drift apart.
    policy.preserve_history = policy.enabled;
    return policy;
}

void append_kimi_thinking(std::string& payload,
                          std::string_view type,
                          std::string_view effort = {}) {
    payload += R"(,"thinking":{"type":")";
    payload += core::utils::escape_json_string(type);
    payload += '"';
    if (!effort.empty()) {
        payload += R"(,"effort":")";
        payload += core::utils::escape_json_string(effort);
        payload += '"';
    }
    if (type == "enabled") {
        payload += R"(,"keep":"all")";
    }
    payload += '}';
}

[[nodiscard]] std::optional<std::string_view>
find_header_case_insensitive(const cpr::Header& headers, std::string_view key) {
    if (const auto it = headers.find(std::string(key)); it != headers.end()) {
        return it->second;
    }

    std::string key_lower;
    key_lower.reserve(key.size());
    for (char c : key) {
        key_lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }

    for (const auto& [k, v] : headers) {
        if (k.size() != key_lower.size()) continue;
        bool equal = true;
        for (std::size_t i = 0; i < k.size(); ++i) {
            const char lhs = static_cast<char>(std::tolower(static_cast<unsigned char>(k[i])));
            if (lhs != key_lower[i]) {
                equal = false;
                break;
            }
        }
        if (equal) {
            return v;
        }
    }
    return std::nullopt;
}

[[nodiscard]] int32_t parse_int_header(const cpr::Header& headers, std::string_view key) noexcept {
    const auto value = find_header_case_insensitive(headers, key);
    if (!value.has_value() || value->empty()) return 0;

    try {
        return static_cast<int32_t>(std::stoi(std::string(*value)));
    } catch (...) {
        return 0;
    }
}

[[nodiscard]] std::optional<int32_t>
parse_optional_int_header(const cpr::Header& headers, std::string_view key) noexcept {
    const auto value = find_header_case_insensitive(headers, key);
    if (!value.has_value() || value->empty()) return std::nullopt;

    try {
        return static_cast<int32_t>(std::stoi(std::string(*value)));
    } catch (...) {
        return std::nullopt;
    }
}

[[nodiscard]] std::optional<int32_t>
parse_first_present_int_header(const cpr::Header& headers,
                               std::initializer_list<std::string_view> keys) noexcept {
    for (std::string_view key : keys) {
        if (auto parsed = parse_optional_int_header(headers, key); parsed.has_value()) {
            return parsed;
        }
    }
    return std::nullopt;
}

[[nodiscard]] std::optional<std::string>
parse_optional_string_header(const cpr::Header& headers, std::string_view key) noexcept {
    const auto value = find_header_case_insensitive(headers, key);
    if (!value.has_value() || value->empty()) return std::nullopt;
    return std::string(*value);
}

[[nodiscard]] std::optional<std::string>
parse_first_present_string_header(const cpr::Header& headers,
                                  std::initializer_list<std::string_view> keys) noexcept {
    for (std::string_view key : keys) {
        if (auto parsed = parse_optional_string_header(headers, key); parsed.has_value()) {
            return parsed;
        }
    }
    return std::nullopt;
}

[[nodiscard]] std::optional<float>
parse_optional_float_header(const cpr::Header& headers, std::string_view key) noexcept {
    const auto value = find_header_case_insensitive(headers, key);
    if (!value.has_value() || value->empty()) return std::nullopt;

    try {
        float parsed = std::stof(std::string(*value));
        // Some APIs report percentages as 0-100 instead of 0-1.
        if (parsed > 1.5f && parsed <= 100.0f) {
            parsed /= 100.0f;
        }
        return parsed;
    } catch (...) {
        return std::nullopt;
    }
}

[[nodiscard]] std::string parse_string_header(const cpr::Header& headers, std::string_view key) {
    const auto value = find_header_case_insensitive(headers, key);
    return value.has_value() ? std::string(*value) : std::string{};
}

[[nodiscard]] RateLimitInfo parse_rate_limit_headers(const cpr::Header& headers,
                                                     int response_status_code) noexcept {
    RateLimitInfo info;

    // Request-based limits.
    if (auto requests_limit = parse_first_present_int_header(
            headers,
            {"x-ratelimit-limit-requests", "x-msh-ratelimit-limit-requests", "x-ratelimit-limit"});
        requests_limit.has_value()) {
        info.requests_limit = *requests_limit;
    }

    if (auto requests_remaining = parse_first_present_int_header(
            headers,
            {"x-ratelimit-remaining-requests", "x-msh-ratelimit-remaining-requests",
             "x-ratelimit-remaining"});
        requests_remaining.has_value()) {
        info.requests_remaining = *requests_remaining;
    } else if (info.requests_limit > 0) {
        // Remaining was not reported: avoid showing false "0 remaining" alarms.
        info.requests_remaining = info.requests_limit;
    }

    if (auto requests_reset = parse_first_present_string_header(
            headers,
            {"x-ratelimit-reset-requests", "x-msh-ratelimit-reset-requests", "x-ratelimit-reset"});
        requests_reset.has_value()) {
        info.requests_reset = core::utils::time::parse_timestamp_or_duration(*requests_reset);
    }

    // Token-based limits.
    if (auto tokens_limit = parse_first_present_int_header(
            headers, {"x-ratelimit-limit-tokens", "x-msh-ratelimit-limit-tokens"});
        tokens_limit.has_value()) {
        info.tokens_limit = *tokens_limit;
    }

    if (auto tokens_remaining = parse_first_present_int_header(
            headers, {"x-ratelimit-remaining-tokens", "x-msh-ratelimit-remaining-tokens"});
        tokens_remaining.has_value()) {
        info.tokens_remaining = *tokens_remaining;
    } else if (info.tokens_limit > 0) {
        // Remaining was not reported: avoid showing false "0 remaining" alarms.
        info.tokens_remaining = info.tokens_limit;
    }

    if (auto tokens_reset = parse_first_present_string_header(
            headers,
            {"x-ratelimit-reset-tokens", "x-msh-ratelimit-reset-tokens"});
        tokens_reset.has_value()) {
        info.tokens_reset = core::utils::time::parse_timestamp_or_duration(*tokens_reset);
    }

    // Retry / rate-limited signals.
    info.retry_after = parse_int_header(headers, "retry-after");
    info.is_rate_limited = (response_status_code == 429 || info.retry_after > 0);

    // Unified utilization headers (OAuth/subscription style).
    // Table-driven: add a new row here if the server introduces a new window.
    struct WindowDef {
        std::string_view label;
        std::array<std::string_view, 4> util_keys;
        std::array<std::string_view, 6> reset_keys;
    };
    static constexpr std::array<WindowDef, 2> kWindows{{
        {"5h",
         {"x-ratelimit-unified-5h-utilization", "x-msh-ratelimit-unified-5h-utilization",
          "x-ratelimit-5h-utilization", "x-msh-ratelimit-5h-utilization"},
         {"x-ratelimit-unified-5h-reset", "x-msh-ratelimit-unified-5h-reset",
          "x-ratelimit-unified-5h-resets-at", "x-msh-ratelimit-unified-5h-resets-at",
          "x-ratelimit-5h-resets-at", "x-ratelimit-5h-reset"}},
        {"7d",
         {"x-ratelimit-unified-7d-utilization", "x-msh-ratelimit-unified-7d-utilization",
          "x-ratelimit-7d-utilization", "x-msh-ratelimit-7d-utilization"},
         {"x-ratelimit-unified-7d-reset", "x-msh-ratelimit-unified-7d-reset",
          "x-ratelimit-unified-7d-resets-at", "x-msh-ratelimit-unified-7d-resets-at",
          "x-ratelimit-7d-resets-at", "x-ratelimit-7d-reset"}},
    }};
    for (const auto& w : kWindows) {
        std::optional<float> val;
        for (const auto& key : w.util_keys) {
            if (val = parse_optional_float_header(headers, key); val.has_value()) break;
        }
        if (val.has_value()) {
            int64_t w_reset = 0;
            for (const auto& rkey : w.reset_keys) {
                if (auto rval = parse_optional_string_header(headers, rkey)) {
                    if (w_reset = core::utils::time::parse_timestamp_or_duration(*rval); w_reset > 0) break;
                }
            }
            info.usage_windows.push_back({std::string(w.label), *val, w_reset});
        }
    }

    info.unified_status = parse_string_header(headers, "x-ratelimit-unified-status");
    if (info.unified_status.empty()) {
        info.unified_status = parse_string_header(headers, "x-msh-ratelimit-unified-status");
    }

    info.unified_representative_claim =
        parse_string_header(headers, "x-ratelimit-unified-representative-claim");
    if (info.unified_representative_claim.empty()) {
        info.unified_representative_claim =
            parse_string_header(headers, "x-msh-ratelimit-unified-representative-claim");
    }

    if (info.unified_status == "rate_limited") {
        info.is_rate_limited = true;
    }

    return info;
}

constexpr int kVideoUploadTimeoutMs = 10 * 60 * 1000;
constexpr std::size_t kVideoUploadCacheMaxEntries = 128;
/// Media parts one request may carry once videos are sampled into frames.
/// Measured live (2026-12-17): Kimi samples a video at its own frame rate,
/// at most 8 a second, and refuses a request whose frames and images exceed
/// this ("too many input media parts after video frame sampling: 1040
/// exceeds the limit 1000"). The length of the videos alone is not limited:
/// 510 s at 1 fps was accepted.
constexpr std::size_t kMaxMediaPartsPerRequest = 1000;
constexpr double kMaxSampledFramesPerSecond = 8;

/// Frames Kimi samples from a video with @p timing; a frame rate that
/// cannot be read is taken as the highest Kimi samples.
[[nodiscard]] std::size_t sampled_frames(const core::llm::Mp4Timing& timing) noexcept {
    const double fps = timing.frames_per_second > 0
        ? std::min(timing.frames_per_second, kMaxSampledFramesPerSecond)
        : kMaxSampledFramesPerSecond;
    return static_cast<std::size_t>(std::max(1.0, std::ceil(timing.seconds * fps)));
}

/// Keeps a request within kMaxMediaPartsPerRequest: the oldest videos are
/// omitted once the frames and the images exceed it (MediaWindow.hpp), each
/// becoming a note naming the file, as kimi-code's media resolver omits videos past its
/// duration budget. A video whose length cannot be read counts as none.
void omit_videos_past_frame_limit(ChatRequest& request) {
    std::vector<ContentPart*> videos; ///< Of each item; null for an image.
    std::vector<core::llm::MediaItem> items;
    std::size_t step = 0;
    for (auto& msg : request.messages) {
        if (msg.role == "assistant") ++step;
        for (auto& part : msg.content_parts) {
            if (part.type == ContentPartType::Image) {
                videos.push_back(nullptr);
                items.push_back({.step = step, .fixed = true});
                continue;
            }
            const auto& file = part.media_file();
            if (part.type != ContentPartType::Video || file.empty() || !part.url.empty()) continue;
            std::ifstream input(file, std::ios::binary);
            const auto timing = input ? core::llm::mp4_timing(input) : std::nullopt;
            if (!timing) continue;
            videos.push_back(&part);
            items.push_back({.step = step, .count = sampled_frames(*timing)});
        }
    }
    const auto kept = core::llm::first_media_kept(items, {.count = kMaxMediaPartsPerRequest});
    for (ContentPart* const part : videos | std::views::take(kept)) {
        if (part == nullptr) continue;
        *part = ContentPart::make_text(std::format(
            "[video omitted: the videos in this request exceed Kimi's limit of {} sampled frames "
            "(up to 8 a second) and images. The video is saved at \"{}\". Trim or split it into "
            "shorter clips (e.g. with ffmpeg -ss <start> -t <seconds>) before reading.]",
            kMaxMediaPartsPerRequest, part->path));
    }
}

[[nodiscard]] std::string append_path(std::string_view base_url, std::string_view path) {
    std::string out(base_url);
    while (!out.empty() && out.back() == '/') {
        out.pop_back();
    }
    out += path;
    return out;
}

[[nodiscard]] cpr::Header multipart_headers(cpr::Header headers) {
    headers.erase("Content-Type");
    headers.erase("content-type");
    headers["Accept"] = "application/json";
    return headers;
}

[[nodiscard]] std::string parse_uploaded_file_id(std::string_view body) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded(body);
    simdjson::dom::element doc;
    if (parser.parse(padded).get(doc) != simdjson::SUCCESS) {
        return {};
    }
    std::string_view id;
    if (doc["id"].get(id) == simdjson::SUCCESS) {
        return std::string(id);
    }
    if (doc["data"]["id"].get(id) == simdjson::SUCCESS) {
        return std::string(id);
    }
    return {};
}

[[nodiscard]] std::string kimi_upload_error(const protocols::ProtocolResponse& response) {
    std::string message;
    if (!response.body.empty()) {
        simdjson::dom::parser parser;
        simdjson::padded_string padded(response.body);
        simdjson::dom::element doc;
        if (parser.parse(padded).get(doc) == simdjson::SUCCESS) {
            std::string_view value;
            if (doc["error"]["message"].get(value) == simdjson::SUCCESS
                || doc["message"].get(value) == simdjson::SUCCESS) {
                message = std::string(value);
            }
        }
    }
    if (message.empty()) {
        message = response.body.empty() ? response.error : response.body;
    }
    return message.empty() ? std::format("HTTP {}", response.status_code) : message;
}

[[nodiscard]] std::string hash_for_cache(std::string_view value) {
    return std::to_string(std::hash<std::string_view>{}(value));
}

[[nodiscard]] std::string auth_upload_cache_scope(
    std::string_view base_url,
    const core::auth::AuthInfo& auth) {
    std::string scope(base_url);

    if (auto it = auth.headers.find("Authorization");
        it != auth.headers.end() && !it->second.empty()) {
        scope += "|authorization=" + hash_for_cache(it->second);
    }
    if (auto it = auth.properties.find("account_id");
        it != auth.properties.end() && !it->second.empty()) {
        scope += "|account_id=" + it->second;
    }
    if (auto it = auth.properties.find("organization_uuid");
        it != auth.properties.end() && !it->second.empty()) {
        scope += "|organization_uuid=" + it->second;
    }
    if (auto it = auth.properties.find("device_id");
        it != auth.properties.end() && !it->second.empty()) {
        scope += "|device_id=" + it->second;
    }

    return scope;
}

[[nodiscard]] std::string video_upload_cache_key(const std::string& path,
                                                 std::uintmax_t size,
                                                 std::string_view base_url,
                                                 const core::auth::AuthInfo& auth) {
    std::error_code ec;
    auto normalized = std::filesystem::weakly_canonical(path, ec);
    if (ec) {
        normalized = std::filesystem::absolute(path, ec);
    }

    std::int64_t mtime = 0;
    ec.clear();
    const auto modified = std::filesystem::last_write_time(path, ec);
    if (!ec) {
        mtime = static_cast<std::int64_t>(modified.time_since_epoch().count());
    }

    return auth_upload_cache_scope(base_url, auth)
        + "|" + normalized.string()
        + "|" + std::to_string(size)
        + "|" + std::to_string(mtime);
}

std::mutex g_video_upload_cache_mutex;
std::unordered_map<std::string, std::string> g_video_upload_cache;

[[nodiscard]] std::optional<std::string> cached_video_upload_id(const std::string& key) {
    std::lock_guard lock(g_video_upload_cache_mutex);
    if (const auto it = g_video_upload_cache.find(key); it != g_video_upload_cache.end()) {
        return it->second;
    }
    return std::nullopt;
}

void cache_video_upload_id(std::string key, std::string id) {
    std::lock_guard lock(g_video_upload_cache_mutex);
    if (!g_video_upload_cache.contains(key)
        && g_video_upload_cache.size() >= kVideoUploadCacheMaxEntries) {
        g_video_upload_cache.erase(g_video_upload_cache.begin());
    }
    g_video_upload_cache[std::move(key)] = std::move(id);
}

[[nodiscard]] std::string lower_ascii(std::string_view value) {
    std::string out;
    out.reserve(value.size());
    for (const unsigned char ch : value) {
        out.push_back(static_cast<char>(std::tolower(ch)));
    }
    return out;
}

[[nodiscard]] std::string normalize_kimi_effort(std::string_view raw_effort) {
    std::string effort = lower_ascii(raw_effort);
    std::erase_if(effort, [](unsigned char ch) {
        return std::isspace(ch) || ch == '-' || ch == '_';
    });

    if (effort.empty() || effort == "auto" || effort == "unset" || effort == "default") {
        return {};
    }
    if (effort == "off" || effort == "none" || effort == "disable" || effort == "disabled") {
        return "off";
    }
    if (effort == "low" || effort == "medium" || effort == "high") {
        return effort;
    }
    if (effort == "max" || effort == "xhigh" || effort == "ultra") {
        return "max";
    }
    return {};
}

// Moonshot validates tool parameters as "Moonshot flavored JSON Schema"
// (MFJS) and rejects the request outright (HTTP 400) for any schema position
// without a `type`, including `$defs` entries and `additionalProperties`, and
// for an `items` that is not an object (draft-07 tuple arrays, `true`,
// `false`). Probed live on api.kimi.ai/coding/v1 (2026-12); kimi-code
// normalizes the same shapes in packages/core/.../kimi/schema.ts (#5761).
// Keywords whose value is one schema / a map of schemas / a list of schemas.
constexpr std::array<std::string_view, 9> kKimiSchemaKeys{
    "items", "additionalProperties", "not", "if", "then", "else",
    "contains", "propertyNames", "unevaluatedProperties"};
constexpr std::array<std::string_view, 5> kKimiSchemaMapKeys{
    "properties", "patternProperties", "$defs", "definitions", "dependentSchemas"};
constexpr std::array<std::string_view, 4> kKimiSchemaListKeys{
    "anyOf", "oneOf", "allOf", "prefixItems"};

void write_kimi_schema(core::utils::JsonWriter& writer,
                       simdjson::dom::element element,
                       bool needs_type,
                       std::string_view fallback_type = {});

[[nodiscard]] bool is_false(simdjson::dom::element element) {
    bool value = true;
    return element.get(value) == simdjson::SUCCESS && !value;
}

void write_kimi_schema_list(core::utils::JsonWriter& writer, simdjson::dom::array list) {
    auto scope = writer.array();
    bool first = true;
    for (const auto item : list) {
        if (!first) writer.comma();
        write_kimi_schema(writer, item, true);
        first = false;
    }
}

void write_kimi_schema(core::utils::JsonWriter& writer,
                       simdjson::dom::element element,
                       bool needs_type,
                       std::string_view fallback_type) {
    simdjson::dom::object object;
    if (element.get(object) != simdjson::SUCCESS) {
        writer.raw(simdjson::to_string(element));
        return;
    }

    // Tuple forms become `prefixItems` plus an object (or absent) `items`;
    // a closed tuple becomes a `maxItems` bound.
    simdjson::dom::element items;
    simdjson::dom::array tuple;
    const bool has_items = object["items"].get(items) == simdjson::SUCCESS;
    const bool is_tuple = has_items && items.get(tuple) == simdjson::SUCCESS;
    const bool items_is_bool = has_items && items.is_bool();
    simdjson::dom::array prefix;
    const bool has_prefix = object["prefixItems"].get(prefix) == simdjson::SUCCESS;
    simdjson::dom::element additional;
    const bool has_additional = object["additionalItems"].get(additional) == simdjson::SUCCESS;
    std::optional<int64_t> max_items;
    if (int64_t current = 0; object["maxItems"].get(current) == simdjson::SUCCESS) {
        max_items = current;
    }
    std::optional<simdjson::dom::element> rest_items;
    std::optional<int64_t> bound;
    if (is_tuple) {
        if (has_additional && additional.is_object()) {
            rest_items = additional;
        } else if (has_additional && is_false(additional)) {
            bound = static_cast<int64_t>(tuple.size());
        }
    } else if (items_is_bool && is_false(items)) {
        bound = has_prefix ? static_cast<int64_t>(prefix.size()) : 0;
    }
    if (bound && max_items) bound = std::min(*bound, *max_items);

    auto scope = writer.object();
    bool first = true;
    const auto next = [&](std::string_view key) -> core::utils::JsonWriter& {
        if (!first) writer.comma();
        first = false;
        return writer.key(key);
    };
    bool has_type = false;
    for (const auto field : object) {
        const std::string_view key = field.key;
        if (key == "additionalItems" || (key == "items" && (is_tuple || items_is_bool))
            || (key == "maxItems" && bound) || (key == "type" && !fallback_type.empty())) {
            continue;
        }
        has_type = has_type || key == "type";
        simdjson::dom::object map;
        simdjson::dom::array list;
        if (std::ranges::find(kKimiSchemaKeys, key) != kKimiSchemaKeys.end()
            && field.value.is_object()) {
            next(key);
            write_kimi_schema(writer, field.value, true);
        } else if (std::ranges::find(kKimiSchemaMapKeys, key) != kKimiSchemaMapKeys.end()
                   && field.value.get(map) == simdjson::SUCCESS) {
            next(key);
            auto members = writer.object();
            bool first_member = true;
            for (const auto member : map) {
                // MFJS rejects a boolean property schema (probed live
                // 2026-12-23) but accepts the object forms: `true` is `{}`,
                // `false` is `{"not":{}}` (dropping it would allow it).
                const bool boolean_property = key == "properties" && member.value.is_bool();
                if (!first_member) writer.comma();
                first_member = false;
                writer.key(member.key);
                if (boolean_property) {
                    writer.raw(is_false(member.value) ? R"({"not":{}})" : "{}");
                } else {
                    write_kimi_schema(writer, member.value, true);
                }
            }
        } else if (std::ranges::find(kKimiSchemaListKeys, key) != kKimiSchemaListKeys.end()
                   && field.value.get(list) == simdjson::SUCCESS) {
            next(key);
            write_kimi_schema_list(writer, list);
        } else {
            next(key).raw(simdjson::to_string(field.value));
        }
    }
    if (is_tuple && !has_prefix) {
        next("prefixItems");
        write_kimi_schema_list(writer, tuple);
    }
    if (rest_items) {
        next("items");
        write_kimi_schema(writer, *rest_items, true);
    }
    if (bound) next("maxItems").number(*bound);
    if (!fallback_type.empty()) {
        next("type").str(fallback_type);
    } else if (needs_type && !has_type
               && !core::utils::json::schema::has_schema_combinator(object)) {
        next("type").str(core::utils::json::schema::inferred_type_name(object));
    }
}

[[nodiscard]] std::string normalize_kimi_tool_schema(
    std::string_view schema,
    bool normalize_root_property) {
    simdjson::dom::parser parser;
    parser.number_as_string(true);
    simdjson::padded_string padded(schema);
    simdjson::dom::element root;
    if (parser.parse(padded).get(root) != simdjson::SUCCESS) {
        return std::string(schema);
    }
    core::utils::JsonWriter writer(schema.size() + 128);
    // MFJS requires exactly `"type":"object"` on a parameters root, even
    // beside anyOf/oneOf, and rejects a type array there (probed live
    // 2026-12-12; kimi-code #6273). A property schema's type is inferred
    // like any other position.
    write_kimi_schema(writer, root, true,
                      normalize_root_property ? std::string_view{} : "object");
    return std::move(writer).take();
}


[[nodiscard]] std::optional<std::string> serialize_kimi_builtin_tool(const Tool& tool) {
    const auto& def = tool.function;
    if (!def.name.starts_with('$')) return std::nullopt;

    std::string payload;
    payload.reserve(def.name.size() + 48);
    payload += R"({"type":"builtin_function","function":{"name":")";
    payload += core::utils::escape_json_string(def.name);
    payload += R"("}})";
    return payload;
}

[[nodiscard]] std::string sanitize_os_version(std::string version) {
    std::string sanitized;
    sanitized.reserve(version.size());
    for (char c : version) {
        // Keep only printable ASCII that's safe for HTTP headers.
        // Remove: # < > [ ] { } \ | ` and control characters.
        if (c >= 32 && c < 127
            && c != '#' && c != '<' && c != '>'
            && c != '[' && c != ']' && c != '{' && c != '}'
            && c != '\\' && c != '|' && c != '`') {
            sanitized.push_back(c);
        }
    }

    std::string result;
    result.reserve(sanitized.size());
    bool last_was_space = false;
    for (char c : sanitized) {
        if (c == ' ') {
            if (!last_was_space) {
                result.push_back(c);
                last_was_space = true;
            }
        } else {
            result.push_back(c);
            last_was_space = false;
        }
    }

    const size_t start = result.find_first_not_of(" \t");
    const size_t end = result.find_last_not_of(" \t");
    if (start == std::string::npos) return "unknown";
    return result.substr(start, end - start + 1);
}

[[nodiscard]] const cpr::Header& cached_kimi_metadata_headers() {
    static const cpr::Header kCachedHeaders = [] {
        // Cache machine metadata only. Device identity belongs to the token
        // and must not read or create the default account's state here.
        auto raw = core::auth::KimiOAuthFlow::getCommonHeaders({});
        if (raw.count("X-Msh-Os-Version")) {
            raw["X-Msh-Os-Version"] = sanitize_os_version(raw["X-Msh-Os-Version"]);
        }

        cpr::Header headers;
        for (const auto& [key, value] : raw) {
            headers[key] = value;
        }
        return headers;
    }();
    return kCachedHeaders;
}

/// Fold the `/usages` reading into the header-derived state: its windows
/// replace same-labelled header windows, and its plan details are kept.
void merge_kimi_usage(RateLimitInfo& info, RateLimitInfo usage) {
    for (auto& incoming : usage.usage_windows) {
        const auto existing = std::ranges::find(
            info.usage_windows, incoming.label, &UsageWindow::label);
        if (existing == info.usage_windows.end()) {
            info.usage_windows.push_back(std::move(incoming));
        } else {
            existing->utilization = incoming.utilization;
            if (incoming.resets_at > 0) existing->resets_at = incoming.resets_at;
        }
    }
    info.is_rate_limited |= usage.is_rate_limited;
    info.subscription = std::move(usage.subscription);
}

[[nodiscard]] bool read_usage_object(simdjson::dom::object usage_obj,
                                     ParseResult& out) {
    ParseResult parsed;
    if (!parse_openai_usage(usage_obj, parsed)) return false;
    if (parsed.prompt_tokens == 0 && parsed.completion_tokens == 0) return false;
    out = parsed;
    return true;
}

// ─── Completion budget ───────────────────────────────────────────────────────

/// Conservative token estimate for one run of text. Not a tokenizer: UTF-8 and
/// code/tool-heavy payloads need more headroom than chars/4.
[[nodiscard]] std::size_t estimate_text_tokens(std::string_view text) noexcept {
    std::size_t ascii = 0;
    std::size_t non_ascii = 0;
    for (const unsigned char ch : text) {
        if (ch < 128) ++ascii;
        else ++non_ascii;
    }
    return (ascii + 2) / 3 + (non_ascii + 1) / 2;
}

/// Prompt side of the request, in tokens: system layers, history and tool
/// schemas. Media is charged at a flat per-asset rate so base64 payloads are
/// never mistaken for text. Deliberately not QwenRequestBudget: a protocol
/// must not depend on another vendor's provider, and this count also includes
/// the prompt plan and continuation items that budget does not.
[[nodiscard]] std::size_t estimate_prompt_tokens(const ChatRequest& request) {
    std::size_t tokens = 4'096; // Framing the estimator cannot see.
    // The wire carries the system prompt from the plan's layers when a plan is
    // present (the shared Serializer and AnthropicSerializer agree on this),
    // so the system message is skipped there: counting both would charge the
    // same bytes twice and shrink the completion budget by a whole prompt.
    const bool plan_owns_system = !request.prompt_plan.empty();
    for (const auto& layer : request.prompt_plan.layers()) {
        tokens += estimate_text_tokens(layer.content);
    }
    for (const auto& message : request.messages) {
        if (plan_owns_system && message.role == "system") continue;
        tokens += 8 + estimate_text_tokens(message.content)
            + estimate_text_tokens(message.reasoning_content);
        for (const auto& call : message.tool_calls) {
            tokens += 16 + estimate_text_tokens(call.function.name)
                + estimate_text_tokens(call.function.arguments);
        }
        for (const auto& part : message.content_parts) {
            if (part.type == ContentPartType::Image) {
                tokens += 4'096;
            } else if (part.type == ContentPartType::Video) {
                tokens += 32'768;
            } else if (part.type == ContentPartType::Text
                       && message.content.find(part.text) == std::string::npos) {
                tokens += estimate_text_tokens(part.text);
            }
        }
        for (const auto& item : message.continuation_items) {
            tokens += estimate_text_tokens(item.payload);
        }
    }
    for (const auto& tool : request.tools) {
        tokens += estimate_text_tokens(
                      core::tools::schema::canonical_input_schema(tool.function))
            + estimate_text_tokens(tool.function.name)
            + estimate_text_tokens(tool.function.description) + 16;
    }
    return tokens;
}

/// Live catalog window first, then the Kimi trait table, then the registry.
[[nodiscard]] int64_t resolve_context_window(const ChatRequest& request) {
    if (request.catalog_context_window.has_value()
        && *request.catalog_context_window > 0) {
        return *request.catalog_context_window;
    }
    if (const int32_t known = kimi_model_context_window(request.model); known > 0) {
        return known;
    }
    if (const auto card = ModelRegistry::instance().lookup(request.model);
        card && card->context_window > 0) {
        return card->context_window;
    }
    return 0;
}

} // namespace

// ─────────────────────────────────────────────────────────────────────────────
// Kimi-specific SSE parsing — handles reasoning_content for K2.5 models
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief Parse Kimi SSE chunk, handling both content and reasoning_content.
 * 
 * Kimi K2.5 models return reasoning_content for thinking tokens and content
 * for the actual response. We collect both as they represent the model's output.
 */
struct KimiParseResult {
    std::string content;
    std::string reasoning_content;
    std::vector<ToolCall> tools;
    std::string finish_reason;
    ParseResult usage;
};

[[nodiscard]] KimiParseResult parse_kimi_sse_chunk(std::string_view json_str) {
    thread_local simdjson::dom::parser parser;
    const core::utils::json::ParserRetentionGuard parser_guard{parser};
    simdjson::padded_string ps(json_str);
    simdjson::dom::element doc;
    if (parser.parse(ps).get(doc) != simdjson::SUCCESS) {
        return {};
    }

    KimiParseResult result;

    // Kimi can emit usage in top-level "usage" (OpenAI-style) or in
    // "choices[i].usage" (vendor-specific streaming chunks).
    simdjson::dom::object usage_obj;
    bool has_usage = false;
    if (doc["usage"].get(usage_obj) == simdjson::SUCCESS
        && read_usage_object(usage_obj, result.usage)) {
        has_usage = true;
    }

    simdjson::dom::array choices;
    if (doc["choices"].get(choices) != simdjson::SUCCESS) {
        return result;
    }

    for (simdjson::dom::element choice : choices) {
        if (!has_usage) {
            simdjson::dom::object choice_usage;
            if (choice["usage"].get(choice_usage) == simdjson::SUCCESS
                && read_usage_object(choice_usage, result.usage)) {
                has_usage = true;
            }
        }

        std::string_view reason;
        if (choice["finish_reason"].get(reason) == simdjson::SUCCESS && !reason.empty()) {
            result.finish_reason = std::string(reason);
        }

        simdjson::dom::object delta;
        if (choice["delta"].get(delta) != simdjson::SUCCESS) continue;

        // delta.content
        std::string_view c;
        if (delta["content"].get(c) == simdjson::SUCCESS) {
            result.content = std::string(c);
        }

        // Thinking stream: Moonshot uses reasoning_content; vLLM/OpenRouter
        // gateways may speak reasoning or reasoning_details instead.
        static constexpr std::array<std::string_view, 3> kReasoningKeys{{
            "reasoning_content", "reasoning_details", "reasoning",
        }};
        for (const auto key : kReasoningKeys) {
            std::string_view rc;
            if (delta[key].get(rc) == simdjson::SUCCESS && rc.size() > 0) {
                result.reasoning_content.append(rc.data(), rc.size());
                break;
            }
        }

        // delta.tool_calls
        simdjson::dom::array tool_calls_arr;
        if (delta["tool_calls"].get(tool_calls_arr) == simdjson::SUCCESS) {
            for (simdjson::dom::element tc : tool_calls_arr) {
                ToolCall call;
                int64_t index_v = -1;
                if (tc["index"].get(index_v) == simdjson::SUCCESS) {
                    call.index = static_cast<int>(index_v);
                }

                std::string_view id_v;
                if (tc["id"].get(id_v) == simdjson::SUCCESS) {
                    call.id = std::string(id_v);
                }

                std::string_view type_v;
                if (tc["type"].get(type_v) == simdjson::SUCCESS) {
                    call.type = std::string(type_v);
                }

                simdjson::dom::object func;
                if (tc["function"].get(func) == simdjson::SUCCESS) {
                    std::string_view name_v;
                    if (func["name"].get(name_v) == simdjson::SUCCESS) {
                        call.function.name = std::string(name_v);
                    }
                    std::string_view args_v;
                    if (func["arguments"].get(args_v) == simdjson::SUCCESS) {
                        call.function.arguments = std::string(args_v);
                    }
                }

                result.tools.push_back(std::move(call));
            }
        }
    }
    return result;
}

// ─────────────────────────────────────────────────────────────────────────────
// KimiProtocol
// ─────────────────────────────────────────────────────────────────────────────

std::string KimiProtocol::serialize(const ChatRequest& req) const {
    Serializer::Options options = serializer_options();
    options.system_prompt_layout = Serializer::SystemPromptLayout::DynamicTail;
    const KimiThinkingRequestPolicy thinking =
        resolve_kimi_thinking_policy(req);
    options.reasoning_content_policy = thinking.preserve_history
        ? Serializer::ReasoningContentPolicy::EveryAssistant
        : Serializer::ReasoningContentPolicy::NonEmptyOwned;
    options.reasoning_protocol = std::string(name());
    options.max_tokens_field = "max_completion_tokens";
    options.transform_tool_schema = normalize_kimi_tool_schema;
    options.serialize_tool_override = serialize_kimi_builtin_tool;

    std::string payload = Serializer::serialize(req, options);
    if (payload.ends_with('}')) {
        payload.pop_back();
        append_extra_fields(payload, req);
        if ((stream_usage_ || req.stream_include_usage) && req.stream) {
            payload += R"(,"stream_options":{"include_usage":true})";
        }
        payload += '}';
    }
    return payload;
}

void KimiProtocol::prepare_request(ChatRequest& request) {
    // The managed catalog can declare that a model is served on a different
    // wire (`protocol: "anthropic"` | `"response"`). Chat Completions sent to
    // such a model fails with an opaque server error, so name the real cause.
    if (request.catalog_wire_protocol.has_value()
        && !request.catalog_wire_protocol->empty()) {
        throw std::invalid_argument(std::format(
            "This Kimi endpoint serves '{}' on its '{}' wire, which the Kimi "
            "provider here does not speak. Pick a model the endpoint serves on "
            "the OpenAI-compatible wire.",
            request.model,
            *request.catalog_wire_protocol));
    }

    const int64_t window = resolve_context_window(request);
    if (window <= 0) return;

    // kimi-code: cap = min(requested, window - usedContextTokens), floored at 1.
    const int64_t room =
        window - static_cast<int64_t>(estimate_prompt_tokens(request));
    if (room <= 0) {
        request.max_tokens = 1;
        return;
    }
    const int64_t ceiling = request.max_tokens.has_value()
        ? std::min<int64_t>(*request.max_tokens, room)
        : room;
    request.max_tokens = static_cast<int>(std::max<int64_t>(1, ceiling));
}

void KimiProtocol::prepare_media_uploads(ChatRequest& request,
                                         std::string_view base_url,
                                         const core::auth::AuthInfo& auth,
                                         const ProtocolRequester& requester) {
    omit_videos_past_frame_limit(request);
    for (auto& msg : request.messages) {
        for (auto& part : msg.content_parts) {
            const auto& file = part.media_file();
            if (part.type != ContentPartType::Video || file.empty() || !part.url.empty()) {
                continue;
            }

            // One that can no longer be read is serialized as a note saying
            // so (see HttpLLMProvider::validate_request).
            std::error_code ec;
            const auto size = std::filesystem::file_size(file, ec);
            if (ec || size == 0) {
                continue;
            }
            if (size > kMaxLocalVideoBytes) {
                throw std::runtime_error(std::format(
                    "Video input file '{}' is {} bytes, which exceeds the {} MB limit.",
                    part.path,
                    size,
                    kMaxLocalVideoBytes / (1024ULL * 1024ULL)));
            }

            std::string mime_type = part.mime_type.empty()
                ? core::utils::mime::guess_type(part.path, false)
                : part.mime_type;
            if (!is_video_mime(mime_type)) {
                throw std::runtime_error("Video input file does not have a video MIME type: " + part.path);
            }

            // A snapshot is named by its contents, so its key names them too.
            const std::string cache_key = video_upload_cache_key(file, size, base_url, auth);
            if (auto cached_id = cached_video_upload_id(cache_key); cached_id.has_value()) {
                part.url = "ms://" + *cached_id;
                part.media_id = *cached_id;
                part.mime_type = std::move(mime_type);
                continue;
            }

            // The provider performs the upload, so the request is decided
            // like every other request this call makes.
            if (!requester) {
                throw std::runtime_error(
                    "Kimi video upload needs the provider's transport");
            }
            const protocols::ProtocolResponse response = requester(protocols::ProtocolRequest{
                .url = append_path(base_url, "/files"),
                .headers = multipart_headers(build_headers(auth)),
                .multipart = cpr::Multipart{
                    {"file", cpr::File{file, std::filesystem::path(part.path).filename().string()}},
                    {"purpose", "video"},
                },
                .timeout = std::chrono::milliseconds{kVideoUploadTimeoutMs},
            });

            if (!response.error.empty()) {
                throw std::runtime_error("Kimi video upload failed: " + response.error);
            }
            if (response.status_code < 200 || response.status_code >= 300) {
                throw std::runtime_error(std::format(
                    "Kimi video upload failed with HTTP {}: {}",
                    response.status_code,
                    kimi_upload_error(response)));
            }

            std::string file_id = parse_uploaded_file_id(response.body);
            if (file_id.empty()) {
                throw std::runtime_error("Kimi video upload response did not include a file id.");
            }

            part.url = "ms://" + file_id;
            part.media_id = file_id;
            part.mime_type = std::move(mime_type);
            cache_video_upload_id(cache_key, std::move(file_id));
        }
    }
}

void KimiProtocol::append_extra_fields(std::string& payload, const ChatRequest& req) const {
    // kimi-cli uses one stable cache key per agent session. This lets Kimi's
    // automatic prefix cache survive tool turns without changing semantics.
    const std::string_view prompt_cache_key = req.prompt_cache_key.empty()
        ? std::string_view{req.session_id}
        : std::string_view{req.prompt_cache_key};
    if (!prompt_cache_key.empty()) {
        payload += R"(,"prompt_cache_key":")";
        payload += core::utils::escape_json_string(prompt_cache_key);
        payload += '"';
    }

    // Pin the cache TTL the provider config asked for. Omitting the field is
    // the documented 5-minute default, so only the extended TTL is spelled
    // out (`prompt_cache_options.mode` supports just "implicit").
    if (cache_ttl_ == PromptCacheTtl::Extended) {
        payload += R"(,"prompt_cache_options":{"mode":"implicit","ttl":"1h"})";
    }

    const KimiThinkingRequestPolicy thinking =
        resolve_kimi_thinking_policy(req);
    if (!thinking.supported || thinking.dialect == KimiThinkingDialect::None) {
        return;
    }

    if (thinking.dialect == KimiThinkingDialect::PublicK3Effort) {
        payload += R"(,"reasoning_effort":")";
        payload += thinking.effort;
        payload += '"';
        return;
    }

    if (!thinking.enabled) {
        append_kimi_thinking(payload, "disabled");
        return;
    }

    // Managed K3 accepts effort inside thinking; K2 thinking is controlled by
    // type alone and can reject the legacy effort field.
    append_kimi_thinking(
        payload,
        "enabled",
        thinking.send_effort ? thinking.effort : std::string_view{});
}

ReasoningCapabilities KimiProtocol::reasoning_capabilities(
    std::string_view model) const noexcept {
    return kimi_reasoning_capabilities(model);
}

PromptCacheProfile KimiProtocol::prompt_cache_profile(
    std::string_view model) const noexcept {
    using namespace std::chrono_literals;
    // A hit retains the TTL locked at the prefix's first write, even when a
    // later request asks for 1h. The API does not report that effective TTL.
    // Use the shortest supported lifetime and write price for expiry notices
    // and renewal budgets; assuming the requested tier could miss a 5m expiry
    // or authorize more replays than a cold write would cost.
    auto profile = PromptCacheProfile::documented(
        std::chrono::seconds{5min},
        /*replay_renews=*/true);
    // `system` messages carrying `tools` / `unload_tools` (kimi-code
    // dynamically_loaded_tools), on models whose catalog sets
    // `supports_dynamic_tools`.
    profile.tool_changes_in_conversation = true;
    // Observed on Kimi Code (k3.1-pro and kimi-for-coding, 2026-12-22): another
    // effort read only the shared system prompt and tools; the first effort's
    // cache stayed warm.
    profile.keyed_by_effort = is_kimi_k3_model(model)
        || core::utils::ascii::iequals(model, "kimi-for-coding");
    // A Kimi Code endpoint publishes its own estimate, which is longer.
    if (const auto lifetime = cache_lifetimes_->find(model)) {
        profile.ttl = *lifetime;
        profile.basis = PromptCacheBasis::Estimated;
    }
    if (is_kimi_k3_model(model)) {
        profile = profile.with_costs(
            /*read_percent=*/10, /*write_percent=*/100);
    }
    return profile;
}

cpr::Header KimiProtocol::build_headers(const core::auth::AuthInfo& auth) const {
    cpr::Header headers{
        {"Content-Type", "application/json"},
        {"Accept",       "text/event-stream"},
        {"User-Agent",   core::auth::KimiOAuthFlow::getUserAgent()},
    };
    
    // Add Kimi-specific X-Msh-* headers for device identification.
    cpr::Header kimi_headers = cached_kimi_metadata_headers();
    
    // CRITICAL: Use device_id from OAuth token if available.
    // The X-Msh-Device-Id header MUST match the device_id claim in the JWT token,
    // otherwise the server returns 401 Authentication failed.
    // The device_id is passed via auth.properties from OAuthCredentialSource.
    //
    // An OAuth credential without that claim gets NO header rather than this
    // process's persisted id: that id belongs to a different login, so sending
    // it would misreport which device owns the token. Building headers must
    // also stay free of filesystem side effects. kimi-code can always send one
    // because it mints and persists the identity it logged in with.
    auto it = auth.properties.find("device_id");
    if (it != auth.properties.end() && !it->second.empty()) {
        kimi_headers["X-Msh-Device-Id"] = it->second;
    } else if (!auth.properties.contains("oauth")) {
        static const auto default_device_id =
            core::auth::KimiSessionStore().device_id();
        kimi_headers["X-Msh-Device-Id"] = default_device_id;
    }
    
    for (const auto& [key, value] : kimi_headers) {
        headers[key] = value;
    }
    
    // Add auth headers (e.g., Authorization: Bearer <token>)
    for (const auto& [key, value] : auth.headers) {
        headers[key] = value;
    }
    
    return headers;
}

[[nodiscard]] bool kimi_quota_exhausted(const HttpResponse& response) noexcept;

std::string KimiProtocol::format_error_message(const HttpResponse& response) const {
    const int code = response.status_code;
    
    // Try to extract Kimi's error message from the JSON body
    std::string kimi_message;
    if (!response.body.empty()) {
        thread_local simdjson::dom::parser parser;
        const core::utils::json::ParserRetentionGuard parser_guard{parser};
        simdjson::padded_string ps(response.body);
        simdjson::dom::element doc;
        if (parser.parse(ps).get(doc) == simdjson::SUCCESS) {
            // Kimi error format varies, try common patterns
            std::string_view msg;
            if (doc["error"]["message"].get(msg) == simdjson::SUCCESS) {
                kimi_message = std::string(msg);
            } else if (doc["message"].get(msg) == simdjson::SUCCESS) {
                kimi_message = std::string(msg);
            }
        }
    }
    
    // Moonshot support traces a failure by the x-trace-id it answered with.
    const auto trace_id = find_header_case_insensitive(response.headers, "x-trace-id");
    const std::string trace = trace_id && !trace_id->empty()
        ? std::format(" (trace id {})", *trace_id) : std::string{};

    // The structured code sits in error.type, not in the message.
    if (kimi_quota_exhausted(response)) {
        return "[Kimi API Error " + std::to_string(code) + ": Plan quota exhausted. "
               "This is not a transient rate limit — wait for the "
               "5-hour, weekly or monthly window to reset (the status "
               "line shows each), or upgrade the Kimi Code plan. "
               + (kimi_message.empty() ? std::string{} : kimi_message)
               + "]" + trace;
    }

    switch (code) {
        case 400:
            return "[Kimi API Error 400: Bad request. " +
                   (kimi_message.empty() 
                       ? std::string("The request body is malformed or contains invalid parameters.")
                       : kimi_message) + "]" + trace;
        
        case 401:
            return "[Kimi API Error 401: Authentication failed. "
                   "If using OAuth, ensure the X-Msh-* headers are present and "
                   "the token region matches the endpoint "
                   "(auth.kimi.ai / api.kimi.ai internationally, "
                   "auth.kimi.com / api.kimi.com in mainland China). "
                   "If using an API key, check your KIMI_API_KEY is valid.]";

        case 402:
            return "[Kimi API Error 402: Membership expired or payment required. "
                   "Please renew your Kimi plan to continue using this model.]";
        
        case 403:
            return "[Kimi API Error 403: Permission denied. Your account may not have access to "
                   "this model or feature, or your quota may be exhausted. "
                   + (kimi_message.empty() ? std::string{} : kimi_message + " ")
                   + "Check your plan at https://www.kimi.com/code (Kimi Code) or "
                     "https://platform.moonshot.ai (API keys).]" + trace;
        
        case 404:
            return "[Kimi API Error 404: Model or endpoint not found. Verify the model name "
                   "is correct. Public API models include kimi-k3 and kimi-k2.7-code; "
                   "the Kimi Code subscription endpoint uses k3.]";
        
        case 429:
            return "[Kimi API Error 429: Rate limit exceeded. Please reduce request frequency. "
                   + (kimi_message.empty() ? std::string{} : kimi_message)
                   + "]" + trace;
        
        case 500:
            return "[Kimi API Error 500: Internal server error. This is a temporary issue on "
                   "Moonshot AI's side. Please retry with exponential backoff.]";
        
        case 502:
            return "[Kimi API Error 502: Bad gateway. Kimi is experiencing connectivity issues. "
                   "Please retry with exponential backoff.]";
        
        case 503:
            return "[Kimi API Error 503: Service unavailable. Kimi may be undergoing maintenance. "
                   "Please retry with exponential backoff.]";
        
        case 504:
            return "[Kimi API Error 504: Gateway timeout. The request timed out at Kimi's edge. "
                   "Consider reducing context size, then retry.]";
        
        default:
            if (code >= 500) {
                return "[Kimi API Error " + std::to_string(code) + ": Server error. "
                       "This is a temporary issue on Moonshot AI's side. Please retry.]" + trace;
            } else if (code >= 400) {
                return "[Kimi API Error " + std::to_string(code) + ": Client error. " +
                       (kimi_message.empty() ? "" : "Details: " + kimi_message + " ") + 
                       "See https://platform.moonshot.ai for API documentation.]" + trace;
            }
            return "[Kimi API Error " + std::to_string(code) + "]";
    }
}

[[nodiscard]] bool kimi_quota_exhausted(const HttpResponse& response) noexcept {
    if (response.status_code != 429 && response.status_code != 403) return false;
    const std::string_view body = response.body;
    if (body.empty()) return false;
    // Structured Moonshot code plus billing wording from kimi-code's
    // classifyKimiQuotaError. Bare "quota" is too broad (RPM token quota).
    if (body.find("exceeded_current_quota_error") != std::string_view::npos) {
        return true;
    }
    std::string lower;
    lower.reserve(body.size());
    for (const unsigned char c : body) {
        lower.push_back(static_cast<char>(std::tolower(c)));
    }
    // A used-up plan can also arrive as a 403 "You've reached your ... usage
    // limit" (kimi-code #6838). The apostrophe varies, so it is not matched.
    if (response.status_code == 403) {
        return lower.find("reached") != std::string::npos
            && lower.find("usage limit") != std::string::npos;
    }
    return lower.find("exceeded your current") != std::string::npos
        || lower.find("check your account balance") != std::string::npos
        || lower.find("insufficient balance") != std::string::npos
        || lower.find("please recharge") != std::string::npos
        || lower.find("recharge your account") != std::string::npos
        || lower.find("in arrears") != std::string::npos;
}

bool KimiProtocol::is_retryable(const HttpResponse& response) const noexcept {
    if (kimi_quota_exhausted(response)) return false;
    // kimi-code's isRetryableGenerateError: 408 (request timeout), 409
    // (lock/conflict timeout), 429 (rate limit), 5xx (server errors) and 529
    // (provider overloaded). Deterministic 4xx stay fatal.
    switch (response.status_code) {
        case 408:
        case 409:
        case 429:
        case 500:
        case 502:
        case 503:
        case 504:
        case 529:
            return true;
        default:
            return false;
    }
}

void KimiProtocol::on_response(const HttpResponse& response) {
    last_rate_limit_ = parse_rate_limit_headers(response.headers, response.status_code);
}

void KimiProtocol::prepare_headers(cpr::Header& headers,
                                   const ChatRequest&,
                                   std::string_view base_url) {
    usage_prefetch_.drop();
    if (!usage_ || !is_kimi_code_endpoint_path(base_url)) return;
    cache_lifetimes_->refresh_in_background(base_url, headers);
    usage_prefetch_.start([usage = usage_, base = std::string(base_url), headers] {
        return usage->read(base, headers);
    });
}

void KimiProtocol::enrich_rate_limit(std::string_view base_url,
                                     const cpr::Header& request_headers,
                                     const HttpResponse&) {
    // Kimi Code answers with no rate-limit headers; `/usages` is the only
    // quota source (kimi-code reads it for /usage and its status line).
    if (!usage_ || !is_kimi_code_endpoint_path(base_url)) return;
    auto usage = usage_prefetch_.take([&] { return usage_->read(base_url, request_headers); });
    if (usage) merge_kimi_usage(last_rate_limit_, std::move(*usage));
}

QuotaReading KimiProtocol::refresh_rate_limit(std::string_view base_url,
                                      const cpr::Header& request_headers,
                                      std::string_view) {
    if (!usage_ || !is_kimi_code_endpoint_path(base_url)) return QuotaReading::Unavailable;
    cache_lifetimes_->refresh_in_background(base_url, request_headers);
    auto usage = usage_->read(base_url, request_headers);
    if (!usage) return QuotaReading::Failed;
    merge_kimi_usage(last_rate_limit_, std::move(*usage));
    return QuotaReading::Read;
}

std::shared_ptr<IUsageResets> KimiProtocol::usage_resets(
    std::string_view base_url, UsageResetCredentialSource credentials) const {
    return kimi::make_usage_resets(base_url, std::move(credentials));
}

ParseResult KimiProtocol::parse_event(std::string_view raw_event) {
    sse::ParsedEventView parsed;
    if (!sse::parse_event_payload(raw_event, parsed)) return {};
    const std::string_view json_sv = parsed.data;

    if (parsed.is_done) {
        // Kimi names the reason on the chunk before `[DONE]`, but the turn is
        // closed by this one: without it a reply cut at the output limit
        // reads as finished.
        ParseResult r;
        r.done = true;
        r.stop_reason = std::exchange(stop_reason_, {});
        return r;
    }
    if (auto failure = json_stream_error(json_sv)) return std::move(*failure);

    ParseResult result;
    auto kimi_result = parse_kimi_sse_chunk(json_sv);
    result.prompt_tokens = kimi_result.usage.prompt_tokens;
    result.completion_tokens = kimi_result.usage.completion_tokens;
    result.cached_prompt_tokens = kimi_result.usage.cached_prompt_tokens;
    result.cache_creation_prompt_tokens =
        kimi_result.usage.cache_creation_prompt_tokens;
    result.reasoning_tokens = kimi_result.usage.reasoning_tokens;
    result.stop_reason = map_openai_finish_reason(kimi_result.finish_reason);
    if (!result.stop_reason.empty()) stop_reason_ = result.stop_reason;

    // Create chunk with content, reasoning_content, and tools
    // Kimi can send both reasoning_content and content/tool_calls in the same or different deltas
    if (!kimi_result.content.empty() || 
        !kimi_result.reasoning_content.empty() || 
        !kimi_result.tools.empty()) {
        StreamChunk chunk;
        chunk.content = std::move(kimi_result.content);
        chunk.reasoning_content = std::move(kimi_result.reasoning_content);
        if (!chunk.reasoning_content.empty()) {
            chunk.reasoning_protocol = std::string(name());
        }
        chunk.tools   = std::move(kimi_result.tools);
        result.chunks.push_back(std::move(chunk));
    }

    return result;
}

} // namespace core::llm::protocols
