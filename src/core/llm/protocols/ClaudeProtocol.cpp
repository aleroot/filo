#include "ClaudeProtocol.hpp"
#include "SseUtils.hpp"
#include "../Models.hpp"
#include "../ModelRegistry.hpp"
#include "../ClaudeModelTraits.hpp"
#include "../ClaudeBilling.hpp"
#include "../ClaudeUsageResets.hpp"
#include "../../logging/Logger.hpp"
#include "../../utils/JsonUtils.hpp"
#include "../../utils/StringUtils.hpp"
#include "../../utils/AsciiUtils.hpp"
#include "../../utils/TimeUtils.hpp"
#include "../../utils/Uuid.hpp"
#include "../../tools/StrictToolSchema.hpp"
#include "../../tools/ToolSchema.hpp"
#include "../StrictToolPolicy.hpp"
#include "../transport/HttpHeaderUtils.hpp"
#include <cpr/cpr.h>
#include <simdjson.h>
#include <curl/curl.h>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <array>
#include <format>
#include <type_traits>
#include <variant>
#include <chrono>
#include <cstdio>
#include <cctype>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace core::llm::protocols {

namespace {
    constexpr std::string_view ANTHROPIC_BETA_CONTEXT_1M = "context-1m-2025-08-07";

    struct HeaderWindowDef {
        std::string_view suffix;
        std::string_view label;
    };

    struct ClaudeUsageSnapshot {
        std::vector<UsageWindow> windows;
    };

    struct CachedClaudeUsageSnapshot {
        ClaudeUsageSnapshot value;
        std::chrono::steady_clock::time_point expires_at;
    };

    constexpr auto kClaudeUsageSnapshotTtl = std::chrono::seconds(20);

    [[nodiscard]] std::string lower_header_key(std::string_view value) {
        std::string out;
        out.reserve(value.size());
        for (char ch : value) {
            out.push_back(static_cast<char>(
                std::tolower(static_cast<unsigned char>(ch))));
        }
        return out;
    }

    [[nodiscard]] std::optional<std::string_view>
    find_header_case_insensitive(const cpr::Header& headers, std::string_view key) {
        if (auto it = headers.find(std::string(key)); it != headers.end()) {
            return it->second;
        }

        const std::string key_lower = lower_header_key(key);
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

    // Helper to safely convert string header to int32_t
    int32_t safe_stoi32(std::string_view sv, int32_t default_val = 0) {
        if (sv.empty()) return default_val;
        try {
            return static_cast<int32_t>(std::stoi(std::string(sv)));
        } catch (...) {
            return default_val;
        }
    }

    // Helper to safely convert string header to int64_t
    int64_t safe_stoi64(std::string_view sv, int64_t default_val = 0) {
        if (sv.empty()) return default_val;
        try {
            return std::stoll(std::string(sv));
        } catch (...) {
            return default_val;
        }
    }

    bool try_parse_float(std::string_view sv, float& out) {
        if (sv.empty()) return false;
        try {
            std::size_t parsed = 0;
            const std::string raw(sv);
            const float value = std::stof(raw, &parsed);
            while (parsed < raw.size()
                   && std::isspace(static_cast<unsigned char>(raw[parsed]))) {
                ++parsed;
            }
            if (parsed != raw.size()) return false;
            out = value;
            return true;
        } catch (...) {
            return false;
        }
    }

    [[nodiscard]] float normalize_utilization(float value, bool endpoint_percent) {
        if (endpoint_percent || (value > 1.5f && value <= 100.0f)) {
            value /= 100.0f;
        }
        return std::clamp(value, 0.0f, 1.5f);
    }

    [[nodiscard]] std::optional<float>
    parse_float_element(simdjson::dom::element element) noexcept {
        double as_double = 0.0;
        if (element.get(as_double) == simdjson::SUCCESS) {
            return static_cast<float>(as_double);
        }

        int64_t as_i64 = 0;
        if (element.get(as_i64) == simdjson::SUCCESS) {
            return static_cast<float>(as_i64);
        }

        std::string_view as_string;
        if (element.get(as_string) == simdjson::SUCCESS) {
            float value = 0.0f;
            if (try_parse_float(as_string, value)) return value;
        }
        return std::nullopt;
    }

    bool safe_parse_bool(std::string_view sv, bool default_val = false) {
        if (sv.empty()) return default_val;
        std::string lowered;
        lowered.reserve(sv.size());
        for (char ch : sv) {
            lowered.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
        if (lowered == "1" || lowered == "true" || lowered == "yes") return true;
        if (lowered == "0" || lowered == "false" || lowered == "no") return false;
        return default_val;
    }

    std::string normalized_effort_or_empty(std::string_view raw) {
        std::string normalized = core::utils::str::to_lower_ascii_copy(core::utils::str::trim_ascii_copy(raw));
        std::erase_if(normalized, [](unsigned char ch) {
            return std::isspace(ch);
        });
        if (normalized == "auto" || normalized == "unset" || normalized == "default") {
            return {};
        }
        if (normalized == "x-high" || normalized == "x_high"
            || normalized == "extra-high" || normalized == "extra_high") {
            normalized = "xhigh";
        }
        if (normalized == "low" || normalized == "medium"
            || normalized == "high" || normalized == "xhigh"
            || normalized == "max") {
            return normalized;
        }
        return {};
    }

    // True when the user explicitly turned reasoning off via `/effort off`
    // (mapped to "none"/"off"/"disabled"). Distinct from "auto"/empty, which
    // both normalize to an empty effort but mean "provider default".
    bool effort_explicitly_disabled(std::string_view raw) {
        std::string normalized =
            core::utils::str::to_lower_ascii_copy(core::utils::str::trim_ascii_copy(raw));
        std::erase_if(normalized, [](unsigned char ch) { return std::isspace(ch); });
        return normalized == "none" || normalized == "off" || normalized == "disabled";
    }

    bool ends_with_1m_suffix(std::string_view model) {
        if (model.size() < 4) return false;
        const std::size_t tail = model.size() - 4;
        return model[tail] == '['
            && model[tail + 1] == '1'
            && (model[tail + 2] == 'm' || model[tail + 2] == 'M')
            && model[tail + 3] == ']';
    }

    struct ModelNormalization {
        std::string model;
        bool use_context_1m = false;
    };

    ModelNormalization normalize_requested_claude_model(std::string_view raw_model) {
        ModelNormalization out{
            .model = core::utils::str::trim_ascii_copy(raw_model),
            .use_context_1m = false,
        };
        if (out.model.empty()) return out;

        if (ends_with_1m_suffix(out.model)) {
            out.model = core::utils::str::trim_ascii_copy(std::string_view(out.model).substr(0, out.model.size() - 4));
            out.use_context_1m = true;
        }

        const std::string lowered = core::utils::str::to_lower_ascii_copy(out.model);
        if (lowered == "sonnet") {
            out.model = std::string(claude::kDefaultSonnet);
        } else if (claude::is_fable_alias(lowered)) {
            out.model = std::string(claude::kDefaultFable);
        } else if (lowered == "opus") {
            out.model = std::string(claude::kDefaultOpus);
        } else if (claude::is_opus_55_alias(lowered)) {
            out.model = std::string(claude::kDefaultOpus55);
        } else if (claude::is_opus_56_alias(lowered)) {
            out.model = std::string(claude::kDefaultOpus56);
        } else if (claude::is_sonnet_56_alias(lowered)) {
            out.model = std::string(claude::kDefaultSonnet56);
        } else if (claude::is_sonnet_55_alias(lowered)) {
            out.model = std::string(claude::kDefaultSonnet55);
        } else if (lowered == "haiku") {
            out.model = std::string(claude::kDefaultHaiku);
        } else if (lowered == "opusplan") {
            out.model = std::string(claude::kDefaultSonnet);
        } else if (const auto card = ModelRegistry::instance().lookup(lowered);
                   card && card->provider == "anthropic") {
            out.model = card->canonical_id;
        }

        return out;
    }

    // Parse ISO 8601 timestamp or duration to unix epoch seconds.
    int64_t parse_iso8601_timestamp(std::string_view sv) {
        return core::utils::time::parse_timestamp_or_duration(sv);
    }

    // ── Response lifecycle hook implementations ──────────────────────────────
    // Named with an `impl_` prefix to avoid name-hiding issues when called
    // from member functions that share the same base name (e.g. the virtual
    // override `format_error_message` would shadow a plain `format_error_message`
    // inside the class's own method body due to C++ name-lookup rules).
    // ─────────────────────────────────────────────────────────────────────────

    [[nodiscard]] std::unordered_map<std::string, CachedClaudeUsageSnapshot>&
    claude_usage_cache() {
        static std::unordered_map<std::string, CachedClaudeUsageSnapshot> cache;
        return cache;
    }

    [[nodiscard]] std::mutex& claude_usage_cache_mutex() {
        static std::mutex mutex;
        return mutex;
    }

    [[nodiscard]] std::string trim_trailing_slash(std::string_view url) {
        while (!url.empty() && url.back() == '/') {
            url.remove_suffix(1);
        }
        return std::string(url);
    }

    [[nodiscard]] std::string usage_cache_key(std::string_view base_url,
                                              const cpr::Header& request_headers) {
        std::string key = trim_trailing_slash(base_url);
        const auto auth_header = find_header_case_insensitive(request_headers, "Authorization");
        const std::size_t auth_hash = std::hash<std::string_view>{}(
            auth_header.has_value() ? *auth_header : std::string_view{});
        key += "|auth:";
        key += std::to_string(auth_hash);
        return key;
    }

    [[nodiscard]] std::optional<ClaudeUsageSnapshot>
    load_cached_claude_usage_snapshot(const std::string& key) {
        const auto now = std::chrono::steady_clock::now();
        std::scoped_lock lock(claude_usage_cache_mutex());
        auto& cache = claude_usage_cache();
        auto it = cache.find(key);
        if (it == cache.end()) return std::nullopt;
        if (it->second.expires_at <= now) {
            cache.erase(it);
            return std::nullopt;
        }
        return it->second.value;
    }

    void store_cached_claude_usage_snapshot(std::string key,
                                            const ClaudeUsageSnapshot& snapshot) {
        const auto expires_at = std::chrono::steady_clock::now() + kClaudeUsageSnapshotTtl;
        std::scoped_lock lock(claude_usage_cache_mutex());
        auto& cache = claude_usage_cache();
        cache[std::move(key)] = CachedClaudeUsageSnapshot{snapshot, expires_at};
    }

    void merge_usage_window(RateLimitInfo& info, UsageWindow incoming) {
        auto existing = std::find_if(
            info.usage_windows.begin(),
            info.usage_windows.end(),
            [&](const UsageWindow& current) {
                return current.label == incoming.label;
            });
        if (existing != info.usage_windows.end()) {
            existing->utilization = incoming.utilization;
            if (incoming.resets_at > 0) {
                existing->resets_at = incoming.resets_at;
            }
        } else {
            info.usage_windows.push_back(std::move(incoming));
        }
    }

    void merge_claude_usage_snapshot(RateLimitInfo& info,
                                     const ClaudeUsageSnapshot& snapshot) {
        for (const auto& window : snapshot.windows) {
            merge_usage_window(info, window);
        }
    }

    [[nodiscard]] std::optional<ClaudeUsageSnapshot>
    parse_claude_usage_payload(std::string_view payload) {
        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        simdjson::padded_string padded(payload);
        if (parser.parse(padded).get(doc) != simdjson::SUCCESS) {
            return std::nullopt;
        }

        ClaudeUsageSnapshot snapshot;
        static constexpr std::array kWindows{
            HeaderWindowDef{"five_hour", "5h"},
            HeaderWindowDef{"seven_day", "7d"},
            HeaderWindowDef{"seven_day_oauth_apps", "oauth-apps"},
            HeaderWindowDef{"seven_day_opus", "opus"},
            HeaderWindowDef{"seven_day_sonnet", "sonnet"},
        };

        for (const auto& w : kWindows) {
            simdjson::dom::object obj;
            if (doc[w.suffix].get(obj) != simdjson::SUCCESS) continue;

            simdjson::dom::element utilization_el;
            if (obj["utilization"].get(utilization_el) != simdjson::SUCCESS) continue;
            const auto utilization = parse_float_element(utilization_el);
            if (!utilization.has_value()) continue;

            int64_t resets_at = 0;
            std::string_view resets_at_str;
            if (obj["resets_at"].get(resets_at_str) == simdjson::SUCCESS) {
                resets_at = parse_iso8601_timestamp(resets_at_str);
            }

            snapshot.windows.push_back(UsageWindow{
                .label = std::string(w.label),
                .utilization = normalize_utilization(*utilization, true),
                .resets_at = resets_at,
            });
        }

        simdjson::dom::object extra_usage;
        if (doc["extra_usage"].get(extra_usage) == simdjson::SUCCESS) {
            simdjson::dom::element utilization_el;
            if (extra_usage["utilization"].get(utilization_el) == simdjson::SUCCESS) {
                if (const auto utilization = parse_float_element(utilization_el);
                    utilization.has_value()) {
                    int64_t resets_at = 0;
                    std::string_view resets_at_str;
                    if (extra_usage["resets_at"].get(resets_at_str) == simdjson::SUCCESS) {
                        resets_at = parse_iso8601_timestamp(resets_at_str);
                    }
                    snapshot.windows.push_back(UsageWindow{
                        .label = "overage",
                        .utilization = normalize_utilization(*utilization, true),
                        .resets_at = resets_at,
                    });
                }
            }
        }

        if (snapshot.windows.empty()) return std::nullopt;
        return snapshot;
    }

    [[nodiscard]] bool should_query_claude_usage_endpoint(const cpr::Header& request_headers,
                                                          const HttpResponse& response) {
        if (response.status_code != 200) return false;
        if (!find_header_case_insensitive(request_headers, "Authorization").has_value()) {
            return false;
        }
        return true;
    }

    [[nodiscard]] std::optional<ClaudeUsageSnapshot>
    fetch_claude_usage_snapshot(std::string_view base_url,
                                const cpr::Header& request_headers) {
        std::string url = trim_trailing_slash(base_url);
        url += "/api/oauth/usage";

        cpr::Header headers = request_headers;
        headers["Accept"] = "application/json";
        headers["Content-Type"] = "application/json";

        const cpr::Response response = cpr::Get(
            cpr::Url{url},
            headers,
            cpr::Timeout{1500});

        if (response.error.code != cpr::ErrorCode::OK) {
            return std::nullopt;
        }
        if (response.status_code != 200 || response.text.empty()) {
            return std::nullopt;
        }
        return parse_claude_usage_payload(response.text);
    }

    RateLimitInfo impl_parse_rate_limit_headers(const cpr::Header& headers) {
        RateLimitInfo info;

        // Standard rate limit headers (requests per minute)
        if (auto value = find_header_case_insensitive(headers, "anthropic-ratelimit-requests-limit")) {
            info.requests_limit = safe_stoi32(*value);
        }
        if (auto value = find_header_case_insensitive(headers, "anthropic-ratelimit-requests-remaining")) {
            info.requests_remaining = safe_stoi32(*value);
        }
        if (auto value = find_header_case_insensitive(headers, "anthropic-ratelimit-requests-reset")) {
            info.requests_reset = parse_iso8601_timestamp(*value);
        }

        // Token-based rate limits (tokens per minute)
        if (auto value = find_header_case_insensitive(headers, "anthropic-ratelimit-tokens-limit")) {
            info.tokens_limit = safe_stoi32(*value);
        }
        if (auto value = find_header_case_insensitive(headers, "anthropic-ratelimit-tokens-remaining")) {
            info.tokens_remaining = safe_stoi32(*value);
        }
        if (auto value = find_header_case_insensitive(headers, "anthropic-ratelimit-tokens-reset")) {
            info.tokens_reset = parse_iso8601_timestamp(*value);
        }

        // Retry-after header (present on 429 responses)
        if (auto value = find_header_case_insensitive(headers, "retry-after")) {
            float seconds = 0;
            if (try_parse_float(*value, seconds) && std::isfinite(seconds) && seconds >= 0) {
                info.retry_after = static_cast<int32_t>(std::ceil(std::min<double>(
                    seconds, std::numeric_limits<int32_t>::max())));
            } else {
                const std::string date(*value);
                const auto deadline = curl_getdate(date.c_str(), nullptr);
                if (deadline >= 0) {
                    const auto now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
                    info.retry_after = static_cast<int32_t>(std::clamp<int64_t>(
                        deadline - now, 0, std::numeric_limits<int32_t>::max()));
                }
            }
            if (info.retry_after > 0) {
                info.is_rate_limited = true;
            }
        }

        // Subscription usage windows (for OAuth/claude.ai users).
        // Anthropic returns two windows: a 5-hour rolling window and a 7-day window.
        // The representative-claim header indicates which is currently authoritative.
        // Add new labels here if Anthropic introduces additional windows.
        for (const auto& [window, label] : std::array{
                 HeaderWindowDef{"5h", "5h"},
                 HeaderWindowDef{"7d", "7d"},
                 HeaderWindowDef{"seven_day_oauth_apps", "oauth-apps"},
                 HeaderWindowDef{"seven_day_opus", "opus"},
                 HeaderWindowDef{"seven_day_sonnet", "sonnet"},
                 HeaderWindowDef{"overage", "overage"},
             }) {
            const std::string header_name =
                "anthropic-ratelimit-unified-" + std::string(window) + "-utilization";
            if (auto value = find_header_case_insensitive(headers, header_name)) {
                float val = 0.0f;
                if (try_parse_float(*value, val) && val >= 0.0f) {
                    int64_t window_reset = 0;
                    const std::string reset_header_name =
                        "anthropic-ratelimit-unified-" + std::string(window) + "-reset";
                    if (auto rval = find_header_case_insensitive(headers, reset_header_name)) {
                        window_reset = parse_iso8601_timestamp(*rval);
                    } else if (auto rval2 = find_header_case_insensitive(headers, "anthropic-ratelimit-unified-" + std::string(window) + "-resets-at")) {
                        window_reset = parse_iso8601_timestamp(*rval2);
                    } else if (auto rval3 = find_header_case_insensitive(headers, "anthropic-ratelimit-unified-" + std::string(window) + "-reset-time")) {
                        window_reset = parse_iso8601_timestamp(*rval3);
                    }
                    info.usage_windows.push_back({
                        std::string(label),
                        normalize_utilization(val, false),
                        window_reset,
                    });
                }
            }
        }
        if (auto value = find_header_case_insensitive(headers, "anthropic-ratelimit-unified-status")) {
            info.unified_status = std::string(*value);
            if (*value == "rate_limited" || *value == "rejected") {
                info.is_rate_limited = true;
            }
        }
        if (auto value = find_header_case_insensitive(headers, "anthropic-ratelimit-unified-representative-claim")) {
            info.unified_representative_claim = std::string(*value);
        }
        if (auto value = find_header_case_insensitive(headers, "anthropic-ratelimit-unified-overage-status")) {
            info.unified_overage_status = std::string(*value);
        }
        if (auto value = find_header_case_insensitive(headers, "anthropic-ratelimit-unified-overage-reset")) {
            info.unified_overage_reset = safe_stoi64(*value);
        }
        if (auto value = find_header_case_insensitive(headers, "anthropic-ratelimit-unified-overage-disabled-reason")) {
            info.unified_overage_disabled_reason = std::string(*value);
        }
        if (auto value = find_header_case_insensitive(headers, "anthropic-ratelimit-unified-fallback")) {
            info.unified_fallback_available = (*value == "available");
        }
        if (auto value = find_header_case_insensitive(headers, "anthropic-ratelimit-unified-fallback-available")) {
            info.unified_fallback_available = safe_parse_bool(*value);
        }

        return info;
    }

    struct AnthropicErrorDetails {
        std::string type;
        std::string message;
        std::string request_id;
        /// `error.details.error_code` (e.g. `credits_required`).
        std::string code;
    };

    [[nodiscard]] AnthropicErrorDetails error_details(const HttpResponse& response) {
        AnthropicErrorDetails details;
        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        simdjson::padded_string body(response.body);
        if (parser.parse(body).get(doc) == simdjson::SUCCESS) {
            std::string_view value;
            if (doc["error"]["type"].get(value) == simdjson::SUCCESS) details.type = value;
            if (doc["error"]["message"].get(value) == simdjson::SUCCESS) details.message = value.substr(0, 2000);
            if (doc["request_id"].get(value) == simdjson::SUCCESS) details.request_id = value.substr(0, 200);
            if (doc["error"]["details"]["error_code"].get(value) == simdjson::SUCCESS) details.code = value.substr(0, 100);
        }
        if (const auto id = find_header_case_insensitive(response.headers, "request-id")) {
            details.request_id = id->substr(0, 200);
        }
        return details;
    }

    [[nodiscard]] bool permanent_rate_limit(const AnthropicErrorDetails& error) {
        const auto message = core::utils::str::to_lower_ascii_copy(error.message);
        return error.type == "billing_error"
            || message.find("credit balance is too low") != std::string::npos
            || message.find("monthly spend") != std::string::npos
            || message.find("spend limit") != std::string::npos
            || message.find("usage tier's spend cap") != std::string::npos;
    }

    std::string impl_format_error_message(int status_code,
                                          const AnthropicErrorDetails& error) {
        switch (status_code) {
            case 400:
                return "[Anthropic API Error 400: Invalid request. "
                    + (error.message.empty()
                        ? std::string("The request body is malformed or contains invalid parameters.")
                        : error.message) + "]";
            case 401:
                return "[Anthropic API Error 401: Authentication failed. Please check your API key or session token.]";
            case 403:
                return "[Anthropic API Error 403: Permission denied. Your account may not have access to this model or feature.]";
            case 404:
                return "[Anthropic API Error 404: Not found. The requested model or endpoint does not exist.]";
            case 429:
                return "[Anthropic API Error 429: Rate limit exceeded.]";
            case 500:
                return "[Anthropic API Error 500: Internal server error. This is a temporary issue on Anthropic's side.]";
            case 529:
                return "[Anthropic API Error 529: Server overloaded. Anthropic is experiencing high load. "
                       "This is NOT a rate limit - retrying with backoff is recommended.]";
            default:
                if (status_code >= 500) {
                    return "[Anthropic API Error " + std::to_string(status_code) +
                           ": Server error. Please retry with exponential backoff.]";
                } else if (status_code >= 400) {
                    return "[Anthropic API Error " + std::to_string(status_code) +
                           ": Client error. Please check your request parameters.]";
                }
                return "[Anthropic API Error " + std::to_string(status_code) + "]";
        }
    }

    bool impl_is_retryable_status(int status_code) noexcept {
        return status_code == 429 ||  // Rate limit — retry after delay
               status_code == 500 ||  // Internal server error
               status_code == 502 ||  // Bad gateway
               status_code == 503 ||  // Service unavailable
               status_code == 504 ||  // Gateway timeout
               status_code == 529;    // Overloaded
    }

class ClaudeSchemaBudget {
public:
    /// Models later than Claude 5.5 take 256 strict tools and lift the limits
    /// on optional and union parameters; earlier ones allow 20, 24 and 16.
    explicit ClaudeSchemaBudget(bool later_model) : later_model_(later_model) {}
    void reserve_output(std::string_view schema) { counts_ = count(schema); }
    bool admit_tool(std::string_view schema) {
        if (tools_ >= (later_model_ ? 256 : 20)) return false;
        if (!later_model_) {
            const auto added = count(schema);
            if (counts_.optional + added.optional > 24
                || counts_.unions + added.unions > 16) return false;
            counts_.optional += added.optional;
            counts_.unions += added.unions;
        }
        ++tools_;
        return true;
    }
private:
    struct Counts { int optional = 0; int unions = 0; };
    static Counts count(std::string_view schema) {
        Counts counts;
        simdjson::dom::parser parser;
        simdjson::padded_string input(schema);
        simdjson::dom::element root;
        if (parser.parse(input).get(root) != simdjson::SUCCESS) return {25, 17};
        const auto visit = [&](auto&& self, simdjson::dom::element node) -> void {
            simdjson::dom::object object;
            simdjson::dom::array array;
            if (node.get(object) == simdjson::SUCCESS) {
                simdjson::dom::object properties;
                if (object["properties"].get(properties) == simdjson::SUCCESS) {
                    for (const auto property : properties) {
                        bool required = false;
                        simdjson::dom::array names;
                        if (object["required"].get(names) == simdjson::SUCCESS) {
                            for (const auto name : names) {
                                std::string_view value;
                                if (name.get(value) == simdjson::SUCCESS && value == property.key) required = true;
                            }
                        }
                        counts.optional += !required;
                    }
                }
                if (object["anyOf"].get(array) == simdjson::SUCCESS) ++counts.unions;
                if (object["type"].get(array) == simdjson::SUCCESS && array.size() > 1) ++counts.unions;
                for (const auto field : object) self(self, field.value);
            } else if (node.get(array) == simdjson::SUCCESS) {
                for (const auto element : array) self(self, element);
            }
        };
        visit(visit, root);
        return counts;
    }
    Counts counts_;
    int tools_ = 0;
    bool later_model_;
};


} // namespace

ClaudeWirePolicy claude_wire_policy(
    std::string_view model,
    const ModelReasoningProfile* live) {
    ClaudeWirePolicy policy;

    const std::string normalized = claude::normalized_claude_id(model);
    auto card = ModelRegistry::instance().lookup(model);
    if (!card) card = ModelRegistry::instance().lookup(normalized);
    const auto* generation = claude::model_policy(normalized);

    // Reasoning controls: the serving endpoint's own catalog is authoritative,
    // the curated card covers an offline session, and the generation table
    // covers ids that match neither (pinned snapshots, new deployments, models
    // released after this build).
    const ModelReasoningProfile* reasoning = nullptr;
    if (live && live->complete) {
        reasoning = live;
    } else if (card && card->reasoning.complete) {
        reasoning = &card->reasoning;
    }
    if (reasoning) {
        policy.known = true;
        policy.effort = reasoning->effort;
        policy.adaptive_thinking = reasoning->adaptive_thinking;
        policy.manual_thinking = reasoning->manual_thinking;
    } else if (generation) {
        policy.known = true;
        policy.effort = generation->effort;
        policy.adaptive_thinking = generation->adaptive_thinking;
        policy.manual_thinking = generation->manual_thinking;
    } else if (card) {
        policy.known = true;
    }

    // No model catalog advertises rejected request fields, so a matched card or
    // generation is the only curated source. A matched generation counts as
    // curated even when it carries no constraints.
    const ModelWireConstraints* wire = nullptr;
    if (card && !card->wire.empty()) {
        wire = &card->wire;
    } else if (generation) {
        wire = &generation->wire;
    }

    if (wire) {
        policy.thinking_always_on = wire->thinking_always_on;
        policy.reasoning_text_hidden = wire->reasoning_text_hidden;
        policy.reasoning_bound_to_prefix = wire->reasoning_bound_to_prefix;
        policy.fixed_sampling = wire->fixed_sampling;
        policy.forced_tool_choice_rejected = wire->forced_tool_choice_rejected;
        policy.between_tools_thinking = wire->between_tools_thinking;
        policy.disabled_thinking = wire->disabled_thinking;
        policy.server_side_fallback = wire->server_side_fallback;
        return policy;
    }

    if (policy.known && policy.adaptive_thinking && !policy.manual_thinking) {
        // An unseen model that offers only adaptive thinking belongs to the
        // generations that hide reasoning text by default and reject
        // non-default sampling: every adaptive-only Claude documented so far
        // does both, and the catalog advertises neither. Prefix binding and
        // forced-tool-choice rejection are NOT implied by adaptive thinking
        // (Claude Opus 5 is adaptive-only and accepts both), so they stay off.
        policy.reasoning_text_hidden = true;
        policy.fixed_sampling = true;
    }
    return policy;
}

std::string ClaudeSerializer::serialize(const ChatRequest& req, int default_max_tokens,
                                        const ClaudeThinkingConfig& thinking,
                                        PromptCacheTtl cache_ttl,
                                        const claude::RequestLineage* lineage,
                                        std::string_view advisor_tool_json,
                                        bool server_fallback,
                                        std::string_view metadata_entrypoint) {
    auto body = serialize_unsigned(req, default_max_tokens, thinking, cache_ttl, lineage,
                                   advisor_tool_json, server_fallback, metadata_entrypoint);
    if (body.signs) claude::sign_body(body.payload);
    return std::move(body.payload);
}

ClaudeSerializer::UnsignedBody ClaudeSerializer::serialize_unsigned(
    const ChatRequest& req, int default_max_tokens, const ClaudeThinkingConfig& thinking,
    PromptCacheTtl cache_ttl, const claude::RequestLineage* lineage,
    std::string_view advisor_tool_json, bool server_fallback,
    std::string_view metadata_entrypoint) {
    const auto wire_policy = claude_wire_policy(
        req.model, req.catalog_reasoning ? &*req.catalog_reasoning : nullptr);
    AnthropicSerializationOptions options;
    options.advisor_tool_json = std::string(advisor_tool_json);
    const bool has_attribution = req.prompt_plan.empty()
        && std::ranges::any_of(req.messages, [](const Message& message) {
            return message.role == "system"
                && message.content.find(claude::kBillingMarker) != std::string::npos;
        });
    if (!has_attribution) {
        options.system_prefix = claude::billing_block(
            claude::first_user_text(req), lineage ? lineage->billing : claude::BillingLineage{});
    }
    options.system_as_text = true;
    // Messages validates the encoded source length, including base64 expansion.
    options.max_base64_image_bytes = 10 * 1024 * 1024;
    options.cache_control = req.cache_prefix;
    options.cache_ttl = cache_ttl;
    options.tool_schema_dialect = configured_strict_tool_dialect(ToolSchemaWire::Anthropic, req.model);
    ClaudeSchemaBudget schema_budget(claude::uses_later_structured_outputs(req.model));
    if (req.response_format.type == ResponseFormat::Type::JsonSchema) schema_budget.reserve_output(req.response_format.schema);
    options.admit_strict_tool = [&](std::string_view schema) { return schema_budget.admit_tool(schema); };
    options.omit_historical_thinking = effort_explicitly_disabled(req.effort)
        && (wire_policy.between_tools_thinking || wire_policy.disabled_thinking);
    options.extra_fields = [&](std::string& payload, const ChatRequest& req) {
        if (lineage) {
            // 2.1.353 sends device/account/session identity even when OAuth
            // did not name an account: account_uuid is simply empty.
            const auto property = [&](std::string_view key) -> std::string_view {
                const auto it = req.auth_properties.find(std::string(key));
                return it == req.auth_properties.end() ? std::string_view{} : std::string_view(it->second);
            };
            payload += R"(,"metadata":{"user_id":")";
            payload += core::utils::escape_json_string(claude::metadata_user_id(
                property("account_id"), lineage->session_id, property("device_id"),
                metadata_entrypoint));
            payload += R"("})";
            payload += R"(,"diagnostics":{"previous_message_id":)";
            payload += lineage->previous_message_id.empty()
                ? std::string("null")
                : '"' + core::utils::escape_json_string(lineage->previous_message_id) + '"';
            payload += '}';
        }
        if (server_fallback) payload += R"(,"fallbacks":"default")";
        // The transport settled the speed: only a model served fast here
        // gets it (FastMode.hpp).
        if (req.speed == Speed::Fast) payload += R"(,"speed":"fast")";
        // Effort can reduce output/token spend for tool-heavy sessions.
        // Anthropic docs (Apr 2026): generally available, no beta header needed.
        ReasoningCapabilities reasoning_capabilities = wire_policy.effort;
        if (wire_policy.thinking_always_on) {
            reasoning_capabilities =
                reasoning_capabilities | ReasoningCapability::Required;
        }
        std::string effective_effort;
        if (reasoning_capabilities.supports_effort()) {
            effective_effort = normalized_effort_or_empty(req.effort);
            if (effective_effort == "max"
                && !reasoning_capabilities.supports(ReasoningCapability::MaxEffort)) {
                effective_effort = "high";
            }
            if (effective_effort == "xhigh"
                && !reasoning_capabilities.supports(ReasoningCapability::XHighEffort)) {
                effective_effort = "high";
            }
            // A model that always thinks cannot honor `off`. Omitting effort would
            // run it at the API default, which thinks more than the user asked for;
            // `low` is the supported substitute.
            if (effective_effort.empty()
                && effort_explicitly_disabled(req.effort)
                && wire_policy.thinking_always_on) {
                effective_effort = "low";
            }
        }
        if (!effective_effort.empty() || req.response_format.type == ResponseFormat::Type::JsonSchema) {
            payload += R"(,"output_config":{)";
            if (!effective_effort.empty()) {
                payload += R"("effort":")" + core::utils::escape_json_string(effective_effort) + '"';
            }
            if (req.response_format.type == ResponseFormat::Type::JsonSchema) {
                simdjson::dom::parser schema_parser;
                simdjson::padded_string schema(req.response_format.schema);
                simdjson::dom::object object;
                if (schema_parser.parse(schema).get_object().get(object) != simdjson::SUCCESS) {
                    throw std::invalid_argument("Anthropic structured output requires a valid JSON schema object");
                }
                if (!effective_effort.empty()) payload += ',';
                payload += R"("format":{"type":"json_schema","schema":)";
                payload += req.response_format.schema;
                payload += '}';
            }
            payload += '}';
        }

        // Thinking is wanted when either the config enabled it (thinking_budget > 0)
        // OR the model supports effort-based reasoning and the user has not turned
        // effort off. This makes `/effort` the single user-facing control for Claude
        // reasoning: `auto`/low/medium/high/max stream chain-of-thought, `off`
        // suppresses it. `thinking_budget` remains an explicit override for manual
        // budgets and never forces thinking off.
        const bool effort_wants_thinking =
            reasoning_capabilities.supports_effort()
            && !effort_explicitly_disabled(req.effort);
        const bool thinking_wanted = thinking.enabled || effort_wants_thinking;

        const bool use_adaptive_thinking =
            thinking_wanted
            && wire_policy.adaptive_thinking
            && (wire_policy.rejects_manual_thinking() || !thinking.enabled);
        const bool use_manual_thinking =
            thinking_wanted
            && (!wire_policy.known
                || (!wire_policy.rejects_manual_thinking()
                    && (!wire_policy.adaptive_thinking || thinking.enabled)));

        // Anthropic requires temperature=1 when extended thinking is enabled, and
        // the newest generations reject every non-default sampling value outright.
        // For those the field is omitted so the API never sees a value it refuses.
        if (!wire_policy.fixed_sampling) {
            if (use_manual_thinking) {
                payload += R"(,"temperature":1)";
            } else if (req.temperature.has_value()) {
                payload += R"(,"temperature":)";
                payload += std::to_string(req.temperature.value());
            }
        }

        // Adaptive 2.1.353 turns request thinking display updates. Filo keeps
        // `summarized` on manual-budget models so their hidden reasoning still
        // reaches the visible reasoning channel.
        const bool adaptive_display = use_adaptive_thinking || wire_policy.reasoning_bound_to_prefix;
        const std::string_view thinking_display = !wire_policy.reasoning_text_hidden ? ""
            : adaptive_display ? R"(,"display":"updates")"
                               : R"(,"display":"summarized")";

        // Whether this request carries an adaptive thinking block; the
        // thinking-clear edit below is only valid alongside one.
        bool wrote_adaptive_thinking = false;

        // Extended thinking block (must come before messages).
        if (wire_policy.between_tools_thinking && effort_explicitly_disabled(req.effort)) {
            payload += R"(,"thinking":{"type":"between_tools"})";
        } else if (wire_policy.disabled_thinking && effort_explicitly_disabled(req.effort)) {
            payload += R"(,"thinking":{"type":"disabled"})";
        } else if (wire_policy.reasoning_bound_to_prefix) {
            // Filo intentionally changes tools/context during a session. Let the
            // API discard only invalidated reasoning instead of rejecting a turn.
            // Always-on models keep adaptive thinking at their lowest supported effort.
            payload += R"(,"thinking":{"type":"adaptive")";
            payload += thinking_display;
            payload += R"(,"block_binding":{"prefix_mismatch_behavior":"drop_block"}})";
            wrote_adaptive_thinking = true;
        } else if (use_manual_thinking) {
            payload += R"(,"thinking":{"type":"enabled")";
            payload += thinking_display;
            payload += R"(,"budget_tokens":)";
            const int max_tokens = req.max_tokens.value_or(
                AnthropicSerializer::max_tokens(req, default_max_tokens));
            if (max_tokens <= 1024) {
                throw std::invalid_argument("Anthropic manual thinking requires max_tokens greater than 1024");
            }
            payload += std::to_string(std::clamp(thinking.budget_tokens, 1024, max_tokens - 1));
            payload += '}';
        } else if (use_adaptive_thinking) {
            payload += R"(,"thinking":{"type":"adaptive")";
            payload += thinking_display;
            payload += '}';
            wrote_adaptive_thinking = true;
        }
        if (wrote_adaptive_thinking && adaptive_display) {
            payload += R"(,"context_management":{"edits":[{"type":"clear_thinking_20251015","keep":"all"}]})";
        }
    };
    return {.payload = AnthropicSerializer::serialize(req, default_max_tokens, options),
            .signs = !has_attribution};
}

std::string ClaudeProtocol::model_id(std::string_view model) const {
    return normalize_requested_claude_model(model).model;
}

void ClaudeProtocol::prepare_request(ChatRequest& request) {
    AnthropicProtocol::prepare_request(request);
    request_uses_context_1m_ = false;
    request_structured_output_ = request.response_format.type == ResponseFormat::Type::JsonSchema;
    request_server_fallback_ = false;
    request_first_party_ = true;
    hold_reply_until_stop(false);
    last_requested_model_.clear();
    conversation_ = request.session_id;
    lineage_ = claude::begin_request(conversation_, claude::count_user_prompts(request));
    client_request_id_ = core::utils::random_uuid_v4();
    header_attempts_ = 0;
    sent_version_ = claude::claude_code_version();
    thread_.reset();
    request_tools_offered_ = !request.tools.empty() || !advisor_tool_json(request).empty();

    if (!request.model.empty()) {
        ModelNormalization normalized = normalize_requested_claude_model(request.model);
        if (!normalized.model.empty()) {
            request.model = std::move(normalized.model);
        }
        request_uses_context_1m_ = normalized.use_context_1m;
        last_requested_model_ = request.model;
    }

    // Planned from the body serialize() will rebuild, after every input to it
    // is settled. Only a signed Claude Code conversation can be threaded.
    if (lineage_.session_id.empty() || !thread_.available(request.continuation_scope, request.model)) return;
    try {
        const auto body = ClaudeSerializer::serialize_unsigned(
            request, default_max_tokens_, thinking_, cache_ttl_.for_scope(request.prompt_cache_scope), &lineage_,
            advisor_tool_json(request));
        if (!body.signs) return;
        thread_.plan(request.continuation_scope, request.model, body.payload,
                     std::format("1m={};json={}", request_uses_context_1m_, request_structured_output_));
    } catch (const std::exception& e) {
        // serialize() reports the same failure; the request is not threaded.
        core::logging::debug("[threads] {}: not planned: {}", request.continuation_scope, e.what());
    }
}

void ClaudeProtocol::prepare_context(ChatRequest& request, std::string_view base_url,
                                     const core::auth::AuthInfo&, const std::function<bool()>&,
                                     const ProtocolRequester&) {
    request_first_party_ = claude::is_first_party_url(base_url);
    request_server_fallback_ = request_first_party_
        && claude_wire_policy(request.model, request.catalog_reasoning ? &*request.catalog_reasoning : nullptr)
               .server_side_fallback;
    // The declining model's tool calls must not run once the turn is handed
    // over, and a schema can discard the whole reply
    // (`schema_enforcement_failed`): either way calls wait for the stop reason.
    const bool schema_can_discard = claude::uses_later_structured_outputs(request.model)
        && (request.response_format.type == ResponseFormat::Type::JsonSchema
            || (!request.tools.empty()
                && configured_strict_tool_dialect(ToolSchemaWire::Anthropic, request.model)));
    hold_reply_until_stop(request_server_fallback_ || schema_can_discard);
}

std::string ClaudeProtocol::serialize(const ChatRequest& req) const {
    // Only a prepared request belongs to a conversation.
    const auto* lineage = lineage_.session_id.empty() ? nullptr : &lineage_;
    const auto cache_ttl = cache_ttl_.for_scope(req.prompt_cache_scope);
    const auto advisor_json = advisor_tool_json(req);
    const std::string_view metadata_entrypoint = request_first_party_ ? "" : claude::kBillingEntrypoint;
    if (!thread_.threaded()) {
        return ClaudeSerializer::serialize(req, default_max_tokens_, thinking_, cache_ttl, lineage,
                                           advisor_json, request_server_fallback_, metadata_entrypoint);
    }
    auto body = ClaudeSerializer::serialize_unsigned(req, default_max_tokens_, thinking_, cache_ttl, lineage,
                                                      advisor_json, request_server_fallback_, metadata_entrypoint);
    auto payload = thread_.body(body.payload).value_or(std::move(body.payload));
    claude::sign_body(payload);
    return payload;
}

bool ClaudeProtocol::rebuilds_after_rejection(const HttpResponse& response) {
    // A stale pinned Claude Code version costs one request: the server names
    // the minimum it accepts, and the request goes again presenting it.
    if (response.status_code >= 400 && response.status_code < 500
        && claude::adopt_required_version(response.body, sent_version_)) {
        sent_version_ = claude::claude_code_version();
        core::logging::warn("[Claude] Claude Code version rejected as too old; now presenting {}", sent_version_);
        return true;
    }
    // The advisor is refused before the thread ladder: a request the account
    // cannot run with an advisor is rebuilt without it, then threaded.
    if (AnthropicProtocol::rebuilds_after_rejection(response)) return true;
    return thread_.on_rejection(response.status_code, response.body);
}

std::string ClaudeProtocol::build_url(std::string_view base_url, std::string_view model) const {
    auto url = AnthropicProtocol::build_url(base_url, model);
    url += url.find('?') == std::string::npos ? "?beta=true" : "&beta=true";
    return url;
}

void ClaudeProtocol::prepare_headers(cpr::Header& headers, const ChatRequest& request, std::string_view) {
    // Claude Code asks for JSON and still receives the stream `stream:true` selects.
    headers["Accept"] = "application/json";
    // Set per send: a request sent again at standard speed drops it.
    if (request.speed == Speed::Fast
        && claude::claude_fast_mode(request.model) == claude::ClaudeFastMode::ApiPreview) {
        auto& betas = headers["anthropic-beta"];
        if (!betas.empty()) betas += ',';
        betas += claude::kFastModeBeta;
    }
    if (lineage_.session_id.empty()) return;
    headers["x-claude-code-session-id"] = lineage_.session_id;
    if (request_first_party_) {
        headers["x-claude-1p-request-class"] = "main";
        if (!lineage_.billing.prompt_id.empty()) headers["x-claude-code-prompt-id"] = lineage_.billing.prompt_id;
        headers["x-client-request-id"] = client_request_id_;
    }
    headers["x-stainless-retry-count"] = std::to_string(header_attempts_++);
    if (thread_.threaded()) {
        auto& betas = headers["anthropic-beta"];
        if (!betas.empty()) betas += ',';
        betas += claude_threads::kBeta;
    }
}

ParseResult ClaudeProtocol::parse_event(std::string_view raw_event) {
    const bool threaded = thread_.threaded();
    if (threaded) thread_.observe_event(raw_event);
    if ((threaded || !lineage_.session_id.empty()) && raw_event.find("message_start") != std::string_view::npos) {
        sse::ParsedEventView parsed;
        if (sse::parse_event_payload(raw_event, parsed) && !parsed.data.empty()) {
            simdjson::dom::parser parser;
            const simdjson::padded_string data(parsed.data);
            std::string_view type, id;
            simdjson::dom::element doc;
            if (parser.parse(data).get(doc) == simdjson::SUCCESS
                && doc["type"].get(type) == simdjson::SUCCESS && type == "message_start"
                && doc["message"]["id"].get(id) == simdjson::SUCCESS) {
                if (!lineage_.session_id.empty()) claude::record_message_id(conversation_, id);
                if (threaded) thread_.observe_response_id(id);
            }
        }
    }
    auto result = AnthropicProtocol::parse_event(raw_event);
    if (threaded && result.done) settle_thread(result);
    return result;
}

void ClaudeProtocol::settle_thread(const ParseResult& result) noexcept {
    claude_threads::ReplyOutcome outcome{.stop_reason = result.stop_reason,
                                         .incomplete_tool_call = result.incomplete_tool_call};
    for (const auto& chunk : result.chunks) {
        for (const auto& item : chunk.continuation_items) {
            if (!outcome.assistant_content && item.provider == "anthropic" && item.kind == "assistant_content") {
                outcome.assistant_content = item.payload;
            }
        }
    }
    thread_.settle(outcome);
}

std::optional<EncodedRequestBody> ClaudeProtocol::encode_request_body(std::string_view payload,
                                                                      std::string_view url) const {
    if (!claude::should_gzip_body(url, payload)) return std::nullopt;
    try {
        return EncodedRequestBody{.bytes = claude::gzip_body(payload), .content_encoding = "gzip"};
    } catch (const std::exception& e) {
        // Compression is an optimisation: send the body as it is.
        core::logging::warn("[Claude] gzip request body failed: {}", e.what());
        return std::nullopt;
    }
}

bool ClaudeProtocol::rejects_encoded_body(const HttpResponse& response) {
    if (!claude::is_gzip_rejection(response.status_code, response.headers, response.body)) return false;
    claude::disable_body_gzip();
    return true;
}

ReasoningCapabilities ClaudeProtocol::reasoning_capabilities(
    std::string_view model) const noexcept {
    try {
        const auto policy = claude_wire_policy(model);
        if (policy.thinking_always_on) {
            return policy.effort | ReasoningCapability::Required;
        }
        return policy.effort;
    } catch (...) {
        return {};
    }
}

namespace {

[[nodiscard]] bool is_oauth_session(const core::auth::AuthInfo& auth) {
    const auto oauth = auth.properties.find("oauth");
    return oauth != auth.properties.end() && oauth->second == "1";
}

/// Claude Code's client identity on @p headers, then the credential's own
/// headers, with @p betas and the credential's betas in one de-duplicated
/// `anthropic-beta`. Every Claude Code request goes through here, so each
/// one presents the same client.
[[nodiscard]] cpr::Header with_claude_code_identity(cpr::Header headers,
                                                    std::span<const std::string_view> betas,
                                                    const core::auth::AuthInfo& auth) {
    claude::apply_client_headers(headers);

    std::string anthropic_beta;
    const auto append_beta_unique = [&](std::string_view beta) {
        if (beta.empty()) return;

        const std::string candidate = core::utils::str::trim_ascii_copy(beta);
        if (candidate.empty()) return;

        std::size_t start = 0;
        while (start < anthropic_beta.size()) {
            std::size_t comma = anthropic_beta.find(',', start);
            if (comma == std::string::npos) comma = anthropic_beta.size();
            const std::string existing = core::utils::str::trim_ascii_copy(
                std::string_view(anthropic_beta).substr(start, comma - start));
            if (existing == candidate) return;
            if (comma == anthropic_beta.size()) break;
            start = comma + 1;
        }

        if (!anthropic_beta.empty()) anthropic_beta += ",";
        anthropic_beta += candidate;
    };

    for (const auto beta : betas) {
        append_beta_unique(beta);
    }

    for (const auto& [k, raw_v] : auth.headers) {
        if (core::utils::ascii::iequals(k, "anthropic-beta") && !raw_v.empty()) {
            std::size_t start = 0;
            while (start < raw_v.size()) {
                std::size_t comma = raw_v.find(',', start);
                if (comma == std::string::npos) comma = raw_v.size();
                append_beta_unique(
                    std::string_view(raw_v).substr(start, comma - start));
                if (comma == raw_v.size()) break;
                start = comma + 1;
            }
        } else {
            headers[k] = raw_v;
        }
    }

    if (!anthropic_beta.empty()) {
        headers["anthropic-beta"] = anthropic_beta;
    }

    return headers;
}

} // namespace

cpr::Header ClaudeProtocol::build_headers(const core::auth::AuthInfo& auth) const {
    auto headers = AnthropicProtocol::build_headers(auth);
    // Claude Code carries billing attribution in the first system block only.
    // Its request-class telemetry headers are first-party-only in 2.1.353.
    if (request_first_party_) {
        headers.try_emplace("x-claude-code-request-class", "main");
        // `[]` is the value without account-specific flags.
        headers.try_emplace("x-claude-code-sandy-plover", "[]");
    }

    auto betas = claude::main_request_betas(
        last_requested_model_, is_oauth_session(auth), request_structured_output_,
        request_tools_offered_);
    for (const auto flag : advisor_feature_flags_for_request()) {
        betas.push_back(flag);
    }
    if (request_uses_context_1m_) betas.push_back(ANTHROPIC_BETA_CONTEXT_1M);
    if (request_server_fallback_) betas.push_back(claude::kServerSideFallbackBeta);

    return with_claude_code_identity(std::move(headers), betas, auth);
}

cpr::Header ClaudeProtocol::build_model_catalog_headers(const core::auth::AuthInfo& auth) const {
    // A subscription token is only accepted with the OAuth beta; the message
    // betas are refused here ("Unexpected value(s) ... for the
    // `anthropic-beta` header").
    std::vector<std::string_view> betas;
    if (is_oauth_session(auth)) betas.push_back(claude::kOAuthBeta);
    return with_claude_code_identity(
        cpr::Header{{"anthropic-version", "2023-06-01"}, {"Accept", "application/json"}},
        betas,
        auth);
}

PromptCacheProfile ClaudeProtocol::prompt_cache_profile(std::string_view model) const noexcept {
    using namespace std::chrono_literals;
    const bool extended = cache_ttl_.conversation == PromptCacheTtl::Extended;
    // The model card's prices when it has them (Claude 5.5 models read at
    // 0.05x), else Anthropic's long-standing 0.1x read and 1.25x 5-minute
    // write. A 1-hour write costs 2x input on every model.
    double read = 0.10;
    double write = 1.25;
    if (const auto info = ModelRegistry::instance().lookup(model);
        info && info->pricing.input_per_mtok > 0) {
        const auto& pricing = info->pricing;
        if (pricing.has_cached_pricing()) read = pricing.cached_input_per_mtok / pricing.input_per_mtok;
        if (pricing.has_prompt_caching()) write = pricing.prompt_caching_write_per_mtok / pricing.input_per_mtok;
    }
    if (extended) write = 2.0;
    const auto percent = [](double ratio) {
        return static_cast<std::uint16_t>(std::lround(ratio * 100.0));
    };
    return PromptCacheProfile::documented(extended ? std::chrono::seconds{1h} : std::chrono::seconds{5min},
                                          /*replay_renews=*/true)
        .with_costs(percent(read), percent(write));
}

std::unique_ptr<ApiProtocolBase> ClaudeProtocol::clone() const {
    return std::make_unique<ClaudeProtocol>(thinking_, default_max_tokens_, cache_ttl_, thread_.session());
}
void ClaudeProtocol::reset_state() {
    AnthropicProtocol::reset_state();
    last_rate_limit_ = {};
    request_uses_context_1m_ = false;
    request_structured_output_ = false;
    request_server_fallback_ = false;
    request_tools_offered_ = true;
    request_first_party_ = true;
    hold_reply_until_stop(false);
    last_requested_model_.clear();
    conversation_.clear();
    lineage_ = {};
    client_request_id_.clear();
    header_attempts_ = 0;
    thread_.reset();
}

void ClaudeProtocol::reset_attempt_state() {
    AnthropicProtocol::reset_state();
    last_rate_limit_ = {};
    thread_.reset_attempt();
}

void ClaudeProtocol::on_response(const HttpResponse& response) {
    if (response.status_code == 200) thread_.on_success();
    if (response.status_code == 200 && !lineage_.session_id.empty()) {
        if (const auto id = find_header_case_insensitive(response.headers, "request-id")) {
            claude::record_request_id(conversation_, *id);
        }
    }
    last_rate_limit_ = impl_parse_rate_limit_headers(response.headers);
    last_rate_limit_.is_rate_limited = last_rate_limit_.is_rate_limited || response.status_code == 429;
}

void ClaudeProtocol::enrich_rate_limit(std::string_view base_url,
                                          const cpr::Header& request_headers,
                                          const HttpResponse& response) {
    if (!should_query_claude_usage_endpoint(request_headers, response)) return;
    if (!last_rate_limit_.usage_windows.empty()) return;
    (void)ClaudeProtocol::refresh_rate_limit(base_url, request_headers, {});
}

QuotaReading ClaudeProtocol::refresh_rate_limit(std::string_view base_url,
                                        const cpr::Header& request_headers,
                                        std::string_view) {
    // Only a subscription (OAuth bearer) has the usage endpoint.
    if (!find_header_case_insensitive(request_headers, "Authorization").has_value()) {
        return QuotaReading::Unavailable;
    }
    const std::string cache_key = usage_cache_key(base_url, request_headers);
    if (const auto cached = load_cached_claude_usage_snapshot(cache_key);
        cached.has_value()) {
        merge_claude_usage_snapshot(last_rate_limit_, *cached);
        return QuotaReading::Read;
    }

    if (const auto usage = fetch_claude_usage_snapshot(base_url, request_headers);
        usage.has_value()) {
        store_cached_claude_usage_snapshot(cache_key, *usage);
        merge_claude_usage_snapshot(last_rate_limit_, *usage);
        return QuotaReading::Read;
    }
    return QuotaReading::Failed;
}

std::shared_ptr<IUsageResets> ClaudeProtocol::usage_resets(
    std::string_view base_url, UsageResetCredentialSource credentials) const {
    return claude::make_usage_resets(base_url, std::move(credentials));
}

std::string ClaudeProtocol::format_error_message(const HttpResponse& response) const {
    const auto error = error_details(response);
    std::string message;
    const bool spend_limited = response.status_code == 429 && permanent_rate_limit(error);
    if (spend_limited) {
        message = "[Anthropic API Error 429: Account spend limit reached. Check billing or increase the spend limit before retrying.]";
    } else {
        message = impl_format_error_message(response.status_code, error);
    }
    if (response.status_code != 400 && !error.message.empty()) {
        message += " " + error.message;
    }
    if (response.status_code == 429 && !spend_limited) {
        if (const auto retry_after = find_header_case_insensitive(response.headers, "retry-after");
            retry_after && !retry_after->empty()) {
            message += " (Retry-After: " + std::string(*retry_after) + ")";
        }
    }
    if (!error.request_id.empty()) message += " (request-id: " + error.request_id + ")";
    return message;
}

bool ClaudeProtocol::is_retryable(const HttpResponse& response) const noexcept {
    if (!impl_is_retryable_status(response.status_code)) return false;
    if (const auto should_retry = find_header_case_insensitive(response.headers, "x-should-retry");
        should_retry && core::utils::ascii::iequals(*should_retry, "false")) return false;
    try {
        if (response.status_code == 429 && permanent_rate_limit(error_details(response))) return false;
    } catch (...) {
        // Diagnostic parsing must not break transport error classification.
    }
    return true;
}

FastModeSupport ClaudeProtocol::fast_mode_support(const ChatRequest& request,
                                                  std::string_view base_url) const {
    switch (claude::claude_fast_mode(request.model)) {
        case claude::ClaudeFastMode::Api:
        case claude::ClaudeFastMode::ApiPreview:
            return FastModeSupport::yes();
        case claude::ClaudeFastMode::GoogleCloudOnly:
            // The first-party API does not serve it fast; a gateway may be
            // Claude on Google Cloud, which does.
            if (!claude::is_first_party_url(base_url)) return FastModeSupport::yes();
            return FastModeSupport::no(std::format(
                "{} has fast mode only on Google Cloud; Opus 5.5 has it on the Claude API",
                request.model));
        case claude::ClaudeFastMode::None:
            break;
    }
    return FastModeSupport::no(std::format("{} has no fast mode", request.model));
}

std::optional<FastModeRejection> ClaudeProtocol::fast_mode_rejection(const HttpResponse& response) const {
    // Fast capacity and rate limits refill continuously, but each switch of
    // speed misses the prompt cache, so a short Retry-After is stretched:
    // flapping between speeds would rewrite the whole cache every time.
    constexpr std::chrono::seconds kMinimumCooldown{std::chrono::minutes(5)};
    const auto cooldown = [&] {
        return std::max(std::chrono::seconds(transport::retry_after_seconds(response.headers)), kMinimumCooldown);
    };
    const auto error = error_details(response);
    const auto about_fast_mode = [&] {
        return body_mentions(error.message, {"fast mode", "fast-mode", "speed"});
    };
    const auto unavailable = [&] {
        return FastModeRejection{
            .kind = FastModeRejection::Kind::Unavailable, .cooldown = {},
            .reason = error.message.empty() ? std::string("the provider refused fast mode")
                                            : error.message.substr(0, 200)};
    };
    const int status = response.status_code;
    // The account cannot buy fast mode at all (a subscription without usage
    // credits answers 429 `credits_required`): waiting does not help.
    if (about_fast_mode()
        && (error.code == "credits_required" || body_mentions(error.message, {"usage credits", "extra usage"})
            || error.type == "billing_error")) {
        return unavailable();
    }
    // Fast capacity and rate limits answer 529 and 429 (fast-mode
    // #rate-limits); a general overload or rate limit names no fast-mode
    // header or message and is left to the transport's own retries.
    if (status == 429 || status == 529) {
        bool fast_limit = about_fast_mode();
        for (const auto& [name, value] : response.headers) {
            fast_limit = fast_limit || core::utils::ascii::istarts_with(name, "anthropic-fast-");
        }
        if (!fast_limit || permanent_rate_limit(error)) return std::nullopt;
        return FastModeRejection{.kind = FastModeRejection::Kind::Cooldown, .cooldown = cooldown(),
                                 .reason = status == 529 ? "fast mode is over capacity"
                                                         : "fast mode rate limit reached"};
    }
    if ((status == 400 || status == 403 || status == 404) && about_fast_mode()) return unavailable();
    return std::nullopt;
}

} // namespace core::llm::protocols
