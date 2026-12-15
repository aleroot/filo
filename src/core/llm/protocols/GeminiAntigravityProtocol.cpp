#include "GeminiAntigravityProtocol.hpp"
#include "GeminiProtocol.hpp"
#include "../AntigravityModelTraits.hpp"
#include "../../logging/Logger.hpp"
#include "../../utils/JsonUtils.hpp"
#include "../../utils/StringUtils.hpp"
#include <simdjson.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

namespace core::llm::protocols {

namespace {

constexpr int kClaudeMaxOutputTokens = 128000;
constexpr int kGeminiMaxOutputTokens = 65536;

// Per-wire-id constants snapshotted from `v1internal:fetchAvailableModels` as
// served to the 2.33.0 hub client (2026-11-18), rechecked against 2.40.1
// (2026-12-15: every id still listed kept its enum and cap). Ids the catalog
// no longer lists stay: an older configured id still gets its label. `model_enum` is telemetry-only
// (the backend does not require it) but the real client never omits it for the
// ids it lists, so neither does Filo; an id absent from this snapshot simply
// sends no label. `max_output_tokens` is the fixed `generationConfig.
// maxOutputTokens` the client sends for that SKU.
struct WireProfileEntry {
    std::string_view model;
    AntigravityModelWireProfile profile;
};

constexpr int kGemini4MaxOutputTokens = 262144;

constexpr std::array<WireProfileEntry, 38> kWireProfiles{{
    // Gemini 4 Argon — the frontier tier since the 2.27.0 client.
    {"gemini-4-argon-low", {"MODEL_PLACEHOLDER_M419", kGeminiMaxOutputTokens}},
    {"gemini-4-argon-medium", {"MODEL_PLACEHOLDER_M418", kGeminiMaxOutputTokens}},
    {"gemini-4-argon-high", {"MODEL_PLACEHOLDER_M417", kGeminiMaxOutputTokens}},
    // Gemini 4 Neon (2.33.0) — the catalog's defaultAgentModelId (`-high`).
    {"gemini-4-neon-low", {"MODEL_PLACEHOLDER_M534", kGemini4MaxOutputTokens}},
    {"gemini-4-neon-medium", {"MODEL_PLACEHOLDER_M533", kGemini4MaxOutputTokens}},
    {"gemini-4-neon-high", {"MODEL_PLACEHOLDER_M532", kGemini4MaxOutputTokens}},
    {"gemini-4-neon-xhigh", {"MODEL_PLACEHOLDER_M535", kGemini4MaxOutputTokens}},
    // Gemini 4 Hydrogen (2.32.1) — the first family sold at `xhigh`.
    {"gemini-4-hydrogen-low", {"MODEL_PLACEHOLDER_M527", kGemini4MaxOutputTokens}},
    {"gemini-4-hydrogen-medium", {"MODEL_PLACEHOLDER_M526", kGemini4MaxOutputTokens}},
    {"gemini-4-hydrogen-high", {"MODEL_PLACEHOLDER_M525", kGemini4MaxOutputTokens}},
    {"gemini-4-hydrogen-xhigh", {"MODEL_PLACEHOLDER_M528", kGemini4MaxOutputTokens}},
    // 2.33.0 SKUs the hub runs itself (catalog `tieredModelIds`, no picker
    // entry): the tiered Hydrogen levels and the unnamed `-sonar` build.
    {"gemini-4-hydrogen-tiered-high", {"MODEL_PLACEHOLDER_M530", kGemini4MaxOutputTokens}},
    {"gemini-4-hydrogen-tiered-xhigh", {"MODEL_PLACEHOLDER_M531", kGemini4MaxOutputTokens}},
    {"gemini-4-hydrogen-sonar", {"MODEL_PLACEHOLDER_M578", kGeminiMaxOutputTokens, "LOW"}},
    // Ultra-plan only; listed `disabled` (and answered 404) for other plans.
    {"gemini-4-carbon-disabled", {"MODEL_PLACEHOLDER_M670", kGemini4MaxOutputTokens}},
    // "Orchestrator (Argon)" and the Hydrogen worker it offloads to. The
    // catalog lists both only to a >= 2.32 client.
    {"gemini-pro-orchestrator-g1-pro", {"MODEL_PLACEHOLDER_M668", kGeminiMaxOutputTokens}},
    // "Orchestrator (Neon)" (2.33.0): Neon offloading routine steps to Hydrogen.
    {"gemini-pro-orchestrator-neon", {"MODEL_PLACEHOLDER_M537", kGemini4MaxOutputTokens}},
    {"gemini-flash-worker-agy", {"MODEL_PLACEHOLDER_M669", kGemini4MaxOutputTokens}},
    // Gemini 3.8 Flash. `-tiered` is the SKU the hub's own agent runs: it
    // carries no display name. The third field of a SKU whose id names no
    // level is the catalog's `thinkingLevel` (checked live against 2.40.1).
    {"gemini-3.8-flash-low", {"MODEL_PLACEHOLDER_M320", kGeminiMaxOutputTokens}},
    {"gemini-3.8-flash-medium", {"MODEL_PLACEHOLDER_M319", kGeminiMaxOutputTokens}},
    {"gemini-3.8-flash-high", {"MODEL_PLACEHOLDER_M318", kGeminiMaxOutputTokens}},
    {"gemini-3.8-flash-tiered", {"MODEL_PLACEHOLDER_M322", kGeminiMaxOutputTokens, "HIGH"}},
    {"gemini-3.5-flash-lite", {"MODEL_PLACEHOLDER_M198", 65535, "LOW"}},
    {"gemini-3.1-flash-lite", {"MODEL_PLACEHOLDER_M50", 65535, "LOW"}},
    {"gemini-3.1-flash-image", {"MODEL_PLACEHOLDER_M21", kGeminiMaxOutputTokens}},
    // Image generator listed since 2.40.1 (catalog `imageGenerationModelIds`).
    {"gemini-nano-banana-3", {"MODEL_PLACEHOLDER_M470", kGeminiMaxOutputTokens}},
    {"gemini-3-flash", {"MODEL_PLACEHOLDER_M18", kGeminiMaxOutputTokens, "HIGH"}},
    {"gemini-2.5-pro", {"MODEL_GOOGLE_GEMINI_2_5_PRO", 65535}},
    {"gemini-2.5-flash", {"MODEL_GOOGLE_GEMINI_2_5_FLASH", 65535, "LOW"}},
    {"gemini-2.5-flash-lite", {"MODEL_GOOGLE_GEMINI_2_5_FLASH_LITE", 65535, "LOW"}},
    {"gemini-2.5-flash-thinking", {"MODEL_GOOGLE_GEMINI_2_5_FLASH_THINKING", 65535, "LOW"}},
    // Anthropic-backed SKUs: measured 128000 maxOutputTokens on
    // `daily-cloudcode-pa` (the 64000 ceiling of the 4.x ids is gone).
    {"claude-opus-5-5-low", {"MODEL_PLACEHOLDER_M400", kClaudeMaxOutputTokens}},
    {"claude-opus-5-5-medium", {"MODEL_PLACEHOLDER_M401", kClaudeMaxOutputTokens}},
    {"claude-opus-5-5-high", {"MODEL_PLACEHOLDER_M402", kClaudeMaxOutputTokens}},
    {"claude-sonnet-5-5-low", {"MODEL_PLACEHOLDER_M403", kClaudeMaxOutputTokens}},
    {"claude-sonnet-5-5-medium", {"MODEL_PLACEHOLDER_M404", kClaudeMaxOutputTokens}},
    {"claude-sonnet-5-5-high", {"MODEL_PLACEHOLDER_M405", kClaudeMaxOutputTokens}},
    {"gpt-oss-120b-medium", {"MODEL_OPENAI_GPT_OSS_120B_MEDIUM", 32768}},
}};

[[nodiscard]] std::uint64_t fnv1a64(std::string_view text) noexcept {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const unsigned char c : text) {
        hash ^= c;
        hash *= 1099511628211ULL;
    }
    return hash;
}

[[nodiscard]] std::string uuid_from_seed(std::string_view seed) {
    constexpr char kHex[] = "0123456789abcdef";
    const std::uint64_t hi = fnv1a64(std::string(seed) + "#hi");
    const std::uint64_t lo = fnv1a64(std::string(seed) + "#lo");
    std::string hex;
    hex.reserve(32);
    for (int shift = 60; shift >= 0; shift -= 4) hex += kHex[(hi >> shift) & 0xF];
    for (int shift = 60; shift >= 0; shift -= 4) hex += kHex[(lo >> shift) & 0xF];
    hex[12] = '4';                                    // version 4
    hex[16] = kHex[8 + (std::string_view(kHex).find(hex[16]) & 0x3)]; // RFC 4122 variant
    return hex.substr(0, 8) + '-' + hex.substr(8, 4) + '-' + hex.substr(12, 4)
        + '-' + hex.substr(16, 4) + '-' + hex.substr(20, 12);
}

[[nodiscard]] std::string conversation_anchor(const ChatRequest& req) {
    if (!req.session_id.empty()) return req.session_id;
    for (const auto& msg : req.messages) {
        if (msg.role != "user") continue;
        if (!msg.content.empty()) return msg.content;
        for (const auto& part : msg.content_parts) {
            if (part.type == ContentPartType::Text && !part.text.empty()) return part.text;
        }
        break;
    }
    return "filo-antigravity";
}

/// The hub's trajectory: one per conversation, named in `labels.trajectory_id`,
/// `requestId` and `writeTrajectoryAcls`.
[[nodiscard]] std::string trajectory_id_for(std::string_view anchor) {
    return uuid_from_seed(std::string(anchor) + "#trajectory");
}

/// The hub derives one signed 64-bit `sessionId` per installation and reuses it
/// for every conversation *and* every restart (a single value appears across
/// all captured cascades and language-server runs), so Filo derives one per
/// user/machine rather than per conversation.
[[nodiscard]] std::string installation_session_id() {
    static const std::string value = [] {
        std::string seed = "filo-antigravity";
        for (const char* key : {"USER", "HOME"}) {
            if (const char* raw = std::getenv(key); raw && raw[0] != '\0') {
                seed += '|';
                seed += raw;
            }
        }
        return std::to_string(static_cast<std::int64_t>(fnv1a64(seed)));
    }();
    return value;
}

[[nodiscard]] std::string next_request_timestamp_ms() {
    static std::atomic<std::int64_t> last{0};
    const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    std::int64_t previous = last.load();
    std::int64_t next;
    do {
        next = std::max<std::int64_t>(now, previous + 1);
    } while (!last.compare_exchange_weak(previous, next));
    return std::to_string(next);
}

[[nodiscard]] bool is_claude_model(std::string_view model) {
    return core::utils::str::to_lower_ascii_copy(model).starts_with("claude-");
}

[[nodiscard]] bool is_gemini3_or_newer(std::string_view model) {
    const std::string lowered = core::utils::str::to_lower_ascii_copy(model);
    if (!lowered.starts_with("gemini-")) return false;
    const auto digit = lowered.find_first_of("0123456789", 7);
    return digit != std::string::npos && lowered[digit] >= '3';
}

/// The `thinkingLevel` the hub sends for a level name: the upper-cased name,
/// except `xhigh`, which the catalog numbers 100 and the hub sends as that
/// number (seen live on 2.40.1 for every `-xhigh` SKU).
[[nodiscard]] std::string wire_thinking_level(std::string_view level) {
    if (core::utils::str::to_lower_ascii_copy(level) == "xhigh") return "100";
    std::string wire(level);
    std::ranges::transform(wire, wire.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    return wire;
}

/// `thinkingConfig.thinkingLevel` for an id that is a single SKU: the caller's
/// effort hint wins, else the level the SKU's id names, else the catalog's
/// level from the snapshot. Empty when none applies, in which case the
/// backend applies its default.
[[nodiscard]] std::string thinking_level_for(std::string_view model,
                                             std::string_view effort) {
    const std::string hint = core::utils::str::to_lower_ascii_copy(effort);
    if (hint == "low") return "LOW";
    if (hint == "medium") return "MEDIUM";
    if (hint == "high" || hint == "xhigh" || hint == "max") return "HIGH";

    const std::string lowered = core::utils::str::to_lower_ascii_copy(model);
    for (const std::string_view level : {"xhigh", "low", "medium", "high"}) {
        if (lowered.ends_with("-" + std::string(level))) return wire_thinking_level(level);
    }
    if (const auto profile = antigravity_wire_profile(lowered)) {
        return std::string(profile->thinking_level);
    }
    return {};
}

/// The profile of `family` in the wire-profile snapshot: the fallback for
/// when the live catalog has not described it. Empty unless the snapshot sells
/// it at two or more levels.
[[nodiscard]] ModelReasoningProfile snapshot_family_profile(std::string_view family) {
    std::vector<std::string_view> levels;
    for (const std::string_view level : antigravity::kThinkingLevels) {
        if (antigravity_wire_profile(antigravity::thinking_variant_id(family, level))) {
            levels.push_back(level);
        }
    }
    return levels.size() >= 2 ? antigravity::thinking_family_profile(levels) : ModelReasoningProfile{};
}

/// The SKU a request is sent to and the `thinkingLevel` that goes with it.
struct WireModel {
    std::string id;
    std::string thinking_level;
};

/// Resolves the requested model to the SKU on the wire. A family sold at
/// several thinking levels (`claude-opus-5-5`, or a configured variant id such
/// as `claude-opus-5-5-high`) becomes the SKU of the level the request's effort
/// selects, so the id, its `model_enum` and `thinkingLevel` always agree. The
/// levels come from the live catalog when it described the family, else from
/// the wire-profile snapshot. Any other id is a single SKU and is sent as is.
[[nodiscard]] WireModel resolve_wire_model(const ChatRequest& req) {
    const std::string model = normalize_requested_gemini_model(req.model);
    const auto variant = antigravity::split_thinking_variant(model);
    const std::string_view family = variant ? variant->family : std::string_view(model);

    const ModelReasoningProfile profile =
        req.catalog_reasoning && req.catalog_reasoning->supported_efforts.size() >= 2
        ? *req.catalog_reasoning
        : snapshot_family_profile(family);
    if (profile.supported_efforts.empty()) {
        return {model, thinking_level_for(model, req.effort)};
    }

    const std::string level = antigravity::select_thinking_level(
        profile, req.effort, variant ? variant->level : std::string_view{});
    return {antigravity::thinking_variant_id(family, level), wire_thinking_level(level)};
}

std::string trim_trailing_slashes(std::string_view url) {
    while (!url.empty() && url.back() == '/') url.remove_suffix(1);
    return std::string(url);
}

// One `"key":"value"` labels entry with the value JSON-escaped.
[[nodiscard]] std::string labels_entry(std::string_view key, std::string_view value) {
    std::string entry = "\"";
    entry += key;
    entry += "\":\"";
    entry += core::utils::escape_json_string(value);
    entry += '\"';
    return entry;
}

} // namespace

std::optional<AntigravityModelWireProfile>
antigravity_wire_profile(std::string_view model) {
    for (const auto& entry : kWireProfiles) {
        if (entry.model == model) return entry.profile;
    }
    return std::nullopt;
}

GeminiAntigravityProtocol::GeminiAntigravityProtocol(std::shared_ptr<antigravity::IUsageSource> usage)
    : usage_(usage ? std::move(usage) : antigravity::make_usage_source()) {}

void GeminiAntigravityProtocol::prepare_request(ChatRequest& request) {
    GeminiCodeAssistProtocol::prepare_request(request);
    wire_model_ = resolve_wire_model(request).id;
    const auto project = request.auth_properties.find("project_id");
    project_ = project != request.auth_properties.end() ? project->second : std::string{};
}

void GeminiAntigravityProtocol::prepare_context(ChatRequest& request, std::string_view base_url,
                                                const core::auth::AuthInfo& auth,
                                                const std::function<bool()>& cancelled,
                                                const ProtocolRequester& requester) {
    // The hub registers each new trajectory (`{"trajectoryId":…}`, answered
    // `{}`) right before the trajectory's first generate call; seen on 2.40.1.
    // Later requests of the conversation, which replay a model turn, skip it.
    if (!requester || (cancelled && cancelled())) return;
    if (std::ranges::any_of(request.messages,
                            [](const Message& m) { return m.role == "assistant"; })) {
        return;
    }
    try {
        const auto response = requester(ProtocolRequest{
            .url = trim_trailing_slashes(base_url) + "/v1internal:writeTrajectoryAcls",
            .headers = build_headers(auth),
            .body = R"({"trajectoryId":")" + trajectory_id_for(conversation_anchor(request)) + "\"}",
            .timeout = std::chrono::seconds(5),
            .connect_timeout = std::chrono::seconds(2),
            .max_response_bytes = 4 * 1024,
        });
        if (response.status_code != 200) {
            core::logging::debug("[Antigravity] writeTrajectoryAcls: HTTP {} {}",
                                 response.status_code, response.error);
        }
    } catch (...) { /* Registration is best-effort and must not fail generation. */ }
}

ReasoningCapabilities
GeminiAntigravityProtocol::reasoning_capabilities(std::string_view model) const noexcept {
    try {
        const std::string id = normalize_requested_gemini_model(model);
        const auto variant = antigravity::split_thinking_variant(id);
        return snapshot_family_profile(variant ? variant->family : std::string_view(id)).effort;
    } catch (...) {
        // A capability query must not fail; the live catalog still answers.
    }
    return {};
}

std::string GeminiAntigravityProtocol::serialize(const ChatRequest& req) const {
    const std::string anchor = conversation_anchor(req);
    const WireModel wire = resolve_wire_model(req);
    const std::string& model = wire.id;
    const std::string lowered = core::utils::str::to_lower_ascii_copy(model);
    const bool claude = is_claude_model(model);
    const bool gemini = lowered.starts_with("gemini-");

    // The hub numbers a trajectory by the `contents` it sends: one content per
    // turn, so the first request of a cascade carries 1, the request after one
    // tool round carries 3, and so on. `requestId` ends with that count and
    // `labels.last_step_index` with count-1, while `labels.request_id` ends
    // with the 0-based index of this request inside the trajectory — one prior
    // assistant message == one prior request.
    const auto contents = static_cast<int>(std::count_if(
        req.messages.begin(), req.messages.end(),
        [](const Message& m) { return m.role != "system"; }));
    const auto prior_requests = static_cast<int>(std::count_if(
        req.messages.begin(), req.messages.end(),
        [](const Message& m) { return m.role == "assistant"; }));
    // A user message sent after the model's final reply starts a new
    // execution, which the hub names with its own UUID; from the second one
    // on, labels carry the previous one's. Consecutive user messages (Filo's
    // context preamble and the prompt) are one execution.
    int executions = 1;
    const Message* previous = nullptr;
    for (const auto& message : req.messages) {
        if (message.role == "system") continue;
        if (message.role == "user" && previous && previous->role == "assistant"
            && previous->tool_calls.empty()) {
            ++executions;
        }
        previous = &message;
    }
    const int step = std::max(contents, 1);

    const std::string trajectory_id = trajectory_id_for(anchor);
    const std::string cascade_id = uuid_from_seed(anchor + "#agent");
    const std::string used_claude = claude ? "true" : "false";
    const auto profile = antigravity_wire_profile(model);

    // Alphabetical, exactly as the hub serialises it.
    std::string labels = "{";
    bool first_label = true;
    const auto append_label = [&](std::string_view key, std::string_view value) {
        if (!first_label) labels += ',';
        labels += labels_entry(key, value);
        first_label = false;
    };
    append_label("cascade_id", cascade_id);
    if (executions >= 2) {
        append_label("last_execution_id",
                     uuid_from_seed(anchor + "#execution/" + std::to_string(executions - 2)));
    }
    append_label("last_step_index", std::to_string(step - 1));
    if (profile.has_value() && !profile->model_enum.empty()) {
        append_label("model_enum", profile->model_enum);
    }
    append_label("request_id", trajectory_id + "-" + std::to_string(prior_requests));
    append_label("root_cascade_id", cascade_id);
    append_label("trajectory_id", trajectory_id);
    // The hub's own UI starts every cascade from this source.
    append_label("trajectory_source", "CORTEX_TRAJECTORY_SOURCE_CASCADE_CLIENT");
    append_label("used_claude", used_claude);
    append_label("used_claude_conservative", used_claude);
    append_label("used_non_gemini_model", gemini ? "false" : "true");
    labels += '}';

    GeminiRequestExtras extras;
    extras.system_instruction_role = "user";
    // The hub sends no `toolConfig` at all, and one thought signature per
    // replayed call part.
    extras.hub_field_order = true;
    // For a non-Gemini model (Claude) the hub sends each turn's thinking back
    // with its signature, and tool results as `user` turns; seen on 2.40.1.
    if (!gemini) {
        extras.replay_signed_thoughts = true;
        extras.tool_result_role = "user";
    }
    extras.skip_thought_signature_on_all_calls = is_gemini3_or_newer(model);
    extras.session_id = installation_session_id();
    extras.labels_json = std::move(labels);
    if (profile.has_value()) {
        extras.max_output_tokens_cap = profile->max_output_tokens;
    } else if (claude) {
        extras.max_output_tokens_cap = kClaudeMaxOutputTokens;
    }
    if (antigravity::takes_thinking_config(model)) {
        // includeThoughts is the only way the backend surfaces reasoning: the
        // model thinks either way, but without it no thought parts come back.
        extras.include_thoughts = true;
        extras.thinking_level = wire.thinking_level;
    }

    // Envelope in the hub's own key order: project, requestId, request, model,
    // userAgent, requestType.
    std::string payload = "{";
    if (const auto project = req.auth_properties.find("project_id");
        project != req.auth_properties.end() && !project->second.empty()) {
        payload += R"("project":")";
        payload += core::utils::escape_json_string(project->second);
        payload += "\",";
    }
    payload += R"("requestId":"agent/)" + cascade_id + '/' + next_request_timestamp_ms()
        + '/' + trajectory_id + '/' + std::to_string(step);
    payload += R"(","request":)";
    payload += serialize_gemini_request(req, req.model, &extras);
    payload += R"(,"model":")";
    payload += core::utils::escape_json_string(model);
    payload += R"(","userAgent":"antigravity","requestType":"agent"})";
    return payload;
}

cpr::Header GeminiAntigravityProtocol::build_headers(const core::auth::AuthInfo& auth) const {
    // The real hub client sends only its `User-Agent` beyond the standard
    // auth/content headers — no X-Goog-Api-Client, no Client-Metadata.
    cpr::Header headers{
        {"Content-Type", "application/json"},
        {"User-Agent", core::auth::antigravity::user_agent()},
    };
    for (const auto& [k, v] : auth.headers) {
        headers[k] = v;
    }
    return headers;
}

std::string GeminiAntigravityProtocol::build_url(std::string_view base_url,
                                                 std::string_view model) const {
    // Computed from per-stream state: the first host until an attempt fails,
    // then the ordered hosts cycle. A user-supplied endpoint never rotates.
    static constexpr std::array<std::string_view, 2> kHosts{
        kAntigravityEndpoint, kAntigravitySandboxEndpoint};
    if (trim_trailing_slashes(base_url) == kHosts.front()) {
        base_url = kHosts[static_cast<std::size_t>(failed_attempts_) % kHosts.size()];
    }
    return GeminiCodeAssistProtocol::build_url(base_url, model);
}

GoogleErrorVerdict classify_google_error(std::string_view body) {
    GoogleErrorVerdict verdict;
    if (body.empty()) return verdict;
    simdjson::dom::parser parser;
    simdjson::padded_string padded(body.data(), body.size());
    simdjson::dom::element root;
    if (parser.parse(padded).get(root) != simdjson::SUCCESS) return verdict;
    // The streaming endpoint wraps the error in a one-element array.
    if (simdjson::dom::array wrapped; root.get(wrapped) == simdjson::SUCCESS) {
        if (wrapped.at(0).get(root) != simdjson::SUCCESS) return verdict;
    }
    simdjson::dom::array details;
    if (root["error"]["details"].get(details) != simdjson::SUCCESS) return verdict;
    for (simdjson::dom::element detail : details) {
        std::string_view type;
        if (detail["@type"].get(type) != simdjson::SUCCESS) continue;
        if (type.ends_with("google.rpc.ErrorInfo")) {
            std::string_view reason;
            if (detail["reason"].get(reason) == simdjson::SUCCESS) verdict.reason = reason;
        } else if (type.ends_with("google.rpc.RetryInfo")) {
            // A protobuf Duration in JSON: "34.07s" (gemini-cli also accepts "900ms").
            std::string_view delay;
            if (detail["retryDelay"].get(delay) != simdjson::SUCCESS) continue;
            const bool millis = delay.ends_with("ms");
            delay.remove_suffix(millis ? 2 : (delay.ends_with('s') ? 1 : delay.size()));
            const double value = std::strtod(std::string(delay).c_str(), nullptr);
            if (value > 0.0) {
                verdict.retry_delay_seconds = static_cast<int32_t>(
                    std::ceil(std::min(millis ? value / 1000.0 : value, 86400.0)));
            }
        }
    }
    return verdict;
}

bool GoogleErrorVerdict::terminal() const noexcept {
    // Mirrors gemini-cli's classifyGoogleError + retryWithBackoff: a spent
    // quota, or a server delay longer than a retry would wait, is the user's
    // to see now rather than after a ladder of doomed attempts.
    // A capacity shortage is transient whatever delay it suggests (observed:
    // 59 s), and the hub keeps retrying it (`retry_model_capacity_exhausted`);
    // HttpLLMProvider's own server-delay ceiling still bounds the wait.
    return reason == "QUOTA_EXHAUSTED" || reason == "INSUFFICIENT_G1_CREDITS_BALANCE"
        || (retry_delay_seconds > kMaxHonouredRetryDelaySeconds
            && reason != "MODEL_CAPACITY_EXHAUSTED");
}

void GeminiAntigravityProtocol::on_response(const HttpResponse& response) {
    rate_limit_ = {};
    rate_limit_.is_rate_limited = response.status_code == 429;
    if (response.status_code == 200) return;
    // Status 0 is a transport failure.
    if (is_retryable(response)) {
        ++failed_attempts_;
        // A short server delay (RetryInfo) paces the retry; a long one made
        // the error terminal above, so it never holds the request.
        rate_limit_.retry_after = classify_google_error(response.body).retry_delay_seconds;
    }
}

transport::RetryPolicy GeminiAntigravityProtocol::stream_retry_policy() const noexcept {
    // "No capacity available for model …" (503/429 MODEL_CAPACITY_EXHAUSTED)
    // is routine on the shared Antigravity pool, and the hub client retries
    // it (`enable-model-capacity-exhausted-retries`). The generic three tries
    // within ~3.5 s surfaced it to the user; this ladder spans ~1.5 min
    // across both hosts, in the spirit of gemini-cli's 5 s → 30 s backoff.
    transport::RetryPolicy policy;
    policy.max_retries = 6;
    policy.initial_backoff = std::chrono::seconds(2);
    policy.maximum_backoff = std::chrono::seconds(30);
    return policy;
}

void GeminiAntigravityProtocol::enrich_rate_limit(std::string_view base_url,
                                                  const cpr::Header& headers,
                                                  const HttpResponse& response) {
    // After a transport failure the read would most likely wait out another
    // timeout, and its failure would then be cached.
    if (!usage_ || wire_model_.empty() || response.status_code == 0) return;
    try {
        if (auto quota = usage_->read(base_url, headers, project_, wire_model_)) {
            quota->is_rate_limited |= rate_limit_.is_rate_limited;
            rate_limit_ = std::move(*quota);
        }
    } catch (...) { /* Usage is best-effort and must not fail generation. */ }
}

bool GeminiAntigravityProtocol::is_retryable(const HttpResponse& response) const noexcept {
    const int status = response.status_code;
    if (status == 0 || status == 408) return true;
    if (status != 429 && status < 500) return false;
    try {
        return !classify_google_error(response.body).terminal();
    } catch (...) {
        return true;
    }
}

} // namespace core::llm::protocols
