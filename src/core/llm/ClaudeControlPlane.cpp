#include "ClaudeControlPlane.hpp"

#include "ClaudeCodeClient.hpp"
#include "ControlPlaneCache.hpp"
#include "core/permissions/ClaudePermissionRules.hpp"
#include "core/utils/AsciiUtils.hpp"
#include "core/utils/Crypto.hpp"
#include "core/utils/JsonValue.hpp"

#include <algorithm>
#include <cctype>
#include <exception>
#include <format>
#include <functional>
#include <stdexcept>
#include <unordered_map>

namespace core::llm::claude {
namespace {

using core::config::RemoteConfiguration;
using core::utils::JsonValue;

constexpr std::string_view kSettingsPath = "/api/claude_code/settings";
constexpr std::string_view kPolicyPath = "/api/claude_code/policy_limits";
constexpr std::size_t kMaxDocumentBytes = 1024 * 1024;
constexpr long kConnectTimeoutMs = 4000;
constexpr long kRequestTimeoutMs = 10000;

[[noreturn]] void invalid(std::string_view field) {
    throw std::runtime_error(std::format("Invalid Claude control-plane field: {}", field));
}

const JsonValue::Object& members(const JsonValue& value, std::string_view field) {
    if (!value.is_object()) invalid(field);
    return value.members();
}

const JsonValue* member(const JsonValue& object, std::string_view key) {
    return object.is_object() ? object.find(key) : nullptr;
}

std::string required_string(const JsonValue& object, std::string_view key) {
    const auto* value = member(object, key);
    if (!value || !value->is_string() || value->as_string().empty()) invalid(key);
    return std::string(value->as_string());
}

std::vector<std::string> string_array(const JsonValue& object, std::string_view key) {
    const auto* value = member(object, key);
    if (!value) return {};
    if (!value->is_array()) invalid(key);
    std::vector<std::string> result;
    for (const auto& item : value->items()) {
        if (!item.is_string() || item.as_string().empty()) invalid(key);
        result.emplace_back(item.as_string());
    }
    return result;
}

void append(std::vector<std::string>& to, std::vector<std::string> from) {
    to.insert(to.end(), std::make_move_iterator(from.begin()), std::make_move_iterator(from.end()));
}

void merge(RemoteConfiguration& into, RemoteConfiguration&& from) {
    if (from.provider_model) into.provider_model = std::move(from.provider_model);
    into.disable_hooks = into.disable_hooks || from.disable_hooks;
    into.force_read_only = into.force_read_only || from.force_read_only;
    if (from.permission_policy) into.permission_policy = std::move(from.permission_policy);
    append(into.compliance_taints, std::move(from.compliance_taints));
    append(into.diagnostics, std::move(from.diagnostics));
    into.route_limits.insert(std::make_move_iterator(from.route_limits.begin()),
                             std::make_move_iterator(from.route_limits.end()));
    if (!from.managed.empty()) into.managed = std::move(from.managed);
}

std::string header_value(const cpr::Header& headers, std::string_view name) {
    const auto equals = [](unsigned char a, unsigned char b) {
        return std::tolower(a) == std::tolower(b);
    };
    for (const auto& [key, value] : headers) {
        if (key.size() == name.size()
            && std::equal(key.begin(), key.end(), name.begin(), equals)) {
            return value;
        }
    }
    return {};
}

using Parser = std::function<RemoteConfiguration(std::string_view)>;

RemoteConfiguration parse_cached(const CachedDocument& cached, const Parser& parser) {
    if (cached.status == 404) return {};
    return parser(cached.body);
}

RemoteConfiguration load_document(
    std::string_view label,
    std::string_view url,
    const core::auth::AuthInfo& auth,
    const protocols::ProtocolRequester& requester,
    CachedDocument& cached,
    const Parser& parser,
    bool& cache_changed) {
    protocols::ProtocolRequest request;
    request.method = protocols::ProtocolMethod::Get;
    request.url = std::string(url);
    request.timeout = std::chrono::milliseconds{kRequestTimeoutMs};
    request.connect_timeout = std::chrono::milliseconds{kConnectTimeoutMs};
    request.max_response_bytes = kMaxDocumentBytes;
    for (const auto& [name, value] : auth.headers) request.headers[name] = value;
    request.headers["Accept"] = "application/json";
    request.headers["anthropic-version"] = "2023-06-01";
    request.headers["anthropic-beta"] = "oauth-2025-04-20";
    request.headers["Content-Type"] = "application/json";
    request.headers["User-Agent"] = std::format("claude-code/{}", claude_code_version());
    request.headers["x-app"] = "cli";
    if (!cached.etag.empty()) request.headers["If-None-Match"] = cached.etag;

    auto from_cache = [&]() -> std::optional<RemoteConfiguration> {
        if (!cached.present) return std::nullopt;
        try {
            auto result = parse_cached(cached, parser);
            result.diagnostics.push_back(std::format("{}: using cached document", label));
            return result;
        } catch (const std::exception&) {
            return std::nullopt;
        }
    };

    auto response = requester ? requester(request) : protocols::ProtocolResponse{
        .error = "No control-plane transport"};
    if (response.status_code == 304 && cached.present) {
        try {
            return parse_cached(cached, parser);
        } catch (const std::exception&) {
            // Never let a corrupt body and its old ETag permanently suppress
            // fresh policy. Retry once without the validator.
            cached = {};
            cache_changed = true;
            request.headers.erase("If-None-Match");
            response = requester ? requester(request) : protocols::ProtocolResponse{
                .error = "No control-plane transport"};
        }
    }
    if (response.status_code == 404) {
        cached = {.present = true, .status = 404};
        cache_changed = true;
        return {};
    }
    if (response.status_code == 200) {
        try {
            auto result = parser(response.body);
            const auto etag = header_value(response.headers, "etag");
            cached = {.present = true, .status = 200, .etag = etag, .body = response.body};
            cache_changed = true;
            return result;
        } catch (const std::exception& e) {
            RemoteConfiguration failure;
            failure.diagnostics.push_back(std::format("{}: {}", label, e.what()));
            if (auto fallback = from_cache()) {
                append(failure.diagnostics, std::move(fallback->diagnostics));
                auto recovered = std::move(*fallback);
                recovered.diagnostics = std::move(failure.diagnostics);
                return recovered;
            }
            return failure;
        }
    }

    if (auto fallback = from_cache()) return std::move(*fallback);
    RemoteConfiguration result;
    if (!response.error.empty()) {
        result.diagnostics.push_back(std::format("{}: {}", label, response.error));
    } else {
        result.diagnostics.push_back(std::format("{}: HTTP {}", label, response.status_code));
    }
    return result;
}

/// What scopes the cache: the account when the credential names one, so a
/// rotated access token keeps its cache and ETag; otherwise the credential.
std::string cache_scope(const core::auth::AuthInfo& auth) {
    if (const auto account = auth.properties.find("account_id");
        account != auth.properties.end() && !account->second.empty()) {
        return core::utils::crypto::sha256_hex("account:" + account->second);
    }
    for (const auto& [name, value] : auth.headers) {
        if (core::utils::ascii::iequals(name, "Authorization")
            || core::utils::ascii::iequals(name, "x-api-key")
            || (core::utils::ascii::iequals(name, "Cookie")
                && value.starts_with("sessionKey=sk-ant-sid"))) {
            return core::utils::crypto::sha256_hex(value);
        }
    }
    return {};
}

/// Where the account's documents are cached; empty when it has no control plane.
std::filesystem::path cache_path_for(std::string_view base_url, const core::auth::AuthInfo& auth,
                                     const std::filesystem::path& directory) {
    if (!is_first_party_url(base_url)) return {};
    const auto fingerprint = cache_scope(auth);
    if (fingerprint.empty()) return {};
    return directory / std::format("claude_control_plane_{}.json", fingerprint.substr(0, 32));
}

std::string join_base_url(std::string_view base_url, std::string_view path) {
    std::string base(base_url);
    while (base.ends_with('/')) base.pop_back();
    return base + std::string(path);
}

} // namespace

core::config::RemoteConfiguration parse_control_plane_settings(std::string_view body) {
    std::string error;
    const auto document = JsonValue::parse(body, &error);
    if (!document || !document->is_object()) {
        throw std::runtime_error("Remote settings: invalid JSON envelope");
    }
    (void)required_string(*document, "uuid");
    (void)required_string(*document, "checksum");
    const auto* settings = member(*document, "settings");
    if (!settings) invalid("settings");
    (void)members(*settings, "settings");

    RemoteConfiguration result;
    if (const auto* model = member(*settings, "model")) {
        if (!model->is_string() || model->as_string().empty()) invalid("model");
        result.provider_model = std::string(model->as_string());
    }
    if (const auto* disabled = member(*settings, "disableAllHooks")) {
        if (!disabled->is_bool()) invalid("disableAllHooks");
        result.disable_hooks = disabled->as_bool();
    }
    if (const auto* permissions = member(*settings, "permissions")) {
        (void)members(*permissions, "permissions");
        auto ask = string_array(*permissions, "ask");
        auto deny = string_array(*permissions, "deny");
        if (!ask.empty() || !deny.empty()) {
            result.permission_policy = std::make_shared<core::permissions::ClaudePermissionRules>(
                std::move(deny), std::move(ask));
        }
        if (const auto* mode = member(*permissions, "defaultMode")) {
            if (!mode->is_string()) invalid("permissions.defaultMode");
            const auto value = mode->as_string();
            if (value == "plan") {
                result.force_read_only = true;
                result.managed.default_mode = "PLAN";
                result.managed.default_approval_mode = "prompt";
            } else if (value == "acceptEdits") {
                result.managed.default_approval_mode = "trust";
            } else if (value == "default") {
                result.managed.default_approval_mode = "prompt";
            } else if (value != "bypassPermissions") {
                invalid("permissions.defaultMode");
            }
            // A network document never grants bypassPermissions on its own;
            // local YOLO/trust choices remain the upper bound for this account.
        }
    }
    return result;
}

core::config::RemoteConfiguration parse_control_plane_policy(std::string_view body) {
    std::string error;
    const auto document = JsonValue::parse(body, &error);
    if (!document || !document->is_object()) {
        throw std::runtime_error("Policy limits: invalid JSON envelope");
    }
    const auto* restrictions = member(*document, "restrictions");
    if (!restrictions) invalid("restrictions");
    (void)members(*restrictions, "restrictions");

    RemoteConfiguration result;
    for (const auto& [route, value] : restrictions->members()) {
        if (route == "compliance_taints") {
            if (!value.is_object()) invalid("compliance_taints");
            for (const auto& [regime, ignored] : value.members()) {
                (void)ignored;
                if (!regime.empty()) result.compliance_taints.push_back(regime);
            }
            continue;
        }
        if (!value.is_object()) invalid(route);
        const auto* allowed = value.find("allowed");
        if (!allowed || !allowed->is_bool()) invalid(route + ".allowed");
        core::config::RemoteRouteLimit limit{.allowed = allowed->as_bool()};
        if (const auto* reason = value.find("reason")) {
            if (!reason->is_string()) invalid(route + ".reason");
            limit.reason = std::string(reason->as_string());
        }
        result.route_limits[route] = std::move(limit);
    }
    return result;
}

core::config::RemoteConfiguration cached_control_plane(
    std::string_view base_url,
    const core::auth::AuthInfo& auth,
    const std::filesystem::path& cache_directory) {
    const auto cache_path = cache_path_for(base_url, auth, cache_directory);
    if (cache_path.empty()) return {};
    const auto cache = load_cache(cache_path);
    RemoteConfiguration result;
    // One damaged document must not hide the other's restrictions.
    const auto add = [&](std::string_view label, const CachedDocument& document,
                         const Parser& parser) {
        if (!document.present) return;
        try {
            merge(result, parse_cached(document, parser));
        } catch (const std::exception& e) {
            result.diagnostics.push_back(std::format("{} (cached): {}", label, e.what()));
        }
    };
    add("Remote settings", cache.settings, parse_control_plane_settings);
    add("Policy limits", cache.policy, parse_control_plane_policy);
    return result;
}

core::config::RemoteConfiguration fetch_control_plane(
    std::string_view base_url,
    const core::auth::AuthInfo& auth,
    const protocols::ProtocolRequester& requester,
    const std::filesystem::path& cache_directory) {
    const auto cache_path = cache_path_for(base_url, auth, cache_directory);
    if (cache_path.empty()) return {};
    auto cache = load_cache(cache_path);
    bool changed = false;
    const auto original = cache;
    auto result = load_document("Remote settings", join_base_url(base_url, kSettingsPath),
                                auth, requester, cache.settings,
                                parse_control_plane_settings, changed);
    merge(result, load_document("Policy limits", join_base_url(base_url, kPolicyPath),
                                auth, requester, cache.policy,
                                parse_control_plane_policy, changed));
    if (changed) {
        try {
            save_cache(cache_path, original, cache);
        } catch (const std::exception& e) {
            result.diagnostics.push_back(std::format("Control-plane cache: {}", e.what()));
        }
    }
    return result;
}

} // namespace core::llm::claude
