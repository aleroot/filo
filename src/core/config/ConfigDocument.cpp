#include "ConfigDocument.hpp"
#include "ConfigManager.hpp"
#include "ConfigSource.hpp"
#include "core/utils/StringUtils.hpp"

#include <algorithm>
#include <format>
#include <set>
#include <stdexcept>
#include <string>

namespace core::config {
namespace {
using core::utils::JsonValue;

std::string profile_name(std::string_view name) {
    return core::utils::str::to_lower_ascii_copy(core::utils::str::trim_ascii_view(name));
}

JsonValue canonical_document(JsonValue document) {
    if (const auto* profiles = document.find("profiles")) {
        auto normalized = JsonValue::object();
        for (const auto& [name, profile] : profiles->members()) normalized.set(profile_name(name), profile);
        document.set("profiles", std::move(normalized));
    }
    return document;
}

JsonValue settings_values(const JsonValue& settings) {
    auto values = settings;
    // settings.json writes managed numbers as strings; a word such as the
    // automatic notice lead, or a share of the window ("40%"), stays a string.
    for (const std::string_view key :
         {"auto_compact_threshold", "prompt_cache_guard_tokens", "prompt_cache_notice_seconds"}) {
        if (const auto* number = settings.find(key);
            number && number->is_string() && !number->as_string().empty()
            && number->as_string().find_first_not_of("0123456789") == std::string_view::npos) {
            values.set(std::string(key), JsonValue::integer(std::stoll(std::string(number->as_string()))));
        }
    }
    if (const auto* policy = settings.find("default_router_policy")) {
        auto router = JsonValue::object();
        router.set("default_policy", *policy);
        values.set("router", std::move(router));
    }
    // settings.json sets the effort of providers, it never defines one: as a
    // configuration layer its `providers` would create every name it holds.
    // ConfigManager applies them to the providers that exist instead.
    values.erase("providers");
    // Likewise `mcp_tool_loading` and `mcp_tool_disabled` name servers other
    // layers define.
    values.erase("mcp_tool_loading");
    values.erase("mcp_tool_disabled");
    return values;
}

} // namespace

void ConfigDocument::validate(const core::utils::JsonValue& root) {
    using core::utils::JsonValue;
    if (!root.is_object()) throw std::runtime_error("configuration root must be an object");
    const auto check = [](const JsonValue& object, std::initializer_list<std::string_view> keys,
                           const auto& valid, std::string_view type) {
        for (const auto key : keys) {
            if (const auto* value = object.find(key); value && !valid(*value)) {
                throw std::runtime_error(std::string(key) + " must be " + std::string(type));
            }
        }
    };
    const auto string = [](const JsonValue& v) { return v.is_string(); };
    const auto object = [](const JsonValue& v) { return v.is_object(); };
    const auto boolean = [](const JsonValue& v) { return v.is_bool(); };
    const auto integer = [](const JsonValue& v) { return v.as_integer().has_value(); };
    const auto strings = [](const JsonValue& v) {
        return v.is_array() && std::ranges::all_of(v.items(), [](const auto& item) { return item.is_string(); });
    };
    check(root, {"default_provider", "default_model_selection", "default_mode", "default_approval_mode",
                 "prompt_editor", "diff_comparer", "ui_banner", "ui_footer", "ui_model_info",
                 "ui_context_usage", "ui_timestamps", "ui_spinner", "ui_reasoning", "ui_effort", "ui_theme",
                 "reasoning_effort",
                 "context_compression", "advisor_model", "fast_mode", "steering_mode", "prompt_cache_keep_warm", "active_profile",
                 "default_router_policy", "session_retention_days", "revert_history_days", "builtin_tools",
                 "work_parallel_forks", "work_list_mode", "work_pick", "work_end_time",
                 "fork_tab_auto_close", "mid_turn_submit"},
          string, "a string");
    check(root, {"tool_recovery", "strict_tool_schemas"}, boolean, "a boolean");
    check(root, {"tool_output_token_limit"}, integer, "an integer");
    const auto managed_count = [&](const JsonValue& v) {
        // settings.json writes this managed preference as a string.
        return integer(v) || (v.is_string() && !v.as_string().empty()
            && v.as_string().find_first_not_of("0123456789") == std::string_view::npos);
    };
    check(root, {"prompt_cache_guard_tokens"}, managed_count,
          "an integer or a numeric settings string");
    check(root, {"auto_compact_threshold"}, [&](const JsonValue& v) {
        return integer(v)
            || (v.is_string() && normalize_auto_compact_setting(v.as_string()).has_value());
    }, "an integer, a token count such as \"400k\", a share of the window such as \"40%\", or \"auto\"");
    check(root, {"ui_input_height"}, [&](const JsonValue& v) {
        const auto number = v.as_integer();
        return (number && normalize_input_height_setting(std::to_string(*number)).has_value())
            || (v.is_string() && normalize_input_height_setting(v.as_string()).has_value());
    }, std::format("a share of the terminal height from {}% to {}%, such as \"50%\"",
                   kMinInputHeightPercent, kMaxInputHeightPercent));
    check(root, {"prompt_cache_notice_seconds"}, [&](const JsonValue& v) {
        return managed_count(v) || (v.is_string() && v.as_string() == kPromptCacheNoticeAutomatic);
    }, "an integer, a numeric settings string or \"auto\"");
    check(root, {"providers", "subagents", "tools", "tool_policies", "hooks", "router", "profiles"}, object, "an object");
    check(root, {"mcp_tool_loading"}, [&](const JsonValue& v) {
        return v.is_object() && std::ranges::all_of(v.members(), [&](const auto& field) {
            return field.second.is_string() && is_mcp_tool_loading(field.second.as_string());
        });
    }, "an object of \"auto\", \"loaded\" or \"on_demand\" by MCP server name");
    check(root, {"mcp_tool_disabled"}, [&](const JsonValue& v) {
        return v.is_object() && std::ranges::all_of(v.members(), [&](const auto& field) {
            return field.second.is_string();
        });
    }, "an object of comma-separated tool names by MCP server name");
    if (const auto* providers = root.find("providers")) {
        for (const auto& [name, provider] : providers->members()) {
            if (!provider.is_object()) throw std::runtime_error("provider must be an object: " + name);
            check(provider, {"api_type", "api_key", "model", "base_url", "auth_type", "reasoning_effort",
                              "wire_api", "service_tier", "prompt_cache_ttl", "message_threads", "model_path", "chat_template"}, string, "a string");
            check(provider, {"stream_usage", "use_credits", "use_mmap", "use_mlock"}, boolean, "a boolean");
            check(provider, {"thinking_budget", "context_window", "top_k", "seed", "context_size", "batch_size",
                              "threads", "threads_batch", "gpu_layers"}, integer, "an integer");
            check(provider, {"temperature", "top_p"}, [](const auto& v) { return v.is_number(); }, "a number");
            check(provider, {"llamacpp"}, object, "an object");
            if (const auto* local = provider.find("llamacpp")) {
                check(*local, {"context_size", "batch_size", "threads", "threads_batch", "gpu_layers"}, integer, "an integer");
                check(*local, {"use_mmap", "use_mlock"}, boolean, "a boolean");
            }
        }
    }
    if (const auto* servers = root.find("mcp_servers")) {
        if (!servers->is_array()) throw std::runtime_error("mcp_servers must be an array");
        std::set<std::string> names;
        for (const auto& server : servers->items()) {
            const auto* name = server.find("name");
            if (!server.is_object() || !name || !name->is_string() || name->as_string().empty()) {
                throw std::runtime_error("MCP server needs a nonempty name");
            }
            if (!names.emplace(name->as_string()).second) throw std::runtime_error("duplicate MCP server name");
            check(server, {"transport", "command", "url", "auth", "oauth_client_id", "oauth_client_secret"}, string, "a string");
            check(server, {"args", "env"}, strings, "an array of strings");
            check(server, {"request_timeout_ms", "timeout_ms"}, integer, "an integer");
            check(server, {"deferred"}, boolean, "a boolean");
            check(server, {"oauth_scopes"}, [&](const auto& v) { return string(v) || strings(v); }, "a string or string array");
            check(server, {"headers"}, [&](const auto& v) {
                return strings(v) || (v.is_object() && std::ranges::all_of(v.members(), [&](const auto& field) { return string(field.second); }));
            }, "an object of strings or a string array");
        }
    }
    for (const auto section : {"profiles", "subagents", "tools", "tool_policies"}) {
        if (const auto* values = root.find(section)) {
            for (const auto& [name, value] : values->members()) {
                if (!value.is_object()) throw std::runtime_error(std::string(section) + "." + name + " must be an object");
                if (std::string_view(section) == "profiles") {
                    validate(value);
                    check(value, {"extends", "extends_from"}, [&](const auto& v) { return string(v) || strings(v); }, "a string or string array");
                }
            }
        }
    }
}

ConfigDocument ConfigDocument::load(const ConfigSource& source, const std::filesystem::path& workspace) {
    source.verify_available();
    ConfigDocument result{{}, JsonValue::object(), JsonValue::object(), {}};
    const auto append_layers = [&](const auto& documents, JsonValue& managed_settings) {
        for (const auto file : {"config.json", "auth_defaults.json", "settings.json", "mcp_servers.json", "subagents.json", "profile_defaults.json"}) {
            const auto found = documents.find(file);
            if (found == documents.end()) continue;
            validate(found->second);
            const auto document = canonical_document(found->second);
            result.layers.push_back(std::string_view(file) == "settings.json" ? settings_values(document) : document);
            if (std::string_view(file) == "settings.json") {
                for (const auto& [name, value] : document.members()) managed_settings.set(name, value);
            }
        }
        if (const auto models = documents.find("model_defaults.json"); models != documents.end()) {
            validate(models->second);
            result.model_defaults.push_back(models->second);
        }
    };
    const auto saved_documents = [](const auto& directory) {
        ConfigSource::Documents documents;
        for (const auto file : {"config.json", "auth_defaults.json", "settings.json", "mcp_servers.json",
                                "subagents.json", "profile_defaults.json", "model_defaults.json"}) {
            if (auto document = ConfigSource::read_document(directory / file)) documents.emplace(file, std::move(*document));
        }
        return documents;
    };
    // An explicitly supplied default directory has already been loaded by
    // the normal fallback sequence. Only its isolated saved state is new.
    if (source.input_path() != source.fallback_directory()) append_layers(source.documents(), result.user_settings);
    append_layers(saved_documents(source.state_directory()), result.user_settings);
    append_layers(saved_documents(source.workspace_state_directory(workspace)), result.workspace_settings);
    return result;
}

} // namespace core::config
