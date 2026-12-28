#include "PromptSeedCodec.hpp"

#include "../utils/JsonWriter.hpp"

#include <simdjson.h>

#include <cstdint>
#include <exception>
#include <ranges>
#include <utility>

namespace core::agent {

namespace {

using core::utils::JsonWriter;
using simdjson::dom::element;

template <typename Range, typename Write>
void write_array(JsonWriter& out, std::string_view key, const Range& items, Write write) {
    out.key(key);
    const auto array = out.array();
    bool first = true;
    for (const auto& item : items) {
        if (!std::exchange(first, false)) out.comma();
        write(item);
    }
}

/// The instructions and skills are long and rarely differ from the prompt's,
/// which @p prompt holds, so they are written only when they do.
void write_settings(JsonWriter& out, std::string_view key, const SessionSettings& settings,
                    const SessionSettings& prompt) {
    out.key(key);
    const auto object = out.object();
    out.kv_str("mode", to_string(settings.mode)).comma();
    out.kv_str("primary", settings.workspace.primary.string()).comma();
    write_array(out, "directories", settings.workspace.directories,
                [&](const auto& directory) { out.str(directory.string()); });
    if (settings.steering != prompt.steering) out.comma().kv_str("steering", settings.steering);
    if (settings.skills != prompt.skills) out.comma().kv_str("skills", settings.skills);
}

// Readers throw on a missing or mistyped field; decode_prompt_seed() turns
// that into nullopt.

[[nodiscard]] std::string text(const element& object, std::string_view key) {
    return std::string(std::string_view(object[key]));
}

[[nodiscard]] SessionSettings read_settings(const element& object, const SessionSettings& prompt) {
    SessionSettings settings{
        .workspace = {.primary = text(object, "primary")},
        .mode = agent_mode_from_string(text(object, "mode")),
        .steering = prompt.steering,
        .skills = prompt.skills,
    };
    for (const element directory : simdjson::dom::array(object["directories"])) {
        settings.workspace.directories.emplace_back(std::string_view(directory));
    }
    std::string_view changed;
    if (object["steering"].get(changed) == simdjson::SUCCESS) settings.steering = changed;
    if (object["skills"].get(changed) == simdjson::SUCCESS) settings.skills = changed;
    return settings;
}

} // namespace

std::string encode_prompt_seed(const PromptState::Seed& seed) {
    JsonWriter out;
    {
        const auto object = out.object();
        write_array(out, "layers", seed.plan.layers(), [&](const core::context::ContextLayer& layer) {
            const auto item = out.object();
            out.kv_num("kind", static_cast<int>(layer.kind)).comma();
            out.kv_num("stability", static_cast<int>(layer.stability)).comma();
            out.kv_str("name", layer.name).comma();
            out.kv_str("content", layer.content);
        });
        out.comma();
        write_array(out, "memory_entry_ids", seed.memory_entry_ids,
                    [&](const std::string& id) { out.str(id); });
        out.comma();
        out.kv_str("tools", seed.tools.to_setting()).comma();
        write_settings(out, "settings", seed.settings, seed.settings);
        out.comma();
        write_settings(out, "announced_settings", seed.announced_settings.value_or(seed.settings),
                       seed.settings);
        out.comma();
        out.kv_str("task_state", seed.task_state.value_or("")).comma();
        out.kv_str("announced_task_state", seed.announced_task_state).comma();
        write_array(out, "announcements", seed.announcements,
                    [&](const PromptState::Announcement& told) {
            const auto item = out.object();
            out.kv_str("message", told.message).comma();
            write_settings(out, "settings", told.settings, seed.settings);
            out.comma();
            out.kv_str("task_state", told.task_state);
        });
    }
    return std::move(out).take();
}

std::optional<PromptState::Seed> decode_prompt_seed(std::string_view json) {
    try {
        simdjson::dom::parser parser;
        const element root = parser.parse(json);
        PromptState::Seed seed;
        for (const element layer : simdjson::dom::array(root["layers"])) {
            const auto kind = std::int64_t(layer["kind"]);
            const auto stability = std::int64_t(layer["stability"]);
            if (kind < 0 || kind > std::to_underlying(core::context::ContextLayerKind::ConversationState)
                || stability < 0
                || stability > std::to_underlying(core::context::PromptStability::Dynamic)) {
                return std::nullopt;
            }
            seed.plan.append({
                .kind = static_cast<core::context::ContextLayerKind>(kind),
                .stability = static_cast<core::context::PromptStability>(stability),
                .name = text(layer, "name"),
                .content = text(layer, "content"),
            });
        }
        seed.prefix = seed.plan.render();
        for (const element id : simdjson::dom::array(root["memory_entry_ids"])) {
            seed.memory_entry_ids.emplace_back(std::string_view(id));
        }
        // Absent from a session an older version saved: every tool.
        std::string_view tools;
        if (root["tools"].get(tools) == simdjson::SUCCESS) {
            seed.tools = core::tools::ToolSelection::from_setting(tools);
        }
        seed.settings = read_settings(root["settings"], describe_project(seed.plan));
        seed.announced_settings = read_settings(root["announced_settings"], seed.settings);
        seed.task_state = text(root, "task_state");
        seed.announced_task_state = text(root, "announced_task_state");
        for (const element told : simdjson::dom::array(root["announcements"])) {
            seed.announcements.push_back({
                .message = text(told, "message"),
                .settings = read_settings(told["settings"], seed.settings),
                .task_state = text(told, "task_state"),
            });
        }
        seed.carried = true;
        return seed;
    } catch (const std::exception&) {
        // Not the fields above, or layers PromptPlan refuses.
        return std::nullopt;
    }
}

} // namespace core::agent
