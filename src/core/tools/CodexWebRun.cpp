#include "CodexWebRun.hpp"

#include "ExecTool.hpp"
#include "ToolNames.hpp"
#include "WebBackendAdapters.hpp"
#include "../agent/RepositoryContextMessage.hpp"
#include "../utils/JsonWriter.hpp"
#include "../utils/StringUtils.hpp"

#include <simdjson.h>

#include <algorithm>
#include <array>
#include <format>
#include <optional>

namespace core::tools {
namespace {

#include "CodexWebRunData.inc"

/// codex-rs ext/web-search/src/description.rs STANDARD_PROMPT_MODELS: the
/// models that read the long description (matched as a substring, so
/// provider-qualified ids count).
constexpr std::array<std::string_view, 8> kStandardPromptModels{
    "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gpt-6-luna",   "gpt-6-sol",   "gpt-6.1-sol",   "gpt-6.1-terra",
};

/// codex-api SearchCommands, the fields a call may carry. Others are dropped
/// as serde drops them when Codex parses the call.
constexpr std::array<std::string_view, 12> kCommandFields{
    "search_query", "literature_search_query", "image_query", "open", "click", "find",
    "screenshot", "finance", "weather", "sports", "time", "response_length",
};
constexpr std::string_view kLiteratureSearchQuery = "literature_search_query";

/// codex-rs ext/web-search/src/history.rs ASSISTANT_CONTEXT_TOKEN_LIMIT, in
/// bytes at Codex's four bytes per token.
constexpr std::size_t kAssistantContextBytes = 1'000 * 4;

[[nodiscard]] std::string tool_error(std::string_view message) {
    return std::format(R"({{"error":"{}"}})", core::utils::escape_json_string(message));
}

/// The commands Codex forwards: the known fields of @p arguments, nulls
/// left out (codex-rs schema.rs / tool.rs parse_commands).
[[nodiscard]] std::expected<std::string, std::string> forwarded_commands(
    std::string_view arguments, bool literature_search) {
    if (core::utils::str::trim_ascii_view(arguments).empty()) return std::string("{}");
    simdjson::dom::parser parser;
    simdjson::padded_string padded(arguments);
    simdjson::dom::element doc;
    simdjson::dom::object object;
    if (parser.parse(padded).get(doc) != simdjson::SUCCESS || doc.get(object) != simdjson::SUCCESS) {
        return std::unexpected("web.run expects a JSON object of commands");
    }
    core::utils::JsonWriter writer(arguments.size() + 16);
    {
        auto root = writer.object();
        bool first = true;
        for (const auto field : object) {
            const std::string_view key = field.key;
            if (std::ranges::find(kCommandFields, key) == kCommandFields.end()) continue;
            if (field.value.is_null()) continue;
            // codex-rs tool.rs: the same error Codex answers with.
            if (key == kLiteratureSearchQuery && !literature_search) {
                return std::unexpected("literature_search_query is unavailable for this model");
            }
            if (!first) writer.comma();
            first = false;
            writer.kv_raw(key, simdjson::minify(field.value));
        }
    }
    return std::move(writer).take();
}

[[nodiscard]] bool is_user_text(const core::llm::Message& message) {
    return message.role == "user" && !message.synthetic
        && message.name != core::agent::kRepositoryContextMessageName
        && !core::utils::str::trim_ascii_view(message.content).empty();
}

} // namespace

ToolDefinition web_run_definition(std::string_view model, bool literature_search) {
    const bool standard = std::ranges::any_of(kStandardPromptModels, [&](std::string_view name) {
        return model.find(name) != std::string_view::npos;
    });
    std::string description;
    if (standard) {
        description = kWebRunStandardDescription;
    } else {
        description = kWebRunCompactDescription;
        if (literature_search) description += kWebRunLiteratureGuidance;
    }
    std::string schema(kWebRunParameters);
    if (!literature_search) {
        // codex-rs schema.rs removes the property the model may not use.
        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        simdjson::dom::object properties;
        if (parser.parse(schema).get(doc) == simdjson::SUCCESS
            && doc["properties"].get(properties) == simdjson::SUCCESS) {
            core::utils::JsonWriter writer(schema.size());
            {
                auto root = writer.object();
                writer.kv_str("type", "object").comma().key("properties");
                {
                    auto props = writer.object();
                    bool first = true;
                    for (const auto field : properties) {
                        if (field.key == kLiteratureSearchQuery) continue;
                        if (!first) writer.comma();
                        first = false;
                        writer.kv_raw(field.key, simdjson::minify(field.value));
                    }
                }
            }
            schema = std::move(writer).take();
        }
    }
    return ToolDefinition{
        .name = std::string(names::kWebRun),
        .title = std::string(names::kWebRunTitle),
        .description = std::move(description),
        .input_schema = std::move(schema),
        // The ChatGPT backend reserves web.run and accepts only the
        // declaration Codex sends, key order included.
        .verbatim_input_schema = true,
        .annotations = {
            .read_only_hint = true,
            .destructive_hint = false,
            .idempotent_hint = false,
            .open_world_hint = true,
        },
        // Like web_search: the backend does not authorize its own requests.
        .network_mediation = NetworkMediation::mediated,
        .agent_only = true,
    };
}

std::string web_run_recent_input(const std::vector<core::llm::Message>& history) {
    // codex-rs tools/src/response_history.rs retain_tail_from_last_n_user_messages(2):
    // from the previous user message through the latest, nothing after it.
    std::optional<std::size_t> latest;
    std::optional<std::size_t> previous;
    for (std::size_t i = history.size(); i-- > 0;) {
        if (!is_user_text(history[i])) continue;
        if (!latest) {
            latest = i;
        } else {
            previous = i;
            break;
        }
    }
    if (!latest) return {};
    const std::size_t first = previous.value_or(*latest);

    core::utils::JsonWriter writer(4096);
    std::size_t assistant_budget = kAssistantContextBytes;
    {
        auto items = writer.array();
        bool first_item = true;
        for (std::size_t i = first; i <= *latest; ++i) {
            const auto& message = history[i];
            std::string text;
            std::string_view role;
            std::string_view part;
            if (is_user_text(message)) {
                text = message.content;
                role = "user";
                part = "input_text";
            } else if (message.role == "assistant" && !message.content.empty()) {
                // truncate_assistant_output_text_to_token_budget: one budget
                // shared in order; what does not fit is cut, then dropped.
                if (assistant_budget == 0) continue;
                text = message.content;
                if (text.size() <= assistant_budget) {
                    assistant_budget -= text.size();
                } else {
                    text = codex_token_truncated(text, assistant_budget);
                    assistant_budget = 0;
                }
                role = "assistant";
                part = "output_text";
            } else {
                continue;
            }
            if (!first_item) writer.comma();
            first_item = false;
            auto item = writer.object();
            writer.kv_str("type", "message").comma().kv_str("role", role).comma().key("content");
            auto content = writer.array();
            auto entry = writer.object();
            writer.kv_str("type", part).comma().kv_str("text", text);
        }
    }
    return std::move(writer).take();
}

std::string execute_web_run(std::string_view arguments,
                            const ToolInvocationContext& context,
                            std::string recent_input,
                            bool literature_search) {
    auto commands = forwarded_commands(arguments, literature_search);
    if (!commands) return tool_error(commands.error());
    auto output = web::codex_web_run(
        web::CodexWebRunRequest{
            .commands_json = std::move(*commands),
            .input_json = std::move(recent_input),
        },
        context);
    if (!output) return tool_error(output.error());
    return std::move(*output);
}

} // namespace core::tools
