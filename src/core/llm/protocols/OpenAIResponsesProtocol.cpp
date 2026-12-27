#include "OpenAIResponsesProtocol.hpp"
#include "ResponseItemIds.hpp"
#include "OpenAIUsage.hpp"
#include "ReasoningEffortRejection.hpp"
#include "CodexPersistentMode.hpp"
#include "CodexToolUpdates.hpp"
#include "../ReasoningEffortResolution.hpp"
#include "SseUtils.hpp"
#include "OpenAIProtocol.hpp"
#include "ProviderLimits.hpp"
#include "../CodexUsageClient.hpp"
#include "../ModelCatalogProvider.hpp"
#include "../../auth/CodexClientIdentity.hpp"
#include "../Models.hpp"
#include "../ModelRegistry.hpp"
#include "../ProviderClientIdentity.hpp"
#include "../transport/HttpHeaderUtils.hpp"
#include "../../logging/Logger.hpp"
#include "../../tools/StrictToolSchema.hpp"
#include "../../tools/ToolSchema.hpp"
#include "../../tools/ToolNames.hpp"
#include "../../tools/ExecTool.hpp"
#include "../CatalogToolMode.hpp"
#include "../StrictToolPolicy.hpp"
#include "../../utils/JsonUtils.hpp"
#include "../../utils/JsonWriter.hpp"
#include "../../utils/AsciiUtils.hpp"
#include "../../utils/StringUtils.hpp"
#include "core/utils/TimeUtils.hpp"
#include "core/version/Version.hpp"
#include <simdjson.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <climits>
#include <cstdint>
#include <ctime>
#include <format>
#include <iterator>
#include <limits>
#include <random>
#include <ranges>
#include <unordered_set>
#include <set>
#include <tuple>

namespace core::llm::protocols {

using core::llm::ToolSchemaWire;
using core::llm::configured_strict_tool_dialect;

namespace {

[[nodiscard]] std::string extract_assistant_output_text(simdjson::dom::object item);

[[nodiscard]] std::string generate_prompt_cache_key() {
    static thread_local std::mt19937_64 rng(std::random_device{}());
    std::uniform_int_distribution<uint64_t> dist;
    const uint64_t hi = dist(rng);
    const uint64_t lo = dist(rng);
    return std::format("filo-{0:016x}{1:016x}", hi, lo);
}

void append_member_before_object_end(std::string& object_json, std::string_view member_json) {
    if (object_json.empty() || object_json.back() != '}') return;
    object_json.pop_back();
    object_json += ',';
    object_json += member_json;
    object_json += '}';
}

[[nodiscard]] std::string websocket_url_for_responses(std::string_view base_url) {
    std::string url(base_url);
    if (url.starts_with("https://")) {
        url.replace(0, std::string("https://").size(), "wss://");
    } else if (url.starts_with("http://")) {
        url.replace(0, std::string("http://").size(), "ws://");
    }
    return url + "/responses";
}

/// Whether the model calls its tools from an `exec` script (catalog
/// `tool_mode: code_mode_only`) instead of calling them directly. A request
/// that offers no tools offers no script either, and neither does a build
/// without the JavaScript runtime.
[[nodiscard]] bool uses_tool_script(const ChatRequest& request) {
    return core::tools::tool_script_available()
        && !request.tools.empty()
        && request_uses_code_mode(request);
}

// The names a script model was trained to call some of Filo's tools by
// (codex-rs core/src/tools/handlers): AskUserQuestion is Codex's top-level
// `request_user_input` (request_user_input_spec.rs); the current time and the
// wait live in Codex's `clock` namespace (current_time.rs, sleep.rs). The
// names are Codex's only on the wire.
struct CodexToolName {
    std::string_view filo;
    /// Empty: the default namespace.
    std::string_view ns;
    std::string_view wire;
};
constexpr std::string_view kRequestUserInput = "request_user_input";
constexpr std::string_view kClockNamespace = "clock";
constexpr std::string_view kWebNamespace = "web";
constexpr std::array kCodexToolNames{
    CodexToolName{core::tools::names::kAskUserQuestion, {}, kRequestUserInput},
    CodexToolName{core::tools::names::kGetCurrentTime, kClockNamespace, "curr_time"},
    CodexToolName{core::tools::names::kSleep, kClockNamespace, "sleep"},
    // codex-rs ext/web-search tool.rs: `run` in the `web` namespace.
    CodexToolName{core::tools::names::kWebRun, kWebNamespace, "run"},
};

/// The description of a namespace the wire declares (codex-rs ToolSpec::Namespace).
[[nodiscard]] std::string_view codex_namespace_description(std::string_view ns) noexcept {
    if (ns == kClockNamespace) return "Tools for reading and waiting on time.";
    // codex-rs tools/src/responses_api.rs default_namespace_description.
    if (ns == kWebNamespace) return "Tools in the web namespace.";
    return {};
}

[[nodiscard]] const CodexToolName* codex_tool_by_filo_name(std::string_view name) noexcept {
    const auto found = std::ranges::find(kCodexToolNames, name, &CodexToolName::filo);
    return found == kCodexToolNames.end() ? nullptr : &*found;
}

/// The entry for a call the model made as @p wire in namespace @p ns. A call
/// may name its namespace as a prefix (`clock.sleep`) instead.
[[nodiscard]] const CodexToolName* codex_tool_by_wire_name(std::string_view ns,
                                                         std::string_view wire) noexcept {
    if (ns.empty() || ns == "functions") {
        if (const auto dot = wire.find('.'); dot != std::string_view::npos) {
            ns = wire.substr(0, dot);
            wire.remove_prefix(dot + 1);
        }
    }
    if (ns == "functions") ns = {};
    for (const auto& entry : kCodexToolNames) {
        if (entry.ns == ns && entry.wire == wire) return &entry;
    }
    return nullptr;
}

[[nodiscard]] std::string_view wire_tool_name(std::string_view name, bool codex_tool_names) {
    const auto* entry = codex_tool_names ? codex_tool_by_filo_name(name) : nullptr;
    return entry ? entry->wire : name;
}

/// The namespace a call to @p name is declared and replayed in: its Codex
/// namespace, else `functions` when the conversation declares its tools in
/// one, else none.
[[nodiscard]] std::string_view wire_tool_namespace(std::string_view name,
                                                   bool namespaced,
                                                   bool codex_tool_names) {
    if (const auto* entry = codex_tool_names ? codex_tool_by_filo_name(name) : nullptr;
        entry && !entry->ns.empty()) {
        return entry->ns;
    }
    return namespaced ? "functions" : std::string_view{};
}

[[nodiscard]] std::string filo_tool_name(std::string_view ns, std::string_view wire_name) {
    const auto* entry = codex_tool_by_wire_name(ns, wire_name);
    return std::string(entry ? entry->filo : wire_name);
}

// The harness code_mode_only models were trained on (codex-rs
// core/src/tools/code_mode/execute_spec.rs, wait_spec.rs): `exec` is a
// freeform tool whose input is the script, constrained by this grammar (an
// optional `// @exec:` options line, then the source); `wait` resumes a
// script that yielded.
constexpr std::string_view kExecGrammar = R"(
start: pragma_source | plain_source
pragma_source: PRAGMA_LINE NEWLINE SOURCE
plain_source: SOURCE

PRAGMA_LINE: /[ \t]*\/\/ @exec:[^\r\n]*/
NEWLINE: /\r?\n/
SOURCE: /[\s\S]+/
)";

void append_function_tool(
    std::string& payload,
    const core::tools::ToolDefinition& def,
    std::optional<core::tools::schema::StrictDialect> strict_dialect);

void append_direct_tools(std::string& payload, std::span<const Tool> tools, bool first);

void append_tool_script(std::string& payload, const std::vector<Tool>& tools) {
    payload += R"({"type":"custom","name":")";
    payload += core::tools::names::kExec;
    payload += R"(","description":")";
    payload += core::utils::escape_json_string(core::tools::tool_script_description(tools));
    payload += R"(","format":{"type":"grammar","syntax":"lark","definition":")";
    payload += core::utils::escape_json_string(kExecGrammar);
    payload += R"("}},{"type":"function","name":")";
    payload += core::tools::names::kWait;
    payload += R"(","description":")";
    payload += core::utils::escape_json_string(core::tools::wait_tool_description());
    payload += R"(","strict":false,"parameters":{"type":"object","properties":{)"
               R"("cell_id":{"type":"string","description":"Identifier of the running exec cell."},)"
               R"("yield_time_ms":{"type":"number","description":"Wait before yielding more output. Defaults to 10000 ms."},)"
               R"("max_tokens":{"type":"number","description":"Output token budget for this wait call. Defaults to 10000 tokens."},)"
               R"("terminate":{"type":"boolean","description":"True stops the running exec cell; false or omitted waits for output."}},)"
               R"("required":["cell_id"],"additionalProperties":false}})";
    append_direct_tools(payload, tools, /*first=*/false);
}

/// Whether a script model declares @p tool beside `exec`, in the default
/// namespace or one of Codex's own, instead of inside it.
[[nodiscard]] bool declared_beside_script(const Tool& tool) {
    return core::tools::is_direct_only_tool(tool.function.name)
        || !wire_tool_namespace(tool.function.name, false, true).empty();
}

/// The tools that talk to the user stay beside exec, as Codex exposes them
/// (ToolExposure::DirectModelOnly). AskUserQuestion goes out as Codex's
/// request_user_input with Codex's schema. Comma-separated, after a comma
/// unless @p first.
void append_direct_tools(std::string& payload, std::span<const Tool> tools, bool first) {
    for (const auto& tool : tools) {
        if (!core::tools::is_direct_only_tool(tool.function.name)) continue;
        if (!wire_tool_namespace(tool.function.name, false, true).empty()) continue;
        if (!first) payload += ',';
        first = false;
        if (tool.function.name != core::tools::names::kAskUserQuestion) {
            append_function_tool(payload, tool.function, std::nullopt);
            continue;
        }
        payload += R"({"type":"function","name":")";
        payload += kRequestUserInput;
        payload += R"(","description":"Request user input for one to three short questions and wait for the response.",)"
                   R"("strict":false,"parameters":{"type":"object","properties":{"questions":{"type":"array",)"
                   R"("description":"Questions to show the user. Prefer 1 and do not exceed 3","items":{"type":"object",)"
                   R"("properties":{"id":{"type":"string","description":"Stable identifier for mapping answers (snake_case)."},)"
                   R"("header":{"type":"string","description":"Short header label shown in the UI (12 or fewer chars)."},)"
                   R"("question":{"type":"string","description":"Single-sentence prompt shown to the user."},)"
                   R"("options":{"type":"array","description":"Provide 2-3 mutually exclusive choices. Put the recommended option first and suffix its label with \"(Recommended)\". Do not include an \"Other\" option in this list; the client will add a free-form \"Other\" option automatically.",)"
                   R"("items":{"type":"object","properties":{"label":{"type":"string","description":"User-facing label (1-5 words)."},)"
                   R"("description":{"type":"string","description":"One short sentence explaining impact/tradeoff if selected."}},)"
                   R"("required":["label","description"],"additionalProperties":false}}},)"
                   R"("required":["id","header","question","options"],"additionalProperties":false}}},)"
                   R"("required":["questions"],"additionalProperties":false}})";
    }
}

void append_function_tool(
    std::string& payload,
    const core::tools::ToolDefinition& def,
    std::optional<core::tools::schema::StrictDialect> strict_dialect) {
    payload += R"({"type":"function","name":")";
    payload += core::utils::escape_json_string(def.name);
    payload += R"(","description":")";
    payload += core::utils::escape_json_string(def.description);
    if (def.verbatim_input_schema) {
        payload += R"(","strict":false,"parameters":)";
        payload += def.input_schema;
        payload += "}";
        return;
    }
    // Strict mode compiles the schema into a decoding grammar, which is the
    // only place an out-of-shape argument can be prevented rather than
    // rejected. A contract that does not survive the projection stays on the
    // permissive path instead of being silently narrowed.
    const std::string canonical_schema =
        core::tools::schema::canonical_input_schema(def);
    const auto strict_schema = strict_dialect.has_value()
        ? core::tools::schema::strict_input_schema(canonical_schema, *strict_dialect)
        : std::nullopt;
    payload += strict_schema.has_value() ? R"(","strict":true,"parameters":)"
                                         : R"(","strict":false,"parameters":)";
    payload += strict_schema.value_or(canonical_schema);
    payload += "}";
}

/// The tools of the default namespace, comma-separated: hosted tools first,
/// then either each tool as a function, or, for a script model, `exec` (which
/// declares them) and `wait`.
void append_default_namespace_tools(
    std::string& payload,
    const ChatRequest& request,
    std::span<const std::string_view> hosted_tool_types,
    std::optional<core::tools::schema::StrictDialect> strict_dialect) {
    bool first = true;
    const auto separate = [&] {
        if (!first) payload += ',';
        first = false;
    };
    for (const std::string_view type : hosted_tool_types) {
        separate();
        payload += R"({"type":")";
        payload += core::utils::escape_json_string(type);
        payload += R"("})";
    }
    if (uses_tool_script(request)) {
        separate();
        append_tool_script(payload, request.tools);
    } else {
        for (const auto& tool : request.tools) {
            separate();
            append_function_tool(payload, tool.function, strict_dialect);
        }
    }
}

/// For a script model, each namespace of its own the offered tools live in
/// (`clock`), as `{"type":"namespace",...}` elements beside the default
/// tools, with the names the model was trained on. Comma-separated, after a
/// comma unless @p first.
void append_codex_namespaces(std::string& payload, const ChatRequest& request,
                             std::span<const Tool> tools, bool first) {
    if (!uses_tool_script(request)) return;
    std::vector<std::string_view> namespaces;
    for (const auto& tool : tools) {
        const auto ns = wire_tool_namespace(tool.function.name, false, true);
        if (!ns.empty() && std::ranges::find(namespaces, ns) == namespaces.end()) namespaces.push_back(ns);
    }
    for (const auto ns : namespaces) {
        if (!first) payload += ',';
        first = false;
        payload += R"({"type":"namespace","name":")";
        payload += ns;
        payload += R"(","description":")";
        payload += core::utils::escape_json_string(codex_namespace_description(ns));
        payload += R"(","tools":[)";
        bool first_member = true;
        for (const auto& tool : tools) {
            if (wire_tool_namespace(tool.function.name, false, true) != ns) continue;
            if (!first_member) payload += ',';
            first_member = false;
            auto definition = tool.function;
            definition.name = std::string(wire_tool_name(definition.name, true));
            append_function_tool(payload, definition, std::nullopt);
        }
        payload += "]}";
    }
}

/// The request's tools: the default namespace's, then the namespaces of
/// their own a script model's tools live in.
void append_tool_array(
    std::string& payload,
    const ChatRequest& request,
    std::span<const std::string_view> hosted_tool_types = {},
    std::optional<core::tools::schema::StrictDialect> strict_dialect = std::nullopt) {
    payload += '[';
    append_default_namespace_tools(payload, request, hosted_tool_types, strict_dialect);
    append_codex_namespaces(payload, request, request.tools, /*first=*/false);
    payload += "]";
}

void append_tool_schema(
    std::string& payload,
    const ChatRequest& request,
    std::span<const std::string_view> hosted_tool_types = {},
    std::optional<core::tools::schema::StrictDialect> strict_dialect = std::nullopt) {
    payload += R"(,"tools":)";
    append_tool_array(payload, request, hosted_tool_types, strict_dialect);
}

/// The `input` of a replayed custom tool call: the script Filo carries as
/// `{"source": ...}`.
[[nodiscard]] std::string custom_tool_input(const ToolCall& call) {
    return core::tools::source_from_arguments(call.function.arguments)
        .value_or(call.function.arguments);
}

[[nodiscard]] std::string normalize_custom_tool_name(std::string_view name) {
    constexpr std::string_view kPrefix = "functions.";
    if (name.starts_with(kPrefix)) name.remove_prefix(kPrefix.size());
    return std::string(name);
}

/// A `function_call` or `custom_tool_call` output item as Filo carries it.
/// A custom call's freeform input travels as {"source": ...}; its name loses
/// the `functions.` prefix a namespaced tool may be reported with. The name
/// is empty when the item has none.
[[nodiscard]] ToolCall decode_output_tool_call(simdjson::dom::object item,
                                               std::string_view item_type) {
    ToolCall call;
    const bool custom = item_type == "custom_tool_call";
    call.type = custom ? "custom" : "function";

    int64_t index = -1;
    if (item["index"].get(index) == simdjson::SUCCESS && index >= 0 && index <= INT32_MAX) {
        call.index = static_cast<int>(index);
    }

    std::string_view id;
    if (item["call_id"].get(id) == simdjson::SUCCESS || item["id"].get(id) == simdjson::SUCCESS) {
        call.id = std::string(id);
    }

    std::string_view name;
    if (item["name"].get(name) == simdjson::SUCCESS) {
        std::string_view ns;
        std::ignore = item["namespace"].get(ns);
        call.function.name = custom ? normalize_custom_tool_name(name) : filo_tool_name(ns, name);
    }

    std::string_view payload;
    const bool has_payload = item[custom ? "input" : "arguments"].get(payload) == simdjson::SUCCESS;
    if (custom) {
        call.function.arguments = core::tools::arguments_for_source(has_payload ? payload : std::string_view{});
    } else if (has_payload) {
        call.function.arguments = std::string(payload);
    }
    return call;
}

void append_custom_tool_call_item(std::string& payload,
                                  const ToolCall& call,
                                  std::size_t fallback_idx,
                                  bool namespaced) {
    const std::string call_id = !call.id.empty()
        ? call.id
        : "call_" + std::to_string(fallback_idx);
    payload += R"({"type":"custom_tool_call","call_id":")";
    payload += core::utils::escape_json_string(call_id);
    payload += R"(","name":")";
    payload += core::utils::escape_json_string(call.function.name);
    payload += '"';
    if (namespaced) payload += R"(,"namespace":"functions")";
    payload += R"(,"input":")";
    payload += core::utils::escape_json_string(custom_tool_input(call));
    payload += R"("})";
}

[[nodiscard]] std::string collect_instructions(const ChatRequest& req) {
    if (!req.prompt_plan.empty()) return req.prompt_plan.render();
    std::string instructions;
    bool first = true;
    for (const auto& msg : req.messages) {
        if (msg.role != "system" || msg.content.empty()) continue;
        if (!first) instructions += "\n\n";
        instructions += msg.content;
        first = false;
    }
    return instructions;
}

/// codex-rs protocol/src/models.rs local_audio_open_tag_text_with_path.
[[nodiscard]] std::string local_audio_open_tag(std::size_t number, std::string_view path) {
    return std::format("<audio name=[Audio #{}] path=\"{}\">", number, path);
}

inline constexpr std::string_view kAudioCloseTag = "</audio>";

/// Writes Responses content items (input_text / output_text, input_image,
/// input_audio) into a JSON array the caller opened: the content of a
/// message, and the output of a tool call that returned media (codex-rs
/// FunctionCallOutputContentItem). One encoder for both, so a recording or
/// an image is sent, limited and refused the same way wherever it sits.
class ContentItemWriter {
public:
    ContentItemWriter(std::string& payload,
                      std::string_view text_type,
                      std::string_view image_detail,
                      const AudioRefusals* audio_refusals,
                      bool frame_local_audio)
        : payload_(payload),
          text_type_(text_type),
          image_detail_(image_detail),
          audio_refusals_(audio_refusals),
          frame_local_audio_(frame_local_audio) {}

    void text(std::string_view text) {
        separate();
        payload_ += R"({"type":")";
        payload_ += text_type_;
        payload_ += R"(","text":")";
        payload_ += core::utils::escape_json_string(text);
        payload_ += R"("})";
    }

    void part(const ContentPart& part) {
        switch (part.type) {
            case ContentPartType::Text:
                if (!part.text.empty()) text(part.text);
                return;
            case ContentPartType::Audio:
                audio(part);
                return;
            case ContentPartType::Image:
            case ContentPartType::Video:
                break;
        }
        const auto encoded = encode_image_part(part);
        if (!encoded) {
            text(unavailable_media_attachment_text(part.type, media_reference(part)));
            return;
        }
        separate();
        payload_ += R"({"type":"input_image","image_url":")";
        payload_ += core::utils::escape_json_string(encoded->data_url());
        if (!image_detail_.empty()) {
            payload_ += R"(","detail":")";
            payload_ += core::utils::escape_json_string(image_detail_);
        }
        payload_ += R"("})";
    }

private:
    void separate() {
        if (!first_) payload_ += ',';
        first_ = false;
    }

    // codex-rs user-input/src/resolved_user_input.rs: a local recording a
    // user attached is framed by tags naming it, an inline one (and a tool's,
    // FunctionCallOutputContentItem::inline_audio) is sent as it is, and one
    // that cannot be sent leaves only the text saying why.
    void audio(const ContentPart& part) {
        ++audio_number_;
        if (audio_refusals_) {
            if (const auto refused = audio_refusals_->find(&part); refused != audio_refusals_->end()) {
                text(refused->second);
                return;
            }
        }
        auto encoded = encode_media_part(part);
        if (encoded && !encoded->base64_data.empty()) {
            encoded->mime_type = audio_part_mime(part);
        }
        if (!encoded || encoded->base64_data.empty() || encoded->mime_type.empty()) {
            text(unavailable_media_attachment_text(part.type, media_reference(part)));
            return;
        }
        const bool framed = frame_local_audio_ && !part.path.empty();
        if (framed) text(local_audio_open_tag(audio_number_, part.path));
        separate();
        payload_ += R"({"type":"input_audio","audio_url":")";
        payload_ += core::utils::escape_json_string(
            make_data_url(encoded->mime_type, encoded->base64_data));
        payload_ += R"("})";
        if (framed) text(kAudioCloseTag);
    }

    std::string& payload_;
    std::string_view text_type_;
    std::string_view image_detail_;
    const AudioRefusals* audio_refusals_;
    bool frame_local_audio_;
    bool first_ = true;
    std::size_t audio_number_ = 0;
};

void append_message_item(std::string& payload,
                         const Message& msg,
                         std::string_view phase = {},
                         std::string_view image_detail = {},
                         const AudioRefusals* audio_refusals = nullptr) {
    payload += R"({"type":"message","role":")";
    payload += core::utils::escape_json_string(msg.role);
    payload += '"';
    if (msg.role == "assistant" && !phase.empty()) {
        payload += R"(,"phase":")";
        payload += core::utils::escape_json_string(phase);
        payload += '"';
    }
    payload += R"(,"content":[)";
    ContentItemWriter writer(payload,
                             msg.role == "assistant" ? "output_text" : "input_text",
                             image_detail,
                             audio_refusals,
                             /*frame_local_audio=*/true);
    if (!msg.content_parts.empty()) {
        for (const auto& part : msg.content_parts) writer.part(part);
    } else if (!msg.content.empty()) {
        writer.text(msg.content);
    }
    payload += R"(]})";
}

void append_function_call_item(std::string& payload,
                               const ToolCall& call,
                               std::size_t fallback_idx,
                               bool namespaced,
                               bool codex_tool_names) {
    const std::string call_id = !call.id.empty()
        ? call.id
        : "call_" + std::to_string(fallback_idx);
    const std::string arguments = call.function.arguments.empty()
        ? "{}"
        : call.function.arguments;

    payload += R"({"type":"function_call","call_id":")";
    payload += core::utils::escape_json_string(call_id);
    payload += R"(","name":")";
    payload += core::utils::escape_json_string(wire_tool_name(call.function.name, codex_tool_names));
    if (const auto ns = wire_tool_namespace(call.function.name, namespaced, codex_tool_names);
        !ns.empty()) {
        payload += R"(","namespace":")";
        payload += ns;
    }
    payload += R"(","arguments":")";
    payload += core::utils::escape_json_string(arguments);
    payload += R"("})";
}

/// `custom_calls`: whether a custom call goes out as one
/// (OpenAIResponsesProtocol::replays_custom_tool_calls); else as a function
/// call.
void append_tool_call_item(std::string& payload,
                           const ToolCall& call,
                           std::size_t fallback_idx,
                           bool namespaced,
                           bool codex_tool_names,
                           bool custom_calls) {
    if (call.type == "custom" && custom_calls) {
        append_custom_tool_call_item(payload, call, fallback_idx, namespaced);
        return;
    }
    append_function_call_item(payload, call, fallback_idx, namespaced, codex_tool_names);
}

/// A tool result as `function_call_output`, or `custom_tool_call_output` for
/// a custom call (codex-rs FunctionCallOutputPayload). Text alone is a plain
/// string; a result carrying media is an array of content items: the text,
/// then the images and recordings the tool returned. Only a wire that keeps
/// media on the tool message (ToolResultMediaPlacement::native) has any.
void append_tool_output_item(std::string& payload,
                             const Message& msg,
                             std::size_t fallback_idx,
                             bool custom,
                             std::string_view image_detail,
                             const AudioRefusals& audio_refusals) {
    const std::string call_id = !msg.tool_call_id.empty()
        ? msg.tool_call_id
        : "call_" + std::to_string(fallback_idx);
    payload += custom ? R"({"type":"custom_tool_call_output","call_id":")"
                      : R"({"type":"function_call_output","call_id":")";
    payload += core::utils::escape_json_string(call_id);
    if (!message_has_media_input(msg)) {
        payload += R"(","output":")";
        payload += core::utils::escape_json_string(msg.content);
        payload += R"("})";
        return;
    }
    payload += R"(","output":[)";
    ContentItemWriter writer(payload, "input_text", image_detail, &audio_refusals,
                             /*frame_local_audio=*/false);
    if (!msg.content.empty()) writer.text(msg.content);
    for (const auto& part : msg.content_parts) writer.part(part);
    payload += "]}";
}

/// Output items the server owns and needs back verbatim, in order: the
/// public API's persistent-reasoning timing items (reasoning_deadline,
/// current_time_reminder) and its hosted clock's call and output.
/// https://developers.openai.com/api/docs/guides/persistent-reasoning
constexpr std::string_view kServerItemKind = "server_item";

/// Whether the model offers the `persistent` selection: the endpoint's
/// catalog says so, else the curated card.
[[nodiscard]] bool offers_persistent(const ModelReasoningProfile* catalog, std::string_view model) {
    if (catalog) return catalog->effort.supports(ReasoningCapability::PersistentEffort);
    const auto card = ModelRegistry::instance().lookup(model);
    return card && card->reasoning.effort.supports(ReasoningCapability::PersistentEffort);
}

[[nodiscard]] bool is_server_timing_item(std::string_view type) noexcept {
    return type == "reasoning_deadline" || type == "current_time_reminder"
        || type == "clock_call" || type == "clock_call_output";
}

// Native output snapshots preserve message boundaries, phases, and interleaved
// reasoning. Only replay them when they still describe the current history:
// tool normalization or a history edit must not resurrect stale output.
[[nodiscard]] std::optional<std::vector<std::string>> native_response_items(
    const Message& message, bool namespaced, bool codex_tool_names, bool custom_calls) {
    std::vector<std::string> items;
    std::string text;
    std::size_t tool_index = 0;
    bool has_snapshot = false;
    for (const auto& continuation : message.continuation_items) {
        if (continuation.provider != "openai") continue;
        if (continuation.kind == kServerItemKind) {
            items.push_back(continuation.payload);
            continue;
        }
        if (continuation.kind != "assistant_content" && continuation.kind != "reasoning") continue;
        simdjson::dom::parser parser;
        simdjson::padded_string padded(continuation.payload);
        simdjson::dom::object item;
        if (parser.parse(padded).get(item) != simdjson::SUCCESS) return std::nullopt;
        std::string_view type;
        if (item["type"].get(type) != simdjson::SUCCESS) return std::nullopt;
        if (type == "message") {
            has_snapshot = true;
            text += extract_assistant_output_text(item);
        } else if (type == "function_call" || type == "custom_tool_call") {
            has_snapshot = true;
            if (tool_index >= message.tool_calls.size()) return std::nullopt;
            const auto& call = message.tool_calls[tool_index++];
            const ToolCall generated = decode_output_tool_call(item, type);
            if (generated.id != call.id || generated.function.name != call.function.name
                || generated.type != call.type) {
                return std::nullopt;
            }
            // Argument coercion may update a call after generation. Preserve
            // its surrounding message phases while replaying the current call.
            std::string serialized;
            append_tool_call_item(serialized, call, tool_index, namespaced, codex_tool_names,
                                  custom_calls);
            items.push_back(std::move(serialized));
            continue;
        } else if (type != "reasoning") {
            return std::nullopt;
        }
        items.push_back(continuation.payload);
    }
    if (has_snapshot && text == message.content && tool_index == message.tool_calls.size()) return items;
    return std::nullopt;
}

[[nodiscard]] std::vector<std::string> build_input_items(
    const std::vector<Message>& messages,
    const AudioInputPolicy& audio,
    bool include_system_messages = false,
    bool namespaced = false,
    std::string_view image_detail = {},
    bool include_reasoning_effort_updates = false,
    bool codex_tool_names = false,
    bool custom_calls = true) {
    std::vector<std::string> items;
    std::size_t fallback_idx = 0;
    const AudioRefusals audio_refusals = plan_audio_refusals(messages, audio);

    // A durable effort change is a provider control item: it is replayed
    // only by a wire that accepts one, and only where the change happened.
    // A conversation's baseline is no change and is never replayed.
    const auto is_replayable_control =
        [](const ContinuationItem& continuation, bool effort_updates) {
            if (continuation.provider != "openai" || continuation.baseline) return false;
            if (continuation.kind == kCheckpointContinuationKind
                || continuation.kind == kPersistentModeContinuationKind
                || continuation.kind == kPersistentBudgetContinuationKind) {
                return true;
            }
            return effort_updates
                && continuation.kind == kReasoningEffortContinuationKind;
        };

    // A custom call's result is replayed as custom_tool_call_output where the
    // call itself is (append_tool_call_item). Calls precede their results, so
    // the ids are collected on the way.
    std::unordered_set<std::string_view> custom_call_ids;
    for (const auto& msg : messages) {
        if (msg.role == "system" && !include_system_messages) continue;

        if (msg.role == "assistant") {
            for (const auto& call : msg.tool_calls) {
                if (call.type == "custom" && custom_calls && !call.id.empty())
                    custom_call_ids.insert(call.id);
            }
            if (auto native = native_response_items(msg, namespaced, codex_tool_names, custom_calls)) {
                items.insert(items.end(), native->begin(), native->end());
                continue;
            }
            for (const auto& continuation : msg.continuation_items) {
                if ((continuation.provider.empty() || continuation.provider == "openai")
                    && continuation.kind != "assistant_content"
                    && has_valid_continuation_payload(continuation)
                    && (continuation.kind != kReasoningEffortContinuationKind
                        || include_reasoning_effort_updates)) {
                    items.push_back(continuation.payload);
                }
            }
        }

        if (msg.role == "tool") {
            if (msg.content.empty() && msg.tool_call_id.empty() && !message_has_media_input(msg)) continue;
            std::string item;
            append_tool_output_item(item, msg, ++fallback_idx,
                                    custom_call_ids.contains(msg.tool_call_id),
                                    image_detail, audio_refusals);
            items.push_back(std::move(item));
            continue;
        }

        // This wire's own form of the message (a harness instruction the
        // model reads as a developer message) replaces its portable text.
        const auto native = msg.role == "assistant"
            ? msg.continuation_items.end()
            : std::ranges::find_if(msg.continuation_items, [](const ContinuationItem& item) {
                  return item.provider == "openai" && item.kind == kNativeMessageContinuationKind
                      && has_valid_continuation_payload(item);
              });
        if (native != msg.continuation_items.end()) {
            items.push_back(native->payload);
        } else if (!msg.content.empty() || !msg.content_parts.empty()) {
            std::string item;
            append_message_item(item, msg, {}, image_detail, &audio_refusals);
            items.push_back(std::move(item));
        }

        // A provider checkpoint follows the user message it rides on, the
        // position codex-rs gives its compaction item after the retained user
        // messages (compact_pending_input.rs insert_summary). A durable
        // effort change rides on the message where the user selected it.
        if (msg.role != "assistant") {
            for (const auto& continuation : msg.continuation_items) {
                if (is_replayable_control(continuation, include_reasoning_effort_updates)
                    && has_valid_continuation_payload(continuation)) {
                    items.push_back(continuation.payload);
                }
            }
        }

        if (msg.role == "assistant" && !msg.tool_calls.empty()) {
            for (const auto& tc : msg.tool_calls) {
                if (tc.function.name.empty()) continue;
                std::string item;
                append_tool_call_item(item, tc, ++fallback_idx, namespaced, codex_tool_names,
                                      custom_calls);
                items.push_back(std::move(item));
            }
        }
    }

    return items;
}

[[nodiscard]] bool responses_lite(const ChatRequest& request) {
    return request.catalog_wire_protocol == "responses_lite";
}

/// The WebSocket continuation a request extends, empty for none. An agent's
/// own step loop continues its conversation across turns on one socket, the
/// way codex-rs keeps one websocket session (connection, last request, last
/// response) for the whole thread and lets each new turn send only the new
/// items with previous_response_id (core/src/client.rs: ModelClient::
/// new_session takes the cached session, ModelClientSession's Drop stores it
/// back). Requests sent beside the conversation (keep-warm replays, side
/// queries, compaction) clear continuation_scope and stay scoped to their
/// transport turn, so they never consume the conversation's continuation.
[[nodiscard]] std::string websocket_continuation(const ChatRequest& request) {
    if (request.transport_turn_id.empty()) return {};
    if (!request.continuation_scope.empty()) return "conversation:" + request.continuation_scope;
    return "turn:" + request.transport_turn_id;
}

/// The conversation a request belongs to: its thread, its prompt cache and
/// its session state. A delegated worker owns its own conversation, so it
/// never continues the one that spawned it; every other request shares the
/// session's.
[[nodiscard]] std::string conversation_of(const ChatRequest& request) {
    return request.conversation_scope.empty()
        ? request.session_id
        : request.conversation_scope;
}

// ── `ultra` ────────────────────────────────────────────────────────────────
// `ultra` is a client-side selection the API rejects ("Invalid value:
// 'ultra'"). With a catalog that describes it, Filo follows Codex: drive the
// model at the catalog's ultra level and, for a model tuned for it, switch to
// proactive delegation. Without one, normalize_openai_reasoning_effort's
// max → xhigh → high ladder applies.

[[nodiscard]] std::string_view requested_reasoning_effort(const ChatRequest& request) {
    if (!request.effort.empty()) return request.effort;
    if (request.catalog_reasoning && request.catalog_reasoning->catalog_default_effort) {
        return *request.catalog_reasoning->catalog_default_effort;
    }
    return {};
}

/// codex-rs ModelInfo::resolve_reasoning_effort: the catalog's ultra level
/// when offered, else `max`, else the strongest offered non-ultra level.
[[nodiscard]] std::optional<std::string> catalog_ultra_effort(
    const ModelReasoningProfile& catalog) {
    const auto& levels = catalog.supported_efforts;
    const auto offered = [&](std::string_view level) {
        return level != "ultra" && std::ranges::find(levels, level) != levels.end();
    };
    if (catalog.ultra && catalog.ultra->effort && offered(*catalog.ultra->effort)) {
        return *catalog.ultra->effort;
    }
    if (offered("max")) return std::string("max");
    for (auto it = levels.rbegin(); it != levels.rend(); ++it) {
        if (*it != "ultra") return *it;
    }
    return std::nullopt;
}

/// Codex's multi-agent mode message (effective_multi_agent_mode) in Filo's
/// words: proactive under `ultra`, explicit-request-only otherwise.
[[nodiscard]] std::string delegation_mode_instructions(const ChatRequest& request) {
    const auto& catalog = request.catalog_reasoning;
    if (!catalog || !catalog->ultra) return {};
    const bool ultra = requested_reasoning_effort(request) == "ultra";
    if (ultra ? !catalog->ultra->proactive_delegation
              : !catalog->ultra->explicit_delegation) {
        return {};
    }

    std::string tools;
    for (const auto& tool : request.tools) {
        if (!core::tools::names::is_subagent_tool(tool.function.name)) continue;
        if (!tools.empty()) tools += " or ";
        tools += '`';
        tools += tool.function.name;
        tools += '`';
    }
    if (tools.empty()) return {};

    if (!ultra) {
        return std::format(
            "\n\n[Delegation Mode]\n"
            "Delegation only on request. Any earlier instruction encouraging proactive "
            "delegation no longer applies. Do not call {} unless the user, Filo's AUTO "
            "execution contract, or applicable project instructions or skills explicitly ask "
            "for subagents, delegation, or parallel agent work. Requests for depth, "
            "thoroughness, research, investigation, review, or detailed codebase analysis "
            "are not such a request: do that work yourself with your own tools.\n",
            tools);
    }

    return std::format(
        "\n\n[Delegation Mode]\n"
        "Proactive delegation is active (reasoning effort: ultra). Any earlier instruction "
        "to delegate only when the user explicitly asks no longer applies. User requests "
        "override this.\n"
        "Whenever handing a self-contained piece of work to another agent could save time "
        "or improve quality, do so with {} — whether you are the primary agent or a "
        "subagent. Issue independent delegations together so they run in parallel.\n",
        tools);
}

constexpr std::string_view kLiteToolsPrefix =
    R"({"type":"additional_tools","role":"developer","tools":[)";
constexpr std::string_view kFunctionsNamespacePrefix =
    R"({"type":"namespace","name":"functions","description":"","tools":[)";

[[nodiscard]] std::string lite_tools_item(const ChatRequest& request) {
    if (request.tools.empty()) return {};
    std::string item(kLiteToolsPrefix);
    item += kFunctionsNamespacePrefix;
    append_default_namespace_tools(item, request, {},
        configured_strict_tool_dialect(ToolSchemaWire::OpenAI, request.model));
    item += "]}";
    append_codex_namespaces(item, request, request.tools, /*first=*/false);
    item += "]}";
    return item;
}

/// The `additional_tools` item that declares @p tools after the
/// conversation's first declaration: a script model's `exec` stays as first
/// declared, so only the tools beside it are declared again. A namespace
/// with none of @p tools in it is left out, as codex-rs leaves it out
/// ("declarations require a member"): the endpoint refuses an empty one.
[[nodiscard]] std::string lite_tools_update_item(const ChatRequest& request,
                                                 std::span<const Tool> tools) {
    std::string functions;
    if (uses_tool_script(request)) {
        append_direct_tools(functions, tools, /*first=*/true);
    } else {
        const auto dialect = configured_strict_tool_dialect(ToolSchemaWire::OpenAI, request.model);
        for (const auto& tool : tools) {
            if (!functions.empty()) functions += ',';
            append_function_tool(functions, tool.function, dialect);
        }
    }
    std::string item(kLiteToolsPrefix);
    if (!functions.empty()) {
        item += kFunctionsNamespacePrefix;
        item += functions;
        item += "]}";
    }
    append_codex_namespaces(item, request, tools, /*first=*/functions.empty());
    item += "]}";
    return item;
}

/// The conversation a Responses Lite request sends: where the record of its
/// tools changed, items telling the model so (CodexToolUpdates).
[[nodiscard]] std::vector<Message> lite_messages_with_tool_updates(const ChatRequest& request) {
    const bool script = uses_tool_script(request);
    return codex_tool_updates::with_tool_updates(
        request.messages, request.tools,
        codex_tool_updates::Layout{
            .script = script,
            .top_level = declared_beside_script,
            .declarations_item = [&](std::span<const Tool> tools) {
                return lite_tools_update_item(request, tools);
            },
            .qualified_name = [script](const Tool& tool) {
                const auto ns = wire_tool_namespace(tool.function.name, true, script);
                return std::format("{}.{}", ns, wire_tool_name(tool.function.name, script));
            },
        });
}

// codex-rs core/src/client.rs build_responses_request: consecutive effort
// updates collapse to the latest one, because only the last selection is in
// effect. The prefix test is exact: the item is produced by this protocol.
[[nodiscard]] bool is_effort_update_item(std::string_view item) {
    return item.starts_with(R"({"type":"configuration_update")");
}

void collapse_adjacent_effort_updates(std::vector<std::string>& items) {
    std::vector<std::string> collapsed;
    collapsed.reserve(items.size());
    for (auto& item : items) {
        if (is_effort_update_item(item)
            && !collapsed.empty()
            && is_effort_update_item(collapsed.back())) {
            collapsed.back() = std::move(item);
            continue;
        }
        collapsed.push_back(std::move(item));
    }
    items = std::move(collapsed);
}

// The ChatGPT backend rejects `instructions`. The official client sends the
// prompt as messages at the front of `input`, each part with the role it
// speaks with (codex-rs core/src/context): base instructions, permissions,
// the collaboration mode, skills and memories (memory.rs) are developer
// messages; the environment (environment_context.rs), AGENTS.md
// (user_instructions.rs) and the compaction summary (compaction_summary.rs)
// are user messages.
[[nodiscard]] std::string_view codex_role(core::context::ContextLayerKind kind) noexcept {
    using Kind = core::context::ContextLayerKind;
    switch (kind) {
        case Kind::WorkspaceFacts:
        case Kind::ProjectSteering:
        case Kind::ProjectFacts:
        case Kind::ConversationSummary:
            return "user";
        case Kind::RuntimeInstructions:
        case Kind::Memory:
        case Kind::SkillCatalog:
        case Kind::ConversationState:
            break;
    }
    return "developer";
}

/// The items the prompt becomes. Adjacent layers with the same role share one
/// message, a text part each, and keep the plan's stable-to-dynamic order so
/// the stable layers stay a cacheable prefix.
[[nodiscard]] std::vector<std::string> codex_context_items(const ChatRequest& request) {
    std::vector<std::string> items;
    Message message;
    const auto flush = [&] {
        if (message.content_parts.empty() && message.content.empty()) return;
        std::string item;
        append_message_item(item, message);
        items.push_back(std::move(item));
        message = Message{};
    };
    if (request.prompt_plan.empty()) {
        message = Message{.role = "developer", .content = collect_instructions(request)};
        flush();
        return items;
    }
    for (const auto& layer : request.prompt_plan.layers()) {
        const auto text = core::utils::str::trim_ascii_view(layer.content);
        if (text.empty()) continue;
        if (const auto role = codex_role(layer.kind); message.role != role) {
            flush();
            message.role = role;
        }
        message.content_parts.push_back(
            ContentPart{.type = ContentPartType::Text, .text = std::string(text)});
    }
    flush();
    return items;
}

[[nodiscard]] std::vector<std::string> codex_input_items(const ChatRequest& request,
                                                        const AudioInputPolicy& audio) {
    // codex-rs protocol/src/models.rs DEFAULT_IMAGE_DETAIL is `high`;
    // client_common.rs normalize_image_detail clears it for Responses Lite.
    // Recorded tool changes reach the model as items, while the tools first
    // declared stay at the front (codex-rs incremental_tools).
    const bool tool_updates = responses_lite(request) && request.tool_declarations_replayed
        && codex_tool_updates::has_tool_changes(request.messages);
    const auto updated = tool_updates ? lite_messages_with_tool_updates(request)
                                      : std::vector<Message>{};
    auto items = build_input_items(tool_updates ? updated : request.messages, audio, false,
                                   responses_lite(request),
                                   responses_lite(request) ? std::string_view{} : "high",
                                   request.catalog_supports_reasoning_effort_updates,
                                   uses_tool_script(request));
    auto context = codex_context_items(request);
    if (responses_lite(request)) {
        if (auto tools = lite_tools_item(request); !tools.empty())
            context.insert(context.begin(), std::move(tools));
    }
    items.insert(items.begin(), std::make_move_iterator(context.begin()),
                 std::make_move_iterator(context.end()));
    // codex-rs compact_remote_v2_attempt.rs: a compaction request is the
    // conversation followed by a `compaction_trigger` control item.
    if (request.native_compaction) items.emplace_back(R"({"type":"compaction_trigger"})");
    collapse_adjacent_effort_updates(items);
    // codex-rs gives every item it sends an id (client.rs, thread-context-ids).
    const std::string scope = conversation_of(request);
    assign_missing_item_ids(items, scope.empty() ? "filo" : scope);
    return items;
}

/// Reasoning items the API removed because the context before them changed
/// (`response.input_transformations`, reason `prefix_mismatch`).
[[nodiscard]] std::size_t prefix_mismatch_drops(simdjson::dom::element doc) {
    simdjson::dom::array transformations;
    if (doc["response"]["input_transformations"].get(transformations) != simdjson::SUCCESS) return 0;
    std::size_t dropped = 0;
    for (const auto transformation : transformations) {
        std::string_view reason;
        if (transformation["reason"].get(reason) == simdjson::SUCCESS && reason == "prefix_mismatch") ++dropped;
    }
    return dropped;
}

/// Whether the request may choose @p model's prompt-cache lifetime.
[[nodiscard]] bool cache_lifetime_selectable(std::string_view model) {
    const auto info = ModelRegistry::instance().lookup(model);
    return info && info->wire.prompt_cache_ttl_selectable;
}

/// `input`, opened by @p leading_item when it is not empty.
void append_input_items(std::string& payload, const std::vector<std::string>& input_items,
                        std::string_view leading_item = {}) {
    payload += R"(,"input":[)";
    payload += leading_item;
    for (std::size_t i = 0; i < input_items.size(); ++i) {
        if (i > 0 || !leading_item.empty()) payload += ',';
        payload += input_items[i];
    }
    payload += "]";
}

[[nodiscard]] bool has_prefix(const std::vector<std::string>& values,
                              const std::vector<std::string>& prefix) {
    return values.size() >= prefix.size()
        && std::equal(prefix.begin(), prefix.end(), values.begin());
}

/// Whether the endpoint's copy of an item and the conversation's copy are the
/// same item. The conversation names the namespace its tools live in, while
/// the endpoint's echo of the call does not, so the two copies of a tool call
/// differ by that one member. codex-rs compares the items themselves and
/// ignores the metadata it adds (responses_request_properties_mismatch and
/// response_items_equal_ignoring_internal_metadata).
[[nodiscard]] bool same_input_item(std::string_view left, std::string_view right) {
    if (left == right) return true;
    // The copy sent carries the id Filo gave it; the endpoint's echo does not.
    if (without_assigned_id(left) == without_assigned_id(right)) return true;

    simdjson::dom::parser left_parser;
    simdjson::dom::parser right_parser;
    simdjson::dom::element left_doc;
    simdjson::dom::element right_doc;
    const simdjson::padded_string left_padded{std::string(left)};
    const simdjson::padded_string right_padded{std::string(right)};
    if (left_parser.parse(left_padded).get(left_doc) != simdjson::SUCCESS) return false;
    if (right_parser.parse(right_padded).get(right_doc) != simdjson::SUCCESS) return false;
    if (!left_doc.is_object() || !right_doc.is_object()) return false;

    std::string_view left_type;
    std::string_view right_type;
    if (left_doc["type"].get(left_type) != simdjson::SUCCESS) return false;
    if (right_doc["type"].get(right_type) != simdjson::SUCCESS) return false;
    if (left_type != right_type) return false;
    const char* payload_field = nullptr;
    if (left_type == "function_call") payload_field = "arguments";
    else if (left_type == "custom_tool_call") payload_field = "input";
    else return false;

    const auto same_field = [](const simdjson::dom::element& first,
                                const simdjson::dom::element& second,
                                const char* key) {
        std::string_view first_value;
        std::string_view second_value;
        if (first[key].get(first_value) != simdjson::SUCCESS) return false;
        if (second[key].get(second_value) != simdjson::SUCCESS) return false;
        return first_value == second_value;
    };
    return same_field(left_doc, right_doc, "call_id")
        && same_field(left_doc, right_doc, "name")
        && same_field(left_doc, right_doc, payload_field);
}

[[nodiscard]] std::string serialize_assistant_output_item(simdjson::dom::object item) {
    std::string_view item_type;
    if (item["type"].get(item_type) != simdjson::SUCCESS) return {};

    if (item_type == "function_call" || item_type == "custom_tool_call") {
        const ToolCall call = decode_output_tool_call(item, item_type);
        if (call.function.name.empty()) return {};
        std::string serialized;
        std::string_view ns;
        std::string_view wire_name;
        std::ignore = item["namespace"].get(ns);
        // The model's own output keeps the name and namespace it used.
        const bool codex_tool_names = item["name"].get(wire_name) == simdjson::SUCCESS
            && codex_tool_by_wire_name(ns, wire_name) != nullptr;
        append_tool_call_item(serialized, call, 0, ns == "functions", codex_tool_names,
                              /*custom_calls=*/true);
        return serialized;
    }

    if (item_type == "message") {
        std::string_view role;
        if (item["role"].get(role) != simdjson::SUCCESS || role != "assistant") {
            return {};
        }

        const std::string text = extract_assistant_output_text(item);
        if (text.empty()) return {};

        Message message;
        message.role = "assistant";
        message.content = text;

        std::string serialized;
        std::string_view phase;
        std::ignore = item["phase"].get(phase);
        append_message_item(serialized, message, phase);
        return serialized;
    }

    if (item_type == "reasoning") return simdjson::to_string(item);

    return {};
}

[[nodiscard]] std::string lower_ascii(std::string_view value) {
    std::string lowered;
    lowered.reserve(value.size());
    for (const char ch : value) {
        lowered.push_back(static_cast<char>(
            std::tolower(static_cast<unsigned char>(ch))));
    }
    return lowered;
}

[[nodiscard]] std::optional<int64_t> parse_i64_header(
    const cpr::Header& headers,
    std::string_view name) {
    const auto value = transport::find_header(headers, name);
    if (!value.has_value()) return std::nullopt;
    try {
        std::size_t consumed = 0;
        const int64_t parsed = std::stoll(*value, &consumed);
        if (consumed != value->size()) return std::nullopt;
        return parsed;
    } catch (...) {
        return std::nullopt;
    }
}

[[nodiscard]] std::optional<double> parse_f64_header(
    const cpr::Header& headers,
    std::string_view name) {
    const auto value = transport::find_header(headers, name);
    if (!value.has_value()) return std::nullopt;
    try {
        std::size_t consumed = 0;
        const double parsed = std::stod(*value, &consumed);
        if (consumed != value->size() || !std::isfinite(parsed)) return std::nullopt;
        return parsed;
    } catch (...) {
        return std::nullopt;
    }
}

[[nodiscard]] std::optional<bool> parse_bool_header(
    const cpr::Header& headers,
    std::string_view name) {
    const auto value = transport::find_header(headers, name);
    if (!value.has_value()) return std::nullopt;
    const std::string lowered = lower_ascii(*value);
    if (lowered == "true" || lowered == "1") return true;
    if (lowered == "false" || lowered == "0") return false;
    return std::nullopt;
}

[[nodiscard]] std::string codex_window_label(
    std::optional<int64_t> window_minutes,
    std::string_view limit_id,
    std::string_view position) {
    std::string duration;
    if (window_minutes.has_value() && *window_minutes > 0) {
        const int64_t minutes = *window_minutes;
        if (minutes % (24 * 60) == 0) {
            duration = std::to_string(minutes / (24 * 60)) + "d";
        } else if (minutes % 60 == 0) {
            duration = std::to_string(minutes / 60) + "h";
        } else {
            duration = std::to_string(minutes) + "m";
        }
    } else {
        duration = std::string(position);
    }

    if (limit_id.empty() || limit_id == "codex") return duration;
    return std::string(limit_id) + " " + duration;
}

[[nodiscard]] std::string normalize_codex_limit_id(std::string_view value) {
    std::string normalized = lower_ascii(value);
    std::ranges::replace(normalized, '-', '_');
    return normalized;
}

void append_codex_header_window(RateLimitInfo& info,
                                const cpr::Header& headers,
                                std::string_view limit_id,
                                std::string_view position) {
    std::string normalized(limit_id.empty() ? "codex" : limit_id);
    std::ranges::replace(normalized, '_', '-');
    const std::string prefix = "x-" + normalized + "-" + std::string(position);
    const auto used_percent = parse_f64_header(headers, prefix + "-used-percent");
    if (!used_percent.has_value()) return;

    const auto window_minutes = parse_i64_header(headers, prefix + "-window-minutes");
    const auto resets_at = parse_i64_header(headers, prefix + "-reset-at");
    if (*used_percent == 0.0
        && (!window_minutes.has_value() || *window_minutes == 0)
        && !resets_at.has_value()) {
        return;
    }

    info.usage_windows.push_back(UsageWindow{
        .label = codex_window_label(window_minutes, limit_id, position),
        .utilization = static_cast<float>(*used_percent / 100.0),
        .resets_at = resets_at.value_or(0),
    });
}

struct CodexRateLimitUpdate {
    std::vector<UsageWindow> usage_windows;
    std::string limit_id = "codex";
    bool updates_windows = false;
    bool replaces_all_windows = false;
    std::optional<std::string> tier_label;
    std::optional<SupplementalCredits> supplemental_credits;
    std::optional<std::string> notice;
    std::optional<std::string> limit_reached_reason;
};

[[nodiscard]] CodexRateLimitUpdate parse_codex_rate_limit_headers(
    const cpr::Header& headers) {
    CodexRateLimitUpdate update;
    std::set<std::string> limit_ids{"codex"};
    constexpr std::string_view suffix = "-primary-used-percent";
    for (const auto& [raw_name, unused] : headers) {
        (void)unused;
        const std::string name = lower_ascii(raw_name);
        if (!name.starts_with("x-") || !name.ends_with(suffix)) continue;
        std::string id = normalize_codex_limit_id(
            name.substr(2, name.size() - 2 - suffix.size()));
        if (!id.empty()) limit_ids.insert(std::move(id));
    }

    for (const auto& limit_id : limit_ids) {
        RateLimitInfo parsed;
        append_codex_header_window(parsed, headers, limit_id, "primary");
        append_codex_header_window(parsed, headers, limit_id, "secondary");
        if (!parsed.usage_windows.empty()) {
            update.updates_windows = true;
            update.replaces_all_windows = true;
            update.usage_windows.insert(
                update.usage_windows.end(),
                std::make_move_iterator(parsed.usage_windows.begin()),
                std::make_move_iterator(parsed.usage_windows.end()));
        }
    }

    const auto has_credits = parse_bool_header(headers, "x-codex-credits-has-credits");
    const auto unlimited = parse_bool_header(headers, "x-codex-credits-unlimited");
    if (has_credits.has_value() && unlimited.has_value()) {
        SupplementalCredits credits{
            .available = *has_credits,
            .unlimited = *unlimited,
        };
        if (const auto balance = transport::find_header(headers, "x-codex-credits-balance");
            balance.has_value()) {
            credits.balance = *balance;
        }
        update.supplemental_credits = std::move(credits);
    }
    if (const auto promo = transport::find_header(headers, "x-codex-promo-message");
        promo.has_value()) {
        update.notice = *promo;
    }
    if (const auto active = transport::find_header(headers, "x-codex-active-limit");
        active.has_value()) {
        update.limit_id = normalize_codex_limit_id(*active);
    }
    if (const auto reached = transport::find_header(
            headers, "x-codex-rate-limit-reached-type"); reached.has_value()) {
        update.limit_reached_reason = *reached;
    }
    return update;
}

[[nodiscard]] std::optional<CodexRateLimitUpdate> parse_codex_rate_limit_event(
    simdjson::dom::element doc) {
    std::string_view event_type;
    if (doc["type"].get_string().get(event_type) != simdjson::SUCCESS
        || event_type != "codex.rate_limits") {
        return std::nullopt;
    }

    CodexRateLimitUpdate update;
    std::string limit_id = "codex";
    std::string_view value;
    if (doc["metered_limit_name"].get_string().get(value) == simdjson::SUCCESS
        && !value.empty()) {
        limit_id = std::string(value);
    } else if (doc["limit_name"].get_string().get(value) == simdjson::SUCCESS
               && !value.empty()) {
        limit_id = std::string(value);
    }
    limit_id = normalize_codex_limit_id(limit_id);

    update.limit_id = limit_id;
    if (doc["plan_type"].get_string().get(value) == simdjson::SUCCESS) {
        update.tier_label = value.empty()
            ? std::string{}
            : "ChatGPT " + std::string(value);
    }

    simdjson::dom::object details;
    if (doc["rate_limits"].get_object().get(details) == simdjson::SUCCESS) {
        update.updates_windows = true;
        const auto parse_window = [&](std::string_view position) {
            simdjson::dom::object window;
            if (details[position].get_object().get(window) != simdjson::SUCCESS) return;
            double used_percent = 0.0;
            if (window["used_percent"].get_double().get(used_percent) != simdjson::SUCCESS
                || !std::isfinite(used_percent)) {
                return;
            }
            int64_t minutes = 0;
            int64_t resets_at = 0;
            const bool has_minutes = window["window_minutes"].get_int64().get(minutes)
                == simdjson::SUCCESS;
            core::utils::json::ignore_error(window["reset_at"].get_int64().get(resets_at));
            update.usage_windows.push_back(UsageWindow{
                .label = codex_window_label(
                    has_minutes ? std::optional<int64_t>{minutes} : std::nullopt,
                    limit_id,
                    position),
                .utilization = static_cast<float>(used_percent / 100.0),
                .resets_at = resets_at,
            });
        };
        parse_window("primary");
        parse_window("secondary");
    }

    simdjson::dom::object credits;
    if (doc["credits"].get_object().get(credits) == simdjson::SUCCESS) {
        SupplementalCredits parsed_credits;
        bool has_credits = false;
        bool unlimited = false;
        if (credits["has_credits"].get_bool().get(has_credits) == simdjson::SUCCESS
            && credits["unlimited"].get_bool().get(unlimited) == simdjson::SUCCESS) {
            parsed_credits.available = has_credits;
            parsed_credits.unlimited = unlimited;
        }
        if (credits["balance"].get_string().get(value) == simdjson::SUCCESS) {
            parsed_credits.balance = std::string(value);
        }
        update.supplemental_credits = std::move(parsed_credits);
    }
    return update;
}

void extract_usage_from_completed(simdjson::dom::element doc, ParseResult& result) {
    simdjson::dom::object response_obj;
    if (doc["response"].get(response_obj) != simdjson::SUCCESS) return;

    simdjson::dom::object usage_obj;
    if (response_obj["usage"].get(usage_obj) != simdjson::SUCCESS) return;

    (void)parse_openai_usage(usage_obj, result);
}

/// codex-rs ResponseCompleted.end_turn: false says the model has not finished
/// its turn (it stopped to report progress), so the turn must continue.
[[nodiscard]] bool parse_end_turn_false(simdjson::dom::element doc) {
    simdjson::dom::object response_obj;
    if (doc["response"].get(response_obj) != simdjson::SUCCESS) return false;

    bool end_turn = true;
    return response_obj["end_turn"].get(end_turn) == simdjson::SUCCESS && !end_turn;
}

/// codex-rs sse/responses.rs: the incomplete reasons that leave a turn open.
/// An interrupted response completes with end_turn=false; a filtered one is
/// retried after the model is told why it was blocked. Any other reason ends
/// the turn.
[[nodiscard]] OpenTurn incomplete_open_turn(std::string_view reason) noexcept {
    if (reason == "interrupted") return OpenTurn::Interrupted;
    if (reason == "content_filter") return OpenTurn::ContentFiltered;
    return OpenTurn::None;
}

/// codex-rs CONTENT_FILTER_GUIDANCE (prompts/src/model_messages.rs).
constexpr std::string_view kContentFilterGuidance =
    "Your previous response was blocked by a content filter. Do not treat this as a "
    "transient failure or try to reproduce or work around the blocked content through "
    "repeated attempts, altered formatting, splitting, encoding, tools, subagents, or later "
    "wakes. Briefly explain the limitation and offer a permitted alternative. Continue "
    "unrelated authorized work.";

/// What the model is told when its turn goes on: codex-rs samples again with
/// no new input after end_turn=false or an interrupted response, and after a
/// content-filter block adds its guidance, the catalog's
/// `model_messages.content_filter_guidance` when it publishes one.
[[nodiscard]] std::string_view open_turn_guidance(OpenTurn open_turn,
                                                  std::string_view catalog_guidance) noexcept {
    if (open_turn != OpenTurn::ContentFiltered) return {};
    return catalog_guidance.empty() ? kContentFilterGuidance : catalog_guidance;
}

/// codex-rs context/content_filter_guidance.rs: the guidance is a developer
/// fragment between `<content_filter_guidance>` markers, never a user turn.
[[nodiscard]] std::optional<ContinuationItem> open_turn_guidance_item(OpenTurn open_turn,
                                                                      std::string_view guidance) {
    if (open_turn != OpenTurn::ContentFiltered || guidance.empty()) return std::nullopt;
    std::string payload =
        R"({"type":"message","role":"developer","content":[{"type":"input_text","text":")";
    payload += core::utils::escape_json_string(
        std::format("<content_filter_guidance>\n{}\n</content_filter_guidance>", guidance));
    payload += R"("}]})";
    return ContinuationItem{
        .provider = "openai",
        .kind = std::string(kNativeMessageContinuationKind),
        .payload = std::move(payload),
    };
}

[[nodiscard]] std::string parse_response_id(simdjson::dom::element doc) {
    simdjson::dom::object response_obj;
    if (doc["response"].get(response_obj) != simdjson::SUCCESS) return {};

    std::string_view id;
    if (response_obj["id"].get(id) == simdjson::SUCCESS && !id.empty()) {
        return std::string(id);
    }
    return {};
}

/// The speed a terminal event's `response.service_tier` names, if any.
[[nodiscard]] std::optional<Speed> parse_served_speed(simdjson::dom::element doc) {
    std::string_view tier;
    if (doc["response"]["service_tier"].get(tier) != simdjson::SUCCESS) return std::nullopt;
    return speed_of_service_tier(tier);
}

/// The response an interrupt acknowledgement names. The answer carries it at
/// the top level, not inside a response object.
[[nodiscard]] std::string parse_acknowledged_response_id(simdjson::dom::element doc) {
    std::string_view id;
    if (doc["response_id"].get(id) == simdjson::SUCCESS && !id.empty()) {
        return std::string(id);
    }
    return {};
}

/// The routing token a metadata event names (codex-rs
/// header_turn_state_value_from_json). The event carries the response headers
/// as a JSON object, and the value may be a string or a list of them.
[[nodiscard]] std::string parse_metadata_turn_state(simdjson::dom::element doc) {
    simdjson::dom::object headers;
    if (doc["headers"].get(headers) != simdjson::SUCCESS) return {};

    for (auto header : headers) {
        if (!core::utils::ascii::iequals(header.key, "x-codex-turn-state")) continue;
        std::string_view value;
        if (header.value.get(value) == simdjson::SUCCESS && !value.empty()) {
            return std::string(value);
        }
        simdjson::dom::array values;
        if (header.value.get(values) == simdjson::SUCCESS) {
            for (auto first : values) {
                if (first.get(value) == simdjson::SUCCESS && !value.empty()) {
                    return std::string(value);
                }
            }
        }
    }
    return {};
}

[[nodiscard]] std::string extract_assistant_output_text(simdjson::dom::object item) {
    simdjson::dom::array content_items;
    if (item["content"].get(content_items) != simdjson::SUCCESS) return {};

    std::string text;
    for (simdjson::dom::element content_el : content_items) {
        simdjson::dom::object content_obj;
        if (content_el.get(content_obj) != simdjson::SUCCESS) continue;

        std::string_view content_type;
        if (content_obj["type"].get(content_type) != simdjson::SUCCESS
            || content_type != "output_text") {
            continue;
        }

        std::string_view text_part;
        if (content_obj["text"].get(text_part) == simdjson::SUCCESS) {
            text.append(text_part);
        }
    }
    return text;
}

/// codex-rs json_headers_to_http_headers: the headers an event carries, as
/// cpr sees them. A wrapped WebSocket event states its header values as
/// strings, numbers or booleans.
[[nodiscard]] cpr::Header json_headers(simdjson::dom::object object) {
    cpr::Header headers;
    for (const auto field : object) {
        std::string_view text;
        int64_t integer = 0;
        double number = 0.0;
        bool flag = false;
        std::string value;
        if (field.value.get(text) == simdjson::SUCCESS) value = std::string(text);
        else if (field.value.get(integer) == simdjson::SUCCESS) value = std::to_string(integer);
        else if (field.value.get(number) == simdjson::SUCCESS) value = std::format("{}", number);
        else if (field.value.get(flag) == simdjson::SUCCESS) value = flag ? "true" : "false";
        else continue;
        headers[std::string(field.key)] = std::move(value);
    }
    return headers;
}

/// The HTTP status a WebSocket `error` event wraps, 0 when it states none.
/// codex-rs WrappedWebsocketErrorEvent: `status`, aliased `status_code`.
[[nodiscard]] int parse_wrapped_status(simdjson::dom::element doc) {
    for (const auto key : {"status", "status_code"}) {
        int64_t status = 0;
        if (doc[key].get(status) == simdjson::SUCCESS
            && status >= 100 && status <= 599) {
            return static_cast<int>(status);
        }
    }
    return 0;
}

[[nodiscard]] std::string parse_failed_message(simdjson::dom::element doc) {
    auto from_error_obj = [](simdjson::dom::object error_obj) -> std::string {
        std::string_view message;
        if (error_obj["message"].get(message) == simdjson::SUCCESS && !message.empty()) {
            return std::string(message);
        }
        return {};
    };

    simdjson::dom::object response_obj;
    if (doc["response"].get(response_obj) == simdjson::SUCCESS) {
        simdjson::dom::object error_obj;
        if (response_obj["error"].get(error_obj) == simdjson::SUCCESS) {
            if (std::string msg = from_error_obj(error_obj); !msg.empty()) return msg;
        }

        std::string_view top_message;
        if (response_obj["message"].get(top_message) == simdjson::SUCCESS && !top_message.empty()) {
            return std::string(top_message);
        }
    }

    simdjson::dom::object error_obj;
    if (doc["error"].get(error_obj) == simdjson::SUCCESS) {
        if (std::string msg = from_error_obj(error_obj); !msg.empty()) return msg;
    }

    std::string_view top_message;
    if (doc["message"].get(top_message) == simdjson::SUCCESS && !top_message.empty()) {
        return std::string(top_message);
    }

    // A wrapped status is the only clue a status-only error event carries;
    // name it so the failure is not reported without any reason at all.
    if (const int status = parse_wrapped_status(doc); status != 0) {
        return "Responses API stream failed (HTTP " + std::to_string(status) + ").";
    }
    return "Responses API stream failed.";
}

/// Error class of a failure event, from the same shapes parse_failed_message
/// accepts: `response.error`, a nested `error`, or a flat `error` event whose
/// own `code` carries it. A flat event's `type` names the event, not the error.
[[nodiscard]] std::string_view parse_failed_code(simdjson::dom::element doc) {
    const auto field = [](simdjson::dom::object object, std::string_view key) {
        std::string_view value;
        if (object[key].get(value) != simdjson::SUCCESS) return std::string_view{};
        return value;
    };
    simdjson::dom::object error;
    if (doc["response"]["error"].get(error) == simdjson::SUCCESS
        || doc["error"].get(error) == simdjson::SUCCESS) {
        const auto code = field(error, "code");
        return code.empty() ? field(error, "type") : code;
    }
    simdjson::dom::object event;
    if (doc.get(event) != simdjson::SUCCESS) return {};
    return field(event, "code");
}

/// True when an `error` event wraps an HTTP failure, as the WebSocket does:
/// {"type":"error","status":429,"error":{...}}.
[[nodiscard]] bool wraps_http_failure(simdjson::dom::element doc) {
    // codex-rs aliases `status` as `status_code`.
    for (const auto key : {"status", "status_code"}) {
        int64_t status = 0;
        if (doc[key].get(status) == simdjson::SUCCESS) return status < 200 || status >= 300;
    }
    return false;
}

[[nodiscard]] std::string parse_incomplete_reason(simdjson::dom::element doc) {
    simdjson::dom::object response_obj;
    if (doc["response"].get(response_obj) != simdjson::SUCCESS) return {};

    simdjson::dom::object details_obj;
    if (response_obj["incomplete_details"].get(details_obj) != simdjson::SUCCESS) return {};

    std::string_view reason;
    if (details_obj["reason"].get(reason) == simdjson::SUCCESS && !reason.empty()) {
        return std::string(reason);
    }
    return {};
}

// ── ChatGPT plan limits ─────────────────────────────────────────────────────
// The ChatGPT backend names a plan limit in `error.type`, not `error.code`
// (codex-rs codex-api/src/api_bridge.rs, UsageErrorBody). It arrives as an
// HTTP 429 body or, over the WebSocket, as an `error` event wrapping the same
// object. The wording is codex-rs protocol/src/error.rs: UsageLimitReachedError
// and UsageNotIncluded.

/// Plan or billing exhaustion: a retry cannot succeed until the user acts.
/// codex-rs maps these to UsageLimitReached, UsageNotIncluded or QuotaExceeded.
[[nodiscard]] std::string_view trim_ascii(std::string_view value) noexcept {
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.front()))) value.remove_prefix(1);
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back()))) value.remove_suffix(1);
    return value;
}

/// codex-rs format_retry_timestamp: local clock time today, else a dated time.
[[nodiscard]] std::string codex_reset_time(int64_t resets_at, std::time_t now) {
    const auto reset = static_cast<std::time_t>(resets_at);
    std::tm reset_tm{};
    std::tm now_tm{};
    if (localtime_r(&reset, &reset_tm) == nullptr || localtime_r(&now, &now_tm) == nullptr) return {};
    char clock[16];
    if (std::strftime(clock, sizeof clock, "%I:%M %p", &reset_tm) == 0) return {};
    std::string_view time(clock);
    if (time.starts_with('0')) time.remove_prefix(1);
    if (reset_tm.tm_year == now_tm.tm_year && reset_tm.tm_yday == now_tm.tm_yday) {
        return std::string(time);
    }
    char month[8];
    if (std::strftime(month, sizeof month, "%b", &reset_tm) == 0) return {};
    const int day = reset_tm.tm_mday;
    const std::string_view suffix = day >= 11 && day <= 13 ? "th"
        : day % 10 == 1 ? "st" : day % 10 == 2 ? "nd" : day % 10 == 3 ? "rd" : "th";
    return std::format("{} {}{}, {} {}", month, day, suffix, reset_tm.tm_year + 1900, time);
}

/// codex-rs retry_suffix (`after_or == false`) and retry_suffix_after_or.
[[nodiscard]] std::string codex_retry_suffix(int64_t resets_at, bool after_or) {
    const std::string at = resets_at > 0 ? codex_reset_time(resets_at, std::time(nullptr)) : std::string{};
    if (after_or) return at.empty() ? " or try again later." : " or try again at " + at + ".";
    return at.empty() ? " Try again later." : " Try again at " + at + ".";
}

/// codex-api error.rs STRONG_SESSION_REQUIRED (403, Daybreak Red).
constexpr std::string_view kStrongSessionRequired = "daybreak_red_strong_session_required";

/// When @p error carries @p code: the server's own words, else @p fallback.
/// Errors that tell the user how to restore access read this way.
[[nodiscard]] std::optional<std::string> coded_error_guidance(
    simdjson::dom::object error, std::string_view code, std::string_view fallback) {
    if (std::string_view value;
        error["code"].get(value) != simdjson::SUCCESS || value != code) {
        return std::nullopt;
    }
    std::string_view message;
    if (error["message"].get(message) == simdjson::SUCCESS && !trim_ascii(message).empty())
        return std::string(message);
    return std::string(fallback);
}

/// The user-facing text of a ChatGPT plan-limit error, or nullopt when the
/// error is not one. `headers` are the response (or wrapped event) headers.
[[nodiscard]] std::optional<std::string> codex_usage_error_message(
    simdjson::dom::element doc, const cpr::Header& headers) {
    simdjson::dom::object error;
    if (doc["error"].get(error) != simdjson::SUCCESS) return std::nullopt;
    // codex-api error.rs STRONG_SESSION_REQUIRED: the access program wants a
    // stronger sign-in.
    if (auto guidance = coded_error_guidance(
            error, kStrongSessionRequired,
            "Sign in again with a passkey or SSO, then reconnect the app and retry.")) {
        return guidance;
    }
    std::string_view type;
    if (error["type"].get(type) != simdjson::SUCCESS) return std::nullopt;
    if (type == "usage_not_included") {
        return std::string(
            "To use Codex with your ChatGPT plan, upgrade to Plus: https://chatgpt.com/explore/plus.");
    }
    if (type != "usage_limit_reached") return std::nullopt;

    // codex-rs #66999: a gateway's spend cap.
    if (auto guidance = coded_error_guidance(
            error, "spend_limit_reached",
            "You've reached your spend limit. Contact your administrator for more access.")) {
        return guidance;
    }

    int64_t resets_at = 0;
    core::utils::json::ignore_error(error["resets_at"].get_int64().get(resets_at));
    std::string_view plan;
    core::utils::json::ignore_error(error["plan_type"].get_string().get(plan));

    // The limit the server reports as active, named by x-<limit>-limit-name.
    std::string limit = "codex";
    if (const auto active = transport::find_header(headers, "x-codex-active-limit")) {
        if (const auto trimmed = trim_ascii(*active); !trimmed.empty()) limit = lower_ascii(trimmed);
    }
    std::ranges::replace(limit, '_', '-');
    if (const auto name = transport::find_header(headers, "x-" + limit + "-limit-name")) {
        const auto trimmed = trim_ascii(*name);
        const std::string lowered = lower_ascii(trimmed);
        if (!trimmed.empty() && lowered != "codex" && lowered != "gpt-reserve") {
            return std::format("You’ve hit your usage limit for {}. Switch to another model now,{}",
                               trimmed, codex_retry_suffix(resets_at, true));
        }
    }

    if (const auto reached = transport::find_header(headers, "x-codex-rate-limit-reached-type")) {
        if (*reached == "workspace_owner_credits_depleted")
            return std::string("Your workspace is out of credits. Add credits to continue.");
        if (*reached == "workspace_member_credits_depleted")
            return std::string("Your workspace is out of credits. Ask your workspace owner to refill in order to continue.");
        if (*reached == "workspace_owner_usage_limit_reached")
            return std::string("You hit your spend cap set in your workspace. Increase your spend cap to continue.");
        if (*reached == "workspace_member_usage_limit_reached")
            return std::string("You hit your spend cap set by the owner of your workspace. Ask an owner to increase your spend cap to continue.");
    }

    if (const auto promo = transport::find_header(headers, "x-codex-promo-message")) {
        return std::format("You’ve hit your usage limit. {},{}", *promo, codex_retry_suffix(resets_at, true));
    }

    // PlanType deserializes the lowercase serde names (aliases hc, education).
    const auto in = [&](std::initializer_list<std::string_view> plans) {
        return std::ranges::find(plans, plan) != plans.end();
    };
    if (in({"plus"})) {
        return "You’ve hit your usage limit. Upgrade to Pro (https://chatgpt.com/explore/pro), "
               "visit https://chatgpt.com/settings/usage to purchase more credits"
            + codex_retry_suffix(resets_at, true);
    }
    if (in({"team", "self_serve_business_prolite", "self_serve_business_usage_based", "business",
            "ent26", "enterprise_cbp_automation", "enterprise_cbp_usage_based", "sci", "sci_plus"})) {
        return "You’ve hit your usage limit. To get more access now, send a request to your admin"
            + codex_retry_suffix(resets_at, true);
    }
    if (in({"free", "go"})) {
        return "You’ve hit your usage limit. Upgrade to Plus to continue using Codex "
               "(https://chatgpt.com/explore/plus),"
            + codex_retry_suffix(resets_at, true);
    }
    if (in({"pro", "prolite", "promax"})) {
        return "You’ve hit your usage limit. Visit https://chatgpt.com/settings/usage to purchase more credits"
            + codex_retry_suffix(resets_at, true);
    }
    return "You’ve hit your usage limit." + codex_retry_suffix(resets_at, false);
}

/// codex-rs try_parse_retry_delay: a rate-limit message states when the
/// client may come back ("Please try again in 11.054s."). The delay is a
/// lower bound, so a fractional value rounds up.
[[nodiscard]] std::optional<int32_t> codex_retry_delay_from_message(
    std::string_view message) noexcept {
    constexpr std::string_view kNeedle = "try again in";
    const std::string lowered = lower_ascii(message);
    const std::size_t needle_at = lowered.find(kNeedle);
    if (needle_at == std::string::npos) return std::nullopt;

    std::size_t pos = needle_at + kNeedle.size();
    const auto skip_spaces = [&] {
        while (pos < message.size()
               && std::isspace(static_cast<unsigned char>(message[pos]))) {
            ++pos;
        }
    };
    skip_spaces();

    const std::size_t digits_begin = pos;
    while (pos < message.size()
           && std::isdigit(static_cast<unsigned char>(message[pos]))) {
        ++pos;
    }
    if (pos == digits_begin) return std::nullopt;

    std::size_t number_end = pos;
    if (pos < message.size() && message[pos] == '.') {
        const std::size_t fraction_begin = pos + 1;
        std::size_t fraction_end = fraction_begin;
        while (fraction_end < message.size()
               && std::isdigit(static_cast<unsigned char>(message[fraction_end]))) {
            ++fraction_end;
        }
        if (fraction_end > fraction_begin) number_end = fraction_end;
    }

    double seconds = 0;
    try {
        seconds = std::stod(std::string(message.substr(digits_begin, number_end - digits_begin)));
    } catch (...) {
        return std::nullopt;
    }
    pos = number_end;
    skip_spaces();

    const std::string unit = lower_ascii(message.substr(
        pos, std::min<std::size_t>(6, message.size() - pos)));
    if (unit.starts_with("ms")) {
        seconds /= 1000.0;
    } else if (unit.starts_with("s") || unit.starts_with("second")) {
        // Seconds already.
    } else {
        return std::nullopt;
    }
    if (!std::isfinite(seconds) || seconds <= 0) return std::nullopt;
    return static_cast<int32_t>(std::min(
        std::ceil(seconds),
        static_cast<double>(std::numeric_limits<int32_t>::max())));
}

/// The transient classes the Responses API is known to fail with.
[[nodiscard]] bool known_transient_failure_class(std::string_view code) noexcept {
    return code == "server_error" || code == "internal_server_error"
        || code == "server_is_overloaded" || code == "policy_capacity_unavailable"
        || code == "rate_limit_exceeded"
        || code == "rate_limit_error" || code == "timeout"
        || code == "request_timeout" || code == "temporarily_unavailable"
        || code == "previous_response_not_found"
        || code == "websocket_connection_limit_reached";
}

/// codex-rs parse_terminal_provider_error and the quota, usage and policy
/// classes of codex-api/src/sse/responses_error.rs: the failures a retry
/// cannot fix.
[[nodiscard]] bool codex_terminal_failure_class(std::string_view code) noexcept {
    if (code == "usage_limit_reached" || code == "usage_not_included"
        || code == "insufficient_quota" || code == "credit_balance_exhausted"
        || code == "organization_spend_limit_exceeded"
        || code == "project_spend_limit_exceeded"
        || code == "cyber_policy" || code == "bio_policy"
        || code == "misalignment_policy_violation" || code == "invalid_prompt"
        || code == "context_length_exceeded" || code == "content_policy_violation"
        || code == "budget_reached" || code == "model_not_found"
        || code == "inference_hook_denied" || code == "access_program_not_enabled"
        || code == "invalid_access_program" || code == "unsupported_access_program"
        || code == kStrongSessionRequired) {
        return true;
    }
    // codex-rs is_runtime_auth_denial: a runtime identity the backend
    // revoked or paused cannot be retried back to life.
    if (code == "runtime_assertion_invalid" || code == "runtime_instance_paused"
        || code == "runtime_instance_revoked" || code == "invalid_agent_instance_assertion") {
        return true;
    }
    // A request the backend rejected cannot be fixed by asking again. The
    // ChatGPT backend answers these with an HTTP status before the stream
    // starts, so upstream never classifies them; a stream that carries one
    // anyway is terminal too.
    return code == "invalid_request_error" || code == "content_filter"
        || code == "invalid_api_key" || code == "authentication_error"
        || code == "permission_denied" || code == "not_found_error";
}

/// codex-rs subagent_header_value: a delegated session names itself, and the
/// name travels in a header and in the request's client metadata. Only a
/// conservative token is allowed through: upstream drops a label that is not
/// a valid header value, and so does Filo.
[[nodiscard]] std::optional<std::string> codex_subagent_header_value(
    std::string_view label) noexcept {
    constexpr std::size_t kMaxLength = 64;
    if (label.empty() || label.size() > kMaxLength) return std::nullopt;
    std::string sanitized;
    sanitized.reserve(label.size());
    for (const char ch : label) {
        const auto byte = static_cast<unsigned char>(ch);
        const bool safe = (byte >= 'a' && byte <= 'z')
            || (byte >= 'A' && byte <= 'Z')
            || (byte >= '0' && byte <= '9')
            || ch == '-' || ch == '_' || ch == '.';
        if (!safe) return std::nullopt;
        sanitized.push_back(ch);
    }
    return sanitized;
}

/// codex-rs CodexResponsesRequestKind::metadata: the name the wire uses for
/// the kind of request.
[[nodiscard]] std::string_view request_kind_name(
    CodexResponsesProtocol::RequestKind kind) noexcept {
    switch (kind) {
        case CodexResponsesProtocol::RequestKind::Turn:
            return "turn";
        case CodexResponsesProtocol::RequestKind::Prewarm:
            return "prewarm";
        case CodexResponsesProtocol::RequestKind::Compaction:
            return "compaction";
    }
    return "turn";
}

} // namespace

class CodexResponsesProtocol::RateLimitState {
public:
    void apply_http(RateLimitInfo transport_limits,
                    const CodexRateLimitUpdate& update) {
        std::lock_guard lock(mutex_);
        auto windows = std::move(snapshot_.usage_windows);
        auto subscription = std::move(snapshot_.subscription);
        snapshot_ = std::move(transport_limits);
        snapshot_.usage_windows = std::move(windows);
        snapshot_.subscription = std::move(subscription);
        apply_update(update);
    }

    void apply_event(const CodexRateLimitUpdate& update) {
        std::lock_guard lock(mutex_);
        apply_update(update);
    }

    /// The account's `/wham/usage` reading, kept apart so a stream that
    /// reports fewer windows cannot erase it.
    void apply_account(RateLimitInfo account) {
        std::lock_guard lock(mutex_);
        account_ = std::move(account);
    }

    /// The streamed state, completed by the account reading: a streamed
    /// window wins over the read one of the same label.
    [[nodiscard]] RateLimitInfo snapshot() const {
        std::lock_guard lock(mutex_);
        RateLimitInfo merged = snapshot_;
        if (!account_) return merged;
        for (const auto& window : account_->usage_windows) {
            if (std::ranges::none_of(merged.usage_windows, [&](const UsageWindow& streamed) {
                    return streamed.label == window.label;
                })) {
                merged.usage_windows.push_back(window);
            }
        }
        merged.is_rate_limited |= account_->is_rate_limited;
        auto& subscription = merged.subscription;
        const auto& read = account_->subscription;
        if (subscription.tier_label.empty()) subscription.tier_label = read.tier_label;
        if (!subscription.supplemental_credits) {
            subscription.supplemental_credits = read.supplemental_credits;
        }
        if (subscription.limit_reached_reason.empty()) {
            subscription.limit_reached_reason = read.limit_reached_reason;
        }
        return merged;
    }

private:
    void apply_update(const CodexRateLimitUpdate& update) {
        if (update.updates_windows) {
            if (update.replaces_all_windows) {
                snapshot_.usage_windows = update.usage_windows;
            } else {
                const std::string prefix = update.limit_id + " ";
                std::erase_if(snapshot_.usage_windows, [&](const UsageWindow& window) {
                    return update.limit_id == "codex"
                        ? window.label.find(' ') == std::string::npos
                        : window.label.starts_with(prefix);
                });
                snapshot_.usage_windows.insert(
                    snapshot_.usage_windows.end(),
                    update.usage_windows.begin(),
                    update.usage_windows.end());
            }
        }
        if (update.tier_label.has_value()) {
            snapshot_.subscription.tier_label = *update.tier_label;
        }
        if (update.supplemental_credits.has_value()) {
            snapshot_.subscription.supplemental_credits =
                *update.supplemental_credits;
        }
        if (update.notice.has_value()) {
            snapshot_.subscription.notice = *update.notice;
        }
        if (update.limit_reached_reason.has_value()) {
            snapshot_.subscription.limit_reached_reason =
                *update.limit_reached_reason;
        }
    }

    mutable std::mutex mutex_;
    RateLimitInfo snapshot_;
    std::optional<RateLimitInfo> account_;
};

void OpenAIResponsesProtocol::prepare_request(ChatRequest& req) {
    std::scoped_lock lock(shared_state_->mutex);

    active_conversation_ = conversation_of(req);
    auto& session = shared_state_->sessions[active_conversation_];
    if (session.prompt_cache_key.empty()) {
        session.prompt_cache_key = active_conversation_.empty()
            ? generate_prompt_cache_key()
            : active_conversation_;
    }
    if (req.prompt_cache_key.empty()) {
        req.prompt_cache_key = session.prompt_cache_key;
    }
    const auto strategy = conversation_context_strategy();
    if (strategy == ConversationContextStrategy::ReplayInput) {
        req.previous_response_id.clear();
    } else if (strategy == ConversationContextStrategy::StatefulPreviousResponse) {
        request_model_ = req.model;
        request_anchor_ = conversation::Anchor::of(req.messages);
        // The stored response continues only the conversation it answered:
        // same model, and this request carries exactly that conversation
        // followed by that response's reply (the assistant messages after
        // it) and then something new. Anything else (a turn another provider
        // served, a compaction or rewind, a model switch) replays the input.
        const auto chains = [&] {
            if (session.previous_model != req.model) return false;
            if (!session.previous_anchor.extended_by(req.messages)) return false;
            std::size_t turn = 0;
            std::size_t first = 0;
            std::size_t end = 0;
            for (std::size_t i = 0; i < req.messages.size(); ++i) {
                const auto& role = req.messages[i].role;
                if (role == "system") continue;
                if (turn++ < session.previous_anchor.turns) continue;
                if (role == "assistant") {
                    if (end != 0 && end != i) return false;
                    if (end == 0) first = i;
                    end = i + 1;
                } else if (end == 0) {
                    return false;
                }
            }
            if (end == 0 || end == req.messages.size()) return false;
            const std::span reply(req.messages.data() + first, end - first);
            return conversation::reply_digest(reply) == session.previous_reply;
        };
        if (req.previous_response_id.empty()
            && !session.previous_response_id.empty()
            && chains()) {
            req.previous_response_id = session.previous_response_id;
        }
    }

    // A Dynamic tail layer keeps the stable prefix cacheable when the user
    // toggles ultra mid-session.
    if (auto delegation = delegation_mode_instructions(req); !delegation.empty()) {
        if (!req.prompt_plan.empty()) {
            req.prompt_plan.append(core::context::ContextLayer{
                .kind = core::context::ContextLayerKind::RuntimeInstructions,
                .stability = core::context::PromptStability::Dynamic,
                .name = "delegation_mode",
                .content = std::move(delegation),
            });
        } else {
            Message system;
            system.role = "system";
            system.content = std::move(delegation);
            req.messages.push_back(std::move(system));
        }
    }
}

bool OpenAIResponsesProtocol::rebuilds_after_rejection(const HttpResponse& response) {
    const auto rejection = parse_reasoning_effort_rejection(response.status_code, response.body, effort_sent_);
    if (!rejection) return false;
    bool recorded = false;
    {
        auto& substitutes = shared_state_->effort_substitutes;
        std::scoped_lock lock(substitutes.mutex);
        // Never substitute a value this endpoint already refused for the
        // model: the table stays free of cycles, and the effort is dropped.
        auto replacement = rejection->replacement;
        if (substitutes.by_model_effort.contains(std::pair{effort_model_, replacement})) replacement.clear();
        recorded = substitutes.by_model_effort
                       .try_emplace({effort_model_, rejection->rejected}, std::move(replacement))
                       .second;
    }
    // Another request may have recorded the substitute while this one was in
    // flight with the refused value: it rebuilds too. A request refused for
    // the substitute it already sent is not this protocol's to fix.
    if (!recorded && effort_sent_ != rejection->rejected) return false;
    effort_sent_ = accepted_effort(effort_model_, rejection->rejected);
    if (recorded) {
        core::logging::warn("[OpenAI Responses] {} refused reasoning effort '{}'; sending {}", effort_model_,
                            rejection->rejected,
                            effort_sent_.empty() ? std::string("no effort") : std::format("'{}'", effort_sent_));
    }
    return true;
}

std::string OpenAIResponsesProtocol::accepted_effort(std::string_view model, std::string effort) const {
    auto& substitutes = shared_state_->effort_substitutes;
    std::scoped_lock lock(substitutes.mutex);
    // A substitute may itself have been refused later. rebuilds_after_rejection
    // never records a cycle; the hop limit only bounds a corrupted table.
    for (std::size_t hop = 0; hop < 8 && !effort.empty(); ++hop) {
        const auto it = substitutes.by_model_effort.find(std::pair{std::string(model), effort});
        if (it == substitutes.by_model_effort.end()) break;
        effort = it->second;
    }
    return effort;
}

void OpenAIResponsesProtocol::reset_state() {
    std::scoped_lock lock(shared_state_->mutex);
    shared_state_->sessions.clear();
    active_conversation_.clear();
    OpenAIResponsesProtocol::reset_attempt_state();
}

void OpenAIResponsesProtocol::reset_attempt_state() {
    in_progress_response_id_.clear();
    last_response_id_.clear();
    reply_ = Message{.role = "assistant"};
    saw_text_delta_ = false;
    stream_retry_vetoed_ = false;
    last_rate_limit_ = {};
}

OpenAIResponsesProtocol::ResolvedReasoning
OpenAIResponsesProtocol::resolve_request_reasoning(
    const ChatRequest& request,
    std::optional<std::string_view> effort_override) const {
    const auto* catalog = uses_provider_reasoning_catalog() && request.catalog_reasoning
        ? &*request.catalog_reasoning : nullptr;
    const auto capabilities = catalog && catalog->complete
        ? catalog->effort
        : reasoning_capabilities(request.model);
    std::string_view requested_effort = request.effort;
    if (!effort_override && requested_effort == kPersistentEffort) {
        // Persistent mode is not a reasoning level: the endpoint's wire for
        // it, or the model's default where it is not offered.
        const bool offered = offers_persistent(catalog, request.model);
        const auto wire = persistent_reasoning_wire();
        if (offered && wire != PersistentReasoningWire::Unsupported) {
            return {
                .capabilities = capabilities,
                .effort = wire == PersistentReasoningWire::DisabledEffort
                    ? accepted_effort(request.model, "disabled")
                    : std::string{},
                .persistent = true,
            };
        }
        requested_effort = {};
    }
    if (requested_effort.empty() && catalog && catalog->catalog_default_effort) {
        requested_effort = *catalog->catalog_default_effort;
    }

    std::string effort = effort_override.has_value()
        ? std::string(*effort_override)
        : capabilities.supports_effort()
            ? normalize_openai_reasoning_effort(requested_effort, capabilities)
            : std::string{};
    if (!effort_override && catalog && !catalog->supported_efforts.empty()) {
        const auto& levels = catalog->supported_efforts;
        if (requested_effort == "ultra") {
            if (auto ultra = catalog_ultra_effort(*catalog)) effort = std::move(*ultra);
        } else if (std::ranges::find(levels, requested_effort) != levels.end()) {
            effort = requested_effort;
        }
        if (!effort.empty() && std::ranges::find(levels, effort) == levels.end()) {
            // An authoritative catalog may expose only a subset of the usual
            // low/medium/high ladder. Its default is always safer than sending
            // a level the deployment does not accept.
            effort = catalog->catalog_default_effort.value_or("");
            if (std::ranges::find(levels, effort) == levels.end()) effort.clear();
        }
    }
    return {.capabilities = capabilities, .effort = accepted_effort(request.model, std::move(effort))};
}

std::string OpenAIResponsesProtocol::serialize_with_input_items(
    const ChatRequest& req,
    const std::vector<std::string>& input_items,
    std::optional<std::string_view> previous_response_id_override) const {
    const SerializationOptions options;
    return serialize_with_input_items(
        req, input_items, previous_response_id_override, options);
}

std::string OpenAIResponsesProtocol::serialize_with_input_items(
    const ChatRequest& req,
    const std::vector<std::string>& input_items,
    std::optional<std::string_view> previous_response_id_override,
    const SerializationOptions& options) const {
    std::string payload;
    std::size_t input_bytes = 0;
    for (const auto& item : input_items) input_bytes += item.size();
    payload.reserve(estimated_request_bytes(req, /*include_messages=*/false) + input_bytes);

    payload += R"({"model":")";
    payload += core::utils::escape_json_string(req.model);
    payload += '"';
    const auto strategy = conversation_context_strategy();
    const bool replay_input = strategy != ConversationContextStrategy::StatefulPreviousResponse;
    // The system prompt rides in `instructions`, or as a developer message
    // that opens `input` for a model that only caches it there.
    std::string leading_item;
    const bool continues_response = previous_response_id_override && !previous_response_id_override->empty();
    if (!continues_response && instructions_open_input(req)) {
        if (auto instructions = collect_instructions(req); !instructions.empty()) {
            append_message_item(leading_item, Message{.role = "developer", .content = std::move(instructions)});
        }
    } else if (!replay_input || !replay_system_messages_in_input()) {
        payload += R"(,"instructions":")";
        payload += core::utils::escape_json_string(collect_instructions(req));
        payload += '"';
    }
    payload += R"(,"stream":)";
    payload += req.stream ? "true" : "false";
    // Routing fields precede the potentially multi-megabyte input: gateways may
    // inspect a body incrementally (codex-rs codex-api/src/common.rs
    // ResponsesApiRequest field order).
    if (const std::string service_tier = request_service_tier(req); !service_tier.empty()) {
        payload += R"(,"service_tier":")";
        payload += core::utils::escape_json_string(service_tier);
        payload += '"';
    }
    if (options.include_store) {
        payload += R"(,"store":false)";
    }

    if (strategy != ConversationContextStrategy::ReplayInput
        || previous_response_id_override.has_value()) {
        const std::string_view previous_response_id = previous_response_id_override.has_value()
            ? *previous_response_id_override
            : std::string_view{req.previous_response_id};
        if (!previous_response_id.empty()) {
            payload += R"(,"previous_response_id":")";
            payload += core::utils::escape_json_string(previous_response_id);
            payload += '"';
        }
    }

    if (options.include_sampling_controls && req.temperature.has_value()) {
        payload += R"(,"temperature":)";
        payload += std::to_string(*req.temperature);
    }
    if (options.include_sampling_controls && req.max_tokens.has_value()) {
        payload += R"(,"max_output_tokens":)";
        payload += std::to_string(*req.max_tokens);
    }
    const auto resolved = resolve_request_reasoning(req, options.reasoning_effort_override);
    // What a rejection of this body refers to, whichever subclass chose it.
    effort_model_ = req.model;
    content_filter_guidance_ = req.catalog_content_filter_guidance.value_or("");
    effort_sent_.clear();
    const auto& reasoning = resolved.capabilities;
    // https://developers.openai.com/api/docs/guides/persistent-reasoning: a
    // 24-hour deadline (the only one offered), the hosted clock, no effort.
    const bool persistent_deadline = resolved.persistent
        && persistent_reasoning_wire() == PersistentReasoningWire::ExperimentalDeadline;
    if (options.include_reasoning_summary
        || options.reasoning_effort_override.has_value()
        || options.tools_in_input
        || persistent_deadline
        || reasoning.supports_effort()) {
        // Endpoints send effort only, unless the serialization options ask
        // for a reasoning summary.
        const std::string& effort = resolved.effort;
        if (!effort.empty() || options.include_reasoning_summary || options.tools_in_input
            || persistent_deadline) {
            payload += R"(,"reasoning":{)";
            bool first = true;
            if (persistent_deadline) {
                payload += R"("experimental":{"persistent":{"deadline":"24h"}})";
                first = false;
            }
            if (!effort.empty()) {
                if (!first) payload += ',';
                payload += R"("effort":")";
                payload += core::utils::escape_json_string(effort);
                payload += '"';
                first = false;
                effort_sent_ = effort;
            }
            if (options.include_reasoning_summary) {
                if (!first) payload += ',';
                payload += R"("summary":")";
                payload += core::utils::escape_json_string(options.reasoning_summary);
                payload += '"';
                first = false;
            }
            if (options.tools_in_input) {
                if (!first) payload += ',';
                payload += R"("context":"all_turns")";
            }
            payload += '}';
        }
    }

    append_input_items(payload, input_items, leading_item);

    std::vector<std::string_view> hosted_tools(options.hosted_tool_types.begin(),
                                               options.hosted_tool_types.end());
    constexpr std::string_view kHostedClock = "clock";
    if (persistent_deadline && std::ranges::find(hosted_tools, kHostedClock) == hosted_tools.end()) {
        hosted_tools.emplace_back(kHostedClock);
    }
    const bool has_tools = !req.tools.empty() || !hosted_tools.empty();
    if (has_tools || !options.tool_choice_requires_tools) {
        payload += R"(,"tool_choice":"auto","parallel_tool_calls":)";
        payload += has_tools && !options.tools_in_input ? "true" : "false";
    }

    if (has_tools && !options.tools_in_input) {
        append_tool_schema(
            payload,
            req,
            hosted_tools,
            configured_strict_tool_dialect(ToolSchemaWire::OpenAI, req.model));
    }

    if (options.include_prompt_cache_key && !req.prompt_cache_key.empty()) {
        payload += R"(,"prompt_cache_key":")";
        payload += core::utils::escape_json_string(req.prompt_cache_key);
        payload += '"';
    }
    if (cache_lifetime_ && cache_lifetime_selectable(req.model)) {
        if (!req.cache_prefix) {
            // Explicit mode without a breakpoint writes nothing: a prefix sent
            // once is processed at the plain input rate instead of the 1.25x
            // (30 min) or 2.5x (12 h) a cache write costs.
            payload += R"(,"prompt_cache_options":{"mode":"explicit"})";
        } else if (*cache_lifetime_ == PromptCacheTtl::Extended) {
            // The 30-minute default needs no field; implicit mode keeps the
            // server's own breakpoint.
            payload += R"(,"prompt_cache_options":{"mode":"implicit","ttl":"12h"})";
        }
    }

    if (options.include_response_include) {
        if (include_reasoning_encrypted_) {
            payload += R"(,"include":["reasoning.encrypted_content"])";
        } else {
            payload += R"(,"include":[])";
        }
    }
    if (options.include_reasoning_summary && !options.reasoning_summary_delivery.empty()) {
        payload += R"(,"stream_options":{"reasoning_summary_delivery":")";
        payload += options.reasoning_summary_delivery;
        payload += R"("})";
    }

    // Codex sends the catalog's default_verbosity for every model that
    // advertises support_verbosity, alongside any structured-output format.
    const bool has_verbosity = options.include_catalog_verbosity
        && req.catalog_verbosity.has_value()
        && !req.catalog_verbosity->empty();
    const bool has_format = req.response_format.type == ResponseFormat::Type::JsonSchema
        || req.response_format.type == ResponseFormat::Type::JsonObject;
    if (has_verbosity || has_format) {
        payload += R"(,"text":{)";
        if (has_verbosity) {
            payload += R"("verbosity":")";
            payload += core::utils::escape_json_string(*req.catalog_verbosity);
            payload += '"';
            if (has_format) payload += ',';
        }
        if (req.response_format.type == ResponseFormat::Type::JsonSchema) {
            payload += R"("format":{"type":"json_schema","name":"structured_output","strict":true,"schema":)";
            payload += req.response_format.schema.empty() ? R"({"type":"object"})" : req.response_format.schema;
            payload += '}';
        } else if (req.response_format.type == ResponseFormat::Type::JsonObject) {
            payload += R"("format":{"type":"json_schema","name":"json_object","strict":false,"schema":{"type":"object","additionalProperties":true}})";
        }
        payload += '}';
    }

    payload += "}";
    return payload;
}

bool OpenAIResponsesProtocol::instructions_open_input(const ChatRequest& request) const {
    // An endpoint that already replays system messages in `input` sends the
    // prompt there; one continuing a stored response must keep `instructions`.
    if (replay_system_messages_in_input()
        || conversation_context_strategy() == ConversationContextStrategy::StatefulPreviousResponse
        || !request.previous_response_id.empty()) {
        return false;
    }
    const auto info = ModelRegistry::instance().lookup(request.model);
    return info && info->wire.instructions_uncached;
}

AudioInputPolicy OpenAIResponsesProtocol::audio_input() const noexcept {
    // codex-rs utils/audio and the audio understanding guide: one recording
    // is at most 50 MB, and one request carries at most 64 MiB of decoded
    // audio, earlier turns included.
    return {
        .formats = {AudioFormat::Wav, AudioFormat::Mp3, AudioFormat::M4a, AudioFormat::Ogg,
                    AudioFormat::Webm},
        .max_part_bytes = kMaxLocalAudioBytes,
        .max_request_bytes = kMaxRequestAudioBytes,
        .unsupported_format_note = kUnsupportedAudioFormatPlaceholder,
    };
}

std::string OpenAIResponsesProtocol::serialize(const ChatRequest& req) const {
    const SerializationOptions options;
    return serialize_with_options(req, options);
}

std::string OpenAIResponsesProtocol::serialize_with_options(
    const ChatRequest& req,
    const SerializationOptions& options) const {
    return serialize_with_input_items(
        req,
        build_input_items(
            req.messages,
            audio_input(),
            conversation_context_strategy() != ConversationContextStrategy::StatefulPreviousResponse
                && replay_system_messages_in_input(),
            /*namespaced=*/false,
            /*image_detail=*/{},
            /*include_reasoning_effort_updates=*/false,
            uses_tool_script(req),
            // A request that declares `exec` takes its calls back as declared.
            replays_custom_tool_calls() || uses_tool_script(req)),
        std::nullopt,
        options);
}

cpr::Header OpenAIResponsesProtocol::build_headers(const core::auth::AuthInfo& auth) const {
    cpr::Header headers{
        {"Content-Type", "application/json"},
        {"Accept",       "text/event-stream"},
    };
    for (const auto& [k, v] : auth.headers) {
        headers[k] = v;
    }

    return headers;
}

ReasoningCapabilities OpenAIResponsesProtocol::reasoning_capabilities(
    std::string_view model) const noexcept {
    return openai_reasoning_capabilities(model);
}

PromptCacheProfile OpenAIResponsesProtocol::prompt_cache_profile(std::string_view model) const noexcept {
    using namespace std::chrono_literals;
    try {
        const auto info = ModelRegistry::instance().lookup(model);
        if (cache_lifetime_ && info && info->wire.prompt_cache_ttl_selectable) {
            // Writes cost 1.25x input for 30 minutes and 2.5x for 12 hours;
            // reads keep the model's cached-input price.
            const bool extended = *cache_lifetime_ == PromptCacheTtl::Extended;
            const auto& pricing = info->pricing;
            const auto read_percent = pricing.has_cached_pricing() && pricing.input_per_mtok > 0
                ? static_cast<std::uint16_t>(std::lround(100 * pricing.cached_input_per_mtok / pricing.input_per_mtok))
                : std::uint16_t{0};
            return PromptCacheProfile::documented(extended ? std::chrono::seconds{12h} : std::chrono::seconds{30min},
                                                  /*replay_renews=*/false)
                .with_costs(read_percent, extended ? 250 : 125);
        }
    } catch (...) {
        // The estimate below is the safe answer without a card.
    }
    return ApiProtocolBase::prompt_cache_profile(model);
}

std::string OpenAIResponsesProtocol::build_url(std::string_view base_url,
                                               [[maybe_unused]] std::string_view model) const {
    return std::string(base_url) + "/responses";
}

CodexResponsesProtocol::CodexResponsesProtocol(bool include_reasoning_encrypted,
                                               std::string default_service_tier,
                                               std::shared_ptr<IProviderClientIdentitySource>
                                                   client_identity_source,
                                               std::shared_ptr<codex::IUsageSource> usage)
    : OfficialOpenAIResponsesProtocol(include_reasoning_encrypted, std::move(default_service_tier))
    , client_identity_source_(std::move(client_identity_source))
    , usage_(usage ? std::move(usage) : codex::make_usage_source())
    , rate_limit_state_(std::make_shared<RateLimitState>()) {}

cpr::Header CodexResponsesProtocol::build_headers(
    const core::auth::AuthInfo& auth) const {
    cpr::Header headers = OpenAIResponsesProtocol::build_headers(auth);
    if (const auto account = auth.properties.find("account_id");
        account != auth.properties.end() && !account->second.empty()
        && !headers.contains("chatgpt-account-id")) {
        headers["chatgpt-account-id"] = account->second;
    }
    return headers;
}

std::string CodexResponsesProtocol::serialize(const ChatRequest& request) const {
    // A compaction request is not a turn of the conversation: it asks the
    // endpoint for its own checkpoint of the history.
    const RequestKind request_kind = request.native_compaction
        ? RequestKind::Compaction
        : RequestKind::Turn;
    return serialize_codex_with_input_items(
        request, codex_input_items(request, audio_input()), std::nullopt, false, request_kind);
}

std::unique_ptr<core::llm::ModelCatalogProvider>
CodexResponsesProtocol::model_catalog(std::string_view provider_name) const {
    return std::make_unique<CodexModelCatalogProvider>(std::string(provider_name));
}

namespace {

/// The models whose bundled codex-rs row (rust-v0.177.2) carries the
/// deployment below: GPT-6.2 Sol and Astra, and GPT-6.3 Astra.
[[nodiscard]] bool bundled_lite_family(std::string_view model) noexcept {
    return core::utils::ascii::istarts_with(model, "gpt-6.2")
        || core::utils::ascii::istarts_with(model, "gpt-6.3");
}

/// A live catalog row has spoken about how this model is served. One published
/// deployment fact is enough: the seed must not fill in the rest.
[[nodiscard]] bool codex_deployment_published(const ChatRequest& request) noexcept {
    if (request.catalog_wire_protocol && !request.catalog_wire_protocol->empty()) return true;
    if (request.catalog_verbosity && !request.catalog_verbosity->empty()) return true;
    if (request.catalog_service_tiers.has_value()) return true;
    if (request.catalog_supports_reasoning_effort_updates) return true;
    if (request.catalog_reasoning
        && (request.catalog_reasoning->default_summary.has_value()
            || request.catalog_reasoning->summary_supported.has_value())) {
        return true;
    }
    return false;
}

/// codex-rs models.json (rust-v0.170.0 for GPT-6.2, rust-v0.177.2 for
/// GPT-6.3) is the seed the CLI serves until a rich `/models` response
/// replaces it. Each of these rows is Responses Lite,
/// verbosity `low`, reasoning summary `none`, durable effort updates, and an
/// optional `priority` tier that is not the default.
void apply_bundled_lite_deployment(ChatRequest& request) {
    if (!bundled_lite_family(request.model) || codex_deployment_published(request)) return;

    request.catalog_wire_protocol = "responses_lite";
    request.catalog_verbosity = "low";
    request.catalog_service_tiers = std::vector<std::string>{"priority"};
    request.catalog_supports_reasoning_effort_updates = true;

    if (!request.catalog_reasoning) {
        auto info = core::llm::ModelRegistry::instance().lookup(request.model);
        if (!info) info = core::llm::ModelRegistry::instance().lookup("gpt-6.2-sol");
        if (info) request.catalog_reasoning = info->reasoning;
    }
    if (request.catalog_reasoning && !request.catalog_reasoning->default_summary) {
        request.catalog_reasoning->default_summary = "none";
        if (!request.catalog_reasoning->summary_supported) {
            request.catalog_reasoning->summary_supported = true;
        }
    }
}

} // namespace

void CodexResponsesProtocol::prepare_request(ChatRequest& request) {
    apply_bundled_lite_deployment(request);
    OpenAIResponsesProtocol::prepare_request(request);
}

PromptCacheProfile CodexResponsesProtocol::prompt_cache_profile(std::string_view model) const noexcept {
    auto profile = OfficialOpenAIResponsesProtocol::prompt_cache_profile(model);
    // Every request replays its input under the conversation's cache key. Both
    // the summary and the native checkpoint continue the last one.
    profile.continuation_reads = true;
    profile.tool_changes_in_conversation = true;
    return profile;
}

std::vector<ContinuationItem> CodexResponsesProtocol::conversation_control_items(
    const ChatRequest& request) const {
    // codex-rs ModelInfo::supports_reasoning_effort_updates gates the whole
    // feature: a model that does not accept the item keeps its effort on the
    // request parameter alone. The GPT-6.2/6.3 bundled seed accepts it when
    // the live catalog has not said otherwise.
    ChatRequest effective = request;
    apply_bundled_lite_deployment(effective);
    const auto resolved = resolve_request_reasoning(effective);
    std::vector<ContinuationItem> items;
    if (effective.catalog_supports_reasoning_effort_updates && !resolved.effort.empty()) {
        std::string payload = R"({"type":"configuration_update","reasoning":{"effort":")";
        payload += core::utils::escape_json_string(resolved.effort);
        payload += R"("}})";
        // codex-rs #68979: a new thread's first request establishes the
        // effort the updates compare against; it sends no update.
        items.push_back(ContinuationItem{
            .provider = "openai",
            .kind = std::string(kReasoningEffortContinuationKind),
            .payload = std::move(payload),
            .restates_request = true,
        });
    }
    auto persistent = persistent_control_items(effective, resolved.persistent);
    std::ranges::move(persistent, std::back_inserter(items));
    return items;
}

std::vector<ContinuationItem> CodexResponsesProtocol::persistent_control_items(
    const ChatRequest& request, bool persistent) const {
    namespace pm = codex_persistent;
    const auto control = [](std::string_view kind, std::string payload, bool retraction) {
        return ContinuationItem{
            .provider = "openai",
            .kind = std::string(kind),
            .payload = std::move(payload),
            .retraction = retraction,
        };
    };
    // A delegated worker sees the root's budget through the conversation it
    // forked from, never one of its own (codex-rs root_capabilities_restricted).
    const bool root = request.subagent_label.empty() && request.parent_thread_id.empty();
    if (!persistent) {
        // Only this model replays its persistent items, so only a model that
        // offers the mode can have one to retire.
        const auto* catalog = request.catalog_reasoning ? &*request.catalog_reasoning : nullptr;
        if (!offers_persistent(catalog, request.model)) return {};
        std::vector<ContinuationItem> items{
            control(kPersistentModeContinuationKind, pm::mode_removal_item(), true)};
        if (root) {
            items.push_back(
                control(kPersistentBudgetContinuationKind, pm::turn_budget_removal_item(), true));
        }
        return items;
    }

    // The live catalog's description, else the bundled row's.
    const auto& catalog = request.catalog_reasoning && request.catalog_reasoning->persistent
        ? *request.catalog_reasoning->persistent
        : pm::bundled_profile();
    const auto& instructions = catalog.instructions ? *catalog.instructions
                                                    : *pm::bundled_profile().instructions;
    std::vector<ContinuationItem> items;
    if (auto item = pm::mode_item(instructions); !item.empty()) {
        items.push_back(control(kPersistentModeContinuationKind, std::move(item), false));
    } else {
        items.push_back(control(kPersistentModeContinuationKind, pm::mode_removal_item(), true));
    }
    if (!root || !catalog.turn_budget || request.transport_turn_id.empty()) return items;

    // codex-rs time_reminder.rs: the deadline counts from the turn's start
    // and moves to the first request at least refresh_interval later.
    const auto& budget = *catalog.turn_budget;
    const auto now = std::chrono::system_clock::now();
    PersistentTurnClock clock;
    {
        std::scoped_lock lock(persistent_turns_->mutex);
        auto& turns = persistent_turns_->by_turn;
        auto [entry, fresh] = turns.try_emplace(request.transport_turn_id,
                                                PersistentTurnClock{.started = now, .anchor = now});
        if (fresh && turns.size() > 32) {
            // Only the live turn matters; drop the oldest of the rest.
            auto oldest = turns.end();
            for (auto it = turns.begin(); it != turns.end(); ++it) {
                if (it != entry && (oldest == turns.end() || it->second.started < oldest->second.started)) {
                    oldest = it;
                }
            }
            if (oldest != turns.end()) turns.erase(oldest);
        }
        const auto refresh = std::chrono::seconds(budget.refresh_interval_seconds);
        if (refresh.count() > 0 && now - entry->second.anchor >= refresh) {
            entry->second.anchor = now;
            entry->second.renewed = true;
        }
        clock = entry->second;
    }
    const auto deadline = clock.anchor + std::chrono::seconds(budget.budget_seconds);
    items.push_back(control(kPersistentBudgetContinuationKind,
                            clock.renewed ? pm::turn_budget_renewal_item(budget, deadline)
                                          : pm::turn_budget_item(budget, deadline),
                            false));
    return items;
}

std::optional<std::string> CodexResponsesProtocol::interrupt_request(
    std::string_view response_id) const {
    // codex-rs codex-api/src/endpoint/responses_websocket.rs: the frame that
    // asks the endpoint to stop the response it is serving.
    if (response_id.empty()) return std::nullopt;
    std::string frame = R"({"type":"response.interrupt","response_id":")";
    frame += core::utils::escape_json_string(response_id);
    frame += R"(","mode":"discard_partial_items"})";
    return frame;
}

bool CodexResponsesProtocol::can_end_response_early(const ChatRequest& request) const {
    // codex-rs core/src/session/turn.rs (ResponseInterrupt::Drain).
    return responses_lite(request);
}

std::string CodexResponsesProtocol::codex_request_body(
    const ChatRequest& request,
    const std::vector<std::string>& input_items,
    std::optional<std::string_view> previous_response_id_override) const {
    SerializationOptions options;
    const auto* reasoning = request.catalog_reasoning ? &*request.catalog_reasoning : nullptr;
    // codex-rs 0.174 (tui app_server_session.rs reasoning_summary_from_config):
    // the terminal client asks OpenAI models for an `auto` summary unless the
    // user chose another, whatever the catalog's default_reasoning_summary,
    // and with a summary sends stream_options.reasoning_summary_delivery
    // `sequential_cutoff` (client.rs, ConcurrentReasoningSummaries, stable).
    options.include_reasoning_summary = !reasoning || reasoning->summary_supported.value_or(true);
    options.reasoning_summary_delivery = "sequential_cutoff";
    options.include_catalog_verbosity = true;
    options.include_sampling_controls = false;
    options.tools_in_input = responses_lite(request);
    return serialize_with_input_items(
        request, input_items, previous_response_id_override, options);
}

std::string CodexResponsesProtocol::client_metadata_member(
    const ChatRequest& request,
    bool websocket,
    RequestKind request_kind) const {
    const std::string thread_id = conversation_of(request).empty()
        ? std::string("filo")
        : conversation_of(request);
    const std::string window_id = thread_id + ":0";
    const std::string session_id = request.session_id.empty()
        ? thread_id
        : request.session_id;
    // codex-rs CodexResponsesMetadata::client_metadata: the request names the
    // conversation it belongs to, the worker that sent it, the thread that
    // spawned it and the turn it serves. A JSON writer keeps the object well
    // formed whatever the set of fields is.
    core::utils::JsonWriter metadata_writer(256);
    metadata_writer.key("client_metadata");
    {
        auto _metadata = metadata_writer.object();
        metadata_writer.kv_str("x-codex-installation-id", installation_id());
        // The client that sent it, on HTTP and WebSocket alike (#68053).
        metadata_writer.comma().kv_str(
            "originator", std::string(core::auth::codex_cli::kOriginator));
        metadata_writer.comma().kv_str("session_id", session_id);
        metadata_writer.comma().kv_str("thread_id", thread_id);
        metadata_writer.comma().kv_str("x-codex-window-id", window_id);
        // A delegated session names itself so the backend can attribute the
        // request.
        if (const auto label = codex_subagent_header_value(request.subagent_label);
            label.has_value()) {
            metadata_writer.comma().kv_str("x-openai-subagent", *label);
        }
        // The thread that spawned this one, and the turn this request is.
        if (!request.parent_thread_id.empty()) {
            metadata_writer.comma().kv_str(
                "x-codex-parent-thread-id", request.parent_thread_id);
        }
        if (!request.transport_turn_id.empty()) {
            metadata_writer.comma().kv_str("turn_id", request.transport_turn_id);
        }
        // The turn that spawned this one, and the turn the tree it belongs
        // to starts at.
        if (!request.parent_turn_id.empty()) {
            metadata_writer.comma().kv_str("parent_turn_id", request.parent_turn_id);
        }
        if (!request.root_turn_id.empty()) {
            metadata_writer.comma().kv_str("root_turn_id", request.root_turn_id);
        }
        // What the turn is, in the shape the backend reads it.
        metadata_writer.comma().kv_str(
            "x-codex-turn-metadata", turn_metadata(request, request_kind));
        if (websocket && responses_lite(request)) {
            metadata_writer.comma().kv_str(
                "ws_request_header_x_openai_internal_codex_responses_lite", "true");
        }
    }
    return std::move(metadata_writer).take();
}

std::string CodexResponsesProtocol::turn_metadata(
    const ChatRequest& request,
    RequestKind request_kind) const {
    // codex-rs CodexTurnMetadataPayload: what the turn is. Only the keys
    // Filo knows are filled: a key it cannot answer stays out rather than
    // guess.
    const std::string thread_id = conversation_of(request).empty()
        ? std::string("filo")
        : conversation_of(request);
    const std::string session_id = request.session_id.empty()
        ? thread_id
        : request.session_id;

    core::utils::JsonWriter writer(256);
    {
        auto _turn = writer.object();
        writer.kv_str("installation_id", installation_id());
        writer.comma().kv_str("session_id", session_id);
        writer.comma().kv_str("thread_id", thread_id);
        // The worker that serves the turn, when the turn belongs to one.
        if (const auto label = codex_subagent_header_value(request.subagent_label);
            label.has_value()) {
            writer.comma().kv_str("agent_name", *label);
        }
        if (!request.transport_turn_id.empty()) {
            writer.comma().kv_str("turn_id", request.transport_turn_id);
        }
        writer.comma().kv_str("window_id", thread_id + ":0");
        writer.comma().kv_num("window_number", 0);
        writer.comma().kv_str("request_kind", request_kind_name(request_kind));
        if (!request.parent_thread_id.empty()) {
            writer.comma().kv_str("parent_thread_id", request.parent_thread_id);
        }
        if (!request.parent_turn_id.empty()) {
            writer.comma().kv_str("parent_turn_id", request.parent_turn_id);
        }
        if (!request.root_turn_id.empty()) {
            writer.comma().kv_str("root_turn_id", request.root_turn_id);
        }
    }
    return std::move(writer).take();
}

std::string CodexResponsesProtocol::serialize_codex_with_input_items(
    const ChatRequest& request,
    const std::vector<std::string>& input_items,
    std::optional<std::string_view> previous_response_id_override,
    bool websocket,
    RequestKind request_kind) const {
    std::string payload = codex_request_body(
        request, input_items, previous_response_id_override);
    append_member_before_object_end(
        payload, client_metadata_member(request, websocket, request_kind));
    return payload;
}

namespace {

/// The tier sent for @p request: @p configured when the request's catalog
/// offers it (or publishes no tiers), else the catalog's own default.
[[nodiscard]] std::string choose_codex_tier(const ChatRequest& request, std::string configured) {
    if (configured == "flex") return configured;
    if (!request.catalog_service_tiers.has_value()) {
        // No catalog evidence: send what the user configured, except the
        // explicit `default`, which is never a request value.
        return configured == "default" ? std::string{} : configured;
    }
    const auto& offered = *request.catalog_service_tiers;
    if (configured.empty()) configured = request.catalog_default_service_tier;
    if (configured.empty() || configured == "default"
        || std::ranges::find(offered, configured) == offered.end()) {
        return {};
    }
    return configured;
}

} // namespace

std::string OpenAIResponsesProtocol::wire_service_tier(const ChatRequest& request) const {
    if (request.speed == Speed::Fast) return std::string(kFastServiceTier);
    const std::string& configured = request.service_tier.empty() ? default_service_tier_
                                                                 : request.service_tier;
    // A configured tier that means fast does not outlive fast mode turned off.
    if (request.speed == Speed::Standard && speed_of_service_tier(configured) == Speed::Fast) {
        return "default";
    }
    return configured;
}

Speed OpenAIResponsesProtocol::default_speed(const ChatRequest& request) const {
    const std::string& configured = request.service_tier.empty() ? default_service_tier_
                                                                 : request.service_tier;
    return speed_of_service_tier(configured).value_or(Speed::Standard);
}

FastModeSupport OpenAIResponsesProtocol::fast_mode_support(
    const ChatRequest& request, [[maybe_unused]] std::string_view base_url) const {
    // The user configured the fast tier for this endpoint: they know it has one.
    if (default_speed(request) == Speed::Fast) return FastModeSupport::yes();
    return FastModeSupport::no("this endpoint has no known fast tier");
}

std::optional<FastModeRejection> OpenAIResponsesProtocol::fast_mode_rejection(
    const HttpResponse& response) const {
    const int status = response.status_code;
    if ((status != 400 && status != 403 && status != 404)
        || !body_mentions(response.body, {"service_tier", "service tier", "priority"})) {
        return std::nullopt;
    }
    return FastModeRejection{
        .kind = FastModeRejection::Kind::Unavailable,
        .cooldown = {},
        .reason = "the provider does not offer its priority tier for this model or account",
    };
}

FastModeSupport OfficialOpenAIResponsesProtocol::fast_mode_support(
    [[maybe_unused]] const ChatRequest& request, [[maybe_unused]] std::string_view base_url) const {
    return FastModeSupport::yes();
}

std::string CodexResponsesProtocol::request_service_tier(const ChatRequest& request) const {
    auto tier = wire_service_tier(request);
    // A standard request opts out of a catalog that defaults to fast.
    if (tier.empty() && request.speed == Speed::Standard) tier = "default";
    return choose_codex_tier(request, std::move(tier));
}

FastModeSupport CodexResponsesProtocol::fast_mode_support(
    const ChatRequest& request, [[maybe_unused]] std::string_view base_url) const {
    if (!request.catalog_service_tiers.has_value()) return FastModeSupport::yes();
    const auto& offered = *request.catalog_service_tiers;
    if (std::ranges::find(offered, kFastServiceTier) != offered.end()) return FastModeSupport::yes();
    return FastModeSupport::no(std::format("{} has no fast mode on Codex", request.model));
}

Speed CodexResponsesProtocol::default_speed(const ChatRequest& request) const {
    if (OpenAIResponsesProtocol::default_speed(request) == Speed::Fast) return Speed::Fast;
    // An explicit configured tier other than fast opts out of the catalog's.
    const std::string& configured = request.service_tier.empty() ? default_service_tier_
                                                                 : request.service_tier;
    if (!configured.empty()) return Speed::Standard;
    return request.catalog_default_service_tier == kFastServiceTier ? Speed::Fast : Speed::Standard;
}

std::string codex_service_tier(std::string_view model,
                               std::string_view configured_tier,
                               const ModelInfo* card) {
    ChatRequest request;
    request.model = std::string(model);
    if (card && card->service_tiers.has_value()) {
        request.catalog_service_tiers = card->service_tiers;
        request.catalog_default_service_tier = card->default_service_tier;
    }
    apply_bundled_lite_deployment(request);
    return choose_codex_tier(request, std::string(configured_tier));
}

void CodexResponsesProtocol::prepare_headers(cpr::Header& headers,
                                             const ChatRequest& request,
                                             [[maybe_unused]] std::string_view base_url) {
    // The thread is the conversation the request belongs to: a delegated
    // worker owns its own thread, as a Codex subagent session does.
    const std::string thread_id = conversation_of(request).empty()
        ? std::string("filo")
        : conversation_of(request);
    const std::string session_id = request.session_id.empty()
        ? thread_id
        : request.session_id;

    std::string turn_state;
    {
        std::lock_guard lock(transport_state_->mutex);
        if (!request.transport_turn_id.empty()) {
            if (auto it = transport_state_->turn_states.find(request.transport_turn_id);
                it != transport_state_->turn_states.end()) {
                turn_state = it->second;
            }
        }
    }

    headers["x-client-request-id"] = thread_id;
    headers["x-codex-installation-id"] = installation_id();
    headers["x-codex-window-id"] = thread_id + ":0";
    // codex-rs compatibility_headers: a delegated session names itself, so
    // the backend can attribute the request to the worker that sent it.
    if (const auto label = codex_subagent_header_value(request.subagent_label);
        label.has_value()) {
        headers["x-openai-subagent"] = *label;
    } else {
        headers.erase("x-openai-subagent");
    }
    // The thread that spawned this one.
    if (!request.parent_thread_id.empty()) {
        headers["x-codex-parent-thread-id"] = request.parent_thread_id;
    } else {
        headers.erase("x-codex-parent-thread-id");
    }
    // codex-rs compatibility_headers: what the turn is, in the shape the
    // backend reads it.
    headers["x-codex-turn-metadata"] = turn_metadata(
        request, request.native_compaction ? RequestKind::Compaction : RequestKind::Turn);
    headers["x-responsesapi-include-timing-metrics"] = "true";
    headers["originator"] = std::string(core::auth::codex_cli::kOriginator);
    headers["version"] = std::string(core::auth::codex_cli::kClientVersion);
    if (responses_lite(request)) headers["x-openai-internal-codex-responses-lite"] = "true";
    else headers.erase("x-openai-internal-codex-responses-lite");
    // Current Codex sends the hyphenated names. Filo has always sent the
    // underscore form as well, so it stays.
    headers["session_id"] = session_id;
    headers["session-id"] = session_id;
    headers["thread-id"] = thread_id;
    headers["User-Agent"] = core::auth::codex_cli::user_agent();
    // codex-rs client.rs build_routing_hint_header, sent with ChatGPT auth on
    // HTTP requests and WebSocket handshakes.
    if (const std::string tier = request_service_tier(request); !tier.empty()) {
        headers["x-codex-routing-hint"] = "model=" + request.model + ";tier=" + tier;
    } else {
        headers["x-codex-routing-hint"] = "model=" + request.model;
    }
    if (!turn_state.empty()) {
        headers["x-codex-turn-state"] = turn_state;
    } else {
        headers.erase("x-codex-turn-state");
    }
    // codex-rs build_responses_headers / with_default_stream_exclusions: ask
    // the backend to leave out stream fields Filo never reads — the echoed
    // tool definitions and usage attribution, delta sequence numbers, and the
    // incremental reasoning ciphertext (only the finished item's is replayed).
    // A pure bandwidth saving; an older server ignores what it does not know.
    // Explicit provider values win, as codex-rs's or_insert does.
    headers.try_emplace("x-codex-exclude", "tools,usage.attribution");
    headers.try_emplace("x-codex-exclude-stream-fields",
                        "delta.sequence_number,reasoning.added.encrypted_content");
}

std::string CodexResponsesProtocol::build_websocket_url(
    std::string_view base_url,
    [[maybe_unused]] std::string_view model) const {
    return websocket_url_for_responses(base_url);
}

void CodexResponsesProtocol::prepare_websocket_headers(cpr::Header& headers,
                                                       const ChatRequest& request,
                                                       std::string_view base_url) {
    headers.erase("Content-Type");
    headers.erase("Accept");
    prepare_headers(headers, request, base_url);
    headers["OpenAI-Beta"] = "responses_websockets=2026-02-06";
}

std::string CodexResponsesProtocol::serialize_websocket_request(
    const ChatRequest& request) const {
    return serialize_websocket_request_impl(request, /*prewarm=*/false);
}

std::string CodexResponsesProtocol::serialize_websocket_prewarm_request(
    const ChatRequest& request) const {
    const std::string continuation = websocket_continuation(request);
    // A compaction request ends with a control item that must reach the model
    // in the request that generates: never split it into prewarm + delta.
    if (continuation.empty() || request.native_compaction) {
        return {};
    }
    {
        std::lock_guard lock(transport_state_->mutex);
        if (transport_state_->last_ws_requests.contains(continuation)) {
            return {};
        }
    }
    return serialize_websocket_request_impl(request, /*prewarm=*/true);
}

WebSocketRequestFrame CodexResponsesProtocol::initial_websocket_request_frame(
    const ChatRequest& request) const {
    if (const std::string prewarm = serialize_websocket_prewarm_request(request);
        !prewarm.empty()) {
        return WebSocketRequestFrame{
            .payload = prewarm,
            .suppress_output = true,
        };
    }

    return WebSocketRequestFrame{
        .payload = serialize_websocket_request(request),
    };
}

WebSocketRequestFrame CodexResponsesProtocol::next_websocket_request_frame(
    const ChatRequest& request,
    const WebSocketRequestFrame& completed_frame) const {
    if (!completed_frame.suppress_output) {
        return {};
    }

    return WebSocketRequestFrame{
        .payload = serialize_websocket_request(request),
    };
}

std::string CodexResponsesProtocol::serialize_websocket_request_impl(
    const ChatRequest& request,
    bool prewarm) const {
    const auto full_input_items = codex_input_items(request, audio_input());

    // Compare request controls and stable instructions without copying the
    // complete conversation just to discard it for the signature.
    std::vector<std::string> signature_input = codex_context_items(request);
    if (responses_lite(request)) {
        if (auto tools = lite_tools_item(request); !tools.empty())
            signature_input.insert(signature_input.begin(), std::move(tools));
    }
    // The signature covers the request's shape: the model, its controls and
    // the stable instructions. The client metadata names the turn, so it
    // changes every turn and cannot take part in the comparison
    // (codex-rs responses_request_properties_mismatch ignores it as well).
    const std::string request_signature = codex_request_body(
        request, signature_input, std::nullopt);

    std::string incremental_previous_response_id;
    std::vector<std::string> incremental_input_items;
    // A compaction request neither continues nor becomes a baseline: its
    // trigger is a request control, not a durable conversation item.
    const std::string continuation = request.native_compaction
        ? std::string{} : websocket_continuation(request);
    if (!continuation.empty()) {
        std::lock_guard lock(transport_state_->mutex);
        if (auto last = transport_state_->last_ws_requests.find(continuation);
            last != transport_state_->last_ws_requests.end()
            && last->second.request_signature == request_signature
            && !last->second.response_id.empty()) {
            const auto& previous = last->second;
            const auto baseline_size = previous.request_input_items.size()
                + previous.response_items_added.size();
            if (full_input_items.size() >= baseline_size
                && has_prefix(full_input_items, previous.request_input_items)
                && std::equal(previous.response_items_added.begin(), previous.response_items_added.end(),
                    full_input_items.begin() + static_cast<std::ptrdiff_t>(previous.request_input_items.size()),
                    same_input_item)
                && (full_input_items.size() > baseline_size
                    || previous.from_prewarm)) {
                incremental_input_items = std::vector<std::string>{
                    full_input_items.begin() + static_cast<std::ptrdiff_t>(baseline_size),
                    full_input_items.end()};
                incremental_previous_response_id = previous.response_id;
            }
        }

        transport_state_->pending_ws_requests[continuation] =
            TransportState::PendingWebSocketRequest{
                .request_signature = request_signature,
                .request_input_items = full_input_items,
                .prewarm = prewarm,
            };
    }

    const bool use_incremental = !incremental_previous_response_id.empty();
    // What the request is for: the warm-up that opens the socket, a
    // compaction, or a turn of the conversation.
    const RequestKind request_kind = prewarm
        ? RequestKind::Prewarm
        : (request.native_compaction ? RequestKind::Compaction : RequestKind::Turn);
    std::string payload = use_incremental
        ? serialize_codex_with_input_items(
            request, incremental_input_items, std::string_view{incremental_previous_response_id}, true,
            request_kind)
        : serialize_codex_with_input_items(
            request, full_input_items, std::nullopt, true, request_kind);

    if (prewarm) {
        append_member_before_object_end(payload, R"("generate":false)");
    }

    active_continuation_ = continuation;
    active_response_items_.clear();

    if (payload.empty() || payload.front() != '{') {
        return {};
    }
    payload.erase(payload.begin());
    return std::string{R"({"type":"response.create",)"} + payload;
}

void CodexResponsesProtocol::abandon_websocket_request(const ChatRequest& request) {
    const std::string continuation = websocket_continuation(request);
    if (continuation.empty()) {
        return;
    }

    std::lock_guard lock(transport_state_->mutex);
    transport_state_->pending_ws_requests.erase(continuation);
    transport_state_->last_ws_requests.erase(continuation);
    if (active_continuation_ == continuation) {
        active_continuation_.clear();
        active_response_items_.clear();
    }
}

ParseResult CodexResponsesProtocol::parse_event(std::string_view raw_event) {
    sse::ParsedEventView parsed;
    std::string data_scratch;
    std::string event_type;
    std::string serialized_output_item;
    std::optional<CodexRateLimitUpdate> rate_limit_update;
    std::optional<std::string> usage_error;

    if (sse::parse_event_payload(raw_event, parsed, data_scratch)) {
        event_type = std::string(parsed.event);
        if (!parsed.is_done) {
            thread_local simdjson::dom::parser parser;
            const core::utils::json::ParserRetentionGuard parser_guard{parser};
            simdjson::padded_string padded(parsed.data);
            simdjson::dom::element doc;
            if (parser.parse(padded).get(doc) == simdjson::SUCCESS) {
                if (event_type.empty()) {
                    std::string_view type_from_payload;
                    if (doc["type"].get(type_from_payload) == simdjson::SUCCESS) {
                        event_type = std::string(type_from_payload);
                    }
                }

                if (event_type == "response.output_item.done") {
                    simdjson::dom::object item;
                    if (doc["item"].get(item) == simdjson::SUCCESS) {
                        serialized_output_item = serialize_assistant_output_item(item);
                    }
                } else if (event_type == "codex.rate_limits") {
                    rate_limit_update = parse_codex_rate_limit_event(doc);
                } else if (event_type == "error") {
                    // The WebSocket wraps an HTTP failure as {"type":"error",
                    // "status":429,"error":{...},"headers":{...}}.
                    cpr::Header headers;
                    simdjson::dom::object wrapped;
                    if (doc["headers"].get(wrapped) == simdjson::SUCCESS) {
                        headers = json_headers(wrapped);
                    }
                    usage_error = codex_usage_error_message(doc, headers);
                    if (usage_error) {
                        rate_limit_update = parse_codex_rate_limit_headers(headers);
                    }
                }
            }
        }
    }

    ParseResult result = OpenAIResponsesProtocol::parse_event(raw_event);

    if (rate_limit_update.has_value()) {
        rate_limit_state_->apply_event(*rate_limit_update);
        // The plan's windows, keeping the limit and the wait the event named.
        const RateLimitInfo reported = result.rate_limit;
        result.rate_limit = reported.is_rate_limited
            ? with_limit(last_rate_limit(), reported)
            : last_rate_limit();
        result.rate_limit.retry_after = reported.retry_after;
    }

    if (usage_error.has_value() && result.stream_error) {
        // A plan limit lifts only when the user acts or the window resets.
        result.retryable_stream_error = false;
        result.stream_error_message = *usage_error;
        for (auto& chunk : result.chunks) {
            if (chunk.is_error) chunk.content = "\n[" + *usage_error + "]";
        }
    }

    if (!serialized_output_item.empty()) {
        active_response_items_.push_back(std::move(serialized_output_item));
    }

    if (result.done
        && event_type == "response.completed"
        && !active_continuation_.empty()
        && !last_response_id().empty()) {
        std::lock_guard lock(transport_state_->mutex);
        if (auto pending = transport_state_->pending_ws_requests.find(active_continuation_);
            pending != transport_state_->pending_ws_requests.end()) {
            transport_state_->last_ws_requests[active_continuation_] =
                TransportState::LastWebSocketRequest{
                    .response_id = last_response_id(),
                    .request_signature = std::move(pending->second.request_signature),
                    .request_input_items = std::move(pending->second.request_input_items),
                    .response_items_added = std::move(active_response_items_),
                    .from_prewarm = pending->second.prewarm,
                };
            transport_state_->pending_ws_requests.erase(pending);
            // The transport owns one socket, and only its latest response can
            // be continued; retaining other complete histories wastes RAM.
            std::erase_if(transport_state_->last_ws_requests, [&](const auto& entry) {
                return entry.first != active_continuation_;
            });
        }
        active_continuation_.clear();
        active_response_items_.clear();
    }

    if (result.done && !active_continuation_.empty()) {
        std::lock_guard lock(transport_state_->mutex);
        transport_state_->pending_ws_requests.erase(active_continuation_);
        active_continuation_.clear();
        active_response_items_.clear();
    }

    return result;
}

std::string CodexResponsesProtocol::websocket_connection_key(
    std::string_view url,
    const cpr::Header& headers,
    const ChatRequest& request) const {
    std::string key(url);
    key += "\nsession=";
    key += request.session_id;
    key += "\ncontinuation=";
    key += websocket_continuation(request);

    for (std::string_view name : {
             std::string_view{"Authorization"},
             std::string_view{"chatgpt-account-id"},
             std::string_view{"x-openai-internal-codex-responses-lite"},
             std::string_view{"OpenAI-Beta"}}) {
        if (auto value = transport::find_header(headers, name);
            value.has_value() && !value->empty()) {
            key += '\n';
            key += name;
            key += ':';
            key += *value;
        }
    }
    return key;
}

void CodexResponsesProtocol::observe_response_headers(const cpr::Header& headers,
                                                      const ChatRequest& request) {
    OpenAIResponsesProtocol::observe_response_headers(headers, request);
    const auto turn_state = transport::find_header(headers, "x-codex-turn-state");
    if (turn_state.has_value()) {
        remember_turn_state(request, *turn_state);
    }
}

void CodexResponsesProtocol::observe_turn_state(const ChatRequest& request,
                                                std::string_view turn_state) {
    remember_turn_state(request, turn_state);
}

void CodexResponsesProtocol::remember_turn_state(const ChatRequest& request,
                                                 std::string_view turn_state) {
    if (request.transport_turn_id.empty() || turn_state.empty()) {
        return;
    }

    std::lock_guard lock(transport_state_->mutex);
    transport_state_->turn_states[request.transport_turn_id] = std::string(turn_state);
    while (transport_state_->turn_states.size() > 32) {
        transport_state_->turn_states.erase(transport_state_->turn_states.begin());
    }
}

void CodexResponsesProtocol::reset_state() {
    OpenAIResponsesProtocol::reset_state();
    std::lock_guard lock(transport_state_->mutex);
    transport_state_->turn_states.clear();
    transport_state_->last_ws_requests.clear();
    transport_state_->pending_ws_requests.clear();
    active_response_items_.clear();
    active_continuation_.clear();
}

std::unique_ptr<ApiProtocolBase> CodexResponsesProtocol::clone() const {
    auto cloned = std::make_unique<CodexResponsesProtocol>(
        include_reasoning_encrypted_,
        default_service_tier_,
        client_identity_source_,
        usage_);
    share_continuity_state_with(*cloned);
    cloned->transport_state_ = transport_state_;
    cloned->rate_limit_state_ = rate_limit_state_;
    cloned->persistent_turns_ = persistent_turns_;
    return cloned;
}

std::string CodexResponsesProtocol::installation_id() const {
    std::lock_guard lock(transport_state_->mutex);
    if (transport_state_->installation_id.empty()) {
        transport_state_->installation_id = client_identity_source_
            ? client_identity_source_->installation_id()
            : std::string("filo");
    }
    return transport_state_->installation_id;
}

OpenAIResponsesProtocol::FailureVerdict
OpenAIResponsesProtocol::classify_failure(std::string_view code,
                                          std::string_view /*message*/,
                                          const cpr::Header& advice) const {
    // The generic Responses API retries only the classes it knows to be
    // transient; an unknown class fails the turn.
    const bool retryable = known_transient_failure_class(code);
    const int32_t delay = transport::retry_after_seconds(advice);
    return {
        .retryable = retryable,
        .retry_after_seconds = delay > 0 ? std::optional<int32_t>(delay)
                                         : std::nullopt,
    };
}

std::size_t OfficialOpenAIResponsesProtocol::continuation_context_chars(
    const ContinuationItem& item, bool before_turn) const noexcept {
    const bool reasoning = item.kind == "reasoning";
    if (item.provider != "openai" || (!reasoning && item.kind != kCheckpointContinuationKind)) {
        return item.payload.size();
    }
    if (reasoning && before_turn) return 0;
    // Both payloads are compact JSON Filo wrote, and base64 holds no quote.
    constexpr std::string_view key = R"("encrypted_content":")";
    const auto start = item.payload.find(key);
    if (start == std::string::npos) return item.payload.size();
    const auto begin = start + key.size();
    const auto end = item.payload.find('"', begin);
    const std::size_t encrypted = (end == std::string::npos ? item.payload.size() : end) - begin;
    // codex-rs estimate_reasoning_length and estimate_compaction_content_length.
    if (reasoning) {
        const std::size_t decoded = encrypted * 3 / 4;
        return decoded > 650 ? decoded - 650 : 0;
    }
    return (encrypted + 2) / 3;
}

OpenAIResponsesProtocol::FailureVerdict OfficialOpenAIResponsesProtocol::classify_failure(
    std::string_view code,
    std::string_view message,
    const cpr::Header& advice) const {
    // codex-rs codex-api/src/sse/responses_error.rs reads the API and the
    // ChatGPT backend alike: each names the class it failed with. Only the
    // classes a retry cannot fix are terminal; a class upstream does not
    // know is transient.
    const int32_t header_delay = transport::retry_after_seconds(advice);
    const auto delay = [header_delay](std::optional<int32_t> stated) {
        if (header_delay > 0) return std::optional<int32_t>(header_delay);
        return stated;
    };

    if (code == "rate_limit_exceeded" || code == "slow_down") {
        // A rate limit states when to come back, in the header or in the
        // message itself ("Please try again in 11.054s.").
        return {
            .retryable = true,
            .retry_after_seconds = delay(codex_retry_delay_from_message(message)),
        };
    }
    if (code == "policy_capacity_unavailable" || code == "server_is_overloaded") {
        return {
            .retryable = true,
            .retry_after_seconds = delay(std::nullopt),
        };
    }
    if (codex_terminal_failure_class(code)) {
        return {};
    }
    if (code.empty()) {
        // No class at all is transient, not terminal: codex-rs
        // parse_failed_response turns a failure without a parseable error
        // into ApiError::Stream, and a WebSocket event that only wraps an
        // HTTP status (map_wrapped_websocket_error_event) into a transport
        // failure; both retry with backoff. A stated header delay still
        // overrides the backoff.
        return {
            .retryable = true,
            .retry_after_seconds = delay(std::nullopt),
        };
    }
    // A class upstream does not know is transient.
    return {
        .retryable = true,
        .retry_after_seconds = delay(std::nullopt),
    };
}

bool OfficialOpenAIResponsesProtocol::error_event_fails_stream(std::string_view code,
                                                               bool wraps_http_failure) const {
    // codex-rs parse_error_event reads any error event it does not recognize
    // as a notification. Filo narrows that to a class nobody recognizes: an
    // event with no class, or a known one, still fails the stream, so a
    // server that stops after its error never leaves the stream waiting for
    // the idle timeout.
    return wraps_http_failure || code.empty() || code == "slow_down"
        || known_transient_failure_class(code) || codex_terminal_failure_class(code);
}

ParseResult OpenAIResponsesProtocol::parse_event(std::string_view raw_event) {
    auto result = decode(raw_event);
    // A stateful chain later checks the reply it continues; nothing else
    // needs a copy of the streamed answer.
    if (conversation_context_strategy() == ConversationContextStrategy::StatefulPreviousResponse) {
        for (const auto& chunk : result.chunks) {
            reply_.content += chunk.content;
            reply_.tool_calls.insert(reply_.tool_calls.end(), chunk.tools.begin(), chunk.tools.end());
        }
    }
    return result;
}

ParseResult OpenAIResponsesProtocol::decode(std::string_view raw_event) {
    sse::ParsedEventView parsed;
    if (!sse::parse_event_payload(raw_event, parsed)) return {};

    const std::string_view payload_sv = parsed.data;
    if (parsed.is_done) {
        // [DONE] belongs to Chat Completions. It cannot prove that a
        // Responses generation completed (or supply its status/usage).
        return {};
    }

    thread_local simdjson::dom::parser parser;
    const core::utils::json::ParserRetentionGuard parser_guard{parser};
    simdjson::padded_string padded(payload_sv);
    simdjson::dom::element doc;
    if (parser.parse(padded).get(doc) != simdjson::SUCCESS) {
        core::logging::debug("[responses] Failed to parse SSE payload JSON");
        return {};
    }

    std::string_view event_type = parsed.event;
    if (event_type.empty()) {
        std::string_view type_from_payload;
        if (doc["type"].get(type_from_payload) == simdjson::SUCCESS) {
            event_type = type_from_payload;
        }
    }

    ParseResult result;

    if (event_type == "response.created") {
        in_progress_response_id_ = parse_response_id(doc);
        // The endpoint's handle for the response it is serving: a caller that
        // wants it stopped asks for it by name.
        result.response_id = in_progress_response_id_;
        result.stream_started = true;
        return result;
    }

    // codex-rs responses_websocket.rs: the endpoint names the routing token
    // of the turn in a metadata event, so the next request of the turn stays
    // on the machine that serves it.
    if (event_type == "response.metadata"
        || event_type == "codex.response.metadata") {
        result.turn_state = parse_metadata_turn_state(doc);
        return result;
    }

    // codex-rs responses_websocket.rs: the endpoint answers an interrupt with
    // response.interrupt.accepted, or refuses it with response.interrupt.failed.
    // The answer names the response it stopped.
    if (event_type == "response.interrupt.accepted"
        || event_type == "response.interrupt.failed") {
        result.interrupt_outcome = event_type == "response.interrupt.accepted"
            ? InterruptOutcome::Accepted
            : InterruptOutcome::Rejected;
        result.response_id = parse_acknowledged_response_id(doc);
        return result;
    }

    if (event_type == "response.output_text.delta") {
        std::string_view delta;
        if (doc["delta"].get(delta) == simdjson::SUCCESS && !delta.empty()) {
            saw_text_delta_ = true;
            result.chunks.push_back(StreamChunk::make_content(std::string(delta)));
        }
        return result;
    }

    if (event_type == "response.output_text.done") {
        // This event is a completed text snapshot, not another delta. Some
        // compatible providers (including Qwen) send it after the full delta
        // sequence, so forwarding it would duplicate the assistant response.
        if (saw_text_delta_) {
            return result;
        }
        std::string_view text;
        if (doc["text"].get(text) == simdjson::SUCCESS && !text.empty()) {
            saw_text_delta_ = true;
            result.chunks.push_back(StreamChunk::make_content(std::string(text)));
        }
        return result;
    }

    if (event_type == "response.reasoning_text.delta"
        || event_type == "response.reasoning_summary_text.delta") {
        std::string_view delta;
        if (doc["delta"].get(delta) == simdjson::SUCCESS && !delta.empty()) {
            result.chunks.push_back(StreamChunk::make_reasoning(std::string(delta)));
        }
        return result;
    }

    if (event_type == "response.output_item.done" || event_type == "response.output_item.added") {
        simdjson::dom::object item;
        if (doc["item"].get(item) != simdjson::SUCCESS) return result;

        std::string_view item_type;
        if (item["type"].get(item_type) != simdjson::SUCCESS) return result;

        if (event_type == "response.output_item.added") {
            if (item_type == "message") saw_text_delta_ = false;
            result.blocks_text_resume = item_type == "function_call" || item_type == "custom_tool_call";
            return result;
        }

        // The answer to a `compaction_trigger`: codex-rs ResponseItem::
        // Compaction {id, encrypted_content}, alias `compaction_summary`.
        // codex-rs replays a prefixed id and drops a bare one
        // (client.rs prepare_response_items_for_request).
        if (item_type == "compaction" || item_type == "compaction_summary") {
            std::string_view encrypted;
            if (item["encrypted_content"].get(encrypted) != simdjson::SUCCESS || encrypted.empty()) {
                return result;
            }
            std::string payload = R"({"type":"compaction")";
            std::string_view id;
            if (item["id"].get(id) == simdjson::SUCCESS) {
                const auto separator = id.find('_');
                if (separator != std::string_view::npos && separator > 0
                    && separator + 1 < id.size()) {
                    payload += R"(,"id":")";
                    payload += core::utils::escape_json_string(id);
                    payload += '"';
                }
            }
            payload += R"(,"encrypted_content":")";
            payload += core::utils::escape_json_string(encrypted);
            payload += R"("})";
            StreamChunk chunk;
            chunk.continuation_items.push_back(ContinuationItem{
                .provider = "openai",
                .kind = std::string(kCheckpointContinuationKind),
                .payload = std::move(payload),
            });
            result.chunks.push_back(std::move(chunk));
            return result;
        }

        if (item_type == "function_call" || item_type == "custom_tool_call") {
            // output_item.added is a provisional item snapshot, not an
            // arguments delta. Qwen commonly reports arguments="{}" there and
            // supplies the completed JSON in output_item.done. Emitting both
            // makes the agent's delta accumulator concatenate two standalone
            // JSON documents (for example, {}{"path":"..."}).
            if (event_type != "response.output_item.done") {
                return result;
            }

            ToolCall call = decode_output_tool_call(item, item_type);
            if (call.function.arguments.empty()) {
                call.function.arguments = "{}";
            }

            if (!call.function.name.empty()) {
                StreamChunk chunk;
                chunk.tools.push_back(std::move(call));
                result.chunks.push_back(std::move(chunk));
            }
        } else if (is_server_timing_item(item_type)) {
            StreamChunk chunk;
            chunk.continuation_items.push_back(ContinuationItem{
                .provider = "openai",
                .kind = std::string(kServerItemKind),
                .payload = simdjson::to_string(item),
            });
            result.chunks.push_back(std::move(chunk));
        } else if (item_type == "reasoning" && event_type == "response.output_item.done") {
            StreamChunk chunk;
            chunk.continuation_items.push_back(ContinuationItem{
                .provider = "openai",
                .kind = "reasoning",
                .payload = simdjson::to_string(item),
            });
            result.chunks.push_back(std::move(chunk));
        } else if (item_type == "message") {
            std::string_view role;
            if (item["role"].get(role) != simdjson::SUCCESS || role != "assistant") {
                return result;
            }

            std::string text = extract_assistant_output_text(item);
            if (!text.empty() && !saw_text_delta_) {
                result.chunks.push_back(StreamChunk::make_content(std::move(text)));
            }
        }

        if (preserves_output_messages() && (item_type == "message" || item_type == "function_call"
                                            || item_type == "custom_tool_call")) {
            if (const auto snapshot = serialize_assistant_output_item(item); !snapshot.empty()) {
                if (result.chunks.empty()) result.chunks.emplace_back();
                result.chunks.back().continuation_items.push_back({
                    .provider = "openai", .kind = "assistant_content", .payload = snapshot});
            }
        }
        if (item_type == "message") saw_text_delta_ = false;

        return result;
    }

    if (event_type == "response.completed" || event_type == "response.incomplete") {
        // From GPT-6.2 the API drops a reasoning item whose earlier context
        // was edited or extended, and says so on the terminal event.
        if (const auto dropped = prefix_mismatch_drops(doc); dropped > 0) {
            core::logging::debug("[OpenAI Responses] Dropped {} reasoning item(s) after context edits", dropped);
        }
    }

    if (event_type == "response.completed") {
        extract_usage_from_completed(doc, result);
        if (reports_served_tier()) result.served_speed = parse_served_speed(doc);
        std::string response_id = parse_response_id(doc);
        if (response_id.empty() && !in_progress_response_id_.empty()) {
            response_id = in_progress_response_id_;
        }
        if (!response_id.empty()) {
            last_response_id_ = std::move(response_id);
        }
        result.done = true;
        if (parse_end_turn_false(doc)) result.open_turn = OpenTurn::Unfinished;
        saw_text_delta_ = false;
        return result;
    }

    if (event_type == "response.incomplete") {
        // An incomplete response was still billed, whatever happens to the
        // turn (codex-rs record_incomplete_response_usage).
        extract_usage_from_completed(doc, result);
        if (reports_served_tier()) result.served_speed = parse_served_speed(doc);
        std::string reason = parse_incomplete_reason(doc);
        if (reason.empty()) reason = "unknown";
        std::string error = "\n[Responses API incomplete response: " + reason + "]";
        result.done = true;
        saw_text_delta_ = false;
        if (const auto open_turn = incomplete_open_turn(reason); open_turn != OpenTurn::None) {
            // Nothing failed that a new request cannot fix, so the turn goes
            // on from what arrived. Only a caller that cannot continue it
            // sees the error.
            result.open_turn = open_turn;
            result.open_turn_guidance =
                std::string(open_turn_guidance(open_turn, content_filter_guidance_));
            result.open_turn_guidance_item =
                open_turn_guidance_item(open_turn, result.open_turn_guidance);
            result.open_turn_error = std::move(error);
            return result;
        }
        result.chunks.push_back(StreamChunk::make_error(std::move(error)));
        return result;
    }

    if (event_type == "response.failed" || event_type == "error") {
        const std::string_view code = parse_failed_code(doc);
        if (event_type == "error" && !error_event_fails_stream(code, wraps_http_failure(doc))) {
            core::logging::debug("[OpenAI Responses] Ignoring error notification '{}'", code);
            return result;
        }
        const std::string message = parse_failed_message(doc);
        result.stream_error = true;
        result.stream_error_type = std::string(code);
        result.stream_error_message = message;
        cpr::Header advice;
        for (const auto key : {"headers", "response_headers"}) {
            simdjson::dom::object headers;
            if (doc[key].get(headers) != simdjson::SUCCESS) continue;
            for (const auto& [name, value] : json_headers(headers)) advice[name] = value;
        }
        const auto verdict = classify_failure(code, message, advice);
        result.retryable_stream_error = !stream_retry_vetoed_
            && verdict.retryable
            && !transport::retry_vetoed(advice);
        result.rate_limit.retry_after = verdict.retry_after_seconds.value_or(0);
        // A limit the error names (by code or type) or the status the socket
        // wraps holds until the reset the error names (codex-rs
        // UsageErrorBody.resets_at).
        const bool names_limit = names_rate_limit(code)
            || classify_status(parse_wrapped_status(doc)) != LimitKind::None
            || std::ranges::any_of(std::array{"/error/type", "/response/error/type"}, [&](const char* path) {
                   std::string_view type;
                   return doc.at_pointer(path).get(type) == simdjson::SUCCESS && names_rate_limit(type);
               });
        if (names_limit) {
            result.rate_limit.is_rate_limited = true;
            for (const auto path : {"/error/resets_at", "/response/error/resets_at"}) {
                int64_t resets_at = 0;
                if (doc.at_pointer(path).get(resets_at) == simdjson::SUCCESS && resets_at > 0) {
                    result.rate_limit.requests_reset = resets_at;
                }
            }
        }
        result.chunks.push_back(StreamChunk::make_error("\n[Responses API error: " + message + "]"));
        result.done = true;
        saw_text_delta_ = false;
        return result;
    }

    return result;
}

void OpenAIResponsesProtocol::on_response(const HttpResponse& response) {
    RateLimitInfo info;

    const auto parse_int = [&](std::string_view key) -> int32_t {
        if (const auto value = transport::find_header(response.headers, key);
            value.has_value()) {
            try {
                return static_cast<int32_t>(std::stoi(*value));
            } catch (...) {}
        }
        return 0;
    };

    info.requests_limit     = parse_int("x-ratelimit-limit-requests");
    info.requests_remaining = parse_int("x-ratelimit-remaining-requests");
    if (const auto value = transport::find_header(
            response.headers, "x-ratelimit-reset-requests"); value.has_value()) {
        info.requests_reset = core::utils::time::parse_timestamp_or_duration(*value);
    }
    info.tokens_limit       = parse_int("x-ratelimit-limit-tokens");
    info.tokens_remaining   = parse_int("x-ratelimit-remaining-tokens");
    if (const auto value = transport::find_header(
            response.headers, "x-ratelimit-reset-tokens"); value.has_value()) {
        info.tokens_reset = core::utils::time::parse_timestamp_or_duration(*value);
    }
    info.retry_after        = transport::retry_after_seconds(response.headers);
    info.is_rate_limited    = (response.status_code == 429 || info.retry_after > 0);

    if (info.requests_limit > 0 && !info.is_rate_limited
        && !transport::find_header(response.headers, "x-ratelimit-remaining-requests")) {
        info.requests_remaining = info.requests_limit;
    }
    if (info.tokens_limit > 0 && !info.is_rate_limited
        && !transport::find_header(response.headers, "x-ratelimit-remaining-tokens")) {
        info.tokens_remaining = info.tokens_limit;
    }

    last_rate_limit_ = std::move(info);

    if (conversation_context_strategy()
            == ConversationContextStrategy::StatefulPreviousResponse
        && response.status_code == 200
        && !last_response_id_.empty()) {
        std::scoped_lock lock(shared_state_->mutex);
        auto& session = shared_state_->sessions[active_conversation_];
        session.previous_response_id = last_response_id_;
        session.previous_model = request_model_;
        session.previous_anchor = request_anchor_;
        session.previous_reply = conversation::reply_digest(std::span(&reply_, 1));
    }
}

void CodexResponsesProtocol::on_response(const HttpResponse& response) {
    OpenAIResponsesProtocol::on_response(response);
    rate_limit_state_->apply_http(
        OpenAIResponsesProtocol::last_rate_limit(),
        parse_codex_rate_limit_headers(response.headers));
}

void CodexResponsesProtocol::enrich_rate_limit(std::string_view base_url,
                                               const cpr::Header& request_headers,
                                               const HttpResponse& response) {
    // After a transport failure the read would most likely time out too.
    if (response.status_code == 0) return;
    try {
        (void)CodexResponsesProtocol::refresh_rate_limit(base_url, request_headers, {});
    } catch (...) { /* Usage is best-effort and must not fail generation. */ }
}

QuotaReading CodexResponsesProtocol::refresh_rate_limit(std::string_view base_url,
                                                const cpr::Header& request_headers,
                                                std::string_view) {
    // The usage endpoint is the ChatGPT backend's and needs the bearer.
    if (!usage_ || !codex::usage_url(base_url)
        || transport::find_header(request_headers, "Authorization").value_or("").empty()) {
        return QuotaReading::Unavailable;
    }
    auto account = usage_->read(base_url, request_headers);
    if (!account) return QuotaReading::Failed;
    rate_limit_state_->apply_account(std::move(*account));
    return QuotaReading::Read;
}

std::shared_ptr<IUsageResets> CodexResponsesProtocol::usage_resets(
    std::string_view base_url, UsageResetCredentialSource credentials) const {
    return codex::make_usage_resets(base_url, std::move(credentials));
}

RateLimitInfo CodexResponsesProtocol::last_rate_limit() const noexcept {
    try {
        return rate_limit_state_->snapshot();
    } catch (...) {
        return {};
    }
}

std::string CodexResponsesProtocol::format_error_message(
    const HttpResponse& response) const {
    if (!response.body.empty()) {
        simdjson::dom::parser parser;
        const simdjson::padded_string body(response.body);
        simdjson::dom::element doc;
        if (parser.parse(body).get(doc) == simdjson::SUCCESS) {
            if (auto message = codex_usage_error_message(doc, response.headers)) {
                return "[" + *message + "]";
            }
        }
    }
    return OpenAIResponsesProtocol::format_error_message(response);
}

bool OpenAIResponsesProtocol::is_retryable(
    const HttpResponse& response) const noexcept {
    if (stream_retry_vetoed_ || transport::retry_vetoed(response.headers)) return false;
    if (response.status_code == 429) {
        try {
            simdjson::dom::parser parser;
            simdjson::padded_string body(response.body);
            simdjson::dom::element doc;
            std::string_view code;
            std::string_view type;
            if (parser.parse(body).get(doc) == simdjson::SUCCESS
                && ((doc["error"]["code"].get(code) == simdjson::SUCCESS && classify_limit(code) == LimitKind::Quota)
                    || (doc["error"]["type"].get(type) == simdjson::SUCCESS
                        && classify_limit(type) == LimitKind::Quota))) return false;
        } catch (...) {}
    }
    return is_openai_retryable_status(response.status_code);
}

void OpenAIResponsesProtocol::observe_response_headers(
    const cpr::Header& headers, const ChatRequest&) {
    stream_retry_vetoed_ = parse_bool_header(headers, "x-should-retry") == false;
}

} // namespace core::llm::protocols
