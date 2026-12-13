#include "WebBackendAdapters.hpp"

#include "WebBackendSupport.hpp"
#include "../auth/ICredentialSource.hpp"
#include "../llm/CatalogToolMode.hpp"
#include "../llm/ModelCatalogDiscovery.hpp"
#include "../llm/ModelMetadata.hpp"
#include "../llm/ModelRegistry.hpp"
#include "../llm/ProviderClientIdentity.hpp"
#include "../llm/protocols/OpenAIResponsesProtocol.hpp"
#include "../llm/protocols/SseUtils.hpp"
#include "../utils/JsonWriter.hpp"
#include "../utils/StringUtils.hpp"

#include <cpr/cpr.h>
#include <simdjson.h>
#include <tuple>

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::tools::web {

namespace {

constexpr int kSearchTimeoutMs = 60000;
// codex-rs: Codex backend requests wait as long as its stream idle timeout.
constexpr int kCodexTimeoutMs = 300000;
constexpr std::size_t kMaxDomainFilters = 100;

[[nodiscard]] std::string normalized_base_url(std::string_view base_url) {
    return core::utils::str::to_lower_ascii_copy(
        core::utils::str::trim_trailing_slashes(base_url));
}

[[nodiscard]] bool is_openai_responses_endpoint(
    const core::llm::ProviderMetadata& metadata) {
    if (metadata.api_type != core::config::ApiType::OpenAI) return false;

    const std::string normalized = normalized_base_url(metadata.base_url);
    return normalized == "https://api.openai.com"
        || normalized == "https://api.openai.com/v1"
        || normalized == "https://api.openai.com/v1/responses"
        || normalized == "https://chatgpt.com/backend-api/codex"
        || normalized == "https://chatgpt.com/backend-api/codex/responses";
}

[[nodiscard]] bool is_codex_backend(std::string_view base_url) {
    return core::utils::str::contains_case_insensitive(
        base_url,
        "chatgpt.com/backend-api/codex");
}

[[nodiscard]] std::string responses_url(std::string_view base_url) {
    std::string base = core::utils::str::trim_trailing_slashes(base_url);
    const std::string lower = core::utils::str::to_lower_ascii_copy(base);
    if (lower == "https://api.openai.com") {
        return base + "/v1/responses";
    }
    if (lower.ends_with("/responses")) {
        return base;
    }
    return base + "/responses";
}

[[nodiscard]] std::string codex_search_url(std::string_view base_url) {
    std::string base = core::utils::str::trim_trailing_slashes(base_url);
    const std::string lower = core::utils::str::to_lower_ascii_copy(base);
    constexpr std::string_view responses = "/responses";
    constexpr std::string_view search = "/alpha/search";
    if (lower.ends_with(search)) return base;
    if (lower.ends_with(responses)) {
        base.resize(base.size() - responses.size());
        base = core::utils::str::trim_trailing_slashes(base);
    }
    return base + "/alpha/search";
}

void add_auth_headers(cpr::Header& headers, const core::auth::AuthInfo& auth) {
    for (const auto& [key, value] : auth.headers) {
        headers[key] = value;
    }
}

[[nodiscard]] std::string request_id_for(const ToolInvocationContext& context) {
    if (!context.session_context.session_id.empty()) {
        return context.session_context.session_id;
    }
    if (!context.tool_call_id.empty()) {
        return context.tool_call_id;
    }
    return "filo";
}

[[nodiscard]] cpr::Header openai_headers(
    const core::auth::AuthInfo& auth,
    const core::llm::ProviderMetadata& metadata,
    const ToolInvocationContext& context,
    std::string_view model) {
    cpr::Header headers{
        {"Content-Type", "application/json"},
        {"Accept", "application/json"},
    };
    add_auth_headers(headers, auth);

    if (const auto it = auth.properties.find("account_id");
        it != auth.properties.end() && !it->second.empty()
        && !detail::find_header_case_insensitive(headers, "chatgpt-account-id").has_value()) {
        headers["chatgpt-account-id"] = it->second;
    }

    if (is_codex_backend(metadata.base_url)) {
        core::llm::protocols::CodexResponsesProtocol protocol(
            false, {}, metadata.client_identity_source);
        headers = protocol.build_headers(auth);
        core::llm::ChatRequest request;
        request.session_id = request_id_for(context);
        // The routing hint names the model that serves the request.
        request.model = model;
        protocol.prepare_headers(headers, request, metadata.base_url);
    }

    return headers;
}

[[nodiscard]] std::vector<std::string> normalized_domains(
    const std::vector<std::string>& domains) {
    std::vector<std::string> out;
    out.reserve(std::min(domains.size(), kMaxDomainFilters));
    for (const auto& domain : domains) {
        if (out.size() >= kMaxDomainFilters) break;
        std::string normalized = detail::normalize_search_domain(domain);
        if (normalized.empty()) continue;
        if (std::ranges::find(out, normalized) != out.end()) continue;
        out.push_back(std::move(normalized));
    }
    return out;
}

void write_domain_filters(core::utils::JsonWriter& writer,
                          const SearchRequest& request) {
    const auto allowed = normalized_domains(request.domains.allowed_domains);
    const auto blocked = normalized_domains(request.domains.blocked_domains);
    if (allowed.empty() && blocked.empty()) return;

    writer.comma().key("filters");
    {
        auto _filters = writer.object();
        bool first = true;
        if (!allowed.empty()) {
            detail::write_string_array(writer, "allowed_domains", allowed);
            first = false;
        }
        if (!blocked.empty()) {
            if (!first) writer.comma();
            detail::write_string_array(writer, "blocked_domains", blocked);
        }
    }
}

[[nodiscard]] std::string search_prompt(const SearchRequest& request) {
    std::string prompt = "Perform a web search for this query and return concise "
                         "findings with source URLs. Limit the answer to at most ";
    prompt += std::to_string(request.limit);
    prompt += " cited sources.\n\nQuery: ";
    prompt += request.query;
    if (request.include_page_content) {
        prompt += "\n\nUse enough page context to make the citations useful.";
    }
    return prompt;
}

// gpt-6 and gpt-5.6 on the ChatGPT backend are Responses Lite
// (codex-rs models.json use_responses_lite). The static registry does not
// keep that flag, so the family is the signal. Those models reject a hosted
// web_search tool; Codex posts their search to alpha/search
// (codex-rs/codex-api/src/endpoint/search.rs). Older Codex models stay on
// the hosted Responses tool.
[[nodiscard]] bool responses_lite_model(std::string_view model) {
    const std::string id = core::utils::str::to_lower_ascii_copy(model);
    return id.starts_with("gpt-5.6") || id.starts_with("gpt-6");
}

[[nodiscard]] std::string codex_search_payload(const SearchRequest& request,
                                               std::string_view model,
                                               std::string_view session_id) {
    const auto allowed = normalized_domains(request.domains.allowed_domains);
    core::utils::JsonWriter writer(1024);
    {
        auto _root = writer.object();
        writer.kv_str("id", session_id.empty() ? "filo" : session_id).comma()
              .kv_str("model", model).comma().key("commands");
        {
            auto _commands = writer.object();
            writer.key("search_query");
            {
                auto _queries = writer.array();
                {
                    auto _query = writer.object();
                    writer.kv_str("q", request.query);
                    if (!allowed.empty()) {
                        writer.comma();
                        detail::write_string_array(writer, "domains", allowed);
                    }
                }
            }
        }
        writer.comma().key("settings");
        {
            auto _settings = writer.object();
            writer.kv_str("search_context_size",
                          request.include_page_content ? "high" : "medium")
                  .comma()
                  .kv_bool("external_web_access", true)
                  .comma()
                  .key("allowed_callers");
            {
                auto _callers = writer.array();
                writer.str("direct");
            }
            write_domain_filters(writer, request);
        }
    }
    return std::move(writer).take();
}

/// codex-rs core/src/tools/hosted_spec.rs: a `text_and_image` model asks its
/// hosted web_search for image results too.
constexpr std::array<std::string_view, 2> kTextAndImageContentTypes{"text", "image"};

/// The endpoint's live catalog card for @p model over the curated one, as
/// the endpoint's own requests resolve it.
[[nodiscard]] core::llm::WebSearchToolType endpoint_web_search_tool_type(
    const core::llm::ProviderMetadata& endpoint, std::string_view model) {
    const auto snapshot = core::llm::ModelCatalogAvailability::instance().snapshot(
        endpoint.service_id.empty() ? endpoint.provider_name : endpoint.service_id);
    const auto card = core::llm::resolve_model_metadata(
        model, snapshot.models, core::llm::ModelRegistry::instance().lookup(model)).model;
    return card ? card->web_search_tool_type : core::llm::WebSearchToolType::Unspecified;
}

[[nodiscard]] std::string search_payload(const SearchRequest& request,
                                         std::string_view model,
                                         bool codex,
                                         std::string_view session_id,
                                         core::llm::WebSearchToolType tool_type) {
    if (codex && responses_lite_model(model)) {
        return codex_search_payload(request, model, session_id);
    }

    core::utils::JsonWriter writer(2048);
    {
        auto _root = writer.object();
        writer.kv_str("model", model).comma()
              .kv_bool("stream", codex).comma()
              .kv_bool("store", false).comma().key("input");
        if (codex) {
            auto input = writer.array();
            auto message = writer.object();
            writer.kv_str("type", "message").comma()
                  .kv_str("role", "user").comma().key("content");
            auto content = writer.array();
            auto text = writer.object();
            writer.kv_str("type", "input_text").comma()
                  .kv_str("text", search_prompt(request));
        } else {
            writer.str(search_prompt(request));
        }
        if (codex) {
            writer.comma().key("reasoning");
            auto reasoning = writer.object();
            writer.kv_str("summary", "auto");
        }
        writer.comma().kv_str("tool_choice", "required").comma()
              .key("tools");
        {
            auto _tools = writer.array();
            {
                auto _tool = writer.object();
                writer.kv_str("type", "web_search").comma()
                      .kv_str("search_context_size",
                              request.include_page_content ? "high" : "medium").comma()
                      .kv_bool("external_web_access", true);
                write_domain_filters(writer, request);
                if (tool_type == core::llm::WebSearchToolType::TextAndImage) {
                    writer.comma();
                    detail::write_string_array(writer, "search_content_types",
                                               kTextAndImageContentTypes);
                }
            }
        }
        writer.comma().key("include");
        {
            auto _include = writer.array();
            writer.str("web_search_call.action.sources");
        }
    }
    return std::move(writer).take();
}

[[nodiscard]] std::optional<int64_t> read_i64(
    const simdjson::dom::object& object,
    std::string_view key) {
    int64_t value = 0;
    if (object[key].get(value) == simdjson::SUCCESS) return value;
    return std::nullopt;
}

void parse_url_citation(SearchResponse& response,
                        const simdjson::dom::object& annotation,
                        std::string_view text) {
    const auto type = core::utils::json::first_string_field_or_empty(annotation, {"type"});
    if (type != "url_citation") return;

    SearchHit hit{
        .title = core::utils::json::first_string_field_or_empty(annotation, {"title"}),
        .url = core::utils::json::first_string_field_or_empty(annotation, {"url"}),
    };

    const auto start = read_i64(annotation, "start_index");
    const auto end = read_i64(annotation, "end_index");
    if (start.has_value() && end.has_value()
        && *start >= 0 && *end > *start
        && static_cast<std::size_t>(*end) <= text.size()) {
        hit.snippet = std::string(text.substr(
            static_cast<std::size_t>(*start),
            static_cast<std::size_t>(*end - *start)));
    }

    detail::add_hit_if_present(response, std::move(hit));
}

void parse_output_text(SearchResponse& response,
                       const simdjson::dom::object& content) {
    const auto type = core::utils::json::first_string_field_or_empty(content, {"type"});
    if (type != "output_text") return;

    std::string_view text;
    if (content["text"].get(text) == simdjson::SUCCESS && !text.empty()) {
        if (!response.answer.empty()) response.answer += "\n\n";
        response.answer += text;
    }

    simdjson::dom::array annotations;
    if (content["annotations"].get_array().get(annotations) != simdjson::SUCCESS) return;

    for (auto annotation_element : annotations) {
        simdjson::dom::object annotation;
        if (annotation_element.get_object().get(annotation) != simdjson::SUCCESS) continue;
        parse_url_citation(response, annotation, text);
    }
}

void parse_message_item(SearchResponse& response,
                        const simdjson::dom::object& item) {
    simdjson::dom::array content;
    if (item["content"].get_array().get(content) != simdjson::SUCCESS) return;

    for (auto content_element : content) {
        simdjson::dom::object content_object;
        if (content_element.get_object().get(content_object) != simdjson::SUCCESS) continue;
        parse_output_text(response, content_object);
    }
}

void parse_source_array(SearchResponse& response,
                        simdjson::dom::array sources) {
    for (auto source_element : sources) {
        simdjson::dom::object source_object;
        if (source_element.get_object().get(source_object) != simdjson::SUCCESS) continue;
        detail::parse_search_hit_object(response, source_object);
    }
}

void parse_web_search_call(SearchResponse& response,
                           const simdjson::dom::object& item) {
    simdjson::dom::array results;
    if (item["results"].get_array().get(results) == simdjson::SUCCESS) {
        parse_source_array(response, results);
    }

    simdjson::dom::object action;
    if (item["action"].get_object().get(action) != simdjson::SUCCESS) return;

    simdjson::dom::array sources;
    if (action["sources"].get_array().get(sources) == simdjson::SUCCESS) {
        parse_source_array(response, sources);
    }
}

void parse_output_array(SearchResponse& response,
                        simdjson::dom::array output) {
    for (auto item_element : output) {
        simdjson::dom::object item;
        if (item_element.get_object().get(item) != simdjson::SUCCESS) continue;

        const auto type = core::utils::json::first_string_field_or_empty(item, {"type"});
        if (type == "message") {
            parse_message_item(response, item);
        } else if (type == "web_search_call") {
            parse_web_search_call(response, item);
        }
    }
}

void parse_results(SearchResponse& response,
                   simdjson::dom::element doc,
                   int limit) {
    simdjson::dom::array output;
    if (doc["output"].get_array().get(output) == simdjson::SUCCESS) {
        parse_output_array(response, output);
    } else if (doc["response"]["output"].get_array().get(output) == simdjson::SUCCESS) {
        parse_output_array(response, output);
    }

    if (response.answer.empty()) {
        std::string_view output_text;
        if (doc["output_text"].get(output_text) == simdjson::SUCCESS && !output_text.empty()) {
            response.answer = std::string(output_text);
        } else if (doc["response"]["output_text"].get(output_text) == simdjson::SUCCESS
                   && !output_text.empty()) {
            response.answer = std::string(output_text);
        }
    }

    if (limit > 0 && response.results.size() > static_cast<std::size_t>(limit)) {
        response.results.resize(static_cast<std::size_t>(limit));
    }
}

[[nodiscard]] std::string read_error_message(simdjson::dom::element doc) {
    auto from_error_object = [](simdjson::dom::object error_object) -> std::string {
        return core::utils::json::first_string_field_or_empty(error_object, {"message", "detail", "error"});
    };

    simdjson::dom::object error_object;
    if (doc["error"].get_object().get(error_object) == simdjson::SUCCESS) {
        if (std::string message = from_error_object(error_object); !message.empty()) {
            return message;
        }
    }
    if (doc["response"]["error"].get_object().get(error_object) == simdjson::SUCCESS) {
        if (std::string message = from_error_object(error_object); !message.empty()) {
            return message;
        }
    }

    std::string_view message;
    if (doc["message"].get(message) == simdjson::SUCCESS && !message.empty()) {
        return std::string(message);
    }
    return {};
}

/// POSTs @p payload to @p url with the endpoint's headers, refreshing the
/// sign-in once when it is rejected. Returns the response body, or why the
/// call failed, named @p what. @p json_reply asks for one JSON document.
[[nodiscard]] std::expected<std::string, std::string> post_openai(
    const core::llm::ProviderMetadata& metadata,
    const ToolInvocationContext& context,
    std::string_view model,
    const std::string& url,
    const std::string& payload,
    bool json_reply,
    int timeout_ms,
    std::string_view what) {
    auto auth = metadata.credential_source->get_auth();
    std::string body;
    const auto perform = [&] {
        body.clear();
        auto headers = openai_headers(auth, metadata, context, model);
        if (json_reply) headers["Accept"] = "application/json";
        return cpr::Post(
            cpr::Url{url},
            headers,
            cpr::Body{payload},
            cpr::Timeout{timeout_ms},
            cpr::WriteCallback{[&](std::string_view bytes, intptr_t) {
                constexpr std::size_t max_bytes = 16 * 1024 * 1024;
                if (bytes.size() > max_bytes - body.size()) return false;
                body.append(bytes);
                return true;
            }});
    };
    auto response = perform();
    if (response.status_code == 401 && metadata.credential_source->refresh_on_auth_failure()) {
        auth = metadata.credential_source->get_auth();
        response = perform();
    }
    if (response.error.code != cpr::ErrorCode::OK) {
        return std::unexpected(std::format("{} request failed: {}", what, response.error.message));
    }
    if (response.status_code < 200 || response.status_code >= 300) {
        // codex-rs ext/web-search MAX_SEARCH_ERROR_BYTES.
        return std::unexpected(std::format("{} failed with HTTP {}: {}",
                                           what, response.status_code, body.substr(0, 1024)));
    }
    return body;
}

class OpenAIWebSearchBackend final : public IWebSearchBackend {
public:
    [[nodiscard]] std::string_view name() const noexcept override {
        return "openai-responses-web-search";
    }

    [[nodiscard]] bool supports(const ToolInvocationContext& context) const override {
        const auto metadata = detail::metadata_for(context);
        if (!metadata.has_value()
            || !is_openai_responses_endpoint(*metadata)
            || metadata->credential_source == nullptr) {
            return false;
        }
        if (is_codex_backend(metadata->base_url)
            && metadata->client_identity_source == nullptr) {
            return false;
        }
        return true;
    }

    [[nodiscard]] std::expected<SearchResponse, std::string>
    search(const SearchRequest& request,
           const ToolInvocationContext& context) const override {
        const auto metadata = detail::metadata_for(context);
        if (!metadata.has_value() || !metadata->credential_source) {
            return std::unexpected(
                "OpenAI web search requires an active OpenAI/Codex provider with credentials.");
        }
        if (!is_openai_responses_endpoint(*metadata)) {
            return std::unexpected(
                "OpenAI web search is only available for api.openai.com or the Codex backend.");
        }
        if (is_codex_backend(metadata->base_url) && !metadata->client_identity_source) {
            return std::unexpected(
                "Codex web search requires a provider client identity source.");
        }

        const std::string model = !context.model_name.empty()
            ? context.model_name
            : metadata->default_model;
        if (model.empty()) {
            return std::unexpected("OpenAI web search requires an active model.");
        }

        const bool codex = is_codex_backend(metadata->base_url);
        const bool standalone = codex && responses_lite_model(model);
        // alpha/search returns one JSON document; the Codex responses headers
        // otherwise ask for an event stream.
        const auto body = post_openai(
            *metadata, context, model,
            standalone ? codex_search_url(metadata->base_url) : responses_url(metadata->base_url),
            search_payload(request, model, codex, request_id_for(context),
                           endpoint_web_search_tool_type(*metadata, model)),
            standalone, codex ? kCodexTimeoutMs : kSearchTimeoutMs, "OpenAI web search");
        if (!body) return std::unexpected(body.error());
        return standalone
            ? parse_openai_codex_search_response(*body, request.limit)
            : parse_openai_web_search_response(*body, request.limit, codex);
    }
};

} // namespace

std::string openai_codex_search_url(std::string_view base_url) {
    return codex_search_url(base_url);
}

std::string openai_web_search_request_json(
    const SearchRequest& request,
    std::string_view model,
    bool codex,
    std::string_view session_id,
    core::llm::WebSearchToolType tool_type) {
    return search_payload(request, model, codex, session_id, tool_type);
}

std::expected<SearchResponse, std::string> parse_openai_web_search_response(
    std::string_view body, int limit, bool streaming) {
    const auto decode = [&](std::string_view json) -> std::expected<SearchResponse, std::string> {
        simdjson::dom::parser parser;
        simdjson::padded_string padded(json);
        simdjson::dom::element doc;
        if (parser.parse(padded).get(doc) != simdjson::SUCCESS) {
            return std::unexpected("OpenAI web search response was not valid JSON.");
        }
        if (const auto error = read_error_message(doc); !error.empty()) return std::unexpected(error);
        SearchResponse out{.backend = "openai-responses-web-search"};
        parse_results(out, doc, limit);
        if (out.answer.empty() && out.results.empty()) {
            return std::unexpected("OpenAI web search response did not contain output text or citations.");
        }
        return out;
    };
    if (!streaming) return decode(body);
    // Responses completion carries the full output, including search sources
    // and annotations. Deltas and [DONE] are not successful terminal events.
    while (!body.empty()) {
        auto end = body.find("\n\n");
        std::size_t delimiter = 2;
        if (const auto crlf = body.find("\r\n\r\n"); crlf < end) {
            end = crlf;
            delimiter = 4;
        }
        const auto event = end == std::string_view::npos ? body : body.substr(0, end);
        body = end == std::string_view::npos ? std::string_view{} : body.substr(end + delimiter);
        core::llm::protocols::sse::ParsedEventView parsed;
        std::string scratch;
        if (!core::llm::protocols::sse::parse_event_payload(event, parsed, scratch) || parsed.is_done) continue;
        simdjson::dom::parser parser;
        simdjson::padded_string padded(parsed.data);
        simdjson::dom::element doc;
        if (parser.parse(padded).get(doc) != simdjson::SUCCESS) continue;
        std::string_view type;
        std::ignore = doc["type"].get(type);
        if (type == "response.completed") return decode(parsed.data);
        if (type == "response.failed" || type == "response.incomplete" || type == "error") {
            const auto message = read_error_message(doc);
            return std::unexpected(message.empty() ? "OpenAI web search did not complete." : message);
        }
    }
    return std::unexpected("OpenAI web search stream ended before response.completed.");
}

std::expected<SearchResponse, std::string> parse_openai_codex_search_response(
    std::string_view body, int limit) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded(body);
    simdjson::dom::element doc;
    if (parser.parse(padded).get(doc) != simdjson::SUCCESS) {
        return std::unexpected("OpenAI web search response was not valid JSON.");
    }
    if (const auto error = read_error_message(doc); !error.empty()) {
        return std::unexpected(error);
    }

    SearchResponse out{.backend = "openai-codex-search"};
    std::string_view output;
    if (doc["output"].get(output) == simdjson::SUCCESS && !output.empty()) {
        out.answer = std::string(output);
    }
    simdjson::dom::array results;
    if (doc["results"].get_array().get(results) == simdjson::SUCCESS) {
        parse_source_array(out, results);
    }
    if (limit > 0 && out.results.size() > static_cast<std::size_t>(limit)) {
        out.results.resize(static_cast<std::size_t>(limit));
    }
    if (out.answer.empty() && out.results.empty()) {
        return std::unexpected(
            "OpenAI web search response did not contain output text or citations.");
    }
    return out;
}

std::shared_ptr<IWebSearchBackend> make_openai_web_search_backend() {
    return std::make_shared<OpenAIWebSearchBackend>();
}

std::string codex_web_run_request_json(const CodexWebRunRequest& request,
                                       std::string_view model,
                                       std::string_view session_id) {
    // codex-rs codex-api SearchRequest as ext/web-search/src/tool.rs fills it:
    // the model's commands verbatim, the conversation tail, the extension's
    // settings (live access, direct caller) and the model's output budget.
    core::utils::JsonWriter writer(1024 + request.commands_json.size() + request.input_json.size());
    {
        auto _root = writer.object();
        writer.kv_str("id", session_id.empty() ? "filo" : session_id).comma()
              .kv_str("model", model).comma();
        if (!request.input_json.empty()) writer.kv_raw("input", request.input_json).comma();
        writer.kv_raw("commands", request.commands_json).comma().key("settings");
        {
            auto _settings = writer.object();
            writer.key("allowed_callers");
            {
                auto _callers = writer.array();
                writer.str("direct");
            }
            writer.comma().kv_bool("external_web_access", true);
        }
        writer.comma().kv_num("max_output_tokens", request.max_output_tokens);
    }
    return std::move(writer).take();
}

std::expected<std::string, std::string> parse_codex_web_run_response(std::string_view body) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded(body);
    simdjson::dom::element doc;
    if (parser.parse(padded).get(doc) != simdjson::SUCCESS) {
        return std::unexpected("web.run response was not valid JSON.");
    }
    if (const auto error = read_error_message(doc); !error.empty()) return std::unexpected(error);
    std::string_view output;
    if (doc["output"].get(output) != simdjson::SUCCESS) {
        return std::unexpected("web.run response carried no output.");
    }
    return std::string(output);
}

std::expected<std::string, std::string> codex_web_run(const CodexWebRunRequest& request,
                                                      const ToolInvocationContext& context) {
    if (context.policy) {
        return std::unexpected("Network policy: web.run cannot be constrained by a network policy.");
    }
    const auto metadata = detail::metadata_for(context);
    if (!metadata.has_value() || !metadata->credential_source
        || !is_codex_backend(metadata->base_url) || !metadata->client_identity_source) {
        return std::unexpected("web.run needs the active ChatGPT (Codex) sign-in.");
    }
    const std::string model = !context.model_name.empty() ? context.model_name : metadata->default_model;
    if (model.empty()) return std::unexpected("web.run requires an active model.");

    const auto body = post_openai(
        *metadata, context, model, codex_search_url(metadata->base_url),
        codex_web_run_request_json(request, model, request_id_for(context)),
        true, kCodexTimeoutMs, "web.run");
    if (!body) return std::unexpected(body.error());
    return parse_codex_web_run_response(*body);
}

} // namespace core::tools::web
