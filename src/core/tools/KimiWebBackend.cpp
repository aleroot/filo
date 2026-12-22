#include "WebBackendAdapters.hpp"

#include "WebBackendSupport.hpp"
#include "../auth/ICredentialSource.hpp"
#include "../auth/KimiOAuthFlow.hpp"
#include "../llm/KimiModelTraits.hpp"
#include "../utils/JsonWriter.hpp"
#include "../utils/UriUtils.hpp"

#include <cpr/cpr.h>
#include <simdjson.h>

#include <algorithm>
#include <format>
#include <memory>
#include <string>
#include <string_view>

namespace core::tools::web {

namespace {

constexpr int kSearchTimeoutMs = 60000;
constexpr int kPageReaderTimeoutMs = 30000;
constexpr std::size_t kMaxResponseBytes = 4 * 1024 * 1024;

[[nodiscard]] bool is_kimi_coding_endpoint(
    const core::llm::ProviderMetadata& metadata) {
    return metadata.api_type == core::config::ApiType::Kimi
        && core::llm::kimi_service_for_endpoint(metadata.base_url)
            == core::llm::KimiService::Code;
}

void add_auth_headers(cpr::Header& headers, const core::auth::AuthInfo& auth) {
    for (const auto& [key, value] : auth.headers) {
        headers[key] = value;
    }
}

[[nodiscard]] cpr::Header kimi_headers(const core::auth::AuthInfo& auth,
                                       std::string_view accept,
                                       std::string_view tool_call_id) {
    cpr::Header headers{
        {"Content-Type", "application/json"},
        {"Accept", std::string(accept)},
        {"User-Agent", core::auth::KimiOAuthFlow::getUserAgent()},
    };

    std::string device_id;
    if (const auto it = auth.properties.find("device_id");
        it != auth.properties.end()) {
        device_id = it->second;
    }
    for (const auto& [key, value] : core::auth::KimiOAuthFlow::getCommonHeaders(device_id)) {
        headers[key] = value;
    }
    add_auth_headers(headers, auth);
    if (!tool_call_id.empty()) {
        headers["X-Msh-Tool-Call-Id"] = std::string(tool_call_id);
    }
    return headers;
}

[[nodiscard]] bool serves_kimi_web(const ToolInvocationContext& context) {
    const auto metadata = detail::metadata_for(context);
    return metadata.has_value()
        && is_kimi_coding_endpoint(*metadata)
        && metadata->credential_source != nullptr;
}

/// POSTs @p body to one of the subscription's web services and returns the
/// response body. @p what names the service in errors.
[[nodiscard]] std::expected<std::string, std::string>
post_kimi(std::string_view what, std::string_view path, std::string body,
          std::string_view accept, int timeout_ms, const ToolInvocationContext& context) {
    const auto metadata = detail::metadata_for(context);
    if (!metadata.has_value() || !metadata->credential_source) {
        return std::unexpected(std::format(
            "{} requires an active HTTP provider with credentials.", what));
    }
    const auto cancelled = [&] {
        return context.cancellation_requested && context.cancellation_requested();
    };
    const auto auth = metadata->credential_source->get_auth();
    std::string received;
    const cpr::Response response = cpr::Post(
        cpr::Url{detail::append_path(metadata->base_url, path)},
        kimi_headers(auth, accept, context.tool_call_id),
        cpr::Body{std::move(body)},
        cpr::Timeout{timeout_ms},
        cpr::ProgressCallback{[&](cpr::cpr_pf_arg_t, cpr::cpr_pf_arg_t,
                                  cpr::cpr_pf_arg_t, cpr::cpr_pf_arg_t, intptr_t) {
            return !cancelled();
        }},
        cpr::WriteCallback{[&](std::string_view bytes, intptr_t) {
            if (bytes.size() > kMaxResponseBytes - received.size()) return false;
            received.append(bytes);
            return true;
        }});
    if (cancelled()) return std::unexpected(std::format("{} was cancelled.", what));
    if (response.error.code != cpr::ErrorCode::OK) {
        return std::unexpected(std::format("{} request failed: {}", what, response.error.message));
    }
    if (response.status_code < 200 || response.status_code >= 300) {
        return std::unexpected(std::format("{} failed with HTTP {}: {}", what,
                                           response.status_code, received.substr(0, 1000)));
    }
    return received;
}

/// kimi-code's body. The service ignores `limit` and `enable_page_crawling`.
[[nodiscard]] std::string search_payload(const SearchRequest& request) {
    core::utils::JsonWriter writer(512);
    {
        auto _root = writer.object();
        writer.kv_str("text_query", request.query).comma()
              .kv_str("search_mode", "links");
    }
    return std::move(writer).take();
}

void parse_search_array(SearchResponse& response, simdjson::dom::array array) {
    for (auto element : array) {
        simdjson::dom::object object;
        if (element.get_object().get(object) != simdjson::SUCCESS) continue;
        detail::parse_search_hit_object(response, object);
    }
}

void parse_results(SearchResponse& response, simdjson::dom::element doc) {
    simdjson::dom::array array;
    if (doc["search_results"].get_array().get(array) == simdjson::SUCCESS) {
        parse_search_array(response, array);
    }
    if (doc["results"].get_array().get(array) == simdjson::SUCCESS) {
        parse_search_array(response, array);
    }
    if (doc["data"].get_array().get(array) == simdjson::SUCCESS) {
        parse_search_array(response, array);
    }

    std::string_view answer;
    if (doc["answer"].get(answer) == simdjson::SUCCESS
        || doc["summary"].get(answer) == simdjson::SUCCESS) {
        response.answer = std::string(answer);
    }
}

class KimiWebSearchBackend final : public IWebSearchBackend {
public:
    [[nodiscard]] std::string_view name() const noexcept override {
        return "kimi-coding-search";
    }

    [[nodiscard]] bool supports(const ToolInvocationContext& context) const override {
        return serves_kimi_web(context);
    }

    [[nodiscard]] std::expected<SearchResponse, std::string>
    search(const SearchRequest& request,
           const ToolInvocationContext& context) const override {
        const auto body = post_kimi("Kimi search", "/search", search_payload(request),
                                    "application/json", kSearchTimeoutMs, context);
        if (!body) return std::unexpected(body.error());
        auto out = parse_kimi_web_search_response(*body, request);
        if (out) out->backend = std::string(name());
        return out;
    }
};

[[nodiscard]] std::expected<std::string, std::string>
read_page(std::string_view url, const ToolInvocationContext& context) {
    core::utils::JsonWriter writer(url.size() + 16);
    {
        auto _root = writer.object();
        writer.kv_str("url", url);
    }
    return post_kimi("Kimi page reader", "/fetch", std::move(writer).take(),
                     "text/markdown", kPageReaderTimeoutMs, context);
}

/// Pages read through the subscription's reader, which returns the main text
/// as Markdown without the navigation around it, and the text of a PDF.
///
/// The direct fetch still runs first: it applies the tool policy to every
/// redirect, knows the final URL, and returns JSON and plain text exactly,
/// which the reader rejects or reformats. What it returned stands when the
/// reader has nothing better.
class KimiWebFetchBackend final : public IWebFetchBackend {
public:
    KimiWebFetchBackend(std::shared_ptr<IWebFetchBackend> direct, KimiPageReader reader)
        : direct_(std::move(direct)), reader_(std::move(reader)) {}

    [[nodiscard]] std::string_view name() const noexcept override {
        return "kimi-coding-fetch";
    }

    [[nodiscard]] bool supports(const ToolInvocationContext& context) const override {
        return serves_kimi_web(context);
    }

    [[nodiscard]] std::expected<FetchResponse, std::string>
    fetch(const FetchRequest& request,
          const ToolInvocationContext& context) const override {
        auto page = direct_->fetch(request, context);
        if (!page || !is_document(page->content_type)
            || !core::utils::uri::is_public_http_url(page->final_url)) {
            return page;
        }
        auto text = reader_(page->final_url, context);
        if (!text || core::utils::str::trim_ascii_view(*text).empty()) return page;
        page->text = std::move(*text);
        page->content_type = "text/markdown";
        page->truncated = false;
        return page;
    }

private:
    [[nodiscard]] static bool is_document(std::string_view content_type) {
        return core::utils::str::contains_case_insensitive(content_type, "text/html")
            || core::utils::str::contains_case_insensitive(content_type, "application/xhtml")
            || core::utils::str::contains_case_insensitive(content_type, "application/pdf");
    }

    std::shared_ptr<IWebFetchBackend> direct_;
    KimiPageReader reader_;
};

} // namespace

std::expected<SearchResponse, std::string>
parse_kimi_web_search_response(std::string_view body, const SearchRequest& request) {
    simdjson::dom::parser parser;
    const simdjson::padded_string padded(body);
    simdjson::dom::element doc;
    if (parser.parse(padded).get(doc) != simdjson::SUCCESS) {
        return std::unexpected("Kimi search response was not valid JSON.");
    }
    SearchResponse out;
    parse_results(out, doc);
    // The service sends about twenty hits whatever was asked, each with page
    // text that repeats its snippet.
    if (request.limit > 0 && out.results.size() > static_cast<std::size_t>(request.limit)) {
        out.results.resize(static_cast<std::size_t>(request.limit));
    }
    if (!request.include_page_content) {
        for (auto& hit : out.results) {
            if (!hit.snippet.empty()) hit.content.clear();
        }
    }
    return out;
}

std::shared_ptr<IWebSearchBackend> make_kimi_web_search_backend() {
    // The endpoint has no domain filters.
    return std::make_shared<detail::ClientSideDomainFilters>(std::make_shared<KimiWebSearchBackend>());
}

std::shared_ptr<IWebFetchBackend> make_kimi_web_fetch_backend(
    std::shared_ptr<IWebFetchBackend> direct, KimiPageReader reader) {
    return std::make_shared<KimiWebFetchBackend>(
        std::move(direct), reader ? std::move(reader) : KimiPageReader{read_page});
}

} // namespace core::tools::web
