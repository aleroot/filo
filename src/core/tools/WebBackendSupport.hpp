#pragma once

#include "WebAccess.hpp"

#include "../llm/LLMProvider.hpp"
#include "../utils/AsciiUtils.hpp"
#include "../utils/JsonUtils.hpp"
#include "../utils/JsonWriter.hpp"
#include "../utils/StringUtils.hpp"

#include <cpr/cpr.h>
#include <simdjson.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace core::tools::web::detail {

[[nodiscard]] inline std::optional<core::llm::ProviderMetadata>
metadata_for(const ToolInvocationContext& context) {
    if (!context.provider) return std::nullopt;
    return context.provider->metadata();
}

[[nodiscard]] inline std::string append_path(std::string base_url,
                                             std::string_view suffix) {
    base_url = core::utils::str::trim_trailing_slashes(base_url);
    base_url += suffix;
    return base_url;
}

inline void add_hit_if_present(SearchResponse& response, SearchHit hit) {
    if (hit.url.empty() && hit.title.empty() && hit.snippet.empty() && hit.content.empty()) {
        return;
    }
    if (!hit.url.empty()) {
        const auto duplicate = std::ranges::any_of(
            response.results,
            [&](const SearchHit& existing) { return existing.url == hit.url; });
        if (duplicate) return;
    }
    response.results.push_back(std::move(hit));
}

inline void parse_search_hit_object(SearchResponse& response,
                                    const simdjson::dom::object& object) {
    SearchHit hit{
        .title = core::utils::json::first_string_field_or_empty(object, {"title", "name"}),
        .url = core::utils::json::first_string_field_or_empty(object, {"url", "link", "source_url"}),
        .snippet = core::utils::json::first_string_field_or_empty(
            object, {"snippet", "summary", "description", "cited_text"}),
        .content = core::utils::json::first_string_field_or_empty(
            object, {"content", "markdown", "text"}),
    };
    add_hit_if_present(response, std::move(hit));
}

[[nodiscard]] inline std::optional<std::string> find_header_case_insensitive(
    const cpr::Header& headers,
    std::string_view name) {
    for (const auto& [key, value] : headers) {
        if (core::utils::ascii::iequals(key, name)) {
            return value;
        }
    }
    return std::nullopt;
}

// Host form of a search-filter entry. OpenAI and xAI both want a bare domain;
// models often pass a full URL.
[[nodiscard]] inline std::string normalize_search_domain(std::string_view value) {
    std::string domain = core::utils::str::trim_ascii_copy(value);
    if (domain.empty()) return {};

    const std::string lowered = core::utils::str::to_lower_ascii_copy(domain);
    if (lowered.starts_with("http://")) {
        domain.erase(0, std::string("http://").size());
    } else if (lowered.starts_with("https://")) {
        domain.erase(0, std::string("https://").size());
    }

    // The authority ends at the path: an `@` after it is not user info.
    if (const std::size_t end = domain.find_first_of("/?#"); end != std::string::npos) {
        domain.resize(end);
    }
    if (const std::size_t at = domain.rfind('@'); at != std::string::npos) {
        domain.erase(0, at + 1);
    }
    if (!domain.empty() && domain.front() == '[') {
        if (const std::size_t close = domain.find(']'); close != std::string::npos) {
            domain.resize(close + 1);
        }
    } else if (const std::size_t port = domain.find(':'); port != std::string::npos) {
        domain.resize(port);
    }
    while (!domain.empty() && domain.back() == '.') {
        domain.pop_back();
    }
    return core::utils::str::to_lower_ascii_copy(domain);
}

/// The host form of each filter entry, empty entries dropped.
[[nodiscard]] inline std::vector<std::string>
normalized_search_domains(const std::vector<std::string>& values) {
    std::vector<std::string> out;
    for (const auto& value : values) {
        if (auto domain = normalize_search_domain(value); !domain.empty()) {
            out.push_back(std::move(domain));
        }
    }
    return out;
}

/// Whether @p host is @p domain or one of its subdomains (both lower case).
[[nodiscard]] inline bool host_matches_domain(std::string_view host, std::string_view domain) {
    if (domain.empty()) return false;
    if (host == domain) return true;
    return host.size() > domain.size()
        && host.ends_with(domain)
        && host[host.size() - domain.size() - 1] == '.';
}

/// Whether a hit at @p url survives @p filters: its host is under an allowed
/// domain (when any is given) and under no blocked one.
[[nodiscard]] inline bool passes_domain_filters(std::string_view url, const DomainFilters& filters) {
    const auto host = normalize_search_domain(url);
    // A hit with no host cannot be shown to pass any filter.
    if (host.empty()) return filters.allowed_domains.empty() && filters.blocked_domains.empty();
    const auto under = [&](const std::vector<std::string>& domains) {
        return std::ranges::any_of(normalized_search_domains(domains), [&](const std::string& domain) {
            return host_matches_domain(host, domain);
        });
    };
    if (!filters.allowed_domains.empty() && !under(filters.allowed_domains)) return false;
    return !under(filters.blocked_domains);
}

/// @p request for a backend without domain filters: the filters become
/// search operators in the query (`(site:a OR site:b) -site:c`), which steer
/// the results, and leave the request; filter_hits_by_domain then enforces
/// them on what comes back.
[[nodiscard]] inline SearchRequest with_site_operators(const SearchRequest& request) {
    SearchRequest out = request;
    out.domains = {};
    const auto allowed = normalized_search_domains(request.domains.allowed_domains);
    for (std::size_t i = 0; i < allowed.size(); ++i) {
        out.query += i == 0 ? " (" : " OR ";
        out.query += "site:" + allowed[i];
        if (i + 1 == allowed.size()) out.query += ')';
    }
    for (const auto& blocked : normalized_search_domains(request.domains.blocked_domains)) {
        out.query += " -site:" + blocked;
    }
    return out;
}

/// Drops the hits of @p response that @p filters exclude. The provider's
/// answer is dropped with them when any went, or when no hit is left to
/// vouch for it: it may summarize an excluded page, and nothing in it says
/// which.
inline void filter_hits_by_domain(SearchResponse& response, const DomainFilters& filters) {
    if (filters.allowed_domains.empty() && filters.blocked_domains.empty()) return;
    const auto removed = std::erase_if(response.results, [&](const SearchHit& hit) {
        return !passes_domain_filters(hit.url, filters);
    });
    if (removed > 0 || response.results.empty()) response.answer.clear();
}

/// A search backend whose endpoint has no domain filters: the filters steer
/// its query as search operators and are enforced on the hits it returns.
/// Wrapping a backend this way keeps the backend about its endpoint alone.
class ClientSideDomainFilters final : public IWebSearchBackend {
public:
    explicit ClientSideDomainFilters(std::shared_ptr<IWebSearchBackend> inner)
        : inner_(std::move(inner)) {}

    [[nodiscard]] std::string_view name() const noexcept override { return inner_->name(); }
    [[nodiscard]] bool supports(const ToolInvocationContext& context) const override {
        return inner_->supports(context);
    }
    [[nodiscard]] std::expected<SearchResponse, std::string>
    search(const SearchRequest& request, const ToolInvocationContext& context) const override {
        const bool filtered = !request.domains.allowed_domains.empty()
            || !request.domains.blocked_domains.empty();
        if (!filtered) return inner_->search(request, context);
        // Ask for more than the limit: the filter checks every source the
        // answer may draw on, and the hits it drops leave room for others.
        auto sent = with_site_operators(request);
        sent.limit = std::min(std::max(request.limit, kDefaultFilteredLimit) * 2, kMaxFilteredLimit);
        auto response = inner_->search(sent, context);
        if (!response) return response;
        filter_hits_by_domain(*response, request.domains);
        if (request.limit > 0 && response->results.size() > static_cast<std::size_t>(request.limit)) {
            response->results.resize(static_cast<std::size_t>(request.limit));
        }
        return response;
    }

private:
    static constexpr int kDefaultFilteredLimit = 5;
    static constexpr int kMaxFilteredLimit = 20;
    std::shared_ptr<IWebSearchBackend> inner_;
};

template <std::ranges::input_range Values>
inline void write_string_array(core::utils::JsonWriter& writer,
                               std::string_view key,
                               const Values& values) {
    writer.key(key);
    {
        auto _array = writer.array();
        bool first = true;
        for (const auto& value : values) {
            if (!first) writer.comma();
            first = false;
            writer.str(value);
        }
    }
}

} // namespace core::tools::web::detail
