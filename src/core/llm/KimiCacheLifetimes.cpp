#include "KimiCacheLifetimes.hpp"
#include "KimiAccountHttp.hpp"
#include "core/utils/DetachedWorkTracker.hpp"

#include <simdjson.h>

#include <cstdint>
#include <thread>
#include <utility>

namespace core::llm {
namespace {

constexpr std::string_view kDocument = "estimated_cache_duration";
constexpr std::chrono::seconds kLongestLifetime = std::chrono::hours{24};

std::optional<KimiCacheLifetimeTable> fetch_table(std::string_view base_url,
                                                  const cpr::Header& request_headers) {
    return parse_kimi_cache_lifetimes(read_kimi_account_document(
        base_url, "/client_configs", request_headers,
        R"({"name":"estimated_cache_duration"})"));
}

} // namespace

std::optional<KimiCacheLifetimeTable> parse_kimi_cache_lifetimes(std::string_view body) {
    simdjson::dom::parser parser;
    const simdjson::padded_string padded(body);
    simdjson::dom::element doc;
    std::string_view name;
    std::int64_t version = 0;
    simdjson::dom::object models;
    if (parser.parse(padded).get(doc) != simdjson::SUCCESS
        || doc["name"].get(name) != simdjson::SUCCESS || name != kDocument
        || doc["config"]["version"].get(version) != simdjson::SUCCESS || version != 1
        || doc["config"]["config"].get(models) != simdjson::SUCCESS) {
        return std::nullopt;
    }
    KimiCacheLifetimeTable table;
    for (const auto& [model, rule] : models) {
        double seconds = 0;
        if (rule["cache_duration"].get(seconds) != simdjson::SUCCESS) continue;
        if (!(seconds >= 1.0) || seconds > static_cast<double>(kLongestLifetime.count())) continue;
        table.emplace(model, std::chrono::seconds{static_cast<std::int64_t>(seconds)});
    }
    if (table.empty()) return std::nullopt;
    return table;
}

KimiCacheLifetimes::KimiCacheLifetimes(Fetcher fetcher)
    : fetcher_(fetcher ? std::move(fetcher) : Fetcher{fetch_table}) {}

void KimiCacheLifetimes::refresh_in_background(std::string_view base_url,
                                               const cpr::Header& request_headers) noexcept {
    using Clock = std::chrono::steady_clock;
    try {
        {
            std::lock_guard lock(mutex_);
            if (Clock::now() < next_read_) return;
            next_read_ = Clock::now() + std::chrono::minutes{10};
        }
        std::thread(core::utils::DetachedWorkTracker::track(
            [self = shared_from_this(), base = std::string(base_url), request_headers] {
            try {
                auto table = self->fetcher_(base, request_headers);
                if (!table) return;
                std::lock_guard lock(self->mutex_);
                self->table_ = std::move(*table);
                self->next_read_ = Clock::now() + std::chrono::hours{24};
            } catch (...) { /* The previous table stands. */ }
        })).detach();
    } catch (...) { /* A later request reads it. */ }
}

std::optional<std::chrono::seconds> KimiCacheLifetimes::find(std::string_view model) const {
    std::lock_guard lock(mutex_);
    const auto it = table_.find(model);
    if (it == table_.end()) return std::nullopt;
    return it->second;
}

} // namespace core::llm
