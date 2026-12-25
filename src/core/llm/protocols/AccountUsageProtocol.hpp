#pragma once

#include "../AccountUsageSource.hpp"
#include "ApiProtocol.hpp"

#include <concepts>
#include <memory>
#include <utility>

namespace core::llm::protocols {

/**
 * A wire whose chat responses carry no plan state, so the account's quota is
 * read from an IAccountUsageSource beside each request: started with the
 * request headers, merged into the response's rate-limit reading after the
 * reply, and read alone when a status refresh asks.
 *
 * A clone must share the source, never a reading: build it from
 * `usage_source()`.
 */
template <std::derived_from<ApiProtocolBase> Base>
class AccountUsageProtocol : public Base {
public:
    template <class... BaseArgs>
    explicit AccountUsageProtocol(std::shared_ptr<IAccountUsageSource> usage, BaseArgs&&... args)
        : Base(std::forward<BaseArgs>(args)...), usage_(std::move(usage)) {}

    void prepare_headers(cpr::Header& headers,
                         const ChatRequest& request,
                         std::string_view base_url) override {
        Base::prepare_headers(headers, request, base_url);
        usage_.start(base_url, headers);
    }

    void on_response(const HttpResponse& response) override {
        Base::on_response(response);
        rate_limit_ = Base::last_rate_limit();
    }

    void enrich_rate_limit(std::string_view base_url,
                           const cpr::Header& request_headers,
                           const HttpResponse& response) override {
        Base::enrich_rate_limit(base_url, request_headers, response);
        usage_.merge_into(rate_limit_, base_url, request_headers);
    }

    [[nodiscard]] QuotaReading refresh_rate_limit(std::string_view base_url,
                                                  const cpr::Header& request_headers,
                                                  std::string_view /*model*/) override {
        return usage_.refresh(rate_limit_, base_url, request_headers);
    }

    [[nodiscard]] RateLimitInfo last_rate_limit() const noexcept override { return rate_limit_; }

protected:
    [[nodiscard]] const std::shared_ptr<IAccountUsageSource>& usage_source() const noexcept {
        return usage_.source();
    }

private:
    AccountUsageReading usage_;
    RateLimitInfo rate_limit_;
};

} // namespace core::llm::protocols
