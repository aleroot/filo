#pragma once

#include "ModelCatalogSelector.hpp"
#include "transport/StreamResilience.hpp"
#include "../auth/ICredentialSource.hpp"
#include "../config/ConfigManager.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace core::llm {

class IProviderClientIdentitySource;

/**
 * The configuration of one HTTP endpoint, fixed when its provider is made.
 *
 * The provider owns it; the parts that work for the provider (its model
 * cards, a stream exchange) borrow it.
 */
struct HttpEndpoint {
    /// Root URL without a trailing slash.
    std::string base_url;
    std::shared_ptr<core::auth::ICredentialSource> credentials;
    /// The model a request that names none is served by; empty lets the
    /// catalog selector choose.
    std::string default_model;
    core::config::ApiType api_type = core::config::ApiType::Unknown;
    std::string provider_name;
    /// The configured service the provider stands for, when it differs from
    /// the provider's name.
    std::string service_id;
    std::shared_ptr<IProviderClientIdentitySource> client_identity_source;
    std::shared_ptr<const IModelCatalogSelector> catalog_selector;
    /// A default (empty) policy defers to the protocol's own.
    transport::HttpStreamResiliencePolicy transport;
    /// The configured working limit of the context window; unset lets the
    /// model card decide.
    std::optional<int32_t> context_window_limit;

    /// The key the endpoint's catalog snapshot is stored under.
    [[nodiscard]] std::string_view catalog_key() const noexcept {
        return service_id.empty() ? std::string_view(provider_name) : std::string_view(service_id);
    }
    /// The identity a continuation item belongs to, so another provider or
    /// endpoint never replays it.
    [[nodiscard]] std::string continuation_service() const {
        return provider_name + "|" + base_url;
    }
};

} // namespace core::llm
