#pragma once

#include "ModelCatalogDiscovery.hpp"
#include "ModelCatalogSelector.hpp"
#include "ModelMetadata.hpp"
#include "ModelRegistry.hpp"
#include "../auth/ICredentialSource.hpp"
#include "../config/ConfigManager.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace core::llm {

struct ChatRequest;

namespace protocols {
class ApiProtocolBase;
}

/**
 * What one endpoint knows about the models it serves.
 *
 * The endpoint's live catalog comes first, Filo's registry second, and a
 * configured context window replaces the one a card publishes. Discovery is
 * scoped to the endpoint: a model one endpoint lists never rewrites the
 * registry card another endpoint serves, so whatever a serializer must honor
 * is projected onto the request instead (project()).
 *
 * ensure(), resolved(), served(), reasoning_profile(), declares_tools() and
 * project() take a card id (card_model()); the others take the id a caller
 * names.
 */
class EndpointModelCards {
public:
    struct Endpoint {
        std::string catalog_key;
        std::string provider_name;
        core::config::ApiType api_type = core::config::ApiType::Unknown;
        std::string base_url;
        std::string default_model;
        std::shared_ptr<core::auth::ICredentialSource> credentials;
        std::shared_ptr<const IModelCatalogSelector> selector;
        std::optional<int32_t> context_window_limit;
    };

    /// @p protocol names models and sets the wire's defaults; it must outlive
    /// this object.
    EndpointModelCards(Endpoint endpoint, const protocols::ApiProtocolBase* protocol);

    [[nodiscard]] std::string_view catalog_key() const noexcept { return endpoint_.catalog_key; }

    /// The id the catalog knows @p model by; empty means the default model.
    [[nodiscard]] std::string card_model(std::string_view model) const;
    /// The default model: the configured one, else the selector's choice
    /// from the catalog and the registry. Throws when neither offers one.
    [[nodiscard]] std::string default_model() const;

    void discover(const ModelCatalogDiscoveryOptions& options) const;
    /// Waits briefly for a catalog that has never answered, or that does not
    /// know @p model yet.
    void ensure(std::string_view model) const;

    /// Catalog card over registry card, with the configured window.
    [[nodiscard]] std::optional<ModelInfo> resolved(std::string_view model) const;
    /// The endpoint's own card only, with the configured window.
    [[nodiscard]] std::optional<ModelInfo> served(std::string_view model) const;
    /// The endpoint's own card as published.
    [[nodiscard]] std::optional<ModelInfo> catalog_card(std::string_view model) const;
    [[nodiscard]] std::optional<ModelReasoningProfile> reasoning_profile(std::string_view model) const;
    /// Whether the endpoint takes tool changes as conversation items;
    /// nullopt while its catalog does not know the model.
    [[nodiscard]] std::optional<bool> declares_tools(std::string_view model) const noexcept;

    [[nodiscard]] int context_window(std::string_view model) const noexcept;
    [[nodiscard]] int usable_context_percent(std::string_view model) const noexcept;
    [[nodiscard]] std::optional<int> auto_compaction_limit(std::string_view model) const noexcept;
    [[nodiscard]] std::string default_effort(std::string_view model) const noexcept;

    /// Copies what the endpoint's card says about @p model onto @p request.
    void project(ChatRequest& request, std::string_view model) const;

private:
    [[nodiscard]] std::string normalized(std::string_view model) const;
    [[nodiscard]] ResolvedModelMetadata metadata(
        std::string_view model, std::shared_ptr<const ModelInfo> registry_model) const;
    [[nodiscard]] std::optional<ModelInfo> with_configured_window(std::optional<ModelInfo> info) const;

    Endpoint endpoint_;
    const protocols::ApiProtocolBase* protocol_;
};

} // namespace core::llm
