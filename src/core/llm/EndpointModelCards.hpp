#pragma once

#include "HttpEndpoint.hpp"
#include "ModelCatalogDiscovery.hpp"
#include "ModelMetadata.hpp"
#include "ModelRegistry.hpp"

#include <memory>
#include <mutex>
#include <optional>
#include <set>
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
    /// Borrows @p endpoint and @p protocol, which name models and set the
    /// wire's defaults; both must outlive this object.
    EndpointModelCards(const HttpEndpoint& endpoint, const protocols::ApiProtocolBase* protocol);

    EndpointModelCards(const EndpointModelCards&) = delete("borrows its provider's endpoint");
    EndpointModelCards& operator=(const EndpointModelCards&) = delete("borrows its provider's endpoint");

    /// The id the catalog knows @p model by; empty means the default model.
    [[nodiscard]] std::string card_model(std::string_view model) const;
    /// The default model: the configured one, else the selector's choice
    /// from the catalog and the registry. Throws when neither offers one.
    [[nodiscard]] std::string default_model() const;

    void discover(const ModelCatalogDiscoveryOptions& options) const;
    /// Waits briefly for a catalog that has never answered, or that does not
    /// know @p model yet; a model it does not list forces one refresh only.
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

    const HttpEndpoint& endpoint_;
    const protocols::ApiProtocolBase* protocol_;
    /// Models a refreshed catalog was already asked about and did not list.
    mutable std::mutex unlisted_mutex_;
    mutable std::set<std::string, std::less<>> unlisted_;
};

} // namespace core::llm
