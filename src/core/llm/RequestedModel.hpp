#pragma once

#include "../config/ModelChain.hpp"

#include <expected>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace core::config {
struct AppConfig;
}

namespace core::llm {

class LLMProvider;

/// One provider a requested model may run on, and the models it lists.
struct ServedModels {
    struct Model {
        std::string id;
        std::string name = {};
    };

    std::string provider;
    std::vector<Model> models = {};
    /// The provider itself listed them. Otherwise they are the ones Filo
    /// knows of, and it may serve others.
    bool listed_by_provider = false;
};

/// The provider and model a caller names for one piece of work, as written.
struct ModelRequest {
    std::string provider = {};
    std::string model = {};

    [[nodiscard]] bool empty() const noexcept { return provider.empty() && model.empty(); }
};

/// Finds @p request.model among @p served. Only a full id matches (in any
/// letter case): a short name such as "opus" is answered with the ids it may
/// mean, so the caller picks one instead of an alias picking an older model.
/// An id several providers serve runs on the conversation's, else the caller
/// has to name the provider. With @p request.provider set, @p served is that
/// provider alone; one that did not list its models takes an id that
/// resembles none of the known ones as written.
[[nodiscard]] std::expected<core::config::ModelChoice, std::string> match_requested_model(
    const ModelRequest& request,
    std::span<const ServedModels> served,
    core::config::ConversationModel conversation);

/// The exact provider and model @p request names, checked against the
/// catalogs of the configured providers that are signed in. Waits a few
/// seconds at most for catalogs not fetched yet. @p request is not empty.
[[nodiscard]] std::expected<core::config::ModelChoice, std::string> resolve_requested_model(
    const core::config::AppConfig& config,
    const ModelRequest& request,
    core::config::ConversationModel conversation,
    const std::shared_ptr<LLMProvider>& conversation_provider);

} // namespace core::llm
