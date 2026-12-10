#include "Reviewer.hpp"

#include "Prompt.hpp"

#include "../agent/Agent.hpp"
#include "../llm/ProviderFactory.hpp"
#include "../llm/ProviderManager.hpp"

#include <exception>
#include <format>
#include <utility>

namespace core::review {
namespace {

// The review's own instance of the conversation's provider. A provider
// instance carries one request's state (its cancel flag, the response in
// flight, a WebSocket); a review turn that went quiet keeps running while the
// conversation's next request starts, so the two must not share it. A
// provider that cannot fork serves its requests one at a time anyway.
[[nodiscard]] std::shared_ptr<core::llm::LLMProvider>
own_instance(std::shared_ptr<core::llm::LLMProvider> provider) {
    if (!provider) return provider;
    if (auto fork = provider->fork_for_parallel_request()) return fork;
    return provider;
}

} // namespace

std::expected<ReviewerSelection, std::string>
select_reviewer(const core::config::AppConfig& config,
                std::string_view session_provider,
                std::string_view session_model) {
    std::string provider;
    std::string model;
    std::string effort = std::string(kReviewEffort);
    if (const auto it = config.subagents.find(std::string(kReviewerProfile));
        it != config.subagents.end()) {
        provider = it->second.provider;
        model = it->second.model;
        effort = it->second.reasoning_effort.value_or(effort);
    }
    const bool other_provider = !provider.empty() && provider != session_provider;
    if (provider.empty()) provider = std::string(session_provider);
    if (model.empty()) {
        if (!other_provider) {
            model = std::string(session_model);
        } else if (const auto it = config.providers.find(provider);
                   it != config.providers.end()) {
            model = it->second.model;
        }
    }
    if (model.empty() && other_provider) {
        return std::unexpected(std::format(
            "Review provider '{}' has no model; set subagents.{}.model.",
            provider, kReviewerProfile));
    }
    return ReviewerSelection{std::move(provider), std::move(model), std::move(effort)};
}

std::string reviewer_label(const ReviewerSelection& reviewer,
                           std::string_view session_provider,
                           std::string_view session_model) {
    if (reviewer.provider != session_provider) {
        return std::format("{} · {}", reviewer.provider, reviewer.model);
    }
    if (reviewer.model != session_model) return reviewer.model;
    return {};
}

std::expected<Reviewer, std::string> resolve_reviewer(const core::agent::Agent& session_agent) {
    const auto& config = core::config::ConfigManager::get_instance().get_config();
    const std::string session_provider = session_agent.get_active_provider_name();
    const std::string session_model = session_agent.get_active_model_name();
    auto selection = select_reviewer(config, session_provider, session_model);
    if (!selection) return std::unexpected(selection.error());

    Reviewer reviewer{
        .provider = {},
        .selection = std::move(*selection),
        .label = {},
    };
    reviewer.label = reviewer_label(reviewer.selection, session_provider, session_model);
    if (reviewer.selection.provider == session_provider) {
        reviewer.provider = own_instance(session_agent.get_provider());
        return reviewer;
    }

    // A different provider gets its own instance, so the review's requests
    // never share a connection or turn state with the conversation's.
    const std::string& name = reviewer.selection.provider;
    try {
        auto shared = core::llm::ProviderManager::get_instance().get_provider(name);
        if (shared) {
            reviewer.provider = shared->fork_for_parallel_request();
            if (!reviewer.provider) reviewer.provider = std::move(shared);
        }
    } catch (const std::exception&) {
    }
    if (!reviewer.provider) {
        if (const auto it = config.providers.find(name); it != config.providers.end()) {
            reviewer.provider = core::llm::ProviderFactory::create_provider(name, it->second);
        }
    }
    if (!reviewer.provider) {
        return std::unexpected(std::format("Review provider '{}' is not available.", name));
    }
    return reviewer;
}

Reviewer conversation_reviewer(const core::agent::Agent& session_agent) {
    return Reviewer{
        .provider = own_instance(session_agent.get_provider()),
        .selection = ReviewerSelection{
            .provider = session_agent.get_active_provider_name(),
            .model = session_agent.get_active_model_name(),
        },
        .label = {},
    };
}

std::shared_ptr<core::agent::Agent>
make_review_agent(const core::agent::Agent& session_agent, const Reviewer& reviewer) {
    auto agent = session_agent.make_isolated_agent(reviewer.provider);
    if (!agent) return agent;
    if (!reviewer.label.empty()) {
        agent->set_active_provider_name(reviewer.selection.provider);
        agent->set_active_model(reviewer.selection.model);
    }
    // Every review unit is handed its exact input: the patch, the rubric and
    // the project's steering. The conversation's recalled memories (~24k
    // chars), the memory-capture rules (the reviewer has no memory tool) and
    // the repository snapshot (git status + tree, ~9k chars) made up most of
    // the ~14k tokens of fixed input measured on every reviewer turn.
    //
    // The conversation's doctrine (Filo's working rules, or a model's own
    // agent prompt: 23 KB of permissions, plugins and skills for gpt) is
    // replaced by the reviewer's: the rubric and the answer schema, the same
    // for every unit, so each request opens on a cached prefix. Project
    // steering reaches the reviewer through the review prompt, scoped to the
    // unit's paths, so the session's own copy is left out.
    agent->update_session_context([](core::context::SessionContext& context) {
        context.memory_policy = core::memory::MemoryThreadPolicy{
            .use_memories = false,
            .generate_memories = false,
            .curate_skills = false,
        };
        context.include_project_facts = false;
        context.include_project_context = false;
        context.runtime_instructions = std::string(review_system_prompt());
    });
    return agent;
}

} // namespace core::review
