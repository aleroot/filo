#include "Reviewer.hpp"

#include "Prompt.hpp"

#include "../agent/Agent.hpp"
#include "../llm/ProviderFactory.hpp"
#include "../llm/ProviderManager.hpp"
#include "../llm/routing/ModelChainHealth.hpp"
#include "../utils/StringUtils.hpp"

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

core::config::ModelChain reviewer_chain(const core::config::AppConfig& config,
                                        std::string_view session_provider,
                                        std::string_view session_model,
                                        const core::config::CandidateCheck& unavailable) {
    auto chain = core::config::resolve_model_chain(
        config, kReviewerProfile, core::config::model_preference(config, kReviewerProfile),
        {.provider = session_provider, .model = session_model}, unavailable);
    // A conversation whose provider has no name still reviews on its own
    // provider instance (acquire_reviewer matches it by that empty name).
    if (chain.first_usable() == nullptr) {
        chain.candidates.push_back(core::config::ModelCandidate{
            .provider = std::string(session_provider),
            .model = std::string(session_model),
            .conversation = true,
        });
    }
    return chain;
}

ReviewerSelection selection_of(const core::config::ModelCandidate& candidate) {
    return ReviewerSelection{
        .provider = candidate.provider,
        .model = candidate.model,
        .effort = candidate.reasoning_effort.value_or(std::string(kReviewEffort)),
    };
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

std::expected<Reviewer, std::string> acquire_reviewer(const core::agent::Agent& session_agent,
                                                      const core::config::ModelCandidate& candidate) {
    const std::string session_provider = session_agent.get_active_provider_name();
    Reviewer reviewer{
        .provider = {},
        .selection = selection_of(candidate),
        .label = {},
    };
    reviewer.label = reviewer_label(reviewer.selection, session_provider,
                                    session_agent.get_active_model_name());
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
        const auto& config = core::config::ConfigManager::get_instance().get_config();
        if (const auto it = config.providers.find(name); it != config.providers.end()) {
            reviewer.provider = core::llm::ProviderFactory::create_provider(name, it->second);
        }
    }
    if (!reviewer.provider) {
        return std::unexpected(std::format("Review provider '{}' is not available.", name));
    }
    return reviewer;
}

std::expected<Reviewer, std::string> resolve_reviewer(const core::agent::Agent& session_agent) {
    const auto chain = reviewer_chain(core::config::ConfigManager::get_instance().get_config(),
                                      session_agent.get_active_provider_name(),
                                      session_agent.get_active_model_name(),
                                      core::llm::routing::model_chain_cooldowns());
    std::string reasons;
    for (const auto& candidate : chain.candidates) {
        const std::expected<Reviewer, std::string> reviewer = candidate.usable()
            ? acquire_reviewer(session_agent, candidate)
            : std::unexpected(candidate.problem);
        if (reviewer) return reviewer;
        core::utils::str::append_separated(reasons, reviewer.error(), " ");
    }
    return std::unexpected(reasons.empty() ? std::string("review requires an active provider") : reasons);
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
