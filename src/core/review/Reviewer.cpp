#include "Reviewer.hpp"

#include "Prompt.hpp"

#include "../agent/Agent.hpp"
#include "../llm/SideRequest.hpp"
#include "../llm/routing/ModelChainHealth.hpp"
#include "../utils/StringUtils.hpp"

#include <exception>
#include <format>
#include <utility>

namespace core::review {

ReviewedConversation reviewed_conversation(const core::agent::Agent& session_agent) {
    auto context = session_agent.session_context_snapshot();
    if (!context.conversation_provider.empty() && !context.conversation_model.empty()) {
        return {std::move(context.conversation_provider), std::move(context.conversation_model)};
    }
    return {session_agent.get_active_provider_name(), session_agent.get_active_model_name()};
}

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

core::config::ModelChain requested_reviewer(const core::config::AppConfig& config,
                                            const core::config::ModelChoice& requested,
                                            std::string_view session_provider,
                                            std::string_view session_model) {
    return {.candidates = {core::config::ModelCandidate{
        .provider = requested.provider,
        .model = requested.model,
        .reasoning_effort = core::config::model_preference(config, kReviewerProfile).primary.reasoning_effort,
        .conversation = requested.provider == session_provider && requested.model == session_model,
    }}};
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
    // The review's own instance: a review turn that went quiet keeps running
    // while the conversation's next request starts, so the two must not
    // share one.
    auto provider = core::llm::side_request_provider(
        reviewer.selection.provider, session_agent.get_provider(), session_provider);
    if (!provider) {
        return std::unexpected(std::format("Review provider '{}' is not available.",
                                           reviewer.selection.provider));
    }
    reviewer.provider = std::move(*provider);
    return reviewer;
}

std::expected<Reviewer, std::string> resolve_reviewer(const core::agent::Agent& session_agent) {
    const auto conversation = reviewed_conversation(session_agent);
    const auto chain = reviewer_chain(core::config::ConfigManager::get_instance().get_config(),
                                      conversation.provider, conversation.model,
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
        .provider = core::llm::parallel_instance(session_agent.get_provider()),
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
