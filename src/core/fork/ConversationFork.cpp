#include "ConversationFork.hpp"

#include "core/agent/RepositoryContextMessage.hpp"
#include "core/session/SessionHandoff.hpp"
#include "core/utils/StringUtils.hpp"

#include <algorithm>
#include <unordered_set>
#include <utility>

namespace core::fork {

namespace {

[[nodiscard]] core::llm::Message without_turn_changes(core::llm::Message message) {
    message.turn_changes = {};
    return message;
}

/// The user's messages and the final answers (codex-rs
/// keep_forked_rollout_item): what was asked and what came of it, without
/// the work in between.
[[nodiscard]] std::vector<core::llm::Message> answers_of(
    std::span<const core::llm::Message> history) {
    std::vector<core::llm::Message> kept;
    kept.reserve(history.size());
    for (const auto& message : history) {
        if (message.role == "user") {
            core::llm::Message copy{.role = "user", .content = message.content};
            // The name marks what a user message is, such as the repository
            // snapshot, for every reader that treats it specially.
            copy.name = message.name;
            copy.content_parts = message.content_parts;
            copy.input_text = message.input_text;
            copy.synthetic = message.synthetic;
            kept.push_back(std::move(copy));
        } else if (message.role == "assistant" && message.tool_calls.empty()
                   && !core::utils::str::trim_ascii_copy(message.content).empty()) {
            kept.push_back(core::llm::Message{.role = "assistant", .content = message.content});
        }
    }
    return kept;
}

/// A fork that works in another directory captures its own repository
/// snapshot on its first turn, rather than an update measured against the
/// parent's checkout.
void forget_repository_state(std::vector<core::llm::Message>& messages) {
    for (auto& message : messages) {
        if (core::agent::is_repository_context_message(message)) message.input_text.clear();
    }
}

} // namespace

std::vector<core::llm::Message> inherit(std::span<const core::llm::Message> history,
                                        Inheritance inheritance) {
    switch (inheritance) {
        case Inheritance::full: {
            std::vector<core::llm::Message> kept;
            kept.reserve(history.size());
            for (const auto& message : history) {
                if (message.role == "system") continue;
                kept.push_back(without_turn_changes(message));
            }
            return kept;
        }
        case Inheritance::answers:
            return answers_of(history);
        case Inheritance::none:
            return {};
    }
    return {};
}

core::session::SessionData fork_session(const core::session::SessionData& parent,
                                        const ForkPlan& plan) {
    core::session::SessionData child;
    child.session_id = plan.session_id;
    child.name = plan.title;
    child.created_at = plan.created_at;
    child.last_active_at = plan.created_at;
    child.working_dir = plan.working_dir;
    child.provider = parent.provider;
    child.model = parent.model;
    child.mode = parent.mode;
    child.messages = inherit(parent.messages, plan.inheritance);
    if (plan.working_dir != parent.working_dir) forget_repository_state(child.messages);
    if (plan.inheritance != Inheritance::none) child.context_summary = parent.context_summary;
    child.memory = parent.memory;
    child.forks.origin = Origin{
        .parent_id = parent.session_id,
        .title = plan.title,
        .group = plan.group,
        .cache_key = plan.cache_key,
        .replaced_checkout = plan.replaced_checkout,
    };
    child.handoff_summary = core::session::build_handoff_summary(child);
    return child;
}

std::vector<std::string> changed_files(std::span<const core::llm::Message> history) {
    std::vector<std::string> files;
    std::unordered_set<std::string> seen;
    for (const auto& message : history) {
        if (message.turn_changes.reverted) continue;
        for (const auto& change : message.turn_changes.files) {
            if (!change.path.empty() && seen.insert(change.path).second) {
                files.push_back(change.path);
            }
        }
    }
    return files;
}

} // namespace core::fork
