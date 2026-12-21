#include "ConversationFork.hpp"

#include "core/agent/RepositoryContextMessage.hpp"
#include "core/agent/SessionUpdate.hpp"
#include "core/session/SessionHandoff.hpp"
#include "core/utils/StringUtils.hpp"

#include <algorithm>
#include <cstdlib>
#include <format>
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

[[nodiscard]] bool is_prompt(const core::llm::Message& message) noexcept {
    return message.role == "user" && !message.synthetic;
}

/// One line of what @p prompt asked, short enough to show where a cut falls.
[[nodiscard]] std::string preview(const core::llm::Message& prompt) {
    return core::utils::str::one_line(core::llm::message_text_for_display(prompt), 72);
}

[[nodiscard]] std::string cache_note(const ContextFacts& facts, const ContextChoice& choice) {
    if (choice.cache_shared) {
        return "The fork's prompt starts like this conversation's and carries its cache key, "
               "so a provider can serve the fork's first request from this conversation's "
               "prompt cache.";
    }
    if (facts.same_directory && choice.inheritance == Inheritance::full) {
        return "The turns the fork leaves out changed this conversation's settings or task "
               "state, so the fork writes a prompt of its own and starts a new prompt cache.";
    }
    if (choice.chosen) {
        return "The fork works in another directory, so its system prompt differs and its "
               "prompt starts a new prompt cache. It therefore inherits this conversation's "
               "requests and answers only; its assignment tells it how to read the tool calls "
               "and results here when it needs them. Pass context full to copy them all.";
    }
    if (choice.inheritance != Inheritance::full) {
        return "The fork inherits only part of this conversation, so its prompt starts a "
               "new prompt cache.";
    }
    return "The fork works in another directory, so its system prompt differs and its "
           "prompt starts a new prompt cache.";
}

} // namespace

ContextChoice choose_context(const ContextFacts& facts) {
    ContextChoice choice{
        .inheritance = facts.requested.value_or(
            facts.same_directory ? Inheritance::full : Inheritance::answers),
        .chosen = !facts.requested.has_value(),
    };
    // The shared prompt says what the parent last told the model: a cut that
    // drops an update of its settings or task state would leave the fork
    // believing the newer state.
    choice.cache_shared = choice.inheritance == Inheritance::full && facts.same_directory
        && !facts.drops_state_updates;
    choice.cache_note = cache_note(facts, choice);
    return choice;
}

std::expected<TurnCut, std::string> cut_after_prompt(std::span<const core::llm::Message> history,
                                                     int at, bool summarized) {
    std::vector<std::size_t> prompts;
    for (std::size_t i = 0; i < history.size(); ++i) {
        if (is_prompt(history[i])) prompts.push_back(i);
    }
    const auto count = static_cast<long long>(prompts.size());
    if (count == 0) return std::unexpected("This conversation holds no prompt of the user to fork at.");
    if (at == 0 || std::llabs(at) > count) {
        return std::unexpected(std::format(
            "'at' must be 1 to {0} (the user's prompts this conversation holds, from the first) "
            "or -1 to -{0} (from the latest).",
            count));
    }
    const auto kept = static_cast<std::size_t>(at > 0 ? at : count + at + 1);
    if (summarized && kept < prompts.size()) {
        // The compaction kept these prompts verbatim, without their answers,
        // and summarized every turn up to it: those turns are the leading run
        // of user messages. The run can also hold the first prompt after the
        // compaction, which only makes the refusal stricter, never unsafe.
        const auto summarized_end = std::ranges::find_if(history, [](const auto& message) {
            return message.role != "user";
        }) - history.begin();
        const auto covered = static_cast<std::size_t>(std::ranges::count_if(
            history.first(static_cast<std::size_t>(summarized_end)), is_prompt));
        if (kept < covered) {
            return std::unexpected(std::format(
                "This conversation was compacted, and its summary covers the turns of prompts "
                "1 to {0}: a fork cannot leave them behind. Fork at prompt {0} or later.",
                covered));
        }
    }
    TurnCut cut{
        .messages = history.size(),
        .kept_prompts = kept,
        .prompts = prompts.size(),
        .last_kept = preview(history[prompts[kept - 1]]),
    };
    if (kept < prompts.size()) {
        std::size_t end = prompts[kept];
        // What Filo added ahead of the dropped prompt belongs to its turn.
        while (end > 0 && history[end - 1].role == "user" && history[end - 1].synthetic) --end;
        cut.messages = end;
        cut.first_dropped = preview(history[prompts[kept]]);
        cut.drops_state_updates =
            std::ranges::any_of(history.subspan(end), core::agent::is_state_update);
    }
    return cut;
}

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
    child.messages = inherit(
        std::span(parent.messages).first(
            std::min(plan.keep_messages.value_or(parent.messages.size()), parent.messages.size())),
        plan.inheritance);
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

RecordedChanges changed_files(std::span<const core::llm::Message> history) {
    RecordedChanges changes;
    std::unordered_set<std::string> seen;
    for (const auto& message : history) {
        if (message.turn_changes.reverted) continue;
        for (const auto& change : message.turn_changes.files) {
            if (change.path.empty()) continue;
            changes.may_include_others |= message.turn_changes.ambiguous_ownership;
            if (seen.insert(change.path).second) changes.paths.push_back(change.path);
        }
    }
    return changes;
}

} // namespace core::fork
