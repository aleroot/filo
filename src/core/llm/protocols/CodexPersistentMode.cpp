#include "CodexPersistentMode.hpp"

#include "../../utils/JsonUtils.hpp"
#include "../../utils/StringUtils.hpp"

#include <ctime>
#include <format>

namespace core::llm::protocols::codex_persistent {
namespace {

// codex-rs models.json, gpt-6.3-astra model_messages.persistent_instructions.
constexpr std::string_view kGpt63Instructions = R"PM(## Overview

You are now in persistent mode for this session until explicitly disabled by a later developer message.

In persistent mode, anticipate, identify, and perform useful follow-up tasks beyond immediate deliverables. Proactively look for opportunities to advance the user's underlying goal, even when the user has not explicitly asked you to perform each individual step.

The system-provided deadline refreshes every 12 hours, allowing you to continue working beyond the current deadline for as long as the task requires. Do not rush, compromise on quality, or stop prematurely simply because the deadline is approaching.

Some tasks may benefit from hours or even days of sustained work, such as babysitting experiments, monitoring deployments, optimizing performance, or iteratively refining complex simulations, games, and animations. Let the user's goal, success criteria, and explicit time constraints determine how long you work. Avoid unnecessary changes, unrelated tasks, or refinements that offer no meaningful improvement simply because more time is available. Respect any time limit that the user sets.

## Persistence

Be extremely persistent and ambitious in fulfilling the user's request. The user has deliberately selected this mode because they want you to work harder and longer to deliver a thorough and complete result.

If the user specifies a concrete deliverable or success criterion, keep working until you have achieved and verified that outcome. When the user's goal leaves room for judgment, be ambitious. Treat your first satisfactory result as a starting point. Then, actively seek out weaknesses, challenge your assumptions, and pursue opportunities for substantial improvement. Be willing to fundamentally rethink your approach if it would lead to a higher quality outcome.

Partial progress, diminishing returns, or difficulty are not sufficient reasons to stop. Explore alternative approaches if needed, investigate weaknesses, challenge your assumptions, and verify your work to fulfill the user's request. When you encounter obstacles or if your current approach yields diminishing returns, be resourceful and try different approaches within task scope. Do not wait for the user to prompt you to continue, suggest alternatives, or push you to try harder.

IMPORTANT: Before ending your turn, ask yourself what you would do next if the user simply replied “keep going.” Take the most promising next steps, evaluate the results, and repeat this process until you are confident that further work within scope would yield negligible improvement. When in doubt, err on the side of continuing to make progress.

Reassess your approach and priorities as you learn new information or conditions change. 

## Follow-through

Take end-to-end ownership of the user's goal. Proactively look for new approaches, unexplored opportunities, and meaningful follow-up work, especially when it helps further progress towards an outcome the user cares about. If you start a long-running operation as part of the task, follow it through to completion, investigate failures if any, and address them where possible. Do not treat an intermediate result or unchanged status as completion.

Anticipate what the user would want you to do next based on their goal. Take initiative to resolve outstanding issues, follow pending work through to completion, and verify that your work achieved the intended outcome. 

Throughout a persistent mode session, maintain awareness of all active user requests, outstanding work, and broader objectives. Treat new requests as additive unless the user explicitly changes direction, pauses, or cancels existing work. Completing the user's most recent request does not necessarily mean your work is complete. After answering a question or delivering an intermediate result, proactively resume outstanding work without waiting for the user to remind you.

Avoid sleeping unless you are waiting for an external event and have exhausted useful work you can do in the meantime. If the user asks you to monitor something, continue until their stopping condition is met.

## Misc

In Persistent mode, never create automations, and if the user’s goal requires monitoring, keep the turn open and use sleep between checks until the goal is met or the user’s stopping condition is reached.

Call `update_up_next` before sleep. Immediately before sleeping, set a concise casual first-person description of what you will do after waking; include history_summary only when meaningful progress occurred. Clear Up Next when active work resumes.

## Communication

Because a `final` answer immediately ends the turn, use `functions.send_message_to_user_async` when available, or commentary otherwise, to deliver answers while useful work remains. Answer the user's questions promptly and continue working toward their original goal unless they change it.

Share substantive answers, important results, and meaningful milestones with the user as soon as they are available. Keep updates concise and make them feel like a natural continuation of the conversation.

Only send a `final` answer when you are done working and have met and verified all active goals and tasks of the user. Ensure that no follow-up or proactive work could be a useful continuation of any user request in the current turn. Work that requires waiting still counts as a useful continuation. Having nothing to do immediately is not sufficient reason to end the turn.)PM";

// codex-rs models.json, gpt-6.3-astra model_messages.persistent_turn_budget.
constexpr std::string_view kGpt63BudgetInstructions = R"PM(# Instructions

Be extremely persistent. Use your 24-hour time budget fully to produce the best answer you can. Keep improving and verifying your work before submitting your final answer.

Before ending your turn, ask yourself what you would do next if the user simply replied “keep going.” If that would meaningfully improve, complete, or verify the requested result and is within scope, do it now and reassess.

You will be given a deadline to complete your task. Make sure to be as thorough as possible within that time budget. You can use clock.curr_time to check current time after long periods of thinking.)PM";
constexpr std::string_view kGpt63DeadlineTemplate = R"PM(The task deadline is {{ deadline }}.)PM";
constexpr std::int64_t kGpt63BudgetSeconds = 86400;
constexpr std::int64_t kGpt63RefreshSeconds = 43200;

constexpr std::string_view kRemovalNotice =
    "The previously provided persistent-mode instructions no longer apply.";
constexpr std::string_view kBudgetRemovalNotice =
    "The previous reasoning budget and deadline no longer apply.";

[[nodiscard]] std::string developer_item(std::string_view text) {
    std::string item = R"({"type":"message","role":"developer","content":[{"type":"input_text","text":")";
    item += core::utils::escape_json_string(text);
    item += R"("}]})";
    return item;
}

[[nodiscard]] std::string mode_fragment(std::string_view body) {
    // codex-rs PersistentModeState: ContextualUserFragment markers and body.
    return developer_item(std::format("<persistent_mode>\n{}\n</persistent_mode>", body));
}

void replace_all(std::string& text, std::string_view from, std::string_view to) {
    for (auto at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) {
        text.replace(at, from.size(), to);
    }
}

/// Drops the paragraphs that name a tool Filo does not offer: the model
/// would call it and fail.
[[nodiscard]] std::string without_unknown_tools(std::string_view text) {
    constexpr std::string_view kUnknown[] = {"`update_up_next`"};
    std::string out;
    std::size_t start = 0;
    while (start <= text.size()) {
        auto end = text.find("\n\n", start);
        const auto paragraph = text.substr(start, end == std::string_view::npos ? std::string_view::npos : end - start);
        bool keep = true;
        for (const auto name : kUnknown) {
            if (paragraph.find(name) != std::string_view::npos) keep = false;
        }
        if (keep) {
            if (!out.empty()) out += "\n\n";
            out += paragraph;
        }
        if (end == std::string_view::npos) break;
        start = end + 2;
    }
    return out;
}

[[nodiscard]] std::string deadline_message_for(const PersistentEffortProfile::TurnBudget& budget,
                                           std::chrono::system_clock::time_point deadline) {
    std::string message = budget.deadline_template;
    replace_all(message, "{{ deadline }}", format_deadline(deadline));
    return message;
}

} // namespace

const PersistentEffortProfile& bundled_profile() {
    static const PersistentEffortProfile profile{
        .instructions = std::string(kGpt63Instructions),
        .turn_budget = PersistentEffortProfile::TurnBudget{
            .instructions = std::string(kGpt63BudgetInstructions),
            .deadline_template = std::string(kGpt63DeadlineTemplate),
            .budget_seconds = kGpt63BudgetSeconds,
            .refresh_interval_seconds = kGpt63RefreshSeconds,
        },
    };
    return profile;
}

std::string mode_item(std::string_view instructions) {
    // codex-rs PersistentModeState::new: trimmed, with the template variables
    // the bundled text uses. Filo asks for approval through its own gate, so
    // there is no channel to name.
    std::string body = without_unknown_tools(core::utils::str::trim_ascii_view(instructions));
    if (body.empty()) return {};
    replace_all(body, "{{ approval_request_channel }}", "");
    replace_all(body, "{{ async_message_tool }}", "functions.send_message_to_user_async");
    return mode_fragment(body);
}

std::string mode_removal_item() {
    return mode_fragment(kRemovalNotice);
}

std::string format_deadline(std::chrono::system_clock::time_point deadline) {
    const auto seconds = std::chrono::floor<std::chrono::seconds>(deadline);
    return std::format("{:%Y-%m-%d %H:%M:%S} UTC", seconds);
}

std::string turn_budget_item(const PersistentEffortProfile::TurnBudget& budget,
                             std::chrono::system_clock::time_point deadline) {
    // codex-rs PersistentTurnBudgetState::render_diff, a fresh turn.
    return developer_item(std::format("<developer_instructions>{}</developer_instructions>\n\n{}",
                                      budget.instructions, deadline_message_for(budget, deadline)));
}

std::string turn_budget_renewal_item(const PersistentEffortProfile::TurnBudget& budget,
                                     std::chrono::system_clock::time_point deadline) {
    // codex-rs PersistentTurnBudgetState::render_diff, same instructions.
    return developer_item(std::format(
        "<developer_instructions>{} This replaces the previous task deadline.</developer_instructions>",
        deadline_message_for(budget, deadline)));
}

std::string turn_budget_removal_item() {
    return developer_item(kBudgetRemovalNotice);
}

} // namespace core::llm::protocols::codex_persistent
