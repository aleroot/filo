#include "WorkerCompletion.hpp"

#include "StepBudget.hpp"
#include "../utils/StringUtils.hpp"

#include <algorithm>
#include <format>

// The rules and the one-time check follow the idea of oh-my-pi's subagent
// completion contract and yield reminder (can1357/oh-my-pi, MIT): a worker's
// reply is its whole result, and giving up is a last resort.

namespace core::agent::worker_completion {

namespace {

/// What a worker replies to the check when its report stands. A token, not a
/// phrase, so the check does not depend on the language the worker writes in.
constexpr std::string_view kReportFinal = "REPORT_FINAL";

/// The handoff's last line: the marker, then `complete` or `incomplete: …`.
/// A token for the same reason as kReportFinal.
constexpr std::string_view kCoverage = "COVERAGE:";
constexpr std::string_view kComplete = "complete";

/// Tools named in a message before the rest are only counted, so a worker
/// with a large MCP tool set does not get a page of names.
constexpr std::size_t kMaxListedTools = 40;

/// "a, b, c", or "a, b, and 12 more" past kMaxListedTools.
[[nodiscard]] std::string tool_list(std::span<const std::string> tools) {
    std::string list;
    const std::size_t listed = std::min(tools.size(), kMaxListedTools);
    for (std::size_t i = 0; i < listed; ++i) {
        if (i > 0) list += ", ";
        list += tools[i];
    }
    if (tools.size() > listed) list += std::format(", and {} more", tools.size() - listed);
    return list;
}

/// The worker has tools and has never called one of them.
[[nodiscard]] bool never_used_tools(const TurnOutcome& outcome) {
    return !called_tools(outcome.tool_calls, outcome.called_tools_earlier) && !outcome.offered_tools.empty();
}

/// Trims whitespace and the markup a model wraps a lone token in.
[[nodiscard]] std::string_view trim_token(std::string_view text) {
    return core::utils::str::trim_view(text, " \t\r\n`*\"'.");
}

} // namespace

std::string_view rules() {
    return "Persistence: finish the task before you reply; your reply ends your run and goes "
           "back as your result. Giving up is a last resort. When a search finds nothing, try "
           "another pattern, path or tool. When a tool output is cut, read the part you need in "
           "smaller ranges or with read_tool_result. A command result without an exit_code is "
           "still running: read it again with its process or session id instead of starting it "
           "again. Report a blocker only when no tool can get past it, and say what you tried.";
}

bool should_check(const TurnOutcome& outcome) {
    return outcome.answered && !outcome.failed && !outcome.stopped && !outcome.budget_reached
        && (outcome.tool_calls > 0 || never_used_tools(outcome))
        && outcome.max_steps - outcome.steps_used >= kMinStepsLeftForCheck;
}

std::string check_prompt(const TurnOutcome& outcome) {
    std::string prompt = "[Completion check]\n";
    if (never_used_tools(outcome)) {
        prompt += std::format(
            "You replied without calling any tool. This run gives you these tools, and they "
            "work: {}. If your reply says you have no tools or cannot use them, that is "
            "mistaken: call the tools the task needs now. A blocker stands only once a tool "
            "has shown it.\n",
            tool_list(outcome.offered_tools));
    }
    prompt += std::format(
        "Your reply goes back to the agent that delegated this task as your result. Compare "
        "it with the task first. If part of the task is still open and your tools can move it "
        "forward, continue the work now, then reply with the complete updated report; it "
        "replaces the earlier one. If the report already answers the task, or no tool could "
        "change it, reply with exactly {} and nothing else.",
        kReportFinal);
    return prompt;
}

std::string unused_tools_note(bool called_tools, std::span<const std::string> offered_tools) {
    if (called_tools || offered_tools.empty()) return {};
    return std::format(
        "The worker called no tools, although it had these: {}. If its result says it had no "
        "tools or could not use them, that is mistaken: resume it with this task_id and tell "
        "it so, rather than doing the work another way.",
        tool_list(offered_tools));
}

std::string resolve_report(std::string earlier, std::string_view reply) {
    const std::string_view token = trim_token(reply);
    if (token.empty() || token == kReportFinal) return earlier;
    // A worker that writes the token and then its report anyway returns that report.
    const std::string_view text = core::utils::str::trim_ascii_view(reply);
    if (text.starts_with(kReportFinal)) {
        const std::string_view rest =
            core::utils::str::trim_view(text.substr(kReportFinal.size()), " \t\r\n:");
        return rest.empty() ? std::move(earlier) : std::string(rest);
    }
    return std::string(reply);
}

std::string handoff_instruction() {
    return std::format(
        "{} End with one last line: `{} {}` if the report answers every part of the task, "
        "else `{} incomplete: ` followed by what is still open.",
        step_budget::default_handoff(), kCoverage, kComplete, kCoverage);
}

Handoff read_handoff(std::string report) {
    namespace str = core::utils::str;
    const std::string_view text = str::trim_ascii_view(report);
    const std::size_t line_start = text.find_last_of('\n') + 1;  // npos + 1 == 0
    const std::string line = str::to_lower_ascii_copy(trim_token(text.substr(line_start)));
    const std::string marker = str::to_lower_ascii_copy(kCoverage);
    const std::string_view body = str::trim_ascii_view(text.substr(0, line_start));
    const bool covered = line.starts_with(marker) && !body.empty()
        && trim_token(std::string_view(line).substr(marker.size())) == kComplete;
    if (!covered) return {.report = std::move(report)};
    return {.report = std::string(body), .covered = true};
}

} // namespace core::agent::worker_completion
