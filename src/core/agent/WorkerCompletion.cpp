#include "WorkerCompletion.hpp"

#include "../utils/StringUtils.hpp"

// The rules and the one-time check follow the idea of oh-my-pi's subagent
// completion contract and yield reminder (can1357/oh-my-pi, MIT): a worker's
// reply is its whole result, and giving up is a last resort.

namespace core::agent::worker_completion {

namespace {

/// What a worker replies to the check when its report stands. A token, not a
/// phrase, so the check does not depend on the language the worker writes in.
constexpr std::string_view kReportFinal = "REPORT_FINAL";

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
        && outcome.tool_calls > 0
        && outcome.max_steps - outcome.steps_used >= kMinStepsLeftForCheck;
}

std::string_view check_prompt() {
    static const std::string prompt = std::string(
        "[Completion check]\n"
        "Your reply goes back to the agent that delegated this task as your result. Compare "
        "it with the task first. If part of the task is still open and your tools can move it "
        "forward, continue the work now, then reply with the complete updated report; it "
        "replaces the earlier one. If the report already answers the task, or no tool could "
        "change it, reply with exactly ") + std::string(kReportFinal) + " and nothing else.";
    return prompt;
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

} // namespace core::agent::worker_completion
