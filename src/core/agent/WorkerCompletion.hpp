#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace core::agent::worker_completion {

/// How a task worker's turn ended, as the completion check sees it.
struct TurnOutcome {
    bool answered = false;        ///< The turn ended with a final reply.
    bool failed = false;          ///< The turn ended on an error.
    bool stopped = false;         ///< Cancelled, or stopped by a timeout.
    bool budget_reached = false;  ///< The step budget cut the turn short.
    int steps_used = 0;
    int max_steps = 0;
    int tool_calls = 0;
    /// The worker called a tool in an earlier run of the same task, before
    /// it was resumed.
    bool called_tools_earlier = false;
    /// The tools the worker's requests offered it (Agent::offered_tool_names).
    std::vector<std::string> offered_tools = {};
};

/// Whether a worker has called a tool, in this run or in an earlier run of
/// the same task that it resumed.
[[nodiscard]] constexpr bool called_tools(int tool_calls, bool called_tools_earlier) noexcept {
    return tool_calls > 0 || called_tools_earlier;
}

/// Steps the check needs: one to work, one for the report.
inline constexpr int kMinStepsLeftForCheck = 2;

/// Rules a task worker gets in its delegated prompt: finish before replying,
/// and recover from the obstacles workers most often stop at.
[[nodiscard]] std::string_view rules();

/// Whether a worker that just ended its turn is asked once to check its
/// report against the task: it answered on its own, has steps left to act on
/// what it finds, and either used tools in this run or never used the tools
/// it has. The second case is how a model that wrongly believes it has no
/// tools gives up; a resumed worker that answers from what its earlier runs
/// found is not checked.
[[nodiscard]] bool should_check(const TurnOutcome& outcome);

/// The message that asks the worker to check its report. A worker that
/// never called a tool is also told which tools it has.
[[nodiscard]] std::string check_prompt(const TurnOutcome& outcome);

/// What the delegating agent is told about a worker that returned without
/// ever calling one of the tools it had, so that a claim of having no tools
/// is not taken at face value. Empty when the worker called a tool or had
/// none.
[[nodiscard]] std::string unused_tools_note(bool called_tools, std::span<const std::string> offered_tools);

/// The report the worker returns after the check: the earlier one when the
/// reply only confirms it, else the reply, which replaces it.
[[nodiscard]] std::string resolve_report(std::string earlier, std::string_view reply);

/// The final-step instruction of a task worker whose budget ran out: the
/// usual handoff, ending with a line that says whether the report covers the
/// whole task (read_handoff).
[[nodiscard]] std::string handoff_instruction();

/// A handoff written on the final step.
struct Handoff {
    std::string report;
    /// The worker's last line says the report covers the whole task.
    bool covered = false;
};

/// Reads the coverage line handoff_instruction() asks for. `complete` is
/// taken off the report, since the result's status then says it; an
/// incomplete line stays, because it names what is missing. A report
/// without the line is not covered.
[[nodiscard]] Handoff read_handoff(std::string report);

} // namespace core::agent::worker_completion
