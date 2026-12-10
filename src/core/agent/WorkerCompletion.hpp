#pragma once

#include <string>
#include <string_view>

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
};

/// Steps the check needs: one to work, one for the report.
inline constexpr int kMinStepsLeftForCheck = 2;

/// Rules a task worker gets in its delegated prompt: finish before replying,
/// and recover from the obstacles workers most often stop at.
[[nodiscard]] std::string_view rules();

/// Whether a worker that just ended its turn is asked once to check its
/// report against the task: it answered on its own after using tools, and
/// has steps left to act on what it finds.
[[nodiscard]] bool should_check(const TurnOutcome& outcome);

/// The message that asks the worker to check its report.
[[nodiscard]] std::string_view check_prompt();

/// The report the worker returns after the check: the earlier one when the
/// reply only confirms it, else the reply, which replaces it.
[[nodiscard]] std::string resolve_report(std::string earlier, std::string_view reply);

} // namespace core::agent::worker_completion
