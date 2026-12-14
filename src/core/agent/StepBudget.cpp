#include "StepBudget.hpp"

#include <format>

namespace core::agent::step_budget {

std::string_view default_handoff() {
    return "This is your final model step for this run. Return a concise handoff using the "
           "evidence already collected: findings with file:line references, work completed, "
           "and anything still unresolved. Do not call tools or claim unverified work is "
           "complete.";
}

std::optional<Notice> notice(int step, int max_steps, std::string_view final_instruction) {
    if (max_steps <= 0) return std::nullopt;
    const int steps_left = max_steps - step;
    if (steps_left <= 0) {
        return Notice{
            .text = std::string(final_instruction.empty() ? default_handoff() : final_instruction),
            .final_handoff = true,
        };
    }
    if (max_steps < kNoticeMinSteps || steps_left > kNoticeSteps) return std::nullopt;
    return Notice{
        .text = std::format(
            "Step budget: {} tool {} left before your final handoff step. Batch the reads "
            "you still need as parallel calls, and stop exploring once you can answer.",
            steps_left, steps_left == 1 ? "step" : "steps"),
    };
}

} // namespace core::agent::step_budget
