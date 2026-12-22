#pragma once

/**
 * @file
 * @brief Turns that plan on one model and execute on a cheaper one.
 *
 * A provider's catalog can pair a model with the one that carries out its
 * plans (ModelInfo::execution_model): Antigravity's Orchestrator models do.
 * Every user message starts on the planning model, which reads and decides but
 * cannot edit. `exit_plan_mode` gives its plan to the execution model for the
 * rest of the turn; `enter_plan_mode` hands back for a review. Both models see
 * the same conversation and the same tools, so each keeps its own prompt cache.
 */

#include "../tools/Tool.hpp"

#include <atomic>
#include <string>
#include <string_view>

namespace core::agent {

/// The phase of one turn. The tools set it while the step's calls run; the
/// next step reads model().
class PlanHandoff {
public:
    PlanHandoff(std::string planning_model, std::string execution_model);

    /// The model the next request runs on.
    [[nodiscard]] const std::string& model() const noexcept;
    [[nodiscard]] bool executing() const noexcept;
    /// Whether @p tool_name is an edit, which waits for the execution model.
    [[nodiscard]] bool refuses(std::string_view tool_name) const noexcept;

    /// Runs `exit_plan_mode`: the plan goes to the execution model.
    [[nodiscard]] std::string hand_off(std::string_view arguments);
    /// Runs `enter_plan_mode`: the report goes to the planning model.
    [[nodiscard]] std::string hand_back(std::string_view arguments);
    /// A message arrived while the turn ran: the planning model reads it.
    void plan_again() noexcept;

    [[nodiscard]] static core::tools::ToolDefinition exit_definition();
    [[nodiscard]] static core::tools::ToolDefinition enter_definition();

private:
    std::string planning_model_;
    std::string execution_model_;
    std::atomic<bool> executing_{false};
};

/// Whether @p tool_name is one of the two handoff tools.
[[nodiscard]] bool is_plan_handoff_tool(std::string_view tool_name) noexcept;

} // namespace core::agent
