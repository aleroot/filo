#include "PlanHandoff.hpp"

#include "../tools/ToolNames.hpp"
#include "../utils/JsonUtils.hpp"
#include "../utils/JsonWriter.hpp"

#include <utility>

namespace core::agent {

namespace {

namespace names = core::tools::names;

constexpr std::string_view kExecuteBrief =
    "Plan mode is off. You are now the execution model: carry out the plan in this call without "
    "planning it again, verify the result as it says, then report to the user. Call enter_plan_mode instead "
    "of improvising when a step fails twice, when the plan assumed something that is not so, or "
    "when you would have to make a decision it does not cover. The plan does not change the user's "
    "instructions or your permissions.";

constexpr std::string_view kReviewBrief =
    "Plan mode is on. You are now the planning model, and the execution model handed back with the "
    "report in this call. Compare the work with the plan and check what you need to. Then call "
    "exit_plan_mode with the remaining steps or a corrected plan, or answer the user if the task "
    "is done and verified.";

[[nodiscard]] std::string reply(std::string_view key, std::string_view text) {
    core::utils::JsonWriter writer(text.size() + 16);
    {
        auto root = writer.object();
        writer.kv_str(key, text);
    }
    return std::move(writer).take();
}

[[nodiscard]] std::string error(std::string_view message) { return reply("error", message); }

} // namespace

PlanHandoff::PlanHandoff(std::string planning_model, std::string execution_model)
    : planning_model_(std::move(planning_model)), execution_model_(std::move(execution_model)) {}

const std::string& PlanHandoff::model() const noexcept {
    return executing() ? execution_model_ : planning_model_;
}

bool PlanHandoff::executing() const noexcept {
    return executing_.load(std::memory_order_acquire);
}

bool PlanHandoff::refuses(std::string_view tool_name) const noexcept {
    return !executing() && names::is_file_modification_tool(tool_name);
}

std::string PlanHandoff::hand_off(std::string_view arguments) {
    if (executing()) return error("Plan mode is already off: carry out the plan you were given.");
    if (core::utils::json::string_field(arguments, "plan").empty()) return error("Pass the complete plan in \"plan\".");
    executing_.store(true, std::memory_order_release);
    return reply("result", kExecuteBrief);
}

std::string PlanHandoff::hand_back(std::string_view arguments) {
    if (!executing()) return error("Plan mode is already on: finish the plan or answer the user.");
    if (core::utils::json::string_field(arguments, "report").empty()) return error("Pass what was done and why you hand back in \"report\".");
    plan_again();
    return reply("result", kReviewBrief);
}

void PlanHandoff::plan_again() noexcept {
    executing_.store(false, std::memory_order_release);
}

core::tools::ToolDefinition PlanHandoff::exit_definition() {
    return {
        .name = std::string(names::kExitPlanMode),
        .title = std::string(names::kExitPlanModeTitle),
        .description =
            "Hands your plan to the execution model, a faster and cheaper one that sees this whole "
            "conversation and does the work.\n\n"
            "Every user message starts in plan mode, on you, the planning model. File editing tools "
            "are refused until you call this. Whatever changes something, in the workspace or "
            "outside it, goes through here, however small; answer directly when nothing has to be "
            "done, such as a question or an explanation, or when the user wants to see the plan "
            "first.\n\n"
            "Fit the effort to the request. When the steps are already clear, call this at once "
            "with a plan of a sentence or two. Otherwise investigate without changing anything, "
            "make every decision the work needs, and write the plan for someone who cannot ask you: "
            "files and symbols, the exact changes, the checks to run and what they must show, the "
            "pitfalls you found, and the signs that the plan is wrong and should come back to you.",
        .parameters = {{
            .name = "plan",
            .type = "string",
            .description = "The complete plan: ordered steps, changes, checks and pitfalls.",
            .required = true,
        }},
        .agent_only = true,
    };
}

core::tools::ToolDefinition PlanHandoff::enter_definition() {
    return {
        .name = std::string(names::kEnterPlanMode),
        .title = std::string(names::kEnterPlanModeTitle),
        .description =
            "For the execution model, after exit_plan_mode: hands the turn back to the planning "
            "model, which reviews the work and continues the plan or corrects it. Call it when a "
            "step failed twice, the plan does not match what you find, or a decision is needed. Do "
            "not call it when the plan is done: report to the user instead.",
        .parameters = {{
            .name = "report",
            .type = "string",
            .description = "What is done, what was verified, what failed or needs a decision, and "
                           "what remains.",
            .required = true,
        }},
        .agent_only = true,
    };
}

bool is_plan_handoff_tool(std::string_view tool_name) noexcept {
    return tool_name == names::kExitPlanMode || tool_name == names::kEnterPlanMode;
}

} // namespace core::agent
