#pragma once

#include "Tool.hpp"

#include "../llm/Advisor.hpp"
#include "../llm/LLMProvider.hpp"
#include "../llm/Models.hpp"

#include <atomic>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::budget {
class BudgetTracker;
}

namespace core::session {
class SessionStatsRegistry;
}

namespace core::tools {

/// Consultations one turn may make. Each one reads the whole conversation,
/// so a turn that keeps asking pays for it many times over.
inline constexpr int kMaxAdvisorConsultationsPerTurn = 6;

/// Everything one consultation needs from the conversation that asks.
struct AdvisorConsultationContext {
    /// The turn's advisor. Only one Filo runs is consulted through the tool.
    std::optional<core::llm::AdvisorBinding> binding = {};
    /// The turn's consultations so far, shared by its parallel tool calls.
    std::atomic<int>* consultations = nullptr;
    std::shared_ptr<core::llm::LLMProvider> executor_provider = {};
    std::string executor_provider_name = {};
    /// The conversation up to the message that asks.
    std::shared_ptr<const std::vector<core::llm::Message>> conversation = {};
    std::string summary = {};
    /// The executor's prompt, for the project's rules.
    const core::context::PromptPlan* prompt_plan = nullptr;
    std::string call_id = {};
    std::string session_id = {};
    std::string turn_id = {};
    /// The executor's conversation scope and prompt cache key. The advisor
    /// keeps its own, derived from them, so its prompt cache is its own.
    std::string conversation_scope = {};
    std::string prompt_cache_key = {};
    std::function<bool()> cancelled = {};
    std::shared_ptr<core::session::SessionStatsRegistry> session_stats = {};
    core::budget::BudgetTracker* budget_tracker = nullptr;
};

/// Runs one consultation of the advisor Filo hosts and returns the tool
/// result: `{"status":"ok","advisor":…,"advice":…}`, or
/// `{"status":"error","error":…}` when there is no advice (no advisor, the
/// turn's consultations are spent, or the advisor could not answer). The
/// advisor's usage is recorded against the session either way.
[[nodiscard]] std::string execute_advisor_tool(std::string_view json_args,
                                               const AdvisorConsultationContext& context);

} // namespace core::tools
