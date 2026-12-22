#include "AdvisorTool.hpp"

#include "ToolNames.hpp"

#include "../budget/BudgetTracker.hpp"
#include "../llm/SideRequest.hpp"
#include "../llm/advisor/AdvisorBriefing.hpp"
#include "../session/SessionStats.hpp"
#include "../utils/JsonUtils.hpp"
#include "../utils/JsonWriter.hpp"
#include "../utils/StringUtils.hpp"

#include <algorithm>
#include <chrono>
#include <format>

namespace core::tools {
namespace {

constexpr std::size_t kMaxQuestionBytes = 8'000;
/// The effort an advisor thinks at: it is consulted for judgment. Each wire
/// maps the level to what the model accepts, as it does for a conversation's
/// own effort.
constexpr std::string_view kAdvisorEffort = "high";
/// An advisor thinks hard, so this is generous; the user can always stop the
/// turn.
constexpr std::chrono::minutes kConsultationTimeout{15};
/// The most advice one consultation keeps. An advisor that writes more is
/// not advising any more.
constexpr std::size_t kMaxAdviceBytes = 64 * 1024;
/// Assumed when the advisor's provider does not report a context window.
constexpr int kFallbackContextTokens = 128'000;
/// Left for the advisor's reasoning and answer.
constexpr int kReservedOutputTokens = 24'000;
/// A conservative bytes-per-token ratio for mixed code and prose.
constexpr std::size_t kBytesPerToken = 3;
/// The briefing never goes below this, so a small window still sees the task
/// and the latest work, and never above it, so a huge window is not paid in
/// full on every consultation.
constexpr std::size_t kMinBriefingBytes = 48'000;
constexpr std::size_t kMaxBriefingBytes = 400'000;

[[nodiscard]] std::size_t briefing_budget(const core::llm::LLMProvider& provider,
                                          std::string_view model) {
    int window = provider.max_context_size_for(model);
    if (window <= 0) window = provider.max_context_size();
    if (window <= 0) window = kFallbackContextTokens;
    const auto usable = static_cast<std::size_t>(std::max(0, window - kReservedOutputTokens));
    return std::clamp(usable * kBytesPerToken, kMinBriefingBytes, kMaxBriefingBytes);
}

[[nodiscard]] std::string render_error(std::string_view advisor, std::string_view error) {
    core::utils::JsonWriter writer(256);
    {
        auto _object = writer.object();
        writer.kv_str("status", "error");
        if (!advisor.empty()) writer.comma().kv_str("advisor", advisor);
        writer.comma().kv_str("error", error)
            .comma().kv_str("note", "No advice this time. Continue with your own judgment.");
    }
    return std::move(writer).take();
}

[[nodiscard]] std::string failure_reason(const core::llm::SideRequestOutcome& outcome) {
    if (outcome.stopped) return "the consultation was stopped before the advisor answered";
    if (auto reason = core::utils::str::trim_ascii_copy(outcome.error); !reason.empty()) return reason;
    if (outcome.failed || !outcome.terminal) return "the advisor's provider failed";
    return "the advisor returned no advice";
}

void record_usage(const AdvisorConsultationContext& context,
                  const core::llm::SideRequestOutcome& outcome,
                  bool answered) {
    const auto& binding = *context.binding;
    if (context.session_stats) {
        context.session_stats->record_api_call(context.session_id, answered);
        context.session_stats->record_turn(context.session_id, binding.model, outcome.usage,
                                           outcome.estimate_cost, outcome.speed);
    }
    if (context.budget_tracker) {
        context.budget_tracker->record_event({
            .source = core::budget::TokenLedgerSource::Subagent,
            .session_id = context.session_id,
            .turn_id = context.turn_id,
            .request_id = context.call_id + ":advisor",
            .parent_id = context.call_id,
            .actor = "advisor",
            .provider = binding.provider.empty() ? context.executor_provider_name : binding.provider,
            .model = binding.model,
            .tool_name = std::string(names::kAdvisor),
            .note = outcome.stopped ? "cancelled" : answered ? "advice" : "failed",
            .usage = outcome.usage,
            .should_estimate_cost = outcome.estimate_cost,
            .billable = outcome.estimate_cost,
            .speed = outcome.speed,
        });
    }
}

} // namespace

std::string execute_advisor_tool(std::string_view json_args,
                                 const AdvisorConsultationContext& context) {
    if (!context.binding || context.binding->host != core::llm::AdvisorHost::Filo) {
        return render_error({}, "No advisor runs in this conversation. Continue without one.");
    }
    const auto& binding = *context.binding;
    const std::string label = binding.label();
    const auto question = core::utils::str::trim_ascii_copy(
        core::utils::json::string_field(json_args, "question"));
    if (question.empty()) {
        return render_error(label, "Ask the advisor a question: `question` is empty.");
    }
    if (question.size() > kMaxQuestionBytes) {
        return render_error(label, std::format(
            "The question is {} bytes; keep it to {}. The advisor reads the "
            "conversation itself.", question.size(), kMaxQuestionBytes));
    }
    if (context.consultations
        && context.consultations->fetch_add(1) >= kMaxAdvisorConsultationsPerTurn) {
        return render_error(label, std::format(
            "This turn already consulted the advisor {} times, the most one turn may. "
            "Decide with what you have.", kMaxAdvisorConsultationsPerTurn));
    }

    auto provider = core::llm::side_request_provider(
        binding.provider, context.executor_provider, context.executor_provider_name);
    if (!provider) return render_error(label, provider.error());

    static const std::vector<core::llm::Message> kNoConversation;
    const std::string project = context.prompt_plan
        ? core::llm::advisor::project_context(*context.prompt_plan)
        : std::string{};
    const auto briefing = core::llm::advisor::build_briefing({
        .conversation = context.conversation ? *context.conversation : kNoConversation,
        .summary = context.summary,
        .project_context = project,
        .question = question,
        .call_id = context.call_id,
        .budget_bytes = briefing_budget(**provider, binding.model),
    });

    const auto own = [](const std::string& value) {
        return value.empty() ? value : value + ":advisor";
    };
    core::llm::ChatRequest request{
        .model = binding.model,
        .messages = {
            {.role = "system", .content = std::string(core::llm::advisor::advisor_instructions())},
            {.role = "user", .content = briefing.text},
        },
        .prompt_cache_key = own(context.prompt_cache_key),
        .effort = std::string(kAdvisorEffort),
        .session_id = context.session_id,
        .transport_turn_id = context.call_id + ":advisor",
        // The advisor's conversation is its own: it never continues the
        // executor's server-side thread, and its prompt cache holds the
        // briefing, which grows from one consultation to the next.
        .conversation_scope = own(context.conversation_scope),
        .stream_include_usage = true,
    };

    const auto outcome = core::llm::run_side_request(*provider, std::move(request), {
        .cancelled = context.cancelled,
        .timeout = kConsultationTimeout,
        .max_output_bytes = kMaxAdviceBytes,
    });
    // Advice cut at the cap is still advice; anything else incomplete is not.
    const auto advice = core::utils::str::trim_ascii_copy(outcome.output);
    const bool answered = !outcome.stopped && !outcome.failed && outcome.terminal && !advice.empty();
    record_usage(context, outcome, answered);
    if (!answered) {
        return render_error(label, std::format("{} could not advise: {}.", label, failure_reason(outcome)));
    }

    core::utils::JsonWriter writer(advice.size() + 256);
    {
        auto _object = writer.object();
        writer.kv_str("status", "ok")
            .comma().kv_str("advisor", label)
            .comma().kv_str("advice", advice);
        if (briefing.omitted_messages > 0) {
            writer.comma().kv_str("note", std::format(
                "The advisor saw the first message and the latest ones; {} "
                "message{} in between did not fit its context.",
                briefing.omitted_messages, briefing.omitted_messages == 1 ? "" : "s"));
        }
    }
    return std::move(writer).take();
}

} // namespace core::tools
