#include "AgentJournal.hpp"

#include "HistoryCompactor.hpp"
#include "PromptCacheGuard.hpp"
#include "../llm/Models.hpp"
#include "../logging/Logger.hpp"
#include "../utils/JsonWriter.hpp"

#include <exception>
#include <utility>

namespace core::agent {

using core::session::ExecutionJournal;

namespace {

[[nodiscard]] std::string_view compaction_reason_name(HistoryCompactionReason reason) {
    switch (reason) {
    case HistoryCompactionReason::Manual: return "manual";
    case HistoryCompactionReason::Idle: return "idle";
    case HistoryCompactionReason::Auto: break;
    }
    return "auto";
}

[[nodiscard]] std::string_view compaction_outcome_name(HistoryCompactionOutcome outcome) {
    switch (outcome) {
    case HistoryCompactionOutcome::Applied: return "applied";
    case HistoryCompactionOutcome::Stale: return "stale";
    case HistoryCompactionOutcome::Failed: break;
    }
    return "failed";
}

} // namespace

void AgentJournal::open(std::shared_ptr<ExecutionJournal> journal,
                        std::string actor, std::string parent_tool_call_id) {
    journal_ = std::move(journal);
    actor_ = std::move(actor);
    parent_tool_call_id_ = std::move(parent_tool_call_id);
    request_context_.clear();
    request_tools_.clear();
    request_session_id_.clear();
    request_fingerprint_.reset();
    tool_results_.clear();
    tool_arguments_.clear();
}

void AgentJournal::record(std::string_view event, std::string_view payload,
                          std::string_view parent_tool_call_id) const noexcept {
    if (!journal_) return;
    try {
        std::string error;
        if (!journal_->append(session_.session_id, actor_,
                parent_tool_call_id.empty() ? std::string_view(parent_tool_call_id_)
                                            : parent_tool_call_id,
                event, payload, &error))
            core::logging::warn("Execution history could not be saved: {}", error);
    } catch (const std::exception& error) {
        core::logging::warn("Execution history could not be saved: {}", error.what());
    } catch (...) {
        core::logging::warn("Execution history could not be saved: unknown error");
    }
}

void AgentJournal::message(const core::llm::Message& message) noexcept {
    if (!journal_ || message.role == "system") return;
    try {
        for (const auto& call : message.tool_calls)
            tool_arguments_.insert_or_assign(call.id, call.function.arguments);
        if (message.role == "tool") {
            const auto raw = tool_results_.find(message.tool_call_id);
            if (raw != tool_results_.end()) {
                const bool same = raw->second == message.content;
                tool_results_.erase(raw);
                if (same) {
                    auto stub = message;
                    stub.content.clear();
                    auto payload = ExecutionJournal::message_payload(stub);
                    ExecutionJournal::add_member(payload, R"("content_in":"tool_result")");
                    record("message", payload);
                    return;
                }
            }
        }
        record("message", ExecutionJournal::message_payload(message));
    } catch (...) {
        core::logging::warn("Execution history message could not be encoded.");
    }
}

void AgentJournal::tool_event(std::string_view event,
                              const core::llm::Message& message,
                              std::string_view parent_tool_call_id) noexcept {
    if (!journal_) return;
    try {
        // Only this agent's own calls reach history; an `exec` script's
        // nested calls (a parent id) are journaled here alone.
        if (parent_tool_call_id.empty() && event == "tool_start" && message.tool_calls.size() == 1) {
            const auto& call = message.tool_calls.front();
            const auto known = tool_arguments_.find(call.id);
            if (known != tool_arguments_.end()) {
                const bool same = known->second == call.function.arguments;
                tool_arguments_.erase(known);
                if (same) {
                    auto stub = message;
                    stub.tool_calls.front().function.arguments.clear();
                    auto payload = ExecutionJournal::message_payload(stub);
                    ExecutionJournal::add_member(payload, R"("arguments_in":"message")");
                    record(event, payload);
                    return;
                }
            }
        }
        if (parent_tool_call_id.empty() && event == "tool_result" && !message.tool_call_id.empty())
            tool_results_.insert_or_assign(message.tool_call_id, message.content);
        record(event, ExecutionJournal::message_payload(message),
                         parent_tool_call_id);
    } catch (...) {
        core::logging::warn("Execution history tool event could not be encoded.");
    }
}

void AgentJournal::request(const core::llm::ChatRequest& request) {
    if (!journal_) return;
    core::llm::ChatRequest context;
    context.model = request.model;
    context.effort = request.effort;
    context.max_tokens = request.max_tokens;
    for (const auto& message : request.messages)
        if (message.role == "system") context.messages.push_back(message);
    const bool new_session = request_session_id_ != session_.session_id;
    // The system prompt changes far more often than the tool list,
    // so a record repeats the tools only when they changed.
    auto system = core::llm::Serializer::serialize(context);
    core::llm::ChatRequest tools_only;
    tools_only.tools = request.tools;
    auto tools = core::llm::Serializer::serialize(tools_only);
    // Which part of the prompt changed since the last request: the
    // evidence a prompt-cache miss is traced with.
    auto current = fingerprint(request, tools);
    const bool tools_changed = new_session || tools != request_tools_;
    if (tools_changed || system != request_context_) {
        std::string payload;
        if (tools_changed) {
            context.tools = request.tools;
            payload = core::llm::Serializer::serialize(context);
        } else {
            payload = system;
            ExecutionJournal::add_member(payload, R"("tools_unchanged":true)");
        }
        record("request_context", payload);
        request_context_ = std::move(system);
        request_tools_ = std::move(tools);
        request_session_id_ = session_.session_id;
    }
    record("request_prefix",
           describe_prefix_change(
               new_session || !request_fingerprint_ ? nullptr : &*request_fingerprint_, current));
    request_fingerprint_ = std::move(current);
}

void AgentJournal::turn_started(
    std::string_view provider, std::string_view model, std::string_view mode) {
    if (!journal_) return;
    core::utils::JsonWriter event;
    {
        auto object = event.object();
        event.kv_str("working_dir", session_.workspace_view().primary().string()).comma();
        event.kv_str("provider", provider).comma();
        event.kv_str("model", model).comma();
        event.kv_str("mode", mode);
    }
    record("turn_start", event.view());
    tool_results_.clear();
    tool_arguments_.clear();
}

void AgentJournal::turn_ended(bool failed, bool cancelled) {
    if (!journal_) return;
    core::utils::JsonWriter event;
    {
        auto object = event.object();
        event.kv_bool("failed", failed).comma();
        event.kv_bool("cancelled", cancelled);
    }
    record("turn_end", event.view());
}

void AgentJournal::compaction(
    std::string_view summary, std::size_t messages_before, std::size_t messages_retained) {
    if (!journal_) return;
    core::utils::JsonWriter event;
    {
        auto object = event.object();
        event.kv_str("summary", summary).comma();
        event.kv_num("messages_before", messages_before).comma();
        event.kv_num("messages_retained", messages_retained);
    }
    record("compaction", event.view());
}

void AgentJournal::compaction_attempt(const HistoryCompactionReport& report) noexcept {
    if (!journal_) return;
    try {
        core::utils::JsonWriter event;
        {
            auto object = event.object();
            event.kv_str("reason", compaction_reason_name(report.reason)).comma();
            event.kv_str("outcome", compaction_outcome_name(report.outcome)).comma();
            event.kv_str("error", report.error).comma();
            event.kv_bool("continued_cached_request", report.continued_cached_request).comma();
            ExecutionJournal::write_token_usage(event, report.usage);
        }
        record("compaction_attempt", event.view());
    } catch (...) {
        // The record is best-effort.
    }
}

void AgentJournal::microcompaction(const history_microcompaction::Report& report) {
    if (!journal_) return;
    core::utils::JsonWriter event;
    {
        auto object = event.object();
        event.kv_str("trigger", report.trigger).comma();
        event.kv_num("tools_cleared", report.tools_cleared).comma();
        event.kv_num("reads_cleared", report.reads_cleared).comma();
        event.kv_num("media_cleared", report.media_cleared).comma();
        event.kv_num("tool_chars_before", report.tool_chars_before).comma();
        event.kv_num("tool_chars_after", report.tool_chars_after).comma();
        event.kv_num("tokens_saved", report.tokens_saved);
    }
    record("microcompaction", event.view());
}

void AgentJournal::cold_cache_decision(
    const PromptCacheAssessment& assessment, std::string_view question,
    std::string_view choice, std::chrono::milliseconds decided_after) {
    if (!journal_) return;
    core::utils::JsonWriter event;
    {
        auto object = event.object();
        event.kv_str("question", question).comma();
        event.kv_str("choice", choice).comma();
        event.kv_num("context_tokens", assessment.context_tokens).comma();
        event.kv_num("idle_seconds", assessment.idle.count()).comma();
        event.kv_num("decided_after_ms", decided_after.count());
    }
    record("cold_cache_decision", event.view());
}

void AgentJournal::rewind(std::size_t messages_removed) {
    if (!journal_) return;
    core::utils::JsonWriter event;
    {
        auto object = event.object();
        event.kv_num("messages_removed", messages_removed);
    }
    record("rewind", event.view());
}

void AgentJournal::resumed(
    std::span<const core::llm::Message> messages, std::string_view context_summary) {
    if (!journal_) return;
    // A journal that already holds this session recorded its messages as
    // they were made, so a resume names how many it restored instead of
    // copying the whole conversation again (measured ~600 KB a resume).
    const bool recorded = journal_->has_records(session_.session_id);
    core::utils::JsonWriter event;
    {
        auto object = event.object();
        event.kv_str("context_summary", context_summary).comma();
        event.kv_str("working_dir", session_.workspace_view().primary().string()).comma();
        event.kv_str("origin", "resume_snapshot").comma();
        if (recorded) {
            event.kv_num("message_count", messages.size()).comma();
            event.kv_str("messages_in", "journal");
        } else {
            event.key("messages");
            auto array = event.array();
            bool first = true;
            for (const auto& message : messages) {
                if (!first) event.comma();
                first = false;
                event.raw(ExecutionJournal::message_payload(message));
            }
        }
    }
    record("resume", event.view());
}

void AgentJournal::swapped(
    std::string_view event_name, std::size_t messages_before, std::size_t messages_after) {
    if (!journal_) return;
    core::utils::JsonWriter event;
    {
        auto object = event.object();
        event.kv_num("messages_before", messages_before).comma();
        event.kv_num("messages_after", messages_after);
    }
    record(event_name, event.view());
}

} // namespace core::agent
