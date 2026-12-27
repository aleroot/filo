#pragma once

/**
 * @file AgentJournal.hpp
 * @brief What one agent writes to its session's execution journal.
 *
 * Knows the shape of the agent's records and what it recorded before, so a
 * record refers to text the journal already holds instead of repeating it.
 * The file itself is core::session::ExecutionJournal's. Without a journal
 * every record is a no-op, and a record that fails is logged, never thrown.
 *
 * Not synchronised: its owner guards it with the lock that guards the
 * conversation it records, so records keep the conversation's order.
 */

#include "HistoryMicrocompaction.hpp"
#include "RequestFingerprint.hpp"
#include "../context/SessionContext.hpp"
#include "../llm/Models.hpp"
#include "../session/ExecutionJournal.hpp"

#include <chrono>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>

namespace core::agent {

struct HistoryCompactionReport;
struct PromptCacheAssessment;

class AgentJournal {
public:
    /// Records go to the session @p session names when they are made. It is
    /// the owner's, and outlives this.
    explicit AgentJournal(const core::context::SessionContext& session) noexcept : session_(session) {}

    /// Starts recording into @p journal (null stops) as @p actor, a worker
    /// spawned by @p parent_tool_call_id when that is not empty.
    void open(std::shared_ptr<core::session::ExecutionJournal> journal,
              std::string actor, std::string parent_tool_call_id);

    [[nodiscard]] const std::shared_ptr<core::session::ExecutionJournal>& journal() const noexcept {
        return journal_;
    }
    [[nodiscard]] explicit operator bool() const noexcept { return journal_ != nullptr; }
    /// Whether the agent holds the session's own conversation, not a
    /// worker's or a side conversation.
    [[nodiscard]] bool records_main_conversation() const noexcept { return actor_ == "agent"; }

    /// Appends one record. @p parent_tool_call_id names the call it belongs
    /// to; empty means the agent's own parent, if any.
    void record(std::string_view event, std::string_view payload,
                std::string_view parent_tool_call_id = {}) const noexcept;

    /// A message that joins the conversation.
    void message(const core::llm::Message& message) noexcept;
    /// A tool call or result. A call made by an `exec` script names that
    /// script's call as its parent.
    void tool_event(std::string_view event, const core::llm::Message& message,
                    std::string_view parent_tool_call_id = {}) noexcept;
    /// What a request carries beside its messages, when that changed, and
    /// how its prefix differs from the last request's.
    void request(const core::llm::ChatRequest& request);

    void turn_started(std::string_view provider, std::string_view model, std::string_view mode);
    void turn_ended(bool failed, bool cancelled);

    void compaction(std::string_view summary, std::size_t messages_before, std::size_t messages_retained);
    /// One compaction attempt: how it ended and what its summary cost.
    void compaction_attempt(const HistoryCompactionReport& report) noexcept;
    void microcompaction(const history_microcompaction::Report& report);
    void cold_cache_decision(const PromptCacheAssessment& assessment, std::string_view question,
                             std::string_view choice, std::chrono::milliseconds decided_after);

    void rewind(std::size_t messages_removed);
    /// A saved conversation was loaded.
    void resumed(std::span<const core::llm::Message> messages, std::string_view context_summary);
    /// The conversation was set aside, or came back (@p event).
    void swapped(std::string_view event, std::size_t messages_before, std::size_t messages_after);

private:
    const core::context::SessionContext& session_;
    std::shared_ptr<core::session::ExecutionJournal> journal_;
    std::string actor_ = "agent";
    std::string parent_tool_call_id_;
    /// What the last `request_context` record carried, and for which
    /// session. A record whose tools are the same says so instead of
    /// repeating ~20 KB of schema.
    std::string request_context_;
    std::string request_tools_;
    std::string request_session_id_;
    /// The last request, for the next one's `request_prefix` record.
    std::optional<RequestFingerprint> request_fingerprint_;
    /// Raw tool output recorded as `tool_result`, by call, until its history
    /// message is recorded: when that message carries the same text, it
    /// refers to the result instead of writing the output a second time.
    std::unordered_map<std::string, std::string> tool_results_;
    /// Arguments of the tool calls in recorded assistant messages, by call:
    /// a `tool_start` with the same arguments refers to the message.
    std::unordered_map<std::string, std::string> tool_arguments_;
};

} // namespace core::agent
