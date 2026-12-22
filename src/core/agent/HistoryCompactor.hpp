#pragma once

#include "../llm/LLMProvider.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace core::agent {

enum class HistoryCompactionReason {
    Auto,
    Manual,
    /// Written ahead, while an idle conversation's cache is still warm, and
    /// kept aside until the cache expires.
    Idle,
};

enum class HistoryCompactionApplyStatus {
    Applied,
    Stale,
};

struct HistoryCompactionRequest {
    std::vector<core::llm::Message> history;
    std::shared_ptr<core::llm::LLMProvider> provider;
    std::string model;
    HistoryCompactionReason reason = HistoryCompactionReason::Auto;
    /// When set, the checkpoint is asked as a continuation of this request,
    /// already in the provider's prompt cache: its tools, system prompt and
    /// messages, then `history` (only what followed it), then the
    /// instruction. The summary then re-reads the warm cache instead of
    /// sending the conversation again under a new prefix.
    std::shared_ptr<const core::llm::ChatRequest> cached_request;
    /// The conversation to summarize on its own when the continuation of
    /// `cached_request` is answered with a tool call, which a model paused in
    /// the middle of its work may do. Empty: that attempt fails instead.
    std::vector<core::llm::Message> standalone_history = {};
    /// Whether the summary request marks cache breakpoints. Only a
    /// continuation of a cached request that is still warm reads anything
    /// back; any other summary request is a prefix sent once, and writing it
    /// to the cache would only cost more (see ChatRequest::cache_prefix).
    bool cache_prefix = false;
    /// The conversation exactly as `provider` reads it: its last request
    /// followed by the messages that answered it. When set and the provider
    /// supports native compaction, its own checkpoint of this conversation is
    /// requested beside the summary (see ChatRequest::native_compaction).
    std::shared_ptr<const core::llm::ChatRequest> native_request;
};

/// How one compaction attempt ended.
enum class HistoryCompactionOutcome {
    Applied,
    /// A summary was written but the conversation had moved on.
    Stale,
    Failed,
};

/// What one attempt did and cost, for the record.
struct HistoryCompactionReport {
    HistoryCompactionReason reason = HistoryCompactionReason::Auto;
    HistoryCompactionOutcome outcome = HistoryCompactionOutcome::Failed;
    /// Why a failed attempt failed; empty otherwise.
    std::string error = {};
    /// The usage of its summary requests, when the provider reported one.
    core::llm::TokenUsage usage = {};
    /// Whether the summary continued the conversation's cached request.
    bool continued_cached_request = false;
};

struct HistoryCompactionCallbacks {
    std::function<void(const std::string&)> on_status;
    /// The portable summary, and the provider's own checkpoint when one was
    /// requested and produced. A checkpoint never arrives without a summary.
    std::function<HistoryCompactionApplyStatus(
        std::string, std::optional<core::llm::ContinuationItem>)> on_summary;
    /// Called once per attempt that started, whatever its outcome, before
    /// on_finished.
    std::function<void(const HistoryCompactionReport&)> on_report;
    std::function<void()> on_finished;
};

class HistoryCompactor {
public:
    void compact_async(HistoryCompactionRequest request,
                       HistoryCompactionCallbacks callbacks) const;

private:
    [[nodiscard]] static core::llm::ChatRequest build_request(
        const HistoryCompactionRequest& request);
};

} // namespace core::agent
