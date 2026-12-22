#pragma once

/**
 * @file CompactionCoordinator.hpp
 * @brief Runs one history compaction at a time, and the summary written ahead.
 *
 * A compaction is drafted from the conversation as it stands, summarized on a
 * thread of its own, and applied only while the conversation is still the one
 * drafted: a change meanwhile makes the summary stale. Turns opened while a
 * compaction runs wait for it. While the conversation idles with a warm
 * cache, a summary can be written ahead and kept aside until it is wanted.
 *
 * The coordinator owns that lifecycle; the conversation (CompactionHost)
 * drafts and applies, under its own lock.
 */

#include "HistoryCompactionPlanner.hpp"
#include "HistoryCompactor.hpp"
#include "IdleSummary.hpp"

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace core::agent {

/// When an automatic compaction may start.
enum class CompactionTrigger {
    /// Once the history has grown past the auto-compact threshold.
    WhenDue,
    /// Right away, whatever the threshold or auto-compact setting: the
    /// provider refused the request as larger than its context window.
    Now,
};

/// A summary written as a continuation of the conversation's last request,
/// so the provider reads the conversation from its warm cache: that request,
/// and what answered it.
struct CachedCompaction {
    std::shared_ptr<const core::llm::ChatRequest> request;
    std::vector<core::llm::Message> answer;
    /// Whether the provider still holds the request's prefix.
    bool warm = false;
};

/// What a compaction of the conversation as it stands works from.
struct CompactionDraft {
    HistoryCompactionPlan plan;
    std::string active_skill_context;
    std::shared_ptr<core::llm::LLMProvider> provider;
    std::string model;
    /// The conversation as the provider reads it, for its own checkpoint;
    /// null when it cannot make one.
    std::shared_ptr<const core::llm::ChatRequest> native_request;
    std::optional<CachedCompaction> cached;
    /// The history revision the draft describes.
    std::uint64_t revision = 0;
};

/// The conversation a CompactionCoordinator compacts. Each call takes the
/// conversation's own lock; none is made while the coordinator holds its.
class CompactionHost {
public:
    virtual ~CompactionHost() = default;

    /// The conversation as it stands, for a compaction the user asked for.
    [[nodiscard]] virtual CompactionDraft draft_manual() = 0;
    /// A draft when the conversation needs compacting before
    /// @p incoming_tokens more; empty when it does not.
    [[nodiscard]] virtual std::optional<CompactionDraft> draft_automatic(
        CompactionTrigger trigger, std::size_t incoming_tokens) = 0;
    /// A draft continuing the last request, whose answer is final; empty
    /// when nothing can continue it.
    [[nodiscard]] virtual std::optional<CompactionDraft> draft_ahead() = 0;
    /// Replaces the conversation with @p summary. False, changing nothing,
    /// when the conversation moved past the draft.
    [[nodiscard]] virtual bool apply(CompactionDraft draft,
                                     std::string summary,
                                     std::optional<core::llm::ContinuationItem> checkpoint) = 0;
    [[nodiscard]] virtual std::uint64_t revision() const = 0;
    /// A summary request read @p request's cached prefix, which renewed it.
    virtual void cache_renewed(const std::shared_ptr<const core::llm::ChatRequest>& request,
                               std::chrono::system_clock::time_point started_at) = 0;
    virtual void record(const HistoryCompactionReport& report) = 0;
};

class CompactionCoordinator {
public:
    /// Writes a summary on a thread of its own (HistoryCompactor).
    using Summarizer = std::function<void(HistoryCompactionRequest, HistoryCompactionCallbacks)>;
    /// Holds the host alive while a summary is written.
    using KeepAlive = std::function<std::shared_ptr<void>()>;

    struct Callbacks {
        std::function<void(const std::string&)> on_status;
        /// The summary replaced the conversation.
        std::function<void()> on_applied;
        /// The compaction ended; true when it replaced the conversation.
        std::function<void(bool compacted)> on_finished;
    };

    CompactionCoordinator(CompactionHost& host, KeepAlive keep_alive, Summarizer summarizer = {});

    /// Compacts now, as the user asked. Says so, and finishes uncompacted,
    /// when a compaction already runs.
    void compact(HistoryCompactionReason reason, Callbacks callbacks);
    /// Compacts when the conversation needs it. False, doing nothing, when it
    /// does not or a compaction already runs.
    [[nodiscard]] bool compact_if_due(CompactionTrigger trigger,
                                      std::size_t incoming_tokens,
                                      Callbacks callbacks);
    /// Runs @p turn once the running compaction ends. False, keeping
    /// nothing, when none runs.
    [[nodiscard]] bool defer(std::function<void()> turn);

    /// Writes a summary ahead and keeps it aside; @p on_finished hears
    /// whether one was kept.
    void summarize_ahead(std::function<void(const std::string&)> on_status,
                         std::function<void(bool kept)> on_finished);
    /// A summary written ahead still describes the conversation.
    [[nodiscard]] bool holds_summary_ahead() const;
    /// Applies the summary written ahead; false when there is none for the
    /// conversation as it stands.
    [[nodiscard]] bool use_summary_ahead();
    void drop_summary_ahead();

private:
    [[nodiscard]] bool running() const;
    /// Marks a compaction running; false when one already does.
    [[nodiscard]] bool claim();
    /// Ends the running compaction and starts the turns that waited for it.
    void release(const std::function<void(bool)>& on_finished, bool compacted);
    void launch(CompactionDraft draft, HistoryCompactionReason reason, Callbacks callbacks);

    CompactionHost& host_;
    const KeepAlive keep_alive_;
    const Summarizer summarize_;
    mutable std::mutex mutex_;
    bool running_ = false;
    std::vector<std::function<void()>> waiting_turns_;
    IdleSummary ahead_;
};

/// The summary request for @p draft: a continuation of its cached request
/// when it has one, the condensed history otherwise.
[[nodiscard]] HistoryCompactionRequest summary_request(CompactionDraft& draft,
                                                       HistoryCompactionReason reason);

} // namespace core::agent
