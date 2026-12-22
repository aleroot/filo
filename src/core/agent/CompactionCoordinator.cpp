#include "CompactionCoordinator.hpp"

#include <atomic>
#include <utility>

namespace core::agent {

namespace {

constexpr std::string_view kAlreadyCompacting =
    "\n\xe2\x84\xb9  A history compaction is already in progress.\n";

} // namespace

HistoryCompactionRequest summary_request(CompactionDraft& draft, HistoryCompactionReason reason) {
    auto& cached = draft.cached;
    return HistoryCompactionRequest{
        // Continuing the cached request reads the conversation at the cache
        // price; a standalone summary request re-reads all of it at full price.
        .history = cached ? std::move(cached->answer) : draft.plan.summary_history,
        .provider = draft.provider,
        .model = draft.model,
        .reason = reason,
        .cached_request = cached ? cached->request : nullptr,
        // Nobody is there to repeat an automatic one that got no summary.
        .standalone_history = cached && reason == HistoryCompactionReason::Auto
            ? draft.plan.summary_history
            : std::vector<core::llm::Message>{},
        .cache_prefix = cached && cached->warm,
        .native_request = draft.native_request,
    };
}

CompactionCoordinator::CompactionCoordinator(CompactionHost& host,
                                             KeepAlive keep_alive,
                                             Summarizer summarizer)
    : host_(host),
      keep_alive_(std::move(keep_alive)),
      summarize_(summarizer ? std::move(summarizer)
                            : Summarizer([](HistoryCompactionRequest request,
                                            HistoryCompactionCallbacks callbacks) {
                                  HistoryCompactor{}.compact_async(std::move(request),
                                                                   std::move(callbacks));
                              })) {}

void CompactionCoordinator::compact(HistoryCompactionReason reason, Callbacks callbacks) {
    if (!claim()) {
        if (callbacks.on_status) callbacks.on_status(std::string(kAlreadyCompacting));
        if (callbacks.on_finished) callbacks.on_finished(false);
        return;
    }
    launch(host_.draft_manual(), reason, std::move(callbacks));
}

bool CompactionCoordinator::compact_if_due(CompactionTrigger trigger,
                                           std::size_t incoming_tokens,
                                           Callbacks callbacks) {
    // Claimed before drafting, so a turn that opens meanwhile waits for it.
    if (!claim()) return false;
    auto draft = host_.draft_automatic(trigger, incoming_tokens);
    if (!draft) {
        release({}, false);
        return false;
    }
    launch(std::move(*draft), HistoryCompactionReason::Auto, std::move(callbacks));
    return true;
}

bool CompactionCoordinator::defer(std::function<void()> turn) {
    std::lock_guard lock(mutex_);
    if (!running_) return false;
    waiting_turns_.push_back(std::move(turn));
    return true;
}

void CompactionCoordinator::summarize_ahead(std::function<void(const std::string&)> on_status,
                                            std::function<void(bool kept)> on_finished) {
    // Told outside the lock: the callback may ask the coordinator again.
    const auto finish_unkept = [&] {
        if (on_finished) on_finished(false);
    };
    const auto writable = [this](std::uint64_t revision) {
        std::lock_guard lock(mutex_);
        return !running_ && ahead_.begin(revision);
    };
    if (running()) return finish_unkept();
    auto draft = host_.draft_ahead();
    if (!draft || !draft->cached || !writable(draft->revision)) return finish_unkept();

    const auto keep = keep_alive_ ? keep_alive_() : nullptr;
    const auto revision = draft->revision;
    const auto cached_request = draft->cached->request;
    auto kept = std::make_shared<std::atomic<bool>>(false);
    const auto started_at = std::chrono::system_clock::now();
    auto request = summary_request(*draft, HistoryCompactionReason::Idle);
    // Written only while the cache is warm: it reads it back.
    request.cache_prefix = true;
    summarize_(
        std::move(request),
        HistoryCompactionCallbacks{
            .on_status = std::move(on_status),
            .on_summary =
                [this, keep, revision, kept, started_at, cached_request,
                 plan = std::move(draft->plan),
                 skill_context = std::move(draft->active_skill_context)](
                    std::string text, std::optional<core::llm::ContinuationItem> checkpoint) mutable {
                    host_.cache_renewed(cached_request, started_at);
                    if (host_.revision() != revision) return HistoryCompactionApplyStatus::Stale;
                    std::lock_guard lock(mutex_);
                    ahead_.keep(revision, IdleSummary::Summary{
                        .text = std::move(text),
                        .plan = std::move(plan),
                        .active_skill_context = std::move(skill_context),
                        .checkpoint = std::move(checkpoint),
                    });
                    kept->store(true, std::memory_order_release);
                    return HistoryCompactionApplyStatus::Applied;
                },
            .on_report = [this, keep](const HistoryCompactionReport& report) { host_.record(report); },
            .on_finished = [this, keep, kept, on_finished = std::move(on_finished)] {
                {
                    std::lock_guard lock(mutex_);
                    ahead_.finish();
                }
                if (on_finished) on_finished(kept->load(std::memory_order_acquire));
            },
        });
}

bool CompactionCoordinator::holds_summary_ahead() const {
    const auto revision = host_.revision();
    std::lock_guard lock(mutex_);
    return ahead_.holds(revision);
}

bool CompactionCoordinator::use_summary_ahead() {
    const auto revision = host_.revision();
    std::optional<IdleSummary::Summary> summary;
    {
        std::lock_guard lock(mutex_);
        summary = ahead_.take(revision);
    }
    if (!summary) return false;
    return host_.apply(CompactionDraft{
                           .plan = std::move(summary->plan),
                           .active_skill_context = std::move(summary->active_skill_context),
                           .revision = revision,
                       },
                       std::move(summary->text),
                       std::move(summary->checkpoint));
}

void CompactionCoordinator::drop_summary_ahead() {
    std::lock_guard lock(mutex_);
    ahead_.clear();
}

bool CompactionCoordinator::running() const {
    std::lock_guard lock(mutex_);
    return running_;
}

bool CompactionCoordinator::claim() {
    std::lock_guard lock(mutex_);
    return !std::exchange(running_, true);
}

void CompactionCoordinator::release(const std::function<void(bool)>& on_finished, bool compacted) {
    std::vector<std::function<void()>> waiting;
    {
        std::lock_guard lock(mutex_);
        running_ = false;
        waiting.swap(waiting_turns_);
    }
    if (on_finished) on_finished(compacted);
    for (auto& turn : waiting) turn();
}

void CompactionCoordinator::launch(CompactionDraft draft,
                                   HistoryCompactionReason reason,
                                   Callbacks callbacks) {
    const auto keep = keep_alive_ ? keep_alive_() : nullptr;
    auto applied = std::make_shared<std::atomic<bool>>(false);
    auto request = summary_request(draft, reason);
    summarize_(
        std::move(request),
        HistoryCompactionCallbacks{
            .on_status = std::move(callbacks.on_status),
            .on_summary =
                [this, keep, applied, draft = std::move(draft),
                 on_applied = std::move(callbacks.on_applied)](
                    std::string summary, std::optional<core::llm::ContinuationItem> checkpoint) mutable {
                    if (!host_.apply(std::move(draft), std::move(summary), std::move(checkpoint))) {
                        return HistoryCompactionApplyStatus::Stale;
                    }
                    applied->store(true, std::memory_order_release);
                    if (on_applied) on_applied();
                    return HistoryCompactionApplyStatus::Applied;
                },
            .on_report = [this, keep](const HistoryCompactionReport& report) { host_.record(report); },
            .on_finished = [this, keep, applied, on_finished = std::move(callbacks.on_finished)] {
                release(on_finished, applied->load(std::memory_order_acquire));
            },
        });
}

} // namespace core::agent
