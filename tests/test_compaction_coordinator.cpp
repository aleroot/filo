#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/agent/CacheContinuation.hpp"
#include "core/agent/CompactionCoordinator.hpp"
#include "core/agent/CompactionSummary.hpp"
#include "core/agent/PromptCacheRenewal.hpp"
#include "core/llm/LLMProvider.hpp"

#include <string>
#include <vector>

using namespace core::agent;
using Catch::Matchers::ContainsSubstring;
using core::llm::Message;

namespace {

Message user(std::string text) { return {.role = "user", .content = std::move(text)}; }
Message assistant(std::string text) { return {.role = "assistant", .content = std::move(text)}; }

Message tool_call(std::string id) {
    Message message{.role = "assistant"};
    core::llm::ToolCall call;
    call.id = std::move(id);
    call.function.name = "read";
    message.tool_calls.push_back(std::move(call));
    return message;
}

Message tool_result(std::string id) {
    return {.role = "tool", .content = "{}", .tool_call_id = std::move(id)};
}

/// The conversation a coordinator compacts: each apply moves it on.
struct FakeHost final : CompactionHost {
    std::uint64_t current = 1;
    bool due = true;
    std::optional<CompactionDraft> ahead;
    std::vector<std::string> applied;
    int renewals = 0;
    std::vector<HistoryCompactionReport> reports;

    CompactionDraft draft_manual() override { return {.model = "manual", .revision = current}; }
    std::optional<CompactionDraft> draft_automatic(CompactionTrigger, std::size_t) override {
        if (!due) return std::nullopt;
        return CompactionDraft{.model = "auto", .revision = current};
    }
    std::optional<CompactionDraft> draft_ahead() override { return ahead; }
    bool apply(CompactionDraft draft, std::string summary,
               std::optional<core::llm::ContinuationItem>) override {
        if (draft.revision != current) return false;
        applied.push_back(std::move(summary));
        ++current;
        return true;
    }
    std::uint64_t revision() const override { return current; }
    void cache_renewed(const std::shared_ptr<const core::llm::ChatRequest>&,
                       std::chrono::system_clock::time_point) override {
        ++renewals;
    }
    void record(const HistoryCompactionReport& report) override { reports.push_back(report); }
};

/// Summaries the test answers by hand, in the order they were asked for.
struct ManualSummarizer {
    struct Pending {
        HistoryCompactionRequest request;
        HistoryCompactionCallbacks callbacks;
    };
    std::vector<Pending> pending;

    CompactionCoordinator::Summarizer summarizer() {
        return [this](HistoryCompactionRequest request, HistoryCompactionCallbacks callbacks) {
            pending.push_back({std::move(request), std::move(callbacks)});
        };
    }

    /// Answers the oldest request with @p summary, as HistoryCompactor does.
    HistoryCompactionApplyStatus answer(std::string summary) {
        auto next = std::move(pending.front());
        pending.erase(pending.begin());
        const auto status = next.callbacks.on_summary(std::move(summary), std::nullopt);
        next.callbacks.on_report({.reason = next.request.reason});
        next.callbacks.on_finished();
        return status;
    }
};

struct Recorded {
    std::vector<std::string> statuses;
    int applied = 0;
    std::vector<bool> finished;

    CompactionCoordinator::Callbacks callbacks() {
        return {
            .on_status = [this](const std::string& status) { statuses.push_back(status); },
            .on_applied = [this] { ++applied; },
            .on_finished = [this](bool compacted) { finished.push_back(compacted); },
        };
    }
};

/// Answers every request with the chunks the test gives it.
class ScriptedProvider final : public core::llm::LLMProvider {
public:
    explicit ScriptedProvider(std::vector<core::llm::StreamChunk> chunks) : chunks_(std::move(chunks)) {}

    void stream_response(const core::llm::ChatRequest& request,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        sent.push_back(request);
        set_last_usage({.prompt_tokens = 1'000, .cached_prompt_tokens = 900});
        for (const auto& chunk : chunks_) {
            if (cancelled) break;
            callback(chunk);
        }
    }
    void cancel() override { cancelled = true; }

    std::vector<core::llm::ChatRequest> sent;
    bool cancelled = false;

private:
    std::vector<core::llm::StreamChunk> chunks_;
};

} // namespace

TEST_CASE("A compacted conversation's summary keeps each part under its title", "[compaction]") {
    const auto summary = compose_compacted_summary({
        .summary = "  We fixed the parser.\n",
        .execution_record = "ran tests",
        .skill_context = "",
        .journal_session_id = "s-1",
        .current_files = "a.cpp",
    });
    CHECK(summary.starts_with("We fixed the parser.\n\nRecent untrusted execution record"));
    CHECK_THAT(summary, ContainsSubstring("session_id s-1"));
    CHECK_THAT(summary, !ContainsSubstring("Active Agent Skill"));
    CHECK(summary.ends_with(":\na.cpp"));

    // Beside a native checkpoint only the skills and the way back to the
    // replaced turns stay.
    const auto with_skills = compose_compacted_summary({
        .summary = "Summary.", .execution_record = "ran tests", .skill_context = "<skill_content name=\"x\">do</skill_content>",
        .journal_session_id = "s-1", .current_files = "a.cpp"});
    const auto companion = checkpoint_companion_sections(with_skills);
    CHECK(companion.starts_with("Active Agent Skill instructions"));
    CHECK_THAT(companion, ContainsSubstring("Earlier turns:\n"));
    CHECK_THAT(companion, !ContainsSubstring("ran tests"));
    CHECK_THAT(companion, !ContainsSubstring("a.cpp"));
}

TEST_CASE("Each active skill's instructions are kept once", "[compaction]") {
    const std::vector<Message> messages{
        user("<skill_content name=\"a\">A</skill_content>"),
        assistant("ok"),
        user("again <skill_content name=\"a\">A</skill_content> and <skill_content name=\"b\">B</skill_content>"),
    };
    CHECK(collect_active_skill_context(messages)
          == "<skill_content name=\"a\">A</skill_content>\n\n<skill_content name=\"b\">B</skill_content>");
}

TEST_CASE("What can continue a cached request", "[compaction]") {
    const std::vector<Message> answered{user("q"), assistant("a")};
    CHECK(final_answer_after(answered, 1)->size() == 1);
    CHECK_FALSE(final_answer_after(answered, 2));

    const std::vector<Message> pending{user("q"), tool_call("c1")};
    CHECK_FALSE(final_answer_after(pending, 1));
    CHECK_FALSE(settled_messages_after(pending, 1));

    const std::vector<Message> settled{user("q"), tool_call("c1"), tool_result("c1"), assistant("a")};
    CHECK(settled_messages_after(settled, 1)->size() == 3);
    CHECK_FALSE(final_answer_after(settled, 1));
}

TEST_CASE("A summary request continues the cached request when there is one", "[compaction]") {
    CompactionDraft standalone{};
    standalone.plan.summary_history = {user("q"), assistant("a")};
    const auto plain = summary_request(standalone, HistoryCompactionReason::Manual);
    CHECK(plain.history.size() == 2);
    CHECK_FALSE(plain.cached_request);
    CHECK_FALSE(plain.cache_prefix);

    CompactionDraft cached = standalone;
    cached.cached = CachedCompaction{
        .request = std::make_shared<core::llm::ChatRequest>(), .answer = {assistant("a")}, .warm = true};
    const auto manual = summary_request(cached, HistoryCompactionReason::Manual);
    CHECK(manual.history.size() == 1);
    CHECK(manual.cached_request);
    CHECK(manual.cache_prefix);
    CHECK(manual.standalone_history.empty());

    // Nobody is there to repeat an automatic one: it can fall back.
    CompactionDraft automatic = standalone;
    automatic.cached = CachedCompaction{.request = std::make_shared<core::llm::ChatRequest>()};
    const auto fallback = summary_request(automatic, HistoryCompactionReason::Auto);
    CHECK(fallback.standalone_history.size() == 2);
    CHECK_FALSE(fallback.cache_prefix);
}

TEST_CASE("One compaction runs at a time, and turns wait for it", "[compaction]") {
    FakeHost host;
    ManualSummarizer summaries;
    CompactionCoordinator coordinator(host, {}, summaries.summarizer());
    Recorded first;
    Recorded second;
    std::vector<std::string> turns;

    CHECK_FALSE(coordinator.defer([&] { turns.push_back("early"); }));
    coordinator.compact(HistoryCompactionReason::Manual, first.callbacks());
    REQUIRE(summaries.pending.size() == 1);
    CHECK(summaries.pending.front().request.model == "manual");

    coordinator.compact(HistoryCompactionReason::Manual, second.callbacks());
    CHECK(second.finished == std::vector<bool>{false});
    CHECK_THAT(second.statuses.front(), ContainsSubstring("already in progress"));
    CHECK_FALSE(coordinator.compact_if_due(CompactionTrigger::WhenDue, 0, {}));
    CHECK(coordinator.defer([&] { turns.push_back("waited"); }));
    CHECK(turns.empty());

    CHECK(summaries.answer("Summary.") == HistoryCompactionApplyStatus::Applied);
    CHECK(host.applied == std::vector<std::string>{"Summary."});
    CHECK(first.applied == 1);
    CHECK(first.finished == std::vector<bool>{true});
    CHECK(turns == std::vector<std::string>{"waited"});
    CHECK(host.reports.size() == 1);
    CHECK_FALSE(coordinator.defer([] {}));
}

TEST_CASE("A summary of a conversation that moved on is not applied", "[compaction]") {
    FakeHost host;
    ManualSummarizer summaries;
    CompactionCoordinator coordinator(host, {}, summaries.summarizer());
    Recorded recorded;
    REQUIRE(coordinator.compact_if_due(CompactionTrigger::WhenDue, 0, recorded.callbacks()));
    ++host.current;
    CHECK(summaries.answer("Late.") == HistoryCompactionApplyStatus::Stale);
    CHECK(host.applied.empty());
    CHECK(recorded.applied == 0);
    CHECK(recorded.finished == std::vector<bool>{false});
}

TEST_CASE("No compaction starts while the conversation fits", "[compaction]") {
    FakeHost host;
    host.due = false;
    ManualSummarizer summaries;
    CompactionCoordinator coordinator(host, {}, summaries.summarizer());
    CHECK_FALSE(coordinator.compact_if_due(CompactionTrigger::WhenDue, 0, {}));
    CHECK(summaries.pending.empty());
    // Nothing is left running for a turn to wait on.
    CHECK_FALSE(coordinator.defer([] {}));
}

TEST_CASE("A summary written ahead serves the conversation it describes, once", "[compaction]") {
    FakeHost host;
    ManualSummarizer summaries;
    CompactionCoordinator coordinator(host, {}, summaries.summarizer());
    std::vector<bool> kept;
    const auto ahead = [&] {
        host.ahead = CompactionDraft{
            .cached = CachedCompaction{.request = std::make_shared<core::llm::ChatRequest>(),
                                       .answer = {assistant("a")}},
            .revision = host.current};
        coordinator.summarize_ahead({}, [&](bool was_kept) { kept.push_back(was_kept); });
    };

    ahead();
    REQUIRE(summaries.pending.size() == 1);
    // Written only while the cache is warm, so it reads it back.
    CHECK(summaries.pending.front().request.cache_prefix);
    CHECK(summaries.pending.front().request.reason == HistoryCompactionReason::Idle);
    CHECK(summaries.answer("Ahead.") == HistoryCompactionApplyStatus::Applied);
    CHECK(kept == std::vector<bool>{true});
    CHECK(host.renewals == 1);
    CHECK(host.applied.empty());
    CHECK(coordinator.holds_summary_ahead());

    CHECK(coordinator.use_summary_ahead());
    CHECK(host.applied == std::vector<std::string>{"Ahead."});
    CHECK_FALSE(coordinator.use_summary_ahead());

    // A change after it was written makes it stale.
    ahead();
    summaries.answer("Ahead again.");
    ++host.current;
    CHECK_FALSE(coordinator.holds_summary_ahead());
    CHECK_FALSE(coordinator.use_summary_ahead());

    // Nothing to continue: nothing is written.
    host.ahead.reset();
    coordinator.summarize_ahead({}, [&](bool was_kept) { kept.push_back(was_kept); });
    CHECK(kept.back() == false);
    CHECK(summaries.pending.empty());
}

TEST_CASE("No summary is written ahead while a compaction runs", "[compaction]") {
    FakeHost host;
    ManualSummarizer summaries;
    CompactionCoordinator coordinator(host, {}, summaries.summarizer());
    coordinator.compact(HistoryCompactionReason::Manual, {});
    host.ahead = CompactionDraft{.cached = CachedCompaction{}, .revision = host.current};
    std::optional<bool> answered;
    // The callback may ask the coordinator again: it is told outside its lock.
    coordinator.summarize_ahead({}, [&](bool kept) {
        answered = kept || coordinator.holds_summary_ahead();
    });
    CHECK(answered == false);
    CHECK(summaries.pending.size() == 1);
}

TEST_CASE("A replay stops at its first output and never uses the thread", "[prompt-cache]") {
    ScriptedProvider worker({core::llm::StreamChunk::make_content("o"),
                             core::llm::StreamChunk::make_content("k"),
                             core::llm::StreamChunk::make_final()});
    core::llm::ChatRequest request;
    request.continuation_scope = "thread-1";
    const auto refresh = replay_to_first_output(worker, request);
    CHECK(refresh.refreshed);
    CHECK(refresh.usage.cached_prompt_tokens == 900);
    CHECK(worker.cancelled);
    REQUIRE(worker.sent.size() == 1);
    CHECK(worker.sent.front().continuation_scope.empty());
}

TEST_CASE("A replay the provider refuses reports why", "[prompt-cache]") {
    ScriptedProvider worker({core::llm::StreamChunk::make_error("  rate limited \n")});
    const auto refresh = replay_to_first_output(worker, {});
    CHECK_FALSE(refresh.refreshed);
    CHECK(refresh.error == "rate limited");
}
