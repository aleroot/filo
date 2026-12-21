#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/agent/Agent.hpp"
#include "core/llm/ContextOverflow.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/llm/Models.hpp"
#include "core/session/SessionStore.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/tools/Tool.hpp"
#include "TestSessionContext.hpp"
#include <algorithm>
#include <atomic>
#include <filesystem>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace {

class MockProvider : public core::llm::LLMProvider {
public:
    core::llm::ProviderCapabilities caps;
    std::function<void(const core::llm::ChatRequest&, std::function<void(const core::llm::StreamChunk&)>)> on_stream;
    int max_context_tokens = 0;

    MockProvider() {
        caps.supports_tool_calls = true;
    }

    core::llm::ProviderCapabilities capabilities() const override {
        return caps;
    }

    void stream_response(
        const core::llm::ChatRequest& req,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        if (on_stream) {
            on_stream(req, callback);
        } else {
            callback(core::llm::StreamChunk::make_final());
        }
    }

    int max_context_size() const noexcept override {
        return max_context_tokens;
    }
};

class CompactLoopTool final : public core::tools::Tool {
public:
    core::tools::ToolDefinition get_definition() const override {
        return {.name = "test_compaction_loop", .title = "Compaction test",
                .description = "Returns a large result.", .parameters = {},
                .annotations = {.read_only_hint = true}};
    }
    std::string execute(const std::string&, const core::context::SessionContext&) override {
        return std::string(4000, 'x');
    }
};

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(std::filesystem::path p) : path(std::move(p)) {
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

bool is_compaction_request(const core::llm::ChatRequest& request) {
    return !request.messages.empty()
        && request.messages.back().content.find("continuation checkpoint")
            != std::string::npos;
}

/// A long answer that is not one character repeated, which the reply loop
/// guard would stop as a run-on.
std::string long_answer(std::size_t size) {
    std::string text;
    for (std::size_t i = 0; text.size() < size; ++i) text += "w" + std::to_string(i) + ' ';
    text.resize(size);
    return text;
}

} // namespace

TEST_CASE("Agent compacts after tool results before continuing a turn", "[agent][session][compaction]") {
    auto provider = std::make_shared<MockProvider>();
    provider->caps.supports_mid_turn_compaction = true;
    auto& tools = core::tools::ToolManager::get_instance();
    tools.register_tool(std::make_shared<CompactLoopTool>());
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tools, test_support::make_workspace_session_context());
    agent->set_auto_compact_threshold(200);
    std::atomic<int> normal_requests{0};
    std::atomic<bool> compacted{false};
    std::atomic<bool> continued_after_compaction{false};
    provider->on_stream = [&](const core::llm::ChatRequest& req, auto callback) {
        if (is_compaction_request(req)) {
            compacted.store(true);
            callback(core::llm::StreamChunk::make_content("Checkpoint for continuing."));
        } else if (normal_requests.fetch_add(1) == 0) {
            core::llm::ToolCall call;
            call.id = "call_compact";
            call.function.name = "test_compaction_loop";
            call.function.arguments = "{}";
            callback(core::llm::StreamChunk::make_tools({call}));
        } else {
            continued_after_compaction.store(compacted.load());
            agent->set_auto_compact_threshold(0);
            callback(core::llm::StreamChunk::make_content("Done."));
        }
        callback(core::llm::StreamChunk::make_final());
    };
    std::promise<void> done;
    auto future = done.get_future();
    agent->send_message("Use the tool.", [](const std::string&) {},
                        [](const std::string&, const std::string&) {}, [&] { done.set_value(); });
    REQUIRE(future.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
    CHECK(compacted.load());
    CHECK(continued_after_compaction.load());
}

TEST_CASE("Agent compacts before continuing a turn the provider left open",
          "[agent][session][compaction][continuation]") {
    auto provider = std::make_shared<MockProvider>();
    provider->caps.supports_mid_turn_compaction = true;
    auto agent = std::make_shared<core::agent::Agent>(
        provider, core::tools::ToolManager::get_instance(),
        test_support::make_workspace_session_context());
    agent->set_auto_compact_threshold(200);
    std::atomic<int> normal_requests{0};
    std::atomic<bool> compacted{false};
    std::atomic<bool> continued_after_compaction{false};
    provider->on_stream = [&](const core::llm::ChatRequest& req, auto callback) {
        if (is_compaction_request(req)) {
            compacted.store(true);
            callback(core::llm::StreamChunk::make_content("Checkpoint for continuing."));
            callback(core::llm::StreamChunk::make_final());
        } else if (normal_requests.fetch_add(1) == 0) {
            // A long progress report that leaves the turn open.
            callback(core::llm::StreamChunk::make_content(long_answer(4000)));
            callback(core::llm::StreamChunk::make_final(
                "", false, core::llm::OpenTurn::Unfinished));
        } else {
            continued_after_compaction.store(compacted.load());
            agent->set_auto_compact_threshold(0);
            callback(core::llm::StreamChunk::make_content("Done."));
            callback(core::llm::StreamChunk::make_final());
        }
    };
    std::promise<void> done;
    auto future = done.get_future();
    agent->send_message("Fix it.", [](const std::string&) {},
                        [](const std::string&, const std::string&) {}, [&] { done.set_value(); });
    REQUIRE(future.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
    CHECK(normal_requests.load() == 2);
    CHECK(compacted.load());
    CHECK(continued_after_compaction.load());
}

TEST_CASE("Agent compacts before a prompt that would push the conversation past the threshold",
          "[agent][session][compaction]") {
    // codex-rs #68618: the incoming prompt counts, but is not summarized.
    auto provider = std::make_shared<MockProvider>();
    auto agent = std::make_shared<core::agent::Agent>(
        provider, core::tools::ToolManager::get_instance(),
        test_support::make_workspace_session_context());
    agent->set_auto_compact_threshold(0);
    const std::string prompt = "LARGE-PROMPT " + long_answer(4000);
    std::mutex mutex;
    std::vector<std::string> events;
    provider->on_stream = [&](const core::llm::ChatRequest& req, auto callback) {
        {
            std::lock_guard lock(mutex);
            if (is_compaction_request(req)) {
                const bool summarized = std::ranges::any_of(req.messages, [](const auto& message) {
                    return message.content.contains("LARGE-PROMPT");
                });
                events.push_back(summarized ? "compaction with prompt" : "compaction");
            } else {
                const bool carries = !req.messages.empty()
                    && req.messages.back().content.contains("LARGE-PROMPT");
                events.push_back(carries ? "request with prompt" : "request");
            }
        }
        if (is_compaction_request(req)) {
            agent->set_auto_compact_threshold(0);
            callback(core::llm::StreamChunk::make_content("Checkpoint for continuing."));
        } else {
            callback(core::llm::StreamChunk::make_content("ok"));
        }
        callback(core::llm::StreamChunk::make_final());
    };
    const auto send = [&](const std::string& text) {
        std::promise<void> done;
        auto future = done.get_future();
        agent->send_message(text, [](const std::string&) {},
                            [](const std::string&, const std::string&) {},
                            [&] { done.set_value(); });
        REQUIRE(future.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
    };

    send("hi");
    const auto before = agent->context_window_snapshot().estimated_context_tokens;
    // The history alone stays below the threshold; with the prompt it is past it.
    agent->set_auto_compact_threshold(static_cast<int>(before) + 300);
    send(prompt);

    std::lock_guard lock(mutex);
    CHECK(events == std::vector<std::string>{"request", "compaction", "request with prompt"});
}

TEST_CASE("Agent counts the context updates a prompt brings toward pre-turn compaction",
          "[agent][session][compaction]") {
    // A task-state update joins the conversation with the prompt; together
    // they push it past the threshold, and the update is summarized with it.
    auto provider = std::make_shared<MockProvider>();
    auto agent = std::make_shared<core::agent::Agent>(
        provider, core::tools::ToolManager::get_instance(),
        test_support::make_workspace_session_context());
    agent->set_auto_compact_threshold(0);
    std::mutex mutex;
    std::vector<std::string> events;
    provider->on_stream = [&](const core::llm::ChatRequest& req, auto callback) {
        const bool compaction = is_compaction_request(req);
        {
            std::lock_guard lock(mutex);
            const bool goal = std::ranges::any_of(req.messages, [](const auto& message) {
                return message.content.contains("GOAL-MARKER");
            });
            events.push_back(std::string(compaction ? "compaction" : "request")
                             + (goal ? " with goal" : ""));
        }
        if (compaction) agent->set_auto_compact_threshold(0);
        callback(core::llm::StreamChunk::make_content(
            compaction ? "Checkpoint for continuing." : "ok"));
        callback(core::llm::StreamChunk::make_final());
    };
    const auto send = [&](const std::string& text) {
        std::promise<void> done;
        auto future = done.get_future();
        agent->send_message(text, [](const std::string&) {},
                            [](const std::string&, const std::string&) {},
                            [&] { done.set_value(); });
        REQUIRE(future.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
    };

    send("hi");
    const auto before = agent->context_window_snapshot().estimated_context_tokens;
    agent->set_session_goal(core::session::SessionGoal{
        .objective = "GOAL-MARKER " + long_answer(4000)});
    // The prompt alone stays far below the margin; the update does not.
    agent->set_auto_compact_threshold(static_cast<int>(before) + 300);
    send("go");

    std::lock_guard lock(mutex);
    REQUIRE(events.size() == 3);
    CHECK(events[0] == "request");
    CHECK(events[1] == "compaction with goal");
    CHECK(events[2].starts_with("request"));
}

TEST_CASE("Context overflow errors are recognized in each provider's wording",
          "[agent][compaction][overflow]") {
    using core::llm::is_context_overflow_error;
    CHECK(is_context_overflow_error(
        R"json({"type":"error","error":{"type":"invalid_request_error","message":"invalid params, context window exceeds limit (2013)"}})json"));
    CHECK(is_context_overflow_error("prompt is too long: 210000 tokens > 200000 maximum"));
    CHECK(is_context_overflow_error("This model's maximum context length is 128000 tokens."));
    CHECK(is_context_overflow_error("Your input exceeds the context window of this model"));
    CHECK(is_context_overflow_error("k3-256k supports only 256K context."));
    CHECK(is_context_overflow_error("Prompt 超长"));
    // MiniMax's bare invalid-params code says nothing about the context.
    CHECK_FALSE(is_context_overflow_error("invalid params, unknown model 'X' (2013)"));
    CHECK_FALSE(is_context_overflow_error("supports only 3 tools"));
    CHECK_FALSE(is_context_overflow_error("rate limit exceeded"));
}

namespace {
/// Runs one turn against a provider that refuses the first @p refusals
/// normal requests as larger than the context window.
struct OverflowRun {
    int normal_requests = 0;
    bool compacted = false;
    std::string text;
};
OverflowRun run_overflow_turn(int refusals, int threshold) {
    auto provider = std::make_shared<MockProvider>();
    auto agent = std::make_shared<core::agent::Agent>(
        provider, core::tools::ToolManager::get_instance(),
        test_support::make_workspace_session_context());
    agent->set_auto_compact_threshold(threshold);
    std::atomic<int> normal_requests{0};
    std::atomic<bool> compacted{false};
    provider->on_stream = [&](const core::llm::ChatRequest& req, auto callback) {
        if (is_compaction_request(req)) {
            compacted.store(true);
            callback(core::llm::StreamChunk::make_content("Checkpoint for continuing."));
            callback(core::llm::StreamChunk::make_final());
        } else if (normal_requests.fetch_add(1) < refusals) {
            auto refusal = core::llm::StreamChunk::make_error(
                "\nMiniMax error 2013: invalid params, context window exceeds limit");
            refusal.context_overflow = true;
            callback(refusal);
        } else {
            callback(core::llm::StreamChunk::make_content("Done."));
            callback(core::llm::StreamChunk::make_final());
        }
    };
    std::mutex text_mutex;
    std::string text;
    std::promise<void> done;
    auto future = done.get_future();
    agent->send_message(
        "Summarize the repository.",
        [&](const std::string& chunk) { std::lock_guard lock(text_mutex); text += chunk; },
        [](const std::string&, const std::string&) {}, [&] { done.set_value(); });
    REQUIRE(future.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
    std::lock_guard lock(text_mutex);
    return {normal_requests.load(), compacted.load(), text};
}
} // namespace

TEST_CASE("Agent compacts and sends again when the provider refuses an oversized request",
          "[agent][session][compaction][overflow]") {
    // Far below the trigger, without mid-turn compaction: only the refusal
    // starts it.
    const auto run = run_overflow_turn(1, 1'000'000);
    CHECK(run.compacted);
    CHECK(run.normal_requests == 2);
    CHECK_THAT(run.text, Catch::Matchers::ContainsSubstring("Done."));
    CHECK_THAT(run.text, !Catch::Matchers::ContainsSubstring("MiniMax error 2013"));
}

TEST_CASE("Agent gives up when a compacted request is still too large",
          "[agent][session][compaction][overflow]") {
    const auto run = run_overflow_turn(2, 1'000'000);
    CHECK(run.compacted);
    CHECK(run.normal_requests == 2);
    CHECK_THAT(run.text, Catch::Matchers::ContainsSubstring("context window exceeds limit"));
}

TEST_CASE("Agent compacts an oversized request even with auto-compaction off",
          "[agent][session][compaction][overflow]") {
    // The refused request cannot be sent as it is; ending the turn is worse.
    const auto run = run_overflow_turn(1, 0);
    CHECK(run.compacted);
    CHECK(run.normal_requests == 2);
    CHECK_THAT(run.text, Catch::Matchers::ContainsSubstring("Done."));
}

TEST_CASE("Agent auto-compaction triggers when threshold exceeded", "[agent][session]") {
    auto provider = std::make_shared<MockProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    // 1. Configure agent with low threshold
    agent->set_auto_compact_threshold(50); // very low threshold (chars * 4)

    // 2. Setup mock provider to handle normal turns and summarization
    std::promise<void> summary_called;
    auto summary_future = summary_called.get_future();
    bool summary_triggered = false;

    provider->on_stream = [&](const core::llm::ChatRequest& req, auto callback) {
        if (is_compaction_request(req)) {
            summary_triggered = true;
            summary_called.set_value();
            callback(core::llm::StreamChunk::make_content("This is a summary of the conversation."));
            callback(core::llm::StreamChunk::make_final());
        } else {
            callback(core::llm::StreamChunk::make_content("This is a long response that should trigger compaction because it exceeds the threshold."));
            callback(core::llm::StreamChunk::make_final());
        }
    };

    // 3. Send a message that triggers response
    std::promise<void> turn_done;
    agent->send_message(
        "Hello",
        [](const std::string&) {},
        [](const std::string&, const std::string&) {},
        [&]() { turn_done.set_value(); }
    );

    turn_done.get_future().wait();

    // 4. Wait for background compaction
    REQUIRE(summary_future.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    REQUIRE(summary_triggered);

    // 5. Verify agent state
    // Give a moment for the detached thread to call compact_history
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    
    CHECK(agent->get_context_summary() == "This is a summary of the conversation.");
    // Genuine user intent is retained in provider-neutral text form.
    const auto history = agent->get_history();
    REQUIRE(history.size() == 1);
    CHECK(history.front().role == "user");
    CHECK(history.front().content == "Hello");
}

TEST_CASE("Agent auto-compaction default threshold follows known model context", "[agent][session]") {
    auto provider = std::make_shared<MockProvider>();
    provider->max_context_tokens = 100000;
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    agent->set_auto_compact_threshold(25000);

    std::atomic<int> summary_requests{0};
    provider->on_stream = [&](const core::llm::ChatRequest& req, auto callback) {
        if (is_compaction_request(req)) {
            summary_requests.fetch_add(1, std::memory_order_relaxed);
            callback(core::llm::StreamChunk::make_content("unexpected summary"));
            callback(core::llm::StreamChunk::make_final());
            return;
        }

        callback(core::llm::StreamChunk::make_content(long_answer(120000)));
        callback(core::llm::StreamChunk::make_final());
    };

    std::promise<void> turn_done;
    agent->send_message(
        "Hello",
        [](const std::string&) {},
        [](const std::string&, const std::string&) {},
        [&]() { turn_done.set_value(); });

    turn_done.get_future().wait();
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    CHECK(summary_requests.load(std::memory_order_relaxed) == 0);
    CHECK(agent->get_context_summary().empty());
}

TEST_CASE("Agent context window snapshot follows live compacted history", "[agent][session]") {
    auto provider = std::make_shared<MockProvider>();
    provider->max_context_tokens = 100000;
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    provider->on_stream = [&](const core::llm::ChatRequest&, auto callback) {
        callback(core::llm::StreamChunk::make_content(long_answer(80000)));
        callback(core::llm::StreamChunk::make_final());
    };

    std::promise<void> turn_done;
    agent->send_message(
        "Hello",
        [](const std::string&) {},
        [](const std::string&, const std::string&) {},
        [&]() { turn_done.set_value(); });
    turn_done.get_future().wait();

    const auto before = agent->context_window_snapshot();
    REQUIRE(before.max_context_tokens == 100000);
    REQUIRE(before.remaining_pct >= 0);

    agent->compact_history("Short summary.");

    const auto after = agent->context_window_snapshot();
    CHECK(after.max_context_tokens == 100000);
    CHECK(after.estimated_context_tokens < before.estimated_context_tokens);
    CHECK(after.remaining_pct > before.remaining_pct);
}

TEST_CASE("Agent auto-compaction reports provider return without final chunk", "[agent][session]") {
    auto provider = std::make_shared<MockProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    agent->set_auto_compact_threshold(50);

    provider->on_stream = [&](const core::llm::ChatRequest& req, auto callback) {
        if (is_compaction_request(req)) {
            return;
        }

        callback(core::llm::StreamChunk::make_content(
            "This response is long enough to trigger compaction."));
        callback(core::llm::StreamChunk::make_final());
    };

    std::promise<void> turn_done;
    std::promise<void> failure_reported;
    std::atomic<bool> failure_set{false};

    agent->send_message(
        "Hello",
        [&](const std::string& text) {
            if (text.find("stream ended without a final response") != std::string::npos
                && !failure_set.exchange(true)) {
                failure_reported.set_value();
            }
        },
        [](const std::string&, const std::string&) {},
        [&]() { turn_done.set_value(); });

    turn_done.get_future().wait();
    REQUIRE(failure_reported.get_future().wait_for(std::chrono::seconds(5))
            == std::future_status::ready);
    CHECK(agent->get_context_summary().empty());
}

TEST_CASE("Agent auto-compaction reports provider exceptions", "[agent][session]") {
    auto provider = std::make_shared<MockProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    agent->set_auto_compact_threshold(50);

    provider->on_stream = [&](const core::llm::ChatRequest& req, auto callback) {
        if (is_compaction_request(req)) {
            throw std::runtime_error("summary transport failed");
        }

        callback(core::llm::StreamChunk::make_content(
            "This response is long enough to trigger compaction."));
        callback(core::llm::StreamChunk::make_final());
    };

    std::promise<void> turn_done;
    std::promise<void> failure_reported;
    std::atomic<bool> failure_set{false};

    agent->send_message(
        "Hello",
        [&](const std::string& text) {
            if (text.find("summary transport failed") != std::string::npos
                && !failure_set.exchange(true)) {
                failure_reported.set_value();
            }
        },
        [](const std::string&, const std::string&) {},
        [&]() { turn_done.set_value(); });

    turn_done.get_future().wait();
    REQUIRE(failure_reported.get_future().wait_for(std::chrono::seconds(5))
            == std::future_status::ready);
    CHECK(agent->get_context_summary().empty());
}

// Regression: auto-compaction status must be delivered through the out-of-band
// status log sink (TurnCallbacks::on_status_log) and NEVER through the streaming
// text callback. Routing status through the streaming (assistant-message) chunk
// callback polluted the assistant response body and left the TUI stuck on
// "Analyzing..." with a broken /copy ("Nothing to copy yet").
TEST_CASE("Agent auto-compaction status uses the status log sink, not text",
          "[agent][session]") {
    auto provider = std::make_shared<MockProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    agent->set_auto_compact_threshold(50);

    provider->on_stream = [&](const core::llm::ChatRequest& req, auto callback) {
        if (is_compaction_request(req)) {
            callback(core::llm::StreamChunk::make_content("Condensed summary."));
            callback(core::llm::StreamChunk::make_final());
            return;
        }

        callback(core::llm::StreamChunk::make_content(
            "This response is long enough to trigger compaction."));
        callback(core::llm::StreamChunk::make_final());
    };

    std::mutex captured_mutex;
    std::string streamed_text;
    std::string status_log;
    std::promise<void> turn_done;
    std::promise<void> compacted;
    std::atomic<bool> compacted_set{false};

    core::agent::Agent::TurnCallbacks turn_callbacks;
    turn_callbacks.on_status_log = [&](const std::string& status) {
        std::lock_guard lock(captured_mutex);
        status_log += status;
        if (status.find("History compacted") != std::string::npos
            && !compacted_set.exchange(true)) {
            compacted.set_value();
        }
    };

    agent->send_message(
        std::string{"Hello"},
        [&](const std::string& text) {
            std::lock_guard lock(captured_mutex);
            streamed_text += text;
        },
        [](const std::string&, const std::string&) {},
        [&]() { turn_done.set_value(); },
        std::move(turn_callbacks));

    turn_done.get_future().wait();
    REQUIRE(compacted.get_future().wait_for(std::chrono::seconds(5))
            == std::future_status::ready);

    std::lock_guard lock(captured_mutex);
    // The compaction lifecycle status landed on the status log sink.
    CHECK(status_log.find("Auto-compacting history") != std::string::npos);
    CHECK(status_log.find("History compacted") != std::string::npos);
    // The streaming (assistant response) callback saw the model answer only and
    // was never polluted with compaction status text.
    CHECK(streamed_text.find("This response is long enough") != std::string::npos);
    CHECK(streamed_text.find("Auto-compacting history") == std::string::npos);
    CHECK(streamed_text.find("History compacted") == std::string::npos);
}

TEST_CASE("Agent rejects stale asynchronous compaction without losing newer history",
          "[agent][session][compaction][transaction]") {
    auto provider = std::make_shared<MockProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    agent->append_history_message({
        .role = "user",
        .content = "Original request",
    });
    agent->append_history_message({
        .role = "assistant",
        .content = "Original response",
    });

    std::promise<void> summary_started;
    std::promise<void> release_summary;
    auto release_future = release_summary.get_future().share();
    provider->on_stream = [&](const core::llm::ChatRequest& request, auto callback) {
        REQUIRE(is_compaction_request(request));
        summary_started.set_value();
        release_future.wait();
        callback(core::llm::StreamChunk::make_content("Stale summary"));
        callback(core::llm::StreamChunk::make_final());
    };

    std::promise<void> stale_reported;
    std::atomic<bool> stale_set{false};
    agent->compact_history_async([&](const std::string& status) {
        if (status.find("conversation changed") != std::string::npos
            && !stale_set.exchange(true)) {
            stale_reported.set_value();
        }
    });

    REQUIRE(summary_started.get_future().wait_for(std::chrono::seconds(5))
            == std::future_status::ready);
    agent->append_history_message({
        .role = "user",
        .content = "New request that must survive",
    });
    release_summary.set_value();

    REQUIRE(stale_reported.get_future().wait_for(std::chrono::seconds(5))
            == std::future_status::ready);
    CHECK(agent->get_context_summary().empty());
    const auto history = agent->get_history();
    REQUIRE(history.size() == 3);
    CHECK(history.back().content == "New request that must survive");
}

TEST_CASE("A goal or model change during compaction keeps its summary",
          "[agent][session][compaction][transaction]") {
    auto provider = std::make_shared<MockProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    agent->append_history_message({.role = "user", .content = "Original request"});
    agent->append_history_message({.role = "assistant", .content = "Original response"});

    std::promise<void> summary_started;
    std::promise<void> release_summary;
    auto release_future = release_summary.get_future().share();
    provider->on_stream = [&](const core::llm::ChatRequest& request, auto callback) {
        REQUIRE(is_compaction_request(request));
        summary_started.set_value();
        release_future.wait();
        callback(core::llm::StreamChunk::make_content("Kept summary"));
        callback(core::llm::StreamChunk::make_final());
    };

    std::promise<bool> finished;
    agent->compact_history_then({}, [&](bool compacted) { finished.set_value(compacted); });
    REQUIRE(summary_started.get_future().wait_for(std::chrono::seconds(5))
            == std::future_status::ready);
    // None of these touches the messages the summary covers.
    agent->set_session_goal(core::session::SessionGoal{.objective = "ship it"});
    agent->set_active_model("another-model");
    agent->set_provider(provider);
    release_summary.set_value();

    auto result = finished.get_future();
    REQUIRE(result.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    CHECK(result.get());
    CHECK_THAT(agent->get_context_summary(), Catch::Matchers::ContainsSubstring("Kept summary"));
}

TEST_CASE("A prompt sent during a compaction waits for it instead of discarding it",
          "[agent][session][compaction][transaction]") {
    auto provider = std::make_shared<MockProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    agent->append_history_message({.role = "user", .content = "Original request"});
    agent->append_history_message({.role = "assistant", .content = "Original response"});

    std::promise<void> summary_started;
    std::promise<void> release_summary;
    auto release_future = release_summary.get_future().share();
    std::atomic<bool> summary_done{false};
    std::atomic<bool> turn_saw_summary{false};
    provider->on_stream = [&](const core::llm::ChatRequest& request, auto callback) {
        if (is_compaction_request(request)) {
            summary_started.set_value();
            release_future.wait();
            callback(core::llm::StreamChunk::make_content("Summary before the prompt"));
            callback(core::llm::StreamChunk::make_final());
            summary_done = true;
            return;
        }
        // The turn's request is built from the compacted conversation.
        turn_saw_summary = summary_done.load();
        callback(core::llm::StreamChunk::make_content("Answer"));
        callback(core::llm::StreamChunk::make_final());
    };

    std::promise<bool> compaction_finished;
    agent->compact_history_then({}, [&](bool compacted) { compaction_finished.set_value(compacted); });
    REQUIRE(summary_started.get_future().wait_for(std::chrono::seconds(5))
            == std::future_status::ready);

    std::promise<void> turn_done;
    std::string status_log;
    std::mutex status_mutex;
    core::agent::Agent::TurnCallbacks callbacks;
    callbacks.on_status_log = [&](const std::string& status) {
        std::lock_guard lock(status_mutex);
        status_log += status;
    };
    agent->send_message(std::string{"Prompt sent while compacting"},
                        [](const std::string&) {},
                        [](const std::string&, const std::string&) {},
                        [&]() { turn_done.set_value(); },
                        std::move(callbacks));
    {
        std::lock_guard lock(status_mutex);
        CHECK_THAT(status_log, Catch::Matchers::ContainsSubstring("Waiting for the history compaction"));
    }
    release_summary.set_value();

    auto compacted = compaction_finished.get_future();
    REQUIRE(compacted.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    CHECK(compacted.get());
    REQUIRE(turn_done.get_future().wait_for(std::chrono::seconds(5))
            == std::future_status::ready);
    CHECK(turn_saw_summary);
    CHECK_THAT(agent->get_context_summary(),
               Catch::Matchers::ContainsSubstring("Summary before the prompt"));
    const auto history = agent->get_history();
    const auto prompt = std::ranges::find_if(history, [](const core::llm::Message& message) {
        return message.content == "Prompt sent while compacting";
    });
    CHECK(prompt != history.end());
}

TEST_CASE("Agent compaction preserves todos and deterministic tool execution state",
          "[agent][session][compaction][state]") {
    auto provider = std::make_shared<MockProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    REQUIRE(agent->add_todo("Preserve transactional compaction").has_value());
    agent->append_history_message({
        .role = "user",
        .content = "Implement the compaction transaction",
    });
    agent->append_history_message({
        .role = "assistant",
        .tool_calls = {{
            .id = "call-state",
            .function = {
                .name = "read",
                .arguments = R"({"path":"src/core/agent/Agent.cpp"})",
            },
        }},
    });
    agent->append_history_message({
        .role = "tool",
        .content =
            R"({"preview":"Agent state","offload":{"reference":"session/call-state.result"}})",
        .name = "read",
        .tool_call_id = "call-state",
    });

    agent->compact_history("Implementation remains in progress.");

    const auto history = agent->get_history();
    REQUIRE(history.size() == 1);
    CHECK(history.front().content == "Implement the compaction transaction");
    CHECK(agent->get_todos().size() == 1);
    const auto summary = agent->get_context_summary();
    CHECK_THAT(summary, Catch::Matchers::ContainsSubstring("call-state"));
    CHECK_THAT(summary, Catch::Matchers::ContainsSubstring("session/call-state.result"));
}

TEST_CASE("SessionStore list/delete operations", "[session][store]") {
    TempDir tmp{std::filesystem::temp_directory_path() / "filo_test_lifecycle"};
    core::session::SessionStore store{tmp.path};

    // Create a few sessions
    core::session::SessionData s1;
    s1.session_id = "sess1";
    s1.created_at = "2023-01-01T12:00:00Z";
    store.save(s1);

    core::session::SessionData s2;
    s2.session_id = "sess2";
    s2.created_at = "2023-01-02T12:00:00Z";
    store.save(s2);

    // List
    auto sessions = store.list();
    REQUIRE(sessions.size() == 2);
    // Sorts by most recent
    CHECK(sessions[0].session_id == "sess2");
    CHECK(sessions[1].session_id == "sess1");

    // Delete
    std::string error;
    bool removed = store.remove("sess1", &error);
    REQUIRE(removed);
    
    sessions = store.list();
    REQUIRE(sessions.size() == 1);
    CHECK(sessions[0].session_id == "sess2");
}

TEST_CASE("Agent resumes from SessionData", "[agent][session]") {
    auto provider = std::make_shared<MockProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    std::vector<core::llm::Message> history = {
        {"user", "User msg 1", "", "", {}},
        {"assistant", "Asst msg 1", "", "", {}}
    };
    std::string summary = "Previous summary";
    std::string mode = "RESEARCH";

    agent->load_history(history, summary, mode);

    CHECK(agent->get_mode() == "RESEARCH");
    CHECK(agent->get_context_summary() == "Previous summary");
    
    const auto loaded = agent->get_history();
    REQUIRE(loaded.size() == 2);
    CHECK(loaded[0].content == "User msg 1");
}

TEST_CASE("Agent preserves multimodal user turns for retry", "[agent][session]") {
    auto provider = std::make_shared<MockProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    std::promise<void> done;
    agent->send_message(
        core::llm::Message{
            .role = "user",
            .content = "Please inspect [Attached image: /tmp/example.png]",
            .content_parts = {
                core::llm::ContentPart::make_text("Please inspect "),
                core::llm::ContentPart::make_image("/tmp/example.png", "image/png"),
            },
        },
        [](const std::string&) {},
        [](const std::string&, const std::string&) {},
        [&]() { done.set_value(); });

    done.get_future().wait();

    const auto last = agent->last_user_turn();
    REQUIRE(last.has_value());
    REQUIRE(last->content_parts.size() == 2);
    REQUIRE(last->content_parts[1].type == core::llm::ContentPartType::Image);
}
