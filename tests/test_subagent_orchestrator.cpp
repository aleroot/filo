#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/agent/SubagentOrchestrator.hpp"
#include "core/agent/DelegatedAgentRunner.hpp"
#include "core/tools/TaskTool.hpp"
#include "core/config/ConfigManager.hpp"
#include "core/fork/ConversationFork.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/llm/Models.hpp"
#include "core/llm/ProviderManager.hpp"
#include "core/llm/routing/ModelChainHealth.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/tools/WriteFileTool.hpp"
#include "core/tools/ReadTool.hpp"
#include "core/tools/FileSearchTool.hpp"
#include "core/tools/GrepSearchTool.hpp"
#include "core/tools/ListDirectoryTool.hpp"
#include "core/tools/ShellTool.hpp"
#include "core/policy/PolicySnapshot.hpp"
#include "core/policy/PolicyRules.hpp"
#include "TestSessionContext.hpp"
#include "WorkerCompletionSupport.hpp"

#include <simdjson.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <future>
#include <format>
#include <mutex>
#include <ranges>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

class RecordingProvider final : public core::llm::LLMProvider {
public:
    void stream_response(
        const core::llm::ChatRequest& request,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        if (test_support::answer_completion_check(request, callback)) return;

        int call_index = 0;
        {
            std::lock_guard lock(mutex_);
            requests_.push_back(request);
            call_index = ++calls_;
        }

        // Return content and then signal completion
        core::llm::StreamChunk chunk;
        chunk.content = std::format("delegated-response-{}", call_index);
        chunk.is_final = true;
        callback(chunk);
    }

    [[nodiscard]] std::vector<core::llm::ChatRequest> requests_snapshot() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }

private:
    mutable std::mutex mutex_;
    int calls_ = 0;
    std::vector<core::llm::ChatRequest> requests_;
};

class BudgetProvider final : public core::llm::LLMProvider {
public:
    std::vector<core::llm::ChatRequest> requests;
    bool ignore_tool_policy = false;
    std::string handoff = "partial: found relevant files; further investigation needed";

    void stream_response(
        const core::llm::ChatRequest& request,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        requests.push_back(request);
        core::llm::StreamChunk chunk;
        // A model that heeds the final-step instruction answers; one that
        // ignores it calls a tool for as long as tools are offered.
        const bool final_step = !request.messages.empty()
            && request.messages.back().content.contains("final model step");
        if (request.tools.empty() || (final_step && !ignore_tool_policy)) {
            chunk.content = handoff;
        } else if (std::ranges::any_of(request.messages, [](const auto& message) {
                       return message.role == "assistant" && message.content.starts_with("partial:");
                   })) {
            chunk.content = "done: resumed with previous findings";
        } else {
            chunk.tools.push_back(core::llm::ToolCall{
                .index = 0,
                .id = std::format("budget_call_{}", requests.size()),
                .function = {.name = "list_directory", .arguments = R"({"path":"."})"},
            });
        }
        chunk.is_final = true;
        callback(chunk);
    }
};

class ControlledProvider final : public core::llm::LLMProvider {
public:
    explicit ControlledProvider(int block_call = 1) : block_call_(block_call) {}

    void stream_response(const core::llm::ChatRequest& request,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        if (test_support::answer_completion_check(request, callback)) return;
        int call = 0;
        {
            std::unique_lock lock(mutex_);
            requests_.push_back(request);
            call = static_cast<int>(requests_.size());
            cv_.notify_all();
            if (call == block_call_) cv_.wait(lock, [&] { return released_; });
        }
        callback(core::llm::StreamChunk::make_content(std::format("controlled-response-{}", call)));
        callback(core::llm::StreamChunk::make_final());
    }

    bool wait_for_call(int count) {
        std::unique_lock lock(mutex_);
        return cv_.wait_for(lock, std::chrono::seconds(3), [&] {
            return requests_.size() >= static_cast<std::size_t>(count);
        });
    }
    void release() {
        std::lock_guard lock(mutex_);
        released_ = true;
        cv_.notify_all();
    }
    std::vector<core::llm::ChatRequest> requests() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }

private:
    int block_call_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    bool released_ = false;
    std::vector<core::llm::ChatRequest> requests_;
};

class ScriptedProvider final : public core::llm::LLMProvider {
public:
    std::vector<core::llm::StreamChunk> responses;
    std::size_t calls = 0;
    /// A rate-limit report from before the run, as an earlier request or a
    /// quota read leaves one.
    void report_earlier(const core::llm::protocols::RateLimitInfo& info) { set_last_rate_limit_info(info); }
    void stream_response(const core::llm::ChatRequest&,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        if (calls >= responses.size()) {
            callback(core::llm::StreamChunk::make_error("Unexpected extra model request"));
            return;
        }
        callback(responses[calls++]);
    }
};

// Out of quota: reports the rate limit a 429 or an empty plan carries and
// fails the request.
class OutOfQuotaProvider final : public core::llm::LLMProvider {
public:
    std::atomic<int> calls{0};
    void stream_response(const core::llm::ChatRequest&,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        calls.fetch_add(1);
        set_last_rate_limit_info({.retry_after = 3600, .is_rate_limited = true});
        callback(core::llm::StreamChunk::make_error("M Plan usage exhausted."));
    }
};

// Works for one step (a tool call), then runs out of quota: the plan ran dry
// partway through the task.
class QuotaAfterToolProvider final : public core::llm::LLMProvider {
public:
    std::atomic<int> calls{0};
    void stream_response(const core::llm::ChatRequest&,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        if (calls.fetch_add(1) == 0) {
            core::llm::StreamChunk chunk;
            chunk.tools.push_back(core::llm::ToolCall{
                .index = 0,
                .id = "quota_call_1",
                .function = {.name = "list_directory", .arguments = R"({"path":"."})"},
            });
            chunk.is_final = true;
            callback(chunk);
            return;
        }
        set_last_rate_limit_info({.retry_after = 3600, .is_rate_limited = true});
        callback(core::llm::StreamChunk::make_error("M Plan usage exhausted."));
    }
};

std::string extract_task_id(const std::string& payload) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded(payload);
    simdjson::dom::element doc;
    if (parser.parse(padded).get(doc) != simdjson::SUCCESS) return {};

    std::string_view task_id;
    if (doc["task_id"].get(task_id) != simdjson::SUCCESS) return {};
    return std::string(task_id);
}

std::unordered_set<std::string> tool_names(const core::llm::ChatRequest& request) {
    std::unordered_set<std::string> names;
    for (const auto& tool : request.tools) {
        names.insert(tool.function.name);
    }
    return names;
}

std::size_t visible_message_count(const core::llm::ChatRequest& request) {
    return static_cast<std::size_t>(std::ranges::count_if(
        request.messages,
        [](const core::llm::Message& message) { return !message.synthetic; }));
}

} // namespace

TEST_CASE("Bounded subagents summarize evidence and resume through task with a larger budget",
          "[agent][orchestration][budget]") {
    auto provider = std::make_shared<BudgetProvider>();
    auto& tools = core::tools::ToolManager::get_instance();
    tools.register_tool(std::make_shared<core::tools::ListDirectoryTool>());
    core::config::AppConfig config;
    config.subagents["explore"].max_steps = 1;
    core::agent::SubagentOrchestrator orchestrator(tools, &config);
    const auto context = test_support::make_workspace_session_context();
    const core::agent::SubagentOrchestrator::RunContext run_context{
        .active_model = "test-model",
        .parent_mode = "BUILD",
        .session_context = context,
        .permission_check = [](const auto&, const auto&) { return true; },
    };
    const auto first = orchestrator.execute_task(
        R"({"description":"investigate files","prompt":"inspect the repository","subagent_type":"explore","max_steps":3})",
        provider, run_context);
    INFO(first);
    REQUIRE_THAT(first, Catch::Matchers::ContainsSubstring("\"status\":\"partial\""));
    REQUIRE_THAT(first, Catch::Matchers::ContainsSubstring("\"steps\":3"));
    REQUIRE_THAT(first, Catch::Matchers::ContainsSubstring("\"tool_calls\":2"));
    REQUIRE_THAT(first, Catch::Matchers::ContainsSubstring("found relevant files"));
    REQUIRE_THAT(first, Catch::Matchers::ContainsSubstring("resume_hint"));
    REQUIRE(provider->requests.size() == 3);
    CHECK_THAT(provider->requests.front().messages.back().content,
               Catch::Matchers::ContainsSubstring("Budget: 3 model steps"));
    // The handoff keeps the tools earlier steps offered, so the prompt cache holds.
    CHECK(provider->requests.back().tools.size() == provider->requests.front().tools.size());
    CHECK_FALSE(provider->requests.back().tools.empty());
    CHECK(std::ranges::count_if(provider->requests.back().messages, [](const auto& message) {
        return message.role == "tool";
    }) == 2);
    CHECK_THAT(provider->requests.back().messages.back().content,
               Catch::Matchers::ContainsSubstring("final model step"));

    const auto task_id = extract_task_id(first);
    REQUIRE_FALSE(task_id.empty());
    const auto resumed = orchestrator.execute_task(std::format(
        R"({{"description":"investigate files","prompt":"finish using earlier findings","subagent_type":"explore","task_id":"{}","max_steps":5}})",
        task_id), provider, run_context);
    INFO(resumed);
    CHECK_THAT(resumed, Catch::Matchers::ContainsSubstring("\"status\":\"completed\""));
    CHECK_THAT(resumed, Catch::Matchers::ContainsSubstring("\"max_steps\":5"));
    CHECK(extract_task_id(resumed) == task_id);
    REQUIRE(provider->requests.size() == 4);
    CHECK_FALSE(provider->requests.back().tools.empty());
    CHECK(std::ranges::none_of(provider->requests.back().messages, [](const auto& message) {
        return message.content.contains("This is your final model step");
    }));
}

TEST_CASE("Subagent task rejects invalid budgets before calling the provider",
          "[agent][orchestration][budget]") {
    auto provider = std::make_shared<RecordingProvider>();
    auto& tools = core::tools::ToolManager::get_instance();
    core::agent::SubagentOrchestrator orchestrator(tools);
    const auto context = test_support::make_workspace_session_context();
    for (const auto value : {"0", "-1", "65", "4294967297", "1.5", "\"invalid\""}) {
        const auto result = orchestrator.execute_task(std::format(
            R"({{"description":"bad budget","prompt":"inspect files","subagent_type":"explore","max_steps":{}}})",
            value), provider, {.parent_mode = "BUILD", .session_context = context});
        INFO(value);
        CHECK_THAT(result, Catch::Matchers::ContainsSubstring("max_steps must be an integer"));
    }
    CHECK(provider->requests_snapshot().empty());
}

TEST_CASE("Subagent resumes retain their chosen budget and reject foreign ids",
          "[agent][orchestration][budget]") {
    auto provider = std::make_shared<RecordingProvider>();
    core::agent::SubagentOrchestrator orchestrator(core::tools::ToolManager::get_instance());
    const auto context = test_support::make_workspace_session_context();
    const core::agent::SubagentOrchestrator::RunContext run_context{
        .parent_mode = "BUILD", .session_context = context};
    const auto first = orchestrator.execute_task(
        R"({"description":"inspect","prompt":"inspect files","subagent_type":"explore","max_steps":32})",
        provider, run_context);
    const auto id = extract_task_id(first);
    REQUIRE_FALSE(id.empty());
    const auto resumed = orchestrator.execute_task(std::format(
        R"({{"description":"inspect","prompt":"continue","subagent_type":"explore","task_id":"{}"}})", id),
        provider, run_context);
    CHECK_THAT(resumed, Catch::Matchers::ContainsSubstring(R"("max_steps":32)"));
    for (const auto foreign_id : {"work_0123abcd", "task_typo", "unknown-id"}) {
        const auto response = orchestrator.execute_task(std::format(
            R"({{"description":"inspect","prompt":"continue","subagent_type":"explore","task_id":"{}"}})", foreign_id),
            provider, run_context);
        INFO(response);
        CHECK_THAT(response, Catch::Matchers::ContainsSubstring("\"error\""));
    }
    CHECK(provider->requests_snapshot().size() == 2);
}

TEST_CASE("Cancelled queued subagents never start a provider request",
          "[agent][orchestration][cancellation]") {
    auto provider = std::make_shared<ControlledProvider>(2);
    core::agent::SubagentOrchestrator orchestrator(core::tools::ToolManager::get_instance());
    const auto context = test_support::make_workspace_session_context();
    const core::agent::SubagentOrchestrator::RunContext run_context{
        .parent_mode = "BUILD", .session_context = context};
    const auto first = orchestrator.execute_task(
        R"({"description":"inspect","prompt":"inspect files","subagent_type":"explore"})", provider, run_context);
    const auto args = std::format(
        R"({{"description":"inspect","prompt":"continue","subagent_type":"explore","task_id":"{}"}})", extract_task_id(first));
    auto owner = std::async(std::launch::async, [&] { return orchestrator.execute_task(args, provider, run_context); });
    const bool owner_started = provider->wait_for_call(2);
    std::atomic<bool> cancel{false};
    std::atomic<int> cancellation_checks{0};
    std::promise<void> waiting;
    auto waiting_future = waiting.get_future();
    auto queued_context = run_context;
    queued_context.cancellation_requested = [&] {
        if (cancellation_checks.fetch_add(1) == 2) waiting.set_value();
        return cancel.load();
    };
    std::string queued_args = args;
    SECTION("same mutable task") {}
    SECTION("different task waiting for a serial provider") {
        queued_args = R"({"description":"other","prompt":"inspect other files","subagent_type":"explore"})";
    }
    auto queued = std::async(std::launch::async, [&] {
        return orchestrator.execute_task(queued_args, provider, queued_context);
    });
    const bool did_wait = waiting_future.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
    cancel.store(true);
    const bool cancelled_promptly = queued.wait_for(std::chrono::seconds(1)) == std::future_status::ready;
    provider->release();
    const auto queued_result = queued.get();
    const auto owner_result = owner.get();
    INFO(queued_result);
    CHECK(owner_started);
    CHECK(did_wait);
    CHECK(cancelled_promptly);
    CHECK_THAT(queued_result, Catch::Matchers::ContainsSubstring("cancelled while waiting"));
    CHECK(provider->requests().size() == 2);
}

TEST_CASE("Duplicate subagent resumes serialize and observe the latest history",
          "[agent][orchestration][concurrency]") {
    auto provider = std::make_shared<ControlledProvider>(2);
    core::agent::SubagentOrchestrator orchestrator(core::tools::ToolManager::get_instance());
    const auto context = test_support::make_workspace_session_context();
    const core::agent::SubagentOrchestrator::RunContext run_context{
        .parent_mode = "BUILD", .session_context = context};
    const auto first = orchestrator.execute_task(
        R"({"description":"inspect","prompt":"inspect files","subagent_type":"explore"})", provider, run_context);
    const auto args = std::format(
        R"({{"description":"inspect","prompt":"continue","subagent_type":"explore","task_id":"{}"}})", extract_task_id(first));
    auto owner = std::async(std::launch::async, [&] { return orchestrator.execute_task(args, provider, run_context); });
    const bool owner_started = provider->wait_for_call(2);
    auto queued = std::async(std::launch::async, [&] { return orchestrator.execute_task(args, provider, run_context); });
    const bool serialized = queued.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout;
    provider->release();
    const auto owner_result = owner.get();
    const auto queued_result = queued.get();
    CHECK(owner_started);
    CHECK(serialized);
    const auto requests = provider->requests();
    REQUIRE(requests.size() == 3);
    CHECK(std::ranges::any_of(requests.back().messages, [](const auto& message) {
        return message.role == "assistant" && message.content == "controlled-response-2";
    }));
}

TEST_CASE("Worker timeout closes events and exposes provider settlement",
          "[agent][orchestration][timeout]") {
    auto provider = std::make_shared<ControlledProvider>();
    std::mutex events_mutex;
    std::vector<core::agent::SubagentEvent> events;
    auto lease = std::make_shared<int>(1);
    std::weak_ptr<int> weak_lease = lease;
    const auto result = core::agent::DelegatedAgentRunner::run({
        .provider = provider,
        .tool_manager = core::tools::ToolManager::get_instance(),
        .session_context = test_support::make_workspace_session_context(),
        .max_steps = 3,
        .prompt = "inspect files",
        .timeout = std::chrono::milliseconds(200),
        .on_event = [&](const auto& event) { std::lock_guard lock(events_mutex); events.push_back(event); },
        .execution_lease = std::move(lease),
    });
    const bool pending = result.settled.wait_for(std::chrono::milliseconds(0)) == std::future_status::timeout;
    const bool lease_held_until_settlement = !weak_lease.expired();
    std::size_t terminal_count = 0;
    {
        std::lock_guard lock(events_mutex);
        terminal_count = events.size();
    }
    provider->release();
    const auto settled = result.settled.wait_for(std::chrono::seconds(3));
    CHECK(result.timed_out());
    CHECK(result.status() == "failed");
    CHECK(pending);
    CHECK(lease_held_until_settlement);
    CHECK(settled == std::future_status::ready);
    CHECK(weak_lease.expired());
    std::lock_guard lock(events_mutex);
    REQUIRE_FALSE(events.empty());
    CHECK(events.back().kind == core::agent::SubagentEvent::Kind::Failed);
    CHECK(events.size() == terminal_count);
}

TEST_CASE("Worker cancellation before admission survives the turn's stop reset",
          "[agent][orchestration][cancellation]") {
    auto provider = std::make_shared<RecordingProvider>();
    std::atomic<bool> cancel{false};
    const auto result = core::agent::DelegatedAgentRunner::run({
        .provider = provider,
        .tool_manager = core::tools::ToolManager::get_instance(),
        .session_context = test_support::make_workspace_session_context(),
        .max_steps = 3,
        .prompt = "inspect files",
        .on_agent_ready = [&](const auto&) { cancel.store(true); },
        .cancellation_requested = [&] { return cancel.load(); },
    });
    CHECK(result.cancelled());
    CHECK(provider->requests_snapshot().empty());
}

TEST_CASE("A worker never runs in persistent mode",
          "[agent][orchestration][effort][persistent]") {
    // codex-rs #67983: a conversation started from another runs the model's
    // default instead (medium when the provider names none).
    for (const auto& [given, sent] : {std::pair{"persistent", "medium"}, std::pair{"high", "high"}}) {
        auto provider = std::make_shared<RecordingProvider>();
        const auto result = core::agent::DelegatedAgentRunner::run({
            .provider = provider,
            .tool_manager = core::tools::ToolManager::get_instance(),
            .session_context = test_support::make_workspace_session_context(),
            .max_steps = 3,
            .prompt = "inspect files",
            .effort = given,
        });
        CHECK(result.status() == "completed");
        const auto requests = provider->requests_snapshot();
        REQUIRE_FALSE(requests.empty());
        CHECK(requests.front().effort == sent);
    }
}

TEST_CASE("Delegated agents obey the policy of the process", "[agent][orchestration][policy]") {
    using namespace core::policy;
    auto provider = std::make_shared<RecordingProvider>();
    auto policy = std::make_shared<PolicySnapshot>(
        PolicySet({}, Effect::ask), std::make_shared<GrantStore>());
    // The policy of the process is the one every tool call is judged against,
    // so a delegated worker inherits the boundary without being told.
    ScopedActivePolicyForTesting installed(policy);
    const auto result = core::agent::DelegatedAgentRunner::run({
        .provider = provider,
        .tool_manager = core::tools::ToolManager::get_instance(),
        .session_context = test_support::make_workspace_session_context(),
        .max_steps = 3,
        .prompt = "inspect files",
    });
    CHECK(result.status() == "completed");
    // A worker that cannot ask a person is refused, not answered.
    const auto decision = policy->authorize(NetworkIntent{
        .subject = Subject{.kind = PrincipalKind::web_tool, .id = "fetch_url"},
        .action = Action{.operation = OperationKind::read,
                         .flow = DataFlow::inbound},
        .resource = Resource{.host = "example.com", .port = 443}});
    CHECK(decision.effect == Effect::deny);
}

TEST_CASE("Final handoffs reject unsolicited tool calls", "[agent][orchestration][budget]") {
    auto provider = std::make_shared<BudgetProvider>();
    provider->ignore_tool_policy = true;
    auto& tools = core::tools::ToolManager::get_instance();
    tools.register_tool(std::make_shared<core::tools::ListDirectoryTool>());
    int permission_checks = 0;
    const auto result = core::agent::DelegatedAgentRunner::run({
        .provider = provider, .tool_manager = tools,
        .session_context = test_support::make_workspace_session_context(),
        .max_steps = 1, .prompt = "inspect files",
        .permission_check = [&](auto, auto) { ++permission_checks; return true; },
    });
    CHECK(result.status() == "partial");
    CHECK(result.reason() == "step_limit");
    CHECK(permission_checks == 0);
    CHECK(result.tool_calls_total == 1);
    CHECK(result.tool_calls_success == 0);
    // The rejected call is followed by one more handoff request, offered no tools.
    REQUIRE(provider->requests.size() == 2);
    CHECK_FALSE(provider->requests.front().tools.empty());
    CHECK(provider->requests.back().tools.empty());
    CHECK_THAT(provider->requests.back().messages.back().content,
               Catch::Matchers::ContainsSubstring("final model step"));
    CHECK_THAT(result.final_text, Catch::Matchers::ContainsSubstring("found relevant files"));
}

TEST_CASE("Workers hear how many tool steps remain before the handoff",
          "[agent][orchestration][budget]") {
    auto provider = std::make_shared<BudgetProvider>();
    auto& tools = core::tools::ToolManager::get_instance();
    tools.register_tool(std::make_shared<core::tools::ListDirectoryTool>());
    const auto result = core::agent::DelegatedAgentRunner::run({
        .provider = provider, .tool_manager = tools,
        .session_context = test_support::make_workspace_session_context(),
        .max_steps = 12, .prompt = "inspect files",
        .permission_check = [](auto, auto) { return true; },
    });
    CHECK(result.reason() == "step_limit");
    REQUIRE(provider->requests.size() == 12);
    const auto last_message = [&](std::size_t request) {
        return provider->requests[request].messages.back().content;
    };
    CHECK_FALSE(last_message(7).contains("Step budget"));
    CHECK_THAT(last_message(8), Catch::Matchers::ContainsSubstring("Step budget: 3 tool steps left"));
    CHECK_THAT(last_message(10), Catch::Matchers::ContainsSubstring("Step budget: 1 tool step left"));
    CHECK_THAT(last_message(11), Catch::Matchers::ContainsSubstring("final model step"));
    // Notices are request-local: the saved transcript never keeps them, and
    // the request says so, so that cache breakpoints stop before them.
    CHECK(std::ranges::none_of(result.history, [](const auto& message) {
        return message.content.contains("Step budget");
    }));
    CHECK(provider->requests[7].request_local_messages == 0);
    CHECK(provider->requests[8].request_local_messages == 1);
    CHECK(provider->requests[11].request_local_messages == 1);
}

TEST_CASE("A task worker's handoff says whether it covered the task",
          "[agent][orchestration][budget][completion]") {
    auto& tools = core::tools::ToolManager::get_instance();
    tools.register_tool(std::make_shared<core::tools::ListDirectoryTool>());
    const auto run = [&](std::string handoff, bool completion_check) {
        auto provider = std::make_shared<BudgetProvider>();
        provider->handoff = std::move(handoff);
        auto result = core::agent::DelegatedAgentRunner::run({
            .provider = provider, .tool_manager = tools,
            .session_context = test_support::make_workspace_session_context(),
            .max_steps = 3, .prompt = "inspect files",
            .permission_check = [](auto, auto) { return true; },
            .completion_check = completion_check,
        });
        REQUIRE(provider->requests.size() == 3);
        return std::pair{std::move(result), provider->requests.back().messages.back().content};
    };

    const auto [covered, covered_instruction] = run("All three areas mapped.\nCOVERAGE: complete", true);
    CHECK_THAT(covered_instruction, Catch::Matchers::ContainsSubstring("COVERAGE: complete"));
    CHECK(covered.status() == "completed");
    CHECK(covered.reason() == "step_limit");
    CHECK(covered.final_text == "All three areas mapped.");

    const auto [open, open_instruction] = run("Two areas mapped.\nCOVERAGE: incomplete: hooks", true);
    CHECK(open.status() == "partial");
    CHECK(open.reason() == "step_limit");
    CHECK(open.final_text == "Two areas mapped.\nCOVERAGE: incomplete: hooks");

    const auto [silent, silent_instruction] = run("Two areas mapped.", true);
    CHECK(silent.status() == "partial");

    // Only task workers make the contract; other bounded workers keep the plain handoff.
    const auto [other, other_instruction] = run("Done.\nCOVERAGE: complete", false);
    CHECK_FALSE(other_instruction.contains("COVERAGE"));
    CHECK(other.status() == "partial");
    CHECK(other.final_text == "Done.\nCOVERAGE: complete");
}

TEST_CASE("Interrupted resumes cannot recycle an earlier final answer as completion",
          "[agent][orchestration][resume]") {
    auto provider = std::make_shared<ScriptedProvider>();
    auto first_response = core::llm::StreamChunk::make_content("earlier final answer");
    first_response.is_final = true;
    core::llm::StreamChunk tool_response;
    tool_response.is_final = true;
    tool_response.tools.push_back(core::llm::ToolCall{
        .index = 0, .id = "denied-write", .function = {.name = "write_file", .arguments = R"({"file_path":"never-write.txt","content":"must be denied"})"}});
    provider->responses = {first_response, tool_response};
    auto& tools = core::tools::ToolManager::get_instance();
    tools.register_tool(std::make_shared<core::tools::WriteFileTool>());
    const auto context = test_support::make_workspace_session_context();
    const auto first = core::agent::DelegatedAgentRunner::run({
        .provider = provider, .tool_manager = tools, .session_context = context,
        .max_steps = 5, .prompt = "inspect files"});
    REQUIRE(first.status() == "completed");
    const auto resumed = core::agent::DelegatedAgentRunner::run({
        .provider = provider, .tool_manager = tools, .session_context = context,
        .max_steps = 5, .prompt = "inspect more files",
        .resume_state = core::agent::DelegatedAgentRunner::ResumeState{.messages = first.history},
        .permission_check = [](auto, auto) { return false; },
    });
    INFO(resumed.final_text);
    CHECK(resumed.status() == "partial");
    CHECK(resumed.reason() == "interrupted");
    CHECK_FALSE(resumed.final_text.contains("earlier final answer"));
    CHECK(provider->calls == 2);
}

TEST_CASE("SubagentOrchestrator executes delegated tasks and returns a task_id", "[agent][orchestration]") {
    auto provider = std::make_shared<RecordingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    core::agent::SubagentOrchestrator orchestrator(tool_manager);
    const auto session_context = test_support::make_workspace_session_context();
    std::vector<core::agent::SubagentEvent> events;

    const auto result = orchestrator.execute_task(
        R"({"description":"investigate startup","prompt":"inspect startup sequence","subagent_type":"general"})",
        provider,
        {
            .active_model = "gpt-4o",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
            .parent_tool_call_id = "parent-task-call",
            .on_subagent_event = [&](const core::agent::SubagentEvent& event) {
                events.push_back(event);
            },
        });

    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("\"task_id\":\"task_"));
    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("\"subagent_type\":\"general\""));
    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("delegated-response-1"));
    REQUIRE_FALSE(result.contains("\"error\""));
    REQUIRE_FALSE(events.empty());
    REQUIRE(events.front().kind == core::agent::SubagentEvent::Kind::Started);
    REQUIRE(events.front().parent_tool_call_id == "parent-task-call");
    REQUIRE(events.front().worker_name == "general");
    REQUIRE(events.front().description == "investigate startup");
    REQUIRE(events.back().kind == core::agent::SubagentEvent::Kind::Finished);
    REQUIRE(events.back().summary == "delegated-response-1");
}

TEST_CASE("A delegated worker names itself on its requests", "[agent][orchestration][wire]") {
    auto provider = std::make_shared<RecordingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    core::agent::SubagentOrchestrator orchestrator(tool_manager);
    const auto session_context = test_support::make_workspace_session_context();

    const auto result = orchestrator.execute_task(
        R"({"description":"investigate startup","prompt":"inspect startup sequence","subagent_type":"general"})",
        provider,
        {
            .active_model = "gpt-4o",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
        });

    REQUIRE_FALSE(result.contains("\"error\""));
    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 1);
    // codex-rs names the delegated session so the backend can attribute it.
    CHECK(requests[0].subagent_label == "general");
    // The worker owns its conversation: it never continues the thread of the
    // conversation that spawned it, and it keeps its own prompt cache.
    CHECK(requests[0].conversation_scope.starts_with("worker:"));
    CHECK(requests[0].conversation_scope != requests[0].session_id);
    CHECK(requests[0].continuation_scope == requests[0].conversation_scope);
    // The endpoint is told which thread owns the worker.
    CHECK(requests[0].parent_thread_id == requests[0].session_id);
}

TEST_CASE("A delegated worker names the turn that spawned it",
          "[agent][orchestration][wire]") {
    auto provider = std::make_shared<RecordingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    core::agent::SubagentOrchestrator orchestrator(tool_manager);
    const auto session_context = test_support::make_workspace_session_context();

    const auto result = orchestrator.execute_task(
        R"({"description":"investigate startup","prompt":"inspect startup sequence","subagent_type":"general"})",
        provider,
        {
            .active_model = "gpt-4o",
            .parent_mode = "BUILD",
            .parent_turn_id = "session-parent:3",
            .root_turn_id = "session-parent:1",
            .session_context = session_context,
            .permission_check = {},
        });

    REQUIRE_FALSE(result.contains("\"error\""));
    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 1);
    // The endpoint is told which turn owns the worker, and which turn the
    // tree it belongs to starts at.
    CHECK(requests[0].parent_turn_id == "session-parent:3");
    CHECK(requests[0].root_turn_id == "session-parent:1");
}

TEST_CASE("SubagentOrchestrator forwards profile response schemas to the provider", "[agent][orchestration][structured]") {
    auto provider = std::make_shared<RecordingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    core::config::AppConfig config;
    core::config::SubagentConfig extractor;
    extractor.response_format = core::llm::ResponseFormat{
        .type = core::llm::ResponseFormat::Type::JsonSchema,
        .schema = R"({"type":"object","properties":{"summary":{"type":"string"}},"required":["summary"],"additionalProperties":false})",
    };
    config.subagents.emplace("extractor", std::move(extractor));
    core::agent::SubagentOrchestrator orchestrator(tool_manager, &config);
    const auto session_context = test_support::make_workspace_session_context();

    const auto result = orchestrator.execute_task(
        R"({"description":"extract result","prompt":"return the result","subagent_type":"extractor"})",
        provider,
        {
            .active_model = "gpt-4o",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
        });

    REQUIRE_FALSE(result.contains("\"error\""));
    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 1);
    CHECK(requests[0].response_format.type == core::llm::ResponseFormat::Type::JsonSchema);
    CHECK(requests[0].response_format.schema.contains("summary"));
}

TEST_CASE("SubagentOrchestrator resumes an existing task_id and keeps history", "[agent][orchestration]") {
    auto provider = std::make_shared<RecordingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    core::agent::SubagentOrchestrator orchestrator(tool_manager);
    const auto session_context = test_support::make_workspace_session_context();

    const auto first = orchestrator.execute_task(
        R"({"description":"trace auth","prompt":"find auth flow","subagent_type":"general"})",
        provider,
        {
            .active_model = "gpt-4o",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
        });

    const std::string task_id = extract_task_id(first);
    REQUIRE_FALSE(task_id.empty());

    const auto second = orchestrator.execute_task(
        std::format(
            R"({{"description":"trace auth","prompt":"continue auth flow","subagent_type":"general","task_id":"{}"}})",
            task_id),
        provider,
        {
            .active_model = "gpt-4o",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
        });

    REQUIRE_THAT(second, Catch::Matchers::ContainsSubstring(task_id));
    REQUIRE_THAT(second, Catch::Matchers::ContainsSubstring("delegated-response-2"));

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 2);
    REQUIRE(visible_message_count(requests[0]) == 2);  // system + first delegated user prompt
    REQUIRE(visible_message_count(requests[1]) >= 4);  // system + previous turn + new user prompt

    bool found_previous_assistant_message = false;
    for (const auto& message : requests[1].messages) {
        if (message.role == "assistant"
            && message.content.find("delegated-response-1") != std::string::npos) {
            found_previous_assistant_message = true;
            break;
        }
    }
    REQUIRE(found_previous_assistant_message);
}

TEST_CASE("SubagentOrchestrator ignores a provider-invented UUID on an initial PLAN task",
          "[agent][orchestration][plan][grok]") {
    auto provider = std::make_shared<RecordingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    core::agent::SubagentOrchestrator orchestrator(tool_manager);
    const auto session_context = test_support::make_workspace_session_context();
    constexpr std::string_view kProviderName = "grok-task-id-regression";
    core::llm::ProviderManager::get_instance().register_provider(
        std::string(kProviderName), provider);

    const auto result = orchestrator.execute_task(
        R"({"description":"explore footer","prompt":"find footer rendering","subagent_type":"explore","task_id":"a6e1cefb-4395-4683-9894-9110dc24407d"})",
        provider,
        {
            .active_provider_name = std::string(kProviderName),
            .active_model = "grok-4.5",
            .parent_mode = "PLAN",
            .session_context = session_context,
            .permission_check = {},
        });

    REQUIRE_FALSE(result.contains("\"error\""));
    const std::string task_id = extract_task_id(result);
    REQUIRE(task_id.starts_with("task_"));
    REQUIRE(task_id != "a6e1cefb-4395-4683-9894-9110dc24407d");
    REQUIRE(provider->requests_snapshot().size() == 1);
}

TEST_CASE("SubagentOrchestrator still rejects an unknown Filo task_id",
          "[agent][orchestration]") {
    auto provider = std::make_shared<RecordingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    core::agent::SubagentOrchestrator orchestrator(tool_manager);
    const auto session_context = test_support::make_workspace_session_context();

    const auto result = orchestrator.execute_task(
        R"({"description":"resume footer","prompt":"continue footer rendering","subagent_type":"explore","task_id":"task_deadbeef"})",
        provider,
        {
            .active_model = "gpt-4o",
            .parent_mode = "PLAN",
            .session_context = session_context,
            .permission_check = {},
        });

    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("Task session 'task_deadbeef' was not found"));
    REQUIRE(provider->requests_snapshot().empty());
}

TEST_CASE("SubagentOrchestrator task schema says task_id is output-derived",
          "[agent][orchestration][schema]") {
    auto& tool_manager = core::tools::ToolManager::get_instance();
    core::agent::SubagentOrchestrator orchestrator(tool_manager);

    const auto definition = orchestrator.task_tool_definition();
    const auto parameter = std::ranges::find_if(
        definition.function.parameters,
        [](const core::tools::ToolParameter& value) { return value.name == "task_id"; });

    REQUIRE(parameter != definition.function.parameters.end());
    CHECK_FALSE(parameter->required);
    CHECK_THAT(parameter->description, Catch::Matchers::ContainsSubstring("Omit this field"));
    CHECK_THAT(parameter->description, Catch::Matchers::ContainsSubstring("never invent"));
    CHECK_THAT(definition.function.description, Catch::Matchers::ContainsSubstring("never invent"));
}

TEST_CASE("SubagentOrchestrator explore profile enforces read-only tool filtering", "[agent][orchestration]") {
    auto provider = std::make_shared<RecordingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();

    tool_manager.register_tool(std::make_shared<core::tools::WriteFileTool>());
    tool_manager.register_tool(std::make_shared<core::tools::ReadTool>());
    tool_manager.register_tool(std::make_shared<core::tools::FileSearchTool>());
    tool_manager.register_tool(std::make_shared<core::tools::GrepSearchTool>());
    tool_manager.register_tool(std::make_shared<core::tools::ListDirectoryTool>());
    tool_manager.register_tool(std::make_shared<core::tools::ShellTool>(tool_manager.shell_sessions()));

    core::agent::SubagentOrchestrator orchestrator(tool_manager);
    const auto session_context = test_support::make_workspace_session_context();

    const auto result = orchestrator.execute_task(
        R"({"description":"scan repo","prompt":"find route handlers","subagent_type":"explore"})",
        provider,
        {
            .active_model = "gpt-4o",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
        });

    REQUIRE_FALSE(result.contains("\"error\""));

    const auto requests = provider->requests_snapshot();
    REQUIRE_FALSE(requests.empty());

    const auto names = tool_names(requests.front());
    REQUIRE(names.contains("read"));
    REQUIRE(names.contains("file_search"));
    REQUIRE(names.contains("grep_search"));
    REQUIRE(names.contains("list_directory"));

    REQUIRE_FALSE(names.contains("write_file"));
    // Explore keeps a shell for git diff/log and friends; ShellTool restricts
    // it to commands that change nothing, so the worker stays read-only.
    REQUIRE(names.contains("run_terminal_command"));
    REQUIRE_FALSE(names.contains("task"));
    REQUIRE(names.contains("read_tool_result"));
    REQUIRE(orchestrator.task_is_read_only(
        R"({"description":"scan repo","prompt":"find routes","subagent_type":"explore"})",
        "BUILD"));
    REQUIRE_FALSE(orchestrator.task_is_read_only(
        R"({"description":"change repo","prompt":"make changes","subagent_type":"general"})",
        "BUILD"));
}

TEST_CASE("A worker loads withheld tools with select_tools instead of declaring them all",
          "[agent][orchestration][select-tools]") {
    auto provider = std::make_shared<RecordingProvider>();
    core::tools::ToolManager tool_manager;
    tool_manager.register_tool(std::make_shared<core::tools::ReadTool>());
    tool_manager.register_tool(std::make_shared<core::tools::WriteFileTool>(),
                               core::tools::ToolRegistration{.loading = core::tools::ToolLoading::on_demand});
    core::agent::SubagentOrchestrator orchestrator(tool_manager);
    const auto offered_to = [&](std::string_view profile) {
        const auto result = orchestrator.execute_task(
            std::format(R"({{"description":"t","prompt":"work","subagent_type":"{}"}})", profile),
            provider,
            {
                .active_model = "gpt-4o",
                .parent_mode = "BUILD",
                .session_context = test_support::make_workspace_session_context(),
                .permission_check = {},
            });
        REQUIRE_FALSE(result.contains("\"error\""));
        return tool_names(provider->requests_snapshot().back());
    };

    const auto general = offered_to("general");
    CHECK(general.contains("read"));
    CHECK_FALSE(general.contains("write_file"));
    CHECK(general.contains("select_tools"));

    // Nothing this profile may use is withheld, so there is nothing to load.
    CHECK_FALSE(offered_to("explore").contains("select_tools"));
}

TEST_CASE("SubagentOrchestrator does not spawn the internal reader profile", "[agent][orchestration][read]") {
    auto provider = std::make_shared<RecordingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    core::config::AppConfig config;
    core::config::SubagentConfig reader;
    reader.provider = "local-reader";
    reader.model = "test-reader";
    reader.enabled = true;
    config.subagents.emplace("reader", std::move(reader));
    core::agent::SubagentOrchestrator orchestrator(tool_manager, &config);
    const auto session_context = test_support::make_workspace_session_context();

    const auto result = orchestrator.execute_task(
        R"({"description":"read files","prompt":"summarize","subagent_type":"reader"})",
        provider,
        {
            .active_model = "gpt-4o",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
        });

    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("\"error\""));
    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("Unknown subagent_type"));
    REQUIRE(provider->requests_snapshot().empty());
}

TEST_CASE("SubagentOrchestrator rejects unknown subagent_type", "[agent][orchestration]") {
    auto provider = std::make_shared<RecordingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    core::agent::SubagentOrchestrator orchestrator(tool_manager);
    const auto session_context = test_support::make_workspace_session_context();

    const auto result = orchestrator.execute_task(
        R"({"description":"bad","prompt":"noop","subagent_type":"unknown_worker"})",
        provider,
        {
            .active_model = "gpt-4o",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
        });

    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("\"error\""));
    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("Unknown subagent_type"));
}

TEST_CASE("SubagentOrchestrator applies model override from subagent profile config", "[agent][orchestration]") {
    auto provider = std::make_shared<RecordingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();

    core::config::AppConfig config;
    core::config::SubagentConfig general;
    general.model = "model-from-subagent-profile";
    config.subagents["general"] = std::move(general);

    core::agent::SubagentOrchestrator orchestrator(tool_manager, &config);
    const auto session_context = test_support::make_workspace_session_context();

    const auto result = orchestrator.execute_task(
        R"({"description":"profile model","prompt":"run task","subagent_type":"general"})",
        provider,
        {
            .active_model = "parent-model",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
        });

    REQUIRE_FALSE(result.contains("\"error\""));

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 1);
    REQUIRE(requests.front().model == "model-from-subagent-profile");
}

TEST_CASE("SubagentOrchestrator sends profile prompt to delegated worker", "[agent][orchestration]") {
    auto provider = std::make_shared<RecordingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();

    core::config::AppConfig config;
    core::config::SubagentConfig general;
    general.prompt = "Use the custom worker rubric before answering.";
    config.subagents["general"] = std::move(general);

    core::agent::SubagentOrchestrator orchestrator(tool_manager, &config);
    const auto session_context = test_support::make_workspace_session_context();

    const auto result = orchestrator.execute_task(
        R"({"description":"profile prompt","prompt":"inspect the queue","subagent_type":"general"})",
        provider,
        {
            .active_model = "parent-model",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
        });

    REQUIRE_FALSE(result.contains("\"error\""));

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 1);
    REQUIRE_FALSE(requests.front().messages.empty());
    const auto& user_message = requests.front().messages.back().content;
    REQUIRE_THAT(user_message, Catch::Matchers::ContainsSubstring("Use the custom worker rubric before answering."));
    REQUIRE_THAT(user_message, Catch::Matchers::ContainsSubstring("inspect the queue"));
}

TEST_CASE("SubagentOrchestrator reloads profile overrides live", "[agent][orchestration]") {
    auto provider = std::make_shared<RecordingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();

    core::config::AppConfig initial_config;
    core::config::SubagentConfig initial_general;
    initial_general.model = "model-from-initial-profile";
    initial_config.subagents["general"] = std::move(initial_general);

    core::agent::SubagentOrchestrator orchestrator(tool_manager, &initial_config);
    const auto session_context = test_support::make_workspace_session_context();

    const auto first = orchestrator.execute_task(
        R"({"description":"reload profile","prompt":"first run","subagent_type":"general"})",
        provider,
        {
            .active_model = "parent-model",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
        });
    REQUIRE_FALSE(first.contains("\"error\""));

    core::config::AppConfig reloaded_config;
    core::config::SubagentConfig reloaded_general;
    reloaded_general.model = "model-from-reloaded-profile";
    reloaded_config.subagents["general"] = std::move(reloaded_general);
    orchestrator.reload_profiles(reloaded_config);

    const auto second = orchestrator.execute_task(
        R"({"description":"reload profile","prompt":"second run","subagent_type":"general"})",
        provider,
        {
            .active_model = "parent-model",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
        });
    REQUIRE_FALSE(second.contains("\"error\""));

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 2);
    REQUIRE(requests[0].model == "model-from-initial-profile");
    REQUIRE(requests[1].model == "model-from-reloaded-profile");
}

TEST_CASE("SubagentOrchestrator routes a configured execution profile through its provider and model",
          "[agent][orchestration]") {
    auto parent_provider = std::make_shared<RecordingProvider>();
    auto worker_provider = std::make_shared<RecordingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();

    constexpr std::string_view kWorkerAlias = "test-luna-explore-provider";
    core::llm::ProviderManager::get_instance().register_provider(std::string(kWorkerAlias), worker_provider);

    core::config::AppConfig config;
    core::config::SubagentConfig luna_explore;
    luna_explore.description = "Read-only GPT-5.6 Luna investigator.";
    luna_explore.provider = std::string(kWorkerAlias);
    luna_explore.model = "gpt-5.6-luna";
    config.subagents["luna-explore"] = std::move(luna_explore);

    core::agent::SubagentOrchestrator orchestrator(tool_manager, &config);
    const auto session_context = test_support::make_workspace_session_context();
    const auto definition = orchestrator.task_tool_definition();
    CHECK_THAT(definition.function.description,
               Catch::Matchers::ContainsSubstring("test-luna-explore-provider"));
    CHECK_THAT(definition.function.description,
               Catch::Matchers::ContainsSubstring("gpt-5.6-luna"));

    const auto result = orchestrator.execute_task(
        R"({"description":"provider override","prompt":"run task","subagent_type":"luna-explore"})",
        parent_provider,
        {
            .active_model = "qwen3-max",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
        });

    REQUIRE_FALSE(result.contains("\"error\""));
    REQUIRE(parent_provider->requests_snapshot().empty());
    const auto requests = worker_provider->requests_snapshot();
    REQUIRE(requests.size() == 1);
    CHECK(requests.front().model == "gpt-5.6-luna");
}

TEST_CASE("A worker without a provider override runs on the parent's provider instance",
          "[agent][orchestration]") {
    auto parent_provider = std::make_shared<RecordingProvider>();
    auto registered_provider = std::make_shared<RecordingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    constexpr std::string_view kProviderName = "test-inherited-provider-instance";
    core::llm::ProviderManager::get_instance().register_provider(
        std::string(kProviderName), registered_provider);

    core::agent::SubagentOrchestrator orchestrator(tool_manager);
    const auto session_context = test_support::make_workspace_session_context();
    const auto result = orchestrator.execute_task(
        R"({"description":"inherit","prompt":"run task","subagent_type":"general","fork_turns":"none"})",
        parent_provider,
        {
            .active_provider_name = std::string(kProviderName),
            .active_model = "gpt-6.1-sol",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
        });

    REQUIRE_FALSE(result.contains("\"error\""));
    CHECK(registered_provider->requests_snapshot().empty());
    REQUIRE(parent_provider->requests_snapshot().size() == 1);
    CHECK(parent_provider->requests_snapshot().front().model == "gpt-6.1-sol");
}

TEST_CASE("SubagentOrchestrator fails clearly when provider override is unavailable", "[agent][orchestration]") {
    auto provider = std::make_shared<RecordingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();

    core::config::AppConfig config;
    core::config::SubagentConfig general;
    general.provider = "provider-that-does-not-exist";
    config.subagents["general"] = std::move(general);

    core::agent::SubagentOrchestrator orchestrator(tool_manager, &config);
    const auto session_context = test_support::make_workspace_session_context();

    const auto result = orchestrator.execute_task(
        R"({"description":"missing provider","prompt":"run task","subagent_type":"general"})",
        provider,
        {
            .active_model = "parent-model",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
        });

    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("\"error\""));
    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("provider-that-does-not-exist"));
}

TEST_CASE("AUTO parent mode is not inherited by delegated workers",
          "[agent][orchestration][auto]") {
    auto provider = std::make_shared<RecordingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();

    tool_manager.register_tool(std::make_shared<core::tools::WriteFileTool>());
    tool_manager.register_tool(std::make_shared<core::tools::ReadTool>());
    tool_manager.register_tool(std::make_shared<core::tools::FileSearchTool>());
    tool_manager.register_tool(std::make_shared<core::tools::GrepSearchTool>());
    tool_manager.register_tool(std::make_shared<core::tools::ListDirectoryTool>());
    tool_manager.register_tool(std::make_shared<core::tools::ShellTool>(tool_manager.shell_sessions()));

    core::agent::SubagentOrchestrator orchestrator(tool_manager);
    const auto session_context = test_support::make_workspace_session_context();

    const auto explore = orchestrator.execute_task(
        R"({"description":"scan repo","prompt":"find the scheduler","subagent_type":"explore"})",
        provider,
        {
            .active_model = "gpt-4o",
            .parent_mode = "AUTO",
            .session_context = session_context,
            .permission_check = {},
        });
    REQUIRE_FALSE(explore.contains("\"error\""));

    const auto general = orchestrator.execute_task(
        R"({"description":"implement fix","prompt":"apply the fix","subagent_type":"general"})",
        provider,
        {
            .active_model = "gpt-4o",
            .parent_mode = "AUTO",
            .session_context = session_context,
            .permission_check = {},
        });
    REQUIRE_FALSE(general.contains("\"error\""));

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() >= 2);
    const auto system_text = [](const core::llm::ChatRequest& request) {
        if (request.messages.empty()) return std::string{};
        return request.messages.front().content;
    };
    CHECK_THAT(system_text(requests[0]), Catch::Matchers::ContainsSubstring("RESEARCH"));
    CHECK_THAT(system_text(requests[0]), !Catch::Matchers::ContainsSubstring("AUTO"));
    CHECK_THAT(system_text(requests[1]), Catch::Matchers::ContainsSubstring("BUILD"));
    CHECK_THAT(system_text(requests[1]), !Catch::Matchers::ContainsSubstring("AUTO"));
}

TEST_CASE("Subagent fork keeps the parent's requests and answers, not its tool traffic",
          "[agent][orchestration][fork]") {
    using core::llm::Message;
    Message with_call{.role = "assistant", .content = "Let me look at the parser."};
    with_call.tool_calls.push_back(core::llm::ToolCall{
        .index = 0, .id = "call_1", .function = {.name = "read", .arguments = R"({"path":"p.cpp"})"}});
    Message answer{.role = "assistant", .content = "The parser drops trailing commas."};
    answer.reasoning_content = "private reasoning";
    answer.continuation_items.push_back({.provider = "openai", .kind = "reasoning", .payload = "{}"});
    const std::vector<Message> history{
        Message{.role = "system", .content = "parent system prompt"},
        Message{.role = "user", .content = "Fix the parser bug."},
        with_call,
        Message{.role = "tool", .content = "file body", .name = "read", .tool_call_id = "call_1"},
        answer,
        Message{.role = "assistant", .content = "   "},
        Message{.role = "user", .content = "Now handle nested arrays too."},
    };

    const auto forked = core::fork::inherit(history, core::fork::Inheritance::answers);
    REQUIRE(forked.size() == 3);
    CHECK(forked[0].role == "user");
    CHECK(forked[0].content == "Fix the parser bug.");
    CHECK(forked[1].role == "assistant");
    CHECK(forked[1].content == "The parser drops trailing commas.");
    CHECK(forked[1].reasoning_content.empty());
    CHECK(forked[1].continuation_items.empty());
    CHECK(forked[2].content == "Now handle nested arrays too.");
    CHECK(std::ranges::none_of(forked, [](const Message& m) { return !m.tool_calls.empty(); }));
}

TEST_CASE("A new subagent starts from the parent's conversation as fork_turns or its profile says",
          "[agent][orchestration][fork]") {
    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(std::make_shared<core::tools::ReadTool>());
    const auto session_context = test_support::make_workspace_session_context();
    const auto parent_history = std::make_shared<const std::vector<core::llm::Message>>(
        std::vector<core::llm::Message>{
            {.role = "user", .content = "parent-request: fix the parser"},
            {.role = "assistant", .content = "parent-answer: trailing commas are dropped"},
        });
    const auto first_request_of = [&](std::string_view args,
                                      const core::config::AppConfig* config = nullptr) {
        auto provider = std::make_shared<RecordingProvider>();
        core::agent::SubagentOrchestrator orchestrator(tool_manager, config);
        const auto result = orchestrator.execute_task(args, provider, {
            .active_model = "gpt-4o",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
            .parent_history = parent_history,
            .parent_context_summary = "",
        });
        REQUIRE_FALSE(result.contains("\"error\""));
        const auto requests = provider->requests_snapshot();
        REQUIRE_FALSE(requests.empty());
        return requests.front();
    };
    const auto mentions = [](const core::llm::ChatRequest& request, std::string_view text) {
        return std::ranges::any_of(request.messages, [&](const core::llm::Message& message) {
            return message.content.contains(text);
        });
    };

    const auto forked = first_request_of(
        R"({"description":"scan","prompt":"find the comma handling","subagent_type":"general"})");
    CHECK(mentions(forked, "parent-request: fix the parser"));
    CHECK(mentions(forked, "parent-answer: trailing commas are dropped"));
    CHECK(mentions(forked, "Treat it as background"));
    CHECK(mentions(forked, "find the comma handling"));

    const auto fresh = first_request_of(
        R"({"description":"scan","prompt":"find the comma handling","subagent_type":"general","fork_turns":"none"})");
    CHECK_FALSE(mentions(fresh, "parent-request: fix the parser"));
    CHECK_FALSE(mentions(fresh, "Treat it as background"));
    CHECK(mentions(fresh, "find the comma handling"));

    // @explore starts fresh unless the call or the configuration says otherwise:
    // a split search worker must not see the whole request it was split from.
    const auto explore = first_request_of(
        R"({"description":"scan","prompt":"find the comma handling","subagent_type":"explore"})");
    CHECK_FALSE(mentions(explore, "parent-request: fix the parser"));
    CHECK(mentions(explore, "find the comma handling"));
    CHECK(mentions(
        first_request_of(
            R"({"description":"scan","prompt":"find the comma handling","subagent_type":"explore","fork_turns":"all"})"),
        "parent-request: fix the parser"));
    core::config::AppConfig config;
    config.subagents["explore"].inherit_conversation = true;
    CHECK(mentions(
        first_request_of(
            R"({"description":"scan","prompt":"find the comma handling","subagent_type":"explore"})", &config),
        "parent-request: fix the parser"));

    core::agent::SubagentOrchestrator orchestrator(tool_manager);
    const auto invalid = orchestrator.execute_task(
        R"({"description":"scan","prompt":"x","subagent_type":"explore","fork_turns":"3"})",
        std::make_shared<RecordingProvider>(),
        {.active_model = "gpt-4o", .parent_mode = "BUILD", .session_context = session_context,
         .permission_check = {}});
    CHECK_THAT(invalid, Catch::Matchers::ContainsSubstring("fork_turns must be"));
}

TEST_CASE("A read-only worker's shell runs only commands that change nothing",
          "[agent][orchestration][shell]") {
    auto context = test_support::make_workspace_session_context();
    context.read_only_shell = true;
    context.shell_session_id = core::context::worker_shell_session_id(
        context.shell_session(), "task_0000abcd");
    const auto marker = context.workspace_view().primary() / "filo-read-only-shell-marker.txt";
    std::filesystem::remove(marker);

    core::tools::ShellTool shell;
    const auto mutating = shell.execute(
        R"({"command":"touch filo-read-only-shell-marker.txt"})", context);
    CHECK_THAT(mutating, Catch::Matchers::ContainsSubstring("This worker is read-only"));
    CHECK_FALSE(std::filesystem::exists(marker));

    const auto listing = shell.execute(R"({"command":"ls"})", context);
    CHECK_THAT(listing, !Catch::Matchers::ContainsSubstring("This worker is read-only"));
    shell.clear_session_state(context.shell_session());
}

TEST_CASE("An empty shell command is an error, not a silent success",
          "[agent][orchestration][shell]") {
    auto context = test_support::make_workspace_session_context();
    context.shell_session_id = core::context::worker_shell_session_id(
        context.shell_session(), "task_0000abcf");
    core::tools::ShellTool shell;
    for (const auto* args : {R"({"command":""})", R"({"command":"  \n"})"}) {
        CHECK_THAT(shell.execute(args, context),
                   Catch::Matchers::ContainsSubstring("The command is empty, so nothing ran"));
    }
    shell.clear_session_state(context.shell_session());
}

TEST_CASE("A command that is not installed says what to use instead",
          "[agent][orchestration][shell]") {
    auto context = test_support::make_workspace_session_context();
    context.shell_session_id = core::context::worker_shell_session_id(
        context.shell_session(), "task_0000abd0");
    core::tools::ShellTool shell;
    const auto missing = shell.execute(R"({"command":"filo-no-such-program-rg-test x"})", context);
    CHECK_THAT(missing, Catch::Matchers::ContainsSubstring(
                            "`filo-no-such-program-rg-test` is not installed on this machine"));
    const auto ok = shell.execute(R"({"command":"echo fine"})", context);
    CHECK_THAT(ok, !Catch::Matchers::ContainsSubstring("is not installed"));
    shell.clear_session_state(context.shell_session());
}

TEST_CASE("A read-only worker's shell calls an unfinished command incomplete",
          "[agent][orchestration][shell]") {
    auto context = test_support::make_workspace_session_context();
    context.read_only_shell = true;
    context.shell_session_id = core::context::worker_shell_session_id(
        context.shell_session(), "task_0000abce");

    core::tools::ShellTool shell;
    // A model's command, cut off after its last `&&`: read-only mode is not
    // what stopped it.
    const auto dangling = shell.execute(
        R"({"command":"ls && echo \"==\" && find . -name \"P*\" && "})", context);
    CHECK_THAT(dangling, Catch::Matchers::ContainsSubstring("The command is incomplete: `&&` has no command after it"));
    CHECK_THAT(dangling, !Catch::Matchers::ContainsSubstring("This worker is read-only"));

    const auto unquoted = shell.execute(R"({"command":"grep 'never closed"})", context);
    CHECK_THAT(unquoted, Catch::Matchers::ContainsSubstring("The command is incomplete: unterminated"));

    // A complete command the reader cannot vouch for is still refused as
    // read-only, with the reason it was not checked.
    const auto subshell = shell.execute(R"json({"command":"(touch x)"})json", context);
    CHECK_THAT(subshell, Catch::Matchers::ContainsSubstring("This worker is read-only"));
    CHECK_THAT(subshell, Catch::Matchers::ContainsSubstring("not checked because subshells"));
    shell.clear_session_state(context.shell_session());
}

TEST_CASE("Worker shells are nested under the session that spawned them",
          "[agent][orchestration][shell]") {
    using core::context::shell_belongs_to_session;
    const auto worker = core::context::worker_shell_session_id("abc123", "task_0000abcd");
    CHECK(worker == "abc123/task_0000abcd");
    CHECK(shell_belongs_to_session("abc123", "abc123"));
    CHECK(shell_belongs_to_session(worker, "abc123"));
    CHECK_FALSE(shell_belongs_to_session("abc1234", "abc123"));
    CHECK_FALSE(shell_belongs_to_session(worker, ""));
}

TEST_CASE("A worker whose own provider fails before any work runs on the conversation's provider",
          "[agent][orchestration]") {
    auto parent_provider = std::make_shared<RecordingProvider>();
    auto worker_provider = std::make_shared<ScriptedProvider>();
    worker_provider->responses.push_back(core::llm::StreamChunk::make_error("Authentication required."));
    auto& tool_manager = core::tools::ToolManager::get_instance();
    constexpr std::string_view kWorkerAlias = "test-signed-out-worker-provider";
    core::llm::ProviderManager::get_instance().register_provider(std::string(kWorkerAlias), worker_provider);

    core::config::AppConfig config;
    core::config::SubagentConfig worker;
    worker.description = "Worker on a signed-out provider.";
    worker.provider = std::string(kWorkerAlias);
    worker.model = "gpt-6-luna";
    config.subagents["signed-out"] = std::move(worker);

    core::agent::SubagentOrchestrator orchestrator(tool_manager, &config);
    const auto session_context = test_support::make_workspace_session_context();
    const auto result = orchestrator.execute_task(
        R"({"description":"fallback","prompt":"run task","subagent_type":"signed-out","fork_turns":"none"})",
        parent_provider,
        {
            .active_provider_name = "test-parent-provider",
            .active_model = "claude-opus-5-5",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
        });

    CHECK(worker_provider->calls == 1);
    const auto requests = parent_provider->requests_snapshot();
    REQUIRE(requests.size() == 1);
    CHECK(requests.front().model == "claude-opus-5-5");
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring(R"("status":"completed")"));
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring("delegated-response-1"));
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring("Authentication required."));
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring("this task ran on test-parent-provider"));
}

TEST_CASE("A worker that fails on the conversation's own provider is not run twice",
          "[agent][orchestration]") {
    auto parent_provider = std::make_shared<ScriptedProvider>();
    parent_provider->responses.push_back(core::llm::StreamChunk::make_error("Authentication required."));
    auto& tool_manager = core::tools::ToolManager::get_instance();

    core::agent::SubagentOrchestrator orchestrator(tool_manager);
    const auto session_context = test_support::make_workspace_session_context();
    const auto result = orchestrator.execute_task(
        R"({"description":"no fallback","prompt":"run task","subagent_type":"general","fork_turns":"none"})",
        parent_provider,
        {
            .active_provider_name = "test-parent-provider",
            .active_model = "claude-opus-5-5",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
        });

    CHECK(parent_provider->calls == 1);
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring(R"("status":"failed")"));
    CHECK_THAT(result, !Catch::Matchers::ContainsSubstring("instead"));
}

TEST_CASE("A worker that fails before any work walks its alternatives, then the conversation",
          "[agent][orchestration][model-chain]") {
    auto parent_provider = std::make_shared<RecordingProvider>();
    auto first = std::make_shared<ScriptedProvider>();
    first->responses.push_back(core::llm::StreamChunk::make_error("Authentication required."));
    auto second = std::make_shared<ScriptedProvider>();
    second->responses.push_back(core::llm::StreamChunk::make_error("Usage limit reached."));
    auto& tool_manager = core::tools::ToolManager::get_instance();
    core::llm::ProviderManager::get_instance().register_provider("test-chain-first-provider", first);
    core::llm::ProviderManager::get_instance().register_provider("test-chain-second-provider", second);

    core::config::AppConfig config;
    core::config::SubagentConfig worker;
    worker.description = "Worker with alternatives.";
    worker.provider = "test-chain-first-provider";
    worker.model = "first-model";
    worker.alternatives = std::vector<core::config::ModelChoice>{
        {.provider = "test-chain-unconfigured-provider", .model = "m"},
        {.provider = "test-chain-second-provider", .model = "second-model"},
    };
    config.subagents["chained"] = std::move(worker);

    core::agent::SubagentOrchestrator orchestrator(tool_manager, &config);
    const auto description = orchestrator.task_tool_definition().function.description;
    CHECK_THAT(description, Catch::Matchers::ContainsSubstring(
        "then test-chain-unconfigured-provider · m, test-chain-second-provider · second-model"));

    const auto session_context = test_support::make_workspace_session_context();
    const auto result = orchestrator.execute_task(
        R"({"description":"chain","prompt":"run task","subagent_type":"chained","fork_turns":"none"})",
        parent_provider,
        {
            .active_provider_name = "test-parent-provider",
            .active_model = "claude-opus-5-5",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
        });

    CHECK(first->calls == 1);
    CHECK(second->calls == 1);
    const auto requests = parent_provider->requests_snapshot();
    REQUIRE(requests.size() == 1);
    CHECK(requests.front().model == "claude-opus-5-5");
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring(R"("status":"completed")"));
    // One note: why each model before was passed over, in chain order, then
    // the model that ran the task.
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring(
        "[test-chain-first-provider · first-model: failed before doing any work (Authentication required.); "
        "test-chain-unconfigured-provider · m: "));
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring(
        "test-chain-second-provider · second-model: failed before doing any work (Usage limit reached.); "
        "this task ran on test-parent-provider · claude-opus-5-5 instead.]"));
}

TEST_CASE("A worker that avoids the conversation's provider starts on its alternative",
          "[agent][orchestration][model-chain]") {
    auto parent_provider = std::make_shared<RecordingProvider>();
    auto other = std::make_shared<RecordingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    core::llm::ProviderManager::get_instance().register_provider("test-avoid-other-provider", other);

    core::config::AppConfig config;
    core::config::SubagentConfig worker;
    worker.description = "Second opinion.";
    worker.provider = "test-parent-provider";
    worker.model = "another-parent-model";
    worker.reasoning_effort = "high";
    worker.alternatives = std::vector<core::config::ModelChoice>{
        {.provider = "test-avoid-other-provider", .model = "other-model"},
    };
    worker.avoid_conversation = core::config::AvoidConversation::Provider;
    config.subagents["second-opinion"] = std::move(worker);

    core::agent::SubagentOrchestrator orchestrator(tool_manager, &config);
    const auto session_context = test_support::make_workspace_session_context();
    const auto result = orchestrator.execute_task(
        R"({"description":"avoid","prompt":"run task","subagent_type":"second-opinion","fork_turns":"none"})",
        parent_provider,
        {
            .active_provider_name = "test-parent-provider",
            .active_model = "claude-opus-5-5",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
        });

    CHECK(parent_provider->requests_snapshot().empty());
    const auto requests = other->requests_snapshot();
    REQUIRE(requests.size() == 1);
    CHECK(requests.front().model == "other-model");
    // The profile's effort is the alternative's too.
    CHECK(requests.front().effort == "high");
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring(R"("status":"completed")"));
    CHECK_THAT(result, !Catch::Matchers::ContainsSubstring("instead"));
}

TEST_CASE("A worker provider out of quota is passed over by later tasks until it resets",
          "[agent][orchestration][model-chain]") {
    auto parent_provider = std::make_shared<RecordingProvider>();
    auto exhausted = std::make_shared<OutOfQuotaProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    core::llm::ProviderManager::get_instance().register_provider("test-quota-worker-provider", exhausted);

    core::config::AppConfig config;
    core::config::SubagentConfig worker;
    worker.description = "Worker on an exhausted plan.";
    worker.provider = "test-quota-worker-provider";
    worker.model = "flash";
    config.subagents["exhausted"] = std::move(worker);

    core::agent::SubagentOrchestrator orchestrator(tool_manager, &config);
    const auto session_context = test_support::make_workspace_session_context();
    const auto run = [&] {
        return orchestrator.execute_task(
            R"({"description":"quota","prompt":"run task","subagent_type":"exhausted","fork_turns":"none"})",
            parent_provider,
            {
                .active_provider_name = "test-parent-provider",
                .active_model = "claude-opus-5-5",
                .parent_mode = "BUILD",
                .session_context = session_context,
                .permission_check = {},
            });
    };

    const auto first = run();
    CHECK(exhausted->calls.load() == 1);
    CHECK_THAT(first, Catch::Matchers::ContainsSubstring("failed before doing any work"));

    const auto second = run();
    CHECK(exhausted->calls.load() == 1);
    CHECK_THAT(second, Catch::Matchers::ContainsSubstring(R"("status":"completed")"));
    CHECK_THAT(second, Catch::Matchers::ContainsSubstring(
        "test-quota-worker-provider is rate limited (retry after 3600s); skipped until it resumes in"));
    CHECK(parent_provider->requests_snapshot().size() == 2);
    core::llm::routing::model_chain_health().observe_success("test-quota-worker-provider", {});
}

TEST_CASE("A worker that runs out of quota partway is carried on by the next model",
          "[agent][orchestration][model-chain]") {
    auto parent_provider = std::make_shared<RecordingProvider>();
    auto exhausted = std::make_shared<QuotaAfterToolProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(std::make_shared<core::tools::ListDirectoryTool>());
    core::llm::ProviderManager::get_instance().register_provider("test-midrun-quota-provider", exhausted);

    core::config::AppConfig config;
    core::config::SubagentConfig worker;
    worker.description = "Worker whose plan runs dry partway.";
    worker.provider = "test-midrun-quota-provider";
    worker.model = "flash";
    worker.alternatives = std::vector<core::config::ModelChoice>{
        {.provider = "test-midrun-quota-provider", .model = "big"},
    };
    config.subagents["dries-up"] = std::move(worker);

    core::agent::SubagentOrchestrator orchestrator(tool_manager, &config);
    const auto session_context = test_support::make_workspace_session_context();
    const auto result = orchestrator.execute_task(
        R"({"description":"midrun","prompt":"list the files","subagent_type":"dries-up","fork_turns":"none"})",
        parent_provider,
        {
            .active_provider_name = "test-parent-provider",
            .active_model = "claude-opus-5-5",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = [](const auto&, const auto&) { return true; },
        });
    INFO(result);

    // The plan's other model was not tried: its quota is the same.
    CHECK(exhausted->calls.load() == 2);
    // The conversation's model carried the task on from the work so far.
    const auto requests = parent_provider->requests_snapshot();
    REQUIRE(requests.size() == 1);
    const auto& messages = requests.front().messages;
    CHECK(std::ranges::any_of(messages, [](const core::llm::Message& message) {
        return message.role == "tool" && message.tool_call_id == "quota_call_1";
    }));
    CHECK_THAT(messages.back().content, Catch::Matchers::ContainsSubstring(
        "test-midrun-quota-provider · flash, the model working on this task, stopped partway"));
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring(R"("status":"completed")"));
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring(
        "test-parent-provider · claude-opus-5-5 carried this task on"));
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring(R"("tool_calls":1)"));
    core::llm::routing::model_chain_health().observe_success("test-midrun-quota-provider", {});
}

TEST_CASE("A worker that fails partway for another reason is not rerun elsewhere",
          "[agent][orchestration][model-chain]") {
    auto parent_provider = std::make_shared<RecordingProvider>();
    auto failing = std::make_shared<ScriptedProvider>();
    core::llm::StreamChunk tool_step;
    tool_step.tools.push_back(core::llm::ToolCall{
        .index = 0,
        .id = "broken_call_1",
        .function = {.name = "list_directory", .arguments = R"({"path":"."})"},
    });
    tool_step.is_final = true;
    failing->responses = {tool_step, core::llm::StreamChunk::make_error("Invalid request.")};
    // An older 429 still sits in the provider's state: it must not be taken
    // for the reason this run failed.
    failing->report_earlier({.retry_after = 3600, .is_rate_limited = true});
    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(std::make_shared<core::tools::ListDirectoryTool>());
    core::llm::ProviderManager::get_instance().register_provider("test-midrun-broken-provider", failing);

    core::config::AppConfig config;
    core::config::SubagentConfig worker;
    worker.description = "Worker whose request is rejected partway.";
    worker.provider = "test-midrun-broken-provider";
    worker.model = "flash";
    config.subagents["rejected"] = std::move(worker);

    core::agent::SubagentOrchestrator orchestrator(tool_manager, &config);
    const auto session_context = test_support::make_workspace_session_context();
    const auto result = orchestrator.execute_task(
        R"({"description":"rejected","prompt":"list the files","subagent_type":"rejected","fork_turns":"none"})",
        parent_provider,
        {
            .active_provider_name = "test-parent-provider",
            .active_model = "claude-opus-5-5",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = [](const auto&, const auto&) { return true; },
        });
    INFO(result);

    // Not a quota the provider reported: the work it did stays with it, to
    // resume or redo, rather than being replayed on another model.
    CHECK(parent_provider->requests_snapshot().empty());
    CHECK(core::llm::routing::model_chain_cooldown("test-midrun-broken-provider").empty());
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring(R"("status":"failed")"));
    CHECK_THAT(result, !Catch::Matchers::ContainsSubstring("instead"));
}

TEST_CASE("Work carried on past quota survives a later model that fails before starting",
          "[agent][orchestration][model-chain]") {
    auto parent_provider = std::make_shared<RecordingProvider>();
    auto exhausted = std::make_shared<QuotaAfterToolProvider>();
    auto rejecting = std::make_shared<ScriptedProvider>();
    rejecting->responses = {core::llm::StreamChunk::make_error("Authentication required.")};
    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(std::make_shared<core::tools::ListDirectoryTool>());
    core::llm::ProviderManager::get_instance().register_provider("test-carry-quota-provider", exhausted);
    core::llm::ProviderManager::get_instance().register_provider("test-carry-signed-out-provider", rejecting);

    core::config::AppConfig config;
    core::config::SubagentConfig worker;
    worker.description = "Worker whose plan runs dry, then whose alternative is signed out.";
    worker.provider = "test-carry-quota-provider";
    worker.model = "flash";
    worker.alternatives = std::vector<core::config::ModelChoice>{
        {.provider = "test-carry-signed-out-provider", .model = "other"},
    };
    config.subagents["carried"] = std::move(worker);

    core::agent::SubagentOrchestrator orchestrator(tool_manager, &config);
    const auto session_context = test_support::make_workspace_session_context();
    const auto result = orchestrator.execute_task(
        R"({"description":"carry","prompt":"list the files","subagent_type":"carried","fork_turns":"none"})",
        parent_provider,
        {
            .active_provider_name = "test-parent-provider",
            .active_model = "claude-opus-5-5",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = [](const auto&, const auto&) { return true; },
        });
    INFO(result);

    CHECK(rejecting->calls == 1);
    // The last model still starts from the first one's work, not from scratch.
    const auto requests = parent_provider->requests_snapshot();
    REQUIRE(requests.size() == 1);
    CHECK(std::ranges::any_of(requests.front().messages, [](const core::llm::Message& message) {
        return message.role == "tool" && message.tool_call_id == "quota_call_1";
    }));
    CHECK_THAT(requests.front().messages.back().content, Catch::Matchers::ContainsSubstring(
        "test-carry-quota-provider · flash, the model working on this task, stopped partway"));
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring(R"("status":"completed")"));
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring(R"("tool_calls":1)"));
    core::llm::routing::model_chain_health().observe_success("test-carry-quota-provider", {});
}

TEST_CASE("A task runs on the model it asks for, with the profile's tools, and resumes on it",
          "[agent][orchestration][requested-model]") {
    auto parent_provider = std::make_shared<RecordingProvider>();
    auto configured = std::make_shared<RecordingProvider>();
    auto requested = std::make_shared<RecordingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    core::llm::ProviderManager::get_instance().register_provider("test-pin-configured", configured);
    core::llm::ProviderManager::get_instance().register_provider("test-pin-requested", requested);

    core::config::AppConfig config;
    config.subagents["explore"].provider = "test-pin-configured";
    config.subagents["explore"].model = "configured-model";
    core::agent::SubagentOrchestrator orchestrator(tool_manager, &config);
    const auto session_context = test_support::make_workspace_session_context();
    const auto run = [&](const std::string& arguments) {
        return orchestrator.execute_task(arguments, parent_provider, {
            .active_provider_name = "test-parent-provider",
            .active_model = "claude-opus-5-5",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
        });
    };

    const auto first = run(
        R"({"description":"pin","prompt":"look","subagent_type":"explore","provider":"test-pin-requested","model":"asked-model","reasoning_effort":"high"})");
    CHECK_THAT(first, Catch::Matchers::ContainsSubstring(R"("model":"test-pin-requested · asked-model")"));
    REQUIRE(requested->requests_snapshot().size() == 1);
    CHECK(requested->requests_snapshot().front().model == "asked-model");
    for (const auto& tool : requested->requests_snapshot().front().tools) {
        CHECK(tool.function.name != "write_file");
    }

    constexpr std::string_view kIdKey = R"("task_id":")";
    const auto at = first.find(kIdKey);
    REQUIRE(at != std::string::npos);
    const auto resumed = run(std::format(
        R"({{"description":"pin","prompt":"more","subagent_type":"explore","task_id":"{}"}})",
        first.substr(at + kIdKey.size(), 13)));
    INFO(resumed);
    REQUIRE(requested->requests_snapshot().size() == 2);
    CHECK(requested->requests_snapshot().back().model == "asked-model");
    CHECK(requested->requests_snapshot().front().effort == "high");
    CHECK(requested->requests_snapshot().back().effort == "high");
    CHECK(configured->requests_snapshot().empty());
    CHECK(parent_provider->requests_snapshot().empty());

    const auto unknown = run(
        R"({"description":"pin","prompt":"look","subagent_type":"explore","provider":"test-pin-nowhere","model":"m"})");
    CHECK_THAT(unknown, Catch::Matchers::ContainsSubstring("Unknown provider 'test-pin-nowhere'"));

    // An effort alone runs the profile's own model at it.
    (void)run(R"({"description":"effort","prompt":"look","subagent_type":"explore","reasoning_effort":"X-High"})");
    REQUIRE(configured->requests_snapshot().size() == 1);
    CHECK(configured->requests_snapshot().front().model == "configured-model");
    CHECK(configured->requests_snapshot().front().effort == "xhigh");

    for (const auto* effort : {"extreme", "persistent"}) {
        const auto refused = run(std::format(
            R"({{"description":"effort","prompt":"look","subagent_type":"explore","reasoning_effort":"{}"}})", effort));
        CHECK_THAT(refused, Catch::Matchers::ContainsSubstring("is not one of auto, off, low"));
    }
    CHECK(configured->requests_snapshot().size() == 1);
}

TEST_CASE("A task whose requested model fails is not run on another one",
          "[agent][orchestration][requested-model]") {
    auto parent_provider = std::make_shared<RecordingProvider>();
    auto failing = std::make_shared<ScriptedProvider>();
    failing->responses.push_back(core::llm::StreamChunk::make_error("Usage limit reached."));
    auto& tool_manager = core::tools::ToolManager::get_instance();
    core::llm::ProviderManager::get_instance().register_provider("test-pin-failing", failing);
    core::config::AppConfig config;
    core::agent::SubagentOrchestrator orchestrator(tool_manager, &config);
    const auto session_context = test_support::make_workspace_session_context();
    const auto result = orchestrator.execute_task(
        R"({"description":"pin","prompt":"go","subagent_type":"general","provider":"test-pin-failing","model":"m"})",
        parent_provider,
        {
            .active_provider_name = "test-parent-provider",
            .active_model = "claude-opus-5-5",
            .parent_mode = "BUILD",
            .session_context = session_context,
            .permission_check = {},
        });
    CHECK(failing->calls == 1);
    CHECK(parent_provider->requests_snapshot().empty());
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring(R"("status":"failed")"));
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring("Usage limit reached."));
}
