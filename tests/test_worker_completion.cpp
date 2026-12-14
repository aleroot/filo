#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/agent/DelegatedAgentRunner.hpp"
#include "core/agent/SubagentOrchestrator.hpp"
#include "core/agent/WorkerCompletion.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/llm/Models.hpp"
#include "core/tools/ListDirectoryTool.hpp"
#include "core/tools/ToolManager.hpp"
#include "TestSessionContext.hpp"

#include <algorithm>
#include <condition_variable>
#include <format>
#include <mutex>
#include <string>
#include <vector>

namespace {

namespace completion = core::agent::worker_completion;
using Catch::Matchers::ContainsSubstring;

[[nodiscard]] bool is_check(const core::llm::Message& message) {
    return message.role == "user" && message.content.contains("[Completion check]");
}

[[nodiscard]] core::llm::StreamChunk list_directory_call(std::size_t call) {
    core::llm::StreamChunk chunk;
    chunk.tools.push_back(core::llm::ToolCall{
        .index = 0,
        .id = std::format("worker_call_{}", call),
        .function = {.name = "list_directory", .arguments = R"({"path":"."})"},
    });
    chunk.is_final = true;
    return chunk;
}

[[nodiscard]] core::llm::StreamChunk text(std::string content) {
    core::llm::StreamChunk chunk;
    chunk.content = std::move(content);
    chunk.is_final = true;
    return chunk;
}

/// A worker that lists a directory, then reports that it gave up. How it
/// answers the completion check depends on the case.
class GivingUpWorker final : public core::llm::LLMProvider {
public:
    enum class OnCheck { Confirm, Continue, Fail, ConfirmAtHandoff };

    explicit GivingUpWorker(OnCheck on_check) : on_check_(on_check) {}

    void stream_response(const core::llm::ChatRequest& request,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        std::size_t call = 0;
        {
            std::lock_guard lock(mutex_);
            requests_.push_back(request);
            call = requests_.size();
        }
        const auto& messages = request.messages;
        const auto check = std::ranges::find_if(messages, is_check);
        const bool tool_ran_since = [&](auto from) {
            return std::any_of(from, messages.end(), [](const auto& m) { return m.role == "tool"; });
        }(check == messages.end() ? messages.begin() : check);

        if (check == messages.end()) {
            callback(tool_ran_since ? text("I could not finish: the listing was cut.")
                                    : list_directory_call(call));
            return;
        }
        switch (on_check_) {
            case OnCheck::Confirm: callback(text("`REPORT_FINAL`")); return;
            case OnCheck::Fail: callback(core::llm::StreamChunk::make_error("provider unavailable")); return;
            case OnCheck::ConfirmAtHandoff:
                // Works through the rest of the budget, then confirms on the handoff.
                callback(messages.back().content.contains("final model step")
                             ? text("REPORT_FINAL\nCOVERAGE: complete")
                             : list_directory_call(call));
                return;
            case OnCheck::Continue:
                callback(tool_ran_since ? text("Updated report: every file listed.")
                                        : list_directory_call(call));
                return;
        }
    }

    [[nodiscard]] std::vector<core::llm::ChatRequest> requests() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }

private:
    OnCheck on_check_;
    mutable std::mutex mutex_;
    std::vector<core::llm::ChatRequest> requests_;
};

/// The tool manager with the one tool these workers call.
[[nodiscard]] core::tools::ToolManager& tools_with_list_directory() {
    auto& tools = core::tools::ToolManager::get_instance();
    tools.register_tool(std::make_shared<core::tools::ListDirectoryTool>());
    return tools;
}

[[nodiscard]] std::string run_explore_task(const std::shared_ptr<core::llm::LLMProvider>& provider) {
    auto& tools = tools_with_list_directory();
    core::agent::SubagentOrchestrator orchestrator(tools);
    return orchestrator.execute_task(
        R"({"description":"list files","prompt":"list every file","subagent_type":"explore","max_steps":8})",
        provider,
        {
            .parent_mode = "BUILD",
            .session_context = test_support::make_workspace_session_context(),
            .permission_check = [](const auto&, const auto&) { return true; },
        });
}

/// Answers with the scripted chunks, then holds every later request until
/// released, so the worker times out in the request after them.
class StallingWorker final : public core::llm::LLMProvider {
public:
    explicit StallingWorker(std::vector<core::llm::StreamChunk> script) : script_(std::move(script)) {}

    void stream_response(const core::llm::ChatRequest&,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        std::unique_lock lock(mutex_);
        if (calls_ < script_.size()) {
            const auto chunk = script_[calls_++];
            lock.unlock();
            callback(chunk);
            return;
        }
        cv_.wait(lock, [&] { return released_; });
        lock.unlock();
        callback(text("late"));
    }

    void release() {
        std::lock_guard lock(mutex_);
        released_ = true;
        cv_.notify_all();
    }

private:
    std::vector<core::llm::StreamChunk> script_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::size_t calls_ = 0;
    bool released_ = false;
};

[[nodiscard]] core::agent::DelegatedAgentRunner::Result run_until_timeout(
    const std::shared_ptr<StallingWorker>& provider, bool completion_check) {
    auto& tools = tools_with_list_directory();
    auto result = core::agent::DelegatedAgentRunner::run({
        .provider = provider,
        .tool_manager = tools,
        .session_context = test_support::make_workspace_session_context(),
        .allowed_tools = {"list_directory"},
        .max_steps = 6,
        .prompt = "find the parser",
        .timeout = std::chrono::milliseconds(300),
        .permission_check = [](std::string_view, std::string_view) { return true; },
        .completion_check = completion_check,
    });
    provider->release();
    CHECK(result.settled.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
    CHECK(result.timed_out());
    CHECK_THAT(result.final_text, ContainsSubstring("Worker timed out"));
    return result;
}

} // namespace

TEST_CASE("Workers are asked to check a report they gave with steps to spare",
          "[agent][orchestration][completion]") {
    const completion::TurnOutcome answered{.answered = true, .steps_used = 3, .max_steps = 10, .tool_calls = 2};
    CHECK(completion::should_check(answered));

    auto outcome = answered;
    SECTION("no final reply") { outcome.answered = false; }
    SECTION("failed turn") { outcome.failed = true; }
    SECTION("stopped turn") { outcome.stopped = true; }
    SECTION("budget reached") { outcome.budget_reached = true; }
    SECTION("answered without tools, having none") { outcome.tool_calls = 0; }
    SECTION("one step left") { outcome.steps_used = outcome.max_steps - completion::kMinStepsLeftForCheck + 1; }
    CHECK_FALSE(completion::should_check(outcome));
}

TEST_CASE("A worker that answered without calling the tools it had is checked",
          "[agent][orchestration][completion]") {
    const completion::TurnOutcome unused{
        .answered = true, .steps_used = 1, .max_steps = 10, .tool_calls = 0,
        .offered_tools = {"read", "grep_search"}};
    CHECK(completion::should_check(unused));
    // It is told which tools it has, so a belief that it has none does not stand.
    const auto prompt = completion::check_prompt(unused);
    CHECK_THAT(prompt, ContainsSubstring("without calling any tool"));
    CHECK_THAT(prompt, ContainsSubstring("read, grep_search"));
    CHECK_THAT(prompt, ContainsSubstring("REPORT_FINAL"));

    auto used = unused;
    used.tool_calls = 1;
    CHECK_THAT(completion::check_prompt(used), !ContainsSubstring("without calling any tool"));

    // A resumed worker may answer from what its earlier runs found.
    auto resumed = unused;
    resumed.called_tools_earlier = true;
    CHECK_FALSE(completion::should_check(resumed));
}

TEST_CASE("A long tool list is cut in the messages that name it",
          "[agent][orchestration][completion]") {
    std::vector<std::string> tools;
    for (int i = 0; i < 45; ++i) tools.push_back(std::format("tool_{}", i));
    const auto note = completion::unused_tools_note(false, tools);
    CHECK_THAT(note, ContainsSubstring("tool_39, and 5 more"));
    CHECK_THAT(note, !ContainsSubstring("tool_40"));
    CHECK(completion::unused_tools_note(true, tools).empty());
    CHECK(completion::unused_tools_note(false, {}).empty());
}

TEST_CASE("A reply to the completion check replaces the report unless it confirms it",
          "[agent][orchestration][completion]") {
    CHECK_THAT(completion::check_prompt({.tool_calls = 1}), ContainsSubstring("REPORT_FINAL"));
    for (const std::string_view confirmation : {"REPORT_FINAL", "`REPORT_FINAL`.", "  **REPORT_FINAL**\n", ""}) {
        INFO(confirmation);
        CHECK(completion::resolve_report("earlier", confirmation) == "earlier");
    }
    CHECK(completion::resolve_report("earlier", "REPORT_FINAL\n\n**New** report") == "**New** report");
    CHECK(completion::resolve_report("earlier", "Updated report") == "Updated report");
    CHECK(completion::resolve_report("earlier", "It printed REPORT_FINAL once") == "It printed REPORT_FINAL once");
}

TEST_CASE("A final-step handoff is covered only when its last line says complete",
          "[agent][orchestration][completion]") {
    CHECK_THAT(completion::handoff_instruction(), ContainsSubstring("final model step"));
    CHECK_THAT(completion::handoff_instruction(), ContainsSubstring("COVERAGE: complete"));
    for (const std::string_view line : {"COVERAGE: complete", "**COVERAGE:** complete", "`coverage: complete`.",
                                        "Coverage: Complete"}) {
        INFO(line);
        const auto handoff = completion::read_handoff(std::format("## Report\nfound it\n\n{}\n", line));
        CHECK(handoff.covered);
        CHECK(handoff.report == "## Report\nfound it");
    }
    for (const std::string_view report : {"found it\nCOVERAGE: incomplete: hooks", "found it",
                                          "COVERAGE: complete", "COVERAGE: complete\nfound it",
                                          "found it\nCOVERAGE: completed except hooks"}) {
        INFO(report);
        const auto handoff = completion::read_handoff(std::string(report));
        CHECK_FALSE(handoff.covered);
        CHECK(handoff.report == report);
    }
}

TEST_CASE("A worker that confirms its report on the final step keeps it and completes",
          "[agent][orchestration][completion][budget]") {
    auto provider = std::make_shared<GivingUpWorker>(GivingUpWorker::OnCheck::ConfirmAtHandoff);
    const auto result = run_explore_task(provider);
    INFO(result);
    CHECK_THAT(result, ContainsSubstring(R"("status":"completed")"));
    CHECK_THAT(result, ContainsSubstring(R"("stop_reason":"step_limit")"));
    CHECK_THAT(result, ContainsSubstring("I could not finish: the listing was cut."));
    CHECK_THAT(result, !ContainsSubstring("REPORT_FINAL"));
    CHECK_THAT(result, !ContainsSubstring("COVERAGE"));
    CHECK(provider->requests().size() == 8);
}

TEST_CASE("A worker that confirms its report returns it unchanged",
          "[agent][orchestration][completion]") {
    auto provider = std::make_shared<GivingUpWorker>(GivingUpWorker::OnCheck::Confirm);
    const auto result = run_explore_task(provider);
    INFO(result);
    CHECK_THAT(result, ContainsSubstring(R"("status":"completed")"));
    CHECK_THAT(result, ContainsSubstring("I could not finish: the listing was cut."));
    CHECK_THAT(result, !ContainsSubstring("REPORT_FINAL"));
    // The parent reads the report once.
    CHECK_THAT(result, !ContainsSubstring(R"("output")"));

    const auto requests = provider->requests();
    REQUIRE(requests.size() == 3);
    CHECK_THAT(requests.front().messages.back().content, ContainsSubstring(std::string(completion::rules())));
    const auto check = std::ranges::find_if(requests.back().messages, is_check);
    REQUIRE(check != requests.back().messages.end());
    CHECK(check->synthetic);
}

TEST_CASE("A worker that continues after the check returns its updated report",
          "[agent][orchestration][completion]") {
    auto provider = std::make_shared<GivingUpWorker>(GivingUpWorker::OnCheck::Continue);
    const auto result = run_explore_task(provider);
    INFO(result);
    CHECK_THAT(result, ContainsSubstring(R"("status":"completed")"));
    CHECK_THAT(result, ContainsSubstring("Updated report: every file listed."));
    CHECK_THAT(result, !ContainsSubstring("I could not finish"));
    CHECK_THAT(result, ContainsSubstring(R"("steps":4)"));
    CHECK_THAT(result, ContainsSubstring(R"("tool_calls":2)"));
}

TEST_CASE("A completion check that fails leaves the report standing",
          "[agent][orchestration][completion]") {
    auto provider = std::make_shared<GivingUpWorker>(GivingUpWorker::OnCheck::Fail);
    const auto result = run_explore_task(provider);
    INFO(result);
    CHECK_THAT(result, ContainsSubstring(R"("status":"completed")"));
    CHECK_THAT(result, ContainsSubstring("I could not finish: the listing was cut."));
}

/// A worker that first claims it has no tools. Asked to check, it either
/// lists the directory and reports, or confirms that it needed no tool.
class ToollessClaimWorker final : public core::llm::LLMProvider {
public:
    enum class OnCheck { UseTools, Confirm };

    explicit ToollessClaimWorker(OnCheck on_check) : on_check_(on_check) {}

    void stream_response(const core::llm::ChatRequest& request,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        {
            std::lock_guard lock(mutex_);
            requests_.push_back(request);
        }
        const auto& messages = request.messages;
        if (std::ranges::find_if(messages, is_check) == messages.end()) {
            callback(text("I can't do this: I don't have access to the workspace tools here."));
            return;
        }
        if (on_check_ == OnCheck::Confirm) {
            callback(text("REPORT_FINAL"));
            return;
        }
        const bool listed = std::ranges::any_of(messages, [](const auto& m) { return m.role == "tool"; });
        callback(listed ? text("Listed every file.") : list_directory_call(1));
    }

    [[nodiscard]] std::vector<core::llm::ChatRequest> requests() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }

private:
    OnCheck on_check_;
    mutable std::mutex mutex_;
    std::vector<core::llm::ChatRequest> requests_;
};

TEST_CASE("A worker that claims it has no tools is told its tools and does the work",
          "[agent][orchestration][completion][regression]") {
    auto provider = std::make_shared<ToollessClaimWorker>(ToollessClaimWorker::OnCheck::UseTools);
    const auto result = run_explore_task(provider);
    INFO(result);
    CHECK_THAT(result, ContainsSubstring(R"("status":"completed")"));
    CHECK_THAT(result, ContainsSubstring("Listed every file."));
    CHECK_THAT(result, !ContainsSubstring("don't have access"));
    CHECK_THAT(result, ContainsSubstring(R"("tool_calls":1)"));
    CHECK_THAT(result, !ContainsSubstring(R"("note")"));

    const auto requests = provider->requests();
    REQUIRE(requests.size() == 3);
    const auto check = std::ranges::find_if(requests[1].messages, is_check);
    REQUIRE(check != requests[1].messages.end());
    CHECK_THAT(check->content, ContainsSubstring("without calling any tool"));
    CHECK_THAT(check->content, ContainsSubstring("list_directory"));
}

TEST_CASE("A worker that keeps a tool-less answer returns it with a note to its parent",
          "[agent][orchestration][completion][regression]") {
    auto provider = std::make_shared<ToollessClaimWorker>(ToollessClaimWorker::OnCheck::Confirm);
    const auto result = run_explore_task(provider);
    INFO(result);
    CHECK_THAT(result, ContainsSubstring("don't have access to the workspace tools"));
    CHECK(provider->requests().size() == 2);
    // The parent learns the claim is wrong instead of working around it.
    CHECK_THAT(result, ContainsSubstring(R"("note":"The worker called no tools, although it had these: )"));
    CHECK_THAT(result, ContainsSubstring("list_directory"));
    CHECK_THAT(result, ContainsSubstring("resume it with this task_id"));
}

TEST_CASE("A worker that times out still returns what it found",
          "[agent][orchestration][timeout]") {
    auto call = list_directory_call(1);
    call.content = "Found the parser in src/parse.cpp.";
    const auto result = run_until_timeout(std::make_shared<StallingWorker>(
        std::vector<core::llm::StreamChunk>{call}), false);
    CHECK_THAT(result.final_text, ContainsSubstring("Found the parser in src/parse.cpp."));
}

TEST_CASE("A worker that times out during its completion check returns its report",
          "[agent][orchestration][completion][timeout]") {
    auto call = list_directory_call(1);
    call.content = "Narration before the listing.";
    const auto result = run_until_timeout(std::make_shared<StallingWorker>(
        std::vector<core::llm::StreamChunk>{call, text("Report A: the parser is in src/parse.cpp.")}), true);
    CHECK_THAT(result.final_text, ContainsSubstring("Report A: the parser is in src/parse.cpp."));
    CHECK_THAT(result.final_text, !ContainsSubstring("Narration before the listing."));
}
