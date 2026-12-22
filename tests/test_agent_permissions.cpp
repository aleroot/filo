#include <catch2/catch_test_macros.hpp>
#include <future>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/agent/Agent.hpp"
#include "core/session/ExecutionJournal.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/llm/Models.hpp"
#include "core/tools/Tool.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/tools/ExecTool.hpp"
#include "core/tools/ReadTool.hpp"
#include "core/tools/ShellTool.hpp"
#include "core/tools/WriteFileTool.hpp"
#include "TestSessionContext.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

[[nodiscard]] std::vector<core::llm::Message> visible_history(
    const std::shared_ptr<core::agent::Agent>& agent) {
    auto history = agent->get_history();
    std::erase_if(history, [](const core::llm::Message& message) {
        return message.synthetic;
    });
    return history;
}

class ToolCallThenTextProvider final : public core::llm::LLMProvider {
public:
    void stream_response(
        const core::llm::ChatRequest&,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        const int call = ++calls_;
        if (call == 1) {
            core::llm::ToolCall first;
            first.index = 0;
            first.id = "tc-1";
            first.type = "function";
            first.function.name = "write_file";
            first.function.arguments = R"({"file_path":"tmp.txt","content":"x"})";

            core::llm::ToolCall second;
            second.index = 1;
            second.id = "tc-2";
            second.type = "function";
            second.function.name = "run_terminal_command";
            second.function.arguments = R"({"command":"echo should_not_run"})";

            core::llm::StreamChunk chunk;
            chunk.tools = {first, second};
            chunk.is_final = true;
            callback(chunk);
            return;
        }

        core::llm::StreamChunk final_chunk;
        final_chunk.content = "follow-up step";
        final_chunk.is_final = true;
        callback(final_chunk);
    }

    [[nodiscard]] int call_count() const noexcept {
        return calls_.load(std::memory_order_acquire);
    }

private:
    std::atomic<int> calls_{0};
};

class BlockedToolProvider final : public core::llm::LLMProvider {
public:
    void stream_response(
        const core::llm::ChatRequest&,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        const int call = ++calls_;
        if (call > 1) {
            core::llm::StreamChunk final_chunk;
            final_chunk.content = "blocked tool handled";
            final_chunk.is_final = true;
            callback(final_chunk);
            return;
        }

        core::llm::ToolCall tool_call;
        tool_call.index = 0;
        tool_call.id = "tc-blocked";
        tool_call.type = "function";
        tool_call.function.name = "run_terminal_command";
        tool_call.function.arguments = R"({"command":"echo should_not_run"})";

        core::llm::StreamChunk chunk;
        chunk.tools = {tool_call};
        chunk.is_final = true;
        callback(chunk);
    }

private:
    std::atomic<int> calls_{0};
};

class SingleToolCallProvider final : public core::llm::LLMProvider {
public:
    SingleToolCallProvider(std::string tool_name, std::string arguments)
        : tool_name_(std::move(tool_name))
        , arguments_(std::move(arguments)) {}

    void stream_response(
        const core::llm::ChatRequest&,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        core::llm::ToolCall tool_call;
        tool_call.index = 0;
        tool_call.id = "tc-single";
        tool_call.type = "function";
        tool_call.function.name = tool_name_;
        tool_call.function.arguments = arguments_;

        core::llm::StreamChunk chunk;
        chunk.tools = {tool_call};
        chunk.is_final = true;
        callback(chunk);
    }

private:
    std::string tool_name_;
    std::string arguments_;
};

class AnnotatedNoopTool final : public core::tools::Tool {
public:
    explicit AnnotatedNoopTool(std::string name) : name_(std::move(name)) {}

    core::tools::ToolDefinition get_definition() const override {
        return {
            .name = name_,
            .description = "No-op destructive test tool.",
            .parameters = {
                {"value", "string", "A test value.", false},
            },
            .annotations = {
                .destructive_hint = true,
                .open_world_hint = true,
            },
        };
    }

    std::string execute(
        const std::string&,
        const core::context::SessionContext&) override {
        return R"({"success":true})";
    }

private:
    std::string name_;
};

#ifdef FILO_ENABLE_JAVASCRIPT
/// Answers the first request with one `exec` call running @p source, the way
/// a code_mode_only model does, and every later request with text.
class ExecScriptProvider final : public core::llm::LLMProvider {
public:
    explicit ExecScriptProvider(std::string source) : source_(std::move(source)) {}

    void stream_response(
        const core::llm::ChatRequest&,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        core::llm::StreamChunk chunk;
        chunk.is_final = true;
        if (++calls_ == 1) {
            core::llm::ToolCall call;
            call.index = 0;
            call.id = "call-exec";
            call.type = "custom";
            call.function.name = "exec";
            call.function.arguments = core::tools::arguments_for_source(source_);
            chunk.tools = {call};
        } else {
            chunk.content = "script handled";
        }
        callback(chunk);
    }

private:
    std::string source_;
    std::atomic<int> calls_{0};
};

/// Runs one turn and returns the result the model read for its exec call.
[[nodiscard]] std::string run_exec_turn(const std::shared_ptr<core::agent::Agent>& agent) {
    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;
    agent->send_message("Run the script.", [](const std::string&) {},
        [](const std::string&, const std::string&) {},
        [&]() {
            std::lock_guard lock(done_mutex);
            done = true;
            done_cv.notify_one();
        });
    {
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(lock, std::chrono::seconds(10), [&] { return done; }));
    }
    for (const auto& message : visible_history(agent)) {
        if (message.role == "tool" && message.tool_call_id == "call-exec") return message.content;
    }
    FAIL("the exec call has no result");
    return {};
}
#endif // FILO_ENABLE_JAVASCRIPT

class ThrowingProvider final : public core::llm::LLMProvider {
public:
    void stream_response(
        const core::llm::ChatRequest&,
        std::function<void(const core::llm::StreamChunk&)>) override {
        throw std::runtime_error(
            "Claude token refresh failed (400): {\"error\":\"invalid_scope\"}");
    }
};

} // namespace

TEST_CASE("A turn stopped while its calls are judged answers every call",
          "[agent][permission]") {
    auto provider = std::make_shared<ToolCallThenTextProvider>();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        core::tools::ToolManager::get_instance(),
        test_support::make_workspace_session_context());
    // The user presses Esc while the first call's prompt is open.
    agent->set_permission_fn([&](std::string_view, std::string_view) {
        agent->request_stop();
        return true;
    });

    // Shared: a turn that outlives a failed wait still has a promise to set.
    const auto done = std::make_shared<std::promise<void>>();
    auto finished = done->get_future();
    agent->send_message(
        "Trigger two tool calls.",
        [](const std::string&) {},
        [](const std::string&, const std::string&) {},
        [done]() { done->set_value(); });
    REQUIRE(finished.wait_for(std::chrono::seconds(3)) == std::future_status::ready);

    CHECK(provider->call_count() == 1);
    const auto history = visible_history(agent);
    REQUIRE(history.size() == 4);
    CHECK(history[1].tool_calls.size() == 2);
    for (std::size_t i = 2; i < 4; ++i) {
        CHECK(history[i].role == "tool");
        CHECK(history[i].tool_call_id == history[1].tool_calls[i - 2].id);
        CHECK_THAT(history[i].content, Catch::Matchers::ContainsSubstring("stopped the turn"));
    }
}

TEST_CASE("Agent stops current loop after user denies a tool call", "[agent][permission]") {
    auto provider = std::make_shared<ToolCallThenTextProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    std::atomic<int> permission_checks{0};
    agent->set_permission_fn([&](std::string_view, std::string_view) {
        ++permission_checks;
        return false; // deny the first sensitive call
    });

    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;

    agent->send_message(
        "Trigger two tool calls.",
        [](const std::string&) {},
        [](const std::string&, const std::string&) {},
        [&]() {
            {
                std::lock_guard lock(done_mutex);
                done = true;
            }
            done_cv.notify_one();
        });

    {
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(lock, std::chrono::seconds(3), [&]() { return done; }));
    }

    REQUIRE(provider->call_count() == 1);
    REQUIRE(permission_checks.load(std::memory_order_acquire) == 1);

    const auto history = visible_history(agent);
    REQUIRE(history.size() == 4);
    REQUIRE(history[0].role == "user");
    REQUIRE(history[1].role == "assistant");
    REQUIRE(history[2].role == "tool");
    REQUIRE(history[3].role == "tool");
    REQUIRE_THAT(history[2].content, Catch::Matchers::ContainsSubstring("denied by user"));
    REQUIRE_THAT(history[3].content, Catch::Matchers::ContainsSubstring("skipped after a previous denial"));
}

TEST_CASE("Agent auto-approves local read and gates HTTP read",
          "[agent][permission][read]") {
    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(std::make_shared<core::tools::ReadTool>());
    auto make_agent = [&](std::string tool_name, std::string arguments) {
        auto provider = std::make_shared<SingleToolCallProvider>(
            std::move(tool_name), std::move(arguments));
        auto agent = std::make_shared<core::agent::Agent>(
            provider,
            tool_manager,
            test_support::make_workspace_session_context());
        return std::pair{std::move(provider), std::move(agent)};
    };

    {
        auto [provider, agent] = make_agent("read", R"({"path":"README.md"})");
        std::atomic<int> permission_checks{0};
        agent->set_permission_fn([&](std::string_view, std::string_view) {
            ++permission_checks;
            return true;
        });
        std::mutex done_mutex;
        std::condition_variable done_cv;
        bool done = false;
        agent->send_message("Read the file.", [](const std::string&) {},
            [](const std::string&, const std::string&) {},
            [&]() {
                std::lock_guard lock(done_mutex);
                done = true;
                done_cv.notify_one();
            });
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(lock, std::chrono::seconds(3), [&] { return done; }));
        CHECK(permission_checks.load() == 0);
    }

    {
        auto [provider, agent] = make_agent(
            "read", R"({"path":"https://example.com/source.txt"})");
        std::atomic<int> permission_checks{0};
        agent->set_permission_fn([&](std::string_view name, std::string_view) {
            REQUIRE(name == "read");
            ++permission_checks;
            return false;
        });
        std::mutex done_mutex;
        std::condition_variable done_cv;
        bool done = false;
        agent->send_message("Fetch the URL.", [](const std::string&) {},
            [](const std::string&, const std::string&) {},
            [&]() {
                std::lock_guard lock(done_mutex);
                done = true;
                done_cv.notify_one();
            });
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(lock, std::chrono::seconds(3), [&] { return done; }));
        CHECK(permission_checks.load() == 1);
        const auto history = visible_history(agent);
        REQUIRE(history.size() >= 3);
        REQUIRE_THAT(history[2].content, Catch::Matchers::ContainsSubstring("denied by user"));
    }
}

TEST_CASE("Agent still gates destructive tools in EXECUTE mode",
          "[agent][permission]") {
    const std::string tool_name = "permission_test_execute_destructive_tool";
    core::tools::ToolManager tool_manager;
    tool_manager.register_tool(std::make_shared<AnnotatedNoopTool>(tool_name));

    auto provider = std::make_shared<SingleToolCallProvider>(
        tool_name,
        R"({"value":"test"})");
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());
    agent->set_mode("EXECUTE");

    std::atomic<int> permission_checks{0};
    agent->set_permission_fn([&](std::string_view name, std::string_view) {
        REQUIRE(name == tool_name);
        ++permission_checks;
        return false;
    });

    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;

    agent->send_message(
        "Run the test tool.",
        [](const std::string&) {},
        [](const std::string&, const std::string&) {},
        [&]() {
            {
                std::lock_guard lock(done_mutex);
                done = true;
            }
            done_cv.notify_one();
        });

    {
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(lock, std::chrono::seconds(3), [&]() { return done; }));
    }

    REQUIRE(permission_checks.load(std::memory_order_acquire) == 1);
    const auto history = visible_history(agent);
    REQUIRE(history.size() == 3);
    REQUIRE(history[2].role == "tool");
    REQUIRE_THAT(history[2].content, Catch::Matchers::ContainsSubstring("denied by user"));
}

TEST_CASE("Agent distinguishes turn tool allow-list blocks from user denials",
          "[agent][permission][constraints]") {
    auto provider = std::make_shared<BlockedToolProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;

    agent->send_message(
        "Trigger a blocked tool call.",
        [](const std::string&) {},
        [](const std::string&, const std::string&) {},
        [&]() {
            {
                std::lock_guard lock(done_mutex);
                done = true;
            }
            done_cv.notify_one();
        },
        core::agent::Agent::TurnCallbacks{
            .allowed_tools = {"read"},
        });

    {
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(lock, std::chrono::seconds(3), [&]() { return done; }));
    }

    const auto history = visible_history(agent);
    REQUIRE(history.size() == 4);
    REQUIRE(history[2].role == "tool");
    REQUIRE(history[3].role == "assistant");
    REQUIRE_THAT(
        history[2].content,
        Catch::Matchers::ContainsSubstring("blocked by the turn tool allow-list"));
}

TEST_CASE("Agent turns provider startup exceptions into terminal assistant errors",
          "[agent][error]") {
    auto provider = std::make_shared<ThrowingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;
    std::string streamed_text;

    REQUIRE_NOTHROW(agent->send_message(
        "Hello",
        [&](const std::string& chunk) { streamed_text += chunk; },
        [](const std::string&, const std::string&) {},
        [&]() {
            {
                std::lock_guard lock(done_mutex);
                done = true;
            }
            done_cv.notify_one();
        }));

    {
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(lock, std::chrono::seconds(3), [&]() { return done; }));
    }

    REQUIRE_THAT(streamed_text, Catch::Matchers::ContainsSubstring("Provider startup error"));
    REQUIRE_THAT(streamed_text, Catch::Matchers::ContainsSubstring("invalid_scope"));

    const auto history = visible_history(agent);
    REQUIRE(history.size() == 2);
    REQUIRE(history[0].role == "user");
    REQUIRE(history[1].role == "assistant");
    REQUIRE_THAT(history[1].content, Catch::Matchers::ContainsSubstring("invalid_scope"));
}

#ifdef FILO_ENABLE_JAVASCRIPT

TEST_CASE("An exec script's nested calls pass the permission gate one by one",
          "[agent][permission][exec]") {
    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(std::make_shared<core::tools::ReadTool>());
    tool_manager.register_tool(std::make_shared<core::tools::WriteFileTool>());
    const std::string probe = "filo-exec-permission-probe.txt";
    auto provider = std::make_shared<ExecScriptProvider>(R"(
const results = await Promise.allSettled([
  tools.read({path: "README.md"}),
  tools.write_file({file_path: ")" + probe + R"(", content: "x"}),
]);
text(results.map(r => r.status === "fulfilled" ? "ran" : r.reason.message).join("|"));
)");
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager, test_support::make_workspace_session_context());
    std::vector<std::string> prompted;
    std::mutex prompted_mutex;
    agent->set_permission_fn([&](std::string_view name, std::string_view) {
        std::lock_guard lock(prompted_mutex);
        prompted.emplace_back(name);
        return false;
    });

    const std::string result = run_exec_turn(agent);
    CHECK_THAT(result, Catch::Matchers::StartsWith("Script completed\n"));
    // The local read needs no approval; the write asks, is denied, and rejects
    // inside the script instead of ending it.
    CHECK_THAT(result, Catch::Matchers::EndsWith("ran|denied by the user"));
    CHECK(prompted == std::vector<std::string>{"write_file"});
    CHECK_FALSE(std::filesystem::exists(
        core::workspace::Workspace::get_instance().get_primary() / probe));
}

TEST_CASE("A script's exec_command runs as run_terminal_command and answers in Codex's shape",
          "[agent][permission][exec]") {
    // A workspace of its own: under ctest each test is a fresh process whose
    // workspace is unset, and canonical("") throws with libstdc++.
    auto& workspace = core::workspace::Workspace::get_instance();
    struct RestoreWorkspace {
        std::filesystem::path primary;
        std::vector<std::filesystem::path> additional;
        bool enforced;
        ~RestoreWorkspace() {
            core::workspace::Workspace::get_instance().initialize(primary, additional, enforced);
        }
    } const restore{workspace.get_primary(), workspace.get_additional(), workspace.is_enforced()};
    std::string pattern = (std::filesystem::temp_directory_path() / "filo-exec-cwd-XXXXXX").string();
    REQUIRE(::mkdtemp(pattern.data()) != nullptr);
    const auto cwd = std::filesystem::canonical(pattern);
    struct RemoveDirectory {
        std::filesystem::path path;
        ~RemoveDirectory() { std::error_code ec; std::filesystem::remove_all(path, ec); }
    } const cleanup{cwd};
    workspace.initialize(cwd, {}, true);

    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(std::make_shared<core::tools::ShellTool>());
    auto provider = std::make_shared<ExecScriptProvider>(R"(
const r = await tools.exec_command({cmd: "printf 'hi'; pwd"});
text(typeof tools.run_terminal_command + "|" + r.exit_code + "|" + r.output.trim().split("\n").join(",") + "|" + typeof r.wall_time_seconds);
)");
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager, test_support::make_workspace_session_context());
    std::vector<std::string> prompted;
    std::mutex prompted_mutex;
    agent->set_permission_fn([&](std::string_view name, std::string_view) {
        std::lock_guard lock(prompted_mutex);
        prompted.emplace_back(name);
        return true;
    });

    const std::string result = run_exec_turn(agent);
    CHECK_THAT(result, Catch::Matchers::StartsWith("Script completed\n"));
    // Without workdir the command runs in the turn cwd, as Codex runs it.
    CHECK_THAT(result, Catch::Matchers::EndsWith(
        "Output:\nundefined|0|hi" + cwd.string() + "|number"));
    for (const auto& name : prompted) CHECK(name == "run_terminal_command");
}

TEST_CASE("A script continues a running command with write_stdin without a second prompt",
          "[agent][permission][exec]") {
    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(std::make_shared<core::tools::ShellTool>());
    auto provider = std::make_shared<ExecScriptProvider>(R"(
const started = await tools.exec_command({cmd: "read line; echo got:$line", yield_time_ms: 250});
const done = await tools.write_stdin({session_id: started.session_id, chars: "ping\n", yield_time_ms: 5000});
text([typeof started.session_id, started.exit_code, done.exit_code, done.output.trim(), done.session_id].join("|"));
)");
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager, test_support::make_workspace_session_context());
    std::atomic<int> prompts{0};
    agent->set_permission_fn([&](std::string_view, std::string_view) {
        ++prompts;
        return true;
    });

    const std::string result = run_exec_turn(agent);
    CHECK_THAT(result, Catch::Matchers::EndsWith("Output:\nnumber||0|got:ping|"));
    CHECK(prompts.load() <= 1);
}

TEST_CASE("A script's nested calls are journaled under the exec call",
          "[agent][exec][journal]") {
    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(std::make_shared<core::tools::ReadTool>());
    auto provider = std::make_shared<ExecScriptProvider>(R"(
await tools.read({path: "README.md"});
text("read");
)");
    const auto root = std::filesystem::temp_directory_path() / "filo-exec-journal-test";
    std::filesystem::remove_all(root);
    auto journal = std::make_shared<core::session::ExecutionJournal>(root);
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager,
        test_support::make_workspace_session_context(
            core::context::SessionTransport::cli, "exec-journal"));
    agent->set_execution_journal(journal);

    CHECK_THAT(run_exec_turn(agent), Catch::Matchers::EndsWith("Output:\nread"));
    std::vector<std::string> nested;
    for (const auto& line : journal->records("exec-journal")) {
        if (line.find(R"("parent_tool_call_id":"call-exec")") != std::string::npos) {
            nested.push_back(line);
        }
    }
    REQUIRE(nested.size() == 2);
    CHECK_THAT(nested[0], Catch::Matchers::ContainsSubstring(R"("event":"tool_start")"));
    CHECK_THAT(nested[0], Catch::Matchers::ContainsSubstring(R"("name":"read")"));
    CHECK_THAT(nested[1], Catch::Matchers::ContainsSubstring(R"("event":"tool_result")"));
    std::filesystem::remove_all(root);
}

TEST_CASE("An exec script cannot reach a tool the step did not offer",
          "[agent][permission][exec]") {
    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(std::make_shared<core::tools::WriteFileTool>());
    auto provider = std::make_shared<ExecScriptProvider>(R"(
text(typeof tools.write_file);
)");
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager, test_support::make_workspace_session_context());
    // RESEARCH strips write tools from the request, so the script never sees one.
    agent->set_mode("RESEARCH");
    std::atomic<int> permission_checks{0};
    agent->set_permission_fn([&](std::string_view, std::string_view) {
        ++permission_checks;
        return true;
    });

    const std::string result = run_exec_turn(agent);
    CHECK_THAT(result, Catch::Matchers::StartsWith("Script completed\n"));
    CHECK_THAT(result, Catch::Matchers::EndsWith("Output:\nundefined"));
    CHECK(permission_checks.load() == 0);
}

#endif // FILO_ENABLE_JAVASCRIPT

#ifdef FILO_ENABLE_JAVASCRIPT
TEST_CASE("An exec script finds a withheld tool with tool_search and calls it",
          "[agent][exec][tool-search]") {
    core::tools::ToolManager tools;
    tools.register_tool(std::make_shared<AnnotatedNoopTool>("drive_upload"),
                        core::tools::ToolRegistration{.loading = core::tools::ToolLoading::on_demand});
    auto provider = std::make_shared<ExecScriptProvider>(R"(
const found = await tools.tool_search({query: "destructive test tool"});
const name = found.tools[0].name;
const result = await tools[name]({value: "x"});
text([name, ALL_TOOLS.some((tool) => tool.name === name), JSON.stringify(result)].join("|"));
)");
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tools, test_support::make_workspace_session_context());
    agent->set_permission_fn([](std::string_view, std::string_view) { return true; });

    CHECK_THAT(run_exec_turn(agent),
               Catch::Matchers::EndsWith(R"(Output:
drive_upload|true|{"success":true})"));
}
#endif // FILO_ENABLE_JAVASCRIPT
