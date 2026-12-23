#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/config/ConfigManager.hpp"
#include "core/context/SessionContext.hpp"
#include "core/tools/ShellTool.hpp"
#include "core/utils/JsonUtils.hpp"
#include "TestSessionContext.hpp"

#include <simdjson.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <format>
#include <future>
#include <string>
#include <string_view>
#include <thread>
#include <signal.h>
#include <unistd.h>

using namespace core::tools;

namespace {

[[nodiscard]] core::context::SessionContext make_tool_test_context(std::string session_id = {}) {
    core::config::ConfigManager::get_instance().load(std::filesystem::current_path());
    return test_support::make_workspace_session_context(
        core::context::SessionTransport::cli,
        std::move(session_id));
}

} // namespace

#define execute(...) execute(__VA_ARGS__, make_tool_test_context())

TEST_CASE("ShellTool executes a simple command", "[integration][tools][shell]") {
    ShellTool tool;
    auto res = tool.execute(R"({"command":"echo hello"})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("hello"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool captures non-zero exit code", "[integration][tools][shell]") {
    ShellTool tool;
    auto res = tool.execute(R"({"command":"exit 42"})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":42"));
}

TEST_CASE("ShellTool rejects nonexistent working_dir", "[integration][tools][shell]") {
    ShellTool tool;
    auto res = tool.execute(R"({"command":"echo hi","working_dir":"/nonexistent_filo_test_dir_xyz"})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
}

TEST_CASE("ShellTool returns error for missing command field", "[integration][tools][shell]") {
    ShellTool tool;
    auto res = tool.execute(R"({})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
}

TEST_CASE("ShellTool session persists working directory across calls",
          "[integration][tools][shell]") {
    ShellTool tool;

    auto res1 = tool.execute(R"({"command":"cd /tmp"})");
    REQUIRE_THAT(res1, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));

    auto res2 = tool.execute(R"({"command":"pwd"})");
    REQUIRE_THAT(res2, Catch::Matchers::ContainsSubstring("/tmp"));
    REQUIRE_THAT(res2, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool session persists exported environment variable",
          "[integration][tools][shell]") {
    ShellTool tool;

    auto res1 = tool.execute(R"({"command":"export FILO_TEST_VAR=hello_world_42"})");
    REQUIRE_THAT(res1, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));

    auto res2 = tool.execute(R"({"command":"echo $FILO_TEST_VAR"})");
    REQUIRE_THAT(res2, Catch::Matchers::ContainsSubstring("hello_world_42"));
}

TEST_CASE("ShellTool isolates persistent state across MCP session contexts",
          "[integration][tools][shell]") {
    ShellTool tool;
    const auto session_a = make_tool_test_context("session-a");
    const auto session_b = make_tool_test_context("session-b");

#undef execute
    {
        auto res = tool.execute(R"({"command":"cd /tmp"})", session_a);
        REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    }
    {
        auto res = tool.execute(R"({"command":"cd /var"})", session_b);
        REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    }
    {
        auto res = tool.execute(R"({"command":"pwd"})", session_a);
        REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("/tmp"));
    }
    {
        auto res = tool.execute(R"({"command":"pwd"})", session_b);
        REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("/var"));
    }
#define execute(...) execute(__VA_ARGS__, make_tool_test_context())
}

TEST_CASE("ShellTool clear_mcp_session resets that session shell state",
          "[integration][tools][shell]") {
    ShellTool tool;
    constexpr std::string_view kSession = "session-clear";
    constexpr std::string_view kToken = "filo_session_token_42";
    const auto session = make_tool_test_context(std::string(kSession));

#undef execute
    {
        auto set_res = tool.execute(
            R"({"command":"export FILO_SESSION_CLEAR_VAR=filo_session_token_42"})",
            session);
        REQUIRE_THAT(set_res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));

        auto echo_res = tool.execute(R"({"command":"echo $FILO_SESSION_CLEAR_VAR"})", session);
        REQUIRE_THAT(echo_res, Catch::Matchers::ContainsSubstring(std::string(kToken)));
    }

    tool.sessions().clear(kSession);

    {
        auto echo_res = tool.execute(R"({"command":"echo $FILO_SESSION_CLEAR_VAR"})", session);
        REQUIRE_THAT(echo_res, !Catch::Matchers::ContainsSubstring(std::string(kToken)));
    }
#define execute(...) execute(__VA_ARGS__, make_tool_test_context())
}

TEST_CASE("ShellTool reap_idle_mcp_sessions retires only idle shells of listed sessions",
          "[integration][tools][shell]") {
    ShellTool tool;
    const std::string idle_id = "session-reap-idle";
    const std::string busy_id = "session-reap-busy";
    const std::string unlisted_id = "session-reap-unlisted";
    const auto idle = make_tool_test_context(idle_id);
    const auto busy = make_tool_test_context(busy_id);
    const auto unlisted = make_tool_test_context(unlisted_id);

#undef execute
    REQUIRE_THAT(tool.execute(R"({"command":"export FILO_REAP_VAR=idle_token"})", idle),
                 Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    REQUIRE_THAT(tool.execute(R"({"command":"export FILO_REAP_VAR=unlisted_token"})", unlisted),
                 Catch::Matchers::ContainsSubstring("\"exit_code\":0"));

    // A shell that has not been idle long enough survives and reports when it
    // will become reapable.
    const std::array<std::string, 1> idle_only{idle_id};
    const auto deadline = tool.sessions().reap_idle(idle_only, std::chrono::hours{1});
    REQUIRE(deadline.has_value());
    CHECK(*deadline > std::chrono::steady_clock::now());
    CHECK_THAT(tool.execute(R"({"command":"echo $FILO_REAP_VAR"})", idle),
               Catch::Matchers::ContainsSubstring("idle_token"));

    // A shell that is running a command is never reaped, however old.
    auto running = std::async(std::launch::async, [&] {
        return tool.execute(R"({"command":"sleep 1; echo busy_done"})", busy);
    });
    const std::array<std::string, 1> busy_only{busy_id};
    for (int i = 0; i < 100; ++i) {
        const auto active = tool.sessions().active_commands();
        if (std::ranges::any_of(active, [&](const auto& command) {
                return command.session_id == busy_id;
            })) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds{10});
    }
    CHECK(tool.sessions().reap_idle(busy_only, std::chrono::seconds{0}).has_value());
    CHECK_THAT(running.get(), Catch::Matchers::ContainsSubstring("busy_done"));

    // An idle shell is reaped; the next command starts a fresh one.
    const std::array<std::string, 2> both{idle_id, busy_id};
    CHECK_FALSE(tool.sessions().reap_idle(both, std::chrono::seconds{0}).has_value());
    const auto after = tool.execute(R"({"command":"echo \"[$FILO_REAP_VAR]\""})", idle);
    CHECK_THAT(after, Catch::Matchers::ContainsSubstring("[]"));
    CHECK_THAT(after, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));

    // Sessions that were not listed are left alone.
    CHECK_THAT(tool.execute(R"({"command":"echo $FILO_REAP_VAR"})", unlisted),
               Catch::Matchers::ContainsSubstring("unlisted_token"));

    tool.sessions().clear(idle_id);
    tool.sessions().clear(busy_id);
    tool.sessions().clear(unlisted_id);
#define execute(...) execute(__VA_ARGS__, make_tool_test_context())
}

TEST_CASE("ShellTool handles MCP session LRU eviction without crashing",
          "[integration][tools][shell]") {
    ShellTool tool;

#undef execute
    for (int i = 0; i < 70; ++i) {
        const auto session = make_tool_test_context("session-evict-" + std::to_string(i));
        auto res = tool.execute(R"({"command":"echo alive"})", session);
        REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
        REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("alive"));
    }
#define execute(...) execute(__VA_ARGS__, make_tool_test_context())
}

TEST_CASE("ShellTool working_dir runs in subshell and does not affect session cwd",
          "[integration][tools][shell]") {
    ShellTool tool;

    [[maybe_unused]] const auto initial_cd = tool.execute(R"({"command":"cd /tmp"})");

    auto res1 = tool.execute(R"({"command":"pwd","working_dir":"/var"})");
    REQUIRE_THAT(res1, Catch::Matchers::ContainsSubstring("/var"));

    auto res2 = tool.execute(R"({"command":"pwd"})");
    REQUIRE_THAT(res2, Catch::Matchers::ContainsSubstring("/tmp"));
}

TEST_CASE("ShellTool completes a long-running command within timeout",
          "[integration][tools][shell]") {
    ShellTool tool;
    auto res = tool.execute(R"({"command":"sleep 2","timeout_seconds":10})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("TIMEOUT"));
}

TEST_CASE("ShellTool returns timeout message when command exceeds limit",
          "[integration][tools][shell]") {
    ShellTool tool;
    auto res = tool.execute(R"({"command":"sleep 60","timeout_seconds":1})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("TIMEOUT"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":-1"));
}

TEST_CASE("ShellTool session recovers cleanly after a timeout",
          "[integration][tools][shell]") {
    ShellTool tool;
    [[maybe_unused]] const auto timeout_res =
        tool.execute(R"({"command":"sleep 60","timeout_seconds":1})");
    auto res = tool.execute(R"({"command":"echo recovered"})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("recovered"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool timeout keeps the shell session and the servers earlier commands started",
          "[integration][tools][shell]") {
    ShellTool tool;
    // A long-lived background process, as a dev server would be.
    const auto started = tool.execute(
        R"({"command":"sleep 120 > /dev/null 2>&1 & echo \"bg=$!\"; export FILO_KEPT=yes; cd /tmp"})");
    REQUIRE_THAT(started, Catch::Matchers::ContainsSubstring("bg="));
    const auto pid_at = started.find("bg=") + 3;
    const int background = std::stoi(started.substr(pid_at));
    REQUIRE(background > 0);

    const auto timed_out = std::chrono::steady_clock::now();
    const auto res = tool.execute(R"({"command":"sleep 60","timeout_seconds":1})");
    CHECK(std::chrono::steady_clock::now() - timed_out < std::chrono::seconds{4});
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("TIMEOUT after 1s"));
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("shell session was kept"));
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":-1"));

    CHECK(::kill(background, 0) == 0);
    const auto state = tool.execute(R"({"command":"echo \"kept=$FILO_KEPT\"; pwd -P"})");
    CHECK_THAT(state, Catch::Matchers::ContainsSubstring("kept=yes"));
    CHECK_THAT(state, Catch::Matchers::ContainsSubstring("/tmp"));
    std::ignore = tool.execute(std::format(R"({{"command":"kill {}"}})", background));
}

TEST_CASE("ShellTool timeout stops each process a looping command keeps starting",
          "[integration][tools][shell]") {
    ShellTool tool;
    const auto res = tool.execute(
        R"({"command":"for i in 1 2 3 4 5 6 7 8 9 10; do sleep 30; done; echo loop_finished","timeout_seconds":1})");
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("shell session was kept"));
    CHECK_THAT(res, !Catch::Matchers::ContainsSubstring("loop_finished"));
    const auto next = tool.execute(R"({"command":"echo after_loop"})");
    CHECK(next == R"({"output":"after_loop\n","exit_code":0})");
}

TEST_CASE("ShellTool timeout never lets a command that ignores the stop signal go on",
          "[integration][tools][shell]") {
    ShellTool tool;
    const auto marker = std::filesystem::temp_directory_path()
        / std::format("filo_usr1_marker_{}", ::getpid());
    std::filesystem::remove(marker);
    // Named, or hidden from a reading of the command text: the kernel's
    // view of the shell's signal handlers still shows it.
    const std::string ignore = GENERATE(std::string("trap '' USR1"), std::string("t=tr; ${t}ap '' $(kill -l USR1)"));
    INFO(ignore);
    const auto res = tool.execute(std::format(
        R"({{"command":"{}; sleep 30; touch {}","timeout_seconds":1}})", ignore, marker.string()));
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("the shell was restarted"));
    ::sleep(1);
    CHECK_FALSE(std::filesystem::exists(marker));
    const auto next = tool.execute(R"({"command":"echo after_tamper"})");
    CHECK(next == R"({"output":"after_tamper\n","exit_code":0})");
}

TEST_CASE("ShellTool restarts a shell that does not return from a timed-out command",
          "[integration][tools][shell]") {
    ShellTool tool;
    std::ignore = tool.execute(R"({"command":"export FILO_LOST=yes"})");
    // A loop of builtins runs in bash itself: there is no process to kill.
    const auto started = std::chrono::steady_clock::now();
    const auto res = tool.execute(R"({"command":"while :; do :; done","timeout_seconds":1})");
    CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds{8});
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("the shell was restarted"));
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":-1"));
    const auto next = tool.execute(R"({"command":"echo \"lost=$FILO_LOST\""})");
    CHECK(next == R"({"output":"lost=\n","exit_code":0})");
}

TEST_CASE("ShellTool interrupt_mcp_session cancels a running command",
          "[integration][tools][shell]") {
    ShellTool tool;
    constexpr std::string_view kSession = "session-interrupt";
    const auto session = make_tool_test_context(std::string(kSession));

#undef execute
    auto future = std::async(std::launch::async, [&]() {
        return tool.execute(R"({"command":"sleep 60","timeout_seconds":30})", session);
    });

    bool observed_active = false;
    for (int i = 0; i < 100; ++i) {
        const auto active = tool.sessions().active_commands();
        observed_active = std::ranges::any_of(active, [kSession](const core::tools::shell::ShellSessions::ActiveCommand& command) {
            return command.session_id == kSession && command.command == "sleep 60";
        });
        if (observed_active) break;
        std::this_thread::sleep_for(std::chrono::milliseconds{20});
    }
    REQUIRE(observed_active);
    REQUIRE(tool.sessions().interrupt(kSession));

    const auto res = future.get();
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("INTERRUPTED"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":-1"));

    auto next = tool.execute(R"({"command":"echo recovered_after_interrupt"})", session);
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("recovered_after_interrupt"));
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    tool.sessions().clear(kSession);
#define execute(...) execute(__VA_ARGS__, make_tool_test_context())
}

TEST_CASE("ShellTool preserves partial-line stdout and stderr",
          "[integration][tools][shell]") {
    ShellTool tool;

    auto res = tool.execute(
        R"({"command":"printf partial_stdout; printf partial_stderr >&2"})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("partial_stdout"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("partial_stderr"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool repairs malformed UTF-8 emitted by binary commands",
          "[integration][tools][shell]") {
    ShellTool tool;

    const auto res = tool.execute(
        R"({"command":"printf '\\355\\240\\200\\377'"})");

    simdjson::dom::parser parser;
    simdjson::dom::element document;
    REQUIRE(parser.parse(res).get(document) == simdjson::SUCCESS);
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring(R"(\ufffd)"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool returns when execed command exits but child keeps stdout open",
          "[integration][tools][shell]") {
    ShellTool tool;

    const auto started = std::chrono::steady_clock::now();
    auto res = tool.execute(
        R"({"command":"exec sh -c '(sleep 5) & exit 23'","timeout_seconds":2})");
    const auto elapsed = std::chrono::steady_clock::now() - started;

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":23"));
    REQUIRE(elapsed < std::chrono::milliseconds{1500});

    auto next = tool.execute(R"({"command":"echo recovered_after_exec"})");
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("recovered_after_exec"));
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool captures output and exit code when command replaces shell",
          "[integration][tools][shell]") {
    ShellTool tool;

    auto res = tool.execute(
        R"({"command":"exec sh -c 'printf exec_stdout; printf exec_stderr >&2; exit 17'","timeout_seconds":2})");

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("exec_stdout"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("exec_stderr"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":17"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("TIMEOUT"));

    auto next = tool.execute(R"({"command":"echo recovered_after_exec_output"})");
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("recovered_after_exec_output"));
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool reports signal exit for command that replaces shell",
          "[integration][tools][shell]") {
    ShellTool tool;

    auto res = tool.execute(
        R"({"command":"exec sh -c 'kill -TERM $$'","timeout_seconds":2})");

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":143"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("TIMEOUT"));

    auto next = tool.execute(R"({"command":"echo recovered_after_signal"})");
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("recovered_after_signal"));
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool resets after exit with child holding stdout open",
          "[integration][tools][shell]") {
    ShellTool tool;

    auto res = tool.execute(
        R"({"command":"(sleep 5) & exit 7","timeout_seconds":2})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":7"));

    auto next = tool.execute(R"({"command":"echo recovered_after_exit"})");
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("recovered_after_exit"));
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool kills child processes spawned by timed-out command",
          "[integration][tools][shell]") {
    ShellTool tool;
    const std::string marker = "/tmp/filo_shell_test_marker_" + std::to_string(::getpid());
    std::filesystem::remove(marker);

    const std::string cmd =
        "(sleep 2 && touch " + marker + ") & sleep 60";
    [[maybe_unused]] const auto timeout_res =
        tool.execute("{\"command\":\"" + cmd + "\",\"timeout_seconds\":1}");

    ::sleep(3);

    REQUIRE_FALSE(std::filesystem::exists(marker));
    std::filesystem::remove(marker);
}

TEST_CASE("Shell shutdown kills remaining children even after the parent exits",
          "[integration][tools][shell][recovery]") {
    const auto marker = std::format("/tmp/filo_shell_shutdown_{}", ::getpid());
    const auto ready = marker + ".ready";
    std::filesystem::remove(marker);
    std::filesystem::remove(ready);
    {
        ShellTool tool;
        const auto command = std::format(
            "(trap '' TERM; touch {}; sleep 0.5; touch {}) >/dev/null 2>&1 & "
            "while [ ! -f {} ]; do sleep 0.01; done", ready, marker, ready);
        const auto result = tool.execute("{\"command\":\"" + command + "\"}");
        REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
        REQUIRE(std::filesystem::exists(ready));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(650));
    CHECK_FALSE(std::filesystem::exists(marker));
    std::filesystem::remove(marker);
    std::filesystem::remove(ready);
}

TEST_CASE("ShellTool working_dir subshell preserves exit status and session cwd",
          "[integration][tools][shell]") {
    ShellTool tool;

    [[maybe_unused]] const auto initial_cd = tool.execute(R"({"command":"cd /tmp"})");

    auto res = tool.execute(
        R"({"command":"pwd; exit 12","working_dir":"/var"})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("/var"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":12"));

    auto next = tool.execute(R"({"command":"pwd"})");
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("/tmp"));
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool timed-out command does not leak child output into next command",
          "[integration][tools][shell]") {
    ShellTool tool;

    [[maybe_unused]] const auto timeout_res = tool.execute(
        R"({"command":"(sleep 2; echo leaked_$((40 + 2))) & sleep 60","timeout_seconds":1})");

    ::sleep(3);

    auto res = tool.execute(R"({"command":"echo clean_after_timeout"})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("clean_after_timeout"));
    // Computed by the child: bash's own notice that the job was killed quotes
    // the command, and may come this late.
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("leaked_42"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool recovers after output truncation drains to sentinel",
          "[integration][tools][shell]") {
    ShellTool tool;

    auto res = tool.execute(
        R"({"command":"awk 'BEGIN{for (i=0;i<4300000;i++) printf \"x\"}'","timeout_seconds":10})");
    REQUIRE(res.find("OUTPUT TRUNCATED AT 4MB") != std::string::npos);
    REQUIRE(res.find("\"exit_code\":0") != std::string::npos);

    auto next = tool.execute(R"({"command":"echo recovered_after_truncation"})");
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("recovered_after_truncation"));
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool keeps the end and the exit status of output past the cap",
          "[integration][tools][shell]") {
    ShellTool tool;
    // 7 MB of output, then the line that explains the failure.
    const auto res = tool.execute(
        R"({"command":"seq 1 700000 | sed 's/^/build line /'; echo 'error: FINAL_ERROR at foo.cpp:42'; exit 3","timeout_seconds":60})");
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("build line 1\\n"));
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("OUTPUT TRUNCATED AT 4MB: "));
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("build line 700000\\nerror: FINAL_ERROR at foo.cpp:42\\n"));
    CHECK_THAT(res, Catch::Matchers::EndsWith(R"(","exit_code":3})"));
    // The kept output stays within the cap.
    simdjson::dom::parser parser;
    std::string_view output;
    REQUIRE(parser.parse(res)["output"].get(output) == simdjson::SUCCESS);
    CHECK(output.size() < 4 * 1024 * 1024 + 256);

    const auto next = tool.execute(R"({"command":"echo clean_after_tail"})");
    CHECK(next == R"({"output":"clean_after_tail\n","exit_code":0})");
}

TEST_CASE("ShellTool does not wait for a sentinel read together with the output that crosses the cap",
          "[integration][tools][shell]") {
    ShellTool tool;

    // Output that ends just past the cap: the final read usually carries the
    // last bytes and the sentinel together. The drain must notice it instead
    // of waiting for the command's timeout.
    for (const int overshoot : {1, 64, 1024, 16 * 1024}) {
        const auto started = std::chrono::steady_clock::now();
        const auto res = tool.execute(std::format(
            R"({{"command":"head -c {} /dev/zero | tr '\\0' x","timeout_seconds":20}})",
            4 * 1024 * 1024 + overshoot));
        const auto elapsed = std::chrono::steady_clock::now() - started;

        INFO("overshoot " << overshoot);
        CHECK(res.find("OUTPUT TRUNCATED AT 4MB") != std::string::npos);
        CHECK(res.find("TIMEOUT") == std::string::npos);
        CHECK(elapsed < std::chrono::seconds{5});

        const auto next = tool.execute(R"({"command":"echo clean_after_cap"})");
        CHECK(next == R"({"output":"clean_after_cap\n","exit_code":0})");
    }
}

TEST_CASE("ShellTool timeout applies while draining truncated output",
          "[integration][tools][shell]") {
    ShellTool tool;

    const auto started = std::chrono::steady_clock::now();
    auto res = tool.execute(
        R"({"command":"awk 'BEGIN{for (i=0;i<5000000;i++) printf \"x\"; fflush(); while (1) system(\"sleep 1\")}'","timeout_seconds":3})");
    const auto elapsed = std::chrono::steady_clock::now() - started;

    REQUIRE(res.find("OUTPUT TRUNCATED AT 4MB") != std::string::npos);
    REQUIRE(res.find("TIMEOUT") != std::string::npos);
    REQUIRE(res.find("\"exit_code\":-1") != std::string::npos);
    REQUIRE(elapsed < std::chrono::seconds{8});

    auto next = tool.execute(R"({"command":"echo clean_after_truncated_timeout"})");
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("clean_after_truncated_timeout"));
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool stops a command whose output never ends instead of draining it to the timeout",
          "[integration][tools][shell]") {
    ShellTool tool;

    const auto started = std::chrono::steady_clock::now();
    const auto res = tool.execute(R"({"command":"yes","timeout_seconds":120})");
    const auto elapsed = std::chrono::steady_clock::now() - started;

    CHECK(res.find("OUTPUT TRUNCATED AT 4MB") != std::string::npos);
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("STOPPED: command kept writing past"));
    CHECK(res.find("TIMEOUT") == std::string::npos);
    CHECK(res.find("\"exit_code\":-1") != std::string::npos);
    CHECK(elapsed < std::chrono::seconds{30});

    const auto next = tool.execute(R"({"command":"echo clean_after_runaway"})");
    CHECK(next == R"({"output":"clean_after_runaway\n","exit_code":0})");
}

TEST_CASE("ShellTool stops a running command when its call is cancelled",
          "[integration][tools][shell]") {
    // Before the output cap (a quiet command) and after it (the drain).
    const auto [label, command] = GENERATE(table<std::string_view, std::string_view>({
        {"quiet", "sleep 60"},
        {"draining", "awk 'BEGIN{for (i=0;i<5000000;i++) printf \\\"x\\\"; fflush(); "
                     "while (1) system(\\\"sleep 1\\\")}'"},
    }));
    INFO(label);
    ShellTool tool;
    const auto context = make_tool_test_context();
    const auto started = std::chrono::steady_clock::now();
    const ToolInvocationContext invocation{
        .session_context = context,
        .cancellation_requested = [started] {
            return std::chrono::steady_clock::now() - started > std::chrono::milliseconds{500};
        },
    };

    const auto res = (tool.execute)(
        std::format(R"({{"command":"{}","timeout_seconds":120}})", command), invocation);
    const auto elapsed = std::chrono::steady_clock::now() - started;

    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("INTERRUPTED"));
    CHECK(res.find("\"exit_code\":-1") != std::string::npos);
    CHECK(elapsed < std::chrono::seconds{10});

    const auto next = tool.execute(R"({"command":"echo clean_after_cancel"})");
    CHECK(next == R"({"output":"clean_after_cancel\n","exit_code":0})");
}

TEST_CASE("ShellTool writes large command payloads without truncation",
          "[integration][tools][shell]") {
    ShellTool tool;

    const std::string payload(150000, 'x');
    const std::string command = "printf '" + payload + "' | wc -c";
    const std::string args = "{\"command\":\"" + command + "\"}";

    auto res = tool.execute(args);
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("150000"));
}

TEST_CASE("ShellTool session restarts transparently after exit",
          "[integration][tools][shell]") {
    ShellTool tool;

    [[maybe_unused]] const auto export_res =
        tool.execute(R"({"command":"export FILO_PERSIST=yes"})");
    auto exit_res = tool.execute(R"({"command":"exit 7"})");
    REQUIRE_THAT(exit_res, Catch::Matchers::ContainsSubstring("\"exit_code\":7"));

    auto res = tool.execute(R"({"command":"echo alive"})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("alive"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool commands that read stdin get EOF instead of hanging",
          "[integration][tools][shell]") {
    ShellTool tool;

    const auto started = std::chrono::steady_clock::now();
    auto res = tool.execute(
        R"({"command":"read line; echo read_rc=$?","timeout_seconds":10})");
    const auto elapsed = std::chrono::steady_clock::now() - started;

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("read_rc=1"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    REQUIRE(elapsed < std::chrono::seconds{8});
}

TEST_CASE("ShellTool stdin-reading command cannot swallow the completion sentinel",
          "[integration][tools][shell]") {
    ShellTool tool;

    // Before stdin isolation, a command reading stdin (ssh, cat, read, ...)
    // consumed the injected sentinel line from the shared control pipe and the
    // call hung until the timeout even though the command itself was instant.
    const auto started = std::chrono::steady_clock::now();
    auto res = tool.execute(R"({"command":"cat","timeout_seconds":10})");
    const auto elapsed = std::chrono::steady_clock::now() - started;

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    REQUIRE(elapsed < std::chrono::seconds{8});

    // The session is still synchronised: the next command runs cleanly.
    auto next = tool.execute(R"({"command":"echo still_in_sync"})");
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("still_in_sync"));
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool finite eval preserves session state and exit codes",
          "[integration][tools][shell]") {
    ShellTool tool;

    auto cd_res = tool.execute(R"({"command":"cd /tmp"})");
    REQUIRE_THAT(cd_res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    auto pwd_res = tool.execute(R"({"command":"pwd"})");
    REQUIRE_THAT(pwd_res, Catch::Matchers::ContainsSubstring("/tmp"));

    // Background commands still parse and report the final status through the
    // finite eval boundary.
    auto bg_res = tool.execute(R"({"command":"sleep 0.1 & wait; echo bg_done"})");
    REQUIRE_THAT(bg_res, Catch::Matchers::ContainsSubstring("bg_done"));
    REQUIRE_THAT(bg_res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));

    // Whitespace-only commands are refused, not reported as a syntax error.
    auto empty_res = tool.execute(R"({"command":"   "})");
    REQUIRE_THAT(empty_res, Catch::Matchers::ContainsSubstring("The command is empty"));
}

// ---------------------------------------------------------------------------
// stdin isolation: commands reading stdin must get EOF, never the control pipe
// ---------------------------------------------------------------------------

TEST_CASE("ShellTool pipelines reading stdin see EOF with no leaked control bytes",
          "[integration][tools][shell]") {
    ShellTool tool;

    // If the command could read bash's control pipe, wc would count the bytes
    // of the injected sentinel line instead of reporting zero.
    const auto started = std::chrono::steady_clock::now();
    auto res = tool.execute(
        R"json({"command":"echo bytes=$(cat | wc -c | tr -d ' ')","timeout_seconds":10})json");
    const auto elapsed = std::chrono::steady_clock::now() - started;

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("bytes=0"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    REQUIRE(elapsed < std::chrono::seconds{8});
}

TEST_CASE("ShellTool while-read loop exits immediately on stdin EOF",
          "[integration][tools][shell]") {
    ShellTool tool;

    const auto started = std::chrono::steady_clock::now();
    auto res = tool.execute(
        R"({"command":"while read line; do echo got:$line; done; echo loop_done","timeout_seconds":10})");
    const auto elapsed = std::chrono::steady_clock::now() - started;

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("loop_done"));
    // EOF arrives before any line, so the loop body never runs.
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("got:"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    REQUIRE(elapsed < std::chrono::seconds{8});
}

TEST_CASE("ShellTool partial stdin reader does not desynchronise the session",
          "[integration][tools][shell]") {
    ShellTool tool;

    // head reads a bounded amount of stdin then exits; without stdin
    // isolation it would consume part of the control stream and corrupt the
    // command/sentinel protocol for every subsequent call.
    const auto started = std::chrono::steady_clock::now();
    auto res = tool.execute(
        R"({"command":"head -c 64; echo after_partial_read","timeout_seconds":10})");
    const auto elapsed = std::chrono::steady_clock::now() - started;

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("after_partial_read"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    REQUIRE(elapsed < std::chrono::seconds{8});

    auto next = tool.execute(R"({"command":"echo sync_after_head"})");
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("sync_after_head"));
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool backgrounded stdin reader terminates on EOF",
          "[integration][tools][shell]") {
    ShellTool tool;

    const auto started = std::chrono::steady_clock::now();
    auto res = tool.execute(
        R"({"command":"cat & wait; echo bg_reader_done","timeout_seconds":10})");
    const auto elapsed = std::chrono::steady_clock::now() - started;

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("bg_reader_done"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    REQUIRE(elapsed < std::chrono::seconds{8});
}

// ---------------------------------------------------------------------------
// No usable terminal: prompts must fail fast, never block.
// The session shell runs in its own session (setsid) with no controlling
// terminal, and command stdin is /dev/null — so any interactive prompt,
// from ANY program, errors out immediately instead of hanging.
// ---------------------------------------------------------------------------

TEST_CASE("ShellTool command streams are never terminals",
          "[integration][tools][shell]") {
    ShellTool tool;

    auto res = tool.execute(
        R"({"command":"test -t 0 || echo stdin_not_tty; test -t 1 || echo stdout_not_tty; test -t 2 || echo stderr_not_tty; tty || true"})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("stdin_not_tty"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("stdout_not_tty"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("stderr_not_tty"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("not a tty"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool commands cannot open the controlling terminal",
          "[integration][tools][shell]") {
    ShellTool tool;

    // General proof, not tied to any specific tool: with no controlling
    // terminal, ANY program that opens /dev/tty directly to prompt (ssh
    // passphrases, credential helpers, sudo, pinentry, ...) fails fast with
    // ENXIO instead of blocking forever on input nobody can supply.
    const auto started = std::chrono::steady_clock::now();
    auto res = tool.execute(
        R"({"command":"read -r x < /dev/tty; echo tty_read_rc=$?; head -c 1 /dev/tty; echo tty_head_rc=$?","timeout_seconds":10})");
    const auto elapsed = std::chrono::steady_clock::now() - started;

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("tty_read_rc=1"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("tty_head_rc=1"));
    REQUIRE(elapsed < std::chrono::seconds{8});

    // The session itself is unaffected by the failed prompts.
    auto next = tool.execute(R"({"command":"echo alive_after_tty_probes"})");
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("alive_after_tty_probes"));
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool git credential lookup fails fast instead of prompting",
          "[integration][tools][shell]") {
    ShellTool tool;

    auto git_check = tool.execute(R"({"command":"git --version"})");
    REQUIRE_THAT(git_check, Catch::Matchers::ContainsSubstring("git version"));

    // The original hang scenario: git needs credentials for an unknown host
    // and tries to prompt on the terminal.  With no controlling terminal the
    // prompt dies immediately (exit 128) instead of blocking forever on an
    // invisible username/password prompt.
    const auto started = std::chrono::steady_clock::now();
    auto res = tool.execute(
        R"({"command":"echo url=https://example.invalid | git credential fill","timeout_seconds":10})");
    const auto elapsed = std::chrono::steady_clock::now() - started;

    // git dies with "could not read Username ... : Device not configured"
    // (macOS) or "...: No such device or address" (Linux) — assert the
    // platform-independent prefix plus the exit code.
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("could not read Username"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":128"));
    REQUIRE(elapsed < std::chrono::seconds{8});
}

// ---------------------------------------------------------------------------
// Finite eval boundary: parsing edge cases
// ---------------------------------------------------------------------------

TEST_CASE("ShellTool heredoc content survives the finite eval boundary",
          "[integration][tools][shell]") {
    ShellTool tool;

    // Multi-line syntax is parsed from eval's finite string while the commands
    // inside it still see /dev/null as stdin.
    auto res = tool.execute(
        R"({"command":"cat <<EOF\nhello_heredoc\nEOF"})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("hello_heredoc"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));

    auto next = tool.execute(R"({"command":"echo sync_after_heredoc"})");
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("sync_after_heredoc"));
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool working_dir wrapper preserves a trailing heredoc delimiter",
          "[integration][tools][shell]") {
    ShellTool tool;

    SECTION("unquoted delimiter") {
        // The heredoc deliberately ends the command.  The working-directory
        // subshell must put its closing ')' on a later line or bash sees
        // `EOF)` instead of the required standalone delimiter and waits until
        // timeout.  Expansion also proves the command ran in working_dir.
        auto res = tool.execute(
            R"json({"command":"cat <<EOF\ncwd=$PWD\nEOF","working_dir":"/var","timeout_seconds":2})json");

        // macOS canonicalizes /var to /private/var; Linux keeps /var.
        REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("cwd="));
        REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("/var"));
        REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
        REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("TIMEOUT"));
    }

    SECTION("quoted delimiter") {
        // Quoted delimiters are the common form for embedded Python scripts
        // because they prevent the shell from expanding the script body.
        auto res = tool.execute(
            R"json({"command":"cat <<'PY'\nquoted_heredoc_body\nPY","working_dir":"/var","timeout_seconds":2})json");

        REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("quoted_heredoc_body"));
        REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
        REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("TIMEOUT"));
    }

    // Completion detection must remain aligned after the multiline command.
    auto next = tool.execute(R"({"command":"echo sync_after_working_dir_heredoc"})");
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("sync_after_working_dir_heredoc"));
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool trailing comment does not break the command wrapper",
          "[integration][tools][shell]") {
    ShellTool tool;

    // The comment must not be able to swallow the closing brace of the
    // wrapper (the brace is emitted on its own line for this reason).
    auto res = tool.execute(
        R"({"command":"echo trailing_comment_ok # done"})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("trailing_comment_ok"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));

    // The working-directory subshell also has closing syntax.  It must be on
    // the next line so this comment cannot swallow the closing parenthesis.
    auto working_dir_res = tool.execute(
        R"({"command":"echo working_dir_comment_ok # done","working_dir":"/var","timeout_seconds":2})");
    REQUIRE_THAT(
        working_dir_res,
        Catch::Matchers::ContainsSubstring("working_dir_comment_ok"));
    REQUIRE_THAT(
        working_dir_res,
        Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    REQUIRE_THAT(
        working_dir_res,
        !Catch::Matchers::ContainsSubstring("TIMEOUT"));
}

TEST_CASE("ShellTool comment-only command is a harmless no-op",
          "[integration][tools][shell]") {
    ShellTool tool;

    auto setup = tool.execute(R"({"command":"export FILO_STILL_HERE=yes"})");
    REQUIRE_THAT(setup, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));

    // A comment-only eval is a harmless no-op and must keep the session (and
    // its state) alive.
    auto res = tool.execute(R"({"command":"# nothing to do"})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("syntax error"));

    auto next = tool.execute(R"({"command":"echo kept=$FILO_STILL_HERE"})");
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("kept=yes"));
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool parse error fails fast and the session remains usable",
          "[integration][tools][shell]") {
    ShellTool tool;

    // eval receives a finite string, so a stray `)` is reported immediately
    // without killing the persistent session or waiting for the timeout.
    const auto started = std::chrono::steady_clock::now();
    auto res = tool.execute(R"json({"command":"echo )","timeout_seconds":10})json");
    const auto elapsed = std::chrono::steady_clock::now() - started;

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("syntax error"));
    // Exit code differs across bash versions (2 vs 258) — just not success.
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("TIMEOUT"));
    REQUIRE(elapsed < std::chrono::seconds{8});

    // Completion detection remains aligned for the next call.
    auto next = tool.execute(R"({"command":"echo recovered_after_syntax_error"})");
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("recovered_after_syntax_error"));
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool incomplete construct fails immediately without losing session state",
          "[integration][tools][shell]") {
    ShellTool tool;

    auto setup = tool.execute(R"({"command":"export FILO_PARSE_STATE=preserved"})");
    REQUIRE_THAT(setup, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));

    // Raw model text must never be part of bash's persistent parser stream.
    // The unmatched quote reaches the finite end of eval's string and fails
    // immediately; the generous timeout proves completion did not depend on
    // timeout teardown.
    const auto started = std::chrono::steady_clock::now();
    auto res = tool.execute(
        R"({"command":"echo 'unterminated","timeout_seconds":10})");
    const auto elapsed = std::chrono::steady_clock::now() - started;

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("unexpected EOF"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("TIMEOUT"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    REQUIRE(elapsed < std::chrono::seconds{2});

    auto next = tool.execute(
        R"({"command":"echo recovered_after_incomplete:$FILO_PARSE_STATE"})");
    REQUIRE_THAT(
        next,
        Catch::Matchers::ContainsSubstring(
            "recovered_after_incomplete:preserved"));
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool malformed commit heredoc cannot consume the completion protocol",
          "[integration][tools][shell]") {
    ShellTool tool;

    // Regression for a real model-generated `git commit -m "$(cat <<EOF ...)"`
    // freeze.  The delimiter's trailing space means it is not a valid heredoc
    // terminator.  A persistent parser used to consume every following byte,
    // including Filo's sentinel, then wait until the command timeout.  The
    // eval string has a finite EOF, so even this exact shape returns at once.
    const auto started = std::chrono::steady_clock::now();
    auto res = tool.execute(
        R"json({"command":"printf 'message=<%s>\\n' \"$(cat <<'EOF'\nsubject\n\nbody\nEOF \n)\"","timeout_seconds":10})json");
    const auto elapsed = std::chrono::steady_clock::now() - started;

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("message=<"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("TIMEOUT"));
    REQUIRE(elapsed < std::chrono::seconds{2});

    auto next = tool.execute(R"({"command":"echo synchronized_after_bad_heredoc"})");
    REQUIRE_THAT(
        next,
        Catch::Matchers::ContainsSubstring("synchronized_after_bad_heredoc"));
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool incomplete command substitution fails without waiting for timeout",
          "[integration][tools][shell]") {
    ShellTool tool;

    const auto started = std::chrono::steady_clock::now();
    auto res = tool.execute(
        R"json({"command":"echo \"$(printf unfinished","timeout_seconds":10})json");
    const auto elapsed = std::chrono::steady_clock::now() - started;

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("unexpected EOF"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("TIMEOUT"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    REQUIRE(elapsed < std::chrono::seconds{2});
}

TEST_CASE("ShellTool finite boundary contains representative unfinished shell grammar",
          "[integration][tools][shell]") {
    ShellTool tool;

    // Cover each major parser state that can otherwise keep a streaming shell
    // waiting for another line.  A missing heredoc delimiter is permitted by
    // bash at EOF, while the other forms are syntax errors; the invariant here
    // is that every finite command returns promptly and leaves the control
    // channel synchronized.
    const std::array<std::string_view, 7> incomplete_commands{
        "echo \"unterminated",
        "echo `printf unfinished",
        "echo $(printf unfinished",
        "if true; then echo unfinished",
        "for item in one; do echo \"$item\"",
        "{ echo unfinished",
        "cat <<'MISSING'\nheredoc body",
    };

    for (const auto command : incomplete_commands) {
        INFO("incomplete command: " << command);
        std::string args = "{\"command\":\"";
        args += core::utils::escape_json_string(command);
        args += "\",\"timeout_seconds\":10}";

        const auto started = std::chrono::steady_clock::now();
        const auto res = tool.execute(args);
        const auto elapsed = std::chrono::steady_clock::now() - started;

        REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("TIMEOUT"));
        REQUIRE(elapsed < std::chrono::seconds{2});

        const auto probe = tool.execute(
            R"({"command":"printf 'parser_boundary_synchronized\\n'"})");
        REQUIRE_THAT(
            probe,
            Catch::Matchers::ContainsSubstring("parser_boundary_synchronized"));
        REQUIRE_THAT(probe, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    }
}

TEST_CASE("ShellTool command output may contain braces and sentinel-like text",
          "[integration][tools][shell]") {
    ShellTool tool;

    // JSON-looking output (braces) and text resembling the completion
    // sentinel must pass through untouched: the parser matches the full
    // random sentinel, never a prefix.
    auto res = tool.execute(
        R"({"command":"printf '{\"a\":1}\n'; printf '\nFILO_END_deadbeef:99\n'; echo after_fake"})");
    // (result is JSON-encoded, so the quotes in the output appear escaped)
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring(R"({\"a\":1})"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("FILO_END_deadbeef:99"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("after_fake"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

// ---------------------------------------------------------------------------
// Exit-code semantics and session recovery
// ---------------------------------------------------------------------------

TEST_CASE("ShellTool exit code reflects the last command of a sequence",
          "[integration][tools][shell]") {
    ShellTool tool;

    auto ok = tool.execute(R"({"command":"false; true"})");
    REQUIRE_THAT(ok, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));

    auto bad = tool.execute(R"({"command":"true; false"})");
    REQUIRE_THAT(bad, Catch::Matchers::ContainsSubstring("\"exit_code\":1"));
}

TEST_CASE("ShellTool kill-signalled session reports signal exit and restarts",
          "[integration][tools][shell]") {
    ShellTool tool;

    // SIGKILL cannot be trapped, so no sentinel is ever printed: the session
    // must detect the dead shell via EOF/reap and report 128+SIGKILL.
    const auto started = std::chrono::steady_clock::now();
    auto res = tool.execute(R"({"command":"kill -KILL $$","timeout_seconds":10})");
    const auto elapsed = std::chrono::steady_clock::now() - started;

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"exit_code\":137"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("TIMEOUT"));
    REQUIRE(elapsed < std::chrono::seconds{8});

    auto next = tool.execute(R"({"command":"echo recovered_after_sigkill"})");
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("recovered_after_sigkill"));
    REQUIRE_THAT(next, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

TEST_CASE("ShellTool subshell cd does not leak while grouped cd persists",
          "[integration][tools][shell]") {
    ShellTool tool;

    auto setup = tool.execute(R"({"command":"cd /tmp"})");
    REQUIRE_THAT(setup, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));

    // A subshell must not leak its working directory into the session.
    auto sub = tool.execute(R"({"command":"(cd /var); pwd"})");
    REQUIRE_THAT(sub, Catch::Matchers::ContainsSubstring("/tmp"));
    REQUIRE_THAT(sub, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));

    // An explicit brace group in the user command shares the session shell,
    // and eval itself also runs in that shell, so its cd persists.
    auto grp = tool.execute(R"({"command":"{ cd /var; }"})");
    REQUIRE_THAT(grp, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    auto pwd = tool.execute(R"({"command":"pwd"})");
    REQUIRE_THAT(pwd, Catch::Matchers::ContainsSubstring("/var"));
    REQUIRE_THAT(pwd, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
}

#undef execute
TEST_CASE("Independent shell owners isolate identical session identifiers", "[integration][tools][shell]") {
    ShellTool first, second;
    const auto context = make_tool_test_context("same-session");
    const auto exported = first.execute(R"({"command":"export FILO_OWNER_TOKEN=first-owner"})", context);
    REQUIRE_THAT(exported, Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    CHECK_THAT(second.execute(R"({"command":"printf '%s' \"$FILO_OWNER_TOKEN\""})", context),
               !Catch::Matchers::ContainsSubstring("first-owner"));
    CHECK_THAT(first.execute(R"({"command":"printf '%s' \"$FILO_OWNER_TOKEN\""})", context),
               Catch::Matchers::ContainsSubstring("first-owner"));
    second.sessions().clear(context.session_id);
    CHECK_THAT(first.execute(R"({"command":"printf '%s' \"$FILO_OWNER_TOKEN\""})", context),
               Catch::Matchers::ContainsSubstring("first-owner"));
}

TEST_CASE("Explicit shell ownership preserves sessions across tool replacement", "[integration][tools][shell]") {
    auto sessions = std::make_shared<core::tools::shell::ShellSessions>();
    const auto context = make_tool_test_context("replaced-tool");
    {
        ShellTool first(sessions);
        REQUIRE_THAT(first.execute(R"({"command":"export FILO_OWNER_TOKEN=shared-owner"})", context),
                     Catch::Matchers::ContainsSubstring("\"exit_code\":0"));
    }
    ShellTool replacement(sessions);
    CHECK_THAT(replacement.execute(R"({"command":"printf '%s' \"$FILO_OWNER_TOKEN\""})", context),
               Catch::Matchers::ContainsSubstring("shared-owner"));
}
