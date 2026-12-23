#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/llm/Models.hpp"
#include "core/tools/AsyncUserMessages.hpp"
#include "core/tools/ExecTool.hpp"
#include "core/tools/read/ImageFile.hpp"

#include <filesystem>
#include <fstream>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <string>
#include <vector>

namespace {

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::StartsWith;
using core::tools::ToolScriptCall;
using core::tools::ToolScriptReply;

core::llm::Tool tool(std::string name,
                     std::string description,
                     std::vector<core::tools::ToolParameter> parameters = {}) {
    return core::llm::Tool{.function = core::tools::ToolDefinition{
        .name = std::move(name),
        .description = std::move(description),
        .parameters = std::move(parameters),
    }};
}

/// Records every batch the runtime hands over and answers through @c reply.
struct RecordingHost final : core::tools::ToolScriptHost {
    std::function<ToolScriptReply(const ToolScriptCall&)> reply = [](const ToolScriptCall& call) {
        return ToolScriptReply{.ran = true, .value = R"({"echo":)" + call.arguments + "}"};
    };
    std::vector<std::vector<ToolScriptCall>> batches;
    std::atomic<bool> stop{false};

    std::vector<ToolScriptReply> run(std::span<const ToolScriptCall> calls) override {
        batches.emplace_back(calls.begin(), calls.end());
        std::vector<ToolScriptReply> replies;
        for (const auto& call : calls) replies.push_back(reply(call));
        return replies;
    }
    bool cancelled() const override { return stop.load(); }
};

struct Script {
    std::vector<core::llm::Tool> tools{
        tool("read", "Read a file.", {{"path", "string", "File path.", true}}),
        tool("grep_search", "Search files.", {{"pattern", "string", "Pattern.", true}}),
    };
    RecordingHost host;
    core::tools::ToolScriptStore store;

    core::tools::ToolScriptOutcome run(std::string_view source) {
        return core::tools::run_tool_script(source, tools, host, store);
    }
};

} // namespace

#ifdef FILO_ENABLE_JAVASCRIPT

namespace {

/// The text items after the "Output:" header.
std::string output_of(const core::tools::ToolScriptOutcome& outcome) {
    const auto at = outcome.output.find("Output:\n");
    REQUIRE(at != std::string::npos);
    return outcome.output.substr(at + 8);
}

} // namespace

TEST_CASE("A script reports with text() under Codex's result header", "[exec]") {
    Script script;
    const auto outcome = script.run(R"(text("hello"); text({a: 1}); text(42);)");
    REQUIRE(outcome.completed);
    CHECK_THAT(outcome.output, StartsWith("Script completed\nWall time "));
    CHECK_THAT(outcome.output, ContainsSubstring(" seconds\nOutput:\n"));
    CHECK(output_of(outcome) == "hello\n{\"a\":1}\n42");
}

TEST_CASE("The value of the last expression is not output", "[exec]") {
    Script script;
    const auto outcome = script.run("const x = 1 + 1;\nx");
    REQUIRE(outcome.completed);
    CHECK(output_of(outcome).empty());
}

TEST_CASE("Calls issued together reach the host as one batch", "[exec]") {
    Script script;
    const auto outcome = script.run(R"(
const [a, b] = await Promise.all([
  tools.read({path: "a.txt"}),
  tools.grep_search({pattern: "x"}),
]);
const c = await tools.read({path: "c.txt"});
text(a.echo.path + b.echo.pattern + c.echo.path);
)");
    REQUIRE(outcome.completed);
    CHECK(output_of(outcome) == "a.txtxc.txt");
    REQUIRE(script.host.batches.size() == 2);
    REQUIRE(script.host.batches[0].size() == 2);
    CHECK(script.host.batches[0][0].tool_name == "read");
    CHECK(script.host.batches[0][0].arguments == R"({"path":"a.txt"})");
    CHECK(script.host.batches[0][1].tool_name == "grep_search");
    CHECK(script.host.batches[1].size() == 1);
}

TEST_CASE("A tool result that is not JSON arrives as a string", "[exec]") {
    Script script;
    script.host.reply = [](const ToolScriptCall&) {
        return ToolScriptReply{.ran = true, .value = "plain text"};
    };
    const auto outcome = script.run(R"(const r = await tools.read({path: "a"}); text(typeof r + ":" + r);)");
    REQUIRE(outcome.completed);
    CHECK(output_of(outcome) == "string:plain text");
}

TEST_CASE("A call the host refuses rejects with its reason", "[exec]") {
    Script script;
    script.host.reply = [](const ToolScriptCall& call) {
        if (call.tool_name == "grep_search") return ToolScriptReply{.ran = false, .value = "denied by the user"};
        return ToolScriptReply{.ran = true, .value = R"({"ok":true})"};
    };
    const auto outcome = script.run(R"(
const results = await Promise.allSettled([tools.read({path: "a"}), tools.grep_search({pattern: "b"})]);
text(results.map(r => r.status === "fulfilled" ? "ok" : r.reason.message).join("|"));
)");
    REQUIRE(outcome.completed);
    CHECK(output_of(outcome) == "ok|denied by the user");
}

TEST_CASE("Only the offered tools exist, under normalized identifiers", "[exec]") {
    Script script;
    script.tools.push_back(tool("mcp__docs-server.lookup", "Look up docs."));
    const auto outcome = script.run(R"(
text(typeof tools.apply_patch);
text(ALL_TOOLS.map(t => t.name).join(","));
await tools.mcp__docs_server_lookup({q: 1});
)");
    REQUIRE(outcome.completed);
    CHECK(output_of(outcome) == "undefined\nread,view_image,grep_search,mcp__docs_server_lookup");
    REQUIRE(script.host.batches.size() == 1);
    // The host is told the tool's real name, not the identifier.
    CHECK(script.host.batches[0][0].tool_name == "mcp__docs-server.lookup");
}

TEST_CASE("A thrown error fails the script and keeps the earlier output", "[exec]") {
    Script script;
    const auto outcome = script.run("text('before');\nthrow new Error('boom');");
    CHECK_FALSE(outcome.completed);
    CHECK_THAT(outcome.output, StartsWith("Script failed\n"));
    CHECK_THAT(output_of(outcome), StartsWith("before\nScript error:\nError: boom"));
}

TEST_CASE("exit() ends the script successfully, even inside try", "[exec]") {
    Script script;
    const auto outcome = script.run(R"(
text("first");
try { exit(); } catch (e) { text("caught"); }
text("after");
)");
    REQUIRE(outcome.completed);
    CHECK(output_of(outcome) == "first");
}

TEST_CASE("store() keeps a value for a later script", "[exec]") {
    Script script;
    REQUIRE(script.run(R"(store("k", {n: 3}); text(String(load("missing"))))").completed);
    const auto outcome = script.run(R"(text(load("k").n))");
    REQUIRE(outcome.completed);
    CHECK(output_of(outcome) == "3");
}

TEST_CASE("store() refuses a value past the session's budget", "[exec]") {
    Script script;
    const auto outcome = script.run(R"(
store("small", 1);
try { store("big", "x".repeat(40 * 1024 * 1024)); } catch (e) { text(e.message); }
text(load("small") + ":" + String(load("big")));
)");
    INFO(outcome.output);
    REQUIRE(outcome.completed);
    CHECK_THAT(output_of(outcome), StartsWith("store() is full"));
    CHECK_THAT(output_of(outcome), ContainsSubstring("\n1:undefined"));
    script.store.clear();
    CHECK_FALSE(script.store.load("small").has_value());
}

TEST_CASE("An awaited timer fires; a pending one does not keep the script alive", "[exec]") {
    Script script;
    const auto started = std::chrono::steady_clock::now();
    const auto outcome = script.run(R"(
setTimeout(() => text("never"), 30000);
await new Promise(resolve => setTimeout(resolve, 20));
const id = setTimeout(() => text("cleared"), 0);
clearTimeout(id);
text("done");
)");
    REQUIRE(outcome.completed);
    CHECK(output_of(outcome) == "done");
    CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds(5));
}

TEST_CASE("A script awaiting a promise nothing settles fails instead of hanging", "[exec]") {
    Script script;
    const auto outcome = script.run("await new Promise(() => {});");
    CHECK_FALSE(outcome.completed);
    CHECK_THAT(outcome.output, ContainsSubstring("nothing settles"));
}

TEST_CASE("Cancelling the turn stops a running script", "[exec]") {
    Script script;
    // The user stops the turn while the script's first tool call runs.
    script.host.reply = [&script](const ToolScriptCall&) {
        script.host.stop = true;
        return ToolScriptReply{.ran = true, .value = "{}"};
    };
    const auto outcome = script.run("await tools.read({path: 'a'});\nwhile (true) {}");
    CHECK_FALSE(outcome.completed);
    CHECK_THAT(outcome.output, StartsWith("Script terminated\n"));
    CHECK_THAT(outcome.output, ContainsSubstring("cancelled"));
}

TEST_CASE("The pragma's max_output_tokens bounds the result", "[exec]") {
    Script script;
    const auto outcome = script.run(
        "// @exec: {\"max_output_tokens\": 10}\n"
        "text('a'.repeat(1000)); text('END');");
    REQUIRE(outcome.completed);
    const auto output = output_of(outcome);
    CHECK(output.size() < 100);
    CHECK_THAT(output, ContainsSubstring("bytes truncated"));
    CHECK_THAT(output, ContainsSubstring("END"));
}

TEST_CASE("A script that outlives its yield stays a cell wait can resume", "[exec]") {
    core::tools::ToolScriptSession session;
    RecordingHost host;
    const std::vector<core::llm::Tool> tools{
        tool("read", "Read a file.", {{"path", "string", "File path.", true}}),
    };
    const auto started = std::chrono::steady_clock::now();
    const auto yielded = session.execute(
        "// @exec: {\"yield_time_ms\": 40}\n"
        "text('started');\n"
        "await new Promise(resolve => setTimeout(resolve, 250));\n"
        "text('finished');\n",
        tools, host);
    CHECK(yielded.running);
    CHECK_FALSE(yielded.completed);
    CHECK_THAT(yielded.output, StartsWith("Script running with cell ID c1\n"));
    CHECK(output_of(yielded) == "started");
    CHECK(std::chrono::steady_clock::now() - started < std::chrono::milliseconds(200));

    const auto done = session.resume(R"({"cell_id":"c1","yield_time_ms":1000})", host);
    CHECK(done.completed);
    CHECK_FALSE(done.running);
    CHECK_THAT(done.output, StartsWith("Script completed\n"));
    CHECK(output_of(done) == "finished");

    const auto missing = session.resume(R"({"cell_id":"c1"})", host);
    CHECK_FALSE(missing.running);
    CHECK_THAT(missing.output, ContainsSubstring("No running exec cell"));
}

TEST_CASE("wait can terminate a running cell", "[exec]") {
    core::tools::ToolScriptSession session;
    RecordingHost host;
    const auto yielded = session.execute(
        "// @exec: {\"yield_time_ms\": 30}\n"
        "text('live');\n"
        "await new Promise(resolve => setTimeout(resolve, 5000));\n",
        {}, host);
    REQUIRE(yielded.running);
    const auto stopped = session.resume(R"({"cell_id":"c1","terminate":true})", host);
    CHECK_FALSE(stopped.running);
    CHECK_THAT(stopped.output, StartsWith("Script terminated\n"));
    CHECK(output_of(stopped).empty());
    CHECK(output_of(yielded) == "live");
}

TEST_CASE("A cell keeps reporting after its earlier results passed the collection cap",
          "[exec]") {
    core::tools::ToolScriptSession session;
    RecordingHost host;
    // Nine megabytes reported in the first result: past the per-result cap
    // that once also counted everything a cell had ever reported.
    const auto yielded = session.execute(
        "// @exec: {\"yield_time_ms\": 60000}\n"
        "const big = 'x'.repeat(1 << 20);\n"
        "for (let i = 0; i < 9; ++i) text(big);\n"
        "yield_control();\n"
        "await new Promise(resolve => setTimeout(resolve, 0));\n"
        "text('after');\n",
        {}, host);
    REQUIRE(yielded.running);
    const auto done = session.resume(R"({"cell_id":"c1","yield_time_ms":1000})", host);
    CHECK(done.completed);
    CHECK(output_of(done) == "after");
}

#else

TEST_CASE("A build without JavaScript fails a script instead of running it", "[exec]") {
    Script script;
    const auto outcome = script.run("text('hello')");
    CHECK_FALSE(outcome.completed);
    CHECK_THAT(outcome.output, ContainsSubstring("no JavaScript runtime"));
    CHECK(script.host.batches.empty());
}

#endif // FILO_ENABLE_JAVASCRIPT

TEST_CASE("A bare string becomes a tool's only required string parameter", "[exec]") {
    const core::tools::ToolDefinition patch{
        .name = "apply_patch",
        .parameters = {{"patch", "string", "Patch.", true}, {"dry_run", "boolean", "", false}},
    };
    CHECK(core::tools::nested_tool_arguments(patch, R"("*** Begin Patch")")
          == R"({"patch":"*** Begin Patch"})");
    CHECK(core::tools::nested_tool_arguments(patch, R"({"patch":"x"})") == R"({"patch":"x"})");

    const core::tools::ToolDefinition two{
        .name = "move_file",
        .parameters = {{"source", "string", "", true}, {"destination", "string", "", true}},
    };
    CHECK(core::tools::nested_tool_arguments(two, R"("a")") == R"("a")");
}

TEST_CASE("An exec call carries its script as a source argument", "[exec]") {
    const std::string source = "text(\"é\\n\" + 'quote\"');\n";
    const auto arguments = core::tools::arguments_for_source(source);
    CHECK(core::tools::source_from_arguments(arguments) == source);
    CHECK_FALSE(core::tools::source_from_arguments(R"({"script":"x"})").has_value());
    // A script may write, so AUTO takes the writer lease before one runs.
    CHECK(core::tools::exec_argument_definition().annotations.destructive_hint);
}

TEST_CASE("The exec description documents every offered tool in TypeScript", "[exec]") {
    const std::vector<core::llm::Tool> tools{
        tool("read", "Read a file.", {
            {"path", "string", "File path.", true},
            {"limit_lines", "integer", "How many lines.", false},
        }),
        tool("mcp__docs-server.lookup", "Look up docs."),
    };
    const std::string description = core::tools::tool_script_description(tools);
    CHECK_THAT(description, StartsWith("Run JavaScript code to orchestrate/compose tool calls\n"));
    CHECK_THAT(description, ContainsSubstring("yield_time_ms"));
    CHECK_THAT(description, ContainsSubstring("`yield_control()`"));
    CHECK_THAT(core::tools::wait_tool_description(),
               ContainsSubstring("Script running with cell ID"));
    CHECK_THAT(description, ContainsSubstring("### `read`\nRead a file."));
    CHECK_THAT(description, ContainsSubstring("declare const tools: { read(args: {\n"));
    CHECK_THAT(description, ContainsSubstring("  // File path.\n  path: string;\n"));
    CHECK_THAT(description, ContainsSubstring("  limit_lines?: number;\n"));
    CHECK_THAT(description, ContainsSubstring("### `mcp__docs_server_lookup` (`mcp__docs-server.lookup`)"));
    CHECK_THAT(description, ContainsSubstring("`text(value"));
}

TEST_CASE("A tool's output schema becomes the type its call resolves to", "[exec]") {
    auto described = tool("grep_search", "Search files.", {{"pattern", "string", "Pattern.", true}});
    described.function.output_schema =
        R"({"type":"object","properties":{"matches":{"type":"array","items":{"type":"string"}}},"required":["matches"]})";
    const std::string description =
        core::tools::tool_script_description({described, tool("read", "Read a file.")});
    CHECK_THAT(description, ContainsSubstring("): Promise<{ matches: Array<string>; }>; };"));
    CHECK_THAT(description, ContainsSubstring("read(args: {\n}): Promise<unknown>; };"));
}

TEST_CASE("Numeric bounds of a tool's inputs show in its exec declaration", "[exec]") {
    // codex-rs #68753: inputs only; the output type stays a plain number.
    auto bounded = tool("search", "Search.");
    bounded.function.input_schema =
        R"({"type":"object","properties":{"limit":{"type":"integer","minimum":1,"maximum":100},)"
        R"("offset":{"type":["integer","null"],"minimum":0},"ratio":{"type":"number"}}})";
    bounded.function.output_schema =
        R"({"type":"object","properties":{"total":{"type":"integer","minimum":0}}})";
    const std::string description = core::tools::tool_script_description({bounded});
    CHECK_THAT(description, ContainsSubstring("  limit?: number /* minimum: 1, maximum: 100 */;\n"));
    CHECK_THAT(description, ContainsSubstring("  offset?: number /* minimum: 0 */ | null;\n"));
    CHECK_THAT(description, ContainsSubstring("  ratio?: number;\n"));
    CHECK_THAT(description, ContainsSubstring("Promise<{ total?: number; }>"));
}

TEST_CASE("A script views an image file through Codex's view_image", "[exec][view-image]") {
    const auto alias = core::tools::resolve_script_alias(
        "view_image", R"({"path":"shots/ui.png","detail":"original"})", "/repo");
    REQUIRE(alias.has_value());
    CHECK(alias->tool_name == "read");
    CHECK(alias->arguments == R"({"path":"shots/ui.png"})");
    CHECK(alias->result == core::tools::ScriptToolAlias::Result::ImageUrl);
    REQUIRE(core::tools::script_alias_definition("view_image").has_value());

    const auto dir = std::filesystem::temp_directory_path() / ("filo-view-image-" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    // The smallest PNG header read_image_file accepts: 2x1 pixels.
    std::string png("\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR\0\0\0\x02\0\0\0\x01\x08\x06\0\0\0", 29);
    std::ofstream(dir / "ui.png", std::ios::binary) << png;
    std::ofstream(dir / "notes.txt") << "text";

    const auto read = core::tools::read::read_image_file("ui.png", dir / "ui.png");
    REQUIRE(read.has_value());
    const auto result = core::tools::script_alias_result(*alias, *read);
    CHECK_THAT(result, StartsWith(R"({"image_url":"data:image/png;base64,)"));
    CHECK_THAT(result, ContainsSubstring(R"("detail":"original"})"));

    // Another file is no image; a failed read passes through.
    CHECK_THAT(core::tools::script_alias_result(*alias, R"({"content":"text"})"),
               ContainsSubstring("view_image reads image files only"));
    CHECK(core::tools::script_alias_result(*alias, R"({"error":"missing"})") == R"({"error":"missing"})");
    std::filesystem::remove_all(dir);
}

TEST_CASE("Scripts reach run_terminal_command as Codex's exec_command and write_stdin", "[exec]") {
    const std::vector<core::llm::Tool> offered{
        tool("run_terminal_command", "Run a command.", {{"command", "string", "Bash.", true}}),
        tool("read", "Read a file."),
        tool("AskUserQuestion", "Ask."),
    };
    const auto surface = core::tools::script_tool_surface(offered);
    REQUIRE(surface.size() == 4);
    CHECK(surface[0].function.name == "exec_command");
    CHECK(surface[1].function.name == "write_stdin");
    CHECK(surface[2].function.name == "read");
    // Codex's view_image joins read.
    CHECK(surface[3].function.name == "view_image");

    const std::string description = core::tools::tool_script_description(offered);
    CHECK_THAT(description, ContainsSubstring("### `exec_command`"));
    CHECK_THAT(description, ContainsSubstring("  cmd: string;\n"));
    CHECK_THAT(description, ContainsSubstring("### `write_stdin`"));
    CHECK_THAT(description, ContainsSubstring("session_id?: number;"));
    CHECK_FALSE(description.contains("run_terminal_command"));
    CHECK_FALSE(description.contains("AskUserQuestion"));

    SECTION("exec_command keeps its directory and budget and clamps its yield") {
        const auto alias = core::tools::resolve_script_alias(
            "exec_command",
            R"({"cmd":"rg -n \"x\"","workdir":"/repo/sub","yield_time_ms":90000,"max_output_tokens":20})",
            "/repo");
        REQUIRE(alias.has_value());
        CHECK(alias->tool_name == "run_terminal_command");
        CHECK(alias->arguments
              == R"({"command":"rg -n \"x\"","working_dir":"/repo/sub","yield_time_ms":30000})");
        CHECK(alias->max_output_tokens == 20);
        CHECK_FALSE(alias->pre_approved);
    }
    SECTION("exec_command runs in the turn cwd and yields after 10 s by default") {
        const auto alias = core::tools::resolve_script_alias("exec_command", R"({"cmd":"ls"})", "/repo");
        REQUIRE(alias.has_value());
        CHECK(alias->arguments == R"({"command":"ls","working_dir":"/repo","yield_time_ms":10000})");
        CHECK(alias->max_output_tokens == 10000);
    }
    SECTION("write_stdin writes after 250 ms and polls for at least 5 s") {
        const auto write = core::tools::resolve_script_alias(
            "write_stdin", R"({"session_id":1234,"chars":"q\n"})", "/repo");
        REQUIRE(write.has_value());
        CHECK(write->arguments == R"({"process_id":1234,"input":"q\n","yield_time_ms":250})");
        CHECK(write->pre_approved);
        const auto poll = core::tools::resolve_script_alias(
            "write_stdin", R"({"session_id":1234,"yield_time_ms":1000})", "/repo");
        REQUIRE(poll.has_value());
        CHECK(poll->arguments == R"({"process_id":1234,"input":"","yield_time_ms":5000})");
    }
    CHECK_FALSE(core::tools::resolve_script_alias("read", R"({"path":"a"})", "/repo").has_value());
    CHECK(core::tools::script_alias_definition("write_stdin").has_value());
    CHECK_FALSE(core::tools::script_alias_definition("read").has_value());
}

TEST_CASE("An exec_command result has Codex's shape and token truncation", "[exec]") {
    core::tools::ScriptToolAlias alias{.tool_name = "run_terminal_command", .max_output_tokens = 10000};
    CHECK(core::tools::script_alias_result(
              alias, R"({"output":"ok\n","exit_code":0,"wall_time_seconds":0.25})")
          == R"({"wall_time_seconds":0.250,"exit_code":0,"output":"ok\n"})");
    CHECK(core::tools::script_alias_result(
              alias, R"({"output":"serving","process_id":4321,"wall_time_seconds":10})")
          == R"({"wall_time_seconds":10.000,"session_id":4321,"output":"serving"})");
    CHECK(core::tools::script_alias_result(alias, R"({"error":"Unknown process id 7"})")
          == R"({"error":"Unknown process id 7"})");

    alias.max_output_tokens = 2;
    const auto truncated = core::tools::script_alias_result(
        alias, R"({"output":"abcdefghijklmnopqrst","exit_code":3,"wall_time_seconds":1})");
    CHECK(truncated
          == R"({"wall_time_seconds":1.000,"exit_code":3,"original_token_count":5,"output":"abcd…3 tokens truncated…qrst"})");
}

TEST_CASE("Async user messages render Codex's text and reject empty ones", "[exec][async_user]") {
    using core::tools::async_user_message;
    CHECK(async_user_message("send_message_to_user_async", R"({"message":"  **Blocked** on keys "})")
              .value_or("") == "**Blocked** on keys");
    CHECK(async_user_message(
              "request_user_input_async",
              R"({"questions":[{"title":"Which DB?","options":["Postgres","SQLite"]},{"title":"Name?"}]})")
              .value_or("") == "Which DB?\n- Postgres\n- SQLite\n\nName?");
    CHECK_FALSE(async_user_message("send_message_to_user_async", R"({"message":" "})").has_value());
    CHECK_FALSE(async_user_message("request_user_input_async", R"({"questions":[]})").has_value());
    CHECK(async_user_message("request_user_input_async",
                             R"({"questions":[{"title":"x","options":[""]}]})").error()
          == "options must contain at least one non-empty answer");
    CHECK(core::tools::is_direct_only_tool("request_user_input_async"));
    CHECK(core::tools::is_direct_only_tool("send_message_to_user_async"));
    CHECK_FALSE(core::tools::is_direct_only_tool("read"));
}

TEST_CASE("exec_command passes tty through", "[exec]") {
    const auto alias = core::tools::resolve_script_alias(
        "exec_command", R"({"cmd":"python3","tty":true})", "/repo");
    REQUIRE(alias.has_value());
    CHECK(alias->arguments
          == R"({"command":"python3","working_dir":"/repo","tty":true,"yield_time_ms":10000})");
    CHECK_THAT(core::tools::tool_script_description(
                   {tool("run_terminal_command", "Run.", {{"command", "string", "", true}})}),
               ContainsSubstring("  tty?: boolean;\n"));
}

#ifdef FILO_ENABLE_JAVASCRIPT
TEST_CASE("image() and generatedImage() attach images; notify() survives truncation",
          "[exec]") {
    Script script;
    const auto outcome = script.run(R"(// @exec: {"max_output_tokens": 1}
image("data:image/png;base64,iVBORw0KGgo=");
image({type: "image", data: "R0lGODlh", mimeType: "image/gif"});
generatedImage({image_url: "data:image/jpeg;base64,/9j/", output_hint: "a cat"});
text("x".repeat(100));
notify("still important");
)");
    CHECK_THAT(outcome.output, StartsWith("Script completed\n"));
    REQUIRE(outcome.images.size() == 3);
    CHECK(outcome.images[0].url == "data:image/png;base64,iVBORw0KGgo=");
    CHECK(outcome.images[0].mime_type == "image/png");
    CHECK(outcome.images[1].url == "data:image/gif;base64,R0lGODlh");
    CHECK(outcome.images[2].mime_type == "image/jpeg");
    CHECK_THAT(outcome.images[0].path, ContainsSubstring("exec script"));
    CHECK_THAT(outcome.output, ContainsSubstring("truncated"));
    CHECK_THAT(outcome.output, ContainsSubstring("\nNotify:\nstill important"));

    const auto refused = script.run(R"(
try { image("https://example.com/a.png"); } catch (e) { text(e.message); }
)");
    CHECK_THAT(refused.output, ContainsSubstring("HTTP(S) URLs are not supported"));
    CHECK(refused.images.empty());
}
#endif

TEST_CASE("Scripts find withheld tools with Codex's tool_search", "[exec][tool-search]") {
    const std::vector<core::llm::Tool> offered{tool("read", "Read a file."),
                                               tool("select_tools", "Load tools.")};
    // select_tools is a script's tool_search.
    const auto surface = core::tools::script_tool_surface(offered);
    REQUIRE(surface.size() == 3);
    CHECK(surface[2].function.name == "tool_search");
    const std::string description = core::tools::tool_script_description(offered);
    CHECK_THAT(description, ContainsSubstring("Some deferred nested tools may be omitted"));
    CHECK_THAT(description, ContainsSubstring("### `tool_search`"));
    CHECK_THAT(description, !ContainsSubstring("### `select_tools`"));
    // Without withheld tools there is nothing to find.
    CHECK_THAT(core::tools::tool_script_description({tool("read", "Read a file.")}),
               !ContainsSubstring("deferred nested tools"));

    const std::vector<core::llm::Tool> withheld{
        tool("mcp__drive__upload", "Upload a file to Google Drive.", {{"path", "string", "File.", true}}),
        tool("mcp__slack__post", "Post to Slack."),
    };
    const auto found = core::tools::script_tool_search(R"({"query":"upload to drive"})", withheld);
    CHECK_THAT(found, StartsWith(R"({"tools":[{"name":"mcp__drive__upload","description":"### `mcp__drive__upload`)"));
    CHECK_THAT(found, ContainsSubstring("declare const tools"));
    CHECK_THAT(found, !ContainsSubstring("slack"));
    CHECK(core::tools::script_tool_search(R"({"query":"weather"})", withheld) == R"({"tools":[]})");
}

TEST_CASE("Async questions map choices and free text into the dialog", "[exec][async_user]") {
    auto questions = core::tools::async_user_questions(
        R"({"questions":[{"title":"Which?","options":["One","Two"]},{"title":"Why?"}]})");
    REQUIRE(questions.has_value());
    REQUIRE(questions->size() == 2);
    CHECK((*questions)[0].question == "Which?");
    REQUIRE((*questions)[0].options.size() == 3);
    CHECK((*questions)[0].options[0].label == "One");
    CHECK((*questions)[0].options[2].accepts_free_text);
    REQUIRE((*questions)[1].options.size() == 1);
    CHECK((*questions)[1].options[0].accepts_free_text);
    CHECK_FALSE(core::tools::async_user_questions(R"({"questions":[]})").has_value());
}
