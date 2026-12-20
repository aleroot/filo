/**
 * @file test_tier1.cpp
 * @brief Unit tests for TIER 1 features:
 *   - DeleteFileTool / MoveFileTool
 *   - BudgetTracker (token accounting + cost estimation)
 *   - PermissionGate (promise-based approval)
 *   - Agent loop breaker (consecutive failure detection)
 *   - McpClientSession helpers (parse_tools_list, JSON-RPC builders)
 */

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/tools/DeleteFileTool.hpp"
#include "core/tools/MoveFileTool.hpp"
#include "core/budget/BudgetTracker.hpp"
#include "core/agent/PermissionGate.hpp"
#include "core/mcp/McpClientSession.hpp"
#include "core/llm/Models.hpp"
#include "TestSessionContext.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <thread>
#include <chrono>

using namespace core::tools;
using namespace core::budget;
using namespace core::agent;
using namespace core::mcp;

namespace fs = std::filesystem;

#define execute(...) execute(__VA_ARGS__, test_support::make_workspace_session_context())

// ============================================================================
// Helpers
// ============================================================================

static void write_file(const std::string& path, const std::string& content) {
    std::ofstream ofs(path);
    ofs << content;
}

static bool file_contains(const std::string& path, const std::string& text) {
    std::ifstream ifs(path);
    std::string content((std::istreambuf_iterator<char>(ifs)),
                         std::istreambuf_iterator<char>());
    return content.find(text) != std::string::npos;
}

// ============================================================================
// DeleteFileTool
// ============================================================================

TEST_CASE("DeleteFileTool — deletes an existing file", "[tier1][tools][delete]") {
    const std::string path = "tier1_del_test.txt";
    write_file(path, "temporary content");
    REQUIRE(fs::exists(path));

    DeleteFileTool tool;
    std::string result = tool.execute(R"({"file_path":")" + path + R"("})");

    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("\"success\":true"));
    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring(path));
    REQUIRE_FALSE(fs::exists(path));
}

TEST_CASE("DeleteFileTool — returns error for missing file", "[tier1][tools][delete]") {
    DeleteFileTool tool;
    std::string result = tool.execute(R"({"file_path":"/nonexistent/path/filo_test.txt"})");
    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("\"error\""));
}

TEST_CASE("DeleteFileTool — returns error for missing argument", "[tier1][tools][delete]") {
    DeleteFileTool tool;
    std::string result = tool.execute(R"({})");
    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("\"error\""));
}

TEST_CASE("DeleteFileTool — returns error for invalid JSON", "[tier1][tools][delete]") {
    DeleteFileTool tool;
    std::string result = tool.execute("not json");
    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("\"error\""));
}

// ============================================================================
// MoveFileTool
// ============================================================================

TEST_CASE("MoveFileTool — renames a file", "[tier1][tools][move]") {
    const std::string src = "tier1_move_src.txt";
    const std::string dst = "tier1_move_dst.txt";
    write_file(src, "move me");
    REQUIRE(fs::exists(src));

    MoveFileTool tool;
    std::string result = tool.execute(
        R"({"source":")" + src + R"(","destination":")" + dst + R"("})");

    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("\"success\":true"));
    REQUIRE_FALSE(fs::exists(src));
    REQUIRE(fs::exists(dst));
    REQUIRE(file_contains(dst, "move me"));

    fs::remove(dst);
}

TEST_CASE("MoveFileTool — returns error for missing source", "[tier1][tools][move]") {
    MoveFileTool tool;
    std::string result = tool.execute(
        R"({"source":"/no/such/file.txt","destination":"/tmp/dst.txt"})");
    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("\"error\""));
}

TEST_CASE("MoveFileTool — returns error for missing arguments", "[tier1][tools][move]") {
    MoveFileTool tool;
    REQUIRE_THAT(tool.execute(R"({"source":"x"})"),
                 Catch::Matchers::ContainsSubstring("\"error\""));
    REQUIRE_THAT(tool.execute(R"({})"),
                 Catch::Matchers::ContainsSubstring("\"error\""));
}

TEST_CASE("MoveFileTool — moves file into subdirectory", "[tier1][tools][move]") {
    const std::string src     = "tier1_move_into_subdir.txt";
    const std::string sub_dir = "tier1_subdir_move_test";
    const std::string dst     = sub_dir + "/moved.txt";

    write_file(src, "subdir target");
    fs::create_directory(sub_dir);

    MoveFileTool tool;
    std::string result = tool.execute(
        R"({"source":")" + src + R"(","destination":")" + dst + R"("})");

    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("\"success\":true"));
    REQUIRE(fs::exists(dst));
    REQUIRE_FALSE(fs::exists(src));

    fs::remove_all(sub_dir);
}

// ============================================================================
// BudgetTracker
// ============================================================================

TEST_CASE("BudgetTracker — records and accumulates usage", "[tier1][budget]") {
    // Use a fresh BudgetTracker state
    auto& bt = BudgetTracker::get_instance();
    bt.reset_session();

    core::llm::TokenUsage u1{ .prompt_tokens = 100, .completion_tokens = 50, .total_tokens = 150 };
    core::llm::TokenUsage u2{ .prompt_tokens = 200, .completion_tokens = 80, .total_tokens = 280 };

    bt.record(u1);
    bt.record(u2);

    auto total = bt.session_total();
    REQUIRE(total.prompt_tokens     == 300);
    REQUIRE(total.completion_tokens == 130);
    REQUIRE(total.total_tokens      == 430);
}

TEST_CASE("BudgetTracker — reset_session clears all counters", "[tier1][budget]") {
    auto& bt = BudgetTracker::get_instance();
    bt.record({ .prompt_tokens = 999, .completion_tokens = 999, .total_tokens = 1998 });
    bt.reset_session();

    auto total = bt.session_total();
    REQUIRE(total.prompt_tokens     == 0);
    REQUIRE(total.completion_tokens == 0);
    REQUIRE(total.total_tokens      == 0);
    REQUIRE(bt.session_cost_usd()   == 0.0);
}

TEST_CASE("BudgetTracker — cost estimation for known models", "[tier1][budget]") {
    auto& bt = BudgetTracker::get_instance();
    bt.reset_session();

    // 1M prompt tokens + 1M completion tokens with grok-code-fast-1 ($0.20 + $1.50)
    bt.record({ .prompt_tokens = 1'000'000, .completion_tokens = 1'000'000 }, "grok-code-fast-1");
    double cost = bt.session_cost_usd();
    REQUIRE(cost == Catch::Approx(1.70).epsilon(0.001));

    bt.reset_session();
}

TEST_CASE("BudgetTracker — status_string is human-readable", "[tier1][budget]") {
    auto& bt = BudgetTracker::get_instance();
    bt.reset_session();

    // Empty → empty string
    REQUIRE(bt.status_string().empty());

    // Record: 1500 prompt tokens (sent TO LLM), 750 completion tokens (received FROM LLM)
    bt.record({ .prompt_tokens = 1500, .completion_tokens = 750 });
    std::string s = bt.status_string();
    // ↑ = prompt tokens going UP to the cloud/LLM
    // ↓ = completion tokens coming DOWN from the cloud/LLM
    REQUIRE_THAT(s, Catch::Matchers::ContainsSubstring("↑1.5k"));
    REQUIRE_THAT(s, Catch::Matchers::ContainsSubstring("↓750"));

    bt.reset_session();
}

TEST_CASE("BudgetTracker — thread-safe concurrent recording", "[tier1][budget]") {
    auto& bt = BudgetTracker::get_instance();
    bt.reset_session();

    constexpr int N = 100;
    std::vector<std::thread> threads;
    threads.reserve(N);
    for (int i = 0; i < N; ++i) {
        threads.emplace_back([&bt]() {
            bt.record({ .prompt_tokens = 10, .completion_tokens = 5 });
        });
    }
    for (auto& t : threads) t.join();

    auto total = bt.session_total();
    REQUIRE(total.prompt_tokens     == N * 10);
    REQUIRE(total.completion_tokens == N * 5);

    bt.reset_session();
}

TEST_CASE("Historical image turns degrade to text-only placeholders", "[tier1][multimodal]") {
    core::llm::ChatRequest req;
    req.messages.push_back(core::llm::Message{
        .role = "user",
        .content_parts = {
            core::llm::ContentPart::make_text("Look at "),
            core::llm::ContentPart::make_image("/tmp/old.png", "image/png"),
            core::llm::ContentPart::make_text(" please."),
        },
    });
    req.messages.push_back(core::llm::Message{
        .role = "assistant",
        .content = "I see it.",
    });
    req.messages.push_back(core::llm::Message{
        .role = "user",
        .content = "Now summarize the issue in text.",
    });

    core::llm::degrade_historical_image_inputs(req);

    REQUIRE(req.messages[0].content_parts.empty());
    REQUIRE(req.messages[0].content == "Look at [Attached image: /tmp/old.png] please.");
    REQUIRE_FALSE(core::llm::request_has_image_input(req));
}

TEST_CASE("Latest user image turn is preserved during history degradation", "[tier1][multimodal]") {
    core::llm::ChatRequest req;
    req.messages.push_back(core::llm::Message{
        .role = "user",
        .content = "[Attached image: /tmp/old.png]",
        .content_parts = {
            core::llm::ContentPart::make_image("/tmp/old.png", "image/png"),
        },
    });
    req.messages.push_back(core::llm::Message{
        .role = "assistant",
        .content = "Older reply",
    });
    req.messages.push_back(core::llm::Message{
        .role = "user",
        .content = "[Attached image: /tmp/new.png]",
        .content_parts = {
            core::llm::ContentPart::make_text("Compare this one."),
            core::llm::ContentPart::make_image("/tmp/new.png", "image/png"),
        },
    });

    core::llm::degrade_historical_image_inputs(req);

    REQUIRE(req.messages[0].content_parts.empty());
    REQUIRE(core::llm::message_has_image_input(req.messages.back()));
    REQUIRE(core::llm::latest_user_message_has_image_input(req));
}

TEST_CASE("Historical video turns degrade to text-only placeholders", "[tier1][multimodal][video]") {
    core::llm::ChatRequest req;
    req.messages.push_back(core::llm::Message{
        .role = "user",
        .content_parts = {
            core::llm::ContentPart::make_text("Look at "),
            core::llm::ContentPart::make_video("/tmp/old.mp4", "video/mp4"),
            core::llm::ContentPart::make_text(" please."),
        },
    });
    req.messages.push_back(core::llm::Message{
        .role = "assistant",
        .content = "I watched it.",
    });
    req.messages.push_back(core::llm::Message{
        .role = "user",
        .content = "Now summarize the issue in text.",
    });

    core::llm::degrade_historical_media_inputs(req);

    REQUIRE(req.messages[0].content_parts.empty());
    REQUIRE(req.messages[0].content == "Look at [Attached video: /tmp/old.mp4] please.");
    REQUIRE_FALSE(core::llm::request_has_media_input(req));
}

TEST_CASE("Historical media degradation can target only video inputs", "[tier1][multimodal][video]") {
    core::llm::ChatRequest req;
    req.messages.push_back(core::llm::Message{
        .role = "user",
        .content_parts = {
            core::llm::ContentPart::make_image("/tmp/old.png", "image/png"),
        },
    });
    req.messages.push_back(core::llm::Message{
        .role = "user",
        .content_parts = {
            core::llm::ContentPart::make_video("/tmp/old.mp4", "video/mp4"),
        },
    });
    req.messages.push_back(core::llm::Message{
        .role = "user",
        .content = "Continue in text.",
    });

    core::llm::degrade_historical_video_inputs(req);

    REQUIRE(core::llm::message_has_image_input(req.messages[0]));
    REQUIRE(req.messages[1].content_parts.empty());
    REQUIRE(req.messages[1].content == "[Attached video: /tmp/old.mp4]");
}

// ============================================================================
// TokenUsage operators
// ============================================================================

TEST_CASE("TokenUsage — addition operators", "[tier1][models]") {
    core::llm::TokenUsage a{ .prompt_tokens = 100, .completion_tokens = 50,  .total_tokens = 150 };
    core::llm::TokenUsage b{ .prompt_tokens = 200, .completion_tokens = 100, .total_tokens = 300 };

    auto c = a + b;
    REQUIRE(c.prompt_tokens     == 300);
    REQUIRE(c.completion_tokens == 150);
    REQUIRE(c.total_tokens      == 450);

    a += b;
    REQUIRE(a.prompt_tokens     == 300);
    REQUIRE(a.completion_tokens == 150);
}

TEST_CASE("TokenUsage — has_data() returns correct results", "[tier1][models]") {
    core::llm::TokenUsage zero{};
    REQUIRE_FALSE(zero.has_data());

    core::llm::TokenUsage with_prompt{ .prompt_tokens = 10 };
    REQUIRE(with_prompt.has_data());
}

// ============================================================================
// rates_for_model — cost table
// ============================================================================

TEST_CASE("rates_for_model — known models return correct rates", "[tier1][budget]") {
    auto r_gpt54 = rates_for_model("gpt-5.4");
    REQUIRE(r_gpt54.input_per_m  == Catch::Approx(2.50));
    REQUIRE(r_gpt54.output_per_m == Catch::Approx(10.00));

    auto r_sol62 = rates_for_model("gpt-6.2-sol");
    REQUIRE(r_sol62.input_per_m  == Catch::Approx(2.00));
    REQUIRE(r_sol62.output_per_m == Catch::Approx(10.00));
    auto r_astra62 = rates_for_model("gpt-6.2-astra");
    REQUIRE(r_astra62.input_per_m  == Catch::Approx(8.00));
    REQUIRE(r_astra62.output_per_m == Catch::Approx(40.00));
    REQUIRE(rates_for_model("gpt-6.2").input_per_m == Catch::Approx(2.00));
    core::llm::TokenUsage short_prompt;
    short_prompt.prompt_tokens = 200'000;
    core::llm::TokenUsage long_prompt;
    long_prompt.prompt_tokens = 300'000;
    // The flat table is the short rate. A prompt past 272k uses the card.
    CHECK(estimate_usage_cost(short_prompt, "gpt-6.2-sol") == Catch::Approx(0.40));
    CHECK(estimate_usage_cost(long_prompt, "gpt-6.2-sol") == Catch::Approx(1.20));
    CHECK(estimate_usage_cost(long_prompt, "gpt-6.2-astra") == Catch::Approx(4.80));

    auto r_code = rates_for_model("grok-code-fast-1");
    REQUIRE(r_code.input_per_m  == Catch::Approx(0.20));
    REQUIRE(r_code.output_per_m == Catch::Approx(1.50));

    auto r_grok45 = rates_for_model("grok-4.5");
    REQUIRE(r_grok45.input_per_m  == Catch::Approx(2.00));
    REQUIRE(r_grok45.output_per_m == Catch::Approx(6.00));

    auto r_mini = rates_for_model("grok-3-mini");
    REQUIRE(r_mini.input_per_m  == Catch::Approx(0.30));
    REQUIRE(r_mini.output_per_m == Catch::Approx(0.50));

    auto r_fast = rates_for_model("grok-4-fast-reasoning");
    REQUIRE(r_fast.input_per_m  == Catch::Approx(0.20));
    REQUIRE(r_fast.output_per_m == Catch::Approx(0.50));

    // Claude Opus 4.8: $5.00/$25.00 per MTok
    auto r_opus = rates_for_model("claude-opus-4-8");
    REQUIRE(r_opus.input_per_m  == Catch::Approx(5.00));
    REQUIRE(r_opus.output_per_m == Catch::Approx(25.00));

    // The bare `opus` alias names Opus 5.5 (checked below), so it takes the
    // $4/$20 rate rather than the Opus 4.8 prefix rate above.
    auto r_opus_alias = rates_for_model("opus");
    REQUIRE(r_opus_alias.input_per_m  == Catch::Approx(4.00));
    REQUIRE(r_opus_alias.output_per_m == Catch::Approx(20.00));

    // Claude Opus 5.5 is $4/$20 and must not inherit the Opus 5 prefix rate.
    auto r_opus55 = rates_for_model("claude-opus-5-5");
    REQUIRE(r_opus55.input_per_m  == Catch::Approx(4.00));
    REQUIRE(r_opus55.output_per_m == Catch::Approx(20.00));
    auto r_opus55_alias = rates_for_model("opus-5.5");
    REQUIRE(r_opus55_alias.input_per_m  == Catch::Approx(4.00));
    REQUIRE(r_opus55_alias.output_per_m == Catch::Approx(20.00));
    auto r_opus5 = rates_for_model("claude-opus-5");
    REQUIRE(r_opus5.input_per_m  == Catch::Approx(5.00));
    REQUIRE(r_opus5.output_per_m == Catch::Approx(25.00));

    auto r_fable = rates_for_model("claude-fable-5");
    REQUIRE(r_fable.input_per_m  == Catch::Approx(10.00));
    REQUIRE(r_fable.output_per_m == Catch::Approx(50.00));

    // Fable 5.2 is cheaper, and the bare aliases now name it.
    for (const auto* model : {"claude-fable-5-2", "fable-5-2", "fable"}) {
        CAPTURE(model);
        const auto rates = rates_for_model(model);
        CHECK(rates.input_per_m  == Catch::Approx(8.00));
        CHECK(rates.output_per_m == Catch::Approx(40.00));
    }
    for (const auto* model : {"claude-fable-5-1", "fable-5-1"}) {
        CAPTURE(model);
        const auto rates = rates_for_model(model);
        CHECK(rates.input_per_m  == Catch::Approx(10.00));
        CHECK(rates.output_per_m == Catch::Approx(50.00));
    }

    auto r_sonnet5 = rates_for_model("claude-sonnet-5");
    REQUIRE(r_sonnet5.input_per_m  == Catch::Approx(2.00));
    REQUIRE(r_sonnet5.output_per_m == Catch::Approx(10.00));

    auto r_haiku45 = rates_for_model("claude-haiku-4-5");
    REQUIRE(r_haiku45.input_per_m  == Catch::Approx(1.00));
    REQUIRE(r_haiku45.output_per_m == Catch::Approx(5.00));

    auto r_sonnet = rates_for_model("claude-sonnet-4-6");
    REQUIRE(r_sonnet.input_per_m  == Catch::Approx(3.00));
    REQUIRE(r_sonnet.output_per_m == Catch::Approx(15.00));

    auto r_unknown = rates_for_model("some-unknown-model-xyz");
    REQUIRE(r_unknown.input_per_m  == Catch::Approx(2.00));
    REQUIRE(r_unknown.output_per_m == Catch::Approx(8.00));
}

// ============================================================================
// PermissionGate
// ============================================================================

TEST_CASE("PermissionGate — approve resolves to true", "[tier1][permission]") {
    auto& gate = PermissionGate::get_instance();

    bool result = false;
    std::thread worker([&]() {
        result = gate.request("write_file", R"({"file_path":"test.cpp"})");
    });

    // Give the worker a moment to block on the promise
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    REQUIRE(gate.has_pending());

    gate.resolve(true);
    worker.join();
    REQUIRE(result == true);
}

TEST_CASE("PermissionGate — deny resolves to false", "[tier1][permission]") {
    auto& gate = PermissionGate::get_instance();

    bool result = true;
    std::thread worker([&]() {
        result = gate.request("run_terminal_command", R"({"command":"rm -rf /"})");
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    REQUIRE(gate.has_pending());

    auto peeked = gate.peek_pending();
    REQUIRE(peeked.has_value());
    REQUIRE(peeked->tool_name == "run_terminal_command");

    gate.resolve(false);
    worker.join();
    REQUIRE(result == false);
}

TEST_CASE("PermissionGate — args_preview is truncated at 300 chars", "[tier1][permission]") {
    auto& gate = PermissionGate::get_instance();

    std::string long_args(500, 'x');
    std::thread worker([&]() {
        [[maybe_unused]] const bool ignored = gate.request("write_file", long_args);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    REQUIRE(gate.has_pending());

    auto peeked = gate.peek_pending();
    REQUIRE(peeked.has_value());
    REQUIRE(peeked->args_preview.size() <= 304);  // 300 + "…"

    gate.resolve(false);
    worker.join();
}

// ============================================================================
// make_allow_key / make_allow_label helpers
// ============================================================================

#include "tui/Conversation.hpp"

TEST_CASE("make_allow_key — run_terminal_command extracts first word", "[tier1][permission][allowkey]") {
    using tui::make_allow_key;
    CHECK(make_allow_key("run_terminal_command", R"({"command":"git status --porcelain"})")
          == "run_terminal_command:git");
    CHECK(make_allow_key("run_terminal_command", R"({"command":"npm run build"})")
          == "run_terminal_command:npm");
    CHECK(make_allow_key("run_terminal_command", R"({"command":"python3 script.py","working_dir":"/tmp"})")
          == "run_terminal_command:python3");
}

TEST_CASE("make_allow_key — run_terminal_command single-word command", "[tier1][permission][allowkey]") {
    using tui::make_allow_key;
    CHECK(make_allow_key("run_terminal_command", R"({"command":"ls"})")
          == "run_terminal_command:ls");
}

TEST_CASE("make_allow_key — file tools key on tool name", "[tier1][permission][allowkey]") {
    using tui::make_allow_key;
    CHECK(make_allow_key("write_file",    R"({"file_path":"a.txt","content":"x"})") == "write_file");
    CHECK(make_allow_key("apply_patch",   R"({"patch":"---"})") == "apply_patch");
    CHECK(make_allow_key("replace",       R"({"file_path":"a.txt"})") == "replace");
    CHECK(make_allow_key("delete_file",   R"({"path":"a.txt"})") == "delete_file");
    CHECK(make_allow_key("move_file",     R"({"source_path":"a","destination_path":"b"})") == "move_file");
}

TEST_CASE("make_allow_key — unknown tool passthrough", "[tier1][permission][allowkey]") {
    using tui::make_allow_key;
    CHECK(make_allow_key("custom_tool", R"({})") == "custom_tool");
}

TEST_CASE("make_allow_label — run_terminal_command shows program name", "[tier1][permission][allowlabel]") {
    using tui::make_allow_label;
    CHECK(make_allow_label("run_terminal_command", R"({"command":"git status"})") == "'git' commands");
    CHECK(make_allow_label("run_terminal_command", R"({"command":"make all"})") == "'make' commands");
}

TEST_CASE("make_allow_label — file tools have descriptive labels", "[tier1][permission][allowlabel]") {
    using tui::make_allow_label;
    CHECK(make_allow_label("write_file",     "{}") == "file modifications");
    CHECK(make_allow_label("apply_patch",    "{}") == "file modifications");
    CHECK(make_allow_label("replace",        "{}") == "file modifications");
    CHECK(make_allow_label("replace_in_file","{}") == "file modifications");
    CHECK(make_allow_label("delete_file",    "{}") == "file deletions");
    CHECK(make_allow_label("move_file",      "{}") == "file moves");
}

// ============================================================================
// needs_permission helper
// ============================================================================

TEST_CASE("needs_permission — dangerous tools identified correctly", "[tier1][permission]") {
    REQUIRE(needs_permission("write_file"));
    REQUIRE(needs_permission("apply_patch"));
    REQUIRE(needs_permission("run_terminal_command"));
    REQUIRE(needs_permission("replace"));
    REQUIRE(needs_permission("replace_in_file"));
    REQUIRE(needs_permission("search_replace"));
    REQUIRE(needs_permission("delete_file"));
    REQUIRE(needs_permission("move_file"));

    REQUIRE_FALSE(needs_permission("read"));
    REQUIRE_FALSE(needs_permission("list_directory"));
    REQUIRE_FALSE(needs_permission("grep_search"));
    REQUIRE_FALSE(needs_permission("file_search"));
    REQUIRE_FALSE(needs_permission("get_time"));
}

// ============================================================================
// MCP: parse_tools_list
// ============================================================================

TEST_CASE("parse_tools_list — parses a simple tools/list response", "[tier1][mcp]") {
    constexpr std::string_view json = R"({
        "tools": [
            {
                "name": "read",
                "title": "Read File",
                "description": "Read a file from the filesystem.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "The file path to read."
                        }
                    },
                    "required": ["path"]
                },
                "outputSchema": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string"}
                    },
                    "required": ["content"]
                },
                "annotations": {
                    "readOnlyHint": true,
                    "idempotentHint": true
                }
            },
            {
                "name": "list_directory",
                "description": "List directory contents.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path":      {"type": "string", "description": "Dir path."},
                        "recursive": {"type": "boolean", "description": "Recurse?"}
                    },
                    "required": ["path"]
                }
            }
        ]
    })";

    auto tools = parse_tools_list(json);
    REQUIRE(tools.size() == 2);

    REQUIRE(tools[0].name == "read");
    REQUIRE(tools[0].title == "Read File");
    REQUIRE_THAT(tools[0].description, Catch::Matchers::ContainsSubstring("Read a file"));
    REQUIRE_THAT(tools[0].input_schema, Catch::Matchers::ContainsSubstring(R"("properties")"));
    REQUIRE_THAT(tools[0].output_schema, Catch::Matchers::ContainsSubstring(R"("content")"));
    REQUIRE(tools[0].annotations.read_only_hint == true);
    REQUIRE(tools[0].annotations.idempotent_hint == true);
    REQUIRE(tools[0].parameters.size() == 1);
    REQUIRE(tools[0].parameters[0].name == "path");
    REQUIRE(tools[0].parameters[0].required == true);
    REQUIRE_THAT(tools[0].parameters[0].schema, Catch::Matchers::ContainsSubstring(R"("type":"string")"));

    REQUIRE(tools[1].name == "list_directory");
    REQUIRE(tools[1].parameters.size() == 2);
    // "path" is required, "recursive" is not
    const auto& params = tools[1].parameters;
    auto path_it = std::ranges::find_if(params, [](const auto& p){ return p.name == "path"; });
    auto rec_it  = std::ranges::find_if(params, [](const auto& p){ return p.name == "recursive"; });
    REQUIRE(path_it != params.end());
    REQUIRE(rec_it  != params.end());
    REQUIRE(path_it->required == true);
    REQUIRE(rec_it->required  == false);
}

TEST_CASE("parse_tools_list preserves array item schemas", "[tier1][mcp]") {
    constexpr std::string_view json = R"({
        "tools": [
            {
                "name": "search_replace",
                "description": "Apply multiple edits.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "edits": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "oldText": {"type": "string"},
                                    "newText": {"type": "string"}
                                },
                                "required": ["oldText", "newText"]
                            }
                        }
                    },
                    "required": ["edits"]
                }
            }
        ]
    })";

    auto tools = parse_tools_list(json);
    REQUIRE(tools.size() == 1);
    REQUIRE(tools[0].parameters.size() == 1);
    REQUIRE(tools[0].parameters[0].name == "edits");
    REQUIRE(tools[0].parameters[0].type == "array");
    REQUIRE_THAT(tools[0].parameters[0].items_schema, Catch::Matchers::ContainsSubstring("oldText"));
    REQUIRE_THAT(tools[0].parameters[0].schema, Catch::Matchers::ContainsSubstring(R"("items")"));
}

TEST_CASE("parse_tools_list — returns empty vector on malformed JSON", "[tier1][mcp]") {
    REQUIRE(parse_tools_list("not json").empty());
    REQUIRE(parse_tools_list(R"({})").empty());
    REQUIRE(parse_tools_list(R"({"tools":[]})").empty());
}

TEST_CASE("parse_tools_list — skips tools without a name", "[tier1][mcp]") {
    constexpr std::string_view json = R"({
        "tools": [
            {"description": "no name here", "inputSchema": {}},
            {"name": "valid_tool", "description": "has a name", "inputSchema": {}}
        ]
    })";
    auto tools = parse_tools_list(json);
    REQUIRE(tools.size() == 1);
    REQUIRE(tools[0].name == "valid_tool");
}

TEST_CASE("parse_resources_list parses concrete resources", "[tier1][mcp]") {
    constexpr std::string_view json = R"({
        "resources": [
            {
                "uri": "file:///project/README.md",
                "name": "README.md",
                "title": "Project README",
                "description": "Main project documentation",
                "mimeType": "text/markdown"
            },
            {
                "uri": "db://schema/users",
                "name": "users",
                "description": "User table schema"
            }
        ]
    })";

    auto resources = parse_resources_list(json);
    REQUIRE(resources.size() == 2);
    REQUIRE(resources[0].uri == "file:///project/README.md");
    REQUIRE(resources[0].name == "README.md");
    REQUIRE(resources[0].title == "Project README");
    REQUIRE(resources[0].mime_type == "text/markdown");
    REQUIRE(resources[1].uri == "db://schema/users");
    REQUIRE(resources[1].name == "users");
    REQUIRE(resources[1].mime_type.empty());
}

TEST_CASE("parse_resource_templates_list parses templates", "[tier1][mcp]") {
    constexpr std::string_view json = R"({
        "resourceTemplates": [
            {
                "uriTemplate": "file:///{path}",
                "name": "Project Files",
                "description": "Browse project files",
                "mimeType": "application/octet-stream"
            }
        ]
    })";

    auto templates = parse_resource_templates_list(json);
    REQUIRE(templates.size() == 1);
    REQUIRE(templates[0].uri_template == "file:///{path}");
    REQUIRE(templates[0].name == "Project Files");
    REQUIRE(templates[0].description == "Browse project files");
    REQUIRE(templates[0].mime_type == "application/octet-stream");
}

TEST_CASE("parse_prompts_list parses prompt metadata and arguments", "[tier1][mcp]") {
    constexpr std::string_view json = R"({
        "prompts": [
            {
                "name": "code_review",
                "title": "Code Review",
                "description": "Review source code",
                "arguments": [
                    {
                        "name": "code",
                        "title": "Code",
                        "description": "Source to review",
                        "required": true
                    },
                    {
                        "name": "focus",
                        "description": "Optional focus area"
                    }
                ]
            }
        ]
    })";

    auto prompts = parse_prompts_list(json);
    REQUIRE(prompts.size() == 1);
    REQUIRE(prompts[0].name == "code_review");
    REQUIRE(prompts[0].title == "Code Review");
    REQUIRE(prompts[0].arguments.size() == 2);
    REQUIRE(prompts[0].arguments[0].name == "code");
    REQUIRE(prompts[0].arguments[0].required);
    REQUIRE(prompts[0].arguments[1].name == "focus");
    REQUIRE_FALSE(prompts[0].arguments[1].required);
}
