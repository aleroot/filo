#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/config/ConfigManager.hpp"
#include "core/mcp/McpClientSession.hpp"
#include "core/mcp/McpOAuth.hpp"
#include "core/mcp/McpSamplingBridge.hpp"
#include "core/tools/ToolResultMedia.hpp"
#include "core/utils/JsonValue.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <format>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <signal.h>
#include <sys/types.h>
#include <unistd.h>

using namespace Catch::Matchers;

namespace {

struct IgnoreSigpipeInTests {
    IgnoreSigpipeInTests() { ::signal(SIGPIPE, SIG_IGN); }
} g_ignore_sigpipe_in_tests;

class TempScript {
public:
    TempScript(std::string_view prefix, std::string_view content) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path_ = std::filesystem::temp_directory_path()
              / std::format("{}_{}_{}.sh", prefix, static_cast<long long>(::getpid()), stamp);

        std::ofstream out(path_);
        out << content;
        out.close();

        std::filesystem::permissions(
            path_,
            std::filesystem::perms::owner_read
                | std::filesystem::perms::owner_write
                | std::filesystem::perms::owner_exec,
            std::filesystem::perm_options::replace);
    }

    ~TempScript() {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }

    [[nodiscard]] const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

[[nodiscard]] core::config::McpServerConfig make_stdio_server_config(
    const std::filesystem::path& script_path) {
    core::config::McpServerConfig config;
    config.name = "mock-stdio";
    config.transport = "stdio";
    config.command = script_path.string();
    return config;
}

class MockSamplingProvider final : public core::llm::LLMProvider {
public:
    using StreamHandler = std::function<void(
        const core::llm::ChatRequest&,
        const std::function<void(const core::llm::StreamChunk&)>&)>;

    explicit MockSamplingProvider(StreamHandler handler, std::string last_model = "mock-model")
        : handler_(std::move(handler))
        , last_model_(std::move(last_model)) {}

    void stream_response(const core::llm::ChatRequest& request,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        handler_(request, callback);
    }

    [[nodiscard]] std::string get_last_model() const override {
        return last_model_;
    }

private:
    StreamHandler handler_;
    std::string last_model_;
};

} // namespace

TEST_CASE("StdioMcpSession initialize and call_tool round-trip", "[mcp][client][stdio]") {
    const TempScript script(
        "filo_mcp_stdio_roundtrip",
        R"SH(#!/bin/sh
set -eu
while IFS= read -r line; do
  [ -n "$line" ] || continue
  id=$(printf '%s\n' "$line" | sed -n 's/.*"id"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p')
  [ -n "$id" ] || continue
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-11-25","capabilities":{}}}\n' "$id"
      ;;
    *'"method":"tools/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"echo","description":"echo tool","inputSchema":{"type":"object","properties":{"message":{"type":"string"}},"required":["message"]}}]}}\n' "$id"
      ;;
    *'"method":"tools/call"'*)
      msg=$(printf '%s\n' "$line" | sed -n 's/.*"message"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
      [ -n "$msg" ] || msg=ok
      printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"%s"}],"isError":false}}\n' "$id" "$msg"
      ;;
    *)
      printf '{"jsonrpc":"2.0","id":%s,"result":{}}\n' "$id"
      ;;
  esac
done
)SH");

    core::mcp::StdioMcpSession session(make_stdio_server_config(script.path()));
    const auto tools = session.initialize();
    REQUIRE(tools.size() == 1);
    REQUIRE(tools.front().name == "echo");

    const auto result = session.call_tool("echo", R"({"message":"hello_stdio"})");
    REQUIRE_THAT(result, ContainsSubstring(R"("result":"hello_stdio")"));
}

TEST_CASE("An MCP tool's image and audio reach the result message as media",
          "[mcp][client][stdio][audio][media]") {
    const TempScript script(
        "filo_mcp_stdio_media",
        R"SH(#!/bin/sh
set -eu
while IFS= read -r line; do
  [ -n "$line" ] || continue
  id=$(printf '%s\n' "$line" | sed -n 's/.*"id"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p')
  [ -n "$id" ] || continue
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-11-25","capabilities":{}}}\n' "$id"
      ;;
    *'"method":"tools/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"snap","description":"snap","inputSchema":{"type":"object"}}]}}\n' "$id"
      ;;
    *'"method":"tools/call"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"took it"},{"type":"image","data":"iVBORw0KGgo=","mimeType":"image/png"},{"type":"audio","data":"UklGRg==","mimeType":"audio/wav"}],"isError":false}}\n' "$id"
      ;;
    *)
      printf '{"jsonrpc":"2.0","id":%s,"result":{}}\n' "$id"
      ;;
  esac
done
)SH");

    core::mcp::StdioMcpSession session(make_stdio_server_config(script.path()));
    REQUIRE(session.initialize().size() == 1);
    auto result = session.call_tool("snap", "{}");
    CHECK_THAT(result, ContainsSubstring(R"("result":"took it")"));
    // An exec script reads the blocks as MCP content.
    CHECK_THAT(result, ContainsSubstring(R"({"type":"image","data":"iVBORw0KGgo=","mimeType":"image/png"})"));

    const auto parts = core::tools::take_result_media(result, "snap");
    REQUIRE(parts.size() == 2);
    CHECK(parts[0].type == core::llm::ContentPartType::Image);
    CHECK(parts[0].url == "data:image/png;base64,iVBORw0KGgo=");
    CHECK(parts[0].path == "image 1 returned by snap");
    CHECK(parts[1].type == core::llm::ContentPartType::Audio);
    CHECK(parts[1].url == "data:audio/wav;base64,UklGRg==");
    CHECK(parts[1].mime_type == "audio/wav");
    // The history keeps the text, not the bytes.
    CHECK(result == R"({"result":"took it"})");
}

TEST_CASE("A text-only MCP result carries no media", "[mcp][media]") {
    std::string result = R"({"result":"plain"})";
    CHECK(core::tools::take_result_media(result, "echo").empty());
    CHECK(result == R"({"result":"plain"})");

    // A built-in result whose `content` is text is left alone.
    result = R"({"content":"a file body"})";
    CHECK(core::tools::take_result_media(result, "web_fetch").empty());
    CHECK(result == R"({"content":"a file body"})");

    // So is an image object that only names its picture.
    result = R"({"content":[{"type":"image","url":"https://example.com/a.png","caption":"diagram"}]})";
    const auto before = result;
    CHECK(core::tools::take_result_media(result, "search").empty());
    CHECK(core::utils::JsonValue::parse(result) == core::utils::JsonValue::parse(before));
}

TEST_CASE("A media block that is not what it claims leaves a note", "[mcp][media]") {
    std::string result =
        R"({"result":"x","content":[{"type":"image","data":"aGk=","mimeType":"text/plain"}]})";
    CHECK(core::tools::take_result_media(result, "snap").empty());
    CHECK(result
          == R"({"result":"x","content":[{"type":"text","text":"<image content omitted because its media type is not an image>"}]})");
}

TEST_CASE("Tool media a model cannot take is replaced by a note", "[mcp][media][audio]") {
    using core::llm::ContentPart;
    using core::llm::Message;
    core::llm::ChatRequest req;
    Message tool{.role = "tool", .content = R"({"result":"took it"})", .tool_call_id = "call_1"};
    tool.content_parts = {ContentPart::make_image_url("data:image/png;base64,iVBORw0KGgo="),
                          ContentPart::make_audio_url("data:audio/wav;base64,UklGRg==")};
    req.messages = {Message{.role = "user", .content = "snap it"},
                    Message{.role = "assistant"}, tool};

    // A vision model without audio input keeps the picture only.
    core::llm::degrade_historical_media_inputs(req, {.images = false, .videos = true, .audio = true});
    const auto& degraded = req.messages.back();
    REQUIRE(degraded.content_parts.size() == 1);
    CHECK(degraded.content_parts[0].type == core::llm::ContentPartType::Image);
    CHECK(degraded.content
          == "{\"result\":\"took it\"}\n<audio content omitted because you do not support audio input>");
}

TEST_CASE("StdioMcpSession handles large single-line responses", "[mcp][client][stdio]") {
    const TempScript script(
        "filo_mcp_stdio_large",
        R"SH(#!/bin/sh
set -eu
while IFS= read -r line; do
  [ -n "$line" ] || continue
  id=$(printf '%s\n' "$line" | sed -n 's/.*"id"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p')
  [ -n "$id" ] || continue
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-11-25"}}\n' "$id"
      ;;
    *'"method":"tools/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"echo","description":"echo tool","inputSchema":{"type":"object","properties":{"message":{"type":"string"}},"required":["message"]}}]}}\n' "$id"
      ;;
    *'"method":"tools/call"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"' "$id"
      i=0
      while [ "$i" -lt 12000 ]; do
        printf 'x'
        i=$((i + 1))
      done
      printf '"}],"isError":false}}\n'
      ;;
    *)
      printf '{"jsonrpc":"2.0","id":%s,"result":{}}\n' "$id"
      ;;
  esac
done
)SH");

    core::mcp::StdioMcpSession session(make_stdio_server_config(script.path()));
    [[maybe_unused]] const auto tools = session.initialize();
    const auto result = session.call_tool("echo", R"({"message":"large"})");

    REQUIRE_THAT(result, ContainsSubstring(R"("result":")"));
    const auto x_count = static_cast<std::size_t>(std::count(result.begin(), result.end(), 'x'));
    REQUIRE(x_count >= 12000);
}

TEST_CASE("StdioMcpSession fails fast when child exits before reply", "[mcp][client][stdio]") {
    const TempScript script(
        "filo_mcp_stdio_exit_early",
        R"SH(#!/bin/sh
IFS= read -r _ || exit 0
exit 0
)SH");

    core::mcp::StdioMcpSession session(make_stdio_server_config(script.path()));
    REQUIRE_THROWS_WITH(session.initialize(),
                        ContainsSubstring("MCP: read_fd closed unexpectedly"));
}

TEST_CASE("StdioMcpSession times out hung requests and sends cancellation",
          "[mcp][client][stdio][timeout]") {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto cancel_log = std::filesystem::temp_directory_path()
                          / std::format(
                              "filo_mcp_cancel_{}_{}.json",
                              static_cast<long long>(::getpid()),
                              stamp);

    const TempScript script(
        "filo_mcp_stdio_timeout",
        R"SH(#!/bin/sh
set -eu
log="$1"
while IFS= read -r line; do
  [ -n "$line" ] || continue
  case "$line" in
    *'"method":"initialize"'*)
      # Simulate a hung MCP server by never replying to initialize.
      ;;
    *'"method":"notifications/cancelled"'*)
      printf '%s\n' "$line" > "$log"
      exit 0
      ;;
  esac
done
)SH");

    auto config = make_stdio_server_config(script.path());
    config.args.push_back(cancel_log.string());

    core::mcp::StdioMcpSession session(config, {}, std::chrono::milliseconds(50));
    REQUIRE_THROWS_WITH(session.initialize(), ContainsSubstring("timed out"));

    for (int i = 0; i < 80; ++i) {
        std::error_code size_ec;
        if (std::filesystem::exists(cancel_log)
            && std::filesystem::file_size(cancel_log, size_ec) > 0
            && !size_ec) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }

    std::ifstream in(cancel_log);
    std::string logged;
    std::getline(in, logged);
    std::error_code ec;
    std::filesystem::remove(cancel_log, ec);

    REQUIRE_THAT(logged, ContainsSubstring(R"("method":"notifications/cancelled")"));
    REQUIRE_THAT(logged, ContainsSubstring(R"("requestId":1)"));
    REQUIRE_THAT(logged, ContainsSubstring("timed out waiting for MCP method"));
}

TEST_CASE("StdioMcpSession supports resources and prompts", "[mcp][client][stdio]") {
    const TempScript script(
        "filo_mcp_stdio_features",
        R"SH(#!/bin/sh
set -eu
while IFS= read -r line; do
  [ -n "$line" ] || continue
  id=$(printf '%s\n' "$line" | sed -n 's/.*"id"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p')
  [ -n "$id" ] || continue
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-11-25","capabilities":{"tools":{},"resources":{},"prompts":{}}}}\n' "$id"
      ;;
    *'"method":"tools/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[]}}\n' "$id"
      ;;
    *'"method":"resources/list"'*)
      case "$line" in
        *'"cursor":"page2"'*)
          printf '{"jsonrpc":"2.0","id":%s,"result":{"resources":[{"uri":"file:///second.txt","name":"second.txt"}]}}\n' "$id"
          ;;
        *)
          printf '{"jsonrpc":"2.0","id":%s,"result":{"resources":[{"uri":"file:///first.txt","name":"first.txt","mimeType":"text/plain"}],"nextCursor":"page2"}}\n' "$id"
          ;;
      esac
      ;;
    *'"method":"resources/templates/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"resourceTemplates":[{"uriTemplate":"file:///{path}","name":"Project Files","mimeType":"application/octet-stream"}]}}\n' "$id"
      ;;
    *'"method":"resources/read"'*)
      uri=$(printf '%s\n' "$line" | sed -n 's/.*"uri"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
      [ -n "$uri" ] || uri="unknown://uri"
      printf '{"jsonrpc":"2.0","id":%s,"result":{"contents":[{"uri":"%s","mimeType":"text/plain","text":"content for %s"}]}}\n' "$id" "$uri" "$uri"
      ;;
    *'"method":"prompts/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"prompts":[{"name":"review","description":"Review code","arguments":[{"name":"code","required":true}]}]}}\n' "$id"
      ;;
    *'"method":"prompts/get"'*)
      name=$(printf '%s\n' "$line" | sed -n 's/.*"name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
      [ -n "$name" ] || name="unknown"
      printf '{"jsonrpc":"2.0","id":%s,"result":{"messages":[{"role":"user","content":{"type":"text","text":"Prompt:%s"}}]}}\n' "$id" "$name"
      ;;
    *)
      printf '{"jsonrpc":"2.0","id":%s,"result":{}}\n' "$id"
      ;;
  esac
done
)SH");

    core::mcp::StdioMcpSession session(make_stdio_server_config(script.path()));
    const auto tools = session.initialize();
    REQUIRE(tools.empty());
    REQUIRE(session.supports_resources());
    REQUIRE(session.supports_prompts());

    const auto resources = session.list_resources();
    REQUIRE(resources.size() == 2);
    REQUIRE(resources[0].uri == "file:///first.txt");
    REQUIRE(resources[1].uri == "file:///second.txt");

    const auto templates = session.list_resource_templates();
    REQUIRE(templates.size() == 1);
    REQUIRE(templates[0].uri_template == "file:///{path}");

    const auto resource_read = session.read_resource("file:///first.txt");
    REQUIRE_THAT(resource_read, ContainsSubstring("content for file:///first.txt"));

    const auto prompts = session.list_prompts();
    REQUIRE(prompts.size() == 1);
    REQUIRE(prompts[0].name == "review");
    REQUIRE(prompts[0].arguments.size() == 1);
    REQUIRE(prompts[0].arguments[0].name == "code");
    REQUIRE(prompts[0].arguments[0].required);

    const auto prompt = session.get_prompt("review", R"({"code":"int x = 1;"})");
    REQUIRE_THAT(prompt, ContainsSubstring("Prompt:review"));
}

TEST_CASE("StdioMcpSession handles server sampling/createMessage requests",
          "[mcp][client][stdio][sampling]") {
    const TempScript script(
        "filo_mcp_stdio_sampling",
        R"SH(#!/bin/sh
set -eu
while IFS= read -r line; do
  [ -n "$line" ] || continue
  id=$(printf '%s\n' "$line" | sed -n 's/.*"id"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p')
  [ -n "$id" ] || continue
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-11-25","capabilities":{"tools":{}}}}\n' "$id"
      ;;
    *'"method":"tools/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"needs_sampling","description":"Tool that triggers sampling","inputSchema":{"type":"object","properties":{}}}]}}\n' "$id"
      ;;
    *'"method":"tools/call"'*)
      call_id="$id"
      printf '{"jsonrpc":"2.0","id":777,"method":"sampling/createMessage","params":{"messages":[{"role":"user","content":{"type":"text","text":"hello"}}],"maxTokens":16}}\n'
      IFS= read -r sampling_response || exit 1
      sampled=$(printf '%s\n' "$sampling_response" | sed -n 's/.*"text"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
      [ -n "$sampled" ] || sampled="missing"
      printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"sampled=%s"}],"isError":false}}\n' "$call_id" "$sampled"
      ;;
    *)
      printf '{"jsonrpc":"2.0","id":%s,"result":{}}\n' "$id"
      ;;
  esac
done
)SH");

    bool sampling_called = false;
    std::string sampling_server;
    std::string sampling_params;
    core::mcp::StdioMcpSession session(
        make_stdio_server_config(script.path()),
        [&](std::string_view server_name, std::string_view params_json) {
            sampling_called = true;
            sampling_server = std::string(server_name);
            sampling_params = std::string(params_json);
            return R"({"role":"assistant","content":{"type":"text","text":"from_sampling"},"model":"mock-model","stopReason":"endTurn"})";
        });

    [[maybe_unused]] const auto tools = session.initialize();
    const auto result = session.call_tool("needs_sampling", "{}");

    REQUIRE(sampling_called);
    REQUIRE(sampling_server == "mock-stdio");
    REQUIRE_THAT(sampling_params, ContainsSubstring(R"("messages")"));
    REQUIRE_THAT(result, ContainsSubstring(R"("result":"sampled=from_sampling")"));
}

TEST_CASE("StdioMcpSession probes tools/list when tools capability is omitted",
          "[mcp][client][stdio][capabilities]") {
    const TempScript script(
        "filo_mcp_stdio_tools_probe",
        R"SH(#!/bin/sh
set -eu
while IFS= read -r line; do
  [ -n "$line" ] || continue
  id=$(printf '%s\n' "$line" | sed -n 's/.*"id"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p')
  [ -n "$id" ] || continue
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-11-25","capabilities":{"resources":{}}}}\n' "$id"
      ;;
    *'"method":"tools/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"echo","description":"Echo","inputSchema":{"type":"object","properties":{}}}]}}\n' "$id"
      ;;
    *'"method":"tools/call"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"probe_ok"}],"isError":false}}\n' "$id"
      ;;
    *)
      printf '{"jsonrpc":"2.0","id":%s,"result":{}}\n' "$id"
      ;;
  esac
done
)SH");

    core::mcp::StdioMcpSession session(make_stdio_server_config(script.path()));
    const auto tools = session.initialize();
    REQUIRE(tools.size() == 1);
    REQUIRE(tools[0].name == "echo");
    REQUIRE(session.supports_resources());

    const auto result = session.call_tool("echo", "{}");
    REQUIRE_THAT(result, ContainsSubstring(R"("result":"probe_ok")"));
}

TEST_CASE("StdioMcpSession keeps resources when tools/list is unavailable",
          "[mcp][client][stdio][capabilities]") {
    const TempScript script(
        "filo_mcp_stdio_no_tools",
        R"SH(#!/bin/sh
set -eu
while IFS= read -r line; do
  [ -n "$line" ] || continue
  id=$(printf '%s\n' "$line" | sed -n 's/.*"id"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p')
  [ -n "$id" ] || continue
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-11-25","capabilities":{"resources":{}}}}\n' "$id"
      ;;
    *'"method":"tools/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32601,"message":"Method not found"}}\n' "$id"
      ;;
    *'"method":"resources/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"resources":[{"uri":"file:///doc.txt","name":"doc.txt"}]}}\n' "$id"
      ;;
    *)
      printf '{"jsonrpc":"2.0","id":%s,"result":{}}\n' "$id"
      ;;
  esac
done
)SH");

    core::mcp::StdioMcpSession session(make_stdio_server_config(script.path()));
    const auto tools = session.initialize();
    REQUIRE(tools.empty());
    REQUIRE(session.supports_resources());

    const auto resources = session.list_resources();
    REQUIRE(resources.size() == 1);
    REQUIRE(resources[0].uri == "file:///doc.txt");

    REQUIRE_THROWS_WITH(session.call_tool("echo", "{}"),
                        ContainsSubstring("does not advertise tools capability"));
}

TEST_CASE("McpSamplingBridge keeps text alongside tool_use blocks",
          "[mcp][sampling][bridge]") {
    auto provider = std::make_shared<MockSamplingProvider>(
        [](const core::llm::ChatRequest&,
           const std::function<void(const core::llm::StreamChunk&)>& callback) {
            callback(core::llm::StreamChunk::make_content("Need to check one thing."));

            core::llm::ToolCall tool_call;
            tool_call.id = "call_1";
            tool_call.function.name = "lookup";
            tool_call.function.arguments = R"({"query":"status"})";
            callback(core::llm::StreamChunk::make_tools({tool_call}));
            callback(core::llm::StreamChunk::make_final());
        },
        "bridge-model");

    core::mcp::McpSamplingBridge bridge(provider, "bridge-model");
    const auto result = bridge.create_message(
        "mock-server",
        R"({"messages":[{"role":"user","content":{"type":"text","text":"hello"}}]})");

    REQUIRE_THAT(result, ContainsSubstring(R"("type":"text")"));
    REQUIRE_THAT(result, ContainsSubstring(R"("Need to check one thing.")"));
    REQUIRE_THAT(result, ContainsSubstring(R"("type":"tool_use")"));
    REQUIRE_THAT(result, ContainsSubstring(R"("stopReason":"toolUse")"));
}

TEST_CASE("McpSamplingBridge can switch provider/model backend",
          "[mcp][sampling][bridge]") {
    auto provider_a = std::make_shared<MockSamplingProvider>(
        [](const core::llm::ChatRequest& request,
           const std::function<void(const core::llm::StreamChunk&)>& callback) {
            REQUIRE(request.model == "model-a");
            callback(core::llm::StreamChunk::make_content("from_a"));
            callback(core::llm::StreamChunk::make_final());
        },
        "model-a");

    auto provider_b = std::make_shared<MockSamplingProvider>(
        [](const core::llm::ChatRequest& request,
           const std::function<void(const core::llm::StreamChunk&)>& callback) {
            REQUIRE(request.model == "model-b");
            callback(core::llm::StreamChunk::make_content("from_b"));
            callback(core::llm::StreamChunk::make_final());
        },
        "model-b");

    core::mcp::McpSamplingBridge bridge(provider_a, "model-a");

    const auto first = bridge.create_message(
        "mock-server",
        R"({"messages":[{"role":"user","content":{"type":"text","text":"hello"}}]})");
    REQUIRE_THAT(first, ContainsSubstring(R"("text":"from_a")"));
    REQUIRE_THAT(first, ContainsSubstring(R"("model":"model-a")"));

    bridge.set_backend(provider_b, "model-b");
    const auto second = bridge.create_message(
        "mock-server",
        R"({"messages":[{"role":"user","content":{"type":"text","text":"hello"}}]})");
    REQUIRE_THAT(second, ContainsSubstring(R"("text":"from_b")"));
    REQUIRE_THAT(second, ContainsSubstring(R"("model":"model-b")"));
}

TEST_CASE("Switching the sampling backend does not wait for a request in flight",
          "[mcp][sampling][bridge][regression]") {
    // The UI thread switches the backend at every thread-tab switch; it used
    // to wait for the whole sampling request holding the bridge's lock.
    std::promise<void> entered;
    std::promise<void> release;
    auto released = release.get_future().share();
    auto slow = std::make_shared<MockSamplingProvider>(
        [&entered, released](const core::llm::ChatRequest&,
                             const std::function<void(const core::llm::StreamChunk&)>& callback) {
            entered.set_value();
            released.wait();
            callback(core::llm::StreamChunk::make_content("from_slow"));
            callback(core::llm::StreamChunk::make_final());
        },
        "model-slow");
    auto next = std::make_shared<MockSamplingProvider>(
        [](const core::llm::ChatRequest&,
           const std::function<void(const core::llm::StreamChunk&)>& callback) {
            callback(core::llm::StreamChunk::make_content("from_next"));
            callback(core::llm::StreamChunk::make_final());
        },
        "model-next");
    core::mcp::McpSamplingBridge bridge(slow, "model-slow");
    constexpr std::string_view params =
        R"({"messages":[{"role":"user","content":{"type":"text","text":"hello"}}]})";

    std::string in_flight;
    std::thread request([&] { in_flight = bridge.create_message("mock-server", params); });
    entered.get_future().wait();
    auto switched = std::async(std::launch::async, [&] { bridge.set_backend(next, "model-next"); });
    const bool switched_while_busy =
        switched.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    release.set_value();
    request.join();
    switched.wait();

    REQUIRE(switched_while_busy);
    // The request in flight finishes on the backend it started with.
    REQUIRE_THAT(in_flight, ContainsSubstring(R"("text":"from_slow")"));
    const auto after = bridge.create_message("mock-server", params);
    REQUIRE_THAT(after, ContainsSubstring(R"("text":"from_next")"));
}

TEST_CASE("normalize_streamable_http_response_body accepts JSON and SSE",
          "[mcp][client][http][streamable]") {
    const std::string json = R"({"jsonrpc":"2.0","id":1,"result":{"ok":true}})";
    CHECK(core::mcp::normalize_streamable_http_response_body(json) == json);

    const std::string sse =
        "event: message\n"
        "data: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{\"progress\":1}}\n"
        "\n"
        "event: message\n"
        "data: {\"jsonrpc\":\"2.0\",\"id\":7,\"result\":{\"tools\":[]}}\n"
        "\n";
    const auto normalized = core::mcp::normalize_streamable_http_response_body(sse);
    REQUIRE_THAT(normalized, ContainsSubstring(R"("id":7)"));
    REQUIRE_THAT(normalized, ContainsSubstring(R"("tools":[])"));
    CHECK(normalized.find("notifications/progress") == std::string::npos);
}

TEST_CASE("normalize_streamable_http_response_body joins multi-line SSE data",
          "[mcp][client][http][streamable]") {
    const std::string sse =
        "data: {\"jsonrpc\":\"2.0\",\"id\":1,\n"
        "data: \"result\":{\"value\":42}}\n"
        "\n";
    const auto normalized = core::mcp::normalize_streamable_http_response_body(sse);
    REQUIRE_THAT(normalized, ContainsSubstring(R"("value":42)"));
}

TEST_CASE("expand_mcp_env_placeholders expands ${VAR} and $VAR",
          "[mcp][client][http][env]") {
    REQUIRE(::setenv("FILO_TEST_MCP_TOKEN", "secret-token", 1) == 0);

    CHECK(core::mcp::expand_mcp_env_placeholders("Bearer ${FILO_TEST_MCP_TOKEN}")
          == "Bearer secret-token");
    CHECK(core::mcp::expand_mcp_env_placeholders("x-$FILO_TEST_MCP_TOKEN-y")
          == "x-secret-token-y");
    CHECK(core::mcp::expand_mcp_env_placeholders("cost is $$5") == "cost is $5");
    CHECK(core::mcp::expand_mcp_env_placeholders("missing=${FILO_TEST_MCP_MISSING}")
          == "missing=");

    ::unsetenv("FILO_TEST_MCP_TOKEN");
}

TEST_CASE("parse_www_authenticate_resource_metadata extracts URL",
          "[mcp][oauth][discovery]") {
    const auto url = core::mcp::parse_www_authenticate_resource_metadata(
        R"(Bearer realm="OAuth", resource_metadata="https://mcp.linear.app/.well-known/oauth-protected-resource/mcp", error="invalid_token")");
    REQUIRE(url.has_value());
    CHECK(*url
          == "https://mcp.linear.app/.well-known/oauth-protected-resource/mcp");

    CHECK_FALSE(core::mcp::parse_www_authenticate_resource_metadata("Bearer realm=\"x\"")
                    .has_value());
}

TEST_CASE("mcp_server_wants_oauth defaults for remote HTTPS",
          "[mcp][oauth]") {
    core::config::McpServerConfig server;
    server.name = "linear";
    server.transport = "http";
    server.url = "https://mcp.linear.app/mcp";
    CHECK(core::mcp::mcp_server_wants_oauth(server));

    server.auth = "none";
    CHECK_FALSE(core::mcp::mcp_server_wants_oauth(server));

    server.auth = "oauth";
    CHECK(core::mcp::mcp_server_wants_oauth(server));

    server.auth.clear();
    server.headers = {{"Authorization", "Bearer x"}};
    CHECK_FALSE(core::mcp::mcp_server_wants_oauth(server));
}

TEST_CASE("mcp_oauth_provider_id sanitizes names", "[mcp][oauth]") {
    CHECK(core::mcp::mcp_oauth_provider_id("linear") == "mcp_linear");
    CHECK(core::mcp::mcp_oauth_provider_id("my linear!") == "mcp_my_linear_");
}
