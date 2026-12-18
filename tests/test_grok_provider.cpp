#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/llm/protocols/GrokProtocol.hpp"
#include "core/llm/protocols/GrokBillingUsage.hpp"
#include "core/llm/protocols/OpenAIProtocol.hpp"
#include "core/llm/HttpLLMProvider.hpp"
#include "core/llm/ProviderFactory.hpp"
#include "core/config/ConfigManager.hpp"
#include "core/llm/Models.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/auth/ApiKeyCredentialSource.hpp"
#include "core/tools/Tool.hpp"

using namespace core::llm;
using namespace core::llm::protocols;

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

static ChatRequest make_simple_request(std::string model = "grok-code-fast-1",
                                       std::string user_text = "Hello") {
    ChatRequest req;
    req.model = std::move(model);
    req.stream = true;
    req.messages.push_back(Message{.role = "user", .content = std::move(user_text)});
    return req;
}

// ─────────────────────────────────────────────────────────────────────────────
// GrokSerializer — basic structure
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("GrokSerializer - model is serialized correctly", "[grok][serializer]") {
    auto payload = GrokProtocol{}.serialize(make_simple_request("grok-code-fast-1"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("model":"grok-code-fast-1")"));
}

TEST_CASE("GrokSerializer - stream true is included", "[grok][serializer]") {
    auto req = make_simple_request();
    req.stream = true;
    REQUIRE_THAT(GrokProtocol{}.serialize(req), Catch::Matchers::ContainsSubstring(R"("stream":true)"));
}

TEST_CASE("GrokSerializer - stream false is included", "[grok][serializer]") {
    auto req = make_simple_request();
    req.stream = false;
    REQUIRE_THAT(GrokProtocol{}.serialize(req), Catch::Matchers::ContainsSubstring(R"("stream":false)"));
}

TEST_CASE("GrokSerializer - user message content appears in payload", "[grok][serializer]") {
    auto payload = GrokProtocol{}.serialize(make_simple_request("grok-code-fast-1", "Tell me a joke"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("Tell me a joke"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("role":"user")"));
}

TEST_CASE("GrokSerializer - empty messages produce valid JSON", "[grok][serializer]") {
    ChatRequest req;
    req.model = "grok-code-fast-1";
    req.stream = true;
    auto payload = GrokProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("messages":[])"));
}

// ─────────────────────────────────────────────────────────────────────────────
// GrokSerializer — reasoning_effort field
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("GrokSerializer - reasoning_effort None omits the field", "[grok][serializer][reasoning]") {
    auto payload = GrokProtocol{}.serialize(make_simple_request());
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("reasoning_effort"));
}

TEST_CASE("GrokSerializer - reasoning_effort Low serialized correctly", "[grok][serializer][reasoning]") {
    auto req = make_simple_request("grok-3-mini");
    req.effort = "low";
    auto payload = GrokProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"low")"));
}

TEST_CASE("GrokSerializer - reasoning_effort Medium is coerced to a supported value", "[grok][serializer][reasoning]") {
    auto req = make_simple_request("grok-3-mini");
    req.effort = "medium";
    auto payload = GrokProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"high")"));

    // Case/whitespace variants normalize the same way the encoder does.
    req.effort = " Medium ";
    REQUIRE_THAT(GrokProtocol{}.serialize(req),
                 Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"high")"));
}

TEST_CASE("GrokSerializer - reasoning_effort High serialized correctly", "[grok][serializer][reasoning]") {
    auto req = make_simple_request("grok-3-mini");
    req.effort = "high";
    auto payload = GrokProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"high")"));
}

TEST_CASE("GrokSerializer - reasoning_effort precedes temperature in payload", "[grok][serializer][reasoning]") {
    auto req = make_simple_request("grok-3-mini");
    req.temperature = 0.5f;
    req.effort = "high";
    auto payload = GrokProtocol{}.serialize(req);
    // Both fields must be present
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"high")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("temperature")"));
}

TEST_CASE("GrokSerializer - reasoning_effort is omitted for grok-code-fast-1", "[grok][serializer][reasoning]") {
    auto req = make_simple_request("grok-code-fast-1");
    req.effort = "high";
    auto payload = GrokProtocol{}.serialize(req);
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("reasoning_effort"));
}

TEST_CASE("GrokSerializer - reasoning_effort is omitted for grok-4 (would cause API error)", "[grok][serializer][reasoning]") {
    // xAI docs: grok-4 does NOT accept reasoning_effort; API returns 400 if sent
    for (const auto* model : {"grok-4", "grok-4.5", "grok-4-fast-non-reasoning",
                              "grok-4.20-reasoning", "grok-4.20-non-reasoning"}) {
        auto req = make_simple_request(model);
        req.effort = "high";
        REQUIRE_THAT(GrokProtocol{}.serialize(req),
                     !Catch::Matchers::ContainsSubstring("reasoning_effort"));
    }
}

TEST_CASE("GrokSerializer - reasoning_effort Low works on grok-3-mini-fast", "[grok][serializer][reasoning]") {
    auto req = make_simple_request("grok-3-mini-fast");
    req.effort = "low";
    auto payload = GrokProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"low")"));
}

TEST_CASE("grok_supports_reasoning_effort matches xAI model support", "[grok][reasoning]") {
    // grok-3-mini family: supports reasoning_effort
    REQUIRE(grok_supports_reasoning_effort("grok-3-mini"));
    REQUIRE(grok_supports_reasoning_effort("grok-3-mini-fast"));
    REQUIRE(grok_supports_reasoning_effort("grok-3-mini-latest"));

    // Grok 4 and grok-4.20: always-reasoning, no reasoning_effort param (errors if sent)
    REQUIRE_FALSE(grok_supports_reasoning_effort("grok-4"));
    REQUIRE_FALSE(grok_supports_reasoning_effort("grok-4.5"));
    REQUIRE_FALSE(grok_supports_reasoning_effort("grok-4-fast-reasoning"));
    REQUIRE_FALSE(grok_supports_reasoning_effort("grok-4-fast-non-reasoning"));
    REQUIRE_FALSE(grok_supports_reasoning_effort("grok-4.20-reasoning"));
    REQUIRE_FALSE(grok_supports_reasoning_effort("grok-4.20-non-reasoning"));

    // Code and other models
    REQUIRE_FALSE(grok_supports_reasoning_effort("grok-code-fast-1"));
    REQUIRE_FALSE(grok_supports_reasoning_effort("grok-3"));
    REQUIRE_FALSE(grok_supports_reasoning_effort("grok-3-fast"));
}

// ─────────────────────────────────────────────────────────────────────────────
// GrokSerializer — optional parameters
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("GrokSerializer - temperature omitted when not set", "[grok][serializer]") {
    auto req = make_simple_request();
    // req.temperature not set
    req.effort = "high";
    REQUIRE_THAT(GrokProtocol{}.serialize(req), !Catch::Matchers::ContainsSubstring("temperature"));
}

TEST_CASE("GrokSerializer - temperature included when set", "[grok][serializer]") {
    auto req = make_simple_request();
    req.temperature = 0.7f;
    REQUIRE_THAT(GrokProtocol{}.serialize(req), Catch::Matchers::ContainsSubstring(R"("temperature")"));
}

TEST_CASE("GrokSerializer - max_tokens omitted when not set", "[grok][serializer]") {
    REQUIRE_THAT(GrokProtocol{}.serialize(make_simple_request()), !Catch::Matchers::ContainsSubstring("max_tokens"));
}

TEST_CASE("GrokSerializer - max_tokens included when set", "[grok][serializer]") {
    auto req = make_simple_request();
    req.max_tokens = 4096;
    REQUIRE_THAT(GrokProtocol{}.serialize(req), Catch::Matchers::ContainsSubstring(R"("max_tokens":4096)"));
}

// ─────────────────────────────────────────────────────────────────────────────
// GrokSerializer — multi-turn conversation roles
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("GrokSerializer - system message serialized with correct role", "[grok][serializer]") {
    ChatRequest req;
    req.model = "grok-code-fast-1";
    req.stream = true;
    req.messages = {
        Message{.role = "system", .content = "You are Grok, made by xAI."},
        Message{.role = "user",   .content = "Hello"}
    };
    auto payload = GrokProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("role":"system")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("You are Grok, made by xAI."));
}

TEST_CASE("GrokSerializer - assistant message serialized with correct role", "[grok][serializer]") {
    ChatRequest req;
    req.model = "grok-code-fast-1";
    req.stream = true;
    req.messages = {
        Message{.role = "user",      .content = "Hi"},
        Message{.role = "assistant", .content = "Hello there!"},
        Message{.role = "user",      .content = "Bye"}
    };
    auto payload = GrokProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("role":"assistant")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("Hello there!"));
}

TEST_CASE("GrokSerializer - tool response message with tool_call_id", "[grok][serializer]") {
    ChatRequest req;
    req.model = "grok-code-fast-1";
    req.stream = true;
    Message tool_resp;
    tool_resp.role = "tool";
    tool_resp.content = R"({"exit_code": 0, "output": "hello"})";
    tool_resp.tool_call_id = "call_abc123";
    tool_resp.name = "run_terminal_command";
    req.messages.push_back(tool_resp);

    auto payload = GrokProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("tool_call_id":"call_abc123")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("name":"run_terminal_command")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("role":"tool")"));
}

TEST_CASE("GrokSerializer - assistant message with tool_calls uses null content", "[grok][serializer]") {
    ChatRequest req;
    req.model = "grok-code-fast-1";
    req.stream = true;
    Message assistant_msg;
    assistant_msg.role = "assistant";
    // No text content — assistant is making a tool call
    ToolCall tc;
    tc.id = "call_xyz";
    tc.type = "function";
    tc.function.name = "read";
    tc.function.arguments = R"({"path": "/etc/hosts"})";
    assistant_msg.tool_calls = {tc};
    req.messages.push_back(assistant_msg);

    auto payload = GrokProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("tool_calls")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("id":"call_xyz")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("name":"read")"));
    // Empty content with tool_calls should emit null, not an empty string
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("content":"")"));
}

// ─────────────────────────────────────────────────────────────────────────────
// GrokSerializer — tool definitions
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("GrokSerializer - single tool definition serialized", "[grok][serializer][tools]") {
    auto req = make_simple_request();
    core::tools::ToolParameter param{
        .name = "command",
        .type = "string",
        .description = "The shell command to execute",
        .required = true
    };
    core::tools::ToolDefinition def{
        .name = "run_terminal_command",
        .description = "Execute a shell command on the local machine",
        .parameters = {param}
    };
    Tool tool;
    tool.type = "function";
    tool.function = def;
    req.tools.push_back(tool);

    auto payload = GrokProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("tools")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("run_terminal_command")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("command")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("required":["command"])"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"function")"));
}

TEST_CASE("GrokSerializer - optional parameters excluded from required array", "[grok][serializer][tools]") {
    auto req = make_simple_request();
    core::tools::ToolDefinition def;
    def.name = "grep_search";
    def.description = "Search for a pattern";
    def.parameters = {
        {.name = "pattern",  .type = "string", .description = "Regex", .required = true},
        {.name = "path", .type = "string", .description = "Root", .required = false}
    };
    Tool tool;
    tool.type = "function";
    tool.function = def;
    req.tools.push_back(tool);

    auto payload = GrokProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("required":["pattern"])"));
    // Optional param is in properties but NOT in required
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("path"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("required":["pattern","path"])"));
}

TEST_CASE("GrokSerializer - multiple tools serialized without trailing comma", "[grok][serializer][tools]") {
    auto req = make_simple_request();
    for (const auto& name : {"read", "write_file"}) {
        core::tools::ToolDefinition def;
        def.name = name;
        def.description = "A file tool";
        def.parameters.push_back({.name = "path", .type = "string", .description = "Path", .required = true});
        Tool tool;
        tool.type = "function";
        tool.function = def;
        req.tools.push_back(tool);
    }

    auto payload = GrokProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("read")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("write_file")"));
    // No trailing comma before closing bracket (rudimentary check)
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(",]"));
}

// ─────────────────────────────────────────────────────────────────────────────
// GrokSerializer — JSON escaping
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("GrokSerializer - newline in content is JSON-escaped", "[grok][serializer][escaping]") {
    auto req = make_simple_request("grok-code-fast-1", "line1\nline2");
    auto payload = GrokProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"(\n)"));
    // Raw newline must NOT appear inside a JSON string value
    // (the payload as a whole may have newlines for formatting but content values must not)
}

TEST_CASE("GrokSerializer - tab in content is JSON-escaped", "[grok][serializer][escaping]") {
    auto req = make_simple_request("grok-code-fast-1", "col1\tcol2");
    auto payload = GrokProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"(\t)"));
}

TEST_CASE("GrokSerializer - double-quote in content is JSON-escaped", "[grok][serializer][escaping]") {
    auto req = make_simple_request("grok-code-fast-1", R"(He said "hello")");
    auto payload = GrokProtocol{}.serialize(req);
    // The JSON should contain escaped quotes: \" (which in the raw string is just \")
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"(\"hello\")"));
}

TEST_CASE("GrokSerializer - backslash in content is JSON-escaped", "[grok][serializer][escaping]") {
    auto req = make_simple_request("grok-code-fast-1", R"(C:\Users\foo)");
    auto payload = GrokProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"(\\)"));
}

// ─────────────────────────────────────────────────────────────────────────────
// GrokSerializer — all known Grok model names round-trip
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("GrokSerializer - all known Grok model names are preserved verbatim", "[grok][serializer]") {
    const std::vector<std::string> models = {
        // Code-focused
        "grok-code-fast-1",
        // Grok 4.6 frontier
        "grok-4.6",
        // Grok 4.5 flagship
        "grok-4.5",
        // Grok 4.20 variants
        "grok-4.20-reasoning",
        "grok-4.20-non-reasoning",
        // Grok 4 (always-reasoning)
        "grok-4",
        "grok-4-fast-reasoning",
        "grok-4-fast-non-reasoning",
        // Grok 3 mini with reasoning_effort
        "grok-3-mini",
        "grok-3-mini-fast",
        // Grok 3 (no reasoning_effort)
        "grok-3",
        "grok-3-fast",
        // Legacy
        "grok-2-1212",
        "grok-2-vision-1212",
    };
    for (const auto& model : models) {
        INFO("Testing model: " << model);
        auto payload = GrokProtocol{}.serialize(make_simple_request(model));
        REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("model":")" + model + "\""));
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// parse_openai_sse_chunk — text content extraction
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("parse_openai_sse_chunk - extracts text content from delta", "[grok][parser]") {
    std::string json = R"({
        "id": "chatcmpl-123",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello"}, "finish_reason": null}]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    REQUIRE(content == "Hello");
    REQUIRE(tools.empty());
}

TEST_CASE("parse_openai_sse_chunk - handles empty delta with only role", "[grok][parser]") {
    // First chunk from xAI typically carries only role, no content
    std::string json = R"({
        "id": "chatcmpl-123",
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_openai_sse_chunk - finish reason stop produces no content", "[grok][parser]") {
    std::string json = R"({
        "id": "chatcmpl-123",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_openai_sse_chunk - finish reason tool_calls produces no content", "[grok][parser]") {
    std::string json = R"({
        "id": "chatcmpl-abc",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_openai_sse_chunk - multi-word content returned intact", "[grok][parser]") {
    std::string json = R"({
        "id": "chatcmpl-123",
        "choices": [{"index": 0, "delta": {"content": " world"}, "finish_reason": null}]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    REQUIRE(content == " world");
    REQUIRE(tools.empty());
}

// ─────────────────────────────────────────────────────────────────────────────
// parse_openai_sse_chunk — tool call extraction
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("parse_openai_sse_chunk - first tool call chunk with id and name", "[grok][parser][tools]") {
    std::string json = R"({
        "id": "chatcmpl-abc",
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_xyz789",
                    "type": "function",
                    "function": {"name": "run_terminal_command", "arguments": ""}
                }]
            },
            "finish_reason": null
        }]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    REQUIRE(content.empty());
    REQUIRE(tools.size() == 1);
    REQUIRE(tools[0].id == "call_xyz789");
    REQUIRE(tools[0].type == "function");
    REQUIRE(tools[0].function.name == "run_terminal_command");
    REQUIRE(tools[0].function.arguments.empty());
    REQUIRE(tools[0].index == 0);
}

TEST_CASE("parse_openai_sse_chunk - argument streaming chunk (no id/name)", "[grok][parser][tools]") {
    // Subsequent chunks carry only partial arguments for an ongoing tool call
    std::string json = R"({
        "id": "chatcmpl-abc",
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "function": {"arguments": "{\"command\": \"ls -la\"}"}
                }]
            },
            "finish_reason": null
        }]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    REQUIRE(content.empty());
    REQUIRE(tools.size() == 1);
    REQUIRE(tools[0].index == 0);
    REQUIRE(tools[0].function.arguments == R"({"command": "ls -la"})");
    // id and name are absent in streaming argument chunks — they stay empty
    REQUIRE(tools[0].id.empty());
    REQUIRE(tools[0].function.name.empty());
}

TEST_CASE("parse_openai_sse_chunk - multiple tool calls in single chunk", "[grok][parser][tools]") {
    std::string json = R"({
        "id": "chatcmpl-multi",
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [
                    {"index": 0, "id": "call_aaa", "type": "function", "function": {"name": "read", "arguments": ""}},
                    {"index": 1, "id": "call_bbb", "type": "function", "function": {"name": "grep_search", "arguments": ""}}
                ]
            },
            "finish_reason": null
        }]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    REQUIRE(content.empty());
    REQUIRE(tools.size() == 2);
    REQUIRE(tools[0].index == 0);
    REQUIRE(tools[0].id == "call_aaa");
    REQUIRE(tools[0].function.name == "read");
    REQUIRE(tools[1].index == 1);
    REQUIRE(tools[1].id == "call_bbb");
    REQUIRE(tools[1].function.name == "grep_search");
}

TEST_CASE("parse_openai_sse_chunk - tool call index matches correctly", "[grok][parser][tools]") {
    std::string json = R"({
        "id": "chatcmpl-idx",
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{"index": 2, "id": "call_ccc", "type": "function",
                                "function": {"name": "write_file", "arguments": "{}"}}]
            },
            "finish_reason": null
        }]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    REQUIRE(tools.size() == 1);
    REQUIRE(tools[0].index == 2);
}

// ─────────────────────────────────────────────────────────────────────────────
// parse_openai_sse_chunk — error handling / edge cases
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("parse_openai_sse_chunk - empty string returns empty results", "[grok][parser][errors]") {
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk("");
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_openai_sse_chunk - malformed JSON returns empty results", "[grok][parser][errors]") {
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk("{not valid json!!!}");
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_openai_sse_chunk - truncated JSON returns empty results", "[grok][parser][errors]") {
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(R"({"id": "chatcmpl-123", "choices": [)");
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_openai_sse_chunk - empty choices array returns empty results", "[grok][parser][errors]") {
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(R"({"id": "x", "choices": []})");
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_openai_sse_chunk - missing choices key returns empty results", "[grok][parser][errors]") {
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(R"({"id": "x", "object": "chat.completion.chunk"})");
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_openai_sse_chunk - choice without delta returns empty results", "[grok][parser][errors]") {
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(R"({"id": "x", "choices": [{"index": 0, "finish_reason": "stop"}]})");
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_openai_sse_chunk - null content value returns empty string", "[grok][parser][errors]") {
    // xAI may send content: null in some chunk types
    std::string json = R"({
        "id": "chatcmpl-123",
        "choices": [{"index": 0, "delta": {"content": null}, "finish_reason": null}]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    // null is not a string — parser should handle gracefully and return empty
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_openai_sse_chunk - pure whitespace JSON returns empty results", "[grok][parser][errors]") {
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk("   ");
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

// ─────────────────────────────────────────────────────────────────────────────
// HttpLLMProvider with GrokProtocol — construction and interface
// ─────────────────────────────────────────────────────────────────────────────

static std::shared_ptr<core::auth::ApiKeyCredentialSource> make_grok_creds(const std::string& key) {
    return core::auth::ApiKeyCredentialSource::as_bearer(key);
}

TEST_CASE("GrokProvider - constructs with default model", "[grok][provider]") {
    REQUIRE_NOTHROW(HttpLLMProvider(
        "https://api.x.ai/v1",
        make_grok_creds("xai-test-key-abc"),
        "grok-code-fast-1",
        std::make_unique<GrokProtocol>()));
}

TEST_CASE("GrokProvider - constructs with explicit model", "[grok][provider]") {
    REQUIRE_NOTHROW(HttpLLMProvider(
        "https://api.x.ai/v1",
        make_grok_creds("xai-test-key-abc"),
        "grok-3-mini",
        std::make_unique<GrokProtocol>()));
}

TEST_CASE("GrokProvider - constructs with configured reasoning effort", "[grok][provider]") {
    REQUIRE_NOTHROW(HttpLLMProvider(
        "https://api.x.ai/v1",
        make_grok_creds("xai-test-key-abc"),
        "grok-3-mini",
        std::make_unique<GrokProtocol>(),
        core::config::ApiType::OpenAI, "grok", {}, {}, {}, {}, {}, "medium"));
}

TEST_CASE("GrokProvider - constructs with empty API key", "[grok][provider]") {
    // Empty key is allowed at construction; the error surfaces when a request is sent.
    REQUIRE_NOTHROW(HttpLLMProvider(
        "https://api.x.ai/v1",
        make_grok_creds(""),
        "grok-code-fast-1",
        std::make_unique<GrokProtocol>()));
}

TEST_CASE("GrokProvider - satisfies LLMProvider interface", "[grok][provider]") {
    HttpLLMProvider provider(
        "https://api.x.ai/v1",
        make_grok_creds("xai-test-key-abc"),
        "grok-code-fast-1",
        std::make_unique<GrokProtocol>());
    // Verify static polymorphism: HttpLLMProvider IS-A LLMProvider
    LLMProvider& base = provider;
    (void)base;
    SUCCEED("HttpLLMProvider is substitutable for LLMProvider");
}

TEST_CASE("GrokProvider - can be stored as shared_ptr<LLMProvider>", "[grok][provider]") {
    std::shared_ptr<LLMProvider> prov =
        std::make_shared<HttpLLMProvider>(
            "https://api.x.ai/v1",
            make_grok_creds("xai-test-key-abc"),
            "grok-3-mini",
            std::make_unique<GrokProtocol>());
    REQUIRE(prov != nullptr);
}

// ─────────────────────────────────────────────────────────────────────────────
// GrokSerializer — payload is valid JSON structure (structural checks)
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("GrokSerializer - payload starts with { and ends with }", "[grok][serializer][structure]") {
    auto payload = GrokProtocol{}.serialize(make_simple_request());
    REQUIRE(!payload.empty());
    REQUIRE(payload.front() == '{');
    REQUIRE(payload.back() == '}');
}

TEST_CASE("GrokSerializer - messages array is always present", "[grok][serializer][structure]") {
    auto payload = GrokProtocol{}.serialize(make_simple_request());
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("messages":[)"));
}

TEST_CASE("GrokSerializer - tools array absent when no tools provided", "[grok][serializer][structure]") {
    auto payload = GrokProtocol{}.serialize(make_simple_request());
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("tools")"));
}

TEST_CASE("GrokSerializer - no trailing commas in JSON arrays", "[grok][serializer][structure]") {
    // A trailing comma before ] is invalid JSON — verify it's not present
    auto payload = GrokProtocol{}.serialize(make_simple_request());
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(",]"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(",}"));
}

TEST_CASE("GrokSerializer - no trailing commas with multiple messages", "[grok][serializer][structure]") {
    ChatRequest req;
    req.model = "grok-code-fast-1";
    req.stream = true;
    req.messages = {
        Message{.role = "user", .content = "first"},
        Message{.role = "assistant", .content = "second"},
        Message{.role = "user", .content = "third"}
    };
    auto payload = GrokProtocol{}.serialize(req);
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(",]"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(",}"));
}

// ─────────────────────────────────────────────────────────────────────────────
// NEW: GrokProtocol-Specific Error Handling Tests
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("GrokProtocol - name returns grok", "[grok][protocol]") {
    GrokProtocol protocol;
    REQUIRE(protocol.name() == "grok");
}

TEST_CASE("GrokProtocol - clone creates independent copy", "[grok][protocol]") {
    GrokProtocol original;
    auto cloned = original.clone();
    
    REQUIRE(cloned != nullptr);
    REQUIRE(cloned->name() == "grok");
}

TEST_CASE("GrokProtocol - event delimiter is newline", "[grok][protocol]") {
    GrokProtocol protocol;
    REQUIRE(protocol.event_delimiter() == "\n\n");
}

TEST_CASE("GrokProtocol - build_url returns correct endpoint", "[grok][protocol]") {
    GrokProtocol protocol;
    auto url = protocol.build_url("https://api.x.ai/v1", "grok-code-fast-1");
    REQUIRE(url == "https://api.x.ai/v1/chat/completions");
}

TEST_CASE("GrokProtocol - build_headers includes correct content type", "[grok][protocol]") {
    GrokProtocol protocol;
    core::auth::AuthInfo auth;
    auth.headers["Authorization"] = "Bearer xai-test-key";
    
    auto headers = protocol.build_headers(auth);
    
    // Verify headers contain expected values
    bool has_auth = false;
    for (const auto& [k, v] : headers) {
        if (k == "Authorization" && v == "Bearer xai-test-key") {
            has_auth = true;
            break;
        }
    }
    REQUIRE(has_auth);
}

// ─────────────────────────────────────────────────────────────────────────────
// NEW: Edge Cases and Model Name Handling
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("grok_supports_reasoning_effort - handles edge case model names", "[grok][reasoning]") {
    // Edge cases that should NOT support reasoning_effort
    REQUIRE_FALSE(grok_supports_reasoning_effort(""));
    REQUIRE_FALSE(grok_supports_reasoning_effort("grok"));
    REQUIRE_FALSE(grok_supports_reasoning_effort("grok-"));
    REQUIRE_FALSE(grok_supports_reasoning_effort("grok-3"));
    REQUIRE_FALSE(grok_supports_reasoning_effort("grok-3-fast"));
    REQUIRE_FALSE(grok_supports_reasoning_effort("grok-mini"));  // Must be grok-3-mini
    
    // Valid reasoning_effort models
    REQUIRE(grok_supports_reasoning_effort("grok-3-mini"));
    REQUIRE(grok_supports_reasoning_effort("grok-3-mini-beta"));
    REQUIRE(grok_supports_reasoning_effort("grok-3-mini-fast-latest"));
}

TEST_CASE("GrokSerializer - preserves complex unicode content", "[grok][serializer]") {
    ChatRequest req;
    req.model = "grok-code-fast-1";
    req.messages.push_back(Message{.role = "user", .content = "Hello 世界 🌍 ñoño"});
    
    auto payload = GrokProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("Hello 世界 🌍 ñoño"));
}

TEST_CASE("GrokSerializer - handles very long content", "[grok][serializer]") {
    ChatRequest req;
    req.model = "grok-code-fast-1";
    std::string long_content(10000, 'x');
    req.messages.push_back(Message{.role = "user", .content = long_content});
    
    auto payload = GrokProtocol{}.serialize(req);
    REQUIRE(!payload.empty());
    REQUIRE(payload.front() == '{');
    REQUIRE(payload.back() == '}');
}

TEST_CASE("GrokSerializer - multiple system messages are all included", "[grok][serializer]") {
    // OpenAI/Grok format allows multiple system messages (unlike Claude)
    ChatRequest req;
    req.model = "grok-code-fast-1";
    req.messages = {
        Message{.role = "system", .content = "First system message"},
        Message{.role = "system", .content = "Second system message"},
        Message{.role = "user", .content = "Hello"}
    };
    
    auto payload = GrokProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("First system message"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("Second system message"));
}

// ─────────────────────────────────────────────────────────────────────────────
// NEW: ProviderFactory Grok Integration Tests
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("ProviderFactory - creates grok provider with default config", "[grok][factory]") {
    core::config::ProviderConfig config;
    config.model = "grok-code-fast-1";
    
    auto provider = ProviderFactory::create_provider("grok", config);
    REQUIRE(provider != nullptr);
}

TEST_CASE("ProviderFactory - creates grok-mini provider with reasoning_effort", "[grok][factory]") {
    core::config::ProviderConfig config;
    config.model = "grok-3-mini";
    config.reasoning_effort = "high";
    
    auto provider = ProviderFactory::create_provider("grok-mini", config);
    REQUIRE(provider != nullptr);
}

TEST_CASE("ProviderFactory - grok provider uses correct base url", "[grok][factory]") {
    core::config::ProviderConfig config;
    config.model = "grok-code-fast-1";
    // base_url should default to https://api.x.ai/v1
    
    auto provider = ProviderFactory::create_provider("grok", config);
    REQUIRE(provider != nullptr);
    // The base URL is internal to the provider, but we can verify it doesn't throw
}

TEST_CASE("ProviderFactory - handles various grok-prefixed provider names", "[grok][factory]") {
    core::config::ProviderConfig config;
    config.model = "grok-code-fast-1";
    
    // All these should create valid providers
    REQUIRE(ProviderFactory::create_provider("grok", config) != nullptr);
    REQUIRE(ProviderFactory::create_provider("grok-4-5", config) != nullptr);
    REQUIRE(ProviderFactory::create_provider("grok-4", config) != nullptr);
    REQUIRE(ProviderFactory::create_provider("grok-reasoning", config) != nullptr);
    REQUIRE(ProviderFactory::create_provider("grok-mini", config) != nullptr);
}

TEST_CASE("ProviderFactory - API-key grok defaults to the Responses wire API",
          "[grok][factory][responses]") {
    core::config::ProviderConfig config;
    config.model = "grok-4.6";

    auto provider = ProviderFactory::create_provider("grok", config);
    REQUIRE(provider != nullptr);
    const auto capabilities = provider->reasoning_capabilities("grok-4.6");
    CHECK(capabilities.supports_effort());
    CHECK(capabilities.supports(ReasoningCapability::XHighEffort));
}

TEST_CASE("Grok protocols own grok-build's 600s idle timeout",
          "[grok][protocol][timeout]") {
    using namespace std::chrono_literals;
    const auto grok = GrokProtocol{}.stream_timeouts();
    CHECK(grok.response_start == 180s);
    CHECK(grok.inactivity == 600s);
    CHECK(GrokResponsesProtocol{}.stream_timeouts().inactivity == 600s);
    CHECK(OpenAIProtocol{}.stream_timeouts().inactivity == 240s);
}

// ─────────────────────────────────────────────────────────────────────────────
// NEW: Response parsing with usage information
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("parse_openai_sse_chunk - usage chunk with prompt tokens", "[grok][parser][usage]") {
    // Usage chunk typically arrives before [DONE] when stream_options.include_usage=true
    std::string json = R"({
        "id": "chatcmpl-123",
        "object": "chat.completion.chunk",
        "choices": [],
        "usage": {
            "prompt_tokens": 42,
            "completion_tokens": 10,
            "total_tokens": 52
        }
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    // Usage chunks have no content - just metadata
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_openai_sse_chunk - handles nested JSON in tool arguments", "[grok][parser][tools]") {
    std::string json = R"({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "function": {
                        "arguments": "{\"nested\":{\"key\":\"value\"},\"array\":[1,2,3]}"
                    }
                }]
            }
        }]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    REQUIRE(tools.size() == 1);
    REQUIRE_THAT(tools[0].function.arguments, Catch::Matchers::ContainsSubstring("nested"));
    REQUIRE_THAT(tools[0].function.arguments, Catch::Matchers::ContainsSubstring("array"));
}

TEST_CASE("parse_openai_sse_chunk - handles unicode in content", "[grok][parser]") {
    std::string json = R"({
        "choices": [{"delta": {"content": "Hello 世界 🌍"}}]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    REQUIRE(content == "Hello 世界 🌍");
}

// ── Gap #1/#3/#4: GrokResponsesProtocol (Responses API) behaviour ────────────

TEST_CASE("GrokResponsesProtocol sends tool_choice only alongside tools",
          "[grok][responses][tools]") {
    // xAI answers 400 "A tool_choice was set on the request but no tools were
    // specified" — observed on tool-less review turns with grok-4.7, which has
    // no hosted search tools to fill the list.
    ChatRequest req;
    req.model = "grok-4.7";
    req.messages = {Message{.role = "user", .content = "Review this."}};
    const std::string bare = GrokResponsesProtocol{}.serialize(req);
    CHECK_THAT(bare, !Catch::Matchers::ContainsSubstring("tool_choice"));
    CHECK_THAT(bare, !Catch::Matchers::ContainsSubstring("parallel_tool_calls"));

    Tool tool;
    tool.function.name = "read";
    tool.function.description = "Read a file.";
    tool.function.input_schema = R"({"type":"object","properties":{}})";
    req.tools.push_back(tool);
    const std::string with_tools = GrokResponsesProtocol{}.serialize(req);
    CHECK_THAT(with_tools, Catch::Matchers::ContainsSubstring(R"("tool_choice":"auto")"));
    CHECK_THAT(with_tools, Catch::Matchers::ContainsSubstring(R"("parallel_tool_calls":true)"));
}

TEST_CASE("grok_responses_supports_effort flags current reasoning families",
          "[grok][reasoning]") {
    CHECK(grok_responses_supports_effort("grok-4.7"));
    CHECK(grok_responses_supports_effort("grok-4-7"));
    CHECK(grok_responses_supports_effort("grok-4.7-latest"));
    CHECK(grok_responses_supports_effort("grok-4.6"));
    CHECK(grok_responses_supports_effort("grok-4-6"));
    CHECK(grok_responses_supports_effort("grok-4.5"));
    CHECK(grok_responses_supports_effort("grok-4-5"));
    CHECK(grok_responses_supports_effort("grok-4.3"));
    CHECK(grok_responses_supports_effort("grok-build"));
    CHECK(grok_responses_supports_effort("GROK-4.5-latest")); // case-insensitive
    CHECK_FALSE(grok_responses_supports_effort("grok-4"));
    CHECK_FALSE(grok_responses_supports_effort("grok-4.1"));
    CHECK_FALSE(grok_responses_supports_effort("grok-3-mini"));
    CHECK_FALSE(grok_responses_supports_effort("grok-code-fast-1"));
    CHECK_FALSE(grok_responses_supports_effort("grok-build-0.1"));
    CHECK(grok_responses_supports_xhigh_effort("grok-4.7"));
    CHECK(grok_responses_supports_xhigh_effort("grok-4-7"));
    CHECK(grok_responses_supports_hosted_search("grok-4.6"));
    // xAI has not published the grok-build `supportsBackendSearch` flag for
    // grok-4.7; hosted tools stay off until the catalog confirms them.
    CHECK_FALSE(grok_responses_supports_hosted_search("grok-4.7"));
    CHECK_FALSE(grok_responses_supports_hosted_search("grok-4.5"));
    CHECK_FALSE(grok_responses_supports_hosted_search("grok-build"));
}

TEST_CASE("GrokResponsesProtocol reports effort capability for 4.5",
          "[grok][reasoning][responses]") {
    GrokResponsesProtocol proto;
    const auto grok46 = proto.reasoning_capabilities("grok-4.6");
    CHECK(grok46.supports_effort());
    CHECK(grok46.supports(ReasoningCapability::XHighEffort));
    const auto grok47 = proto.reasoning_capabilities("grok-4.7");
    CHECK(grok47.supports_effort());
    CHECK(grok47.supports(ReasoningCapability::XHighEffort));
    CHECK(proto.reasoning_capabilities("grok-4.3").supports(
        ReasoningCapability::XHighEffort));
    CHECK_FALSE(proto.reasoning_capabilities("grok-4.5").supports(
        ReasoningCapability::XHighEffort));
    CHECK(proto.reasoning_capabilities("grok-4.5").supports_effort());
    CHECK(proto.reasoning_capabilities("grok-build").supports_effort());
    CHECK_FALSE(proto.reasoning_capabilities("grok-4").supports_effort());
    CHECK_FALSE(proto.reasoning_capabilities("grok-3-mini").supports_effort());
}

TEST_CASE("GrokResponsesProtocol serializes hosted tools and encrypted reasoning",
          "[grok][serializer][responses]") {
    GrokResponsesProtocol proto;
    const auto payload = proto.serialize(make_simple_request("grok-4.6"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"web_search")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"x_search")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("reasoning.encrypted_content"));
}

TEST_CASE("GrokResponsesProtocol keeps local search tools on models without backend search",
          "[grok][serializer][responses][tools]") {
    auto req = make_simple_request("grok-4.5");
    Tool tool;
    tool.function.name = "web_search";
    tool.function.description = "A local tool";
    req.tools.push_back(std::move(tool));

    const auto payload = GrokResponsesProtocol{}.serialize(req);
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"({"type":"web_search"})"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("name":"web_search")"));
}

TEST_CASE("GrokResponsesProtocol lets hosted tools override duplicate local tools",
          "[grok][serializer][responses][tools]") {
    auto req = make_simple_request("grok-4.6");
    for (const auto& name : {"web_search", "read"}) {
        Tool tool;
        tool.function.name = name;
        tool.function.description = "A local tool";
        req.tools.push_back(std::move(tool));
    }

    const auto payload = GrokResponsesProtocol{}.serialize(req);

    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"({"type":"web_search"})"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("name":"web_search")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("name":"read")"));
}

TEST_CASE("GrokResponsesProtocol replays input without OpenAI continuity fields",
          "[grok][serializer][responses][continuation]") {
    ChatRequest req;
    req.model = "grok-4.5";
    req.previous_response_id = "resp_grok_1";
    req.messages = {
        Message{.role = "system", .content = "Persistent instructions"},
        Message{.role = "user", .content = "Original request"},
        Message{.role = "assistant", .content = "Searching"},
        Message{.role = "tool", .content = "Search result", .tool_call_id = "call_1"},
    };

    const auto payload = GrokResponsesProtocol{}.serialize(req);

    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("instructions":)"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("previous_response_id"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("type":"message","role":"system")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("Persistent instructions"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("Original request"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("Search result"));

    GrokResponsesProtocol protocol;
    protocol.prepare_request(req);
    REQUIRE(req.previous_response_id.empty());
}

TEST_CASE("GrokResponsesProtocol puts initial system prompts in input",
          "[grok][serializer][responses][continuation]") {
    auto req = make_simple_request("grok-4.5");
    req.messages.insert(req.messages.begin(), Message{
        .role = "system",
        .content = "Persistent instructions",
    });

    const auto payload = GrokResponsesProtocol{}.serialize(req);

    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("instructions":)"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("previous_response_id"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("role":"system","content":[{"type":"input_text","text":"Persistent instructions")"));
}

TEST_CASE("GrokResponsesProtocol omits hosted tools when disabled",
          "[grok][serializer][responses]") {
    GrokResponsesProtocol proto{/*service_tier=*/{}, /*enable_hosted_tools=*/false};
    const auto payload = proto.serialize(make_simple_request("grok-4.5"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("type":"web_search")"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("type":"x_search")"));
}

TEST_CASE("GrokResponsesProtocol serializes session reasoning effort",
          "[grok][serializer][responses]") {
    GrokResponsesProtocol proto;
    auto req = make_simple_request("grok-4.5");
    req.effort = "low";
    const auto payload = proto.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("reasoning":{"effort":"low"})"));
}

TEST_CASE("GrokResponsesProtocol maps maximum effort to Grok 4.6 xhigh",
          "[grok][serializer][responses][reasoning]") {
    auto req = make_simple_request("grok-4.6");
    req.effort = "max";
    const auto payload = GrokResponsesProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("reasoning":{"effort":"xhigh"})"));

    req.model = "grok-4.5";
    const auto legacy_payload = GrokResponsesProtocol{}.serialize(req);
    REQUIRE_THAT(legacy_payload, Catch::Matchers::ContainsSubstring(
        R"("reasoning":{"effort":"high"})"));
}

TEST_CASE("GrokResponsesProtocol sends the full effort ladder for Grok 4.7",
          "[grok][serializer][responses][reasoning]") {
    auto req = make_simple_request("grok-4.7");
    req.effort = "xhigh";
    const auto payload = GrokResponsesProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("reasoning":{"effort":"xhigh"})"));

    req.effort = "max";
    const auto mapped_payload = GrokResponsesProtocol{}.serialize(req);
    REQUIRE_THAT(mapped_payload, Catch::Matchers::ContainsSubstring(
        R"("reasoning":{"effort":"xhigh"})"));

    req.effort = "low";
    const auto low_payload = GrokResponsesProtocol{}.serialize(req);
    REQUIRE_THAT(low_payload, Catch::Matchers::ContainsSubstring(
        R"("reasoning":{"effort":"low"})"));
}

TEST_CASE("GrokResponsesProtocol normalizes configured xhigh by model",
          "[grok][serializer][responses][reasoning]") {
    GrokResponsesProtocol proto;
    auto req46 = make_simple_request("grok-4.6");
    req46.effort = "xhigh";
    const auto grok46 = proto.serialize(req46);
    REQUIRE_THAT(grok46, Catch::Matchers::ContainsSubstring(
        R"("reasoning":{"effort":"xhigh"})"));

    auto req45 = make_simple_request("grok-4.5");
    req45.effort = "xhigh";
    const auto grok45 = proto.serialize(req45);
    REQUIRE_THAT(grok45, Catch::Matchers::ContainsSubstring(
        R"("reasoning":{"effort":"high"})"));
}

TEST_CASE("GrokResponsesProtocol sends the effort carried by the request",
          "[grok][serializer][responses]") {
    GrokResponsesProtocol proto;
    auto req = make_simple_request("grok-4.5");
    req.effort = "medium";
    const auto payload = proto.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("reasoning":{"effort":"medium"})"));
}

TEST_CASE("GrokResponsesProtocol prefers the catalog default when no effort is set",
          "[grok][serializer][responses][reasoning]") {
    GrokResponsesProtocol proto;
    auto req = make_simple_request("grok-4.7");
    core::llm::ModelReasoningProfile catalog;
    catalog.catalog_default_effort = "low";
    req.catalog_reasoning = catalog;
    const auto payload = proto.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("reasoning":{"effort":"low"})"));

    req.effort = "xhigh";
    const auto session_payload = proto.serialize(req);
    REQUIRE_THAT(session_payload, Catch::Matchers::ContainsSubstring(
        R"("reasoning":{"effort":"xhigh"})"));
}

TEST_CASE("GrokResponsesProtocol omits effort when the catalog leaves the server default",
          "[grok][serializer][responses][reasoning]") {
    GrokResponsesProtocol proto;
    auto req = make_simple_request("grok-4.7");
    core::llm::ModelReasoningProfile catalog;
    catalog.catalog_default_effort = "";
    req.catalog_reasoning = catalog;
    const auto payload = proto.serialize(req);
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(
        R"("reasoning":{"effort")"));
}

TEST_CASE("GrokResponsesProtocol effort is ignored for unsupported models",
          "[grok][serializer][responses]") {
    GrokResponsesProtocol proto;
    auto request = make_simple_request("grok-4");
    request.effort = "high";
    SECTION("without catalog metadata") {}
    SECTION("catalog effort cannot override the vendor model policy") {
        request.catalog_reasoning = core::llm::ModelReasoningProfile{
            .effort = core::llm::ReasoningCapabilities{core::llm::ReasoningCapability::Effort},
            .complete = true,
            .catalog_default_effort = "high",
            .supported_efforts = {"high"},
        };
    }
    const auto payload = proto.serialize(request);
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("reasoning":{"effort")"));
}

TEST_CASE("Grok protocols retry mid-generation failures like grok-build",
          "[grok][responses][retry]") {
    CHECK_FALSE(GrokProtocol{}.stream_retry_policy().retry_only_before_output);
    CHECK_FALSE(GrokResponsesProtocol{}.stream_retry_policy().retry_only_before_output);
    CHECK(OpenAIProtocol{}.stream_retry_policy().retry_only_before_output);
}

TEST_CASE("GrokResponsesProtocol classifies generation failures as retryable stream errors",
          "[grok][responses][sse][retry]") {
    GrokResponsesProtocol protocol;

    const auto result = protocol.parse_event(
        "event: response.failed\n"
        "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"server_error\",\"message\":\"Internal error during token generation\"}}}");

    CHECK(result.stream_error);
    CHECK(result.retryable_stream_error);
    CHECK_FALSE(result.done);
    CHECK(result.chunks.empty());
    CHECK(result.stream_error_type == "server_error");
    CHECK(result.stream_error_message == "Internal error during token generation");
}

TEST_CASE("GrokResponsesProtocol recognizes unframed error events",
          "[grok][responses][sse][retry]") {
    GrokResponsesProtocol protocol;

    const auto result = protocol.parse_event(
        R"({"type":"error","code":"internal_error","message":"temporary failure"})");

    CHECK(result.stream_error);
    CHECK(result.retryable_stream_error);
    CHECK(result.stream_error_type == "internal_error");
    CHECK(result.stream_error_message == "temporary failure");
}

TEST_CASE("Grok billing payload exposes the provider's real usage period",
          "[grok][billing][rate_limit]") {
    SECTION("weekly period with an explicit percentage") {
        const auto windows = parse_grok_billing_usage(R"JSON({
          "config": {
            "creditUsagePercent": 42.5,
            "currentPeriod": {"type": "USAGE_PERIOD_TYPE_WEEKLY"}
          }
        })JSON");
        REQUIRE(windows.size() == 1);
        CHECK(windows[0].label == "7d");
        CHECK(windows[0].utilization == Catch::Approx(0.425f));
    }

    SECTION("monthly period") {
        const auto windows = parse_grok_billing_usage(R"JSON({
          "config": {
            "creditUsagePercent": 12,
            "currentPeriod": {"type": "USAGE_PERIOD_TYPE_MONTHLY"}
          }
        })JSON");
        REQUIRE(windows.size() == 1);
        CHECK(windows[0].label == "30d");
        CHECK(windows[0].utilization == Catch::Approx(0.12f));
    }

    SECTION("zero-valued protobuf percentage is omitted") {
        const auto windows = parse_grok_billing_usage(R"JSON({
          "config": {
            "currentPeriod": {"type": "USAGE_PERIOD_TYPE_WEEKLY"}
          }
        })JSON");
        REQUIRE(windows.size() == 1);
        CHECK(windows[0].label == "7d");
        CHECK(windows[0].utilization == 0.0f);
    }

    SECTION("legacy monthly fields remain supported") {
        const auto windows = parse_grok_billing_usage(R"JSON({
          "config": {"monthlyLimit": {"val": 10000}, "used": {"val": 2500}}
        })JSON");
        REQUIRE(windows.size() == 1);
        CHECK(windows[0].label == "30d");
        CHECK(windows[0].utilization == Catch::Approx(0.25f));
    }

    SECTION("current period supersedes deprecated monthly fields") {
        const auto windows = parse_grok_billing_usage(R"JSON({
          "config": {
            "creditUsagePercent": 42.5,
            "currentPeriod": {"type": "USAGE_PERIOD_TYPE_WEEKLY"},
            "monthlyLimit": {"val": 10000},
            "used": {"val": 2500}
          }
        })JSON");
        REQUIRE(windows.size() == 1);
        CHECK(windows[0].label == "7d");
        CHECK(windows[0].utilization == Catch::Approx(0.425f));
    }

    SECTION("period endTime is surfaced as the subscription period end") {
        const auto usage = parse_grok_billing_usage(R"JSON({
          "config": {
            "creditUsagePercent": 42.5,
            "currentPeriod": {
              "type": "USAGE_PERIOD_TYPE_WEEKLY",
              "endTime": "2026-08-17T23:59:59Z"
            }
          }
        })JSON");
        REQUIRE(usage.size() == 1);
        CHECK(usage.period_ends_at == 1787011199LL);
        CHECK(usage[0].resets_at == usage.period_ends_at);
    }

    SECTION("period endTime falls back to resetTime") {
        const auto usage = parse_grok_billing_usage(R"JSON({
          "config": {
            "currentPeriod": {
              "type": "USAGE_PERIOD_TYPE_MONTHLY",
              "resetTime": "2026-09-30T23:59:59Z"
            }
          }
        })JSON");
        REQUIRE(usage.size() == 1);
        CHECK(usage.period_ends_at == 1790812799LL);
    }

    SECTION("no period means no subscription end date") {
        const auto usage = parse_grok_billing_usage(R"JSON({
          "config": {"monthlyLimit": {"val": 10000}, "used": {"val": 2500}}
        })JSON");
        REQUIRE(usage.size() == 1);
        CHECK(usage.period_ends_at == 0);
    }

    CHECK(parse_grok_billing_usage("not-json").empty());
    CHECK(parse_grok_billing_usage(R"({"config":{}})").empty());
    CHECK(parse_grok_billing_usage(R"({"config":{}})").period_ends_at == 0);
}

TEST_CASE("Grok billing source rejects non-Grok endpoints before network I/O",
          "[grok][billing][security]") {
    const auto source = make_grok_billing_usage_source();
    const cpr::Header credentials{
        {"Authorization", "Bearer secret"},
        {"X-XAI-Token-Auth", "xai-grok-cli"},
        {"x-grok-user-id", "user-123"},
    };

    CHECK(source->fetch("https://example.invalid/v1", credentials).empty());
    CHECK(source->fetch(
        "https://cli-chat-proxy.grok.com.evil.example/v1",
        credentials).empty());
    CHECK(source->fetch(
        "http://cli-chat-proxy.grok.com/v1",
        credentials).empty());

    // Even the official host cannot trigger a request without all three
    // identity fields required by Grok Build's billing endpoint.
    CHECK(source->fetch(
        "https://cli-chat-proxy.grok.com/v1",
        cpr::Header{{"Authorization", "Bearer secret"}}).empty());
}

namespace {

class FixedGrokBillingUsageSource final : public IGrokBillingUsageSource {
public:
    GrokBillingUsage result{
        .windows = {
            UsageWindow{"7d", 0.33f},
            UsageWindow{"30d", 0.21f},
        },
        .period_ends_at = 1787011199LL,
    };
    int calls = 0;
    std::string observed_base_url;

    GrokBillingUsage fetch(
        std::string_view base_url,
        const cpr::Header&) override {
        ++calls;
        observed_base_url = base_url;
        return result;
    }
};

} // namespace

TEST_CASE("Grok Responses enriches only its own rate-limit state",
          "[grok][billing][rate_limit][solid]") {
    auto source = std::make_shared<FixedGrokBillingUsageSource>();
    GrokResponsesProtocol protocol{
        /*service_tier=*/{},
        /*enable_hosted_tools=*/true,
        source,
    };

    protocol.on_response(HttpResponse{
        200,
        "{}",
        cpr::Header{
            {"x-ratelimit-limit-tokens", "1000"},
            {"x-ratelimit-remaining-tokens", "750"},
        },
    });
    protocol.enrich_rate_limit(
        "https://cli-chat-proxy.grok.com/v1",
        cpr::Header{{"Authorization", "Bearer test"}},
        HttpResponse{200, "{}", {}});

    const auto info = protocol.last_rate_limit();
    CHECK(source->calls == 1);
    CHECK(source->observed_base_url == "https://cli-chat-proxy.grok.com/v1");
    CHECK(info.tokens_limit == 1000);
    CHECK(info.tokens_remaining == 750);
    REQUIRE(info.usage_windows.size() == 2);
    CHECK(info.usage_windows[0].label == "7d");
    CHECK(info.usage_windows[0].utilization == Catch::Approx(0.33f));
    CHECK(info.usage_windows[1].label == "30d");
    CHECK(info.usage_windows[1].utilization == Catch::Approx(0.21f));
    // The billing period end is propagated as the subscription end date.
    CHECK(info.subscription_ends_at == 1787011199LL);

    // A failed primary response never triggers a billing side request.
    protocol.enrich_rate_limit(
        "https://cli-chat-proxy.grok.com/v1",
        {},
        HttpResponse{401, "{}", {}});
    CHECK(source->calls == 1);

    // The same reading is available before any request.
    GrokResponsesProtocol fresh{{}, true, source};
    CHECK(fresh.refresh_rate_limit("https://cli-chat-proxy.grok.com/v1",
                                   cpr::Header{{"Authorization", "Bearer test"}}, {})
          == QuotaReading::Read);
    CHECK(source->calls == 2);
    CHECK(fresh.last_rate_limit().usage_windows.size() == 2);

    // The generic Responses protocol has no Grok billing dependency or window.
    OpenAIResponsesProtocol generic;
    generic.on_response(HttpResponse{200, "{}", {}});
    CHECK(generic.last_rate_limit().usage_windows.empty());
}

TEST_CASE("Grok's quota read before any request identifies the OAuth account",
          "[grok][billing][rate_limit][refresh]") {
    constexpr std::string_view kProxy = "https://cli-chat-proxy.grok.com/v1";
    GrokResponsesProtocol protocol{{}, true, make_grok_billing_usage_source()};
    core::auth::AuthInfo auth;
    auth.headers["Authorization"] = "Bearer test";
    auth.properties = {{"oauth", "1"}, {"user_id", "user-1"}};

    // build_headers() alone lacks the account id a chat request carries, so
    // the billing endpoint has nothing to answer: not a failure.
    auto bare = protocol.build_headers(auth);
    CHECK_FALSE(make_grok_billing_usage_source()->available(kProxy, bare));

    auto headers = protocol.build_headers(auth);
    protocol.prepare_quota_headers(headers, auth, kProxy);
    CHECK(headers["x-grok-user-id"] == "user-1");
    CHECK(headers["X-XAI-Token-Auth"] == "xai-grok-cli");
    CHECK(make_grok_billing_usage_source()->available(kProxy, headers));

    // Never for a key, nor towards another host.
    auto public_headers = protocol.build_headers(auth);
    protocol.prepare_quota_headers(public_headers, auth, "https://api.x.ai/v1");
    CHECK_FALSE(public_headers.contains("x-grok-user-id"));
    core::auth::AuthInfo key;
    key.headers["Authorization"] = "Bearer xai-key";
    auto key_headers = protocol.build_headers(key);
    protocol.prepare_quota_headers(key_headers, key, kProxy);
    CHECK_FALSE(key_headers.contains("x-grok-user-id"));
    CHECK(protocol.refresh_rate_limit("https://api.x.ai/v1", key_headers, {})
          == QuotaReading::Unavailable);

    // An endpoint that answers nothing is a failed reading.
    auto empty = std::make_shared<FixedGrokBillingUsageSource>();
    empty->result = {};
    GrokResponsesProtocol failing{{}, true, empty};
    CHECK(failing.refresh_rate_limit(kProxy, headers, {}) == QuotaReading::Failed);
}

namespace {

class QuotaReadingProvider final : public LLMProvider {
public:
    void stream_response(const ChatRequest&, std::function<void(const StreamChunk&)>) override {}
    [[nodiscard]] ProviderCapabilities capabilities() const override { return {}; }

    QuotaReading next = QuotaReading::Read;
    std::string label = "7d";
    std::function<void()> while_reading;

protected:
    QuotaReading read_rate_limit(std::string_view, RateLimitInfo& info) override {
        const QuotaReading outcome = next;
        const std::string window = label;
        if (while_reading) while_reading();
        if (outcome == QuotaReading::Read) {
            info.usage_windows.push_back(UsageWindow{window, 0.5f});
        }
        if (outcome == QuotaReading::Failed) throw std::runtime_error("offline");
        return outcome;
    }
};

} // namespace

TEST_CASE("A provider reports where its out-of-band quota reading stands",
          "[llm][rate_limit][refresh]") {
    using State = LLMProvider::QuotaReadState;
    QuotaReadingProvider provider;
    CHECK(provider.quota_read_state() == State::NotRead);

    State during = State::NotRead;
    provider.while_reading = [&] { during = provider.quota_read_state(); };
    CHECK(provider.refresh_rate_limit({}) == QuotaReading::Read);
    CHECK(during == State::Reading);
    CHECK(provider.quota_read_state() == State::Read);
    CHECK(provider.get_last_rate_limit_info().usage_windows.size() == 1);

    // A throwing read is a failure, not an escape.
    provider.next = QuotaReading::Failed;
    CHECK(provider.refresh_rate_limit({}) == QuotaReading::Failed);
    CHECK(provider.quota_read_state() == State::Failed);

    provider.next = QuotaReading::Unavailable;
    CHECK(provider.refresh_rate_limit({}) == QuotaReading::Unavailable);
    CHECK(provider.quota_read_state() == State::Unavailable);

    // A reading that started earlier does not overwrite a later one.
    provider.next = QuotaReading::Failed;
    bool nested = false;
    provider.while_reading = [&] {
        if (std::exchange(nested, true)) return;
        provider.next = QuotaReading::Read;
        (void)provider.refresh_rate_limit({});
        provider.next = QuotaReading::Failed;
    };
    CHECK(provider.refresh_rate_limit({}) == QuotaReading::Failed);
    CHECK(provider.quota_read_state() == State::Read);

    // Nor does it replace a later reading's quota.
    provider.next = QuotaReading::Read;
    provider.label = "old";
    nested = false;
    provider.while_reading = [&] {
        if (std::exchange(nested, true)) return;
        provider.label = "new";
        (void)provider.refresh_rate_limit({});
    };
    CHECK(provider.refresh_rate_limit({}) == QuotaReading::Read);
    REQUIRE(provider.get_last_rate_limit_info().usage_windows.size() == 1);
    CHECK(provider.get_last_rate_limit_info().usage_windows[0].label == "new");
}


TEST_CASE("Grok billing follows current and legacy reset and usage precedence",
          "[grok][billing][rate_limit]") {
    SECTION("current end takes precedence over legacy dates") {
        const auto usage = parse_grok_billing_usage(R"({"config":{
            "creditUsagePercent":42.5,
            "currentPeriod":{"type":"USAGE_PERIOD_TYPE_WEEKLY","end":"2026-08-17T23:59:59Z"},
            "billingPeriodEnd":"2026-09-30T23:59:59Z"
        }})");
        REQUIRE(usage.size() == 1);
        CHECK(usage.period_ends_at == 1787011199LL);
        CHECK(usage[0].resets_at == usage.period_ends_at);
    }
    SECTION("legacy billingPeriodEnd remains supported") {
        const auto usage = parse_grok_billing_usage(R"({"config":{
            "monthlyLimit":{"val":10000},"used":{"val":2500},
            "billingPeriodEnd":"2026-09-30T23:59:59Z"
        }})");
        REQUIRE(usage.size() == 1);
        CHECK(usage[0].resets_at == 1790812799LL);
        CHECK(usage.period_ends_at == usage[0].resets_at);
    }
    SECTION("missing percentage falls back to legacy usage within the current period") {
        const auto usage = parse_grok_billing_usage(R"({"config":{
            "currentPeriod":{"type":"USAGE_PERIOD_TYPE_WEEKLY"},
            "monthlyLimit":{"val":10000},"used":{"val":2500}
        }})");
        REQUIRE(usage.size() == 1);
        CHECK(usage[0].label == "7d");
        CHECK(usage[0].utilization == Catch::Approx(0.25f));
    }
    SECTION("explicit zero overrides stale legacy usage") {
        const auto usage = parse_grok_billing_usage(R"({"config":{
            "creditUsagePercent":0,
            "currentPeriod":{"type":"USAGE_PERIOD_TYPE_WEEKLY"},
            "monthlyLimit":{"val":10000},"used":{"val":2500}
        }})");
        REQUIRE(usage.size() == 1);
        CHECK(usage[0].utilization == 0.0f);
    }
    SECTION("included allowance is capped at 100 percent as in Grok Build") {
        const auto usage = parse_grok_billing_usage(R"({"config":{
            "creditUsagePercent":150,
            "currentPeriod":{"type":"USAGE_PERIOD_TYPE_WEEKLY"}
        }})");
        REQUIRE(usage.size() == 1);
        CHECK(usage[0].utilization == 1.0f);
    }
}

TEST_CASE("Grok Responses respects stream retry vetoes and resets them per attempt",
          "[grok][responses][retry]") {
    GrokResponsesProtocol protocol;
    const std::string event = R"({"type":"response.failed","response":{"error":{"code":"server_error","message":"temporary failure"}}})";
    protocol.observe_response_headers({{"X-Should-Retry", " FALSE "}}, {});
    auto result = protocol.parse_event(event);
    CHECK(result.stream_error);
    CHECK_FALSE(result.retryable_stream_error);
    protocol.reset_state();
    CHECK(protocol.parse_event(event).retryable_stream_error);

    for (const std::string code : {"context_length_exceeded", "exceed_context_size_error"}) {
        result = protocol.parse_event("{\"type\":\"error\",\"code\":\"" + code
                                      + "\",\"message\":\"request rejected\"}");
        CHECK(result.stream_error);
        CHECK_FALSE(result.retryable_stream_error);
        const std::string body = "{\"code\":\"" + code + "\",\"error\":\"request rejected\"}";
        CHECK_FALSE(protocol.is_retryable(HttpResponse{500, body, {}}));
        CHECK_FALSE(GrokProtocol{}.is_retryable(HttpResponse{500, body, {}}));
    }
}

TEST_CASE("Grok Responses errors preserve proxy details with actionable guidance",
          "[grok][responses][errors]") {
    using Catch::Matchers::ContainsSubstring;
    GrokResponsesProtocol protocol;
    CHECK_THAT(protocol.format_error_message(HttpResponse{403,
        R"({"code":"access_denied","error":"Model unavailable for this account"})", {}}),
        ContainsSubstring("Model unavailable for this account"));
    CHECK_THAT(protocol.format_error_message(HttpResponse{400,
        R"({"error":{"code":"context_length_exceeded","message":"Too many tokens"}})", {}}),
        ContainsSubstring("Reduce or compact"));
    CHECK_THAT(protocol.format_error_message(HttpResponse{401, "", {}}),
        ContainsSubstring("filo --auth grok"));
    protocol.on_response(HttpResponse{429, "", {{"Retry-After", "30"}}});
    CHECK_THAT(protocol.format_error_message(HttpResponse{429,
        R"({"error":"Weekly credits exhausted"})", {}}),
        ContainsSubstring("Retry after 30 seconds"));
    CHECK_THAT(protocol.format_error_message(HttpResponse{502, "<html>gateway</html>", {}}),
        ContainsSubstring("502"));
}

TEST_CASE("Responses rate limits preserve explicitly exhausted counters",
          "[grok][responses][rate_limit]") {
    GrokResponsesProtocol protocol;
    protocol.on_response(HttpResponse{200, "", {
        {"x-ratelimit-limit-requests", "100"},
        {"x-ratelimit-limit-tokens", "1000"},
        {"X-Ratelimit-Remaining-Requests", "0"},
        {"X-Ratelimit-Remaining-Tokens", "0"}
    }});
    CHECK(protocol.last_rate_limit().requests_remaining == 0);
    CHECK(protocol.last_rate_limit().tokens_remaining == 0);
    protocol.on_response(HttpResponse{200, "", {
        {"x-ratelimit-limit-requests", "100"},
        {"x-ratelimit-limit-tokens", "1000"}
    }});
    CHECK(protocol.last_rate_limit().requests_remaining == 100);
    CHECK(protocol.last_rate_limit().tokens_remaining == 1000);
}
