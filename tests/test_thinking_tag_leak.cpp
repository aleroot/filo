#include <catch2/catch_test_macros.hpp>

#include "core/llm/Models.hpp"
#include "core/llm/protocols/DashScopeProtocol.hpp"
#include "core/llm/protocols/QwenSubscriptionProtocol.hpp"
#include "core/llm/protocols/ThinkingTagLeak.hpp"
#include "core/utils/JsonUtils.hpp"

#include <format>
#include <string>
#include <vector>

using namespace core::llm;
using namespace core::llm::protocols;
using thinking_tags::PrefixState;

namespace {

struct Delta {
    std::string content;
    std::string reasoning;
    std::string finish;
    bool tool_call = false;
};

[[nodiscard]] std::string event(const Delta& delta) {
    std::string body = R"(data: {"choices":[{"delta":{)";
    bool first = true;
    const auto field = [&](std::string_view name, const std::string& value) {
        if (value.empty()) return;
        if (!first) body += ',';
        first = false;
        body += std::format(R"("{}":"{}")", name, core::utils::escape_json_string(value));
    };
    field("content", delta.content);
    field("reasoning_content", delta.reasoning);
    if (delta.tool_call) {
        if (!first) body += ',';
        body += R"("tool_calls":[{"index":0,"id":"call_1","type":"function",)"
                R"("function":{"name":"read","arguments":"{\"path\":\"a\"}"}}])";
    }
    body += "}";
    body += delta.finish.empty() ? R"(,"finish_reason":null)"
                                 : std::format(R"(,"finish_reason":"{}")", delta.finish);
    body += "}]}";
    return body;
}

struct Attempt {
    std::string content;
    std::string reasoning;
    bool tool_calls = false;
    bool leaked = false;
    bool retryable = false;
    /// Content released before the verdict: a retry could not take it back.
    std::string content_before_leak;
};

[[nodiscard]] Attempt run(ApiProtocolBase& protocol, const std::vector<Delta>& deltas) {
    Attempt attempt;
    std::vector<std::string> events;
    for (const auto& delta : deltas) events.push_back(event(delta));
    events.emplace_back("data: [DONE]");
    for (const auto& raw : events) {
        auto result = protocol.parse_event(raw);
        if (result.stream_error) {
            attempt.leaked = result.stream_error_type == ThinkingTagLeakGuard::kLeakErrorType;
            attempt.retryable = result.retryable_stream_error;
            attempt.content_before_leak = attempt.content;
            return attempt;
        }
        for (const auto& chunk : result.chunks) {
            attempt.content += chunk.content;
            attempt.reasoning += chunk.reasoning_content;
            attempt.tool_calls = attempt.tool_calls || !chunk.tools.empty();
        }
    }
    return attempt;
}

[[nodiscard]] DashScopeProtocol dashscope_for(std::string model) {
    DashScopeProtocol protocol;
    ChatRequest request;
    request.model = std::move(model);
    protocol.prepare_request(request);
    return protocol;
}

} // namespace

TEST_CASE("Thinking-tag prefixes classify the way Qwen Code does", "[qwen][thinking_tags]") {
    using thinking_tags::classify_prefix;
    CHECK(classify_prefix("", false) == PrefixState::Clean);
    CHECK(classify_prefix("Hello", false) == PrefixState::Clean);
    CHECK(classify_prefix("<div>", false) == PrefixState::Clean);
    CHECK(classify_prefix("<th", false) == PrefixState::Pending);
    CHECK(classify_prefix("  <think>", false) == PrefixState::Pending);
    CHECK(classify_prefix("<think>\nplanning", false) == PrefixState::Pending);
    CHECK(classify_prefix("<think>\nplanning", true) == PrefixState::Leaked);
    CHECK(classify_prefix("<THINKING>plan</THINKING>", true) == PrefixState::Clean);
    CHECK(classify_prefix("<think></think>Answer", true) == PrefixState::Clean);
    CHECK(classify_prefix("<think>a <think>b</think>", false) == PrefixState::Suspicious);
    CHECK(classify_prefix("<think>a <think>b</think>", true) == PrefixState::Leaked);
    CHECK(thinking_tags::can_be_standalone_tag_prefix("</thin"));
    CHECK(thinking_tags::can_be_standalone_tag_prefix("<thinking >  "));
    CHECK_FALSE(thinking_tags::can_be_standalone_tag_prefix("<thinker"));
}

TEST_CASE("An answer that opens an unclosed thinking block is retried, then released",
          "[qwen][thinking_tags][retry]") {
    auto protocol = dashscope_for("qwen3.8-max");
    const std::vector<Delta> leak{
        {.content = "<think>\nThe user wants"},
        {.content = " a summary."},
        {.content = "", .finish = "stop"},
    };
    for (int retry = 0; retry < ThinkingTagLeakGuard::kMaxLeakRetries; ++retry) {
        CAPTURE(retry);
        const auto attempt = run(protocol, leak);
        CHECK(attempt.leaked);
        CHECK(attempt.retryable);
        // Nothing was shown, so the retry has nothing to take back.
        CHECK(attempt.content_before_leak.empty());
        protocol.reset_attempt_state();
    }
    // Retries spent: the model's own text, rather than an error.
    const auto last = run(protocol, leak);
    CHECK_FALSE(last.leaked);
    CHECK(last.content == "<think>\nThe user wants a summary.");
}

TEST_CASE("Text that only looks like a tag is released unchanged", "[qwen][thinking_tags]") {
    SECTION("Balanced block, as Qwen Code keeps it") {
        auto protocol = dashscope_for("qwen4-max");
        const auto attempt = run(protocol, {{.content = "<think>x</think>"}, {.content = "Answer", .finish = "stop"}});
        CHECK_FALSE(attempt.leaked);
        CHECK(attempt.content == "<think>x</think>Answer");
    }
    SECTION("Other markup split mid-tag") {
        auto protocol = dashscope_for("qwen4-max");
        const auto attempt = run(protocol, {{.content = "<t"}, {.content = "able>"}, {.content = "</table>", .finish = "stop"}});
        CHECK_FALSE(attempt.leaked);
        CHECK(attempt.content == "<table></table>");
    }
    SECTION("A prefix repeated while it is undecided") {
        auto protocol = dashscope_for("qwen4-max");
        const auto attempt = run(protocol, {{.content = "<t"}, {.content = "<t"}, {.content = "able>", .finish = "stop"}});
        CHECK_FALSE(attempt.leaked);
        CHECK(attempt.content == "<t<table>");
    }
    SECTION("Plain prose") {
        auto protocol = dashscope_for("qwen4-max");
        const auto attempt = run(protocol, {{.reasoning = "Plan."}, {.content = "Hello\nworld", .finish = "stop"}});
        CHECK(attempt.content == "Hello\nworld");
        CHECK(attempt.reasoning == "Plan.");
    }
}

TEST_CASE("An orphan closing tag ending a finished answer is removed", "[qwen][thinking_tags]") {
    SECTION("Prose") {
        auto protocol = dashscope_for("qwen4-max");
        const auto attempt = run(protocol, {{.content = "Done."}, {.content = "\n</think>"}, {.content = "\n", .finish = "stop"}});
        CHECK_FALSE(attempt.leaked);
        CHECK(attempt.content == "Done.");
    }
    SECTION("A truncated answer keeps it") {
        auto protocol = dashscope_for("qwen4-max");
        const auto attempt = run(protocol, {{.content = "Done.\n</think>", .finish = "length"}});
        CHECK(attempt.content == "Done.\n</think>");
    }
    SECTION("Quoted markup keeps it") {
        auto protocol = dashscope_for("qwen4-max");
        const auto attempt = run(protocol, {{.content = "Use `<think>` like:\n</think>", .finish = "stop"}});
        CHECK(attempt.content == "Use `<think>` like:\n</think>");
    }
}

TEST_CASE("Qwen3 parses a tagged block after its reasoning as more reasoning",
          "[qwen][thinking_tags]") {
    SECTION("Closed block") {
        auto protocol = dashscope_for("qwen3.8-max");
        const auto attempt = run(protocol, {
            {.reasoning = "First."},
            {.content = "<think>Second.</th"},
            {.content = "ink>Answer", .finish = "stop"},
        });
        CHECK_FALSE(attempt.leaked);
        CHECK(attempt.reasoning == "First.Second.");
        CHECK(attempt.content == "Answer");
    }
    SECTION("Unclosed block") {
        auto protocol = dashscope_for("qwen3.8-max");
        const auto attempt = run(protocol, {{.reasoning = "First."}, {.content = "<think>Second.", .finish = "stop"}});
        CHECK(attempt.leaked);
    }
    SECTION("Other models treat the same tag as a leak") {
        auto protocol = dashscope_for("qwen4-max");
        const auto attempt = run(protocol, {{.reasoning = "First."}, {.content = "<think>Second.</think>Answer", .finish = "stop"}});
        CHECK(attempt.leaked);
        CHECK(attempt.content_before_leak.empty());
    }
}

TEST_CASE("A lone closing tag after reasoning passes only with a tool call",
          "[qwen][thinking_tags]") {
    SECTION("Tool call: the tag is dropped") {
        auto protocol = dashscope_for("qwen4-max");
        const auto attempt = run(protocol, {
            {.reasoning = "Read it."},
            {.content = "</think>"},
            {.finish = "tool_calls", .tool_call = true},
        });
        CHECK_FALSE(attempt.leaked);
        CHECK(attempt.content.empty());
        CHECK(attempt.tool_calls);
    }
    SECTION("Prose after the tag") {
        auto protocol = dashscope_for("qwen4-max");
        const auto attempt = run(protocol, {
            {.reasoning = "Read it."},
            {.content = "</think>"},
            {.content = "Answer", .finish = "stop"},
        });
        CHECK(attempt.leaked);
    }
}

TEST_CASE("Tags inside the reasoning hold the answer until it is judged",
          "[qwen][thinking_tags]") {
    auto protocol = dashscope_for("qwen4-max");
    const auto attempt = run(protocol, {
        {.reasoning = "Plan </think>"},
        {.content = "Answer"},
        {.content = "\n</think>\nmore", .finish = "stop"},
    });
    CHECK(attempt.leaked);
    CHECK(attempt.content_before_leak.empty());
}

TEST_CASE("A tag split across reasoning deltas is still seen", "[qwen][thinking_tags]") {
    auto protocol = dashscope_for("qwen4-max");
    const auto attempt = run(protocol, {
        {.reasoning = "Plan <thi"},
        {.reasoning = "nk> more"},
        {.content = "Answer"},
        {.content = "\n</think>\nmore", .finish = "stop"},
    });
    CHECK(attempt.leaked);
    CHECK(attempt.content_before_leak.empty());
}

TEST_CASE("Qwen Subscription guards its answers too", "[qwen][subscription][thinking_tags]") {
    QwenSubscriptionProtocol protocol;
    ChatRequest request;
    request.model = "qwen4-max";
    protocol.prepare_request(request);
    const auto attempt = run(protocol, {{.content = "<think>\nplanning", .finish = "stop"}});
    CHECK(attempt.leaked);
    CHECK(attempt.retryable);
}
