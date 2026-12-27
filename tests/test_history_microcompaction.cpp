#include "core/agent/HistoryMicrocompaction.hpp"
#include "core/agent/ToolResultStore.hpp"

#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <string>
#include <vector>

using core::agent::history_microcompaction::kClearedToolResult;
using core::agent::history_microcompaction::microcompact;
using core::agent::history_microcompaction::Report;
using core::agent::history_microcompaction::Settings;
using core::llm::ContentPart;
using core::llm::Message;
using core::llm::ToolCall;

namespace {

using Clock = std::chrono::system_clock;

/// One assistant tool call followed by its result, as the Agent records them.
void append_tool_turn(std::vector<Message>& history, std::string id,
                      std::string tool, std::string result) {
    Message call;
    call.role = "assistant";
    call.tool_calls.push_back(ToolCall{
        .id = std::move(id), .type = "function",
        .function = {.name = std::move(tool), .arguments = "{}"}});
    history.push_back(std::move(call));
    Message answer;
    answer.role = "tool";
    answer.tool_call_id = history.back().tool_calls[0].id;
    answer.content = std::move(result);
    history.push_back(std::move(answer));
}

std::vector<Message> history_with_results(std::size_t count, std::size_t chars_each,
                                          std::string tool = "read") {
    std::vector<Message> history;
    for (std::size_t i = 0; i < count; ++i) {
        append_tool_turn(history, "call_" + std::to_string(i), tool,
                         std::string(chars_each, 'x'));
    }
    return history;
}

std::size_t live_result_chars(const std::vector<Message>& history) {
    std::size_t total = 0;
    for (const auto& message : history) {
        if (message.role == "tool" && message.content != kClearedToolResult) {
            total += message.content.size();
        }
    }
    return total;
}

const Message& tool_result(const std::vector<Message>& history, std::string_view id) {
    for (const auto& message : history) {
        if (message.role == "tool" && message.tool_call_id == id) return message;
    }
    FAIL("no tool result for " << id);
    return history.front();
}

} // namespace

TEST_CASE("Microcompaction leaves a small history alone", "[microcompact]") {
    auto history = history_with_results(10, 10'000); // 100k chars < 500k
    const auto report = microcompact(history, std::nullopt, Clock::now());
    CHECK_FALSE(report.changed());
    CHECK(report.trigger.empty());
    CHECK(live_result_chars(history) == 100'000);
}

TEST_CASE("Microcompaction size trigger clears oldest down to half the threshold",
          "[microcompact]") {
    // 60 results x 10k = 600k chars > 500k; watermark 250k.
    auto history = history_with_results(60, 10'000);
    const auto report = microcompact(history, std::nullopt, Clock::now());
    REQUIRE(report.changed());
    CHECK(report.trigger == "size");
    CHECK(report.tool_chars_before == 600'000);
    CHECK(report.tool_chars_after <= 250'000);
    // Clearing spends down to the watermark: the oldest 35 go, the rest stay.
    for (std::size_t i = 0; i < 35; ++i) {
        CAPTURE(i);
        CHECK(tool_result(history, "call_" + std::to_string(i)).content
              == kClearedToolResult);
    }
    for (std::size_t i = 35; i < 60; ++i) {
        CAPTURE(i);
        CHECK(tool_result(history, "call_" + std::to_string(i)).content.size() == 10'000);
    }
    CHECK(report.tools_cleared == 35);
    CHECK(report.media_cleared == 0);
    CHECK(report.tokens_saved > 0);
    // A second pass right away changes nothing: the watermark holds.
    const auto again = microcompact(history, std::nullopt, Clock::now());
    CHECK_FALSE(again.changed());
}

TEST_CASE("Microcompaction never clears errors, offloads, empties or placeholders",
          "[microcompact]") {
    std::vector<Message> history;
    append_tool_turn(history, "err", "read", R"({"isError":true,"error":"boom"})");
    append_tool_turn(history, "off", "read",
                     R"({"output":"preview","offload":{"reference":"abc","reader":"read_tool_result"}})");
    append_tool_turn(history, "plain", "read",
                     "text\n\n[The full output (9000 bytes) is saved: read_tool_result with reference \"abc\" returns it, paged by offset and limit.]");
    append_tool_turn(history, "fallback", "read",
                     R"({"offloaded":true,"reference":"abc","reader":"read_tool_result","preview":"p"})");
    append_tool_turn(history, "skill", "read",
                     "<skill_content name=\"x\">steps</skill_content>" + std::string(9'000, 'x'));
    append_tool_turn(history, "empty", "read", "");
    append_tool_turn(history, "done", "read", std::string(kClearedToolResult));
    // Enough spendable bulk to arm the trigger around the protected results.
    for (std::size_t i = 0; i < 60; ++i) {
        append_tool_turn(history, "bulk_" + std::to_string(i), "read",
                         std::string(10'000, 'x'));
    }
    const auto report = microcompact(history, std::nullopt, Clock::now());
    REQUIRE(report.changed());
    CHECK(tool_result(history, "err").content.find("isError") != std::string::npos);
    CHECK(tool_result(history, "off").content.find("offload") != std::string::npos);
    CHECK(tool_result(history, "plain").content.find("read_tool_result with reference")
          != std::string::npos);
    CHECK(tool_result(history, "fallback").content.find("offloaded") != std::string::npos);
    CHECK(tool_result(history, "skill").content.starts_with("<skill_content"));
    CHECK(tool_result(history, "empty").content.empty());
    CHECK(tool_result(history, "done").content == kClearedToolResult);
    // The five most recent spendable results are the last five bulk ones.
    for (std::size_t i = 55; i < 60; ++i) {
        CHECK(tool_result(history, "bulk_" + std::to_string(i)).content.size() == 10'000);
    }
}

TEST_CASE("Microcompaction spares tools whose output cannot be reproduced",
          "[microcompact]") {
    std::vector<Message> history;
    for (const auto* tool : {"task", "fork", "conversation", "read_tool_result",
                             "AskUserQuestion", "advisor", "review", "activate_skill"}) {
        append_tool_turn(history, std::string("id_") + tool, tool,
                         std::string(80'000, 'x'));
    }
    const auto report = microcompact(history, std::nullopt, Clock::now());
    CHECK_FALSE(report.changed());
    CHECK(live_result_chars(history) == 8 * 80'000);
}

TEST_CASE("Microcompaction idle trigger clears old results and media below the size threshold",
          "[microcompact]") {
    auto history = history_with_results(8, 1'000); // 8k chars, far below 500k
    // Six old media parts and one recent one: the keep budget protects the
    // five most recent, so the two oldest are reclaimed.
    Message old_media;
    old_media.role = "user";
    for (int i = 0; i < 6; ++i) {
        old_media.content_parts.push_back(
            i % 2 == 0 ? ContentPart::make_image("/tmp/a.png", "image/png")
                       : ContentPart::make_video("/tmp/b.mp4", "video/mp4"));
    }
    history.insert(history.begin(), std::move(old_media));
    Message recent_media;
    recent_media.role = "user";
    recent_media.content_parts.push_back(ContentPart::make_image("/tmp/c.png", "image/png"));
    history.push_back(std::move(recent_media));

    const auto now = Clock::now();
    const auto report = microcompact(history, now - std::chrono::minutes(61), now);
    REQUIRE(report.changed());
    CHECK(report.trigger == "idle");
    // Eight results: the trailing one is the pending batch, five more are
    // the committed keep budget — the oldest two go.
    CHECK(report.tools_cleared == 2);
    CHECK(tool_result(history, "call_0").content == kClearedToolResult);
    CHECK(tool_result(history, "call_1").content == kClearedToolResult);
    CHECK(tool_result(history, "call_2").content.size() == 1'000);
    CHECK(tool_result(history, "call_7").content.size() == 1'000);
    // The oldest committed media part becomes a text placeholder; the keep
    // budget and the pending message protect the rest.
    CHECK(report.media_cleared == 1);
    const auto& front = history.front();
    REQUIRE(front.content_parts.size() == 6);
    CHECK(front.content_parts[0].type == core::llm::ContentPartType::Text);
    CHECK(front.content_parts[0].text == "[Old inline media cleared: image/png]");
    CHECK(front.content_parts[0].url.empty());
    CHECK(front.content_parts[1].type == core::llm::ContentPartType::Video);
    CHECK(history.back().content_parts[0].type == core::llm::ContentPartType::Image);
    // Idempotent: nothing left to clear on the next step.
    const auto again = microcompact(history, now - std::chrono::minutes(61), now);
    CHECK_FALSE(again.changed());
}

TEST_CASE("Microcompaction idle trigger needs a known last exchange", "[microcompact]") {
    auto history = history_with_results(8, 1'000);
    const auto report = microcompact(history, std::nullopt, Clock::now());
    CHECK_FALSE(report.changed());
}

TEST_CASE("Microcompaction size trigger leaves media alone", "[microcompact]") {
    auto history = history_with_results(60, 10'000);
    Message media;
    media.role = "user";
    media.content_parts.push_back(ContentPart::make_image("/tmp/a.png", "image/png"));
    history.insert(history.begin(), std::move(media));
    const auto report = microcompact(history, std::nullopt, Clock::now());
    REQUIRE(report.changed());
    CHECK(report.trigger == "size");
    CHECK(report.media_cleared == 0);
    CHECK(history.front().content_parts[0].type == core::llm::ContentPartType::Image);
}

TEST_CASE("Microcompaction honors disabled triggers and a zero keep budget",
          "[microcompact]") {
    Settings settings;
    settings.tool_results_total_chars_threshold = 0;
    auto history = history_with_results(60, 10'000);
    CHECK_FALSE(microcompact(history, std::nullopt, Clock::now(), settings).changed());

    settings = Settings{};
    settings.keep_recent = 0;
    history = history_with_results(60, 10'000);
    const auto report = microcompact(history, std::nullopt, Clock::now(), settings);
    REQUIRE(report.changed());
    // Nothing protected: clearing spends down to the watermark exactly.
    CHECK(report.tool_chars_after <= 250'000);
    CHECK(report.tools_cleared == 35);
}

TEST_CASE("Microcompaction resolves tool aliases like the permission gate",
          "[microcompact]") {
    std::vector<Message> history;
    for (std::size_t i = 0; i < 60; ++i) {
        append_tool_turn(history, "call_" + std::to_string(i), "shell",
                         std::string(10'000, 'x'));
    }
    const auto report = microcompact(history, std::nullopt, Clock::now());
    REQUIRE(report.changed());
    CHECK(report.tools_cleared == 35);
}

TEST_CASE("Microcompaction never clears a pending tool-result batch the model has not read",
          "[microcompact][regression]") {
    // 60 committed results (600k) followed by a parallel batch of six large
    // results the next request is about to deliver: the whole batch stays,
    // even though it exceeds the keep budget on its own.
    auto history = history_with_results(55, 10'000);
    Message call;
    call.role = "assistant";
    for (int i = 0; i < 6; ++i) {
        call.tool_calls.push_back(ToolCall{
            .id = "pending_" + std::to_string(i), .type = "function",
            .function = {.name = "read", .arguments = "{}"}});
    }
    history.push_back(std::move(call));
    for (int i = 0; i < 6; ++i) {
        Message answer;
        answer.role = "tool";
        answer.tool_call_id = "pending_" + std::to_string(i);
        answer.content = std::string(100'000, 'x');
        history.push_back(std::move(answer));
    }
    const auto report = microcompact(history, std::nullopt, Clock::now());
    REQUIRE(report.changed());
    for (int i = 0; i < 6; ++i) {
        CAPTURE(i);
        CHECK(tool_result(history, "pending_" + std::to_string(i)).content.size()
              == 100'000);
    }
    // The committed keep budget still protects the five newest committed.
    for (std::size_t i = 50; i < 55; ++i) {
        CAPTURE(i);
        CHECK(tool_result(history, "call_" + std::to_string(i)).content.size() == 10'000);
    }
    CHECK(tool_result(history, "call_0").content == kClearedToolResult);
}

TEST_CASE("Microcompaction keeps every attachment of the pending user message",
          "[microcompact][regression]") {
    auto history = history_with_results(4, 1'000);
    Message old_media;
    old_media.role = "user";
    for (int i = 0; i < 6; ++i) {
        old_media.content_parts.push_back(ContentPart::make_image("/tmp/old.png", "image/png"));
    }
    history.insert(history.begin(), std::move(old_media));
    // The new prompt carries six images after a long idle: none may be
    // cleared before the model sees them.
    Message prompt;
    prompt.role = "user";
    prompt.content = "look at these";
    for (int i = 0; i < 6; ++i) {
        prompt.content_parts.push_back(ContentPart::make_image("/tmp/new.png", "image/png"));
    }
    history.push_back(std::move(prompt));
    const auto now = Clock::now();
    const auto report = microcompact(history, now - std::chrono::minutes(61), now);
    REQUIRE(report.changed());
    CHECK(report.media_cleared == 1); // only the oldest committed part
    const auto& back = history.back();
    REQUIRE(back.content_parts.size() == 6);
    for (const auto& part : back.content_parts) {
        CHECK(part.type == core::llm::ContentPartType::Image);
    }
}

TEST_CASE("Microcompaction counts the read results it clears", "[microcompact]") {
    std::vector<Message> history;
    for (std::size_t i = 0; i < 60; ++i) {
        append_tool_turn(history, "call_" + std::to_string(i),
                         i % 2 == 0 ? "read" : "grep_search", std::string(10'000, 'x'));
    }
    const auto report = microcompact(history, std::nullopt, Clock::now());
    REQUIRE(report.tools_cleared == 35);
    // The oldest 35 alternate read/grep starting with a read: 18 reads.
    CHECK(report.reads_cleared == 18);
}

TEST_CASE("Microcompaction clears output that merely quotes an offload envelope",
          "[microcompact][regression]") {
    // A search over source code that mentions the envelope keys is ordinary
    // output: only the exact structural markers protect a result.
    std::vector<Message> history;
    append_tool_turn(history, "quoted", "grep_search",
                     R"({"matches":[{"text":"fragment += R\"(\"offload\":)\";"}]})"
                         + std::string(10'000, 'x'));
    for (std::size_t i = 0; i < 60; ++i) {
        append_tool_turn(history, "bulk_" + std::to_string(i), "read",
                         std::string(10'000, 'x'));
    }
    const auto report = microcompact(history, std::nullopt, Clock::now());
    REQUIRE(report.changed());
    CHECK(tool_result(history, "quoted").content == kClearedToolResult);
}

TEST_CASE("Microcompaction idle trigger removes tool-result media into the content",
          "[microcompact][regression]") {
    // Old image reads: each result carries its image as a media part. A tool
    // result never holds text parts, so a cleared image leaves the parts and
    // is noted in the content instead.
    std::vector<Message> history;
    for (std::size_t i = 0; i < 8; ++i) {
        append_tool_turn(history, "img_" + std::to_string(i), "read",
                         R"({"path":"shot.png"})");
        history.back().content_parts.push_back(
            ContentPart::make_image("/tmp/shot.png", "image/png"));
    }
    const auto now = Clock::now();
    const auto report = microcompact(history, now - std::chrono::minutes(61), now);
    REQUIRE(report.changed());
    // Eight media parts: the trailing one is pending, five are kept.
    CHECK(report.media_cleared == 2);
    for (const auto* id : {"img_0", "img_1"}) {
        CAPTURE(id);
        const auto& cleared = tool_result(history, id);
        CHECK(cleared.content_parts.empty());
        CHECK(cleared.content == std::string(kClearedToolResult)
              + "\n[Old inline media cleared: image/png]");
    }
    const auto& kept = tool_result(history, "img_2");
    REQUIRE(kept.content_parts.size() == 1);
    CHECK(kept.content_parts[0].type == core::llm::ContentPartType::Image);
    // A cleared result with its media note is not cleared again.
    const auto again = microcompact(history, now - std::chrono::minutes(61), now);
    CHECK_FALSE(again.changed());
}

TEST_CASE("Microcompaction idle trigger reclaims media of cleared and non-compactable results",
          "[microcompact][regression]") {
    std::vector<Message> history;
    // A result an earlier size pass already cleared, and a subagent delivery
    // the text pass never touches: both still carry an old image.
    append_tool_turn(history, "cleared", "read", std::string(kClearedToolResult));
    history.back().content_parts.push_back(ContentPart::make_image("/tmp/a.png", "image/png"));
    append_tool_turn(history, "delivery", "task", "worker report");
    history.back().content_parts.push_back(ContentPart::make_image("/tmp/b.png", "image/png"));
    // Five newer images fill the keep budget, plus a pending turn.
    for (std::size_t i = 0; i < 6; ++i) {
        append_tool_turn(history, "new_" + std::to_string(i), "read", R"({"path":"n.png"})");
        history.back().content_parts.push_back(ContentPart::make_image("/tmp/n.png", "image/png"));
    }
    const auto now = Clock::now();
    const auto report = microcompact(history, now - std::chrono::minutes(61), now);
    REQUIRE(report.changed());
    CHECK(report.media_cleared == 2);
    CHECK(tool_result(history, "cleared").content_parts.empty());
    CHECK(tool_result(history, "delivery").content_parts.empty());
    CHECK(tool_result(history, "delivery").content
          == "worker report\n[Old inline media cleared: image/png]");
}

TEST_CASE("Microcompaction keeps the reference and reminders after a saved preview", "[microcompact]") {
    using core::agent::ToolResultStore;
    const core::agent::StoredToolResult saved{.reference = "s/a.result", .original_bytes = 9000};
    std::vector<Message> history;
    append_tool_turn(history, "read", "read", R"({"text":"example"})");
    ToolResultStore::attach_reference(history.back(), saved);
    history.back().content += "\nReminder";
    append_tool_turn(history, "page", "fetch_url", "quoted \"text\"");
    ToolResultStore::attach_reference(history.back(), saved);
    for (const auto* script : {"exec", "wait"}) {
        append_tool_turn(history, script, script, "output");
        ToolResultStore::attach_plain_reference(history.back(), saved);
    }
    append_tool_turn(history, "unsaved", "exec", "only copy");
    append_tool_turn(history, "recent", "read", R"({"text":"recent"})");
    ToolResultStore::attach_reference(history.back(), saved);
    append_tool_turn(history, "pending", "wait", "pending");
    ToolResultStore::attach_plain_reference(history.back(), saved);

    const auto now = Clock::now();
    const auto last = now - std::chrono::hours(2);
    const Settings restricted{.keep_recent = 1, .can_read_saved_results = false};
    CHECK_FALSE(microcompact(history, last, now, restricted).changed());
    const Settings settings{.keep_recent = 1};
    const auto report = microcompact(history, last, now, settings);
    CHECK(report.tools_cleared == 4);
    CHECK(report.reads_cleared == 1);
    Message stub{.content = "{}"};
    ToolResultStore::attach_reference(stub, saved);
    CHECK(tool_result(history, "read").content == stub.content + "\nReminder");
    CHECK(tool_result(history, "page").content ==
          R"({"offloaded":true,"reference":"s/a.result","reader":"read_tool_result"})");
    for (const auto* script : {"exec", "wait"}) {
        const auto& result = tool_result(history, script);
        CHECK(result.content.starts_with("[The full output"));
        CHECK(result.content.contains(saved.reference));
        CHECK(result.tool_preview.length == 0);
    }
    CHECK(tool_result(history, "unsaved").content == "only copy");
    CHECK(tool_result(history, "recent").content.contains("recent"));
    CHECK(tool_result(history, "pending").content.starts_with("pending"));
    CHECK_FALSE(microcompact(history, last, now, settings).changed());
}

TEST_CASE("The size watermark counts the bytes retained for recovery", "[microcompact]") {
    std::vector<Message> history;
    for (int i = 0; i < 10; ++i) {
        append_tool_turn(history, std::to_string(i), "read", std::string(500, 'x'));
        core::agent::ToolResultStore::attach_reference(history.back(), {.reference = "s/a.result"});
    }
    const Settings settings{.tool_results_total_chars_threshold = 5000, .keep_recent = 1};
    const auto report = microcompact(history, std::nullopt, Clock::now(), settings);
    CHECK(report.tool_chars_after == live_result_chars(history));
    CHECK(report.tool_chars_after <= 2500);
    CHECK_FALSE(microcompact(history, std::nullopt, Clock::now(), settings).changed());
}
