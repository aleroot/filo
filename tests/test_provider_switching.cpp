// A conversation that moves between providers and models, even on every
// turn: what each request carries, how its context is measured, and which
// server-side state may continue it.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "TestSessionContext.hpp"
#include "core/agent/Agent.hpp"
#include "core/config/ConfigManager.hpp"
#include "core/context/ContextCalibration.hpp"
#include "core/context/ContextWindowTracker.hpp"
#include "core/llm/ConversationDigest.hpp"
#include "core/llm/ProviderDefinition.hpp"
#include "core/llm/ProviderFactory.hpp"
#include "core/llm/ToolCallIds.hpp"
#include "core/llm/protocols/AnthropicProtocol.hpp"
#include "core/llm/protocols/DashScopeProtocol.hpp"
#include "core/llm/protocols/KimiProtocol.hpp"
#include "core/llm/protocols/MistralProtocol.hpp"
#include "core/llm/protocols/OpenAIProtocol.hpp"
#include "core/llm/protocols/OpenAIResponsesProtocol.hpp"
#include "core/session/SessionStore.hpp"
#include "core/tools/ToolManager.hpp"

#include <chrono>
#include <filesystem>
#include <format>
#include <future>

using namespace core::llm;
using Catch::Matchers::ContainsSubstring;

namespace {

Message user_message(std::string text) { return {.role = "user", .content = std::move(text)}; }
Message assistant_message(std::string text) { return {.role = "assistant", .content = std::move(text)}; }
Message system_message(std::string text) { return {.role = "system", .content = std::move(text)}; }

Message assistant_call(std::string id) {
    Message message{.role = "assistant"};
    message.tool_calls.push_back(ToolCall{.id = std::move(id), .function = {.name = "read", .arguments = "{}"}});
    return message;
}

Message tool_result(std::string id) {
    return {.role = "tool", .content = "ok", .name = "read", .tool_call_id = std::move(id)};
}

/// Streams @p reply (a raw event, if any) on @p stream, then completes the
/// request as response @p id.
void complete(protocols::ApiProtocolBase& stream, std::string_view id, std::string_view reply = {}) {
    if (!reply.empty()) (void)stream.parse_event(reply);
    const auto parsed = stream.parse_event(std::format(
        "event: response.completed\n"
        "data: {{\"type\":\"response.completed\",\"response\":{{\"id\":\"{}\","
        "\"usage\":{{\"input_tokens\":10,\"output_tokens\":2}}}}}}",
        id));
    REQUIRE(parsed.done);
    stream.on_response(protocols::HttpResponse{200, "", cpr::Header{}});
}

/// The previous_response_id a DashScope Responses request for @p messages gets.
std::string chained_id(protocols::ApiProtocolBase& owner, std::vector<Message> messages,
                       std::string model = "qwen3.8-max") {
    auto stream = owner.clone();
    ChatRequest request;
    request.model = std::move(model);
    request.session_id = "session";
    request.messages = std::move(messages);
    stream->prepare_request(request);
    return request.previous_response_id;
}

/// A provider that reports the prompt size it was sent, measured under its
/// own key, with its own window.
class MeasuringProvider final : public LLMProvider {
public:
    MeasuringProvider(std::string key, int window, int32_t prompt_tokens)
        : key_(std::move(key)), window_(window), prompt_tokens_(prompt_tokens) {}

    void stream_response(const ChatRequest&, std::function<void(const StreamChunk&)> callback) override {
        set_last_usage(prompt_tokens_, 10);
        callback(StreamChunk::make_content("reply from " + key_));
        callback(StreamChunk::make_final());
    }
    [[nodiscard]] int max_context_size() const noexcept override { return window_; }
    [[nodiscard]] std::string context_key(std::string_view) const override { return key_; }

private:
    std::string key_;
    int window_;
    int32_t prompt_tokens_;
};

void run_turn(core::agent::Agent& agent, std::string text) {
    std::promise<void> done;
    agent.send_message(
        std::move(text), [](const std::string&) {}, [](const std::string&, const std::string&) {},
        [&] { done.set_value(); });
    done.get_future().wait();
}

} // namespace

TEST_CASE("The context gauge follows each provider's own measurement across switches",
          "[provider-switching][calibration][agent]") {
    auto qwen = std::make_shared<MeasuringProvider>("qwen", 1'000'000, 300'000);
    auto gpt = std::make_shared<MeasuringProvider>("gpt", 400'000, 200'000);
    auto agent = std::make_shared<core::agent::Agent>(
        qwen, core::tools::ToolManager::get_instance(), test_support::make_workspace_session_context());
    agent->set_active_model("qwen-model");

    run_turn(*agent, "first question");
    const auto on_qwen = agent->context_window_snapshot();
    CHECK(on_qwen.max_context_tokens == 1'000'000);
    CHECK(on_qwen.estimated_context_tokens >= 300'000);
    CHECK(on_qwen.estimated_context_tokens < 301'000);

    // A switch measures against the new model's window and never borrows
    // Qwen's measurement: until GPT reports, the estimate is its own.
    agent->set_provider(gpt);
    agent->set_active_model("gpt-model");
    const auto switched = agent->context_window_snapshot();
    CHECK(switched.max_context_tokens == 400'000);
    CHECK(switched.estimated_context_tokens < 100'000);

    run_turn(*agent, "second question");
    const auto on_gpt = agent->context_window_snapshot();
    CHECK(on_gpt.estimated_context_tokens >= 200'000);
    CHECK(on_gpt.estimated_context_tokens < 201'000);

    // Back on Qwen: its measurement still covers what it saw; only the turn
    // GPT served since is estimated.
    agent->set_provider(qwen);
    agent->set_active_model("qwen-model");
    const auto back = agent->context_window_snapshot();
    CHECK(back.max_context_tokens == 1'000'000);
    CHECK(back.estimated_context_tokens > 300'000);
    CHECK(back.estimated_context_tokens < 301'000);

    // A rewind (or compaction) rewrites the history: no stale measurement
    // survives it.
    agent->load_history({user_message("a different start")}, "", agent->get_mode());
    CHECK(agent->context_window_snapshot().estimated_context_tokens < 100'000);
}

TEST_CASE("A resumed conversation counts its context from the last measurement",
          "[provider-switching][calibration][agent]") {
    auto gpt = std::make_shared<MeasuringProvider>("gpt", 400'000, 200'000);
    auto agent = std::make_shared<core::agent::Agent>(
        gpt, core::tools::ToolManager::get_instance(), test_support::make_workspace_session_context());
    agent->set_active_model("gpt-model");
    run_turn(*agent, "first question");

    // The measurement rides on the last message the request carried: the
    // one before the reply.
    const auto history = agent->get_history();
    REQUIRE(history.size() >= 2);
    REQUIRE(history.back().role == "assistant");
    const std::size_t measured = history.size() - 2;
    CHECK(history[measured].reported_prompt.target == "gpt");
    CHECK(history[measured].reported_prompt.prompt_tokens == 200'000);
    CHECK(std::ranges::count_if(history, [](const Message& message) {
              return message.reported_prompt.prompt_tokens > 0;
          }) == 1);

    // It is saved and loaded with the session.
    const auto dir = std::filesystem::temp_directory_path()
        / std::format("filo-reported-prompt-{}",
                      std::chrono::steady_clock::now().time_since_epoch().count());
    core::session::SessionStore store(dir);
    core::session::SessionData data;
    data.session_id = "c0ffee01";
    data.created_at = core::session::SessionStore::now_iso8601();
    data.last_active_at = data.created_at;
    data.messages = history;
    REQUIRE(store.save(data));
    const auto loaded = store.load_by_id("c0ffee01");
    std::filesystem::remove_all(dir);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->messages.size() == history.size());
    CHECK(loaded->messages[measured].reported_prompt.target == "gpt");
    CHECK(loaded->messages[measured].reported_prompt.prompt_tokens == 200'000);
    CHECK(loaded->messages[measured].reported_prompt.tool_tokens.has_value());
    CHECK(loaded->messages[measured].reported_prompt.tool_tokens
          == history[measured].reported_prompt.tool_tokens);
    CHECK(loaded->messages[measured].reported_prompt.digest
          == history[measured].reported_prompt.digest);

    // A fresh process counts from it before the provider reports again.
    auto resumed = std::make_shared<core::agent::Agent>(
        gpt, core::tools::ToolManager::get_instance(), test_support::make_workspace_session_context());
    resumed->set_active_model("gpt-model");
    resumed->load_history(loaded->messages, "", resumed->get_mode());
    const auto restored = resumed->context_window_snapshot();
    CHECK(restored.estimated_context_tokens >= 200'000);
    CHECK(restored.estimated_context_tokens < 201'000);

    // Another target never borrows it.
    resumed->set_provider(std::make_shared<MeasuringProvider>("qwen", 1'000'000, 300'000));
    CHECK(resumed->context_window_snapshot().estimated_context_tokens < 100'000);

    // Nor does a history whose earlier part changed, as when a compaction
    // keeps the measured message after a new summary.
    resumed->set_provider(gpt);
    auto rewritten = loaded->messages;
    rewritten.insert(rewritten.begin(), user_message("summary of earlier turns"));
    resumed->load_history(std::move(rewritten), "", resumed->get_mode());
    CHECK(resumed->context_window_snapshot().estimated_context_tokens < 100'000);
}

TEST_CASE("A loaded history's newer measurement wins over an older one in memory",
          "[provider-switching][calibration][agent]") {
    // One target, two prompt sizes: the second turn measured more.
    auto first = std::make_shared<MeasuringProvider>("gpt", 400'000, 200'000);
    auto second = std::make_shared<MeasuringProvider>("gpt", 400'000, 250'000);
    auto writer = std::make_shared<core::agent::Agent>(
        first, core::tools::ToolManager::get_instance(), test_support::make_workspace_session_context());
    writer->set_active_model("gpt-model");
    run_turn(*writer, "first question");
    writer->set_provider(second);
    run_turn(*writer, "second question");
    const auto longer = writer->get_history();

    // This process measured only the first turn of the same conversation.
    auto reader = std::make_shared<core::agent::Agent>(
        first, core::tools::ToolManager::get_instance(), test_support::make_workspace_session_context());
    reader->set_active_model("gpt-model");
    run_turn(*reader, "first question");
    REQUIRE(reader->context_window_snapshot().estimated_context_tokens < 201'000);

    reader->load_history(longer, "", reader->get_mode());
    const auto restored = reader->context_window_snapshot();
    CHECK(restored.estimated_context_tokens >= 250'000);
    CHECK(restored.estimated_context_tokens < 251'000);
}

TEST_CASE("A loaded history replaces the tool count of the one before it",
          "[provider-switching][calibration][agent]") {
    auto gpt = std::make_shared<MeasuringProvider>("gpt", 1'000'000, 200'000);
    auto agent = std::make_shared<core::agent::Agent>(
        gpt, core::tools::ToolManager::get_instance(), test_support::make_workspace_session_context());
    agent->set_active_model("gpt-model");
    run_turn(*agent, "first question");
    REQUIRE(agent->context_window_snapshot().composition.tools > 0);

    std::vector<Message> other{user_message("other question"), assistant_message("other answer")};
    const auto digest = conversation::Anchor::of(other).digest;
    other.back().reported_prompt = {
        .target = "gpt", .prompt_tokens = 90'000, .digest = digest, .tool_tokens = 60'000};
    agent->load_history(other, "", agent->get_mode());
    const auto loaded = agent->context_window_snapshot();
    CHECK(loaded.estimated_context_tokens >= 90'000);
    CHECK(loaded.estimated_context_tokens < 100'000);
    CHECK(loaded.composition.tools > 30'000);

    // Nothing recorded: the previous conversation's tools are not borrowed.
    agent->load_history({user_message("third"), assistant_message("answer")}, "", agent->get_mode());
    CHECK(agent->context_window_snapshot().composition.tools == 0);
}

TEST_CASE("The first compaction check after a resume counts the tools",
          "[provider-switching][compaction][agent]") {
    const auto compacts = [](int margin) {
        auto gpt = std::make_shared<MeasuringProvider>("gpt", 1'000'000, 1'000);
        auto agent = std::make_shared<core::agent::Agent>(
            gpt, core::tools::ToolManager::get_instance(), test_support::make_workspace_session_context());
        agent->set_active_model("gpt-model");
        agent->load_history({user_message(std::string(4'000, 'q')), assistant_message("answer")},
                            "", agent->get_mode());
        const auto resumed = agent->context_window_snapshot();
        REQUIRE(resumed.composition.tools == 0);
        agent->set_auto_compact_threshold(
            static_cast<int>(resumed.estimated_context_tokens) + margin);
        run_turn(*agent, "next");
        return !agent->get_context_summary().empty();
    };
    // Room for the prompt and context updates, not for the tools as well.
    CHECK(compacts(1'000));
    CHECK_FALSE(compacts(500'000));
}

TEST_CASE("ContextCalibration keeps a measurement with the history and restores the newest",
          "[calibration]") {
    using core::context::ContextCalibration;
    using core::context::ContextMeasurement;
    std::vector<Message> history{user_message("q"), assistant_message("a")};
    const auto anchor = conversation::Anchor::of(history);
    ContextMeasurement first{.prompt_tokens = 100, .estimated_tokens = 20, .anchor = anchor};

    ContextCalibration calibration;
    calibration.record_on_history("gpt", first, history);
    // On the last message the request carried, not on anything after it.
    CHECK(history[0].reported_prompt.prompt_tokens == 0);
    REQUIRE(history[1].reported_prompt.prompt_tokens == 100);
    CHECK(history[1].reported_prompt.target == "gpt");
    CHECK(history[1].reported_prompt.digest == anchor.digest);
    CHECK(calibration.calibrated("gpt", history, 20) == 100);

    // A second request ending at a later message puts its measurement there.
    history.push_back(user_message("q2"));
    history.push_back(assistant_message("a2"));
    ContextMeasurement second{.prompt_tokens = 200, .estimated_tokens = 40,
                              .anchor = conversation::Anchor::of(history)};
    calibration.record_on_history("gpt", second, history);
    CHECK(history[1].reported_prompt.prompt_tokens == 100);
    CHECK(history[3].reported_prompt.prompt_tokens == 200);

    // A history that ends past the measured request: no message carries it.
    history.push_back(user_message("q3"));
    calibration.record_on_history("gpt", second, history);
    CHECK(history[4].reported_prompt.prompt_tokens == 0);
    history.pop_back();

    // A fresh calibration adopts the newest recorded measurement, with the
    // estimate of its own history, and nothing for another target.
    ContextCalibration restored;
    const auto estimate = [](std::span<const Message> messages) {
        return conversation::turn_count(messages) * 10;
    };
    restored.restore_from_history("gpt", history, estimate);
    CHECK(restored.calibrated("gpt", history, 40) == 200);
    CHECK_FALSE(restored.calibrated("qwen", history, 40).has_value());

    // A newer measurement already held is not replaced by the older one.
    calibration.restore_from_history("gpt", history, estimate);
    CHECK(calibration.calibrated("gpt", history, 40) == 200);

    // A history whose earlier part changed carries no usable measurement.
    history.insert(history.begin(), system_message("regenerated"));
    history.insert(history.begin() + 1, assistant_message("summary"));
    ContextCalibration rewritten;
    rewritten.restore_from_history("gpt", history, estimate);
    CHECK_FALSE(rewritten.calibrated("gpt", history, 60).has_value());
}

TEST_CASE("OpenAI's wires count encrypted state as codex-rs does",
          "[provider-switching][calibration]") {
    const protocols::OfficialOpenAIResponsesProtocol openai;
    CHECK(openai.usable_context_percent() == 95);
    // A summary that quotes the key must not be taken for it.
    const ContinuationItem reasoning{
        .provider = "openai",
        .kind = "reasoning",
        .payload = R"({"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text",)"
                   R"("text":"\"encrypted_content\":\"x\""}],"encrypted_content":")"
            + std::string(4'000, 'A') + R"("})",
    };
    // codex-rs estimate_reasoning_length: 3/4 of the base64, less 650.
    CHECK(openai.continuation_context_chars(reasoning, false) == 2'350);
    // The model drops reasoning from before the latest user message.
    CHECK(openai.continuation_context_chars(reasoning, true) == 0);
    const ContinuationItem checkpoint{
        .provider = "openai",
        .kind = std::string(kCheckpointContinuationKind),
        .payload = R"({"type":"compaction","encrypted_content":")" + std::string(3'000, 'A') + R"("})",
    };
    // codex-rs estimate_compaction_content_length; kept before any turn.
    CHECK(openai.continuation_context_chars(checkpoint, true) == 1'000);

    // Responses wires of other vendors keep the plain length and the whole window.
    const protocols::OpenAIResponsesProtocol compatible;
    CHECK(compatible.usable_context_percent() == 100);
    CHECK(compatible.continuation_context_chars(reasoning, true) == reasoning.payload.size());
}

TEST_CASE("Tool-call ids another provider produced are rewritten to fit the target wire",
          "[provider-switching][tool-ids]") {
    const ToolIdFormat anthropic = protocols::AnthropicProtocol{}.tool_id_format();
    const ToolIdFormat mistral = protocols::MistralProtocol{}.tool_id_format();
    const ToolIdFormat chat = protocols::OpenAIProtocol{}.tool_id_format();
    const ToolIdFormat responses = protocols::OpenAIResponsesProtocol{}.tool_id_format();

    // Kimi's own id shape, Filo's UUID fallback (41 chars), an Anthropic id.
    const std::string kimi = "functions.read:0";
    const std::string fallback = "call_0f8fad5b-d9cb-469f-a165-70867728950e";
    const std::string toolu = "toolu_01VpEm654HvfMoRcrE3Hgdc6";

    CHECK_FALSE(anthropic.accepts(kimi));
    CHECK(anthropic.accepts(toolu));
    CHECK(anthropic.accepts(fallback));
    CHECK_FALSE(chat.accepts(fallback));
    CHECK(responses.accepts(fallback));
    CHECK_FALSE(mistral.accepts(toolu));
    CHECK(protocols::KimiProtocol{}.tool_id_format().unrestricted());

    for (const auto& format : {anthropic, mistral, chat}) {
        for (const auto& id : {kimi, fallback, toolu}) {
            const std::string conformed = conform_tool_id(id, format);
            CHECK(format.accepts(conformed));
            CHECK(conform_tool_id(id, format) == conformed); // deterministic
            if (format.accepts(id)) CHECK(conformed == id);       // accepted ids untouched
        }
    }
    CHECK(conform_tool_id(toolu, mistral).size() == 9);
    CHECK(conform_tool_id(kimi, mistral) != conform_tool_id(toolu, mistral));

    std::vector<Message> history{user_message("go"), assistant_call(kimi), tool_result(kimi),
                                 assistant_call(toolu), tool_result(toolu)};
    CHECK(conform_tool_ids(history, mistral) == 4);
    CHECK(history[1].tool_calls[0].id == history[2].tool_call_id);
    CHECK(history[3].tool_calls[0].id == history[4].tool_call_id);
    CHECK(mistral.accepts(history[1].tool_calls[0].id));
    CHECK(conform_tool_ids(history, mistral) == 0);
}

TEST_CASE("A conversation anchor ignores the system prompt and sees every rewrite",
          "[provider-switching][digest]") {
    const std::vector<Message> sent{system_message("v1"), user_message("a"), assistant_message("b")};
    const auto anchor = conversation::Anchor::of(sent);
    CHECK(anchor.turns == 2);

    CHECK(anchor.extended_by(std::vector<Message>{system_message("v2"), user_message("a"), assistant_message("b"), user_message("c")}));
    CHECK(anchor.extended_by(sent));
    CHECK_FALSE(anchor.extended_by(std::vector<Message>{user_message("a")}));
    CHECK_FALSE(anchor.extended_by(std::vector<Message>{user_message("a"), assistant_message("B"), user_message("c")}));
    CHECK_FALSE(anchor.extended_by(std::vector<Message>{user_message("summary"), user_message("c")}));
}

TEST_CASE("Context calibration is kept per target and survives turns served elsewhere",
          "[provider-switching][calibration]") {
    core::context::ContextCalibration calibration;
    std::vector<Message> history{user_message("question one"), assistant_message("answer one")};
    calibration.record("qwen", {.prompt_tokens = 12'000, .estimated_tokens = 1'000,
                                .anchor = conversation::Anchor::of(history)});

    // Another target never borrows Qwen's measurement.
    CHECK_FALSE(calibration.calibrated("gpt", history, 1'000).has_value());

    // GPT serves a turn; back on Qwen, the measured prefix stays exact and
    // only what was added since is estimated.
    history.push_back(user_message("question two"));
    history.push_back(assistant_message("answer two from gpt"));
    CHECK(calibration.calibrated("qwen", history, 1'500) == 12'500u);

    calibration.record("gpt", {.prompt_tokens = 9'000, .estimated_tokens = 1'500,
                               .anchor = conversation::Anchor::of(history)});
    CHECK(calibration.calibrated("gpt", history, 1'500) == 9'000u);
    CHECK(calibration.calibrated("qwen", history, 1'500) == 12'500u);
    // A smaller system prompt shrinks the measured size too.
    CHECK(calibration.calibrated("gpt", history, 1'200) == 8'700u);

    // A compaction elsewhere invalidates every measurement it rewrote.
    const std::vector<Message> compacted{user_message("summary"), user_message("question three")};
    CHECK_FALSE(calibration.calibrated("qwen", compacted, 300).has_value());
    CHECK_FALSE(calibration.calibrated("gpt", compacted, 300).has_value());
}

TEST_CASE("A rewritten history keeps the target's measured density",
          "[provider-switching][calibration]") {
    core::context::ContextCalibration calibration;
    const std::vector<Message> history{user_message("question")};
    const std::vector<Message> compacted{user_message("summary")};
    calibration.record("gemini", {.prompt_tokens = 30'000, .estimated_tokens = 15'000,
                                  .tool_tokens = 5'000,
                                  .anchor = conversation::Anchor::of(history)});
    // Covered: exact, plus what changed in the history and in the tools.
    CHECK(calibration.calibrated("gemini", history, 15'000, 5'000) == 30'000u);
    CHECK(calibration.calibrated("gemini", history, 15'500, 6'000) == 31'500u);
    // Not covered: the estimate, scaled by 30k reported over 20k estimated.
    CHECK(calibration.calibrated("gemini", compacted, 1'000, 5'000) == 9'000u);
    CHECK_FALSE(calibration.calibrated("gpt", compacted, 1'000, 5'000).has_value());

    // A record without its tools (an older session) never counts them twice.
    calibration.record("gemini", {.prompt_tokens = 30'000, .estimated_tokens = 15'000,
                                  .anchor = conversation::Anchor::of(history)});
    CHECK(calibration.calibrated("gemini", history, 15'000, 5'000) == 30'000u);
    CHECK_FALSE(calibration.calibrated("gemini", compacted, 1'000, 5'000).has_value());
}

TEST_CASE("Reasoning text counts only for the wire that sends it back",
          "[provider-switching][context][window]") {
    using core::context::ContextWindowTracker;
    core::config::ProviderConfig config;
    config.api_key = "fixture";
    config.model = "fixture-model";
    const auto growth = [&](std::string_view name, std::string protocol) {
        const auto provider = ProviderFactory::create_provider(std::string(name), config);
        REQUIRE(provider);
        std::vector<Message> history{user_message("q"), assistant_message("a")};
        const auto before = ContextWindowTracker::estimate_for(history, provider, config.model);
        history.back().reasoning_content = std::string(12'000, 'r');
        history.back().reasoning_protocol = std::move(protocol);
        return ContextWindowTracker::estimate_for(history, provider, config.model) - before;
    };
    CHECK(growth("claude", "kimi") == 0);
    CHECK(growth("openai", "anthropic") == 0);
    CHECK(growth("kimi", "anthropic") == 0);
    CHECK(growth("kimi", "kimi") == 3'000);
}

TEST_CASE("Every built-in provider starts empty and counts its first request",
          "[provider-switching][context][window]") {
    using core::context::ContextWindowTracker;
    core::config::ProviderConfig config;
    config.api_key = "fixture";
    config.model = "fixture-model";
    config.context_window = 512'000;
    for (const auto& definition : kBuiltinProviderDefinitions) {
        CAPTURE(definition.prefix);
        const auto provider = ProviderFactory::create_provider(definition.prefix, config);
        REQUIRE(provider);
        std::vector<Message> history{system_message(std::string(40'000, 's'))};
        const auto fresh = ContextWindowTracker::snapshot(history, provider, config.model);
        CHECK(fresh.remaining_pct == 100);
        CHECK(fresh.estimated_context_tokens == 0);

        history.push_back(user_message("?"));
        const auto started = ContextWindowTracker::snapshot(history, provider, config.model);
        CHECK(started.usable_context_tokens == fresh.usable_context_tokens);
        CHECK(started.estimated_context_tokens ==
              ContextWindowTracker::estimate_for(history, provider, config.model));
        CHECK(started.composition.instructions > 0);
        CHECK(started.composition.prompts > 0);
        CHECK(started.composition.instructions + started.composition.prompts ==
              started.estimated_context_tokens);
    }
}

TEST_CASE("DashScope respects a smaller working window without expanding a model limit",
          "[provider-switching][context][window][qwen]") {
    core::config::ProviderConfig config;
    config.api_key = "fixture";
    config.model = "qwen4-max";
    config.context_window = 128'000;
    const auto provider = ProviderFactory::create_provider("qwen", config);
    REQUIRE(provider);
    CHECK(provider->max_context_size() == 128'000);
    CHECK(provider->fork_for_parallel_request()->max_context_size() == 128'000);
    config.context_window = 2'000'000;
    const auto larger = ProviderFactory::create_provider("qwen", config);
    REQUIRE(larger);
    CHECK(larger->max_context_size() == 1'000'000);
}

TEST_CASE("The context window follows the selected model, not the provider default",
          "[provider-switching][window]") {
    core::config::ProviderConfig config;
    config.api_key = "fixture";
    config.model = "gpt-6.2-sol";
    const auto provider = ProviderFactory::create_provider("openai", config);
    REQUIRE(provider);

    CHECK(provider->max_context_size() == 500'000);
    CHECK(provider->max_context_size_for("gpt-6.2-sol") == 500'000);
    CHECK(provider->max_context_size_for("gpt-5.6-sol") == 1'050'000);
    CHECK(core::context::ContextWindowTracker::resolve_max_context_tokens(provider, "gpt-5.6-sol")
          == 1'050'000);
    CHECK(provider->context_key("gpt-5.6-sol")
          != provider->context_key("gpt-6.2-sol"));
}

TEST_CASE("Opaque state another provider produced takes no room in the context estimate",
          "[provider-switching][window]") {
    core::config::ProviderConfig config;
    config.api_key = "fixture";
    config.model = "gpt-6.2-sol";
    const std::shared_ptr<LLMProvider> provider = ProviderFactory::create_provider("openai", config);
    REQUIRE(provider);

    Message reply = assistant_message("done");
    reply.continuation_items.push_back(ContinuationItem{
        .provider = "openai", .kind = "reasoning", .payload = std::string(40'000, 'x'),
        .origin_model = "qwen3.8-max", .origin_service = "qwen|https://dashscope.example"});
    const std::vector<Message> history{user_message("go"), reply};

    CHECK_FALSE(provider->replays(reply.continuation_items[0], "gpt-6.2-sol"));
    CHECK(core::context::ContextWindowTracker::estimate_for(history, provider, "gpt-6.2-sol")
          < 100);
    CHECK(core::context::ContextWindowTracker::estimate_tokens(history) > 10'000);
}

TEST_CASE("Public OpenAI Responses replays the conversation instead of chaining an unstored response",
          "[provider-switching][responses]") {
    protocols::OpenAIResponsesProtocol owner;
    auto first = owner.clone();
    ChatRequest request;
    request.model = "gpt-5.6-sol";
    request.messages = {system_message("rules"), user_message("one")};
    first->prepare_request(request);
    complete(*first, "resp_1");

    auto second = owner.clone();
    ChatRequest next;
    next.model = "gpt-5.6-sol";
    next.messages = {system_message("rules"), user_message("one"), assistant_message("1"), user_message("two")};
    second->prepare_request(next);
    CHECK(next.previous_response_id.empty());
    const std::string payload = second->serialize(next);
    CHECK_THAT(payload, !ContainsSubstring("previous_response_id"));
    CHECK_THAT(payload, ContainsSubstring(R"("store":false)"));
    CHECK_THAT(payload, ContainsSubstring(R"("instructions":"rules")"));
    CHECK_THAT(payload, ContainsSubstring("one"));
}

TEST_CASE("Qwen Responses continues a stored response only while the conversation extends it",
          "[provider-switching][responses][dashscope]") {
    protocols::DashScopeResponsesProtocol owner;
    {
        auto first = owner.clone();
        ChatRequest request;
        request.model = "qwen3.8-max";
        request.session_id = "session";
        request.messages = {system_message("rules"), user_message("one")};
        first->prepare_request(request);
        CHECK(request.previous_response_id.empty());
        complete(*first, "resp_qwen_1", R"({"type":"response.output_text.delta","delta":"qwen answer"})");
    }

    SECTION("the next turn on Qwen chains and sends only what is new") {
        auto stream = owner.clone();
        ChatRequest request;
        request.model = "qwen3.8-max";
        request.session_id = "session";
        request.messages = {system_message("rules v2"), user_message("one"), assistant_message("qwen answer"), user_message("two")};
        stream->prepare_request(request);
        CHECK(request.previous_response_id == "resp_qwen_1");
        const std::string payload = stream->serialize(request);
        CHECK_THAT(payload, ContainsSubstring("two"));
        CHECK_THAT(payload, !ContainsSubstring("qwen answer"));
    }

    SECTION("a tool exchange of the stored response chains") {
        protocols::DashScopeResponsesProtocol calls;
        auto first = calls.clone();
        ChatRequest request;
        request.model = "qwen3.8-max";
        request.session_id = "session";
        request.messages = {system_message("rules"), user_message("one")};
        first->prepare_request(request);
        complete(*first, "resp_call", R"({"type":"response.output_item.done","item":{"type":"function_call",)"
                                      R"("call_id":"call_1","name":"read","arguments":"{}"}})");
        CHECK(chained_id(calls, {system_message("rules"), user_message("one"), assistant_call("call_1"),
                                 tool_result("call_1")})
              == "resp_call");
        CHECK(chained_id(calls, {system_message("rules"), user_message("one"), assistant_call("call_2"),
                                 tool_result("call_2")})
              .empty());
    }

    SECTION("the same question answered by another provider after a rewind replays everything") {
        CHECK(chained_id(owner, {system_message("rules"), user_message("one"), assistant_message("gpt answer"),
                                 user_message("two")})
              .empty());
    }

    SECTION("a turn another provider served in between replays everything") {
        auto stream = owner.clone();
        ChatRequest request;
        request.model = "qwen3.8-max";
        request.session_id = "session";
        request.messages = {system_message("rules"), user_message("one"), assistant_message("qwen answer"),
                            user_message("two"), assistant_message("gpt answer"), user_message("three")};
        stream->prepare_request(request);
        CHECK(request.previous_response_id.empty());
        const std::string payload = stream->serialize(request);
        CHECK_THAT(payload, ContainsSubstring("gpt answer"));
        CHECK_THAT(payload, ContainsSubstring("two"));
        CHECK_THAT(payload, ContainsSubstring("one"));
    }

    SECTION("a compaction or rewind done while another provider was active replays everything") {
        CHECK(chained_id(owner, {system_message("rules"), user_message("summary"), assistant_message("x"), user_message("next")})
                  .empty());
    }

    SECTION("another Qwen model replays everything") {
        CHECK(chained_id(owner, {system_message("rules"), user_message("one"), assistant_message("qwen answer"),
                                 user_message("two")},
                         "qwen3.8-flash")
                  .empty());
    }
}
