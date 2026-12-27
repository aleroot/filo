#include <catch2/catch_test_macros.hpp>

#include "core/llm/TokenDensity.hpp"
#include "core/context/ContextWindowTracker.hpp"

#include <string>
#include <vector>

namespace {

class FixedContextProvider final : public core::llm::LLMProvider {
public:
    int max_context_tokens = 0;
    std::string last_model;
    std::optional<int> compact_limit;

    void stream_response(const core::llm::ChatRequest&,
                         std::function<void(const core::llm::StreamChunk&)>) override {}

    [[nodiscard]] int max_context_size() const noexcept override {
        return max_context_tokens;
    }
    [[nodiscard]] std::optional<int> auto_compaction_limit(std::string_view) const noexcept override {
        return compact_limit;
    }

    [[nodiscard]] std::string get_last_model() const override {
        return last_model;
    }
    int usable_percent = 100;
    [[nodiscard]] int usable_context_percent(std::string_view) const noexcept override {
        return usable_percent;
    }
    bool drop_before_turn = false;
    [[nodiscard]] std::size_t context_chars(const core::llm::ContinuationItem& item,
                                            std::string_view,
                                            bool before_turn) const noexcept override {
        return drop_before_turn && before_turn ? 0 : item.payload.size();
    }
    bool drop_foreign = false;
    [[nodiscard]] bool replays(const core::llm::ContinuationItem& item,
                               std::string_view) const noexcept override {
        return !drop_foreign || item.provider == "test";
    }
};

core::llm::Message message_with_chars(std::size_t chars) {
    return core::llm::Message{
        .role = "assistant",
        .content = std::string(chars, 'x'),
    };
}

} // namespace

TEST_CASE("Context compaction respects a provider catalog limit", "[context][window]") {
    auto provider = std::make_shared<FixedContextProvider>();
    provider->max_context_tokens = 100000;
    provider->compact_limit = 20000;
    const auto decision = core::context::ContextWindowTracker::compaction_decision(
        {message_with_chars(80000)}, provider, "model", {});
    CHECK(decision.effective_token_threshold == 20000);
    CHECK(decision.should_compact);
    const auto disabled = core::context::ContextWindowTracker::compaction_decision(
        {message_with_chars(80000)}, provider, "model", {.configured_token_threshold = 0});
    CHECK_FALSE(disabled.should_compact);
}

TEST_CASE("An incoming prompt counts toward compaction unless it alone fills the threshold",
          "[context][window]") {
    // codex-rs #68618: pre-turn compaction reserves the prompt's tokens.
    auto provider = std::make_shared<FixedContextProvider>();
    provider->max_context_tokens = 100000;
    provider->compact_limit = 20000;
    const std::vector<core::llm::Message> history{message_with_chars(4 * 15000)};
    using core::context::ContextWindowTracker;
    CHECK_FALSE(ContextWindowTracker::compaction_decision(history, provider, "model", {})
                    .should_compact);
    CHECK(ContextWindowTracker::compaction_decision(history, provider, "model", {}, nullptr, 6000)
              .should_compact);
    // Summarizing the rest could not make room for a prompt this large.
    CHECK_FALSE(
        ContextWindowTracker::compaction_decision(history, provider, "model", {}, nullptr, 20000)
            .should_compact);
}

TEST_CASE("A provider limit replaces the default share but only caps a configured one",
          "[context][window]") {
    // codex-rs ModelInfo::auto_compact_token_limit: 90% of a 272k window.
    auto provider = std::make_shared<FixedContextProvider>();
    provider->max_context_tokens = 272'000;
    provider->compact_limit = 244'800;
    const auto by_default = core::context::ContextWindowTracker::compaction_decision(
        {message_with_chars(4 * 210'000)}, provider, "model", {});
    CHECK(by_default.effective_token_threshold == 244'800);
    CHECK_FALSE(by_default.should_compact);

    using core::context::CompactionTriggerPolicy;
    const auto share = core::context::ContextWindowTracker::compaction_decision(
        {message_with_chars(4 * 210'000)}, provider, "model",
        CompactionTriggerPolicy::from_setting(CompactionTriggerPolicy::kDefaultFixedTokenThreshold,
                                              false, 60));
    CHECK(share.effective_token_threshold == 163'200);
    CHECK(share.should_compact);
}

TEST_CASE("ContextWindowTracker estimates live history snapshots", "[context][window]") {
    std::vector<core::llm::Message> history{
        message_with_chars(400),
    };

    const auto snapshot = core::context::ContextWindowTracker::snapshot(
        history,
        nullptr,
        "kimi-for-coding");

    CHECK(snapshot.estimated_context_tokens == 101);
    CHECK(snapshot.max_context_tokens == 262'144);
    CHECK(snapshot.remaining_pct == 100);
}

TEST_CASE("ContextWindowTracker uses provider-reported context before model registry",
          "[context][window]") {
    auto provider = std::make_shared<FixedContextProvider>();
    provider->max_context_tokens = 64'000;
    provider->last_model = "claude-sonnet-4-6[1m]";

    const auto snapshot = core::context::ContextWindowTracker::snapshot(
        {message_with_chars(4'000)},
        provider,
        "kimi-for-coding");

    CHECK(snapshot.max_context_tokens == 64'000);
    CHECK(snapshot.estimated_context_tokens == 1'001);
    CHECK(snapshot.remaining_pct == 99);
}

TEST_CASE("ContextWindowTracker ceils tiny Kimi 2.7 startup usage to full remaining display",
          "[context][window]") {
    const auto snapshot = core::context::ContextWindowTracker::snapshot(
        {message_with_chars(4'000)},
        nullptr,
        "kimi-k2.7-code");

    CHECK(snapshot.max_context_tokens == 262'144);
    CHECK(snapshot.estimated_context_tokens == 1'001);
    CHECK(snapshot.remaining_pct == 100);
}

TEST_CASE("ContextWindowTracker does not show 99 percent left before one percent is used",
          "[context][window]") {
    // One percent of the 262'144-token K2 window is 2'621.44 tokens, and
    // estimate_tokens() is chars/4 + 1 — so these two prompts sit either side
    // of the first whole percent.
    const auto just_under_one_percent = core::context::ContextWindowTracker::snapshot(
        {message_with_chars(10'480)},
        nullptr,
        "kimi-k2.7-code");
    const auto just_over_one_percent = core::context::ContextWindowTracker::snapshot(
        {message_with_chars(10'484)},
        nullptr,
        "kimi-k2.7-code");

    CHECK(just_under_one_percent.estimated_context_tokens == 2'621);
    CHECK(just_under_one_percent.remaining_pct == 100);
    CHECK(just_over_one_percent.estimated_context_tokens == 2'622);
    CHECK(just_over_one_percent.remaining_pct == 99);
}

TEST_CASE("Context stays unused until the first turn", "[context][window]") {
    using core::context::ContextWindowTracker;
    auto provider = std::make_shared<FixedContextProvider>();
    provider->max_context_tokens = 272'000;
    provider->usable_percent = 95;
    std::vector<core::llm::Message> history;
    CHECK(ContextWindowTracker::snapshot(history, provider, "model").estimated_context_tokens == 0);
    history.push_back({.role = "system", .content = std::string(59'600, 's')});
    const auto fresh = ContextWindowTracker::snapshot(history, provider, "model");
    CHECK(fresh.remaining_pct == 100);
    CHECK(fresh.estimated_context_tokens == 0);
    CHECK(fresh.composition.instructions == 0);
    CHECK(ContextWindowTracker::estimate_for(history, provider, "model") == 14'901);

    history.push_back({.role = "user", .content = "Hello"});
    const auto started = ContextWindowTracker::snapshot(history, provider, "model");
    CHECK(started.remaining_pct == 95);
    CHECK(started.estimated_context_tokens == 14'902);
    CHECK(started.composition.prompts > 0);
}

TEST_CASE("Context left counts the whole prompt against the usable window",
          "[context][window]") {
    // 272k window, 95% usable as codex-rs reports it: 258,400 tokens.
    auto provider = std::make_shared<FixedContextProvider>();
    provider->max_context_tokens = 272'000;
    provider->usable_percent = 95;
    const std::vector<core::llm::Message> history{message_with_chars(4 * 100'000)};

    const auto snapshot = core::context::ContextWindowTracker::snapshot(history, provider, "model");
    CHECK(snapshot.estimated_context_tokens == 100'001);
    CHECK(snapshot.max_context_tokens == 272'000);
    CHECK(snapshot.usable_context_tokens == 258'400);
    // 158,399 of 258,400 left: 61.3%, ceiled.
    CHECK(snapshot.remaining_pct == 62);

    // Without headroom the whole window is usable: 171,999 of 272,000 left.
    provider->usable_percent = 100;
    const auto whole = core::context::ContextWindowTracker::snapshot(history, provider, "model");
    CHECK(whole.usable_context_tokens == 272'000);
    CHECK(whole.remaining_pct == 64);

    // At the 90% auto-compaction limit only the headroom's worth is left.
    provider->usable_percent = 95;
    const auto at_limit = core::context::ContextWindowTracker::snapshot(
        {message_with_chars(4 * 244'800)}, provider, "model");
    CHECK(at_limit.remaining_pct == 6);
}

TEST_CASE("The estimate asks the provider what each replayed item costs",
          "[context][window]") {
    auto provider = std::make_shared<FixedContextProvider>();
    const auto item = [](std::string kind) {
        return core::llm::ContinuationItem{.provider = "test", .kind = std::move(kind),
                                           .payload = std::string(4'000, 'p')};
    };
    std::vector<core::llm::Message> history{
        {.role = "user", .content = "first"},
        {.role = "assistant", .continuation_items = {item("early")}},
        {.role = "user", .content = "second"},
        {.role = "assistant", .continuation_items = {item("late")}},
    };
    // The provider drops opaque state from before the latest user message.
    provider->drop_before_turn = true;
    CHECK(core::context::ContextWindowTracker::estimate_for(history, provider, "model")
          == (5 + 6 + 4'000) / 4 + 1);
    // Unchanged for a provider that keeps it.
    provider->drop_before_turn = false;
    CHECK(core::context::ContextWindowTracker::estimate_for(history, provider, "model")
          == (5 + 6 + 8'000) / 4 + 1);
}

TEST_CASE("ContextWindowTracker falls back to provider last model for router-like providers",
          "[context][window]") {
    auto provider = std::make_shared<FixedContextProvider>();
    provider->last_model = "qwen3-coder-plus";

    const auto snapshot = core::context::ContextWindowTracker::snapshot(
        {message_with_chars(4'000)},
        provider,
        "auto");

    CHECK(snapshot.max_context_tokens == 1'000'000);
    CHECK(snapshot.remaining_pct == 100);
}

TEST_CASE("ContextWindowTracker resolves representative provider model windows",
          "[context][window]") {
    struct ModelCase {
        std::string_view model;
        int32_t expected_context;
    };

    const std::vector<ModelCase> cases{
        {"kimi-k3", 1'048'576},
        {"k3", 1'048'576},
        {"k3-256k", 262'144},
        {"kimi-for-coding", 262'144},
        {"kimi-k2.7-code", 262'144},
        {"claude-sonnet-4-6[1m]", 1'000'000},
        {"gpt-5.6-sol", 1'050'000},
        {"gpt-5.6-terra", 1'050'000},
        {"gpt-5.6-luna", 1'050'000},
        {"gpt-6.2-sol", 500'000},
        {"gpt-6.2-astra", 272'000},
        {"gpt-4o", 128'000},
        {"mistral-large-4-0", 1'048'576},
        {"mistral-vibe-cli-latest", 262'144},
        {"mistral-medium-3.5", 262'144},
        {"mistral-medium-latest", 262'144},
        {"mistral-small-latest", 256'000},
        {"mistral-large-latest", 256'000},
        {"qwen3-coder-plus", 1'000'000},
        {"gemini-2.5-pro", 1'048'576},
        {"glm-5.2", 1'000'000},
    };

    for (const auto& item : cases) {
        CHECK(core::context::ContextWindowTracker::resolve_max_context_tokens(
                  nullptr,
                  item.model) == item.expected_context);
    }
}

TEST_CASE("ContextWindowTracker compaction policy uses model-aware default threshold",
          "[context][window]") {
    std::vector<core::llm::Message> history{
        message_with_chars(120'000),
    };

    const auto decision = core::context::ContextWindowTracker::compaction_decision(
        history,
        nullptr,
        "test-model",
        core::context::CompactionTriggerPolicy{
            .configured_token_threshold =
                core::context::CompactionTriggerPolicy::kDefaultFixedTokenThreshold,
        });

    CHECK(decision.max_context_tokens == 0);
    CHECK(decision.effective_token_threshold == 25'000);
    CHECK(decision.should_compact);
}

TEST_CASE("ContextWindowTracker keeps default compaction threshold proportional when model window is known",
          "[context][window]") {
    std::vector<core::llm::Message> history{
        message_with_chars(120'000),
    };

    const auto decision = core::context::ContextWindowTracker::compaction_decision(
        history,
        nullptr,
        "kimi-for-coding",
        core::context::CompactionTriggerPolicy{
            .configured_token_threshold =
                core::context::CompactionTriggerPolicy::kDefaultFixedTokenThreshold,
        });

    CHECK(decision.max_context_tokens == 262'144);
    // 0.75 of the window, as the model-aware default.
    CHECK(decision.effective_token_threshold == 196'608);
    CHECK_FALSE(decision.should_compact);
}

TEST_CASE("ContextWindowTracker preserves explicit threshold equal to built-in default",
          "[context][window]") {
    std::vector<core::llm::Message> history{
        message_with_chars(120'000),
    };

    const auto decision = core::context::ContextWindowTracker::compaction_decision(
        history,
        nullptr,
        "kimi-for-coding",
        core::context::CompactionTriggerPolicy{
            .configured_token_threshold = 25'000,
            .use_model_aware_default_threshold = false,
        });

    CHECK(decision.max_context_tokens == 262'144);
    CHECK(decision.effective_token_threshold == 25'000);
    CHECK(decision.should_compact);
}

TEST_CASE("ContextWindowTracker respects custom compaction thresholds but caps them by window ratio",
          "[context][window]") {
    std::vector<core::llm::Message> history{
        message_with_chars(120'000),
    };

    const auto decision = core::context::ContextWindowTracker::compaction_decision(
        history,
        nullptr,
        "kimi-for-coding",
        core::context::CompactionTriggerPolicy{
            .configured_token_threshold = 20'000,
        });

    CHECK(decision.effective_token_threshold == 20'000);
    CHECK(decision.should_compact);
}

TEST_CASE("Auto-compaction settings map to a share of the window, a fixed count or off",
          "[context][window][auto-compact]") {
    using core::context::CompactionTriggerPolicy;
    using core::context::ContextWindowTracker;
    constexpr int32_t kWindow = 262'144;  // kimi-for-coding

    // A share of the window.
    CHECK(ContextWindowTracker::effective_compaction_threshold(
              CompactionTriggerPolicy::from_setting(25'000, true, 40), kWindow)
          == 104'857);
    // An unknown window falls back to the default fixed count.
    CHECK(ContextWindowTracker::effective_compaction_threshold(
              CompactionTriggerPolicy::from_setting(25'000, true, 40), 0)
          == 25'000);
    // Never set: the model-aware default.
    CHECK(ContextWindowTracker::effective_compaction_threshold(
              CompactionTriggerPolicy::from_setting(25'000, false, 0), kWindow)
          == 196'608);
    // A fixed count stays capped by the default share.
    CHECK(ContextWindowTracker::effective_compaction_threshold(
              CompactionTriggerPolicy::from_setting(400'000, true, 0), kWindow)
          == 196'608);
    CHECK(ContextWindowTracker::effective_compaction_threshold(
              CompactionTriggerPolicy::from_setting(100'000, true, 0), kWindow)
          == 100'000);
    CHECK(ContextWindowTracker::effective_compaction_threshold(
              CompactionTriggerPolicy::from_setting(0, true, 0), kWindow)
          == 0);
}

TEST_CASE("Context estimates do not count native replay snapshots twice", "[context][claude][hardening]") {
    std::vector<core::llm::Message> history{{.role = "assistant", .content = std::string(400, 'a')}};
    const auto estimate = core::context::ContextWindowTracker::estimate_tokens(history);
    history[0].continuation_items.push_back({.provider = "anthropic", .kind = "assistant_content", .payload = std::string(1000, 'x')});
    CHECK(core::context::ContextWindowTracker::estimate_tokens(history) == estimate);
}

TEST_CASE("A recording of unknown length reserves the context one recording may take",
          "[context][audio]") {
    std::vector<core::llm::Message> history{core::llm::Message{
        .role = "user",
        .content = "abcd",
        .content_parts = {core::llm::ContentPart::make_audio("/nonexistent/call.mp3", "audio/mpeg")},
    }};
    CHECK(core::context::ContextWindowTracker::estimate_tokens(history) == 2 + 12'000);
}

TEST_CASE("The context composition shares the estimate out by the kind of text",
          "[context][window]") {
    using core::context::ContextWindowTracker;
    std::vector<core::llm::Message> history{
        {.role = "system", .content = std::string(400, 's')},
        {.role = "user", .content = std::string(100, 'u')},
        {.role = "user", .content = std::string(100, 'r'), .synthetic = true},
        {.role = "assistant", .content = std::string(100, 'a'),
         .tool_calls = {core::llm::ToolCall{.function = {.name = "read",
                                                         .arguments = std::string(96, 'x')}}},
         .reasoning_content = std::string(100, 'h')},
        {.role = "tool", .content = std::string(1100, 't')},
    };
    const auto parts = ContextWindowTracker::composition(history, 1'000);
    // 2000 chars: system + synthetic 500, prompt 100, reply 200, call 100, result 1100.
    CHECK(parts.instructions == 250);
    CHECK(parts.prompts == 50);
    CHECK(parts.replies == 100);
    CHECK(parts.tool_calls == 50);
    CHECK(parts.tool_results == 550);

    // Rounding never loses a token: the parts add up to the whole.
    const auto odd = ContextWindowTracker::composition(history, 997);
    CHECK(odd.instructions + odd.prompts + odd.replies + odd.tool_calls + odd.tool_results
          == 997);
    CHECK(ContextWindowTracker::composition({}, 0).tool_results == 0);

    // A recording counts by its length, as the estimate does.
    const std::vector<core::llm::Message> recording{core::llm::Message{
        .role = "user",
        .content_parts = {core::llm::ContentPart::make_audio("/nonexistent/call.mp3",
                                                             "audio/mpeg")},
    }};
    const auto estimate = ContextWindowTracker::estimate_tokens(recording);
    CHECK(ContextWindowTracker::composition(recording, estimate).prompts == estimate);

    // The snapshot carries it, against the same estimate it reports.
    const auto snapshot = ContextWindowTracker::snapshot(history, nullptr, {});
    CHECK(snapshot.composition.instructions + snapshot.composition.prompts
              + snapshot.composition.replies + snapshot.composition.tool_calls
              + snapshot.composition.tool_results
          == snapshot.estimated_context_tokens);
}

TEST_CASE("The estimate and the breakdown count only the state the target replays",
          "[context][window][provider-switching]") {
    using core::context::ContextWindowTracker;
    // A turn Anthropic signed: the display reasoning and the signed block
    // hold the same thinking, so the request pays for it once.
    core::llm::Message reply{.role = "assistant",
                             .content = std::string(100, 'a'),
                             .reasoning_content = std::string(100, 'h')};
    reply.continuation_items.push_back({.provider = "anthropic",
                                        .kind = "thinking",
                                        .payload = std::string(1000, 'x')});
    const std::vector<core::llm::Message> history{
        {.role = "user", .content = std::string(100, 'u')}, reply};

    CHECK(ContextWindowTracker::estimate_tokens(history) == (100 + 100 + 1000) / 4 + 1);

    auto provider = std::make_shared<FixedContextProvider>();
    provider->max_context_tokens = 100'000;
    provider->drop_foreign = true;
    // Another provider's opaque state is sent nowhere: the display copy
    // stands in for it, and the blob stops crowding out the user's prompt.
    CHECK(ContextWindowTracker::estimate_for(history, provider, "model")
          == (100 + 100 + 100) / 4 + 1);

    const auto snapshot = ContextWindowTracker::snapshot(history, provider, "model");
    // The breakdown adds up to the total it decorates...
    CHECK(snapshot.composition.instructions + snapshot.composition.prompts
              + snapshot.composition.replies + snapshot.composition.tool_calls
              + snapshot.composition.tool_results
          == snapshot.estimated_context_tokens);
    // ...and shares it out by what the request carries, not by what the
    // conversation once held.
    CHECK(snapshot.composition.prompts > 20);
    CHECK(snapshot.composition.replies < 300);
}

TEST_CASE("Opaque state from before the current turn weighs what the target sends",
          "[context][window]") {
    using core::context::ContextWindowTracker;
    // Some models drop opaque state from before the latest user message
    // (LLMProvider::context_chars), so the breakdown drops it with them.
    core::llm::Message reply{.role = "assistant", .content = std::string(400, 'a')};
    reply.continuation_items.push_back({.provider = "openai",
                                        .kind = "reasoning",
                                        .payload = std::string(4000, 'x')});
    const std::vector<core::llm::Message> history{
        reply, {.role = "user", .content = std::string(100, 'u')}};
    auto provider = std::make_shared<FixedContextProvider>();
    provider->drop_before_turn = true;
    CHECK(ContextWindowTracker::estimate_for(history, provider, "model")
          == (400 + 100) / 4 + 1);

    // 400 reply chars of 500: the dropped blob leaves the shares exact.
    const auto parts = ContextWindowTracker::composition(
        history, 500, provider.get(), "model");
    CHECK(parts.replies == 400);
    CHECK(parts.prompts == 100);
}

TEST_CASE("Images and offered tools count before the provider reports", "[context][window]") {
    using core::context::ContextWindowTracker;
    auto provider = std::make_shared<FixedContextProvider>();
    provider->max_context_tokens = 100'000;
    core::llm::Message look{.role = "user", .content = std::string(400, 'u')};
    core::llm::ContentPart image;
    image.type = core::llm::ContentPartType::Image;
    look.content_parts.push_back(image);
    const std::vector<core::llm::Message> history{look};

    const auto snapshot =
        ContextWindowTracker::snapshot(history, provider, "model", nullptr, 5'000);
    CHECK(snapshot.estimated_context_tokens == 100 + 1'500 + 1 + 5'000);
    // The rounding token goes to the largest part.
    CHECK(snapshot.composition.tools == 5'001);
    CHECK(snapshot.composition.prompts == 1'600);
    // The tools bring compaction closer as well.
    CHECK(ContextWindowTracker::compaction_decision(
              history, provider, "model", {.configured_token_threshold = 6'000}, nullptr, 0, 5'000)
              .should_compact);

    core::llm::Tool tool;
    tool.function.name = "read";
    tool.function.description = std::string(100, 'd');
    CHECK(ContextWindowTracker::tool_chars(std::span(&tool, 1)) > 104);
}

TEST_CASE("Claude packs fewer characters into a token", "[context][window]") {
    using core::context::ContextWindowTracker;
    CHECK(core::llm::token_density("gpt-6.3-astra").chars_per_token == 4.0);
    CHECK(core::llm::token_density("claude-opus-5-5").chars_per_token == 2.7);
    CHECK(core::llm::token_density("anthropic/Claude-Sonnet-5.5").chars_per_token == 2.7);
    CHECK(core::llm::token_density("claude-sonnet-4-6").chars_per_token == 3.5);
    CHECK(ContextWindowTracker::estimate_for({message_with_chars(27'000)}, nullptr, "claude-opus-5-5")
          == 10'001);
}

TEST_CASE("Text a message carries only in its parts weighs as much as content",
          "[context][window]") {
    using core::context::ContextWindowTracker;
    // Serializers send a message's text parts in place of its content once
    // it has any, so only text the content does not hold counts again.
    core::llm::Message note{.role = "user", .content = "see below"};
    note.content_parts.push_back(core::llm::ContentPart::make_text("see below"));
    note.content_parts.push_back(core::llm::ContentPart::make_text("only in the parts"));
    const std::vector<core::llm::Message> history{note};
    CHECK(ContextWindowTracker::estimate_tokens(history) == (9 + 17) / 4 + 1);
}

TEST_CASE("The compaction threshold includes the provider's own limit",
          "[context][window]") {
    auto provider = std::make_shared<FixedContextProvider>();
    provider->max_context_tokens = 272'000;
    provider->compact_limit = 244'800;
    using core::context::ContextWindowTracker;
    CHECK(ContextWindowTracker::compaction_threshold({}, provider, "model", 272'000) == 244'800);
    CHECK(ContextWindowTracker::compaction_threshold(
              {.configured_token_threshold = 0}, provider, "model", 272'000)
          <= 0);
}
