#include <catch2/catch_test_macros.hpp>

#include "core/context/ContextGauge.hpp"

#include <string>
#include <vector>

using core::context::ContextGauge;
using core::context::ContextTarget;
using core::llm::Message;

namespace {

class WindowProvider final : public core::llm::LLMProvider {
public:
    explicit WindowProvider(std::string key) : key_(std::move(key)) {}
    void stream_response(const core::llm::ChatRequest&,
                         std::function<void(const core::llm::StreamChunk&)>) override {}
    [[nodiscard]] int max_context_size() const noexcept override { return 100'000; }
    [[nodiscard]] std::string context_key(std::string_view) const override { return key_; }

private:
    std::string key_;
};

const std::shared_ptr<core::llm::LLMProvider> kProvider = std::make_shared<WindowProvider>("a");
const std::shared_ptr<core::llm::LLMProvider> kOther = std::make_shared<WindowProvider>("b");
const ContextTarget kTarget{.provider = kProvider, .model = "model"};
const ContextTarget kOtherTarget{.provider = kOther, .model = "model"};

std::vector<core::llm::Tool> some_tools() {
    core::llm::Tool tool;
    tool.function.name = "read";
    tool.function.description = std::string(4'000, 'd');
    return {tool};
}

/// What the provider reported for a request that carried @p history.
void report(ContextGauge& gauge, std::vector<Message>& history, std::size_t prompt_tokens) {
    const auto estimate = core::context::ContextWindowTracker::estimate_for(history, kProvider, "model");
    gauge.record("a", {.prompt_tokens = prompt_tokens,
                       .estimated_tokens = estimate,
                       .tool_tokens = gauge.tool_tokens("model"),
                       .anchor = core::llm::conversation::Anchor::of(history)},
                 history);
}

} // namespace

TEST_CASE("The gauge counts tools from the request that offers them", "[context][gauge]") {
    ContextGauge gauge;
    const std::vector<Message> history{{.role = "user", .content = std::string(400, 'u')}};
    gauge.refresh(history, kTarget);
    CHECK(gauge.snapshot().estimated_context_tokens == 101);
    CHECK_FALSE(gauge.knows_offered_tools(history, kTarget));

    gauge.set_offered_tools(some_tools());
    gauge.refresh(history, kTarget);
    CHECK(gauge.knows_offered_tools(history, kTarget));
    CHECK(gauge.snapshot().estimated_context_tokens == 101 + gauge.tool_tokens("model"));

    // Offering none is known too, and is not the same as not knowing.
    gauge.set_offered_tools({});
    CHECK(gauge.knows_offered_tools(history, kTarget));
    CHECK(gauge.tool_tokens("model") == 0);
}

TEST_CASE("The gauge keeps each target's own measurement", "[context][gauge]") {
    ContextGauge gauge;
    gauge.set_offered_tools(some_tools());
    std::vector<Message> history{{.role = "user", .content = std::string(400, 'u')}};
    report(gauge, history, 9'000);
    gauge.refresh(history, kTarget);
    CHECK(gauge.snapshot().estimated_context_tokens == 9'000);
    // Counting for another target neither borrows the number nor replaces it.
    CHECK(gauge.measure(history, kOtherTarget).estimated_context_tokens < 2'000);
    CHECK(gauge.snapshot().estimated_context_tokens == 9'000);
}

TEST_CASE("A replaced conversation tells the gauge its own size and tools", "[context][gauge]") {
    ContextGauge first;
    first.set_offered_tools(some_tools());
    std::vector<Message> saved{{.role = "user", .content = "saved"}};
    report(first, saved, 9'000);

    ContextGauge gauge;
    gauge.set_offered_tools({});
    gauge.refresh({{.role = "user", .content = "other"}}, kTarget);
    gauge.conversation_replaced();
    gauge.refresh(saved, kTarget);
    CHECK(gauge.snapshot().estimated_context_tokens == 9'000);
    CHECK(gauge.tool_tokens("model") == first.tool_tokens("model"));

    gauge.conversation_replaced();
    CHECK_FALSE(gauge.knows_offered_tools({{.role = "user", .content = "new"}}, kTarget));
}

TEST_CASE("The gauge compacts where its policy says", "[context][gauge][compaction]") {
    ContextGauge gauge;
    const std::vector<Message> history{{.role = "user", .content = std::string(40'000, 'u')}};
    gauge.refresh(history, kTarget);
    CHECK_FALSE(gauge.compaction_due(history, kTarget, 0));
    CHECK(gauge.snapshot().auto_compact_tokens == 0);

    gauge.set_compaction_policy({.configured_token_threshold = 11'000}, kTarget);
    CHECK(gauge.snapshot().auto_compact_tokens == 11'000);
    CHECK_FALSE(gauge.compaction_due(history, kTarget, 0));
    CHECK(gauge.compaction_due(history, kTarget, 1'500));
    gauge.set_offered_tools(some_tools());
    CHECK(gauge.compaction_due(history, kTarget, 0));
}
