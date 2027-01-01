#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/llm/RequestedModel.hpp"

#include <vector>

using namespace core::llm;
using Catch::Matchers::ContainsSubstring;

namespace {

const std::vector<ServedModels> kServed{
    {.provider = "claude", .models = {{"claude-opus-5-5", "Claude Opus 5.5"}, {"claude-opus-5", "Claude Opus 5"}}},
    {.provider = "openai", .models = {{"gpt-6.1-terra"}, {"shared-model"}}},
    {.provider = "openai-api", .models = {{"gpt-6.1-terra"}, {"shared-model"}}},
};

} // namespace

TEST_CASE("A requested model runs on the provider that lists its id", "[requested-model]") {
    const auto found = match_requested_model({.model = "Claude-Opus-5-5"}, kServed, {.provider = "openai"});
    REQUIRE(found);
    CHECK(found->provider == "claude");
    CHECK(found->model == "claude-opus-5-5");
}

TEST_CASE("A short model name is answered with the ids it may mean", "[requested-model]") {
    const auto found = match_requested_model({.model = "opus"}, kServed, {.provider = "openai"});
    REQUIRE_FALSE(found);
    CHECK_THAT(found.error(), ContainsSubstring("claude · claude-opus-5-5, claude · claude-opus-5."));
    CHECK_THAT(found.error(), !ContainsSubstring("terra"));
}

TEST_CASE("An id several providers serve runs on the conversation's or asks which", "[requested-model]") {
    const auto own = match_requested_model({.model = "gpt-6.1-terra"}, kServed, {.provider = "openai-api"});
    REQUIRE(own);
    CHECK(own->provider == "openai-api");

    const auto asked = match_requested_model({.model = "gpt-6.1-terra"}, kServed, {.provider = "claude"});
    REQUIRE_FALSE(asked);
    CHECK_THAT(asked.error(), ContainsSubstring("openai, openai-api"));
}

TEST_CASE("A named provider checks the id against its catalog when it has one", "[requested-model]") {
    auto claude = kServed.front();
    claude.listed_by_provider = true;
    const auto missing = match_requested_model({.provider = "claude", .model = "gpt-6.1-terra"},
                                               std::span(&claude, 1), {});
    REQUIRE_FALSE(missing);
    CHECK_THAT(missing.error(), ContainsSubstring("It lists: claude · claude-opus-5-5"));

    const std::vector<ServedModels> unlisted{{.provider = "custom"}};
    const auto as_written = match_requested_model({.provider = "custom", .model = "My-Model"}, unlisted, {});
    REQUIRE(as_written);
    CHECK(as_written->provider == "custom");
    CHECK(as_written->model == "My-Model");

    // Without the provider's own list, a new id is taken; a short name is not.
    claude.listed_by_provider = false;
    CHECK(match_requested_model({.provider = "claude", .model = "claude-sonnet-6"}, std::span(&claude, 1), {}));
    CHECK_FALSE(match_requested_model({.provider = "claude", .model = "opus"}, std::span(&claude, 1), {}));
}

TEST_CASE("A model nobody lists names the signed-in providers", "[requested-model]") {
    const auto found = match_requested_model({.model = "nonesuch"}, kServed, {});
    REQUIRE_FALSE(found);
    CHECK_THAT(found.error(), ContainsSubstring("Signed-in providers: claude, openai, openai-api."));
}
