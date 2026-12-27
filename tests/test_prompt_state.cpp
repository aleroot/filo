#include <catch2/catch_test_macros.hpp>

#include "core/agent/PromptState.hpp"
#include "core/agent/RepositoryContextMessage.hpp"
#include "core/context/PromptFramingFactory.hpp"
#include "core/memory/MemorySystem.hpp"
#include "TestSessionContext.hpp"

#include <string>
#include <vector>

using core::agent::AgentMode;
using core::agent::PromptState;
using core::context::ProjectFactsSnapshot;

namespace {

/// A prompt written for a session, as the first request finds it.
struct PromptFixture {
    core::context::SessionContext session = test_support::make_workspace_session_context();
    core::tools::ToolSelection tools;
    std::vector<core::llm::Message> conversation;
    core::memory::MemorySystem memory;
    PromptState prompt;

    void refresh(AgentMode mode = AgentMode::Build) {
        prompt.refresh({.session = session, .mode = mode, .tools = tools,
                        .conversation = conversation, .memory = memory});
    }
    PromptFixture() {
        CHECK(prompt.reframe(core::context::prompt_framing_for("model", "BUILD", nullptr)));
        refresh();
    }
};

} // namespace

TEST_CASE("The prompt is written again only when something it describes changed", "[prompt-state]") {
    PromptFixture fixture;
    auto& prompt = fixture.prompt;
    REQUIRE(prompt.written());
    const auto built = prompt.seed().prefix;
    // Nothing said the mode changed, so the cached bytes stay.
    fixture.refresh(AgentMode::Research);
    CHECK(prompt.seed().prefix == built);
    CHECK_FALSE(prompt.reframe(core::context::prompt_framing_for("model", "BUILD", nullptr)));

    prompt.invalidate();
    fixture.refresh(AgentMode::Research);
    CHECK(prompt.seed().prefix != built);
    CHECK(prompt.seed().settings.mode == AgentMode::Research);
}

TEST_CASE("A setting reaches the model once, by the prompt or by an update", "[prompt-state]") {
    PromptFixture fixture;
    auto& prompt = fixture.prompt;
    // The first request's prompt will tell it.
    CHECK_FALSE(prompt.session_update(fixture.session, AgentMode::Research));

    const auto plan = prompt.open_request_plan("summary", "state");
    CHECK(plan.layers().size() == prompt.seed().plan.layers().size() + 2);
    CHECK_FALSE(prompt.session_update(fixture.session, AgentMode::Build));
    const auto update = prompt.session_update(fixture.session, AgentMode::Research);
    REQUIRE(update);
    CHECK(update->synthetic);
    CHECK(core::agent::is_state_update(*update));
    CHECK_FALSE(prompt.session_update(fixture.session, AgentMode::Research));

    prompt.forget_announced_settings();
    CHECK_FALSE(prompt.session_update(fixture.session, AgentMode::Build));
}

TEST_CASE("The task state freezes with the first request and then arrives as updates",
          "[prompt-state]") {
    PromptState prompt;
    std::string live = "goal one";
    const auto render = [&] { return live; };
    CHECK_FALSE(prompt.task_state_update(render));
    CHECK(prompt.task_state(render) == "goal one");
    live = "goal two";
    CHECK(prompt.task_state(render) == "goal one");

    const auto update = prompt.task_state_update(render);
    REQUIRE(update);
    CHECK(update->content.contains("goal two"));
    CHECK_FALSE(prompt.task_state_update(render));
    // A fork that takes the seed knows what its parent told the model.
    PromptState fork;
    fork.adopt(prompt.seed());
    CHECK_FALSE(fork.task_state_update(render));

    live.clear();
    CHECK(prompt.task_state_update(render)->content.contains("No goal or task plan is active."));
    prompt.forget_announced();
    CHECK(prompt.task_state(render).empty());
}

TEST_CASE("Repository facts are told whole once, then by what changed", "[prompt-state]") {
    PromptState prompt;
    CHECK_FALSE(prompt.project_facts_update(std::nullopt));
    const ProjectFactsSnapshot first{.status = "## main", .tree = "src/"};
    const auto told = prompt.project_facts_update(first);
    REQUIRE(told);
    CHECK(core::agent::is_repository_context_message(*told));
    CHECK_FALSE(prompt.project_facts_update(first));

    // A resumed conversation goes on from the facts its messages carry.
    PromptState resumed;
    const std::vector<core::llm::Message> saved{*told, {.role = "user", .content = "next"}};
    resumed.restore_project_facts(saved);
    CHECK_FALSE(resumed.project_facts_update(first));
    CHECK(resumed.project_facts_update(ProjectFactsSnapshot{.status = "## topic", .tree = "src/"}));
}
