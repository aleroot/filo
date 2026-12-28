#include <catch2/catch_test_macros.hpp>

#include "core/agent/PromptState.hpp"
#include "core/agent/RepositoryContextMessage.hpp"
#include "core/context/PromptFramingFactory.hpp"
#include "core/memory/MemorySystem.hpp"
#include "core/memory/UserInsights.hpp"
#include "core/session/SessionStore.hpp"
#include "core/utils/DetachedWorkTracker.hpp"
#include "TestSessionContext.hpp"

#include <chrono>
#include <filesystem>
#include <format>
#include <memory>
#include <span>
#include <string>
#include <vector>

using core::agent::AgentMode;
using core::agent::PromptSources;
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
        CHECK(prompt.reframe(core::context::prompt_framing_for("model", "BUILD", nullptr), "model"));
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
    CHECK_FALSE(prompt.reframe(core::context::prompt_framing_for("model", "BUILD", nullptr), "model"));

    prompt.invalidate(PromptState::Memories::Keep);
    fixture.refresh(AgentMode::Research);
    CHECK(prompt.seed().prefix != built);
    CHECK(prompt.seed().settings.mode == AgentMode::Research);
}

TEST_CASE("An outdated prompt is written again only when that costs no cache", "[prompt-state]") {
    PromptFixture fixture;
    auto& prompt = fixture.prompt;
    const auto built = prompt.seed().prefix;
    // The mode stands for anything the prompt describes.
    prompt.outdate();
    fixture.refresh(AgentMode::Research);
    const auto unread = prompt.seed().prefix;
    CHECK(unread != built);

    static_cast<void>(prompt.open_request_plan("", ""));
    prompt.outdate();
    fixture.refresh(AgentMode::Build);
    CHECK(prompt.seed().prefix == unread);

    prompt.forget_announced();
    fixture.refresh(AgentMode::Build);
    CHECK(prompt.seed().prefix == built);
}

TEST_CASE("A prompt set aside comes back unless what it recalls was invalidated", "[prompt-state]") {
    PromptFixture fixture;
    auto& prompt = fixture.prompt;
    static_cast<void>(prompt.open_request_plan("", ""));
    const auto built = prompt.seed().prefix;
    CHECK_FALSE(prompt.bring_back());

    prompt.set_aside();
    prompt.forget_announced();
    prompt.outdate();
    fixture.refresh(AgentMode::Research);
    REQUIRE(prompt.seed().prefix != built);
    CHECK(prompt.bring_back());
    CHECK(prompt.seed().prefix == built);
    CHECK_FALSE(prompt.bring_back());

    prompt.set_aside();
    prompt.invalidate(PromptState::Memories::RecallAgain);
    CHECK_FALSE(prompt.bring_back());

    // One about to be written again is not worth keeping.
    prompt.set_aside();
    CHECK_FALSE(prompt.bring_back());
}

TEST_CASE("A prompt taken up elsewhere still waits for the insights it was written before",
          "[prompt-state]") {
    core::agent::PromptState::Seed seed;
    seed.prefix = "prompt";
    seed.awaiting_insights = true;
    seed.carried = true;
    PromptState prompt;
    prompt.adopt(seed);
    prompt.set_aside();
    prompt.adopt({});
    CHECK_FALSE(prompt.awaiting_insights());
    REQUIRE(prompt.bring_back());
    CHECK(prompt.awaiting_insights());
}

TEST_CASE("Insights scanned after a request carried the prompt add hints and leave it cached",
          "[prompt-state][insights]") {
    const auto root = std::filesystem::temp_directory_path()
        / std::format("filo_late_insights_{}", core::session::SessionStore::generate_id());
    const core::memory::MemoryStore store{root / "memory.json"};
    auto settings = store.settings();
    settings.insights = true;
    REQUIRE(store.save_settings(settings));
    const core::session::SessionStore sessions{root / "sessions"};
    for (const auto* id : {"aaaaaaaa", "bbbbbbbb", "cccccccc"}) {
        core::session::SessionData data;
        data.session_id = id;
        data.created_at = data.last_active_at = "2026-09-01T10:00:00Z";
        data.memory.emplace().store = store.path().string();
        data.messages = {{.role = "user", .content = "Please add unit tests. Run benchmarks then commit."}};
        REQUIRE(sessions.save(data));
    }
    const core::memory::MemorySystem memory(
        store, nullptr, std::make_shared<core::memory::UserInsights>(sessions, store.path()));

    PromptFixture fixture;
    auto& prompt = fixture.prompt;
    static_cast<void>(prompt.open_request_plan("", ""));
    // As a prompt written before the scan is left.
    auto seed = prompt.seed();
    seed.awaiting_insights = true;
    prompt.adopt(seed);
    const PromptSources sources{.session = fixture.session, .mode = AgentMode::Build,
                                .tools = fixture.tools, .conversation = fixture.conversation,
                                .memory = memory};
    static_cast<void>(memory.semantic_prompt_projection(fixture.session, fixture.conversation));
    REQUIRE(core::utils::DetachedWorkTracker::instance().wait_for_idle(std::chrono::seconds(10)));
    REQUIRE(memory.insights_ready());

    prompt.take_insights(sources);
    prompt.refresh(sources);
    CHECK(prompt.seed().prefix == seed.prefix);
    CHECK(prompt.seed().workflows.for_turn("Commit the changes.").contains("performance against baseline"));
    CHECK_FALSE(prompt.awaiting_insights());

    // Before a request carried it, the whole prompt can take them.
    prompt.adopt([&] { auto unread = seed; unread.carried = false; return unread; }());
    prompt.take_insights(sources);
    prompt.refresh(sources);
    CHECK(prompt.seed().prefix.contains("[Insights]"));
    std::filesystem::remove_all(root);
}

TEST_CASE("A rewound conversation is told again what its prompt does not say", "[prompt-state]") {
    PromptFixture fixture;
    auto& prompt = fixture.prompt;
    static_cast<void>(prompt.open_request_plan("", ""));
    const auto to_research = prompt.session_update(fixture.session, AgentMode::Research);
    REQUIRE(to_research);
    const auto to_build = prompt.session_update(fixture.session, AgentMode::Build);
    REQUIRE(to_build);

    // Everything is left: nothing to tell.
    const std::vector<core::llm::Message> whole{*to_research, *to_build};
    prompt.rewind_announced(whole);
    CHECK_FALSE(prompt.session_update(fixture.session, AgentMode::Build));
    // The update back to BUILD is gone, so the model still believes the other.
    prompt.rewind_announced(std::span(whole).first(1));
    CHECK(prompt.session_update(fixture.session, AgentMode::Build));
    // No update is left: the prompt says BUILD.
    prompt.rewind_announced({});
    CHECK_FALSE(prompt.session_update(fixture.session, AgentMode::Build));
    CHECK(prompt.session_update(fixture.session, AgentMode::Research));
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
