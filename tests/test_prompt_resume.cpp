#include <catch2/catch_test_macros.hpp>

#include "PromptCacheTestSupport.hpp"
#include "core/agent/PromptSeedCodec.hpp"
#include "core/memory/MemorySystem.hpp"
#include "core/session/SessionStore.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>

using namespace std::chrono_literals;
using core::agent::Agent;
using core::llm::PromptCacheProfile;
using core::session::SessionData;
using core::session::SessionStore;

namespace {

/// A project on disk that outlives the processes working on it. Each agent
/// it makes stands for one of them.
struct Project {
    std::filesystem::path root = std::filesystem::temp_directory_path()
        / std::format("filo_prompt_resume_{}", SessionStore::generate_id());
    std::filesystem::path primary = root / "project";
    core::memory::MemoryStore memories{root / "memory.json"};
    core::tools::ToolManager tools;
    std::shared_ptr<test_support::CachingProvider> provider =
        std::make_shared<test_support::CachingProvider>(PromptCacheProfile::documented(5min, true));

    Project() {
        std::filesystem::create_directories(primary);
        instruct("Use tabs.");
        remember("A fact known from the start.");
    }
    ~Project() {
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);
    }
    Project(const Project&) = delete;
    Project& operator=(const Project&) = delete;

    void instruct(std::string_view rule) const { std::ofstream(primary / "AGENTS.md") << rule; }
    void remember(const std::string& fact) const {
        REQUIRE(memories.for_context(context()).remember(fact).ok);
    }
    [[nodiscard]] core::context::SessionContext context() const {
        return test_support::make_session_context(
            core::workspace::WorkspaceSnapshot{.primary = primary, .enforce = true, .version = 1},
            core::context::SessionTransport::cli, "resume01");
    }
    [[nodiscard]] std::shared_ptr<Agent> start(const core::memory::MemoryStore& store) {
        auto agent = std::make_shared<Agent>(
            provider, tools, context(), root / "results", nullptr, nullptr, nullptr,
            std::make_shared<core::memory::MemorySystem>(
                store, std::make_shared<core::memory::NullToolRecoveryMemory>()));
        agent->set_active_provider_name("caching");
        agent->set_active_model("cache-model");
        return agent;
    }
    [[nodiscard]] std::shared_ptr<Agent> start() { return start(memories); }

    /// @p agent's conversation, through the file another process reads.
    [[nodiscard]] SessionData saved(const Agent& agent) const {
        SessionData data;
        data.session_id = "resume01";
        data.last_active_at = SessionStore::now_iso8601();
        data.provider = "caching";
        data.model = "cache-model";
        data.mode = agent.get_mode();
        data.messages = agent.get_history();
        data.todos = agent.get_todos();
        data.memory = agent.session_memory();
        data.prompt = agent.saved_prompt();
        data.created_at = "2026-12-28T10:00:00Z";
        const auto sessions = root / "sessions";
        REQUIRE(SessionStore{sessions}.save(data));
        auto read = SessionStore{sessions}.load_by_id(data.session_id);
        REQUIRE(read);
        return *read;
    }
    static void resume(Agent& agent, const SessionData& data) {
        agent.load_history(data.messages, data.context_summary, data.mode);
        agent.restore_session_memory(data.memory);
        agent.restore_todos(data.todos);
        agent.restore_prompt_cache(data);
    }
    core::llm::ChatRequest ask(const std::shared_ptr<Agent>& agent, const std::string& prompt) {
        test_support::send_prompt_and_wait(agent, prompt);
        return provider->requests().back();
    }
};

[[nodiscard]] auto updates(const core::llm::ChatRequest& request, std::string_view text) {
    return std::ranges::count_if(request.messages, [&](const core::llm::Message& message) {
        return message.role == "user" && message.synthetic && message.content.contains(text);
    });
}

} // namespace

TEST_CASE("A conversation resumed while its cache is warm keeps the prompt it was cached under",
          "[prompt-cache][resume][regression]") {
    Project project;
    const auto first = project.start();
    REQUIRE(first->add_todo("Measure the cache."));
    const auto before = project.ask(first, "first");
    const auto prompt = before.prompt_plan.render();
    REQUIRE(prompt.contains("Measure the cache."));
    REQUIRE(prompt.contains("Use tabs."));
    // A prompt written again would recall this too.
    project.remember("A fact learned later.");
    auto data = project.saved(*first);
    const auto second = project.start();

    SECTION("nothing else changed") {
        Project::resume(*second, data);
        const auto after = project.ask(second, "next");
        CHECK(after.prompt_plan.render() == prompt);
        CHECK(after.messages.front().content == before.messages.front().content);
        CHECK(updates(after, "[Session Update]") == 0);
        CHECK(updates(after, "[Task State Update]") == 0);
        // The third process resumes from what the second saved.
        const auto third = project.start();
        Project::resume(*third, project.saved(*second));
        CHECK(project.ask(third, "again").prompt_plan.render() == prompt);
    }
    SECTION("instructions edited meanwhile are told once") {
        project.instruct("Use spaces.");
        Project::resume(*second, data);
        const auto after = project.ask(second, "next");
        CHECK(after.prompt_plan.render() == prompt);
        CHECK(updates(after, "Use spaces.") == 1);
        CHECK(updates(project.ask(second, "again"), "[Session Update]") == 1);
    }
    SECTION("another folder and task are told once") {
        const auto library = project.root / "library";
        std::filesystem::create_directories(library);
        REQUIRE(second->grant_workspace_paths({library}) == 1);
        Project::resume(*second, data);
        REQUIRE(second->add_todo("Save the money."));
        const auto after = project.ask(second, "next");
        CHECK(after.prompt_plan.render() == prompt);
        CHECK(updates(after, library.string()) == 1);
        CHECK(updates(after, "Save the money.") == 1);
        CHECK(updates(project.ask(second, "again"), "[Session Update]") == 1);
    }
    SECTION("instructions that differ wait for a new prompt") {
        // As when a starting process has yet to fetch the model's catalog card.
        const auto at = data.prompt->find("You are Filo");
        REQUIRE(at != std::string::npos);
        data.prompt->replace(at, 12, "You were Filo");
        Project::resume(*second, data);
        CHECK(project.ask(second, "next").prompt_plan.render().starts_with("You were Filo"));
        second->compact_history("What happened so far.");
        CHECK(project.ask(second, "again").prompt_plan.render().starts_with("You are Filo"));
    }
    SECTION("another mode is told") {
        data.mode = "PLAN";
        Project::resume(*second, data);
        const auto after = project.ask(second, "next");
        CHECK(after.prompt_plan.render() == prompt);
        CHECK(updates(after, "Mode is now RESEARCH (was BUILD)") == 1);
    }
    SECTION("compaction writes a new one") {
        Project::resume(*second, data);
        second->compact_history("What happened so far.");
        CHECK(project.ask(second, "next").prompt_plan.render().contains("A fact learned later."));
    }
}

TEST_CASE("A resumed conversation gets a new prompt when the saved one no longer serves it",
          "[prompt-cache][resume]") {
    Project project;
    const auto first = project.start();
    project.ask(first, "first");
    project.remember("A fact learned later.");
    auto data = project.saved(*first);
    REQUIRE_FALSE(data.prompt->empty());
    auto second = project.start();

    SECTION("its cache has expired") {
        data.last_active_at = SessionStore::to_iso8601(std::chrono::system_clock::now() - 1h);
    }
    SECTION("the session was saved by an older version") { data.prompt.reset(); }
    SECTION("the saved prompt is damaged") { data.prompt = R"({"layers":[{"kind":99}]})"; }
    SECTION("another model answers") { data.model = "other-model"; }
    SECTION("the tools it names are not offered") {
        second->set_tool_selection(core::tools::ToolSelection::from_setting("read"));
    }
    SECTION("no request carried the current one") {
        first->compact_history("What happened so far.");
        CHECK(first->saved_prompt().empty());
        data.prompt = first->saved_prompt();
    }
    Project::resume(*second, data);
    CHECK(project.ask(second, "next").prompt_plan.render().contains("A fact learned later."));
}

TEST_CASE("A conversation resumed with other memories does not recall the old ones",
          "[prompt-cache][resume][memory]") {
    Project project;
    const auto first = project.start();
    REQUIRE(project.ask(first, "first").prompt_plan.render().contains("known from the start"));
    const auto second = project.start(core::memory::MemoryStore{project.root / "other.json"});
    Project::resume(*second, project.saved(*first));
    CHECK_FALSE(project.ask(second, "next").prompt_plan.render().contains("known from the start"));
}

TEST_CASE("A prompt seed survives its encoding", "[prompt-state][resume]") {
    using core::agent::AgentMode;
    using core::context::ContextLayerKind;
    using core::context::PromptStability;
    core::agent::PromptState::Seed seed;
    seed.plan.append({ContextLayerKind::RuntimeInstructions, PromptStability::Stable, "runtime", "Be \"brief\".\n"});
    seed.plan.append({ContextLayerKind::ProjectSteering, PromptStability::Workspace, "steering", "Use tabs."});
    seed.prefix = seed.plan.render();
    seed.memory_entry_ids = {"m1", "m2"};
    seed.tools = core::tools::ToolSelection::from_setting("read");
    seed.settings = {.workspace = {.primary = "/work/app"}, .steering = "Use tabs."};
    auto told = seed.settings;
    told.mode = AgentMode::Research;
    told.workspace.directories = {"/work/lib"};
    told.steering.clear();
    seed.announced_settings = told;
    seed.task_state = "one";
    seed.announced_task_state = "two";
    seed.announcements = {{.message = "[Session Update]", .settings = told, .task_state = "two"}};

    const auto read = core::agent::decode_prompt_seed(core::agent::encode_prompt_seed(seed));
    REQUIRE(read);
    CHECK(read->prefix == seed.prefix);
    CHECK(read->plan.layers().front().stability == PromptStability::Stable);
    CHECK(read->memory_entry_ids == seed.memory_entry_ids);
    CHECK(read->tools == seed.tools);
    CHECK(read->settings == seed.settings);
    CHECK(read->announced_settings == seed.announced_settings);
    CHECK(read->task_state == seed.task_state);
    CHECK(read->announced_task_state == seed.announced_task_state);
    REQUIRE(read->announcements.size() == 1);
    CHECK(read->announcements[0].message == "[Session Update]");
    CHECK(read->announcements[0].settings == told);
    CHECK(read->announcements[0].task_state == "two");

    const auto* unordered = R"({"layers":[{"kind":7,"stability":3,"name":"a","content":"a"},)"
                            R"({"kind":0,"stability":0,"name":"b","content":"b"}]})";
    for (const auto* broken : {"", "[]", "{}", R"({"layers":3})", unordered}) {
        CHECK_FALSE(core::agent::decode_prompt_seed(broken));
    }
}

TEST_CASE("A session file carries the prompt once while it stays the same",
          "[session][resume]") {
    Project project;
    const SessionStore store{project.root / "sessions"};
    SessionData data;
    data.session_id = "resume01";
    data.created_at = "2026-12-28T10:00:00Z";
    data.messages = {{.role = "user", .content = "first"}};
    // Incompressible, so that a second copy would show in the file's size.
    std::string prompt;
    while (prompt.size() < 40'000) prompt += SessionStore::generate_id();
    data.prompt = prompt;
    REQUIRE(store.save(data));
    const auto path = store.compute_path(data);
    const auto size = std::filesystem::file_size(path);

    const auto reload = [&] { return SessionStore{project.root / "sessions"}.load_by_id("resume01"); };
    for (int turn = 0; turn < 3; ++turn) {
        data.messages.push_back({.role = "assistant", .content = std::format("answer {}", turn)});
        REQUIRE(store.save(data));
    }
    CHECK(std::filesystem::file_size(path) < size + 10'000);
    auto read = reload();
    REQUIRE(read);
    CHECK(read->prompt == prompt);
    CHECK(read->messages.size() == 4);

    // A process that resumed it does not write it again either.
    const SessionStore other{project.root / "sessions"};
    REQUIRE(other.load_by_id("resume01"));
    data.messages.push_back({.role = "user", .content = "next"});
    REQUIRE(other.save(data));
    CHECK(std::filesystem::file_size(path) < size + 10'000);

    data.prompt = "";
    REQUIRE(other.save(data));
    read = reload();
    REQUIRE(read);
    CHECK(read->prompt == "");
}
