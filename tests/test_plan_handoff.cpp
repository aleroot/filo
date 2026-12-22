#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "TestSessionContext.hpp"
#include "core/agent/Agent.hpp"
#include "core/agent/PlanHandoff.hpp"
#include "core/llm/ModelRegistry.hpp"
#include "core/llm/ToolDeclarations.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/tools/ToolNames.hpp"

#include <algorithm>
#include <atomic>
#include <functional>
#include <future>
#include <mutex>

using namespace core::agent;
using Catch::Matchers::ContainsSubstring;
namespace names = core::tools::names;

namespace {

/// Serves "planner", whose plans "worker" carries out. Answers each request
/// with the next entry of the script.
class OrchestratorProvider final : public core::llm::LLMProvider {
public:
    struct Reply {
        std::string tool;
        std::string arguments;
        std::function<void()> before = {};
    };

    explicit OrchestratorProvider(std::vector<Reply> script) : script_(std::move(script)) {}

    [[nodiscard]] core::llm::ProviderCapabilities capabilities() const override {
        return {.supports_tool_calls = true};
    }

    [[nodiscard]] std::optional<core::llm::ModelInfo> catalog_card(std::string_view model) const override {
        core::llm::ModelInfo card;
        card.canonical_id = std::string(model);
        if (model == "planner") card.execution_model = "worker";
        return card;
    }

    void stream_response(const core::llm::ChatRequest& request,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        std::size_t index = 0;
        {
            std::lock_guard lock(mutex_);
            index = requests_.size();
            requests_.push_back(request);
        }
        if (index >= script_.size()) {
            callback(core::llm::StreamChunk::make_content("done"));
            callback(core::llm::StreamChunk::make_final());
            return;
        }
        const auto& reply = script_[index];
        if (reply.before) reply.before();
        core::llm::StreamChunk chunk;
        chunk.tools = {core::llm::ToolCall{
            .index = 0,
            .id = "call-" + std::to_string(index),
            .function = {.name = reply.tool, .arguments = reply.arguments},
        }};
        chunk.is_final = true;
        callback(chunk);
    }

    [[nodiscard]] std::vector<core::llm::ChatRequest> requests() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }

    [[nodiscard]] std::vector<std::string> models() const {
        std::vector<std::string> models;
        for (const auto& request : requests()) models.push_back(request.model);
        return models;
    }

private:
    std::vector<Reply> script_;
    mutable std::mutex mutex_;
    std::vector<core::llm::ChatRequest> requests_;
};

class WriteTool final : public core::tools::Tool {
public:
    [[nodiscard]] core::tools::ToolDefinition get_definition() const override {
        return {.name = std::string(names::kWriteFile), .title = "Write", .description = "Writes."};
    }
    [[nodiscard]] std::string execute(const std::string&, const core::context::SessionContext&) override {
        ++runs;
        return R"({"ok":true})";
    }
    std::atomic<int> runs{0};
};

struct Conversation {
    explicit Conversation(std::vector<OrchestratorProvider::Reply> script)
        : provider(std::make_shared<OrchestratorProvider>(std::move(script))) {
        tools.register_tool(write);
        agent = std::make_shared<Agent>(provider, tools, test_support::make_workspace_session_context());
        agent->set_permission_profile(PermissionProfile::Autonomous);
        agent->set_active_model("planner");
    }

    void send(const std::string& text, Agent::TurnCallbacks callbacks = {}) {
        auto finished = std::make_shared<std::promise<void>>();
        auto done = finished->get_future();
        agent->send_message(text, [](const std::string&) {},
                            [](const std::string&, const std::string&) {},
                            [finished] { finished->set_value(); }, std::move(callbacks));
        REQUIRE(done.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
    }

    core::tools::ToolManager tools;
    std::shared_ptr<WriteTool> write = std::make_shared<WriteTool>();
    std::shared_ptr<OrchestratorProvider> provider;
    std::shared_ptr<Agent> agent;
};

const std::string kExit(names::kExitPlanMode);
const std::string kEnter(names::kEnterPlanMode);
const std::string kWrite(names::kWriteFile);
constexpr auto kPlan = R"({"plan":"1. write it"})";
constexpr auto kReport = R"({"report":"failed twice"})";

[[nodiscard]] bool offers(const core::llm::ChatRequest& request, std::string_view name) {
    return std::ranges::any_of(request.tools, [&](const auto& tool) { return tool.function.name == name; });
}

} // namespace

TEST_CASE("A plan moves the turn to the execution model and back", "[agent][plan-handoff]") {
    PlanHandoff handoff("planner", "worker");
    CHECK(handoff.model() == "planner");
    CHECK_THAT(handoff.hand_back(kReport), ContainsSubstring("error"));
    CHECK_THAT(handoff.hand_off(R"({"plan":""})"), ContainsSubstring("error"));
    CHECK(handoff.model() == "planner");

    CHECK_THAT(handoff.hand_off(kPlan), ContainsSubstring("execution model"));
    CHECK(handoff.model() == "worker");
    CHECK_THAT(handoff.hand_off(kPlan), ContainsSubstring("error"));
    CHECK_THAT(handoff.hand_back("{}"), ContainsSubstring("error"));
    CHECK(handoff.model() == "worker");

    CHECK_THAT(handoff.hand_back(kReport), ContainsSubstring("planning model"));
    CHECK(handoff.model() == "planner");
}

TEST_CASE("An orchestrator turn edits on the execution model only", "[agent][plan-handoff]") {
    Conversation chat({{kWrite, "{}"}, {kExit, kPlan}, {kWrite, "{}"}});
    chat.send("add a file");

    CHECK(chat.provider->models() == std::vector<std::string>{"planner", "planner", "worker", "worker"});
    CHECK(chat.write->runs == 1);
    const auto requests = chat.provider->requests();
    CHECK_THAT(requests[1].messages.back().content, ContainsSubstring("Call exit_plan_mode"));
    // Both models are offered the same tools, so neither loses its cache.
    REQUIRE(requests[0].tools.size() == requests[2].tools.size());
    CHECK(std::ranges::equal(requests[0].tools, requests[2].tools, core::llm::same_tool_declaration));

    // The next message starts on the planning model again.
    chat.send("thanks");
    CHECK(chat.provider->models().back() == "planner");
}

TEST_CASE("The execution model hands back to the planning model", "[agent][plan-handoff]") {
    Conversation chat({{kExit, kPlan}, {kEnter, kReport}, {kExit, kPlan}});
    chat.send("add a file");
    CHECK(chat.provider->models() == std::vector<std::string>{"planner", "worker", "planner", "worker"});
}

TEST_CASE("The planning model reads what arrives during execution", "[agent][plan-handoff]") {
    Agent* agent = nullptr;
    Conversation chat({{kExit, kPlan}, {kWrite, "{}", [&] {
        CHECK(agent->steer({.role = "user", .content = "wait, use JSON"}, Agent::SteeringSender::Filo));
    }}});
    agent = chat.agent.get();
    chat.send("add a file");
    CHECK(chat.provider->models() == std::vector<std::string>{"planner", "worker", "planner"});
}

TEST_CASE("A turn that cannot hand off keeps its model and its tools", "[agent][plan-handoff]") {
    SECTION("a model with no execution model") {
        Conversation chat({{kWrite, "{}"}, {kExit, kPlan}});
        chat.agent->set_active_model("solo");
        chat.send("add a file");
        CHECK(chat.provider->models() == std::vector<std::string>{"solo", "solo", "solo"});
        CHECK(chat.write->runs == 1);
        CHECK_FALSE(offers(chat.provider->requests()[0], kExit));
    }
    SECTION("an allow-list without the handoff") {
        Conversation chat({{kWrite, "{}"}});
        chat.send("add a file", {.allowed_tools = {kWrite}});
        CHECK(chat.provider->models() == std::vector<std::string>{"planner", "planner"});
        CHECK(chat.write->runs == 1);
    }
    SECTION("an allow-list with no way back") {
        Conversation chat({{kWrite, "{}"}});
        chat.send("add a file", {.allowed_tools = {kWrite, kExit}});
        CHECK(chat.write->runs == 1);
        CHECK_FALSE(offers(chat.provider->requests()[0], kExit));
    }
    SECTION("a read-only mode") {
        Conversation chat({{kExit, kPlan}});
        chat.agent->set_mode("PLAN");
        chat.send("plan it");
        CHECK(chat.provider->models() == std::vector<std::string>{"planner", "planner"});
        CHECK_FALSE(offers(chat.provider->requests()[0], kExit));
    }
}
