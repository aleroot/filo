#include <catch2/catch_test_macros.hpp>

#include "core/agent/CompactionFiles.hpp"
#include "core/agent/SubagentOrchestrator.hpp"
#include "core/agent/ToolDispatcher.hpp"
#include "core/agent/ToolOffer.hpp"
#include "core/context/PromptFraming.hpp"
#include "core/llm/advisor/ConversationAdvisor.hpp"
#include "core/agent/ToolPermissions.hpp"
#include "core/agent/ToolResultStore.hpp"
#include "core/session/TodoManager.hpp"
#include "core/tools/ReadToolResultTool.hpp"
#include "core/tools/TodoTool.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/tools/ToolNames.hpp"
#include "TestSessionContext.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace core::agent;
using core::llm::ToolCall;
using core::tools::ToolAnnotations;
using core::tools::ToolDefinition;

namespace {

core::context::SessionContext context() {
    return test_support::make_workspace_session_context();
}

/// A registry tool that answers with what it was called with.
class EchoTool final : public core::tools::Tool {
public:
    EchoTool(std::string name, ToolAnnotations annotations)
        : name_(std::move(name)), annotations_(annotations) {}

    ToolDefinition get_definition() const override {
        return {.name = name_, .annotations = annotations_};
    }
    std::string execute(const std::string& arguments, const core::context::SessionContext&) override {
        return arguments;
    }
    std::string execute(const std::string& arguments,
                        const core::tools::ToolInvocationContext& invocation) override {
        return R"({"call":")" + invocation.tool_call_id + R"(","model":")" + invocation.model_name
            + R"(","arguments":)" + arguments + "}";
    }

private:
    std::string name_;
    ToolAnnotations annotations_;
};

/// A registry holding one EchoTool.
struct Registry {
    core::tools::ToolManager tools;
    Registry(std::string name, ToolAnnotations annotations) {
        tools.register_tool(std::make_shared<EchoTool>(std::move(name), annotations));
    }
};

/// Gates that count their prompts and answer @p approve.
struct CountingGate {
    int asked = 0;
    bool approve = true;
    ToolPermissions::Gate gate() {
        return [this](std::string_view, std::string_view) {
            ++asked;
            return approve;
        };
    }
};

struct FakeConversation final : ToolConversation {
    bool interrupted = false;
    std::optional<WebRunOffer> web;
    std::string reviewed;

    core::context::SessionContext session_context() const override { return context(); }
    ConversationSnapshot snapshot() const override {
        return {.history = std::make_shared<const std::vector<core::llm::Message>>()};
    }
    std::string conversation_scope() const override { return {}; }
    std::string prompt_cache_key() const override { return {}; }
    std::string root_turn_id() const override { return "root"; }
    std::optional<WebRunOffer> web_run_offer() const override { return web; }
    std::string web_run_input() const override { return {}; }
    bool sleep_interrupted() const override { return interrupted; }
    std::shared_ptr<core::memory::MemorySystem> memory_system() const override { return {}; }
    std::shared_ptr<core::session::ExecutionJournal> execution_journal() const override { return {}; }
    std::string review(std::string_view arguments, const std::function<bool()>&) override {
        reviewed = std::string(arguments);
        return R"({"status":"reviewed"})";
    }
};

ToolCall call(std::string name, std::string arguments) {
    ToolCall made;
    made.id = "call_7";
    made.function.name = std::move(name);
    made.function.arguments = std::move(arguments);
    return made;
}

std::string now() { return "2026-12-22T00:00:00Z"; }

ToolCallScope scope() { return ToolCallScope{.session_context = context()}; }

/// A dispatcher over @p registry with the conversation's own tools.
struct DispatcherFixture {
    core::tools::ToolManager& registry;
    FakeConversation conversation;
    SubagentOrchestrator orchestrator{registry};
    core::session::TodoManager todo_manager{&now};
    core::tools::TodoTool todos{todo_manager};
    ToolResultStore store{std::filesystem::temp_directory_path() / "filo-dispatcher-test"};
    core::tools::ReadToolResultTool stored_results{store};
    ToolPermissions permissions{registry, {}};
    RecentFiles recent_files;
    ToolDispatcher dispatcher{
        ToolDispatcher::Services{
            .registry = registry,
            .orchestrator = orchestrator,
            .todos = todos,
            .stored_results = stored_results,
            .permissions = permissions,
            .recent_files = recent_files,
        },
        conversation};

    explicit DispatcherFixture(core::tools::ToolManager& tools) : registry(tools) {}
};

} // namespace

TEST_CASE("A destructive tool asks, unless the profile trusts everything", "[tool-permissions]") {
    Registry registry("launch", {.destructive_hint = true});
    ToolPermissions permissions(registry.tools, {});
    CountingGate gate;
    permissions.set_gate(gate.gate());

    CHECK(permissions.check("launch", "{}", context()));
    CHECK(gate.asked == 1);
    gate.approve = false;
    CHECK_FALSE(permissions.check("launch", "{}", context()));

    permissions.set_profile(PermissionProfile::Autonomous);
    CHECK(permissions.check("launch", "{}", context()));
    CHECK(gate.asked == 2);
}

TEST_CASE("A tool that only reads runs without asking", "[tool-permissions]") {
    Registry registry("lookup", {.read_only_hint = true});
    ToolPermissions permissions(registry.tools, {});
    CountingGate gate;
    permissions.set_gate(gate.gate());
    CHECK(permissions.check("lookup", "{}", context()));
    CHECK(gate.asked == 0);
}

TEST_CASE("Reading a local file stays a plain read; reading a URL asks", "[tool-permissions]") {
    const std::string read(core::tools::names::kRead);
    Registry registry(read, {.read_only_hint = true, .open_world_hint = true});
    ToolPermissions permissions(registry.tools, {});
    CountingGate gate;
    permissions.set_gate(gate.gate());

    CHECK(permissions.check(read, R"({"path":"notes.txt"})", context()));
    CHECK(gate.asked == 0);
    CHECK(permissions.check(read, R"({"path":"https://example.com"})", context()));
    CHECK(gate.asked == 1);
}

TEST_CASE("Without a gate, what would ask is approved", "[tool-permissions]") {
    Registry registry("launch", {.destructive_hint = true});
    ToolPermissions permissions(registry.tools, {});
    CHECK(permissions.check("launch", "{}", context()));
}

TEST_CASE("The Standard profile lets file edits through", "[tool-permissions]") {
    const std::string write(core::tools::names::kWriteFile);
    Registry registry(write, {.destructive_hint = true});
    ToolPermissions permissions(registry.tools, {});
    CountingGate gate;
    permissions.set_gate(gate.gate());
    permissions.set_profile(PermissionProfile::Standard);
    CHECK(permissions.check(write, R"({"file_path":"a.txt","content":"x"})", context()));
    CHECK(gate.asked == 0);
}

TEST_CASE("A registry tool runs with its call's context", "[tool-dispatcher]") {
    Registry registry("echo", {});
    DispatcherFixture fixture(registry.tools);
    const auto result = fixture.dispatcher.dispatch(
        call("echo", "{}"), ToolCallScope{.session_context = context(), .model = "kimi-k3"});
    CHECK(result.output == R"({"call":"call_7","model":"kimi-k3","arguments":{}})");
}

TEST_CASE("The conversation's own tools have contracts", "[tool-dispatcher]") {
    core::tools::ToolManager registry;
    DispatcherFixture fixture(registry);
    namespace names = core::tools::names;
    for (const auto name : {names::kExec, names::kWait, names::kWriteTodos, names::kReadToolResult,
                            names::kAdvisor, names::kSleep, names::kSendMessageToUserAsync}) {
        CAPTURE(name);
        CHECK(fixture.dispatcher.definition(std::string(name)).has_value());
    }
    CHECK(fixture.dispatcher.definition(std::string(SubagentOrchestrator::kTaskToolName)));
    CHECK_FALSE(fixture.dispatcher.definition("missing"));

    // web.run exists only for a model it is offered to.
    CHECK_FALSE(fixture.dispatcher.definition(std::string(names::kWebRun)));
    fixture.conversation.web = WebRunOffer{.model = "gpt-6.2-sol"};
    CHECK(fixture.dispatcher.definition(std::string(names::kWebRun)));
}

TEST_CASE("`wait` is the script harness only while no real tool has the name", "[tool-dispatcher]") {
    const std::string wait(core::tools::names::kWait);
    core::tools::ToolManager empty;
    DispatcherFixture harness(empty);
    CHECK(harness.dispatcher.is_script_harness(std::string(core::tools::names::kExec)));
    CHECK(harness.dispatcher.is_script_harness(wait));

    Registry registry(wait, {});
    DispatcherFixture real(registry.tools);
    CHECK_FALSE(real.dispatcher.is_script_harness(wait));
    CHECK_FALSE(real.dispatcher.dispatch(call(wait, "{}"), scope()).completed_script);
}

#ifdef FILO_ENABLE_JAVASCRIPT
TEST_CASE("Script images and completion stay with the call that produced them", "[tool-dispatcher]") {
    core::tools::ToolManager registry;
    DispatcherFixture fixture(registry);
    auto step = scope();
    step.request = std::make_shared<core::llm::ChatRequest>();
    const auto first = fixture.dispatcher.dispatch(call("exec", core::tools::arguments_for_source(
        R"(image("data:image/png;base64,iVBORw0KGgo=");)")), step);
    const auto second = fixture.dispatcher.dispatch(call("exec", core::tools::arguments_for_source(
        R"(text("Script completed"); throw Error("failed");)")), step);
    CHECK(first.completed_script);
    REQUIRE(first.images.size() == 1);
    CHECK(first.images.front().mime_type == "image/png");
    CHECK_FALSE(second.completed_script);
    CHECK(second.images.empty());
}
#endif

TEST_CASE("A sleep ends when the conversation needs the model", "[tool-dispatcher]") {
    core::tools::ToolManager registry;
    DispatcherFixture fixture(registry);
    fixture.conversation.interrupted = true;
    const auto started = std::chrono::steady_clock::now();
    const auto result = fixture.dispatcher.dispatch(
        call(std::string(core::tools::names::kSleep), R"({"duration_ms":60000})"), scope());
    CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds(5));
    CHECK_FALSE(core::tools::is_tool_error(result.output));
}

TEST_CASE("A message to the user is shown in the transcript", "[tool-dispatcher]") {
    core::tools::ToolManager registry;
    DispatcherFixture fixture(registry);
    std::string shown;
    const auto result = fixture.dispatcher.dispatch(
        call(std::string(core::tools::names::kSendMessageToUserAsync), R"({"message":"Halfway there."})"),
        ToolCallScope{.session_context = context(), .show_user = [&](const std::string& text) { shown += text; }});
    CHECK(shown == "\n\nHalfway there.\n\n");
    CHECK_FALSE(core::tools::is_tool_error(result.output));
}

TEST_CASE("Conversation tools route to what serves them", "[tool-dispatcher]") {
    core::tools::ToolManager registry;
    DispatcherFixture fixture(registry);
    namespace names = core::tools::names;

    CHECK(fixture.dispatcher.dispatch(call(std::string(names::kReview), R"({"target":"staged"})"), scope()).output
          == R"({"status":"reviewed"})");
    CHECK(fixture.conversation.reviewed == R"({"target":"staged"})");

    // Without a plan handoff, the handoff tools say why they cannot run.
    CHECK(core::tools::is_tool_error(
        fixture.dispatcher.dispatch(call(std::string(names::kExitPlanMode), "{}"), scope()).output));
    CHECK(core::tools::is_tool_error(
        fixture.dispatcher.dispatch(call(std::string(names::kWebRun), "{}"), scope()).output));
}

namespace {

/// A framing that offers `sleep`, and web.run in web_search's place.
class HarnessFraming final : public core::context::PromptFraming {
public:
    std::string runtime(std::string_view, const core::tools::ToolSelection&) const override { return {}; }
    std::string workspace(const core::context::SessionContext&) const override { return {}; }
    std::string steering(const core::context::SteeringLoadResult&, std::string_view) const override {
        return {};
    }
    std::string skills(const std::vector<std::filesystem::path>&) const override { return {}; }
    std::vector<std::string> harness_tools() const override {
        return {std::string(core::tools::names::kSleep)};
    }
    std::optional<StandaloneWebSearch> standalone_web_search() const override {
        return StandaloneWebSearch{};
    }
    bool same_as(const PromptFraming&) const noexcept override { return false; }
};

struct OfferFixture : DispatcherFixture {
    core::llm::advisor::ConversationAdvisor advisor;
    ToolOffer offer{registry, orchestrator, dispatcher, advisor};
    std::vector<std::string> refused;

    using DispatcherFixture::DispatcherFixture;

    ToolOfferScope scope() {
        return {.session = context(),
                .context_window_tokens = 200'000,
                .allows = [this](std::string_view name) {
                    return !std::ranges::contains(refused, name);
                }};
    }
    std::vector<std::string> names(const ToolOfferScope& scope) const {
        core::llm::ChatRequest request;
        request.model = "model";
        offer.declare(request, scope);
        std::vector<std::string> declared;
        for (const auto& tool : request.tools) declared.push_back(tool.function.name);
        return declared;
    }
};

} // namespace

TEST_CASE("A request offers the registry and the conversation's own tools", "[tool-offer]") {
    namespace names = core::tools::names;
    Registry registry("lookup", {.read_only_hint = true});
    OfferFixture fixture(registry.tools);
    const std::vector<std::string> standard{
        "lookup", std::string(SubagentOrchestrator::kTaskToolName), std::string(names::kWriteTodos),
        std::string(names::kReadToolResult), std::string(names::kReview)};
    CHECK(fixture.names(fixture.scope()) == standard);

    fixture.refused = {"lookup", std::string(names::kReview)};
    CHECK(fixture.names(fixture.scope())
          == std::vector<std::string>(standard.begin() + 1, standard.end() - 1));
}

TEST_CASE("The plan handoff is offered whole, and never in a read-only mode", "[tool-offer]") {
    namespace names = core::tools::names;
    Registry registry("lookup", {.read_only_hint = true});
    OfferFixture fixture(registry.tools);
    auto scope = fixture.scope();
    CHECK_FALSE(std::ranges::contains(fixture.names(scope), names::kExitPlanMode));
    scope.plan_handoff = true;
    CHECK(std::ranges::contains(fixture.names(scope), names::kExitPlanMode));
    CHECK(std::ranges::contains(fixture.names(scope), names::kEnterPlanMode));

    fixture.refused = {std::string(names::kEnterPlanMode)};
    CHECK_FALSE(std::ranges::contains(fixture.names(scope), names::kExitPlanMode));
    fixture.refused.clear();
    scope.read_only = true;
    CHECK_FALSE(std::ranges::contains(fixture.names(scope), names::kExitPlanMode));
}

TEST_CASE("A read-only mode offers no tool that writes", "[tool-offer]") {
    Registry registry("write_file", {.destructive_hint = true});
    OfferFixture fixture(registry.tools);
    auto scope = fixture.scope();
    CHECK(std::ranges::contains(fixture.names(scope), std::string_view("write_file")));
    scope.read_only = true;
    CHECK_FALSE(std::ranges::contains(fixture.names(scope), std::string_view("write_file")));
}

TEST_CASE("Memory leaves the offer for the rest of a turn it failed in", "[tool-offer]") {
    Registry registry(std::string(core::tools::names::kMemory), {});
    OfferFixture fixture(registry.tools);
    auto scope = fixture.scope();
    CHECK(std::ranges::contains(fixture.names(scope), core::tools::names::kMemory));
    scope.without_memory = true;
    CHECK_FALSE(std::ranges::contains(fixture.names(scope), core::tools::names::kMemory));
}

TEST_CASE("The framing adds the tools its model was trained to call", "[tool-offer]") {
    namespace names = core::tools::names;
    Registry registry(std::string(names::kWebSearch), {.read_only_hint = true});
    OfferFixture fixture(registry.tools);
    auto scope = fixture.scope();
    CHECK(std::ranges::contains(fixture.names(scope), names::kWebSearch));
    scope.framing = std::make_shared<HarnessFraming>();
    const auto offered = fixture.names(scope);
    CHECK(std::ranges::contains(offered, names::kSleep));
    CHECK(std::ranges::contains(offered, names::kWebRun));
    CHECK_FALSE(std::ranges::contains(offered, names::kWebSearch));
}
