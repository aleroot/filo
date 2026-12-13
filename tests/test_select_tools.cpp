#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/tools/SelectTools.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/tools/ToolNames.hpp"

#include <algorithm>

using namespace core::tools;
using core::llm::Message;
using LlmTool = core::llm::Tool;
using Catch::Matchers::ContainsSubstring;

namespace {

LlmTool make_tool(std::string name, bool deferred = false, std::string description = "does things") {
    LlmTool tool;
    tool.function.name = std::move(name);
    tool.function.description = std::move(description);
    tool.function.deferred = deferred;
    return tool;
}

bool offers(const std::vector<LlmTool>& tools, std::string_view name) {
    return std::ranges::any_of(tools, [&](const LlmTool& tool) { return tool.function.name == name; });
}

Message select_call(std::string arguments) {
    Message message{.role = "assistant"};
    message.tool_calls.push_back({.id = "call_1", .function = {.name = std::string(names::kSelectTools),
                                                               .arguments = std::move(arguments)}});
    return message;
}

class StubTool final : public core::tools::Tool {
public:
    explicit StubTool(std::string name) { def_.name = std::move(name); }
    ToolDefinition get_definition() const override { return def_; }
    std::string execute(const std::string&, const core::context::SessionContext&) override { return "{}"; }

private:
    ToolDefinition def_;
};

} // namespace

TEST_CASE("offer_deferred_tools lists deferred tools until the conversation selects them",
          "[select-tools]") {
    std::vector<LlmTool> tools{make_tool("read"), make_tool("linear_search", true, "[MCP:linear] Search issues"),
                            make_tool("linear_create", true)};
    std::vector<Message> conversation{Message{.role = "user", .content = "hi"}};

    SECTION("unselected deferred tools are listed, not offered") {
        offer_deferred_tools(tools, conversation, true);
        CHECK(offers(tools, "read"));
        CHECK_FALSE(offers(tools, "linear_search"));
        REQUIRE(offers(tools, names::kSelectTools));
        const auto& description = tools.back().function.description;
        CHECK_THAT(description, ContainsSubstring("- linear_search: [MCP:linear] Search issues"));
        CHECK_THAT(description, ContainsSubstring("- linear_create"));
    }
    SECTION("a selected tool is offered from the next step and stays listed") {
        conversation.push_back(select_call(R"({"names":["linear_search"]})"));
        offer_deferred_tools(tools, conversation, true);
        CHECK(offers(tools, "linear_search"));
        CHECK_FALSE(offers(tools, "linear_create"));
        // The listing does not change, so neither does the tool list's prefix.
        CHECK_THAT(tools.back().function.description, ContainsSubstring("- linear_search"));
    }
    SECTION("a turn that cannot select is offered every deferred tool") {
        offer_deferred_tools(tools, conversation, false);
        CHECK(offers(tools, "linear_search"));
        CHECK(offers(tools, "linear_create"));
        CHECK_FALSE(offers(tools, names::kSelectTools));
    }
    SECTION("no deferred tool means no select_tools") {
        std::vector<LlmTool> plain{make_tool("read")};
        offer_deferred_tools(plain, conversation, true);
        CHECK(plain.size() == 1);
    }
}

TEST_CASE("select_tools reports loaded, available and unknown names", "[select-tools]") {
    const std::vector<LlmTool> available{make_tool("read"), make_tool("linear_search", true)};
    const auto report = execute_select_tools(R"({"names":["linear_search","read","nope"]})", available);
    CHECK_THAT(report, ContainsSubstring(R"("result")"));
    CHECK_THAT(report, ContainsSubstring("Loaded: linear_search."));
    CHECK_THAT(report, ContainsSubstring("Already available, call directly: read."));
    CHECK_THAT(report, ContainsSubstring("Unknown: nope."));

    CHECK_THAT(execute_select_tools(R"({"names":["nope"]})", available), ContainsSubstring(R"("error")"));
    CHECK_THAT(execute_select_tools(R"({})", available), ContainsSubstring(R"("error")"));
}

TEST_CASE("select_tools summaries stop at a word within their budget", "[select-tools]") {
    const std::string long_description = std::string(158, 'a') + " tail words that go on and on";
    const auto definition = select_tools_definition(std::vector<LlmTool>{make_tool("t", true, long_description)});
    CHECK_THAT(definition.description, ContainsSubstring("- t: " + std::string(158, 'a') + "…"));
    CHECK(definition.agent_only);
}

TEST_CASE("ToolManager reports how a tool was registered", "[select-tools][tool-manager]") {
    ToolManager manager;
    manager.register_tool(std::make_shared<StubTool>("plain"));
    manager.register_tool(std::make_shared<StubTool>("lazy"), ToolRegistration{.deferred = true});

    const auto tools = manager.get_all_tools();
    const auto deferred = [&](std::string_view name) {
        return std::ranges::find(tools, name, [](const LlmTool& tool) { return tool.function.name; })->function.deferred;
    };
    CHECK_FALSE(deferred("plain"));
    CHECK(deferred("lazy"));
    CHECK(manager.get_tool_definition("lazy")->deferred);
}

#include "TestSessionContext.hpp"

TEST_CASE("A disabled tool keeps its name but is offered to no one and refuses calls",
          "[select-tools][tools]") {
    ToolManager manager;
    manager.register_tool(std::make_shared<StubTool>("linear_search"));
    manager.register_tool(std::make_shared<StubTool>("linear_create"));
    const auto context = test_support::make_workspace_session_context();

    CHECK(manager.has_tool("linear_search"));
    CHECK(manager.get_all_tools().size() == 2);

    manager.set_enabled({"linear_search"}, false);
    // The name is still owned (a reconnect cannot hand it to another server),
    // but no request offers it and no definition resolves.
    CHECK(manager.has_tool("linear_search"));
    CHECK_FALSE(manager.get_tool_definition("linear_search").has_value());
    const auto offered = manager.get_all_tools();
    REQUIRE(offered.size() == 1);
    CHECK(offered[0].function.name == "linear_create");
    CHECK(manager.execute_tool("linear_search", "{}", context).find("disabled") != std::string::npos);
    CHECK(manager.execute_tool("linear_create", "{}", context) == "{}");

    manager.set_enabled({"linear_search"}, true);
    CHECK(manager.get_all_tools().size() == 2);
    CHECK(manager.execute_tool("linear_search", "{}", context) == "{}");
}
