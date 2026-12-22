#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/tools/SelectTools.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/tools/ToolNames.hpp"

#include <algorithm>
#include <format>

using namespace core::tools;
using core::llm::Message;
using LlmTool = core::llm::Tool;
using Catch::Matchers::ContainsSubstring;

namespace {

LlmTool make_tool(std::string name, ToolLoading loading = ToolLoading::loaded,
                  std::string description = "does things") {
    LlmTool tool;
    tool.function.name = std::move(name);
    tool.function.description = std::move(description);
    tool.function.loading = loading;
    return tool;
}

bool offers(const std::vector<LlmTool>& tools, std::string_view name) {
    return std::ranges::any_of(tools, [&](const LlmTool& tool) { return tool.function.name == name; });
}

Message select_call(std::string arguments, std::string id = "call_1") {
    Message message{.role = "assistant"};
    message.tool_calls.push_back({.id = std::move(id), .function = {.name = std::string(names::kSelectTools),
                                                                    .arguments = std::move(arguments)}});
    return message;
}

core::llm::ChatRequest request_with(std::vector<LlmTool> tools, std::vector<Message> conversation = {
                                        Message{.role = "user", .content = "hi"}}) {
    return core::llm::ChatRequest{.messages = std::move(conversation), .tools = std::move(tools)};
}

/// A tool whose declaration takes about @p tokens.
LlmTool sized_tool(std::string name, std::size_t tokens) {
    return make_tool(std::move(name), ToolLoading::automatic, std::string(tokens * 4, 'x'));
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

TEST_CASE("offer_deferred_tools withholds on-demand tools until the conversation selects them",
          "[select-tools]") {
    auto request = request_with({make_tool("read"),
                                 make_tool("linear_search", ToolLoading::on_demand, "[MCP:linear] Search issues"),
                                 make_tool("linear_create", ToolLoading::on_demand)});

    SECTION("unselected tools are withheld and listed") {
        offer_deferred_tools(request, true, 200'000);
        CHECK(offers(request.tools, "read"));
        CHECK_FALSE(offers(request.tools, "linear_search"));
        CHECK(offers(request.withheld_tools, "linear_search"));
        CHECK(offers(request.withheld_tools, "linear_create"));
        REQUIRE(offers(request.tools, names::kSelectTools));
        const auto& description = request.tools.back().function.description;
        CHECK_THAT(description, ContainsSubstring("- linear_search: [MCP:linear] Search issues"));
        CHECK_THAT(description, ContainsSubstring("- linear_create"));
    }
    SECTION("a selected tool is declared from the next step and stays listed") {
        request.messages.push_back(select_call(R"({"names":["linear_search"]})"));
        offer_deferred_tools(request, true, 200'000);
        CHECK(offers(request.tools, "linear_search"));
        CHECK_FALSE(offers(request.tools, "linear_create"));
        // The listing does not change, so neither does the tool list's prefix.
        CHECK_THAT(request.tools.back().function.description, ContainsSubstring("- linear_search"));
    }
    SECTION("a tool a query loaded is declared too") {
        request.messages.push_back(select_call(R"({"query":"create"})", "call_q"));
        request.messages.push_back(Message{.role = "tool",
                                           .content = R"({"result":"…","loaded":["linear_create"]})",
                                           .tool_call_id = "call_q"});
        offer_deferred_tools(request, true, 200'000);
        CHECK(offers(request.tools, "linear_create"));
        CHECK_FALSE(offers(request.tools, "linear_search"));
    }
    SECTION("a turn that cannot select is offered every tool") {
        offer_deferred_tools(request, false, 200'000);
        CHECK(offers(request.tools, "linear_search"));
        CHECK(offers(request.tools, "linear_create"));
        CHECK_FALSE(offers(request.tools, names::kSelectTools));
        CHECK(request.withheld_tools.empty());
    }
    SECTION("no withholdable tool means no select_tools") {
        auto plain = request_with({make_tool("read")});
        offer_deferred_tools(plain, true, 200'000);
        CHECK(plain.tools.size() == 1);
    }
}

TEST_CASE("Automatic tools are withheld only while they exceed their share of the window",
          "[select-tools]") {
    CHECK(automatic_tool_budget(200'000) == 20'000);
    CHECK(automatic_tool_budget(0) > 0);

    SECTION("within budget they are declared") {
        auto request = request_with({make_tool("read"), sized_tool("a", 5'000), sized_tool("b", 5'000)});
        offer_deferred_tools(request, true, 200'000);
        CHECK(offers(request.tools, "a"));
        CHECK(offers(request.tools, "b"));
        CHECK_FALSE(offers(request.tools, names::kSelectTools));
    }
    SECTION("over budget they are withheld, loaded ones stay declared") {
        auto request = request_with({make_tool("read"), sized_tool("a", 15'000), sized_tool("b", 15'000)});
        request.messages.push_back(select_call(R"({"names":["b"]})"));
        offer_deferred_tools(request, true, 200'000);
        CHECK(offers(request.tools, "read"));
        CHECK_FALSE(offers(request.tools, "a"));
        CHECK(offers(request.tools, "b"));
        CHECK(offers(request.withheld_tools, "a"));
        CHECK(offers(request.tools, names::kSelectTools));
    }
    SECTION("a larger window does not raise the budget past its cap") {
        CHECK(automatic_tool_budget(1'000'000) == automatic_tool_budget(200'000));
        auto request = request_with({sized_tool("a", 15'000), sized_tool("b", 15'000)});
        offer_deferred_tools(request, true, 1'000'000);
        CHECK(request.withheld_tools.size() == 2);
    }
}

TEST_CASE("select_tools loads by name and by query", "[select-tools]") {
    const std::vector<LlmTool> offered{make_tool("read")};
    const std::vector<LlmTool> withheld{
        make_tool("linear_search", ToolLoading::on_demand, "Search Linear issues by text"),
        make_tool("linear_create", ToolLoading::on_demand, "Create a Linear issue"),
        make_tool("drive_upload", ToolLoading::on_demand, "Upload a file to Google Drive")};

    const auto report = execute_select_tools(R"({"names":["linear_search","read","nope"]})", offered, withheld);
    CHECK_THAT(report, ContainsSubstring(R"("result")"));
    CHECK_THAT(report, ContainsSubstring("- linear_search: Search Linear issues by text"));
    CHECK_THAT(report, ContainsSubstring(R"("loaded":["linear_search"])"));
    CHECK_THAT(report, ContainsSubstring("Already available, call directly: read."));
    CHECK_THAT(report, ContainsSubstring("Unknown: nope."));

    const auto found = execute_select_tools(R"({"query":"upload files to drive"})", offered, withheld);
    CHECK_THAT(found, ContainsSubstring(R"("loaded":["drive_upload"])"));

    const auto limited = execute_select_tools(R"({"query":"linear issue","limit":1})", offered, withheld);
    CHECK((limited.ends_with(R"("loaded":["linear_search"]})")
           || limited.ends_with(R"("loaded":["linear_create"]})")));

    CHECK_THAT(execute_select_tools(R"({"query":"weather"})", offered, withheld),
               ContainsSubstring("No loadable tool matches"));
    CHECK_THAT(execute_select_tools(R"({"names":["nope"]})", offered, withheld), ContainsSubstring(R"("error")"));
    CHECK_THAT(execute_select_tools(R"({})", offered, withheld), ContainsSubstring(R"("error")"));
}

TEST_CASE("select_tools summaries stop at a word within their budget", "[select-tools]") {
    const std::string long_description = std::string(158, 'a') + " tail words that go on and on";
    const auto definition = select_tools_definition(
        std::vector<LlmTool>{make_tool("t", ToolLoading::on_demand, long_description)});
    CHECK_THAT(definition.description, ContainsSubstring("- t: " + std::string(158, 'a') + "…"));
    CHECK(definition.agent_only);
}

TEST_CASE("select_tools names at most 40 tools and points to query for the rest", "[select-tools]") {
    std::vector<LlmTool> many;
    for (int i = 0; i < 45; ++i) many.push_back(make_tool(std::format("t{}", i), ToolLoading::on_demand));
    const auto definition = select_tools_definition(many);
    CHECK_THAT(definition.description, ContainsSubstring("- t39"));
    CHECK_THAT(definition.description, !ContainsSubstring("- t40"));
    CHECK_THAT(definition.description, ContainsSubstring("and 5 more"));
}

TEST_CASE("ToolManager reports how a tool was registered", "[select-tools][tool-manager]") {
    ToolManager manager;
    manager.register_tool(std::make_shared<StubTool>("plain"));
    manager.register_tool(std::make_shared<StubTool>("lazy"), ToolRegistration{.loading = ToolLoading::on_demand});

    const auto tools = manager.get_all_tools();
    const auto loading = [&](std::string_view name) {
        return std::ranges::find(tools, name, [](const LlmTool& tool) { return tool.function.name; })->function.loading;
    };
    CHECK(loading("plain") == ToolLoading::loaded);
    CHECK(loading("lazy") == ToolLoading::on_demand);
    CHECK(manager.get_tool_definition("lazy")->loading == ToolLoading::on_demand);
    manager.set_loading({"lazy"}, ToolLoading::automatic);
    CHECK(manager.get_tool_definition("lazy")->loading == ToolLoading::automatic);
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
