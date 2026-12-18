#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/llm/Models.hpp"
#include "core/llm/ToolDeclarations.hpp"
#include "core/llm/ModelCatalogDiscovery.hpp"
#include "core/llm/ModelCatalogProvider.hpp"
#include "core/llm/protocols/KimiProtocol.hpp"
#include "core/llm/protocols/OpenAIProtocol.hpp"
#include "core/llm/HttpLLMProvider.hpp"
#include "core/auth/ApiKeyCredentialSource.hpp"

#include <simdjson.h>

using namespace core::llm;
using Catch::Matchers::ContainsSubstring;

namespace {

Tool make_tool(std::string name, std::string description = "does things",
               std::string property = "path") {
    Tool tool;
    tool.function.name = std::move(name);
    tool.function.description = std::move(description);
    tool.function.parameters.push_back({.name = std::move(property), .type = "string", .required = true});
    return tool;
}

std::vector<std::string> names_of(const std::vector<Tool>& tools) {
    std::vector<std::string> names;
    for (const auto& tool : tools) names.push_back(tool.function.name);
    return names;
}

Message user_message(std::string text) { return Message{.role = "user", .content = std::move(text)}; }

/// The JSON array of `messages` in @p payload, parsed.
std::string messages_json(const std::string& payload) {
    const auto start = payload.find(R"("messages":)");
    REQUIRE(start != std::string::npos);
    return payload.substr(start);
}

} // namespace

TEST_CASE("record_tool_declarations starts a baseline, then records only changes",
          "[tool-declarations]") {
    std::vector<Message> history{user_message("one")};
    const std::vector<Tool> initial{make_tool("read"), make_tool("write")};

    REQUIRE(record_tool_declarations(history, initial));
    CHECK(history[0].tool_declarations.baseline);
    CHECK(names_of(history[0].tool_declarations.declared) == std::vector<std::string>{"read", "write"});

    SECTION("an unchanged tool set records nothing") {
        history.push_back(user_message("two"));
        CHECK_FALSE(record_tool_declarations(history, initial));
        CHECK(history[1].tool_declarations.empty());
    }
    SECTION("an added tool is declared on the latest message") {
        history.push_back(user_message("two"));
        auto current = initial;
        current.push_back(make_tool("mcp_search"));
        REQUIRE(record_tool_declarations(history, current));
        CHECK(history[1].tool_declarations.removed.empty());
        CHECK(names_of(history[1].tool_declarations.declared) == std::vector<std::string>{"mcp_search"});
        CHECK(names_of(*declared_tools(history)) == std::vector<std::string>{"read", "write", "mcp_search"});
    }
    SECTION("a removed tool is unloaded") {
        history.push_back(user_message("two"));
        REQUIRE(record_tool_declarations(history, {make_tool("read")}));
        CHECK(history[1].tool_declarations.removed == std::vector<std::string>{"write"});
        CHECK(history[1].tool_declarations.declared.empty());
    }
    SECTION("a redefined tool is unloaded and declared again") {
        history.push_back(user_message("two"));
        REQUIRE(record_tool_declarations(history, {make_tool("read", "reads files"), make_tool("write")}));
        CHECK(history[1].tool_declarations.removed == std::vector<std::string>{"read"});
        CHECK(names_of(history[1].tool_declarations.declared) == std::vector<std::string>{"read"});
    }
    SECTION("a change reverted before the next message leaves no record") {
        history.push_back(user_message("two"));
        REQUIRE(record_tool_declarations(history, {make_tool("read")}));
        REQUIRE(record_tool_declarations(history, initial));
        CHECK(history[1].tool_declarations.empty());
    }
    SECTION("two copies of a history get the same record") {
        history.push_back(user_message("two"));
        auto copy = history;
        copy.push_back(user_message("request-local note"));
        const std::vector<Tool> current{make_tool("read"), make_tool("grep")};
        record_tool_declarations(history, current);
        record_tool_declarations(std::span(copy).first(history.size()), current);
        CHECK(names_of(copy[1].tool_declarations.declared) == names_of(history[1].tool_declarations.declared));
        CHECK(copy[1].tool_declarations.removed == history[1].tool_declarations.removed);
        CHECK(copy[2].tool_declarations.empty());
    }
}

TEST_CASE("record_tool_declarations restarts from a record an endpoint would refuse",
          "[tool-declarations]") {
    std::vector<Message> history{user_message("one"), user_message("two"), user_message("three")};
    // A change with no baseline before it, as left by a compaction that
    // dropped the message carrying the baseline.
    history[1].tool_declarations.removed = {"write"};
    CHECK_FALSE(declared_tools(history).has_value());

    REQUIRE(record_tool_declarations(history, {make_tool("read")}));
    CHECK(history[1].tool_declarations.empty());
    CHECK(history[2].tool_declarations.baseline);

    // Unloading a tool the record never declared is refused live (HTTP 400).
    history.push_back(user_message("four"));
    history[3].tool_declarations.removed = {"never_declared"};
    CHECK_FALSE(declared_tools(history).has_value());
}

TEST_CASE("apply_tool_declarations replays a matching record and drops any other",
          "[tool-declarations]") {
    ChatRequest request;
    request.messages = {user_message("one"), user_message("two")};
    const std::vector<Tool> initial{make_tool("read"), make_tool("write")};
    record_tool_declarations(std::span(request.messages).first(1), initial);
    const std::vector<Tool> current{make_tool("read"), make_tool("write"), make_tool("mcp_search")};
    record_tool_declarations(request.messages, current);

    SECTION("an endpoint that declares tools in messages gets the baseline") {
        request.tools = current;
        CHECK(apply_tool_declarations(request, true));
        CHECK(request.tool_declarations_replayed);
        CHECK(names_of(request.tools) == std::vector<std::string>{"read", "write"});
        CHECK_FALSE(request.messages[1].tool_declarations.empty());
    }
    SECTION("any other endpoint gets the current tools and no record") {
        request.tools = current;
        CHECK_FALSE(apply_tool_declarations(request, false));
        CHECK_FALSE(request.tool_declarations_replayed);
        CHECK(names_of(request.tools) == names_of(current));
        CHECK(request.messages[0].tool_declarations.empty());
        CHECK(request.messages[1].tool_declarations.empty());
    }
    SECTION("tools the record does not reproduce are sent as they are") {
        request.tools = {make_tool("read")};
        CHECK_FALSE(apply_tool_declarations(request, true));
        CHECK(names_of(request.tools) == std::vector<std::string>{"read"});
        CHECK(request.messages[1].tool_declarations.empty());
    }
    SECTION("a request that offers no tools drops the record") {
        request.tools.clear();
        CHECK_FALSE(apply_tool_declarations(request, true));
        CHECK(request.tools.empty());
        CHECK(request.messages[0].tool_declarations.empty());
    }
}

TEST_CASE("Serializer replays recorded declarations as Kimi system messages",
          "[tool-declarations][serializer]") {
    ChatRequest request;
    request.model = "k3.1-pro";
    request.messages = {user_message("one"), user_message("two")};
    record_tool_declarations(std::span(request.messages).first(1), {make_tool("read"), make_tool("write")});
    const std::vector<Tool> current{make_tool("read", "reads files"), make_tool("mcp_search")};
    record_tool_declarations(request.messages, current);
    request.tools = current;
    REQUIRE(apply_tool_declarations(request, true));

    const auto messages = messages_json(Serializer::serialize(request));
    const auto unload = messages.find(R"({"role":"system","unload_tools":["read","write"]})");
    const auto declare = messages.find(R"({"role":"system","tools":[{"type":"function","function":{"name":"read")");
    REQUIRE(unload != std::string::npos);
    REQUIRE(declare != std::string::npos);
    // Unloads come first, in a message of their own, after the anchor.
    CHECK(messages.find(R"("content":"two")") < unload);
    CHECK(unload < declare);
    CHECK_THAT(messages, ContainsSubstring(R"("name":"mcp_search")"));
    // The baseline is the top-level tools, never a message.
    CHECK(messages.find(R"("name":"write","description")") == std::string::npos);

    SECTION("a request whose record was not applied sends no declaration") {
        request.tool_declarations_replayed = false;
        CHECK_THAT(Serializer::serialize(request), !ContainsSubstring("unload_tools"));
    }
}

TEST_CASE("Kimi keeps its cache across tool changes only where the catalog allows it",
          "[tool-declarations][kimi]") {
    // The wire can declare tool changes; other wires never claim it.
    CHECK(protocols::KimiProtocol{}.prompt_cache_profile("k3.1-pro").tool_changes_in_conversation);
    CHECK_FALSE(protocols::OpenAIProtocol{}.prompt_cache_profile("gpt-6.2-sol").tool_changes_in_conversation);

    const auto provider_for = [](std::string name) {
        return HttpLLMProvider("https://api.kimi.ai/coding/v1",
                               core::auth::ApiKeyCredentialSource::as_bearer("test"), "k3.1-pro",
                               std::make_unique<protocols::KimiProtocol>(),
                               core::config::ApiType::Kimi, std::move(name));
    };
    const auto publish = [](std::string_view provider, bool dynamic_tools) {
        ModelInfo model;
        model.canonical_id = "k3.1-pro";
        model.provider = std::string(provider);
        model.declares_tools_in_messages = dynamic_tools;
        ModelCatalogDiscoveryResult discovery;
        discovery.attempted = true;
        discovery.fetched = 1;
        ModelCatalogAvailability::instance().record_result(provider, discovery, {std::move(model)});
    };

    // Before the catalog answers, a conversation may start its record.
    CHECK(provider_for("kimi-decl-unknown").prompt_cache_profile("k3.1-pro").tool_changes_in_conversation);
    publish("kimi-decl-yes", true);
    CHECK(provider_for("kimi-decl-yes").prompt_cache_profile("k3.1-pro").tool_changes_in_conversation);
    publish("kimi-decl-no", false);
    CHECK_FALSE(provider_for("kimi-decl-no").prompt_cache_profile("k3.1-pro").tool_changes_in_conversation);
}

TEST_CASE("KimiModelCatalogProvider reads supports_dynamic_tools",
          "[tool-declarations][kimi][model-catalog]") {
    KimiModelCatalogProvider provider;
    const auto result = provider.parse_models_response(R"JSON({"data":[
        {"id":"kimi-for-coding","context_length":1048576,"supports_dynamic_tools":true},
        {"id":"k3","context_length":262144}
    ]})JSON");
    REQUIRE(result.ok());
    REQUIRE(result.models.size() == 2);
    CHECK(result.models[0].declares_tools_in_messages);
    CHECK_FALSE(result.models[1].declares_tools_in_messages);
}

TEST_CASE("Tool declarations survive session persistence byte for byte",
          "[tool-declarations][session]") {
    ToolDeclarationChange change;
    change.removed = {"old"};
    change.declared = {make_tool("read", "reads \"files\"")};
    change.declared[0].function.parameters.push_back(
        {.name = "mode", .type = "string", .schema = R"({"enum":["fast","safe"]})"});

    std::string json;
    append_tool_declarations_json(json, change);
    simdjson::dom::parser parser;
    simdjson::padded_string padded(json);
    simdjson::dom::object object;
    REQUIRE(parser.parse(padded).get(object) == simdjson::SUCCESS);
    const auto restored = parse_tool_declarations_json(object);

    CHECK_FALSE(restored.baseline);
    CHECK(restored.removed == change.removed);
    REQUIRE(restored.declared.size() == 1);
    CHECK(same_tool_declaration(restored.declared[0], change.declared[0]));
    // The replayed declaration is the bytes the live session sent, so a
    // resumed conversation keeps its prompt-cache prefix.
    CHECK(Serializer::serialize_tool(restored.declared[0], {})
          == Serializer::serialize_tool(change.declared[0], {}));
}

TEST_CASE("A recorded declaration keeps an output type and a verbatim schema",
          "[tool-declarations][session]") {
    // An exec declaration types results from output schemas, and the ChatGPT
    // backend accepts web.run only with its schema as written.
    ToolDeclarationChange change;
    change.declared = {make_tool("web_run", "Search.")};
    auto& tool = change.declared[0].function;
    tool.input_schema = R"({"type":"object","properties":{"q":{"type":"string"}}})";
    tool.verbatim_input_schema = true;
    tool.output_schema = R"({"type":"object"})";

    std::string json;
    append_tool_declarations_json(json, change);
    simdjson::dom::parser parser;
    simdjson::padded_string padded(json);
    simdjson::dom::object object;
    REQUIRE(parser.parse(padded).get(object) == simdjson::SUCCESS);
    const auto restored = parse_tool_declarations_json(object);
    REQUIRE(restored.declared.size() == 1);
    CHECK(restored.declared[0].function.verbatim_input_schema);
    CHECK(restored.declared[0].function.input_schema == tool.input_schema);
    CHECK(restored.declared[0].function.output_schema == tool.output_schema);
    CHECK(same_tool_declaration(restored.declared[0], change.declared[0]));
}

TEST_CASE("A replayed baseline sends an unchanged tool as it is offered",
          "[tool-declarations]") {
    ChatRequest request;
    request.messages = {user_message("one")};
    Tool offered = make_tool("read");
    offered.function.annotations.read_only_hint = true;
    // A record read back from a session keeps the declaration only.
    request.messages[0].tool_declarations = {.baseline = true, .declared = {make_tool("read")}};
    request.tools = {offered};
    REQUIRE(apply_tool_declarations(request, true));
    REQUIRE(request.tools.size() == 1);
    CHECK(request.tools[0].function.annotations.read_only_hint);
}
