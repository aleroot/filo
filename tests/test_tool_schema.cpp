#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/tools/AskUserQuestionTool.hpp"
#include "core/tools/ReplaceTool.hpp"
#include "core/tools/SearchReplaceTool.hpp"
#include "core/tools/ToolSchema.hpp"

#include <simdjson.h>
#include <format>

using Catch::Matchers::ContainsSubstring;

namespace {

core::tools::ToolDefinition complex_tool() {
    return {
        .name = "edit",
        .description = "Edit a file",
        .input_schema = R"({
            "required":["path","operation"],
            "properties":{
                "operation":{"oneOf":[
                    {"type":"object","additionalProperties":false,"required":["replace"],"properties":{"replace":{"type":"string"}}},
                    {"type":"object","additionalProperties":false,"required":["append"],"properties":{"append":{"type":"string"}}}
                ]},
                "path":{"description":"Target path","type":"string"},
                "encoding":{"enum":["utf-8","ascii"],"type":"string"}
            },
            "additionalProperties":false,
            "type":"object"
        })",
    };
}

} // namespace

TEST_CASE("canonical tool schema preserves full JSON Schema constraints",
          "[tools][schema]") {
    const std::string schema =
        core::tools::schema::canonical_input_schema(complex_tool());

    CHECK_THAT(schema, ContainsSubstring(R"("additionalProperties":false)"));
    CHECK_THAT(schema, ContainsSubstring(R"("enum":["utf-8","ascii"])"));
    CHECK_THAT(schema, ContainsSubstring(R"("oneOf":[)"));
    CHECK(schema == core::tools::schema::canonical_input_schema(complex_tool()));
    CHECK(schema.find("additionalProperties") < schema.find("properties"));
}

TEST_CASE("canonical tool schema derives arrays and rejects unknown properties",
          "[tools][schema]") {
    const core::tools::ToolDefinition definition{
        .name = "batch",
        .parameters = {
            {
                .name = "paths",
                .type = "array",
                .description = "Files to inspect",
                .required = true,
                .items_schema = R"({"type":"string"})",
            },
            {
                .name = "limit",
                .type = "integer",
                .description = "Optional limit",
            },
        },
    };

    const std::string schema = core::tools::schema::canonical_input_schema(definition);
    CHECK_THAT(schema, ContainsSubstring(R"("items":{"type":"string"})"));
    CHECK_THAT(schema, ContainsSubstring(R"("required":["paths"])"));
    CHECK_THAT(schema, ContainsSubstring(R"("additionalProperties":false)"));
}

TEST_CASE("tool arguments are normalized before validation", "[tools][schema]") {
    auto definition = complex_tool();

    const auto normalized = core::tools::schema::normalize_arguments(
        definition,
        R"({"operation":{"append":"hello"},"encoding":null,"path":"a.cpp"})");

    REQUIRE(normalized.has_value());
    CHECK(*normalized == R"({"operation":{"append":"hello"},"path":"a.cpp"})");
}

TEST_CASE("optional nullable nulls are preserved during normalization",
          "[tools][schema]") {
    const core::tools::ToolDefinition definition{
        .name = "annotate",
        .input_schema =
            R"({"type":"object","properties":{"note":{"type":["string","null"]},"label":{"type":"string"}},"additionalProperties":false})",
    };

    const auto kept = core::tools::schema::normalize_arguments(
        definition, R"({"note":null,"label":"keep"})");
    REQUIRE(kept.has_value());
    CHECK(*kept == R"({"label":"keep","note":null})");

    const auto dropped = core::tools::schema::normalize_arguments(
        definition, R"({"label":null,"note":"text"})");
    REQUIRE(dropped.has_value());
    CHECK(*dropped == R"({"note":"text"})");
}

TEST_CASE("tool argument validation catches structural model mistakes",
          "[tools][schema]") {
    const auto definition = complex_tool();

    const auto missing = core::tools::schema::normalize_arguments(
        definition, R"({"operation":{"append":"hello"}})");
    REQUIRE_FALSE(missing.has_value());
    CHECK_THAT(missing.error(), ContainsSubstring("missing required property 'path'"));

    const auto wrong_union = core::tools::schema::normalize_arguments(
        definition, R"({"path":"a.cpp","operation":{"delete":true}})");
    REQUIRE_FALSE(wrong_union.has_value());
    CHECK_THAT(wrong_union.error(), ContainsSubstring("does not satisfy oneOf"));
    // Both branches accept an object, so neither is "the" intended branch:
    // surfacing one branch's nested error would be arbitrary.
    const auto wrong_union_issue = core::tools::schema::validate_arguments(
        definition, R"({"path":"a.cpp","operation":{"delete":true}})");
    REQUIRE_FALSE(wrong_union_issue.has_value());
    CHECK(wrong_union_issue.error().code
          == core::tools::schema::ArgumentIssueCode::CombinatorMismatch);

    const auto unknown = core::tools::schema::normalize_arguments(
        definition,
        R"({"path":"a.cpp","operation":{"append":"hello"},"surprise":1})");
    REQUIRE_FALSE(unknown.has_value());
    CHECK_THAT(unknown.error(), ContainsSubstring("Unknown argument 'surprise'"));
}

TEST_CASE("union errors surface the nested failure only for a type-selected branch",
          "[tools][schema]") {
    using core::tools::schema::ArgumentIssueCode;
    const core::tools::ToolDefinition definition{
        .name = "pick",
        .input_schema = R"({"type":"object","properties":{
            "value":{"oneOf":[
                {"type":"number","enum":[1.5,2.5]},
                {"type":"string","minLength":1}
            ]}
        },"additionalProperties":false})",
    };

    // Exactly one branch accepts a string: its constraint error is actionable.
    const auto empty_string =
        core::tools::schema::validate_arguments(definition, R"({"value":""})");
    REQUIRE_FALSE(empty_string.has_value());
    CHECK(empty_string.error().code == ArgumentIssueCode::ConstraintViolation);

    // An integer selects the "number" branch, as JSON Schema integers are numbers.
    const auto integer =
        core::tools::schema::validate_arguments(definition, R"({"value":3})");
    REQUIRE_FALSE(integer.has_value());
    CHECK(integer.error().code == ArgumentIssueCode::EnumMismatch);

    // No branch accepts a boolean, so only the union verdict applies.
    const auto boolean =
        core::tools::schema::validate_arguments(definition, R"({"value":true})");
    REQUIRE_FALSE(boolean.has_value());
    CHECK(boolean.error().code == ArgumentIssueCode::CombinatorMismatch);

    CHECK(core::tools::schema::validate_arguments(definition, R"({"value":2.5})")
              .has_value());
}

TEST_CASE("AskUserQuestion declares an items schema for its questions array",
          "[tools][schema][ask-user-question]") {
    // Gemini and Cloud Code Assist reject an `array` parameter that carries no
    // `items` — `INVALID_ARGUMENT: …properties[questions].items: missing
    // field` — which failed every request offering this tool.
    core::tools::AskUserQuestionTool tool;
    // The dialog opens in Filo, so an MCP client must not see the tool even
    // when the daemon shares the TUI's registry.
    CHECK_FALSE(core::tools::tool_allows_transport(
        tool.get_definition(), core::context::SessionTransport::mcp_http));
    const std::string schema =
        core::tools::schema::canonical_input_schema(tool.get_definition());

    simdjson::dom::parser parser;
    simdjson::padded_string padded(schema);
    simdjson::dom::element doc;
    REQUIRE(parser.parse(padded).get(doc) == simdjson::SUCCESS);

    std::string_view type;
    REQUIRE(doc["properties"]["questions"]["type"].get(type) == simdjson::SUCCESS);
    CHECK(type == "array");

    const auto items = doc["properties"]["questions"]["items"];
    REQUIRE(items["type"].get(type) == simdjson::SUCCESS);
    CHECK(type == "object");

    // The item schema names every field execute() reads.
    for (const char* field : {"question", "header", "body", "multi_select", "options"}) {
        CHECK(items["properties"][field].error() == simdjson::SUCCESS);
    }
    REQUIRE(items["properties"]["options"]["items"]["type"].get(type) == simdjson::SUCCESS);
    CHECK(type == "object");
    CHECK(items["properties"]["options"]["items"]["properties"]["label"].error()
          == simdjson::SUCCESS);

    // A call the schema accepts, and one it rejects.
    CHECK(core::tools::schema::validate_arguments(
              tool.get_definition(),
              R"({"questions":[{"question":"How?","options":[{"label":"A"},{"label":"B"}]}]})")
              .has_value());
    CHECK_FALSE(core::tools::schema::validate_arguments(
                    tool.get_definition(), R"({"questions":[{"header":"x"}]})")
                    .has_value());
}

TEST_CASE("Tool schemas keep their properties in declared order", "[tools][schema]") {
    // Models write arguments in schema order: the text to find must come
    // before its replacement, and the file before the edits.
    const auto order = [](const std::string& schema, std::string_view first, std::string_view second) {
        const auto a = schema.find(std::format("\"{}\":{{", first));
        const auto b = schema.find(std::format("\"{}\":{{", second));
        return a != std::string::npos && b != std::string::npos && a < b;
    };
    const auto search_replace =
        core::tools::schema::canonical_input_schema(core::tools::SearchReplaceTool{}.get_definition());
    CHECK(order(search_replace, "file_path", "edits"));
    CHECK(order(search_replace, "old_string", "new_string"));
    const auto replace =
        core::tools::schema::canonical_input_schema(core::tools::ReplaceTool{}.get_definition());
    CHECK(order(replace, "file_path", "old_string"));
    CHECK(order(replace, "old_string", "new_string"));
    // Keywords stay sorted, so the text is still stable for prompt caching.
    CHECK(search_replace.starts_with(R"({"additionalProperties":false,"properties":)"));
}
