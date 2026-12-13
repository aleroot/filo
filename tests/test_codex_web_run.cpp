#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/context/CodexPromptFraming.hpp"
#include "core/context/PromptFramingFactory.hpp"
#include "core/llm/ModelRegistry.hpp"
#include "core/tools/CodexWebRun.hpp"
#include "core/tools/ToolNames.hpp"
#include "core/tools/WebBackendAdapters.hpp"
#include "TestSessionContext.hpp"

#include <simdjson.h>

#include <string>
#include <vector>

using Catch::Matchers::ContainsSubstring;

namespace {

[[nodiscard]] simdjson::dom::element parse(simdjson::dom::parser& parser, const std::string& json) {
    simdjson::dom::element doc;
    REQUIRE(parser.parse(json).get(doc) == simdjson::SUCCESS);
    return doc;
}

} // namespace

TEST_CASE("web_run carries Codex's description and commands for the model",
          "[tools][web-run]") {
    // GPT-6.3 reads the compact description; its catalog opts it into
    // literature search (codex-rs ext/web-search description.rs).
    const auto astra = core::tools::web_run_definition("gpt-6.3-astra", true);
    CHECK(astra.name == "web_run");
    CHECK_THAT(astra.description, ContainsSubstring("## Literature search guidance"));
    CHECK_THAT(astra.description, !ContainsSubstring("## Examples"));
    CHECK_THAT(astra.input_schema, ContainsSubstring("\"literature_search_query\""));
    for (const auto* command : {"search_query", "image_query", "open", "click", "find", "screenshot",
                                "response_length"}) {
        CAPTURE(command);
        CHECK_THAT(astra.input_schema, ContainsSubstring(std::string("\"") + command + "\""));
    }

    // Without the opt-in the command and its guidance are gone.
    const auto plain = core::tools::web_run_definition("gpt-6.2-sol", false);
    CHECK_THAT(plain.description, !ContainsSubstring("Literature"));
    CHECK_THAT(plain.input_schema, !ContainsSubstring("literature_search_query"));
    simdjson::dom::parser parser;
    CHECK(parse(parser, plain.input_schema)["properties"]["search_query"].is_object());

    // The models Codex lists read the long description with examples.
    const auto sol = core::tools::web_run_definition("gpt-6-sol", true);
    CHECK_THAT(sol.description, ContainsSubstring("## Examples"));
    CHECK_THAT(sol.description, !ContainsSubstring("## Literature search guidance"));
}

TEST_CASE("web_run sends the conversation tail Codex sends", "[tools][web-run]") {
    using core::llm::Message;
    const std::vector<Message> history{
        {.role = "system", .content = "prompt"},
        {.role = "user", .content = "first question"},
        {.role = "assistant", .content = "first answer"},
        {.role = "user", .content = "second question"},
        {.role = "assistant", .content = std::string(6000, 'a')},
        {.role = "user", .content = "[note]", .synthetic = true},
        {.role = "user", .content = "third question"},
        {.role = "assistant", .content = "work in progress"},
    };
    const std::string input = core::tools::web_run_recent_input(history);
    simdjson::dom::parser parser;
    simdjson::dom::array items;
    REQUIRE(parse(parser, input).get(items) == simdjson::SUCCESS);
    REQUIRE(items.size() == 3);
    // The previous user message, the assistant text after it cut to 1k
    // tokens, the latest user message; nothing after it.
    CHECK(std::string_view(items.at(0)["role"]) == "user");
    CHECK(std::string_view(items.at(0)["content"].at(0)["text"]) == "second question");
    CHECK(std::string_view(items.at(1)["role"]) == "assistant");
    CHECK(std::string_view(items.at(1)["content"].at(0)["type"]) == "output_text");
    const std::string_view cut = items.at(1)["content"].at(0)["text"];
    CHECK(cut.size() < 4100);
    CHECK(cut.find("tokens truncated") != std::string_view::npos);
    CHECK(std::string_view(items.at(2)["content"].at(0)["text"]) == "third question");
    CHECK(std::string_view(items.at(2)["content"].at(0)["type"]) == "input_text");

    CHECK(core::tools::web_run_recent_input({{.role = "system", .content = "x"}}).empty());
}

TEST_CASE("web_run posts the model's commands to alpha/search", "[tools][web-run]") {
    const std::string body = core::tools::web::codex_web_run_request_json(
        {.commands_json = R"({"search_query":[{"q":"codex"}]})",
         .input_json = R"([{"type":"message","role":"user","content":[]}])"},
        "gpt-6.3-astra", "session-1");
    simdjson::dom::parser parser;
    const auto doc = parse(parser, body);
    CHECK(std::string_view(doc["id"]) == "session-1");
    CHECK(std::string_view(doc["model"]) == "gpt-6.3-astra");
    CHECK(std::string_view(doc["commands"]["search_query"].at(0)["q"]) == "codex");
    CHECK(doc["input"].is_array());
    CHECK(std::string_view(doc["settings"]["allowed_callers"].at(0)) == "direct");
    CHECK(bool(doc["settings"]["external_web_access"]));
    CHECK(int64_t(doc["max_output_tokens"]) == 10'000);

    const auto no_input = core::tools::web::codex_web_run_request_json(
        {.commands_json = "{}"}, "gpt-6.3-astra", "s");
    CHECK_THAT(no_input, !ContainsSubstring("\"input\""));

    CHECK(core::tools::web::parse_codex_web_run_response(R"({"output":"[turn0search0] Codex"})")
              .value() == "[turn0search0] Codex");
    CHECK_FALSE(core::tools::web::parse_codex_web_run_response(R"({"error":{"message":"no"}})")
                    .has_value());
}

TEST_CASE("web_run refuses what Codex refuses before any request", "[tools][web-run]") {
    const core::tools::ToolInvocationContext context{
        .session_context = test_support::make_workspace_session_context()};
    const auto refused = core::tools::execute_web_run(
        R"({"literature_search_query":[{"q":"x"}]})", context, {}, false);
    CHECK_THAT(refused, ContainsSubstring("literature_search_query is unavailable for this model"));
    const auto not_object = core::tools::execute_web_run("[1]", context, {}, true);
    CHECK_THAT(not_object, ContainsSubstring("\"error\""));
}

TEST_CASE("The ChatGPT catalog's Responses Lite card gets web.run in place of web_search",
          "[tools][web-run][context]") {
    core::llm::ModelInfo card;
    card.canonical_id = "gpt-6.3-astra";
    card.wire_protocol = "responses_lite";
    card.instructions_template = "Catalog instructions.";
    card.experimental_supported_tools = {"clock", "literature_search_query"};
    const auto framing = core::context::prompt_framing_for("gpt-6.3-astra", "BUILD", &card);
    const auto web = framing->standalone_web_search();
    REQUIRE(web.has_value());
    // The backend rejects a web.run that declares literature search, though
    // the catalog lists it (observed 2026-12-13).
    CHECK_FALSE(web->literature_search);

    // Another endpoint's card (the public API) keeps web_search.
    card.wire_protocol.clear();
    CHECK_FALSE(core::context::prompt_framing_for("gpt-6.3-astra", "BUILD", &card)
                    ->standalone_web_search()
                    .has_value());
}
