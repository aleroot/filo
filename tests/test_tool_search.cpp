#include <catch2/catch_test_macros.hpp>

#include "core/tools/ToolSearch.hpp"

#include <string>
#include <vector>

using core::tools::search_tools;
using LlmTool = core::llm::Tool;

namespace {

LlmTool tool(std::string name, std::string description, std::string input_schema = {}) {
    LlmTool made;
    made.function.name = std::move(name);
    made.function.description = std::move(description);
    made.function.input_schema = std::move(input_schema);
    return made;
}

std::vector<std::string> names_of(const std::vector<const LlmTool*>& found) {
    std::vector<std::string> names;
    for (const auto* match : found) names.push_back(match->function.name);
    return names;
}

const std::vector<LlmTool> kCatalog{
    tool("github_list_issues", "List the issues of a GitHub repository."),
    tool("github_create_pull_request", "Open a pull request on GitHub."),
    tool("drive_upload", "Upload a file to Google Drive."),
    tool("slack_post", "Post a message to a Slack channel.",
         R"({"type":"object","properties":{"channel":{"type":"string","description":"Channel name"}}})"),
};

} // namespace

TEST_CASE("Tool search ranks by name, description and parameters", "[tool-search]") {
    CHECK(names_of(search_tools(kCatalog, "upload a file", 8)) == std::vector<std::string>{"drive_upload"});
    // Words in a tool name match, plurals fold to the singular.
    CHECK(names_of(search_tools(kCatalog, "issue", 8)).front() == "github_list_issues");
    // Parameter names and descriptions are indexed.
    CHECK(names_of(search_tools(kCatalog, "channel", 8)) == std::vector<std::string>{"slack_post"});
    // camelCase splits into words.
    CHECK(names_of(search_tools(kCatalog, "pullRequest", 8)).front() == "github_create_pull_request");
}

TEST_CASE("Tool search returns nothing it cannot justify", "[tool-search]") {
    CHECK(search_tools(kCatalog, "weather forecast", 8).empty());
    CHECK(search_tools(kCatalog, "the of to", 8).empty());
    CHECK(search_tools(kCatalog, "", 8).empty());
    CHECK(search_tools(kCatalog, "github", 0).empty());
    CHECK(search_tools({}, "github", 8).empty());
}

TEST_CASE("Tool search honors the limit and puts an exact name first", "[tool-search]") {
    CHECK(search_tools(kCatalog, "github", 1).size() == 1);
    CHECK(search_tools(kCatalog, "github", 8).size() == 2);
    CHECK(names_of(search_tools(kCatalog, " slack_post ", 8)).front() == "slack_post");
}

TEST_CASE("A search request reads query and limit, keeping defaults otherwise", "[tool-search]") {
    using core::tools::ToolSearchRequest;
    const auto full = ToolSearchRequest::parse(R"({"query":"drive","limit":3})");
    CHECK(full.query == "drive");
    CHECK(full.limit == 3);
    CHECK(ToolSearchRequest::parse(R"({"query":"x","limit":2.0})").limit == 2);
    CHECK(ToolSearchRequest::parse(R"({"query":"x","limit":0})").limit == core::tools::kDefaultToolSearchLimit);
    CHECK(ToolSearchRequest::parse(R"({"query":"x","limit":1e30})").limit == 1000);
    CHECK(ToolSearchRequest::parse("not json").query.empty());
    CHECK(names_of(ToolSearchRequest::parse(R"({"query":"github","limit":1})").run(kCatalog)).size() == 1);
}
