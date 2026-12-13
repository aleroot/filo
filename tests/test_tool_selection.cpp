#include <catch2/catch_test_macros.hpp>

#include "core/tools/ToolNames.hpp"
#include "core/tools/ToolSelection.hpp"

#include <algorithm>
#include <set>
#include <string>

using namespace core::tools;

namespace {

std::set<std::string> offered(const ToolSelection& selection) {
    std::set<std::string> names;
    for (const auto& tool : builtin_tool_catalog()) {
        if (selection.offers(tool.name)) names.emplace(tool.name);
    }
    return names;
}

} // namespace

TEST_CASE("Tool presets grow from the shell alone", "[tool_selection]") {
    const std::set<std::string> minimal{"run_terminal_command"};
    const auto basic = [&] {
        auto names = minimal;
        names.insert({"read", "apply_patch", "web_search", "fetch_url", "AskUserQuestion"});
        return names;
    }();
    const auto advanced = [&] {
        auto names = basic;
        names.insert({"grep_search", "file_search", "list_directory", "write_file", "replace",
                      "run_verification", "write_todos", "task", "memory", "conversation"});
        return names;
    }();

    CHECK(offered(ToolSelection::of(ToolPreset::Minimal)) == minimal);
    CHECK(offered(ToolSelection::of(ToolPreset::Basic)) == basic);
    CHECK(offered(ToolSelection::of(ToolPreset::Advanced)) == advanced);
    CHECK(ToolSelection::of(ToolPreset::Full).offers_all());
    for (const auto preset : kToolPresets) {
        CHECK(ToolSelection::of(preset).preset() == preset);
        CHECK(ToolSelection::parse(tool_preset_token(preset)) == ToolSelection::of(preset));
    }
}

TEST_CASE("A selection never withholds tools the catalog does not list", "[tool_selection]") {
    const auto minimal = ToolSelection::of(ToolPreset::Minimal);
    // Plumbing, deferred loading, skills and MCP tools stay offered.
    CHECK(minimal.offers(names::kReadToolResult));
    CHECK(minimal.offers(names::kSelectTools));
    CHECK(minimal.offers(names::kActivateSkill));
    CHECK(minimal.offers("linear_list_issues"));
    CHECK_FALSE(minimal.offers(names::kRead));
    // Aliases and case are read as the permission gate reads them.
    CHECK_FALSE(minimal.offers(names::kReadFile));
    CHECK(minimal.offers("Shell"));
    CHECK_FALSE(minimal.offers("askuserquestion"));
    const auto withheld = minimal.withheld();
    CHECK(std::ranges::find(withheld, std::string("AskUserQuestion")) != withheld.end());
    CHECK(ToolSelection::all().withheld().empty());
}

TEST_CASE("Switching tools by hand leaves the preset only when the set differs", "[tool_selection]") {
    const auto basic = ToolSelection::of(ToolPreset::Basic);
    const auto without_web = basic.setting(names::kWebSearch, false);
    CHECK_FALSE(without_web.preset().has_value());
    CHECK(without_web.setting(names::kWebSearch, true).preset() == ToolPreset::Basic);

    // Switching one tool off in Full keeps the rest, and on again is Full.
    const auto no_python = ToolSelection::all().setting(names::kPython, false);
    CHECK_FALSE(no_python.offers(names::kPython));
    CHECK(no_python.offers(names::kOpenDocument));
    CHECK(no_python.setting(names::kPython, true) == ToolSelection::all());

    // A name the catalog does not list changes nothing.
    CHECK(basic.setting("linear_list_issues", false) == basic);
}

TEST_CASE("The stored value round-trips presets, lists and none", "[tool_selection]") {
    const auto custom = ToolSelection::of(ToolPreset::Minimal).setting(names::kRead, true);
    CHECK(custom.to_setting() == "run_terminal_command,read");
    CHECK(ToolSelection::parse(custom.to_setting()) == custom);
    CHECK(ToolSelection::parse(" Basic ") == ToolSelection::of(ToolPreset::Basic));
    CHECK(ToolSelection::parse("read, shell") == custom);

    const auto none = ToolSelection::only({});
    CHECK(none.to_setting() == "none");
    CHECK(ToolSelection::parse("none") == none);
    CHECK_FALSE(none.preset().has_value());

    CHECK_FALSE(ToolSelection::parse("nonsense").has_value());
    CHECK_FALSE(ToolSelection::parse("").has_value());
}
