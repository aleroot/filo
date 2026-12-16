#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "TestSessionContext.hpp"
#include "core/context/CodexInstructions.hpp"
#include "core/context/CodexPromptFraming.hpp"
#include "core/context/PromptFramingFactory.hpp"
#include "core/context/ContextBuilder.hpp"
#include "core/context/ModelGuidance.hpp"
#include "core/context/WorkingRules.hpp"

#include <array>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <string_view>

namespace {

using core::context::ModelGuidance;
using core::context::WorkingRule;
using core::context::WorkingRuleOverride;

constexpr std::string_view kModes[] = {"BUILD", "AUTO", "PLAN", "RESEARCH", "EXECUTE", "DEBUG"};

class TempWorkspace {
public:
    TempWorkspace()
        : path_(std::filesystem::temp_directory_path()
                / std::format("filo_model_guidance_{}",
                              std::chrono::steady_clock::now().time_since_epoch().count())) {
        std::filesystem::create_directories(path_);
    }
    ~TempWorkspace() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

[[nodiscard]] std::string runtime_layer(const std::filesystem::path& workspace,
                                        std::string_view mode,
                                        const ModelGuidance* guidance) {
    const auto context = test_support::make_session_context(core::workspace::WorkspaceSnapshot{
        .primary = workspace, .enforce = true, .version = 1});
    const auto layers = core::context::ContextBuilder(context)
        .with_mode(mode)
        .with_model_guidance(guidance)
        .include_project_context(false)
        .build_layers();
    REQUIRE_FALSE(layers.empty());
    REQUIRE(layers[0].name == "runtime");
    return layers[0].content;
}

[[nodiscard]] std::string bullet(std::string_view text) {
    return "\n- " + std::string(text);
}

} // namespace

TEST_CASE("Model guidance recognizes GPT-5 and later under any vendor prefix",
          "[context][model_guidance]") {
    for (const std::string_view model : {"gpt-5", "gpt-5.6-terra", "gpt-5.2-codex"}) {
        CAPTURE(model);
        const auto* profile = core::context::find_model_guidance(model);
        REQUIRE(profile != nullptr);
        CHECK(profile->name == "openai_gpt");
    }
    // GPT-6 and later also hear to work inline before delegating.
    const auto* gpt5 = core::context::find_model_guidance("gpt-5.6-terra");
    for (const std::string_view model :
         {"gpt-6-luna", "gpt-6.2-sol", "gpt-6.2-astra", "openai/gpt-6.2", "GPT-6.1-Terra", "gpt-10"}) {
        CAPTURE(model);
        const auto* profile = core::context::find_model_guidance(model);
        REQUIRE(profile != nullptr);
        CHECK(profile->name == "openai_gpt6");
        CHECK_THAT(std::string(profile->instructions), Catch::Matchers::StartsWith(std::string(gpt5->instructions)));
        CHECK_THAT(std::string(profile->instructions), Catch::Matchers::EndsWith(
            "Do not open with a subagent that explores, and do not delegate a single part, a small "
            "edit, or a direct question."));
        CHECK(profile->rule_overrides.data() == gpt5->rule_overrides.data());
    }
    CHECK(gpt5->instructions.find("Work inline first") == std::string_view::npos);
    for (const std::string_view model :
         {"", "gpt-", "gpt-4o", "gpt-4.1-mini", "gpt-oss-120b", "o3", "chatgpt-4o-latest",
          "router", "auto", "claude-opus-5-5", "gemini-4-hydrogen", "glm-5.3", "qwen3.8-max",
          "grok-4.7"}) {
        CAPTURE(model);
        CHECK(core::context::find_model_guidance(model) == nullptr);
    }
}

TEST_CASE("Qwen4-Max hears Qwen Code's plain-language line and nothing else",
          "[context][model_guidance][qwen]") {
    for (const std::string_view model : {"qwen4-max", "QWEN4-MAX", "qwen/qwen4-max"}) {
        CAPTURE(model);
        const auto* profile = core::context::find_model_guidance(model);
        REQUIRE(profile != nullptr);
        CHECK(profile->name == "qwen4_max");
        CHECK(profile->rule_overrides.empty());
        CHECK_THAT(std::string(profile->instructions),
                   Catch::Matchers::ContainsSubstring("use plain, literal language"));
    }
    // Qwen Code matches the id exactly: other qwen4 variants keep the shared doctrine.
    for (const std::string_view model : {"qwen4-max-preview", "qwen4-35b-a3b", "qwen4"}) {
        CAPTURE(model);
        CHECK(core::context::find_model_guidance(model) == nullptr);
    }
}

TEST_CASE("Working rules render overrides in the shared rule's place",
          "[context][model_guidance]") {
    const auto shared = core::context::render_working_rules();
    CHECK_THAT(shared, Catch::Matchers::StartsWith("\n\n[Working rules]\n- Bias to action."));

    constexpr std::array overrides{
        WorkingRuleOverride{.rule = WorkingRule::Assumptions, .text = "Second, restated."},
    };
    const auto restated = core::context::render_working_rules(overrides);

    const auto shared_text = core::context::working_rule_text(WorkingRule::Assumptions);
    CHECK(restated.find(shared_text) == std::string::npos);
    const auto first = restated.find(
        bullet(core::context::working_rule_text(WorkingRule::BiasToAction)));
    const auto second = restated.find(bullet("Second, restated."));
    const auto third = restated.find(
        bullet(core::context::working_rule_text(WorkingRule::ReportedProblems)));
    REQUIRE(first != std::string::npos);
    REQUIRE(second != std::string::npos);
    REQUIRE(third != std::string::npos);
    CHECK(first < second);
    CHECK(second < third);
}

TEST_CASE("Every profile renders in every mode in place of the shared rules",
          "[context][model_guidance]") {
    TempWorkspace workspace;
    for (const auto& profile : core::context::model_guidance_profiles()) {
        CAPTURE(profile.name);
        for (const auto mode : kModes) {
            CAPTURE(mode);
            const auto shared = runtime_layer(workspace.path(), mode, nullptr);
            const auto tailored = runtime_layer(workspace.path(), mode, &profile);

            for (const auto& override_rule : profile.rule_overrides) {
                const auto shared_bullet =
                    bullet(core::context::working_rule_text(override_rule.rule));
                CHECK_THAT(shared, Catch::Matchers::ContainsSubstring(shared_bullet));
                CHECK(tailored.find(shared_bullet) == std::string::npos);
                CHECK_THAT(tailored, Catch::Matchers::ContainsSubstring(
                                         bullet(override_rule.text)));
            }
            // The profile's instructions follow the working rules.
            const auto instructions = tailored.find(profile.instructions);
            REQUIRE(instructions != std::string::npos);
            CHECK(tailored.find("[Working rules]") < instructions);
            // Rules a profile does not restate keep the shared wording.
            CHECK_THAT(tailored, Catch::Matchers::ContainsSubstring(bullet(
                core::context::working_rule_text(WorkingRule::RepositorySafety))));
        }
    }
}

TEST_CASE("A code-mode model reads Codex's instructions instead of Filo's doctrine",
          "[context][model_guidance][codex]") {
    TempWorkspace workspace;
    const auto bundled = core::context::codex_prompt_for(
        "gpt-6.2-sol", "BUILD", {}, {}, {}, true);
    CHECK_THAT(bundled.instructions, Catch::Matchers::StartsWith(
        "You are Codex, an agent based on GPT-6"));
    CHECK_THAT(bundled.instructions, Catch::Matchers::ContainsSubstring(
        "# Autonomy and persistence"));
    CHECK_THAT(bundled.collaboration, Catch::Matchers::ContainsSubstring(
        "strongly prefer making reasonable assumptions"));

    const auto planned = core::context::codex_prompt_for(
        "gpt-6.2-sol", "PLAN", "Catalog instructions.", "Catalog default.", {}, true);
    CHECK(planned.instructions == "Catalog instructions.");
    CHECK_THAT(planned.collaboration, Catch::Matchers::ContainsSubstring("# Plan Mode"));

    CHECK(core::context::codex_prompt_for("gpt-4o", "BUILD", {}, {}, {}, false)
              .instructions.empty());

    // Offline, GPT-6.3 reads its own (shorter) template, not GPT-6.2's.
    const auto astra = core::context::codex_prompt_for("gpt-6.3-astra", "BUILD", {}, {}, {}, true);
    CHECK_THAT(astra.instructions, Catch::Matchers::ContainsSubstring(
        "Avoid using contrastive framing"));
    CHECK(astra.instructions.size() < bundled.instructions.size());

    // Filo ships no `rg`: the template's search line names Filo's tools.
    CHECK_THAT(bundled.instructions, !Catch::Matchers::ContainsSubstring("`rg`"));
    CHECK_THAT(bundled.instructions, Catch::Matchers::ContainsSubstring(
        "- When you search for text or files, you reach first for the `grep_search` tool"));
    const auto catalog = core::context::codex_prompt_for(
        "gpt-6.2-sol", "BUILD",
        "Intro.\n- When you search for text or files, you reach first for `rg` or `rg --files`.\n"
        "- Next rule.",
        {}, {}, true);
    CHECK(catalog.instructions == std::string("Intro.\n- When you search for text or files, you "
        "reach first for the `grep_search` tool for text and the `file_search` tool for file "
        "names; they are faster than shell commands like `grep` or `find` and need no shell "
        "escaping.\n- Next rule."));

    // The live template's plugin_management section names a ChatGPT plugin
    // Filo does not have; the rest of the plugin guidance stays.
    const auto plugins = core::context::codex_prompt_for(
        "gpt-6.3-astra", "BUILD",
        "# Plugins and Apps\n\nUse plugins.\n\n## Plugin Management and Suggestions\n\n"
        "The `plugin_management` plugin provides tools.\n- Unblock a task.\n\n",
        {}, {}, true);
    CHECK(plugins.instructions == "# Plugins and Apps\n\nUse plugins.");
    const auto middle = core::context::codex_prompt_for(
        "gpt-6.3-astra", "BUILD",
        "Intro.\n## Plugin Management and Suggestions\n\nUse `plugin_management`.\n\n# Next\n\nKept.",
        {}, {}, true);
    CHECK(middle.instructions == "Intro.\n# Next\n\nKept.");

    const auto prompt = runtime_layer(workspace.path(), "BUILD", nullptr);
    const auto context = test_support::make_session_context(core::workspace::WorkspaceSnapshot{
        .primary = workspace.path(), .enforce = true, .version = 1});
    const auto layers = core::context::ContextBuilder(context)
        .with_mode("BUILD")
        .with_model_guidance(core::context::find_model_guidance("gpt-6.2-sol"))
        .with_framing(std::make_shared<const core::context::CodexPromptFraming>(bundled))
        .include_project_context(false)
        .build_layers();
    REQUIRE_FALSE(layers.empty());
    CHECK_THAT(layers[0].content, Catch::Matchers::ContainsSubstring(
        "Autonomy and persistence"));
    CHECK(layers[0].content.find("[Working rules]") == std::string::npos);
    CHECK(layers[0].content.find("smallest correct change") == std::string::npos);
    CHECK_THAT(prompt, Catch::Matchers::ContainsSubstring("[Working rules]"));
}

TEST_CASE("A Codex-instructed prompt frames context the way Codex sends it",
          "[context][model_guidance][codex]") {
    TempWorkspace workspace;
    {
        std::ofstream(workspace.path() / "AGENTS.md") << "Run make test.\n";
        const auto skill = workspace.path() / ".filo" / "skills" / "release";
        std::filesystem::create_directories(skill);
        std::ofstream(skill / "SKILL.md")
            << "---\nname: release\ndescription: Cut a release.\n---\n\nTag it.\n";
    }
    const auto context = test_support::make_session_context(core::workspace::WorkspaceSnapshot{
        .primary = workspace.path(), .enforce = true, .version = 1});
    const auto render = [&](bool codex) {
        core::context::ContextBuilder builder(context);
        builder.with_mode("BUILD");
        if (codex) {
            builder.with_framing(std::make_shared<const core::context::CodexPromptFraming>(
                core::context::CodexPrompt{
                    .instructions = "Codex instructions.",
                    .collaboration = "<collaboration_mode>x</collaboration_mode>"}));
        }
        return builder.build();
    };

    const auto codex = render(true);
    CHECK_THAT(codex, Catch::Matchers::ContainsSubstring(
        "Codex instructions.\n\n<permissions instructions>\nFilesystem sandboxing"));
    CHECK_THAT(codex, Catch::Matchers::ContainsSubstring(
        "`approval_policy` is `unless-trusted`"));
    CHECK(codex.find("</permissions instructions>") < codex.find("<collaboration_mode>"));
    CHECK_THAT(codex, Catch::Matchers::ContainsSubstring(
        "# AGENTS.md instructions for " + std::filesystem::canonical(workspace.path()).string()
        + "\n\n<INSTRUCTIONS>\nRun make test.\n</INSTRUCTIONS>"));
    CHECK_THAT(codex, Catch::Matchers::ContainsSubstring(
        "<skills_instructions>\n## Skills\n"));
    CHECK_THAT(codex, Catch::Matchers::ContainsSubstring(
        "### Available skills\n- release: Cut a release. (tool: activate_skill)\n"));
    CHECK_THAT(codex, Catch::Matchers::ContainsSubstring("<environment_context>\n  <cwd>"));
    CHECK(codex.find("[Project Steering]") == std::string::npos);
    CHECK(codex.find("[Agent Skills]") == std::string::npos);

    const auto filo = render(false);
    CHECK_THAT(filo, Catch::Matchers::ContainsSubstring("[Project Steering]"));
    CHECK_THAT(filo, Catch::Matchers::ContainsSubstring("[Agent Skills]"));
    CHECK(filo.find("<permissions instructions>") == std::string::npos);
    CHECK(filo.find("<environment_context>") == std::string::npos);
}

TEST_CASE("Each model gets the framing it was trained on, and nothing else decides it",
          "[context][model_guidance][codex]") {
    using core::context::prompt_framing_for;
    const auto codex = prompt_framing_for("gpt-6.2-astra", "BUILD", nullptr);
    CHECK(codex->describes_mid_turn_messages());
    // The catalog's `clock` adds the wait; the current time is standard.
    CHECK(codex->harness_tools()
          == std::vector<std::string>{"request_user_input_async", "send_message_to_user_async", "sleep"});
    CHECK_THAT(codex->runtime("BUILD", {}), Catch::Matchers::StartsWith("You are Codex"));

    const auto filo = prompt_framing_for("claude-opus-5-5", "BUILD", nullptr);
    CHECK_FALSE(filo->describes_mid_turn_messages());
    CHECK(filo->harness_tools().empty());

    // Equal framings are recognised, so the prompt is not rebuilt for nothing.
    CHECK(codex->same_as(*prompt_framing_for("gpt-6.2-astra", "BUILD", nullptr)));
    CHECK_FALSE(codex->same_as(*prompt_framing_for("gpt-6.2-astra", "PLAN", nullptr)));
    CHECK_FALSE(codex->same_as(*filo));
    CHECK(filo->same_as(*prompt_framing_for("claude-opus-5-5", "PLAN", nullptr)));
}
