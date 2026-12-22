#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "TestSessionContext.hpp"
#include "core/agent/Agent.hpp"
#include "core/agent/RepositoryContextMessage.hpp"
#include "core/budget/BudgetTracker.hpp"
#include "core/commands/CommandExecutor.hpp"
#include "core/commands/MemoryInlineCommand.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/permissions/PermissionSystem.hpp"
#include "core/review/Prompt.hpp"
#include "core/session/SessionStats.hpp"
#include "core/tools/ToolManager.hpp"
#include <algorithm>
#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <mutex>
#include <sstream>
#include <iostream>
#include <filesystem>
#include <format>
#include <cstdlib>
#include <fstream>
#include <utility>

using namespace core::commands;

namespace {

class NoopProvider : public core::llm::LLMProvider {
public:
    void stream_response(const core::llm::ChatRequest&,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        core::llm::StreamChunk final_chunk;
        final_chunk.is_final = true;
        callback(final_chunk);
    }
};

class CapturingReviewProvider : public core::llm::LLMProvider {
public:
    void stream_response(const core::llm::ChatRequest& request,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        requests.push_back(request);

        core::llm::StreamChunk content;
        content.content =
            R"({"findings":[],"overall_correctness":"patch is correct","overall_explanation":"No blocking issues found in the supplied patch.","overall_confidence_score":0.9})";
        callback(content);

        core::llm::StreamChunk final_chunk;
        final_chunk.is_final = true;
        callback(final_chunk);
    }

    std::vector<core::llm::ChatRequest> requests;
};

} // namespace

TEST_CASE("CommandExecutor - Basic Routing", "[commands]") {
    CommandExecutor executor;

    // Use shared_ptr so detached threads (spawned by the '!' shell command) can safely
    // call back into these objects even after the enclosing test scope exits.
    auto mock_history   = std::make_shared<std::string>();
    auto history_mutex  = std::make_shared<std::mutex>();
    auto screen_cleared = std::make_shared<bool>(false);
    auto input_cleared  = std::make_shared<bool>(false);
    auto quit_called    = std::make_shared<bool>(false);
    auto switch_target  = std::make_shared<std::string>();
    auto profile_target = std::make_shared<std::string>();
    auto effort_target  = std::make_shared<std::string>();
    auto effort_value   = std::make_shared<std::string>("auto");
    auto advisor_target = std::make_shared<std::string>();
    auto advisor_value  = std::make_shared<std::string>("none");
    auto compression_target = std::make_shared<std::string>();
    auto compression_value = std::make_shared<std::string>("off");
    auto picker_opened  = std::make_shared<bool>(false);
    auto option_picker_command = std::make_shared<std::string>();
    auto settings_picker_opened = std::make_shared<bool>(false);
    auto review_picker_opened = std::make_shared<bool>(false);
    auto review_activity_events =
        std::make_shared<std::vector<std::pair<bool, std::string>>>();
    auto sent_user_messages = std::make_shared<std::vector<std::string>>();
    auto yolo_enabled   = std::make_shared<bool>(false);
    auto tool_rules = std::make_shared<std::vector<std::string>>();
    auto goal = std::make_shared<std::optional<core::session::SessionGoal>>();
    auto memory_state = std::make_shared<core::memory::MemoryState>();
    auto fork_result    = std::make_shared<CommandOperationResult>(
        CommandOperationResult{.ok = true, .message = "Forked into thread def456."});
    auto rewind_picker_opened = std::make_shared<bool>(false);
    auto active_terminals = std::make_shared<std::vector<ActiveTerminalInfo>>(
        std::vector<ActiveTerminalInfo>{{
            .session_id = "session-1",
            .command = "sleep 60",
            .working_dir = "/tmp",
            .tool_call_id = "call-1",
            .elapsed = std::chrono::seconds{7},
        }});
    auto stop_called = std::make_shared<bool>(false);
    auto direct_shell_commands = std::make_shared<std::vector<std::string>>();
    auto requested_code_block = std::make_shared<std::optional<std::size_t>>();
    auto comparer_opens = std::make_shared<int>(0);
    auto comparer_scope = std::make_shared<std::optional<core::commands::ChangesScope>>();
    auto comparer_result = std::make_shared<CommandOperationResult>(CommandOperationResult{.ok = true});
    auto revert_calls = std::make_shared<int>(0);
    auto revert_result = std::make_shared<CommandOperationResult>(CommandOperationResult{.ok = true});

    CommandContext ctx{
        .text = "",
        .clear_input_fn = [input_cleared]() { *input_cleared = true; },
        .append_history_fn = [mock_history, history_mutex](const std::string& str) {
            std::lock_guard<std::mutex> lock(*history_mutex);
            *mock_history += str;
        },
        .agent = nullptr,
        .clear_screen_fn = [screen_cleared]() { *screen_cleared = true; },
        .quit_fn = [quit_called]() { *quit_called = true; },
        .model_status_fn = []() {
            return std::string("Active: grok (grok-code-fast-1)\n        Available: grok (grok-code-fast-1), grok-mini (grok-3-mini), openai (gpt-4o)");
        },
        .switch_model_fn = [switch_target](std::string_view name) {
            *switch_target = std::string(name);
            return std::string("Switched to ") + std::string(name);
        },
        .profile_status_fn = []() {
            return std::string(
                "Active profile: work\n"
                "        Available profiles: work (Company defaults), oss (Open-source defaults)");
        },
        .switch_profile_fn = [profile_target](std::string_view name) {
            *profile_target = std::string(name);
            return std::string("Switched active profile to '") + std::string(name) + "'.";
        },
        .effort_status_fn = [effort_value]() {
            return std::string("Effort: ") + *effort_value + "\n        Supported: auto, low, medium, high, max";
        },
        .switch_effort_fn = [effort_target, effort_value](std::string_view level) {
            *effort_target = std::string(level);
            *effort_value = std::string(level);
            return std::string("Set effort to ") + std::string(level);
        },
        .advisor_status_fn = [advisor_value]() {
            return std::string("Advisor: ") + *advisor_value
                + "\n        Accepted advisors: fable, opus";
        },
        .switch_advisor_fn = [advisor_target, advisor_value](std::string_view model) {
            *advisor_target = std::string(model);
            *advisor_value = std::string(model);
            return std::string("Advisor set to ") + std::string(model) + ".";
        },
        .compression_status_fn = [compression_value]() {
            return std::string("Compression: ") + *compression_value
                + "\n        Modes: off, light, full, ultra";
        },
        .switch_compression_fn =
            [compression_target, compression_value](std::string_view mode) {
                *compression_target = std::string(mode);
                *compression_value = std::string(mode);
                return std::string("Set compression to ") + std::string(mode);
            },
        .open_model_picker_fn = [picker_opened]() {
            *picker_opened = true;
            return false;
        },
        .open_command_option_picker_fn = [option_picker_command](std::string_view command_name) {
            *option_picker_command = std::string(command_name);
            return false;
        },
        .open_review_picker_fn = [review_picker_opened](std::function<void(std::optional<std::string>)>) {
            *review_picker_opened = true;
        },
        .settings_status_fn = []() {
            return std::string(
                "Effective settings\n"
                "Start mode: BUILD\n"
                "Approval mode: prompt\n"
                "Default router policy: smart-code");
        },
        .yolo_mode_enabled_fn = [yolo_enabled]() {
            return *yolo_enabled;
        },
        .set_yolo_mode_enabled_fn = [yolo_enabled](bool enabled) {
            *yolo_enabled = enabled;
            return enabled;
        },
        .tool_rules = {
            .list = [tool_rules]() {
                return *tool_rules;
            },
            .add = [tool_rules](std::string_view rule) {
                const std::string normalized(rule);
                if (normalized.empty()) {
                    return CommandOperationResult{.ok = false, .message = "empty rule"};
                }
                if (std::find(tool_rules->begin(), tool_rules->end(), normalized)
                    == tool_rules->end()) {
                    tool_rules->push_back(normalized);
                    return CommandOperationResult{.ok = true, .message = "added"};
                }
                return CommandOperationResult{.ok = true, .message = "already active"};
            },
            .remove = [tool_rules](std::string_view rule) {
                const auto it = std::find(tool_rules->begin(), tool_rules->end(), std::string(rule));
                if (it == tool_rules->end()) {
                    return CommandOperationResult{.ok = false, .message = "not found"};
                }
                tool_rules->erase(it);
                return CommandOperationResult{.ok = true, .message = "removed"};
            },
            .clear = [tool_rules]() {
                tool_rules->clear();
                return CommandOperationResult{.ok = true, .message = "cleared"};
            },
        },
        .fork_session_fn = [fork_result]() {
            return *fork_result;
        },
        .open_rewind_picker_fn = [rewind_picker_opened]() {
            *rewind_picker_opened = true;
            return true;
        },
        .latest_assistant_output_fn = []() { return std::string(); },
        .copy_to_clipboard_fn = [](std::string_view) {
            return std::optional<std::string>{};
        },
        .send_user_message_fn = [sent_user_messages](const std::string& message) {
            sent_user_messages->push_back(message);
        },
        .set_review_activity_fn = [review_activity_events](bool active, const std::string& hint) {
            review_activity_events->emplace_back(active, hint);
        },
        .current_goal_fn = [goal]() {
            return *goal;
        },
        .set_goal_fn = [goal](std::string_view objective) {
            core::session::SessionGoal updated;
            updated.objective = std::string(objective);
            updated.status = core::session::GoalStatus::Active;
            updated.created_at = "2026-06-30T08:00:00Z";
            updated.updated_at = "2026-06-30T08:00:00Z";
            *goal = updated;
            return CommandOperationResult{.ok = true, .message = "Goal set."};
        },
        .set_goal_status_fn = [goal](std::string_view status, std::string_view note) {
            if (!goal->has_value()) {
                return CommandOperationResult{.ok = false, .message = "No goal is set."};
            }
            (*goal)->status = core::session::goal_status_from_string(status);
            (*goal)->note = std::string(note);
            (*goal)->updated_at = "2026-06-30T08:05:00Z";
            if (status == "complete") {
                (*goal)->completed_at = "2026-06-30T08:05:00Z";
            } else {
                (*goal)->completed_at.clear();
            }
            return CommandOperationResult{.ok = true, .message = "Goal updated."};
        },
        .clear_goal_fn = [goal]() {
            goal->reset();
            return CommandOperationResult{.ok = true, .message = "Goal cleared."};
        },
        .memory_state_fn = [memory_state]() {
            return *memory_state;
        },
        .set_memory_settings_fn = [memory_state](core::memory::MemorySettings settings) {
            memory_state->settings = settings;
            return CommandOperationResult{.ok = true, .message = "Memory settings updated."};
        },
        .list_active_terminals_fn = [active_terminals]() {
            return *active_terminals;
        },
        .stop_active_terminal_fn = [stop_called]() {
            *stop_called = true;
            return CommandOperationResult{
                .ok = true,
                .message = "Stop requested for the active terminal command.",
            };
        },
        .direct_shell_command_fn = [direct_shell_commands](std::string command) {
            direct_shell_commands->push_back(std::move(command));
        },
        .open_code_block_runner_fn = [requested_code_block](std::optional<std::size_t> block) {
            *requested_code_block = block;
            return CommandOperationResult{.ok = true};
        },
        .open_diff_comparer_fn = [comparer_opens, comparer_scope, comparer_result](
                                     core::commands::ChangesScope scope) {
            ++*comparer_opens;
            *comparer_scope = scope;
            return *comparer_result;
        },
        .revert_turn_files_fn = [revert_calls, revert_result]() {
            ++*revert_calls;
            return *revert_result;
        },
    };

    SECTION("Unknown commands fall through") {
        ctx.text = "Hello world";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == false);
        
        ctx.text = "/unknown_command";
        handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == false);
    }

    SECTION("/clear command") {
        ctx.text = "/clear";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*screen_cleared == true);
        REQUIRE(*input_cleared == true);
    }

    SECTION("/help command") {
        ctx.text = "/help";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("[Filo Commands]"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("/auth [provider]"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("/ps"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("/stop"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("/settings"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("/tools [action]"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("/usage"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring(
            "Ctrl+P   Open the model picker"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring(
            "Ctrl+T   Browse and reuse previous prompts"));

        // Test alias
        *mock_history = "";
        ctx.text = "/?";
        handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("[Filo Commands]"));
    }

    SECTION("/ps command lists active terminal commands") {
        ctx.text = "/ps";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Active terminal commands"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("sleep 60"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("7s"));
    }

    SECTION("/stop command requests terminal stop") {
        ctx.text = "/stop";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*stop_called == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Stop requested"));
    }

    SECTION("/memory opens the interactive picker") {
        ctx.open_command_option_picker_fn = [option_picker_command](std::string_view name) {
            *option_picker_command = name;
            return true;
        };
        ctx.text = "/memory";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(*option_picker_command == "/memory");
        CHECK(mock_history->empty());
    }

    SECTION("/memory status bypasses the picker") {
        memory_state->scope_usage = {{.scope = "project", .active_entries = 120, .limit = 120}};
        ctx.text = "/memory status";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(option_picker_command->empty());
        CHECK_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Filo Memory"));
        CHECK_THAT(*mock_history, Catch::Matchers::ContainsSubstring("project memories: 120/120 (at the retention ceiling)"));
    }

    SECTION("/memory falls back to text when a picker is unavailable") {
        ctx.open_command_option_picker_fn = {};
        ctx.text = "/memory";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Filo Memory"));
    }

    SECTION("/memory off disables memory and /memory on brings the same setup back") {
        memory_state->settings.enabled = true;
        memory_state->settings.auto_capture = true;
        memory_state->settings.background_review = true;
        memory_state->settings.consolidation = true;
        memory_state->settings.skill_curation = false;
        memory_state->settings.maintenance = true;
        *mock_history = "";

        ctx.text = "/memory off";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        // `enabled` alone stops recall, capture and every background feature.
        CHECK_FALSE(memory_state->settings.enabled);
        CHECK_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Memory settings updated."));

        ctx.text = "/memory on";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(memory_state->settings.enabled);
        CHECK(memory_state->settings.auto_capture);
        CHECK(memory_state->settings.background_review);
        CHECK(memory_state->settings.consolidation);
        CHECK_FALSE(memory_state->settings.skill_curation);
        CHECK(memory_state->settings.maintenance);
    }

    SECTION("/memory switches each optional feature on its own") {
        using core::memory::MemorySettings;
        const std::pair<std::string_view, bool MemorySettings::*> features[] = {
            {"background", &MemorySettings::background_review},
            {"consolidate", &MemorySettings::consolidation},
            {"skills", &MemorySettings::skill_curation},
            {"insights", &MemorySettings::insights},
        };
        for (const auto& [name, setting] : features) {
            memory_state->settings = {};
            ctx.text = std::format("/memory {} on", name);
            REQUIRE(executor.try_execute(ctx.text, ctx));
            for (const auto& [other, value] : features) {
                CHECK(memory_state->settings.*value == (value == setting));
            }
            ctx.text = std::format("/memory {} off", name);
            REQUIRE(executor.try_execute(ctx.text, ctx));
            CHECK_FALSE(memory_state->settings.*setting);
        }
    }

    SECTION("/memory insights audits and corrects by stable id") {
        memory_state->settings.insights = true;
        ctx.audit_insights_fn = [](const core::memory::MemorySettings& settings) {
            return settings.hidden_insights.empty() ? "visible" : "hidden";
        };
        for (auto action : {"", " hide design", " hide design", " restore design",
                            " hide before-commit-review", " restore before-commit-review"}) {
            *mock_history = "";
            ctx.text = std::string("/memory insights") + action;
            REQUIRE(executor.try_execute(ctx.text, ctx));
            const bool hidden = ctx.text.contains(" hide ");
            CHECK(memory_state->settings.hidden_insights.size() == (hidden ? 1 : 0));
            CHECK(*mock_history == (hidden ? "hidden" : "visible"));
        }
    }

    SECTION("/memory pause and resume switch this session only") {
        auto policy = std::make_shared<core::memory::MemoryThreadPolicy>();
        ctx.memory_thread_policy_fn = [policy]() { return *policy; };
        ctx.set_memory_thread_policy_fn = [policy](core::memory::MemoryThreadPolicy next) {
            *policy = next;
            return core::commands::CommandOperationResult{.ok = true, .message = "updated"};
        };
        const auto saved_settings = memory_state->settings;

        ctx.text = "/memory pause";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK_FALSE(policy->use_memories);
        CHECK_FALSE(policy->generate_memories);
        CHECK_FALSE(policy->curate_skills);
        CHECK_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Memory paused for this session"));
        // The store's settings, shared by every session, are not touched.
        CHECK(memory_state->settings.enabled == saved_settings.enabled);
        CHECK(memory_state->settings.auto_capture == saved_settings.auto_capture);

        // Written mid-prompt, the pause is applied before the rest is sent.
        policy->use_memories = policy->generate_memories = policy->curate_skills = true;
        const auto inline_commands = core::commands::extract_inline_commands(
            "fix the parser /memory pause please",
            core::commands::InlineCommandCatalog({core::commands::memory_inline_command(*policy)}));
        REQUIRE(inline_commands.invocations.size() == 1);
        ctx.text = inline_commands.invocations.front().command_line();
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK_FALSE(policy->use_memories);
        CHECK_FALSE(policy->generate_memories);
        CHECK(inline_commands.prompt == "fix the parser please");

        ctx.text = "/memory resume";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(policy->use_memories);
        CHECK(policy->generate_memories);
        CHECK(policy->curate_skills);
        CHECK_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Memory resumed for this session."));
    }

    SECTION("/memory status says when memory is off for this run") {
        *memory_state = {};
        memory_state->settings.enabled = false;
        memory_state->location = core::memory::MemoryLocation::off("--memory=off");
        ctx.text = "/memory status";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK_THAT(*mock_history, Catch::Matchers::ContainsSubstring(
            "Memory is off for this run (--memory=off)."));
        CHECK_THAT(*mock_history, !Catch::Matchers::ContainsSubstring("Context:"));
    }

    SECTION("/memory status names a store chosen with --memory") {
        memory_state->location = core::memory::MemoryLocation::file(
            "/tmp/blank/memory.json", "--memory=/tmp/blank");
        ctx.text = "/memory status";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK_THAT(*mock_history, Catch::Matchers::ContainsSubstring(
            "Store: /tmp/blank/memory.json (--memory=/tmp/blank)"));
    }

    SECTION("! command routes to direct shell without sending a model turn") {
        *mock_history = "";
        sent_user_messages->clear();
        direct_shell_commands->clear();

        ctx.text = "!  printf 'hello'";
        const bool handled = executor.try_execute(ctx.text, ctx);

        REQUIRE(handled == true);
        REQUIRE(*input_cleared == true);
        REQUIRE(direct_shell_commands->size() == 1);
        CHECK(direct_shell_commands->back() == "printf 'hello'");
        CHECK(sent_user_messages->empty());
        CHECK(mock_history->empty());
    }

    SECTION("empty ! command is handled but not executed") {
        *mock_history = "";
        direct_shell_commands->clear();

        ctx.text = "!";
        const bool handled = executor.try_execute(ctx.text, ctx);

        REQUIRE(handled == true);
        CHECK(direct_shell_commands->empty());
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Shell command is empty"));
    }

    SECTION("/run opens the shared code-block workflow") {
        requested_code_block->reset();
        ctx.text = "/run 2";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        REQUIRE(requested_code_block->has_value());
        CHECK(**requested_code_block == 2);
    }

    SECTION("/run rejects invalid block indices") {
        requested_code_block->reset();
        *mock_history = "";
        ctx.text = "/run zero";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK_FALSE(requested_code_block->has_value());
        CHECK_THAT(*mock_history, Catch::Matchers::ContainsSubstring("positive block number"));
    }

    SECTION("/changes opens the configured comparer") {
        *mock_history = "";
        ctx.text = "/changes";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(*comparer_opens == 1);
        CHECK(*comparer_scope == core::commands::ChangesScope::LatestTurn);
        CHECK(*input_cleared == true);
        // A comparison that opened says nothing: the diff is the confirmation.
        CHECK_THAT(*mock_history, !Catch::Matchers::ContainsSubstring("✗"));
    }

    SECTION("/changes all opens the whole conversation's changes") {
        ctx.text = "/changes all";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(*comparer_opens == 1);
        CHECK(*comparer_scope == core::commands::ChangesScope::Conversation);

        ctx.text = "/diff ALL";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(*comparer_scope == core::commands::ChangesScope::Conversation);
    }

    SECTION("/changes refuses an argument it does not know") {
        *mock_history = "";
        ctx.text = "/changes everything";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(*comparer_opens == 0);
        CHECK_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Usage: /changes [all]"));
    }

    SECTION("/diff is another name for /changes") {
        ctx.text = "/diff";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(*comparer_opens == 1);
    }

    SECTION("/changes says why nothing opened") {
        *mock_history = "";
        *comparer_result = CommandOperationResult{
            .ok = false,
            .message = "The latest turn changed no files.",
        };
        ctx.text = "/changes";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(*comparer_opens == 1);
        CHECK_THAT(
            *mock_history,
            Catch::Matchers::ContainsSubstring("The latest turn changed no files."));
    }

    SECTION("/revert puts back the files the latest turn changed") {
        *mock_history = "";
        *revert_result = CommandOperationResult{
            .ok = true,
            .message = "Reverted src/app.cpp and docs/guide.md.",
        };
        ctx.text = "/revert";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(*revert_calls == 1);
        CHECK(*input_cleared == true);
        CHECK_THAT(*mock_history,
                   Catch::Matchers::ContainsSubstring("\u2713  Reverted src/app.cpp"));
    }

    SECTION("/restore is another name for /revert") {
        ctx.text = "/restore";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(*revert_calls == 1);
    }

    SECTION("/revert says what stopped it") {
        *mock_history = "";
        *revert_result = CommandOperationResult{
            .ok = false,
            .message = "Nothing was reverted: src/app.cpp changed since that turn.",
        };
        ctx.text = "/revert";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(*revert_calls == 1);
        CHECK_THAT(*mock_history,
                   Catch::Matchers::ContainsSubstring(
                       "\u2717  Nothing was reverted: src/app.cpp changed since that turn."));
    }

    SECTION("/goal sets and shows the session goal") {
        *mock_history = "";
        goal->reset();
        ctx.text = "/goal Implement resumable migrations";
        const bool handled = executor.try_execute(ctx.text, ctx);

        REQUIRE(handled == true);
        REQUIRE(goal->has_value());
        CHECK((*goal)->objective == "Implement resumable migrations");
        CHECK((*goal)->status == core::session::GoalStatus::Active);
        REQUIRE(sent_user_messages->size() == 1);
        CHECK(sent_user_messages->back() == "Implement resumable migrations");
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Goal set"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Implement resumable migrations"));

        *mock_history = "";
        ctx.text = "/g status";
        REQUIRE(executor.try_execute(ctx.text, ctx) == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("[Session Goal]"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Status: active"));
    }

    SECTION("/goal updates status and clears") {
        *mock_history = "";
        *goal = core::session::SessionGoal{
            .objective = "Ship the goal command",
            .status = core::session::GoalStatus::Active,
            .created_at = "2026-06-30T08:00:00Z",
            .updated_at = "2026-06-30T08:00:00Z",
        };

        ctx.text = "/goal blocked waiting on CI";
        REQUIRE(executor.try_execute(ctx.text, ctx) == true);
        REQUIRE(goal->has_value());
        CHECK((*goal)->status == core::session::GoalStatus::Blocked);
        CHECK((*goal)->note == "waiting on CI");
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Status: blocked"));

        *mock_history = "";
        ctx.text = "/goal done verified locally";
        REQUIRE(executor.try_execute(ctx.text, ctx) == true);
        CHECK((*goal)->status == core::session::GoalStatus::Complete);
        CHECK((*goal)->completed_at == "2026-06-30T08:05:00Z");
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Status: complete"));

        *mock_history = "";
        ctx.text = "/goal clear";
        REQUIRE(executor.try_execute(ctx.text, ctx) == true);
        CHECK_FALSE(goal->has_value());
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("No active goal"));
    }

    SECTION("/workspace with no agent falls back to a helpful message") {
        *mock_history = "";
        ctx.text = "/workspace";
        REQUIRE(executor.try_execute(ctx.text, ctx) == true);
        REQUIRE(*option_picker_command == "/workspace");
        REQUIRE_THAT(*mock_history,
            Catch::Matchers::ContainsSubstring("No agent available to inspect the workspace."));
    }

    SECTION("/workspace add reports a missing agent") {
        ctx.agent = nullptr;
        *mock_history = "";
        ctx.text = "/workspace add /tmp";
        REQUIRE(executor.try_execute(ctx.text, ctx) == true);
        REQUIRE_THAT(*mock_history,
            Catch::Matchers::ContainsSubstring("No agent available to extend the workspace."));
    }

    SECTION("/workspace add extends the session workspace") {
        auto provider = std::make_shared<NoopProvider>();

        // Build an explicitly enforced workspace rather than relying on the
        // ambient global Workspace singleton: add_additional_paths() is a
        // no-op when enforcement is off (everything already reads as
        // in-scope), and the singleton's enforcement flag depends on
        // whichever test last initialized it.
        std::error_code ec;
        const auto primary_dir = std::filesystem::temp_directory_path(ec)
            / std::format("filo-workspace-cmd-primary-{}", std::rand());
        std::filesystem::create_directories(primary_dir, ec);
        ctx.agent = std::make_shared<core::agent::Agent>(
            provider,
            core::tools::ToolManager::get_instance(),
            test_support::make_session_context(core::workspace::WorkspaceSnapshot{
                .primary = primary_dir,
                .additional = {},
                .enforce = true,
            }));

        const auto extra_dir = std::filesystem::temp_directory_path(ec)
            / std::format("filo-workspace-cmd-add-{}", std::rand());
        std::filesystem::create_directories(extra_dir, ec);

        *mock_history = "";
        ctx.text = "/workspace add " + extra_dir.string();
        REQUIRE(executor.try_execute(ctx.text, ctx) == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Added"));

        const auto snapshot = ctx.agent->workspace_snapshot();
        const auto normalized = core::workspace::SessionWorkspace::normalize_path(extra_dir);
        REQUIRE(std::ranges::find(snapshot.additional(), normalized) != snapshot.additional().end());

        // Re-adding the same directory is a no-op and reports as such.
        *mock_history = "";
        REQUIRE(executor.try_execute(ctx.text, ctx) == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("was not added"));

        REQUIRE(ctx.agent->remove_workspace_directory(extra_dir));
        CHECK_FALSE(ctx.agent->workspace_snapshot().allows_read(extra_dir));
        CHECK_FALSE(ctx.agent->remove_workspace_directory(primary_dir));
        CHECK(std::filesystem::is_directory(extra_dir));

        std::filesystem::remove_all(extra_dir, ec);
        std::filesystem::remove_all(primary_dir, ec);
    }

    SECTION("/workspace change delegates to the change_workspace_root_fn callback") {
        std::string requested_path;
        bool succeed = true;
        ctx.change_workspace_root_fn = [&](std::string_view path) {
            requested_path = std::string(path);
            return core::commands::CommandOperationResult{
                .ok = succeed,
                .message = succeed
                    ? std::string("Switched the working directory to '/tmp/some-project'.")
                    : std::string("boom"),
            };
        };

        *mock_history = "";
        ctx.text = "/workspace change /tmp/some-project";
        REQUIRE(executor.try_execute(ctx.text, ctx) == true);
        REQUIRE(requested_path == "/tmp/some-project");
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Switched the working directory"));

        succeed = false;
        *mock_history = "";
        REQUIRE(executor.try_execute(ctx.text, ctx) == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("boom"));
    }

    SECTION("/workspace change without a callback reports unavailable") {
        *mock_history = "";
        ctx.text = "/workspace change /tmp";
        REQUIRE(executor.try_execute(ctx.text, ctx) == true);
        REQUIRE_THAT(*mock_history,
            Catch::Matchers::ContainsSubstring("not available in this session"));
    }

    SECTION("/workspace remove delegates to the host, and without a path opens its list") {
        std::string removed;
        ctx.remove_workspace_directory_fn = [&](std::string_view path) {
            removed = std::string(path);
            return core::commands::CommandOperationResult{.ok = true, .message = "Removed it."};
        };
        std::string picker_action;
        ctx.open_directory_picker_fn = [&](std::string_view action) {
            picker_action = std::string(action);
            return true;
        };

        *mock_history = "";
        ctx.text = "/workspace rm /tmp/extra";
        REQUIRE(executor.try_execute(ctx.text, ctx) == true);
        CHECK(removed == "/tmp/extra");
        CHECK_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Removed it."));

        ctx.text = "/workspace remove";
        REQUIRE(executor.try_execute(ctx.text, ctx) == true);
        CHECK(picker_action == "remove");
    }

    SECTION("/workspace rejects unknown actions and malformed arguments") {
        *mock_history = "";
        ctx.text = "/workspace bogus";
        REQUIRE(executor.try_execute(ctx.text, ctx) == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Usage:"));

        *mock_history = "";
        ctx.text = "/workspace add";
        REQUIRE(executor.try_execute(ctx.text, ctx) == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Usage:"));

        *mock_history = "";
        ctx.text = "/workspace add too many tokens";
        REQUIRE(executor.try_execute(ctx.text, ctx) == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("unquoted spaces"));
    }

    SECTION("/workspace status and the /dir alias report the current roots") {
        auto provider = std::make_shared<NoopProvider>();
        ctx.agent = std::make_shared<core::agent::Agent>(
            provider,
            core::tools::ToolManager::get_instance(),
            test_support::make_workspace_session_context());

        *mock_history = "";
        ctx.text = "/workspace status";
        REQUIRE(executor.try_execute(ctx.text, ctx) == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Primary:"));

        *mock_history = "";
        *option_picker_command = "";
        ctx.text = "/dir";
        REQUIRE(executor.try_execute(ctx.text, ctx) == true);
        REQUIRE(*option_picker_command == "/workspace");
    }

    SECTION("/usage command shows totals, models, and tools") {
        auto& stats = core::session::SessionStats::get_instance();
        auto& budget = core::budget::BudgetTracker::get_instance();
        stats.reset();
        budget.reset_session();

        const core::llm::TokenUsage usage{
            .prompt_tokens = 1200,
            .completion_tokens = 300,
            .total_tokens = 1500,
        };
        budget.record(usage, "gpt-5.4", true);
        stats.record_api_call(true);
        stats.record_turn("gpt-5.4", usage, true);
        stats.record_tool_call("read",
                               true,
                               core::session::SessionStats::estimate_payload_tokens(R"({"path":"src/main.cpp"})"),
                               core::session::SessionStats::estimate_payload_tokens("file contents"),
                               300,
                               core::session::SessionStats::estimate_completion_cost_micro_usd(
                                   "gpt-5.4", 300, true));

        *mock_history = "";
        ctx.text = "/usage";
        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("[Usage]"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Tokens: input 1.2k"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("[By Model]"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("gpt-5.4"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("[By Tool]"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("read"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("$0.003"));

        *mock_history = "";
        ctx.text = "/toolcost";
        REQUIRE(executor.try_execute(ctx.text, ctx) == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("[Usage]"));

        stats.reset();
        budget.reset_session();
    }

    SECTION("/mcp add preserves quoted commands, args, and env values") {
        auto captured_server = std::make_shared<std::optional<core::config::McpServerConfig>>();
        auto captured_scope = std::make_shared<std::optional<core::config::SettingsScope>>();
        ctx.add_mcp_server_fn = [captured_server, captured_scope](
                                    const core::config::McpServerConfig& server,
                                    core::config::SettingsScope scope) {
            *captured_server = server;
            *captured_scope = scope;
            return CommandOperationResult{.ok = true, .message = "saved"};
        };
        ctx.list_mcp_servers_fn = [captured_server]() {
            if (captured_server->has_value()) {
                return std::vector<core::config::McpServerConfig>{captured_server->value()};
            }
            return std::vector<core::config::McpServerConfig>{};
        };

        *mock_history = "";
        ctx.text =
            "/mcp add --global --env \"API_KEY=foo bar\" docs stdio "
            "\"/Applications/My Server.app/Contents/MacOS/server\" "
            "\"--root=/tmp/my dir\"";
        const bool handled = executor.try_execute(ctx.text, ctx);

        REQUIRE(handled == true);
        REQUIRE(captured_server->has_value());
        REQUIRE(captured_scope->has_value());
        CHECK(*captured_scope == core::config::SettingsScope::User);
        CHECK(captured_server->value().name == "docs");
        CHECK(captured_server->value().transport == "stdio");
        CHECK(captured_server->value().command
              == "/Applications/My Server.app/Contents/MacOS/server");
        REQUIRE(captured_server->value().env.size() == 1);
        CHECK(captured_server->value().env.front() == "API_KEY=foo bar");
        REQUIRE(captured_server->value().args.size() == 1);
        CHECK(captured_server->value().args.front() == "--root=/tmp/my dir");
    }

    SECTION("/mcp add preserves Windows-style backslashes in quoted values") {
        auto captured_server = std::make_shared<std::optional<core::config::McpServerConfig>>();
        ctx.add_mcp_server_fn = [captured_server](
                                    const core::config::McpServerConfig& server,
                                    core::config::SettingsScope) {
            *captured_server = server;
            return CommandOperationResult{.ok = true, .message = "saved"};
        };
        ctx.list_mcp_servers_fn = [captured_server]() {
            if (captured_server->has_value()) {
                return std::vector<core::config::McpServerConfig>{captured_server->value()};
            }
            return std::vector<core::config::McpServerConfig>{};
        };

        *mock_history = "";
        ctx.text =
            R"(/mcp add --env "API_KEY=C:\tmp\x" docs stdio "C:\Program Files\server.exe" "--root=C:\work dir")";
        const bool handled = executor.try_execute(ctx.text, ctx);

        REQUIRE(handled == true);
        REQUIRE(captured_server->has_value());
        REQUIRE(captured_server->value().env.size() == 1);
        CHECK(captured_server->value().env.front() == R"(API_KEY=C:\tmp\x)");
        CHECK(captured_server->value().command == R"(C:\Program Files\server.exe)");
        REQUIRE(captured_server->value().args.size() == 1);
        CHECK(captured_server->value().args.front() == R"(--root=C:\work dir)");
    }

    SECTION("/mcp add still supports escaped whitespace without dropping backslashes") {
        auto captured_server = std::make_shared<std::optional<core::config::McpServerConfig>>();
        ctx.add_mcp_server_fn = [captured_server](
                                    const core::config::McpServerConfig& server,
                                    core::config::SettingsScope) {
            *captured_server = server;
            return CommandOperationResult{.ok = true, .message = "saved"};
        };
        ctx.list_mcp_servers_fn = [captured_server]() {
            if (captured_server->has_value()) {
                return std::vector<core::config::McpServerConfig>{captured_server->value()};
            }
            return std::vector<core::config::McpServerConfig>{};
        };

        *mock_history = "";
        ctx.text = R"(/mcp add docs stdio C:\Program\ Files\server.exe --root=C:\tmp\x)";
        const bool handled = executor.try_execute(ctx.text, ctx);

        REQUIRE(handled == true);
        REQUIRE(captured_server->has_value());
        CHECK(captured_server->value().command == R"(C:\Program Files\server.exe)");
        REQUIRE(captured_server->value().args.size() == 1);
        CHECK(captured_server->value().args.front() == R"(--root=C:\tmp\x)");
    }


    SECTION("/mcp login and logout dispatch callbacks") {
        auto login_name = std::make_shared<std::string>();
        auto logout_name = std::make_shared<std::string>();
        ctx.login_mcp_server_fn = [login_name](std::string_view name) {
            *login_name = std::string(name);
            return CommandOperationResult{.ok = true, .message = "logged in"};
        };
        ctx.logout_mcp_server_fn = [logout_name](std::string_view name) {
            *logout_name = std::string(name);
            return CommandOperationResult{.ok = true, .message = "logged out"};
        };
        ctx.list_mcp_servers_fn = []() {
            core::config::McpServerConfig s;
            s.name = "linear";
            s.transport = "http";
            s.url = "https://mcp.linear.app/mcp";
            s.auth = "oauth";
            return std::vector<core::config::McpServerConfig>{s};
        };

        *mock_history = "";
        ctx.text = "/mcp login linear";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(*login_name == "linear");
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("logged in"));

        *mock_history = "";
        ctx.text = "/mcp logout linear";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(*logout_name == "linear");
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("logged out"));
    }

    SECTION("/mcp add http preserves Authorization headers") {
        auto captured_server = std::make_shared<std::optional<core::config::McpServerConfig>>();
        ctx.add_mcp_server_fn = [captured_server](
                                    const core::config::McpServerConfig& server,
                                    core::config::SettingsScope) {
            *captured_server = server;
            return CommandOperationResult{.ok = true, .message = "saved"};
        };
        ctx.list_mcp_servers_fn = [captured_server]() {
            if (captured_server->has_value()) {
                return std::vector<core::config::McpServerConfig>{captured_server->value()};
            }
            return std::vector<core::config::McpServerConfig>{};
        };

        *mock_history = "";
        ctx.text =
            "/mcp add --global --header \"Authorization: Bearer ${LINEAR_API_KEY}\" "
            "linear http https://mcp.linear.app/mcp";
        const bool handled = executor.try_execute(ctx.text, ctx);

        REQUIRE(handled == true);
        REQUIRE(captured_server->has_value());
        CHECK(captured_server->value().name == "linear");
        CHECK(captured_server->value().transport == "http");
        CHECK(captured_server->value().url == "https://mcp.linear.app/mcp");
        REQUIRE(captured_server->value().headers.size() == 1);
        CHECK(captured_server->value().headers.front().first == "Authorization");
        CHECK(captured_server->value().headers.front().second
              == "Bearer ${LINEAR_API_KEY}");
    }

    SECTION("/mcp add reports unterminated quotes") {
        *mock_history = "";
        ctx.list_mcp_servers_fn = []() {
            return std::vector<core::config::McpServerConfig>{};
        };
        ctx.text = "/mcp add docs stdio \"unterminated";

        const bool handled = executor.try_execute(ctx.text, ctx);

        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Unterminated quote"));
    }

    SECTION("/auth command without provider shows usage") {
        *mock_history = "";
        ctx.text = "/auth";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Usage: /auth [provider]"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Available providers:"));
    }

    SECTION("/threads and /sessions dispatch distinct browsers") {
        bool threads_opened = false;
        bool sessions_opened = false;
        ctx.open_threads_picker_fn = [&]() {
            threads_opened = true;
            return true;
        };
        ctx.open_sessions_picker_fn = [&]() {
            sessions_opened = true;
            return true;
        };

        ctx.text = "/threads";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(threads_opened);
        CHECK_FALSE(sessions_opened);

        threads_opened = false;
        ctx.text = "/sessions";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK_FALSE(threads_opened);
        CHECK(sessions_opened);
    }

    SECTION("/auth command without provider opens menu and supports cancel in interactive mode") {
        *mock_history = "";
        ctx.suspend_tui_fn = [](std::function<void()> task) { task(); };
        ctx.text = "/auth";

        std::istringstream fake_input("\n");
        std::ostringstream fake_output;
        auto* old_buf = std::cin.rdbuf(fake_input.rdbuf());
        auto* old_out = std::cout.rdbuf(fake_output.rdbuf());
        const bool handled = executor.try_execute(ctx.text, ctx);
        std::cin.rdbuf(old_buf);
        std::cout.rdbuf(old_out);

        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Authentication cancelled"));
    }

    SECTION("/auth without provider opens TUI picker when open_provider_picker_fn is set") {
        *mock_history = "";
        ctx.suspend_tui_fn = [](std::function<void()> task) { task(); };

        auto picker_providers = std::make_shared<std::vector<std::string>>();
        std::function<void(std::optional<std::string>)> captured_on_select;
        ctx.open_provider_picker_fn = [picker_providers, &captured_on_select](
            std::vector<std::string> providers,
            std::function<void(std::optional<std::string>)> on_select) {
            *picker_providers = providers;
            captured_on_select = on_select;
        };

        ctx.text = "/auth";
        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        // Picker should have been invoked (providers list populated)
        REQUIRE_FALSE(picker_providers->empty());
        // History untouched until user acts
        REQUIRE(mock_history->find("Authentication cancelled") == std::string::npos);

        // Simulate the user pressing Escape (nullopt = cancel)
        REQUIRE(captured_on_select);
        captured_on_select(std::nullopt);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Authentication cancelled"));
    }

    SECTION("/auth command with provider but no interactive TUI shows hint") {
        *mock_history = "";
        ctx.suspend_tui_fn = {};
        ctx.text = "/auth google";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Interactive authentication not supported"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("filo --login <provider>"));
    }

    SECTION("! shell command") {
        *mock_history = "";
        direct_shell_commands->clear();

        ctx.text = "!echo test";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(direct_shell_commands->size() == 1);
        CHECK(direct_shell_commands->back() == "echo test");
        CHECK(mock_history->empty());
    }

    SECTION("Command matching with aliases") {
        ctx.text = "/cls";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);

        *screen_cleared = false;
        // /exit is an alias for /quit; it will call exit(0)
        // We will skip /exit in tests since it calls exit(0) now instead of ox::Application::quit(0)

        ctx.text = "/h";
        *mock_history = "";
        handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("[Filo Commands]"));
    }

    SECTION("Whitespace trimming in command matching") {
        *screen_cleared = false;
        ctx.text = "  /clear  ";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*screen_cleared == true);
    }

    SECTION("/model command") {
        *picker_opened = false;
        ctx.text = "/model";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*picker_opened == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Active: grok"));
    }

    SECTION("/model opens picker when callback handles it") {
        *picker_opened = false;
        ctx.open_model_picker_fn = [picker_opened]() {
            *picker_opened = true;
            return true;
        };

        ctx.text = "/model";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*picker_opened == true);
        REQUIRE(mock_history->find("Active: grok") == std::string::npos);
    }

    SECTION("/model switches provider presets") {
        ctx.text = "/model grok-mini";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*switch_target == "grok-mini");
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Switched to grok-mini"));
    }

    SECTION("/model forwards provider plus model selectors") {
        ctx.text = "/model claude opus";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*switch_target == "claude opus");
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Switched to claude opus"));
    }

    SECTION("/model dash forwards previous-model selector") {
        ctx.text = "/model -";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*switch_target == "-");
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Switched to -"));
    }

    SECTION("/model renders a using-notice as an indication") {
        *mock_history = "";
        ctx.switch_model_fn = [switch_target](std::string_view name) {
            *switch_target = std::string(name);
            return "Using Claude Opus 5.5 · 1M context · from model_defaults.json · /model";
        };
        ctx.text = "/model claude opus";
        REQUIRE(executor.try_execute(ctx.text, ctx) == true);
        REQUIRE(*switch_target == "claude opus");
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring(
            "\xe2\x84\xb9  Using Claude Opus 5.5"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring(
            "from model_defaults.json · /model"));
        REQUIRE(mock_history->find("\xe2\x9c\x97") == std::string::npos);
    }

    SECTION("/profile shows profile status by default") {
        *mock_history = "";
        ctx.text = "/profile";
        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Active profile: work"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Available profiles"));
    }

    SECTION("/profile switches active profile") {
        *mock_history = "";
        *profile_target = "";
        ctx.text = "/profile oss";
        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*profile_target == "oss");
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Switched active profile to 'oss'"));
    }

    SECTION("/effort command reports current effort") {
        *mock_history = "";
        *option_picker_command = "";
        *effort_value = "auto";
        ctx.text = "/effort";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*option_picker_command == "/effort");
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Effort: auto"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Supported: auto, low, medium, high, max"));
    }

    SECTION("/effort opens option picker when callback handles it") {
        *mock_history = "";
        *option_picker_command = "";
        ctx.open_command_option_picker_fn =
            [option_picker_command](std::string_view command_name) {
                *option_picker_command = std::string(command_name);
                return true;
            };
        ctx.text = "/effort";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*option_picker_command == "/effort");
        REQUIRE(mock_history->empty());
    }

    SECTION("/effort status alias reports current effort") {
        *mock_history = "";
        *effort_value = "medium";
        ctx.text = "/effort status";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Effort: medium"));
    }

    SECTION("/effort sets effort level") {
        *mock_history = "";
        *effort_target = "";
        ctx.text = "/effort low";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*effort_target == "low");
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Set effort to low"));
    }

    // The arguments are what follows the command word, wherever it starts:
    // slicing at the name's length read " /effort high" as "t high".
    SECTION("commands read their argument after leading whitespace") {
        *effort_target = "";
        *switch_target = "";
        *profile_target = "";
        *advisor_target = "";
        ctx.text = "  /effort high";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(*effort_target == "high");
        ctx.text = "\t/model openai gpt-4o";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(*switch_target == "openai gpt-4o");
        ctx.text = " /profile work";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(*profile_target == "work");
        ctx.text = " /advisor opus";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(*advisor_target == "opus");
    }

    SECTION("/advisor reports the advisor and the accepted ones") {
        *mock_history = "";
        *option_picker_command = "";
        *advisor_value = "fable";
        ctx.text = "/advisor";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Advisor: fable"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Accepted advisors: fable, opus"));
    }

    SECTION("/advisor opens the option picker when the callback handles it") {
        *mock_history = "";
        *option_picker_command = "";
        ctx.open_command_option_picker_fn =
            [option_picker_command](std::string_view command_name) {
                *option_picker_command = std::string(command_name);
                return true;
            };
        ctx.text = "/advisor";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*option_picker_command == "/advisor");
        REQUIRE(mock_history->empty());
    }

    SECTION("/advisor sets the advisor") {
        *mock_history = "";
        *advisor_target = "";
        ctx.text = "/advisor fable";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*advisor_target == "fable");
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Advisor set to fable"));
    }

    SECTION("/compression opens picker when callback handles it") {
        *mock_history = "";
        *option_picker_command = "";
        ctx.open_command_option_picker_fn =
            [option_picker_command](std::string_view command_name) {
                *option_picker_command = std::string(command_name);
                return true;
            };
        ctx.text = "/compression";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*option_picker_command == "/compression");
        REQUIRE(mock_history->empty());
    }

    SECTION("/compression falls back to status text without picker") {
        *mock_history = "";
        ctx.open_command_option_picker_fn = {};
        *compression_value = "full";
        ctx.text = "/compression";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Compression: full"));
    }

    SECTION("/compression sets mode") {
        *mock_history = "";
        *compression_target = "";
        ctx.text = "/compression ultra";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*compression_target == "ultra");
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Set compression to ultra"));
    }

    SECTION("/compress alias sets compression mode") {
        *mock_history = "";
        *compression_target = "";
        ctx.text = "/compress light";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*compression_target == "light");
    }

    SECTION("/settings opens picker when callback handles it") {
        *settings_picker_opened = false;
        ctx.open_settings_picker_fn = [settings_picker_opened]() {
            *settings_picker_opened = true;
            return true;
        };
        *mock_history = "";

        ctx.text = "/settings";
        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*settings_picker_opened == true);
        REQUIRE(mock_history->empty());
    }

    SECTION("/settings <category> opens the panel on that category") {
        auto opened = std::make_shared<std::string>();
        ctx.open_settings_category_fn = [opened](std::string_view category) {
            *opened = std::string(category);
            return category == "effort";
        };
        *mock_history = "";

        ctx.text = "/settings effort";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(*opened == "effort");
        CHECK(mock_history->empty());

        ctx.text = "/settings nowhere";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK_THAT(*mock_history,
                   Catch::Matchers::ContainsSubstring("no category named `nowhere`"));
    }

    SECTION("/effort defaults opens the effort settings and leaves the session's level") {
        auto opened = std::make_shared<std::string>();
        ctx.open_settings_category_fn = [opened](std::string_view category) {
            *opened = std::string(category);
            return true;
        };
        *mock_history = "";
        *effort_target = "";

        ctx.text = "/effort defaults";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(*opened == "effort");
        CHECK(effort_target->empty());
        CHECK(mock_history->empty());

        // Without a settings panel the command says so instead of setting "defaults".
        ctx.open_settings_category_fn = {};
        ctx.text = "/effort defaults";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(effort_target->empty());
        CHECK_THAT(*mock_history, Catch::Matchers::ContainsSubstring("settings panel"));

        *mock_history = "";
        ctx.text = "/settings effort";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK_THAT(*mock_history, Catch::Matchers::ContainsSubstring("not available"));
    }

    SECTION("/settings falls back to status text when no picker is available") {
        *mock_history = "";
        ctx.open_settings_picker_fn = {};

        ctx.text = "/settings";
        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Effective settings"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Start mode: BUILD"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Default router policy: smart-code"));
    }

    SECTION("/prompts opens picker when callback handles it") {
        auto prompts_picker_opened = std::make_shared<bool>(false);
        ctx.open_prompts_picker_fn = [prompts_picker_opened]() {
            *prompts_picker_opened = true;
            return true;
        };
        *mock_history = "";

        ctx.text = "/prompts";
        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*prompts_picker_opened == true);
        REQUIRE(mock_history->empty());
    }

    SECTION("/prompts falls back to warning when no picker is available") {
        *mock_history = "";
        ctx.open_prompts_picker_fn = {};

        ctx.text = "/prompts";
        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_FALSE(mock_history->empty());
    }

    SECTION("/yolo toggles approval mode") {
        *mock_history = "";
        *yolo_enabled = false;

        ctx.text = "/yolo";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*yolo_enabled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Approval mode set to YOLO"));

        *mock_history = "";
        ctx.text = "/yolo";
        handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*yolo_enabled == false);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Approval mode set to PROMPT"));
    }

    SECTION("/yolo explicit on/off/status and invalid argument") {
        *mock_history = "";
        *yolo_enabled = false;

        ctx.text = "/yolo on";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*yolo_enabled == true);

        *mock_history = "";
        ctx.text = "/yolo status";
        handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Approval mode: YOLO"));

        *mock_history = "";
        ctx.text = "/yolo off";
        handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*yolo_enabled == false);

        *mock_history = "";
        ctx.text = "/yolo maybe";
        handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Unknown /yolo option"));
    }

    SECTION("/yolo cannot disable a command-line override") {
        *mock_history = "";
        ctx.yolo_mode_enabled_fn = []() { return true; };
        ctx.set_yolo_mode_enabled_fn = [](bool) { return true; };

        ctx.text = "/yolo off";
        const bool handled = executor.try_execute(ctx.text, ctx);

        REQUIRE(handled == true);
        REQUIRE_THAT(
            *mock_history,
            Catch::Matchers::ContainsSubstring("enabled on the command line"));
    }

    SECTION("/tools status and list show trust rules") {
        *mock_history = "";
        *yolo_enabled = false;
        tool_rules->clear();
        tool_rules->push_back("files:write");
        tool_rules->push_back("shell:git");

        ctx.text = "/tools";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Approval mode: PROMPT"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("files:write"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("shell:git"));

        *mock_history = "";
        ctx.text = "/tools list";
        handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("[Tool Trust]"));
    }

    SECTION("/tools allow normalizes and adds trust rules") {
        *mock_history = "";
        tool_rules->clear();

        ctx.text = "/tools allow shell git";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(std::find(tool_rules->begin(), tool_rules->end(), "shell:git") != tool_rules->end());
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("added"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("shell:git"));

        *mock_history = "";
        ctx.text = "/tools allow files delete";
        handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(std::find(tool_rules->begin(), tool_rules->end(), "files:delete") != tool_rules->end());
    }

    SECTION("/tools allow key keeps legacy terminal fallback exact") {
        *mock_history = "";
        tool_rules->clear();

        ctx.text = "/tools allow key run_terminal_command";
        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(std::find(tool_rules->begin(), tool_rules->end(), "run_terminal_command")
                != tool_rules->end());
        REQUIRE(std::find(tool_rules->begin(), tool_rules->end(), "shell:*")
                == tool_rules->end());

        REQUIRE_FALSE(core::permissions::session_allow_rule_matches(
            "run_terminal_command",
            "run_terminal_command",
            R"({"command":"git status"})"));
        REQUIRE(core::permissions::session_allow_rule_matches(
            "run_terminal_command",
            "run_terminal_command",
            R"({"working_dir":"/tmp"})"));
    }

    SECTION("/tools remove supports index and clears rules") {
        *mock_history = "";
        tool_rules->clear();
        tool_rules->push_back("shell:git");
        tool_rules->push_back("files:write");

        ctx.text = "/tools remove 1";
        bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(tool_rules->size() == 1);

        *mock_history = "";
        ctx.text = "/tools clear";
        handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(tool_rules->empty());
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("cleared"));
    }

    SECTION("/copy copies the latest assistant output") {
        std::string copied_text;
        ctx.latest_assistant_output_fn = []() {
            return std::string("Latest assistant output");
        };
        ctx.copy_to_clipboard_fn = [&copied_text](std::string_view text) {
            copied_text = std::string(text);
            return std::optional<std::string>{};
        };

        ctx.text = "/copy";
        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(copied_text == "Latest assistant output");
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Copied the latest assistant response"));
    }

    SECTION("/copy response explicitly copies the latest assistant output") {
        std::string copied_text;
        ctx.latest_assistant_output_fn = []() {
            return std::string("Explicit assistant output");
        };
        ctx.copy_to_clipboard_fn = [&copied_text](std::string_view text) {
            copied_text = std::string(text);
            return std::optional<std::string>{};
        };

        ctx.text = "/copy response";
        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(copied_text == "Explicit assistant output");
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Copied the latest assistant response"));
    }

    SECTION("/copy prompt copies the latest user prompt") {
        std::string copied_text;
        auto provider = std::make_shared<NoopProvider>();
        ctx.agent = std::make_shared<core::agent::Agent>(
            provider,
            core::tools::ToolManager::get_instance(),
            test_support::make_workspace_session_context());
        ctx.agent->load_history(
            {
                core::llm::Message{.role = "user", .content = "first prompt"},
                core::llm::Message{.role = "assistant", .content = "first response"},
                core::llm::Message{.role = "user", .content = "latest prompt"},
            },
            "",
            "BUILD");
        ctx.copy_to_clipboard_fn = [&copied_text](std::string_view text) {
            copied_text = std::string(text);
            return std::optional<std::string>{};
        };

        ctx.text = "/copy prompt";
        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(copied_text == "latest prompt");
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Copied the latest user prompt"));
    }

    SECTION("/copy full copies the conversation transcript") {
        std::string copied_text;
        auto provider = std::make_shared<NoopProvider>();
        ctx.agent = std::make_shared<core::agent::Agent>(
            provider,
            core::tools::ToolManager::get_instance(),
            test_support::make_workspace_session_context());
        ctx.agent->load_history(
            {
                core::llm::Message{.role = "user", .content = "Build a thing"},
                core::llm::Message{
                    .role = "user",
                    .content = "[Project Context]\nStructure:\nprivate-file.txt",
                    .name = std::string(core::agent::kRepositoryContextMessageName),
                    .synthetic = true,
                },
                core::llm::Message{
                    .role = "user",
                    .content = "$ cmake --build build\nBuild succeeded.",
                    .synthetic = true,
                },
                core::llm::Message{.role = "assistant", .content = "Built it"},
            },
            "",
            "BUILD");
        ctx.copy_to_clipboard_fn = [&copied_text](std::string_view text) {
            copied_text = std::string(text);
            return std::optional<std::string>{};
        };

        ctx.text = "/copy full";
        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(copied_text, Catch::Matchers::ContainsSubstring("# Filo Conversation Export"));
        REQUIRE_THAT(copied_text, Catch::Matchers::ContainsSubstring("## 1. User"));
        REQUIRE_THAT(copied_text, Catch::Matchers::ContainsSubstring("Build a thing"));
        REQUIRE_THAT(copied_text, Catch::Matchers::ContainsSubstring("## 2. User"));
        REQUIRE_THAT(copied_text,
                     Catch::Matchers::ContainsSubstring("cmake --build build"));
        REQUIRE_THAT(copied_text, Catch::Matchers::ContainsSubstring("## 3. Assistant"));
        REQUIRE_THAT(copied_text, Catch::Matchers::ContainsSubstring("Built it"));
        REQUIRE_THAT(copied_text, Catch::Matchers::ContainsSubstring("- Message count: 3"));
        REQUIRE_THAT(copied_text,
                     !Catch::Matchers::ContainsSubstring("private-file.txt"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Copied the full conversation transcript"));
    }

    SECTION("/copy full treats synthetic-only history as empty") {
        std::string copied_text;
        auto provider = std::make_shared<NoopProvider>();
        ctx.agent = std::make_shared<core::agent::Agent>(
            provider,
            core::tools::ToolManager::get_instance(),
            test_support::make_workspace_session_context());
        ctx.agent->load_history(
            {
                core::llm::Message{
                    .role = "user",
                    .content = "[Project Context]\nStructure:\nprivate-file.txt",
                    .name = std::string(core::agent::kRepositoryContextMessageName),
                    .synthetic = true,
                },
            },
            "",
            "BUILD");
        ctx.copy_to_clipboard_fn = [&copied_text](std::string_view text) {
            copied_text = std::string(text);
            return std::optional<std::string>{};
        };

        ctx.text = "/copy full";
        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        CHECK(copied_text.empty());
        REQUIRE_THAT(*mock_history,
                     Catch::Matchers::ContainsSubstring("No conversation transcript found"));
    }

    SECTION("/copy reports when there is nothing to copy") {
        ctx.latest_assistant_output_fn = []() { return std::string(); };
        ctx.text = "/copy";

        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Nothing to copy yet"));
    }

    SECTION("/copy reports unknown targets") {
        ctx.text = "/copy unknown";

        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Usage: /copy [response|prompt|full]"));
    }

    SECTION("/review requires an active agent") {
        *mock_history = "";
        *review_picker_opened = false;
        ctx.agent = nullptr;
        ctx.text = "/review";

        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("requires an active agent"));
        REQUIRE(*review_picker_opened == false);
    }

    SECTION("/review opens picker when callback is available") {
        *mock_history = "";
        *review_picker_opened = false;
        auto provider = std::make_shared<NoopProvider>();
        ctx.agent = std::make_shared<core::agent::Agent>(
            provider,
            core::tools::ToolManager::get_instance(),
            test_support::make_workspace_session_context());
        ctx.text = "/review";

        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*review_picker_opened == true);
        REQUIRE(mock_history->find("Code review started") == std::string::npos);
    }

    SECTION("/review picker selection dispatches review work asynchronously") {
        *mock_history = "";
        review_activity_events->clear();
        auto provider = std::make_shared<CapturingReviewProvider>();
        ctx.agent = std::make_shared<core::agent::Agent>(
            provider,
            core::tools::ToolManager::get_instance(),
            test_support::make_workspace_session_context());

        std::optional<std::function<void()>> deferred_task;
        ctx.dispatch_async_fn = [&deferred_task](std::function<void()> task) {
            deferred_task = std::move(task);
        };
        ctx.open_review_picker_fn =
            [](std::function<void(std::optional<std::string>)> on_select) {
                on_select(std::string("custom review prompt"));
            };
        ctx.text = "/review";

        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(deferred_task.has_value());
        REQUIRE(provider->requests.empty());

        (*deferred_task)();
        REQUIRE(provider->requests.size() == 1);
        REQUIRE_FALSE(review_activity_events->empty());
        REQUIRE(review_activity_events->front().first == true);
    }

    SECTION("/retry dispatches agent work asynchronously when dispatcher is available") {
        *mock_history = "";
        auto provider = std::make_shared<CapturingReviewProvider>();
        ctx.agent = std::make_shared<core::agent::Agent>(
            provider,
            core::tools::ToolManager::get_instance(),
            test_support::make_workspace_session_context());
        ctx.agent->load_history(
            {core::llm::Message{.role = "user", .content = "retry this prompt"}},
            "",
            "BUILD");

        std::optional<std::function<void()>> deferred_task;
        ctx.dispatch_async_fn = [&deferred_task](std::function<void()> task) {
            deferred_task = std::move(task);
        };
        ctx.text = "/retry";

        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(deferred_task.has_value());
        REQUIRE(provider->requests.empty());

        (*deferred_task)();
        REQUIRE(provider->requests.size() == 1);
        REQUIRE(provider->requests.front().messages.back().content == "retry this prompt");
    }

    SECTION("/review with inline prompt toggles review activity callbacks") {
        *mock_history = "";
        review_activity_events->clear();
        auto provider = std::make_shared<NoopProvider>();
        ctx.agent = std::make_shared<core::agent::Agent>(
            provider,
            core::tools::ToolManager::get_instance(),
            test_support::make_workspace_session_context());
        ctx.text = "/review custom review prompt";

        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(review_activity_events->size() >= 2);
        REQUIRE(review_activity_events->front().first == true);
        REQUIRE(review_activity_events->front().second == "custom review prompt");
        REQUIRE(review_activity_events->back().first == false);
        REQUIRE(review_activity_events->back().second.empty());
    }

    SECTION("/review uncommitted sends the precomputed patch with read-only tools") {
        namespace fs = std::filesystem;
        struct CwdGuard {
            fs::path old;
            ~CwdGuard() {
                std::error_code ec;
                fs::current_path(old, ec);
            }
        } guard{fs::current_path()};

        const fs::path temp_dir =
            fs::temp_directory_path() / std::format("filo-test-review-context-{}", std::rand());
        std::error_code ec;
        fs::remove_all(temp_dir, ec);
        fs::create_directories(temp_dir, ec);
        REQUIRE_FALSE(ec);
        fs::current_path(temp_dir);

        REQUIRE(std::system("git init -q") == 0);
        {
            std::ofstream tracked("tracked.cpp");
            tracked << "int value() { return 1; }\n";
        }
        REQUIRE(std::system("git add tracked.cpp") == 0);
        REQUIRE(std::system(
            "git -c user.name=Filo -c user.email=filo@example.invalid commit -qm initial")
            == 0);
        {
            std::ofstream tracked("tracked.cpp");
            tracked << "int value() { return 2; }\n";
        }

        *mock_history = "";
        review_activity_events->clear();
        auto assistant_output = std::make_shared<std::string>();
        auto assistant_sections = std::make_shared<std::vector<core::llm::DisplaySection>>();
        ctx.append_assistant_sections_fn =
            [assistant_output, assistant_sections](const std::string& text,
                                                   std::vector<core::llm::DisplaySection> sections) {
                *assistant_output += text;
                *assistant_sections = std::move(sections);
            };
        auto provider = std::make_shared<CapturingReviewProvider>();
        ctx.agent = std::make_shared<core::agent::Agent>(
            provider,
            core::tools::ToolManager::get_instance(),
            test_support::make_session_context(core::workspace::WorkspaceSnapshot{
                .primary = temp_dir,
            }));
        ctx.text = "/review uncommitted";

        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(provider->requests.size() == 1);

        const auto& request = provider->requests.front();
        // The reviewer may read the code around the patch, and only read it
        // (this test's tool registry may not hold the read tools at all).
        for (const auto& tool : request.tools) {
            const auto& name = tool.function.name;
            REQUIRE((name == "read" || name == "grep_search" || name == "file_search"));
        }
        REQUIRE(request.effort == core::review::kReviewEffort);
        REQUIRE(request.max_tokens == core::review::kReviewMaxOutputTokens);
        REQUIRE(request.response_format.type != core::llm::ResponseFormat::Type::JsonObject);
        REQUIRE(request.messages.size() >= 2);
        REQUIRE(request.messages.front().role == "system");
        REQUIRE(request.messages.front().content.starts_with(core::review::review_system_prompt()));
        const std::string& prompt = request.messages.back().content;
        REQUIRE_THAT(prompt, Catch::Matchers::ContainsSubstring("The relevant git context is already included"));
        REQUIRE_THAT(prompt, Catch::Matchers::ContainsSubstring("## Git Status"));
        REQUIRE_THAT(prompt, Catch::Matchers::ContainsSubstring("## Diff Stat"));
        REQUIRE_THAT(prompt, Catch::Matchers::ContainsSubstring("## Patch"));
        REQUIRE_THAT(prompt, Catch::Matchers::ContainsSubstring("<git_context>"));
        REQUIRE_THAT(prompt, Catch::Matchers::ContainsSubstring("Read-only tools"));
        const auto review_task_pos = prompt.find("[Review task]");
        REQUIRE(review_task_pos != std::string::npos);
        const std::string prompt_header = prompt.substr(0, review_task_pos);
        REQUIRE_THAT(prompt_header, !Catch::Matchers::ContainsSubstring("Use available tools to inspect"));
        REQUIRE_THAT(*assistant_output, Catch::Matchers::ContainsSubstring("No blocking issues found"));
        // The transcript gets the same report laid out in sections.
        REQUIRE_FALSE(assistant_sections->empty());
        REQUIRE_THAT(assistant_sections->front().markdown,
                     Catch::Matchers::ContainsSubstring("No blocking issues found"));

        fs::current_path(guard.old, ec);
        fs::remove_all(temp_dir, ec);
    }

    SECTION("/review uncommitted includes untracked file contents") {
        namespace fs = std::filesystem;
        struct CwdGuard {
            fs::path old;
            ~CwdGuard() {
                std::error_code ec;
                fs::current_path(old, ec);
            }
        } guard{fs::current_path()};

        const fs::path temp_dir =
            fs::temp_directory_path() / std::format("filo-test-review-{}", std::rand());
        std::error_code ec;
        fs::remove_all(temp_dir, ec);
        fs::create_directories(temp_dir, ec);
        REQUIRE_FALSE(ec);
        fs::current_path(temp_dir);

        REQUIRE(std::system("git init -q") == 0);
        {
            std::ofstream tracked("tracked.txt");
            tracked << "base\n";
        }
        REQUIRE(std::system("git add tracked.txt") == 0);
        REQUIRE(std::system(
            "git -c user.name=Filo -c user.email=filo@example.invalid commit -qm initial")
            == 0);
        {
            std::ofstream untracked("new_feature.cpp");
            untracked << "int answer() { return 42; }\n";
        }

        *mock_history = "";
        review_activity_events->clear();
        auto provider = std::make_shared<CapturingReviewProvider>();
        ctx.agent = std::make_shared<core::agent::Agent>(
            provider,
            core::tools::ToolManager::get_instance(),
            test_support::make_session_context(core::workspace::WorkspaceSnapshot{
                .primary = temp_dir,
            }));
        ctx.text = "/review uncommitted";

        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(provider->requests.size() == 1);

        const auto& request = provider->requests.front();
        REQUIRE(request.effort == core::review::kReviewEffort);
        REQUIRE_FALSE(request.messages.empty());
        const std::string& prompt = request.messages.back().content;
        REQUIRE_THAT(prompt, Catch::Matchers::ContainsSubstring("## Untracked Files"));
        REQUIRE_THAT(prompt, Catch::Matchers::ContainsSubstring("new_feature.cpp"));
        REQUIRE_THAT(prompt, Catch::Matchers::ContainsSubstring("# Untracked file patches"));
        REQUIRE_THAT(prompt, Catch::Matchers::ContainsSubstring("int answer() { return 42; }"));

        fs::current_path(guard.old, ec);
        fs::remove_all(temp_dir, ec);
    }

    SECTION("/review uncommitted works before the first commit") {
        namespace fs = std::filesystem;
        struct CwdGuard {
            fs::path old;
            ~CwdGuard() {
                std::error_code ec;
                fs::current_path(old, ec);
            }
        } guard{fs::current_path()};

        const fs::path temp_dir =
            fs::temp_directory_path() / std::format("filo-test-review-unborn-{}", std::rand());
        std::error_code ec;
        fs::remove_all(temp_dir, ec);
        fs::create_directories(temp_dir, ec);
        REQUIRE_FALSE(ec);
        fs::current_path(temp_dir);

        REQUIRE(std::system("git init -q") == 0);
        {
            std::ofstream staged("initial.cpp");
            staged << "int boot() { return 1; }\n";
        }
        REQUIRE(std::system("git add initial.cpp") == 0);

        *mock_history = "";
        review_activity_events->clear();
        auto provider = std::make_shared<CapturingReviewProvider>();
        ctx.agent = std::make_shared<core::agent::Agent>(
            provider,
            core::tools::ToolManager::get_instance(),
            test_support::make_session_context(core::workspace::WorkspaceSnapshot{
                .primary = temp_dir,
            }));
        ctx.text = "/review uncommitted";

        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(provider->requests.size() == 1);

        const std::string& prompt = provider->requests.front().messages.back().content;
        REQUIRE_THAT(prompt, Catch::Matchers::ContainsSubstring("initial.cpp"));
        REQUIRE_THAT(prompt, Catch::Matchers::ContainsSubstring("int boot() { return 1; }"));
        REQUIRE_THAT(*mock_history, !Catch::Matchers::ContainsSubstring("Could not start review"));

        fs::current_path(guard.old, ec);
        fs::remove_all(temp_dir, ec);
    }

    SECTION("/review reads the session's repository, not the process cwd") {
        // Thread tabs share one process cwd, and /workspace change in any tab
        // moves it. A review must follow the session that asked for it.
        namespace fs = std::filesystem;
        struct CwdGuard {
            fs::path old;
            ~CwdGuard() {
                std::error_code ec;
                fs::current_path(old, ec);
            }
        } guard{fs::current_path()};

        const fs::path base =
            fs::temp_directory_path() / std::format("filo-test-review-tabs-{}", std::rand());
        const fs::path session_repo = base / "session";
        const fs::path cwd_repo = base / "other-tab";
        std::error_code ec;
        fs::remove_all(base, ec);
        fs::create_directories(session_repo, ec);
        fs::create_directories(cwd_repo, ec);
        REQUIRE_FALSE(ec);

        const auto make_dirty_repo = [](const fs::path& repo, std::string_view file,
                                        std::string_view body) {
            const std::string quoted = std::format("'{}'", repo.string());
            REQUIRE(std::system(std::format("git init -q {}", quoted).c_str()) == 0);
            std::ofstream(repo / file) << body;
            REQUIRE(std::system(std::format("git -C {} add .", quoted).c_str()) == 0);
        };
        make_dirty_repo(session_repo, "session_change.cpp", "int session_tab() { return 1; }\n");
        make_dirty_repo(cwd_repo, "other_tab_change.cpp", "int other_tab() { return 2; }\n");
        fs::current_path(cwd_repo);

        *mock_history = "";
        review_activity_events->clear();
        auto provider = std::make_shared<CapturingReviewProvider>();
        ctx.agent = std::make_shared<core::agent::Agent>(
            provider,
            core::tools::ToolManager::get_instance(),
            test_support::make_session_context(core::workspace::WorkspaceSnapshot{
                .primary = session_repo,
            }));
        ctx.text = "/review uncommitted";

        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(provider->requests.size() == 1);

        const std::string& prompt = provider->requests.front().messages.back().content;
        REQUIRE_THAT(prompt, Catch::Matchers::ContainsSubstring("session_change.cpp"));
        REQUIRE_THAT(prompt, !Catch::Matchers::ContainsSubstring("other_tab_change.cpp"));
        REQUIRE_THAT(prompt, !Catch::Matchers::ContainsSubstring("other_tab()"));

        // Leave the directory before deleting it; the guard covers early exits.
        fs::current_path(guard.old, ec);
        fs::remove_all(base, ec);
    }

    SECTION("/review help shows usage without needing an agent") {
        *mock_history = "";
        ctx.agent = nullptr;
        ctx.text = "/review help";

        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Usage: /review"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("base <branch>"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("commit <sha>"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("/review uncommitted"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("/review staged"));
    }

    SECTION("/review rejects unknown dashed flags") {
        *mock_history = "";
        ctx.agent = nullptr;
        ctx.text = "/review --nope";

        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Unknown /review option"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("uncommitted, staged"));
    }

    SECTION("/review accepts the legacy dashed target alias") {
        *mock_history = "";
        ctx.agent = nullptr;
        ctx.text = "/review --uncommitted";

        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring(
            "Review requires an active agent session"));
        REQUIRE(mock_history->find("Unknown /review option") == std::string::npos);
    }

    SECTION("/review validates missing base branch before agent execution") {
        *mock_history = "";
        ctx.agent = nullptr;
        ctx.text = "/review base";

        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Missing branch for base"));
    }

    SECTION("/review uncommitted extra is not a custom prompt") {
        *mock_history = "";
        ctx.agent = nullptr;
        ctx.text = "/review uncommitted extra";

        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Cannot combine custom instructions"));
    }

    SECTION("/export requires an active agent") {
        *mock_history = "";
        ctx.agent = nullptr;
        ctx.text = "/export";

        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("unavailable without an active agent"));
    }

    SECTION("/fork delegates to session fork callback") {
        *mock_history = "";
        *fork_result = {.ok = true, .message = "Forked into thread new22222."};
        ctx.text = "/fork";

        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("✓  Forked into thread new22222"));
    }

    SECTION("/fork reports a refused fork as a failure whatever its wording") {
        *mock_history = "";
        *fork_result = {.ok = false, .message = "Provider cannot run two requests."};
        ctx.text = "/fork";

        REQUIRE(executor.try_execute(ctx.text, ctx));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("✗  Provider cannot run two requests."));
    }

    SECTION("/rewind opens the interactive checkpoint picker") {
        *rewind_picker_opened = false;
        ctx.text = "/rewind";

        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE(*rewind_picker_opened);
    }

    SECTION("/init scaffolds .filo/config.json in the working directory") {
        namespace fs = std::filesystem;
        struct CwdGuard {
            fs::path old;
            ~CwdGuard() {
                std::error_code ec;
                fs::current_path(old, ec);
            }
        } guard{fs::current_path()};

        const fs::path temp_dir =
            fs::temp_directory_path() / std::format("filo-test-init-{}", std::rand());
        std::error_code ec;
        fs::remove_all(temp_dir, ec);
        fs::create_directories(temp_dir, ec);
        REQUIRE_FALSE(ec);

        fs::current_path(temp_dir);
        *mock_history = "";
        ctx.text = "/init";
        const bool handled = executor.try_execute(ctx.text, ctx);

        REQUIRE(handled == true);
        REQUIRE(fs::exists(temp_dir / ".filo" / "config.json"));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Project scaffold ready"));
        std::ifstream in(temp_dir / ".filo" / "config.json");
        REQUIRE(in.good());
        std::stringstream cfg;
        cfg << in.rdbuf();
        REQUIRE_THAT(cfg.str(), Catch::Matchers::ContainsSubstring("\"default_provider\": \"grok\""));

        fs::remove_all(temp_dir, ec);
    }

    SECTION("/init accepts an optional provider argument") {
        namespace fs = std::filesystem;
        struct CwdGuard {
            fs::path old;
            ~CwdGuard() {
                std::error_code ec;
                fs::current_path(old, ec);
            }
        } guard{fs::current_path()};

        const fs::path temp_dir =
            fs::temp_directory_path() / std::format("filo-test-init-provider-{}", std::rand());
        std::error_code ec;
        fs::remove_all(temp_dir, ec);
        fs::create_directories(temp_dir, ec);
        REQUIRE_FALSE(ec);

        fs::current_path(temp_dir);
        *mock_history = "";
        ctx.text = "/init openAi";
        const bool handled = executor.try_execute(ctx.text, ctx);

        REQUIRE(handled == true);
        REQUIRE(fs::exists(temp_dir / ".filo" / "config.json"));
        std::ifstream in(temp_dir / ".filo" / "config.json");
        REQUIRE(in.good());
        std::stringstream cfg;
        cfg << in.rdbuf();
        REQUIRE_THAT(cfg.str(), Catch::Matchers::ContainsSubstring("\"default_provider\": \"openai\""));
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("default_provider: openai"));

        fs::remove_all(temp_dir, ec);
    }

    SECTION("/init rejects invalid provider tokens") {
        *mock_history = "";
        ctx.text = "/init openai!";
        const bool handled = executor.try_execute(ctx.text, ctx);
        REQUIRE(handled == true);
        REQUIRE_THAT(*mock_history, Catch::Matchers::ContainsSubstring("Invalid provider"));
    }

    SECTION("Command registry exposes slash commands for autocomplete") {
        const auto commands = executor.describe_commands();
        REQUIRE_FALSE(commands.empty());

        const auto help_it = std::find_if(commands.begin(), commands.end(), [](const CommandDescriptor& cmd) {
            return cmd.name == "/help";
        });
        REQUIRE(help_it != commands.end());
        REQUIRE(help_it->aliases == std::vector<std::string>{"/?", "/h"});
        REQUIRE_FALSE(help_it->accepts_arguments);

        const auto threads_it = std::find_if(
            commands.begin(), commands.end(),
            [](const CommandDescriptor& cmd) { return cmd.name == "/threads"; });
        const auto sessions_it = std::find_if(
            commands.begin(), commands.end(),
            [](const CommandDescriptor& cmd) { return cmd.name == "/sessions"; });
        REQUIRE(threads_it != commands.end());
        REQUIRE(sessions_it != commands.end());
        CHECK(threads_it->aliases.empty());
        CHECK(sessions_it->aliases.empty());

        const auto model_it = std::find_if(commands.begin(), commands.end(), [](const CommandDescriptor& cmd) {
            return cmd.name == "/model";
        });
        REQUIRE(model_it != commands.end());
        REQUIRE(model_it->accepts_arguments);

        const auto profile_it = std::find_if(commands.begin(), commands.end(), [](const CommandDescriptor& cmd) {
            return cmd.name == "/profile";
        });
        REQUIRE(profile_it != commands.end());
        REQUIRE(profile_it->accepts_arguments);

        const auto compression_it = std::find_if(commands.begin(), commands.end(), [](const CommandDescriptor& cmd) {
            return cmd.name == "/compression";
        });
        REQUIRE(compression_it != commands.end());
        REQUIRE(compression_it->accepts_arguments);
        REQUIRE(compression_it->aliases == std::vector<std::string>{"/compress"});

        const auto settings_it = std::find_if(commands.begin(), commands.end(), [](const CommandDescriptor& cmd) {
            return cmd.name == "/settings";
        });
        REQUIRE(settings_it != commands.end());
        REQUIRE(settings_it->accepts_arguments);

        const auto copy_it = std::find_if(commands.begin(), commands.end(), [](const CommandDescriptor& cmd) {
            return cmd.name == "/copy";
        });
        REQUIRE(copy_it != commands.end());
        REQUIRE(copy_it->accepts_arguments);

        const auto yolo_it = std::find_if(commands.begin(), commands.end(), [](const CommandDescriptor& cmd) {
            return cmd.name == "/yolo";
        });
        REQUIRE(yolo_it != commands.end());
        REQUIRE(yolo_it->accepts_arguments);

        const auto tools_it = std::find_if(commands.begin(), commands.end(), [](const CommandDescriptor& cmd) {
            return cmd.name == "/tools";
        });
        REQUIRE(tools_it != commands.end());
        REQUIRE(tools_it->accepts_arguments);

        const auto auth_it = std::find_if(commands.begin(), commands.end(), [](const CommandDescriptor& cmd) {
            return cmd.name == "/auth";
        });
        REQUIRE(auth_it != commands.end());
        REQUIRE(auth_it->accepts_arguments);

        const auto review_it = std::find_if(commands.begin(), commands.end(), [](const CommandDescriptor& cmd) {
            return cmd.name == "/review";
        });
        REQUIRE(review_it != commands.end());
        REQUIRE(review_it->accepts_arguments);

        const auto export_it = std::find_if(commands.begin(), commands.end(), [](const CommandDescriptor& cmd) {
            return cmd.name == "/export";
        });
        REQUIRE(export_it != commands.end());
        REQUIRE(export_it->accepts_arguments);

        const auto fork_it = std::find_if(commands.begin(), commands.end(), [](const CommandDescriptor& cmd) {
            return cmd.name == "/fork";
        });
        REQUIRE(fork_it != commands.end());
        REQUIRE_FALSE(fork_it->accepts_arguments);

        const auto rewind_it = std::find_if(commands.begin(), commands.end(), [](const CommandDescriptor& cmd) {
            return cmd.name == "/rewind";
        });
        REQUIRE(rewind_it != commands.end());
        REQUIRE(std::ranges::find(rewind_it->aliases, std::string("/checkpoint"))
                != rewind_it->aliases.end());
        REQUIRE_FALSE(rewind_it->accepts_arguments);

        const auto init_it = std::find_if(commands.begin(), commands.end(), [](const CommandDescriptor& cmd) {
            return cmd.name == "/init";
        });
        REQUIRE(init_it != commands.end());
        REQUIRE(init_it->accepts_arguments);

        const auto prompts_it = std::find_if(commands.begin(), commands.end(), [](const CommandDescriptor& cmd) {
            return cmd.name == "/prompts";
        });
        REQUIRE(prompts_it != commands.end());
        REQUIRE_FALSE(prompts_it->accepts_arguments);
    }
}

TEST_CASE("Command completion helpers detect and replace the active slash command", "[commands]") {
    SECTION("Active command is detected while typing") {
        const auto active = find_active_command("/he", 3);
        REQUIRE(active.has_value());
        REQUIRE(active->token == "/he");
        REQUIRE(active->replace_begin == 0);
        REQUIRE(active->replace_end == 3);
    }

    SECTION("Leading whitespace is ignored for command completion") {
        const auto active = find_active_command("   /mo", 6);
        REQUIRE(active.has_value());
        REQUIRE(active->token == "/mo");
        REQUIRE(active->replace_begin == 3);
    }

    SECTION("Command completion stops once the cursor moves into arguments") {
        const auto active = find_active_command("/model grok", std::string_view{"/model grok"}.size());
        REQUIRE_FALSE(active.has_value());
    }

    SECTION("Command completion replaces only the slash token") {
        const auto active = find_active_command("/h", 2);
        REQUIRE(active.has_value());

        const auto completed = apply_command_completion("/h please", *active, "/help");
        REQUIRE(completed.text == "/help please");
        REQUIRE(completed.cursor == 5);
    }
}

TEST_CASE("SteeringCommand and /workspace steering execution", "[commands][steering]") {
    CommandExecutor executor;
    core::context::SteeringPolicy policy;
    std::string last_history;

    CommandContext ctx{
        .append_history_fn = [&](const std::string& text) {
            last_history = text;
        },
        .steering_policy_fn = [&]() {
            return policy;
        },
        .set_steering_policy_fn = [&](core::context::SteeringPolicy new_pol) -> CommandOperationResult {
            policy = std::move(new_pol);
            return {.ok = true, .message = std::format("Steering policy set to {}.", policy.format())};
        },
    };

    SECTION("/steering none disables steering") {
        ctx.text = "/steering none";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(policy.mode == core::context::SteeringMode::None);
        CHECK_THAT(last_history, Catch::Matchers::ContainsSubstring("Steering policy set to none (disabled)"));
    }

    SECTION("/steering default enables default steering") {
        policy.mode = core::context::SteeringMode::None;
        ctx.text = "/steering default";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(policy.mode == core::context::SteeringMode::Default);
        CHECK_THAT(last_history, Catch::Matchers::ContainsSubstring("Steering policy set to default (project root)"));
    }

    SECTION("/steering unload and load specific file") {
        ctx.text = "/steering unload AGENTS.md";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(policy.is_disabled("/path/AGENTS.md", "AGENTS.md"));

        ctx.text = "/steering load AGENTS.md";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK_FALSE(policy.is_disabled("/path/AGENTS.md", "AGENTS.md"));
    }

    SECTION("/workspace steering delegates cleanly") {
        ctx.text = "/workspace steering none";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(policy.mode == core::context::SteeringMode::None);

        ctx.text = "/workspace steering default";
        REQUIRE(executor.try_execute(ctx.text, ctx));
        CHECK(policy.mode == core::context::SteeringMode::Default);
    }
}
