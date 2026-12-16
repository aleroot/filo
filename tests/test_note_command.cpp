#include "TestSessionContext.hpp"
#include "core/agent/Agent.hpp"
#include "core/commands/CommandExecutor.hpp"
#include "core/commands/NoteCommand.hpp"
#include "core/context/MentionPathUtils.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/notes/Answers.hpp"
#include "core/notes/NoteStore.hpp"
#include "core/tools/ToolManager.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <atomic>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <random>
#include <unistd.h>

namespace fs = std::filesystem;
using core::commands::NoteRequest;
using core::commands::parse_note_request;
using Catch::Matchers::ContainsSubstring;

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

core::llm::Message message(std::string role, std::string content, bool synthetic = false) {
    core::llm::Message m;
    m.role = std::move(role);
    m.content = std::move(content);
    m.synthetic = synthetic;
    return m;
}

std::vector<core::llm::Message> sample_history() {
    return {
        message("system", "You are Filo."),
        message("user", "How would we add Grok?"),
        message("assistant", "Let me look at the providers."),
        message("assistant", "# Grok adapter\n\nAdd a protocol class."),
        message("user", "[context refresh]", true),
        message("assistant", ""),
        message("user", "And the tests?"),
        message("assistant", "Mock the stream."),
        message("user", "Thanks"),
    };
}

} // namespace

TEST_CASE("Note requests: actions only when the words fit them", "[notes][commands]") {
    CHECK(parse_note_request("").kind == NoteRequest::Kind::Panel);
    CHECK(parse_note_request("  help ").kind == NoteRequest::Kind::Help);
    CHECK(parse_note_request("list").kind == NoteRequest::Kind::List);
    CHECK(parse_note_request("answer").answer == -1);
    CHECK(parse_note_request("answer").kind == NoteRequest::Kind::Answer);
    CHECK(parse_note_request("answer 3").answer == 3);
    CHECK(parse_note_request("answer -2").answer == -2);
    CHECK(parse_note_request("answer -2").kind == NoteRequest::Kind::Answer);
    CHECK(parse_note_request("answer 0").kind == NoteRequest::Kind::Answer);
    CHECK(parse_note_request("answer 0").answer == 0);

    const auto prose = parse_note_request("answer the vendor by Friday");
    CHECK(prose.kind == NoteRequest::Kind::Write);
    CHECK(prose.text == "answer the vendor by Friday");
    CHECK(parse_note_request("list the risks").kind == NoteRequest::Kind::Write);

    const auto whole = parse_note_request("import \"~/My Notes/plan.md\"");
    CHECK(whole.kind == NoteRequest::Kind::Import);
    CHECK_FALSE(whole.open_items);
    REQUIRE(whole.paths.size() == 1);
    CHECK(whole.paths[0].filename() == "plan.md");
    CHECK(whole.paths[0].string().find('~') == std::string::npos);

    const auto items = parse_note_request("import --items ~/vault");
    CHECK(items.open_items);
    REQUIRE(items.paths.size() == 1);
    CHECK(items.paths[0].filename() == "vault");
    CHECK(parse_note_request("import ~/vault --items").open_items);
    CHECK(parse_note_request("import").kind == NoteRequest::Kind::Write);

    CHECK(parse_note_request("line one\nline two").text == "line one\nline two");

    CHECK(parse_note_request("work").kind == NoteRequest::Kind::Work);
    CHECK_FALSE(parse_note_request("work").work.on.has_value());
    CHECK(parse_note_request("work on").work.on == std::optional<bool>(true));
    CHECK(parse_note_request("work off").work.on == std::optional<bool>(false));
    CHECK(parse_note_request("work on").work.until.empty());
    CHECK(parse_note_request("work on the parser").kind == NoteRequest::Kind::Write);

    // An end time.
    CHECK(parse_note_request("work until 07:30").work.until == "07:30");
    CHECK(parse_note_request("work until 07:30").work.on == std::optional<bool>(true));
    CHECK(parse_note_request("work for 6h").work.until == "6h");
    CHECK(parse_note_request("work until").work.until == core::commands::kWorkUntilEndTime);
    CHECK(parse_note_request("work until the client calls").kind == NoteRequest::Kind::Write);
    CHECK(parse_note_request("work for the client on Monday").kind == NoteRequest::Kind::Write);
}

TEST_CASE("Conversation answers: a turn that stopped at a tool call has none", "[notes]") {
    auto thinking = message("assistant", "Let me check the providers.");
    thinking.tool_calls.push_back({});
    const std::vector<core::llm::Message> history{message("user", "Add Grok?"), thinking};
    CHECK(core::notes::conversation_answers(history).empty());
}

TEST_CASE("Conversation answers: one per turn, newest first", "[notes]") {
    const auto history = sample_history();
    const auto answers = core::notes::conversation_answers(history);
    REQUIRE(answers.size() == 2);
    CHECK(answers[0].prompt == "And the tests?");
    CHECK(answers[0].answer == "Mock the stream.");
    CHECK(answers[0].turn == 2);
    // The turn's last text, not the one between its tool calls; the synthetic
    // record and the empty message do not end it.
    CHECK(answers[1].answer == "# Grok adapter\n\nAdd a protocol class.");

    const auto draft = core::notes::answer_note(answers[1], "1b6f6da4");
    CHECK(draft.title == "Grok adapter");
    CHECK(draft.origin == "session 1b6f6da4");
    CHECK(draft.asked == "How would we add Grok?");
    CHECK(draft.source == "answer");
    CHECK(core::notes::answer_note(answers[0], "").title == "And the tests?");
}

TEST_CASE("/note saves text, answers and documents into the project's notebook", "[notes][commands]") {
    const auto root = fs::temp_directory_path()
        / std::format("filo-note-cmd-{}-{}", ::getpid(), std::random_device{}());
    fs::create_directories(root);
    const auto canonical_root = fs::weakly_canonical(root);

    core::commands::CommandExecutor executor;
    auto history = std::make_shared<std::string>();
    bool panel_opened = false;
    core::commands::CommandContext ctx{
        .text = {},
        .clear_input_fn = [] {},
        .append_history_fn = [history](const std::string& text) { *history += text; },
    };
    ctx.agent = std::make_shared<core::agent::Agent>(
        std::make_shared<NoopProvider>(), core::tools::ToolManager::get_instance(),
        test_support::make_session_context(core::workspace::WorkspaceSnapshot{
            .primary = canonical_root, .additional = {}, .enforce = true}));
    ctx.agent->load_history(sample_history(), "", "BUILD");
    const auto store = core::notes::NoteStore::for_workspace(canonical_root);
    const auto run = [&](std::string text) {
        ctx.text = std::move(text);
        return executor.try_execute(ctx.text, ctx);
    };

    SECTION("no arguments open the panel when there is one, else list") {
        ctx.open_notes_panel_fn = [&] { return panel_opened = true; };
        REQUIRE(run("/note"));
        CHECK(panel_opened);
        CHECK(history->empty());

        ctx.open_notes_panel_fn = {};
        REQUIRE(run("/notes"));
        CHECK_THAT(*history, ContainsSubstring("No notes yet"));
    }

    SECTION("text, the latest answer and an earlier one") {
        REQUIRE(run("/note Ask about the quota windows\nwith details"));
        CHECK_THAT(*history, ContainsSubstring("Saved note “Ask about the quota windows”"));
        REQUIRE(run("/note answer"));
        CHECK_THAT(*history, ContainsSubstring("Saved the answer as note “And the tests?”"));
        // 1 the first answer, -2 the one before the latest; 0 names none.
        REQUIRE(run("/note answer 1"));
        CHECK_THAT(*history, ContainsSubstring("Saved the answer as note “Grok adapter”"));
        history->clear();
        REQUIRE(run("/note answer -2"));
        CHECK_THAT(*history, ContainsSubstring("Saved the answer as note “Grok adapter”"));
        REQUIRE(run("/note answer -3"));
        CHECK_THAT(*history, ContainsSubstring("has 2 answers"));
        history->clear();
        REQUIRE(run("/note answer 3"));
        CHECK_THAT(*history, ContainsSubstring("1 to 2 from the first"));
        history->clear();
        REQUIRE(run("/note answer 0"));
        CHECK_THAT(*history, ContainsSubstring("/note answer 0 names none"));

        const auto notes = store.list();
        REQUIRE(notes.has_value());
        REQUIRE(notes->size() == 4);
        CHECK(store.directory() == canonical_root / ".filo" / "notes");
        const auto grok = std::ranges::find(*notes, std::string("Grok adapter"), &core::notes::Note::title);
        REQUIRE(grok != notes->end());
        CHECK(grok->body == "# Grok adapter\n\nAdd a protocol class.");
        CHECK(grok->asked == "How would we add Grok?");

        history->clear();
        REQUIRE(run("/note list"));
        CHECK_THAT(*history, ContainsSubstring("Grok adapter"));
        CHECK_THAT(*history, ContainsSubstring("And the tests?"));
    }

    SECTION("work mode is the app's to switch") {
        REQUIRE(run("/note work on"));
        CHECK_THAT(*history, ContainsSubstring("needs the interactive app"));
        core::commands::WorkModeRequest asked;
        ctx.set_work_mode_fn = [&](core::commands::WorkModeRequest wanted) {
            asked = wanted;
            return core::commands::CommandOperationResult{.ok = true, .message = "Work mode on."};
        };
        REQUIRE(run("/note work on"));
        CHECK(asked.on == std::optional<bool>(true));
        CHECK_THAT(*history, ContainsSubstring("✓  Work mode on."));
        REQUIRE(run("/note work until 7:15"));
        CHECK(asked.until == "7:15");
    }

    SECTION("documents dragged into the prompt arrive as mentions") {
        std::ofstream(root / "My plan.md") << "# Plan\n\nShip it.\n";
        std::ofstream(root / "week.md") << "# Week\n\n- [ ] One\n";
        const auto dropped = core::context::pasted_paths_to_mentions(
            std::format("'{}' {}", (root / "My plan.md").string(), (root / "week.md").string()));
        REQUIRE(dropped.has_value());
        const auto request = parse_note_request("import " + *dropped);
        REQUIRE(request.kind == NoteRequest::Kind::Import);
        REQUIRE(request.paths.size() == 2);
        CHECK(request.paths[0].filename() == "My plan.md");
        REQUIRE(run("/note import " + *dropped));
        CHECK_THAT(*history, ContainsSubstring("Imported note “Plan”"));
        CHECK_THAT(*history, ContainsSubstring("Imported note “Week”"));
    }

    SECTION("a document, and a missing one") {
        std::ofstream(root / "plan.md") << "# Plan\n\n- [ ] Ship the notes panel\n";
        REQUIRE(run("/note import " + (root / "plan.md").string()));
        CHECK_THAT(*history, ContainsSubstring("Imported note “Plan”"));
        REQUIRE(run("/note import --items " + (root / "plan.md").string()));
        CHECK_THAT(*history, ContainsSubstring("Open items from plan.md"));
        REQUIRE(run("/note import " + (root / "nope.md").string()));
        CHECK_THAT(*history, ContainsSubstring("✗"));
    }

    std::error_code ec;
    fs::remove_all(root, ec);
}
