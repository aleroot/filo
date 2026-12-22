#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/agent/MemoryMaintenance.hpp"
#include "core/memory/MemoryStore.hpp"
#include "core/memory/MemorySystem.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/workspace/Workspace.hpp"

#include <chrono>
#include <filesystem>
#include <cstdlib>
#include <format>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using Catch::Matchers::ContainsSubstring;
using core::agent::MaintenanceVerdict;

namespace {

struct TempDir {
    static inline int counter = 0;
    fs::path path;
    explicit TempDir(const std::string& label)
        : path(fs::temp_directory_path() / std::format("{}_{}_{}", label, ::getpid(), counter++)) {
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

core::memory::MemoryEntry entry(std::string id, std::string content, std::string checked = {},
                                std::string source = "agent", std::string scope = "project") {
    return {.id = std::move(id), .content = std::move(content), .scope = std::move(scope),
            .source = std::move(source), .created_at = "2026-10-01T00:00:00Z",
            .updated_at = "2026-10-01T00:00:00Z", .checked_at = std::move(checked)};
}

/// A project with a memory store, and helpers to look entries up.
struct Project {
    TempDir dir{"filo_memory_maintenance"};
    core::memory::MemoryStore shared{dir.path / "memory.json"};
    core::context::SessionContext context = core::context::make_session_context(
        core::workspace::WorkspaceSnapshot{.primary = dir.path},
        core::context::SessionTransport::cli, "f36f6098");
    core::memory::MemoryStore store = shared.for_context(context);

    std::string remember(std::string_view content) const {
        const auto result = store.remember(content, "project", {}, "agent");
        REQUIRE(result.ok);
        return result.entry->id;
    }
    [[nodiscard]] std::vector<core::memory::MemoryEntry> active() const { return store.list(); }
    [[nodiscard]] std::optional<core::memory::MemoryEntry> find(std::string_view id) const {
        for (auto& candidate : store.list(true)) if (candidate.id == id) return candidate;
        return std::nullopt;
    }
    [[nodiscard]] std::optional<core::memory::MemoryEntry> with_content(std::string_view content) const {
        for (auto& candidate : store.list()) if (candidate.content == content) return candidate;
        return std::nullopt;
    }
};

} // namespace

TEST_CASE("Maintenance checks automatic project memories, oldest unchecked first",
          "[memory][maintenance]") {
    const auto now = std::chrono::sys_days{std::chrono::year{2026} / 12 / 6} + std::chrono::hours{12};
    const std::vector<core::memory::MemoryEntry> entries{
        entry("m1", "checked long ago", "2026-11-01T00:00:00Z"),
        entry("m2", "never checked"),
        entry("m3", "written by the user", {}, "manual"),
        entry("m4", "imported", {}, "import"),
        entry("m5", "belongs to one session", {}, "agent", "session"),
        entry("m6", "checked earlier", "2026-10-15T00:00:00Z"),
    };
    const auto batch = core::agent::select_maintenance_batch(entries, now, 10, false);
    REQUIRE(batch.size() == 3);
    CHECK(batch[0].id == "m2");
    CHECK(batch[1].id == "m6");
    CHECK(batch[2].id == "m1");
    CHECK(core::agent::select_maintenance_batch(entries, now, 1, false).size() == 1);

    // A project checked within the interval waits, unless asked explicitly.
    auto recent = entries;
    recent[0].checked_at = "2026-12-06T05:00:00Z";
    CHECK(core::agent::select_maintenance_batch(recent, now, 10, false).empty());
    CHECK(core::agent::select_maintenance_batch(recent, now, 10, true).size() == 3);
}

TEST_CASE("Maintenance verdicts are read from the model's final answer", "[memory][maintenance]") {
    const auto verdicts = core::agent::parse_maintenance_verdicts(
        "Checked all three.\n```json\n"
        R"([{"id":"m1","action":"keep","reason":"ok"},)"
        R"({"id":"m2","action":"edit","edits":[{"find":"uncommitted","replace":"committed"}]},)"
        R"({"id":"m3","action":"obsolete","duplicate_of":"m9"},)"
        R"({"id":"m4","action":"update","content":"rewrites are not accepted"},)"
        R"({"action":"archive"},)"
        R"({"id":"m5","action":"archive","reason":"file removed"}])"
        "\n```\nDone.");
    REQUIRE(verdicts.size() == 4);
    CHECK(verdicts[0].action == MaintenanceVerdict::Action::Keep);
    REQUIRE(verdicts[1].edits.size() == 1);
    CHECK(verdicts[1].edits[0].find == "uncommitted");
    CHECK(verdicts[1].edits[0].replace == "committed");
    CHECK(verdicts[2].duplicate_of == "m9");
    CHECK(verdicts[3].id == "m5");
    CHECK(verdicts[3].reason == "file removed");
    CHECK(core::agent::parse_maintenance_verdicts("no json here").empty());
    CHECK(core::agent::parse_maintenance_verdicts("[not json").empty());
    // One broken verdict does not cost the others, nor does a truncated tail.
    const auto salvaged = core::agent::parse_maintenance_verdicts(
        R"([{"id":"m1","action":"keep"},{"id":"m2","action":"edit","edits":unquoted},)"
        R"({"id":"m3","action":"archive","reason":"has } and ] inside"},{"id":"m4","act)");
    REQUIRE(salvaged.size() == 2);
    CHECK(salvaged[0].id == "m1");
    CHECK(salvaged[1].reason == "has } and ] inside");
}

TEST_CASE("Maintenance applies verdicts only to the memories it was shown",
          "[memory][maintenance]") {
    Project project;
    const auto kept = project.remember("Run the suite with ctest.");
    const auto stale = project.remember(
        "The journal reader (2026-12-06, uncommitted) replays 368 sessions in 3.3 s.");
    const auto gone = project.remember("Config lives in src/old/Config.cpp.");
    const auto untouched = project.remember("Not in this batch.");
    const auto changed = project.remember("Will be revised meanwhile, uncommitted.");
    const auto silent = project.remember("The model says nothing about this one.");
    const auto guessed = project.remember("A memory where the model guesses at the text, twice twice.");
    const auto invented = project.remember("Search ranking (uncommitted) uses BM25.");
    const auto gutted = project.remember(
        "Measured: warm search 20-105 ms, first search 1-3.3 s, 10 of 18 prompts ranked the "
        "named conversation in the top three, 27 of 40 compacted sessions recovered.");

    // Maintenance applies outside a conversation (no session id).
    auto store_context = project.context;
    store_context.session_id.clear();
    const auto store = project.shared.for_context(store_context);
    const auto visible = store.list();
    std::vector<core::memory::MemoryEntry> batch;
    for (const auto& candidate : visible) {
        if (candidate.id != untouched) batch.push_back(candidate);
    }
    // Someone revises this memory after the batch was taken.
    REQUIRE(project.store.revise({{changed, "Will be revised meanwhile, uncommitted."}},
                                 "Revised by the user.").ok);

    using Action = MaintenanceVerdict::Action;
    const std::vector<MaintenanceVerdict> verdicts{
        {.id = kept, .action = Action::Keep},
        {.id = stale, .action = Action::Edit,
         .edits = {{"(2026-12-06, uncommitted) ", "(2026-12-06, committed in 2d241b9) "}}},
        {.id = gone, .action = Action::Obsolete, .reason = "src/old is gone"},
        {.id = untouched, .action = Action::Obsolete},  // Not shown: ignored.
        {.id = changed, .action = Action::Edit, .edits = {{", uncommitted", ""}}},
        {.id = guessed, .action = Action::Edit, .edits = {{"twice", "once"}}},  // Ambiguous.
        {.id = invented, .action = Action::Edit, .edits = {{"(uncommitted)", "(committed in abc1234)"}}},
        {.id = gutted, .action = Action::Edit,
         .edits = {{"warm search 20-105 ms, first search 1-3.3 s, 10 of 18 prompts ranked the "
                    "named conversation in the top three, 27 of 40 compacted sessions recovered",
                    "search is fast"}}},
        {.id = kept, .action = Action::Obsolete},  // Second verdict: ignored.
    };
    const auto known_commit = [](std::string_view commit) { return commit == "2d241b9"; };
    const auto outcome = core::agent::apply_maintenance_verdicts(store, batch, visible, verdicts, known_commit);
    CHECK(outcome.kept == 1);
    CHECK(outcome.edited == 1);
    CHECK(outcome.obsolete == std::vector<std::string>{gone});
    // Revised meanwhile, silent, guessed, the invented commit, the gutting.
    CHECK(outcome.unresolved == 5);
    CHECK_THAT(outcome.summary(), ContainsSubstring("1 corrected"));
    CHECK_THAT(outcome.summary(), ContainsSubstring(std::format("obsolete; nothing was removed, check with /memory and forget what you agree with: {}", gone)));

    CHECK_FALSE(project.find(kept)->checked_at.empty());
    CHECK(project.find(stale)->archived);
    // The correction touches only the stale words: the measurement stays.
    const auto corrected = project.with_content(
        "The journal reader (2026-12-06, committed in 2d241b9) replays 368 sessions in 3.3 s.");
    REQUIRE(corrected);
    CHECK_FALSE(corrected->checked_at.empty());
    CHECK(corrected->source == "maintenance");
    // A correction keeps pointing at the conversation the fact came from.
    CHECK(corrected->origin_session_id == "f36f6098");
    // An obsolete verdict removes nothing; it is reported and not asked again.
    CHECK_FALSE(project.find(gone)->archived);
    CHECK_FALSE(project.find(gone)->checked_at.empty());
    CHECK_FALSE(project.find(untouched)->archived);
    CHECK(project.with_content("Revised by the user."));
    CHECK(project.find(silent)->checked_at.empty());
    CHECK_FALSE(project.find(guessed)->archived);
    CHECK_FALSE(project.find(invented)->archived);
    CHECK_FALSE(project.find(gutted)->archived);
}

TEST_CASE("A correction changes only what it names", "[memory][maintenance]") {
    Project project;
    const auto id = project.remember("Use `a  =  1` (aligned) in config; the reader is uncommitted .");
    auto store_context = project.context;
    store_context.session_id.clear();
    const auto store = project.shared.for_context(store_context);
    const auto visible = store.list();
    const std::vector<MaintenanceVerdict> verdicts{
        {.id = id, .action = MaintenanceVerdict::Action::Edit, .edits = {{"is uncommitted", "is committed"}}}};
    const auto outcome = core::agent::apply_maintenance_verdicts(store, visible, visible, verdicts);
    REQUIRE(outcome.edited == 1);
    // Spacing elsewhere in the memory is left exactly as it was.
    CHECK(project.with_content("Use `a  =  1` (aligned) in config; the reader is committed ."));

    // A commit id the model introduces must exist, letters-only ids included.
    const auto other = project.remember("Status: uncommitted.");
    const std::vector<MaintenanceVerdict> invented{
        {.id = other, .action = MaintenanceVerdict::Action::Edit,
         .edits = {{"uncommitted", "committed in abcdefa"}}}};
    const auto none = [](std::string_view) { return false; };
    const auto now_visible = store.list();
    std::vector<core::memory::MemoryEntry> only_other;
    for (const auto& candidate : now_visible) if (candidate.id == other) only_other.push_back(candidate);
    const auto refused = core::agent::apply_maintenance_verdicts(store, only_other, now_visible, invented, none);
    CHECK(refused.unresolved == 1);
    CHECK(refused.edited == 0);
    CHECK(project.with_content("Status: uncommitted."));
}

TEST_CASE("A maintenance correction may keep a long memory long", "[memory][maintenance]") {
    Project project;
    // A memory written before the 1200-byte cap, still mostly true.
    const auto old = project.store.remember("Long fact: " + std::string(2000, 'x'), "project", {}, "manual");
    REQUIRE(old.ok);
    auto store_context = project.context;
    store_context.session_id.clear();
    const auto store = project.shared.for_context(store_context);
    const auto corrected = "Long fact, corrected: " + std::string(2000, 'x');
    // An agent may not save a fact that long; maintenance may correct one in place.
    CHECK_FALSE(store.revise({{old.entry->id, old.entry->content}}, corrected).ok);
    CHECK_FALSE(store.revise({{old.entry->id, old.entry->content}},
                             std::string(2400, 'z'), "maintenance").ok);
    const auto kept_long = store.revise({{old.entry->id, old.entry->content}}, corrected, "maintenance");
    REQUIRE(kept_long.ok);
    CHECK(kept_long.entry->source == "maintenance");
}

TEST_CASE("The maintenance prompt shows each memory with its likely duplicates",
          "[memory][maintenance]") {
    const std::vector<core::memory::MemoryEntry> visible{
        entry("m1", "Session search ranks conversations with BM25 over transcript entries."),
        entry("m2", "CORRECTS m1: session search ranks conversations with BM25, top three entries."),
        entry("m3", "Unrelated: the TUI uses FTXUI."),
    };
    const auto prompt = core::agent::build_maintenance_prompt(
        std::span(visible).first(1), visible, "/home/user/filo");
    CHECK_THAT(prompt, ContainsSubstring("/home/user/filo"));
    CHECK_THAT(prompt, ContainsSubstring("[m1] updated 2026-10-01"));
    CHECK_THAT(prompt, ContainsSubstring("similar [m2]"));
    CHECK_THAT(prompt, !ContainsSubstring("similar [m3]"));
    CHECK_THAT(prompt, ContainsSubstring("\"action\":\"edit\""));
    CHECK_THAT(prompt, ContainsSubstring("duplicate_of"));
    CHECK_THAT(prompt, ContainsSubstring("\"action\":\"obsolete\""));
    CHECK_THAT(prompt, ContainsSubstring("Missing evidence is not evidence of falsehood"));
}

TEST_CASE("The maintenance prompt carries what Filo checked about named files",
          "[memory][maintenance]") {
    TempDir repo("filo_memory_maintenance_git");
    const auto git = [&](const std::string& args) {
        return std::system(std::format("git -C '{}' {} >/dev/null 2>&1", repo.path.string(), args).c_str());
    };
    REQUIRE(git("init -q") == 0);
    (void)git("config user.email t@example.com");
    (void)git("config user.name t");
    fs::create_directories(repo.path / "src");
    std::ofstream(repo.path / "src/Reader.cpp") << "int x;\n";
    std::ofstream(repo.path / "src/Gone.cpp") << "int y;\n";
    REQUIRE(git("add -A") == 0);
    REQUIRE(git("commit -qm init") == 0);
    REQUIRE(git("rm -q src/Gone.cpp") == 0);
    REQUIRE(git("commit -qm remove") == 0);
    std::ofstream(repo.path / "src/Draft.cpp") << "int z;\n";

    const std::vector<core::memory::MemoryEntry> batch{entry(
        "m1", "The reader (src/Reader.cpp) is uncommitted; src/Gone.cpp holds the parser; "
              "src/Draft.cpp is new; src/Never.{hpp,cpp} is planned; "
              "settings live in config.json."),
        entry("m2", "The parser was moved to /elsewhere/Other.cpp.")};
    const auto prompt = core::agent::build_maintenance_prompt(batch, batch, repo.path.string());
    CHECK_THAT(prompt, ContainsSubstring("src/Reader.cpp: exists, last committed"));
    CHECK_THAT(prompt, ContainsSubstring("no uncommitted changes"));
    CHECK_THAT(prompt, ContainsSubstring("src/Gone.cpp: does not exist now (last commit touching it:"));
    CHECK_THAT(prompt, ContainsSubstring("src/Draft.cpp: exists, not committed (untracked)"));
    CHECK_THAT(prompt, ContainsSubstring("src/Never.hpp: not found in this project"));
    CHECK_THAT(prompt, ContainsSubstring("src/Never.cpp: not found in this project"));
    CHECK_THAT(prompt, ContainsSubstring("config.json: not found"));
    CHECK_THAT(prompt, !ContainsSubstring("config.js:"));
    CHECK_THAT(prompt, ContainsSubstring("/elsewhere/Other.cpp: outside the project"));
}

TEST_CASE("The maintenance model is chosen like a subagent's", "[memory][maintenance][settings]") {
    core::config::AppConfig config;
    config.providers["claude"].model = "claude-haiku-5-5";
    const auto resolve_memory_maintainer = [](const core::config::AppConfig& from, std::string_view provider,
                                              std::string_view model) {
        const auto chain = core::agent::memory_maintainer_chain(from, provider, model);
        REQUIRE(chain.first_usable() != nullptr);
        return core::agent::maintainer_selection(*chain.first_usable());
    };
    auto selection = resolve_memory_maintainer(config, "openai", "gpt-6.1-terra");
    CHECK(selection.provider == "openai");
    CHECK(selection.model == "gpt-6.1-terra");

    config.subagents["memory"].model = "gpt-6-luna";
    selection = resolve_memory_maintainer(config, "openai", "gpt-6.1-terra");
    CHECK(selection.provider == "openai");
    CHECK(selection.model == "gpt-6-luna");

    config.subagents["memory"] = {.provider = "claude"};
    selection = resolve_memory_maintainer(config, "openai", "gpt-6.1-terra");
    CHECK(selection.provider == "claude");
    CHECK(selection.model == "claude-haiku-5-5");
    CHECK(selection.effort.empty());

    config.subagents["memory"].reasoning_effort = "high";
    selection = resolve_memory_maintainer(config, "openai", "gpt-6.1-terra");
    CHECK(selection.effort == "high");
}

TEST_CASE("Maintenance is opt-in and its setting persists", "[memory][maintenance][settings]") {
    TempDir dir("filo_memory_maintenance_settings");
    const core::memory::MemoryStore store{dir.path / "memory.json"};
    auto settings = store.settings();
    CHECK_FALSE(settings.maintenance);
    settings.maintenance = true;
    REQUIRE(store.save_settings(settings));
    CHECK(core::memory::MemoryStore{dir.path / "memory.json"}.settings().maintenance);
}

namespace {

/// Answers every request with the same final text and records what it saw.
class VerdictProvider final : public core::llm::LLMProvider {
public:
    struct Shared {
        std::mutex mutex;
        std::vector<core::llm::ChatRequest> requests;
        std::string answer;
    };
    explicit VerdictProvider(std::shared_ptr<Shared> shared) : shared_(std::move(shared)) {}
    void stream_response(const core::llm::ChatRequest& request,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        std::string answer;
        {
            std::lock_guard lock(shared_->mutex);
            shared_->requests.push_back(request);
            answer = shared_->answer;
        }
        callback(core::llm::StreamChunk::make_content(answer));
        callback(core::llm::StreamChunk::make_final());
    }
    [[nodiscard]] std::shared_ptr<core::llm::LLMProvider> fork_for_parallel_request() const override {
        return std::make_shared<VerdictProvider>(shared_);
    }

private:
    std::shared_ptr<Shared> shared_;
};

} // namespace

TEST_CASE("A maintenance run asks a read-only worker and applies its verdicts",
          "[memory][maintenance][agent]") {
    Project project;
    const auto stale = project.remember("The journal reader is uncommitted.");
    const auto kept = project.remember("Run the suite with ctest.");
    auto shared = std::make_shared<VerdictProvider::Shared>();
    shared->answer = std::format(
        R"([{{"id":"{}","action":"edit","edits":[{{"find":" is uncommitted","replace":" is committed"}}]}},{{"id":"{}","action":"keep"}}])",
        stale, kept);
    auto memory = std::make_shared<core::memory::MemorySystem>(project.shared, nullptr);
    auto enabled = project.shared.settings();
    enabled.maintenance = true;
    REQUIRE(project.shared.save_settings(enabled));

    auto run = [&](bool force) {
        return core::agent::run_memory_maintenance({
            .tool_manager = core::tools::ToolManager::get_instance(),
            .session_context = project.context,
            .memory_system = memory,
            .conversation_provider = std::make_shared<VerdictProvider>(shared),
            .conversation_provider_name = "fake",
            .conversation_model = "fake-model",
            .force = force,
        });
    };
    const auto outcome = run(false);
    INFO(outcome.summary());
    REQUIRE(outcome.ran);
    CHECK(outcome.edited == 1);
    CHECK(outcome.kept == 1);
    CHECK(outcome.model == "fake/fake-model");
    CHECK(project.find(stale)->archived);
    CHECK(project.with_content("The journal reader is committed."));
    CHECK_FALSE(project.find(kept)->checked_at.empty());

    REQUIRE_FALSE(shared->requests.empty());
    const auto& request = shared->requests.front();
    // Read-only evidence tools only; nothing that writes files or memories.
    for (const auto& tool : request.tools) {
        INFO(tool.function.name);
        CHECK(tool.function.name != "memory");
        CHECK(tool.function.name != "write_file");
        CHECK(tool.function.name != "apply_patch");
    }
    const auto& prompt = request.messages.back().content;
    CHECK_THAT(prompt, ContainsSubstring(stale));
    CHECK_THAT(prompt, ContainsSubstring("The journal reader is uncommitted."));

    // Just checked: the next idle turn waits, an explicit request does not.
    const auto requests = shared->requests.size();
    CHECK_FALSE(run(false).ran);
    CHECK(shared->requests.size() == requests);
    CHECK(run(true).ran);

    // Switched off, only an explicit request runs it.
    auto settings = project.shared.settings();
    settings.maintenance = false;
    REQUIRE(project.shared.save_settings(settings));
    CHECK_THAT(run(false).skipped, ContainsSubstring("maintenance is off"));
}
