#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/memory/MemoryLocation.hpp"
#include "core/memory/MemorySystem.hpp"
#include "core/portability/ConfigPortability.hpp"
#include "core/session/SessionStore.hpp"
#include "core/tools/BuiltinToolRegistry.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/tools/ToolNames.hpp"
#include "TestEnvironment.hpp"

#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

using Catch::Matchers::ContainsSubstring;
using core::memory::MemoryLocation;

namespace {

namespace fs = std::filesystem;

struct TempDir {
    fs::path path;
    explicit TempDir(const std::string& name)
        : path(fs::temp_directory_path() / name) {
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

/// Chooses the process's memory location for one test, as main() does, and
/// puts the previous one back.
class ScopedProcessMemoryLocation {
public:
    explicit ScopedProcessMemoryLocation(MemoryLocation location)
        : previous_(core::memory::process_memory_location()) {
        core::memory::set_process_memory_location(std::move(location));
    }
    ~ScopedProcessMemoryLocation() { core::memory::set_process_memory_location(previous_); }
    ScopedProcessMemoryLocation(const ScopedProcessMemoryLocation&) = delete;
    ScopedProcessMemoryLocation& operator=(const ScopedProcessMemoryLocation&) = delete;

private:
    MemoryLocation previous_;
};

} // namespace

TEST_CASE("Memory location values parse from --memory and FILO_MEMORY", "[memory][location]") {
    TempDir dir{"filo_memory_location_parse"};

    SECTION("off and none turn memory off, in any case") {
        for (const auto* value : {"off", "none", " OFF "}) {
            const auto location = MemoryLocation::parse(value, "--memory", dir.path);
            REQUIRE(location.has_value());
            CHECK(location->is_off());
            CHECK_FALSE(location->store_path().has_value());
        }
        CHECK(MemoryLocation::parse("none", "--memory", dir.path)->origin() == "--memory=none");
    }

    SECTION("default is the standard store") {
        const test_support::ScopedEnvVar xdg{"XDG_CONFIG_HOME", dir.path.string()};
        const auto location = MemoryLocation::parse("default", "--memory", dir.path);
        REQUIRE(location.has_value());
        CHECK(location->is_default());
        CHECK(location->store_path() == core::memory::MemoryStore::default_path());
        CHECK(location->origin().empty());
    }

    SECTION("a relative file resolves against the launch directory") {
        const auto location = MemoryLocation::parse("stores/blank.json", "--memory", dir.path);
        REQUIRE(location.has_value());
        CHECK(location->store_path() == dir.path / "stores" / "blank.json");
        CHECK(location->origin() == "--memory=stores/blank.json");
    }

    SECTION("./off names a file called off") {
        const auto location = MemoryLocation::parse("./off", "--memory", dir.path);
        REQUIRE(location.has_value());
        CHECK_FALSE(location->is_off());
        CHECK(location->store_path() == dir.path / "off");
    }

    SECTION("~/ is the home directory") {
        const test_support::ScopedEnvVar home{"HOME", dir.path.string()};
        const auto location = MemoryLocation::parse("~/blank.json", "FILO_MEMORY", "/elsewhere");
        REQUIRE(location.has_value());
        CHECK(location->store_path() == dir.path / "blank.json");
    }

    SECTION("a directory holds memory.json") {
        CHECK(MemoryLocation::parse(dir.path.string(), "--memory", "/")->store_path()
              == dir.path / "memory.json");
        // Not created yet: the trailing separator says it is a directory.
        CHECK(MemoryLocation::parse("fresh/", "--memory", dir.path)->store_path()
              == dir.path / "fresh" / "memory.json");
    }

    SECTION("an empty value is refused") {
        const auto location = MemoryLocation::parse("  ", "--memory", dir.path);
        REQUIRE_FALSE(location.has_value());
        CHECK_THAT(location.error(), ContainsSubstring("--memory needs a value"));
    }

    SECTION("something that is not a file is refused") {
        fs::create_directories(dir.path / "taken" / "memory.json");
        const auto location = MemoryLocation::parse("taken", "--memory", dir.path);
        REQUIRE_FALSE(location.has_value());
        CHECK_THAT(location.error(), ContainsSubstring("is not a memory file"));
    }
}

TEST_CASE("The --memory flag wins over FILO_MEMORY, which wins over the default",
          "[memory][location]") {
    TempDir dir{"filo_memory_location_resolve"};
    const auto from_flag = core::memory::resolve_memory_location(
        std::string("off"), "flag-loses.json", dir.path);
    REQUIRE(from_flag.has_value());
    CHECK(from_flag->is_off());
    CHECK(from_flag->origin() == "--memory=off");

    const auto from_env = core::memory::resolve_memory_location(
        std::nullopt, "env.json", dir.path);
    REQUIRE(from_env.has_value());
    CHECK(from_env->store_path() == dir.path / "env.json");
    CHECK(from_env->origin() == "FILO_MEMORY=env.json");

    CHECK(core::memory::resolve_memory_location(std::nullopt, "", dir.path)->is_default());
    CHECK(core::memory::resolve_memory_location(std::nullopt, nullptr, dir.path)->is_default());
    // `--memory=default` overrides FILO_MEMORY back to the standard store.
    CHECK(core::memory::resolve_memory_location(std::string("default"), "off", dir.path)
              ->is_default());
}

TEST_CASE("With memory off, no store is read, written or offered", "[memory][location]") {
    TempDir dir{"filo_memory_location_off"};
    const test_support::ScopedEnvVar xdg{"XDG_CONFIG_HOME", dir.path.string()};
    const ScopedProcessMemoryLocation off{MemoryLocation::off("--memory=off")};

    // Every store built without a path follows the process's choice.
    const core::memory::MemoryStore store;
    REQUIRE(store.is_off());
    const auto context = core::context::make_session_context(
        core::workspace::WorkspaceSnapshot{.primary = dir.path});
    const auto scoped = store.for_context(context);
    CHECK(scoped.is_off());

    const auto state = scoped.load();
    CHECK_FALSE(state.settings.enabled);
    CHECK(state.entries.empty());
    CHECK(state.location.is_off());
    CHECK_FALSE(scoped.load_for_prompt().settings.enabled);
    CHECK(scoped.list(true).empty());

    const auto remembered = scoped.remember("A fact for a blank run.");
    CHECK_FALSE(remembered.ok);
    CHECK_THAT(remembered.message, ContainsSubstring("Memory is off for this run (--memory=off)."));
    std::string error;
    core::memory::MemorySettings settings;
    CHECK_FALSE(store.save_settings(settings, &error));
    CHECK_THAT(error, ContainsSubstring("--memory=off"));
    CHECK_FALSE(scoped.save_markdown(dir.path / "out.md").ok);
    CHECK_FALSE(scoped.import_entries({{.id = "m1", .content = "imported"}}).ok);

    const auto system = core::memory::make_memory_system();
    CHECK(system->semantic_prompt_projection(context).block.empty());

    core::tools::ToolManager tools;
    core::tools::BuiltinToolRegistrationOptions options;
    options.include_instruction_skills = false;
    core::tools::register_builtin_tools(tools, std::move(options));
    CHECK_FALSE(tools.has_tool(std::string(core::tools::names::kMemory)));

    CHECK(core::portability::PortabilityPaths::current().memory_file.empty());

    // The default store was never opened, not even for a lock file.
    const auto default_store = core::memory::MemoryStore::default_path();
    CHECK_FALSE(fs::exists(default_store));
    CHECK_FALSE(fs::exists(default_store.string() + ".lock"));
}

TEST_CASE("A --memory file keeps memories apart from the default store",
          "[memory][location]") {
    TempDir dir{"filo_memory_location_file"};
    const test_support::ScopedEnvVar xdg{"XDG_CONFIG_HOME", (dir.path / "config").string()};
    const auto chosen = dir.path / "blank" / "memory.json";
    const ScopedProcessMemoryLocation file{MemoryLocation::file(chosen, "--memory=blank/")};

    const auto context = core::context::make_session_context(
        core::workspace::WorkspaceSnapshot{.primary = dir.path / "project"});
    const core::memory::MemoryStore store;
    CHECK(store.path() == chosen);
    REQUIRE(store.for_context(context).remember("Lives in the blank store.").ok);

    // A fresh store starts with the default settings: memory on.
    const auto state = store.for_context(context).load();
    CHECK(state.settings.enabled);
    REQUIRE(state.entries.size() == 1);
    CHECK(state.location.origin() == "--memory=blank/");
    CHECK(fs::exists(chosen));
    CHECK_FALSE(fs::exists(core::memory::MemoryStore::default_path()));

    CHECK_THAT(core::memory::make_memory_system()->semantic_prompt_projection(context).block,
               ContainsSubstring("Lives in the blank store."));

    core::tools::ToolManager tools;
    core::tools::BuiltinToolRegistrationOptions options;
    options.include_instruction_skills = false;
    core::tools::register_builtin_tools(tools, std::move(options));
    CHECK(tools.has_tool(std::string(core::tools::names::kMemory)));

    CHECK(core::portability::PortabilityPaths::current().memory_file == chosen);
}

TEST_CASE("A session keeps its memory switches and the store it ran with",
          "[memory][location][session]") {
    using core::session::SessionStore;
    TempDir dir{"filo_memory_location_session"};
    const SessionStore sessions{dir.path};
    // Saved and loaded twice: the first save writes the session, the second
    // amends it, and the memory record must survive both forms.
    const auto round_trip = [&](const core::session::SessionData& data) {
        REQUIRE(sessions.save(data));
        REQUIRE(sessions.save(data));
        return sessions.load_by_id(data.session_id);
    };
    core::session::SessionData data;
    data.session_id = "memory01";
    data.created_at = "2026-01-01T00:00:00Z";
    data.last_active_at = data.created_at;
    core::llm::Message hello;
    hello.role = "user";
    hello.content = "hello";
    data.messages.push_back(hello);
    data.memory = core::session::SessionMemory{
        .policy = {.use_memories = false, .generate_memories = false, .curate_skills = true},
        .store = "/stores/blank/memory.json",
    };

    const auto loaded = round_trip(data);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->memory.has_value());
    CHECK_FALSE(loaded->memory->policy.use_memories);
    CHECK_FALSE(loaded->memory->policy.generate_memories);
    CHECK(loaded->memory->policy.curate_skills);
    CHECK(loaded->memory->store == "/stores/blank/memory.json");

    // Sessions saved before the record keep the defaults and raise no notice.
    data.memory.reset();
    data.session_id = "legacy01";
    const auto legacy = round_trip(data);
    REQUIRE(legacy.has_value());
    CHECK_FALSE(legacy->memory.has_value());
    CHECK_FALSE(SessionStore::memory_store_mismatch_notice(legacy->memory, "off").has_value());
}

TEST_CASE("Resuming with another memory store says how to get the same one back",
          "[memory][location][session]") {
    using core::session::SessionStore;
    const auto saved = [](std::string store) {
        return std::optional<core::session::SessionMemory>{{.policy = {}, .store = std::move(store)}};
    };

    CHECK_FALSE(SessionStore::memory_store_mismatch_notice(saved("/a/memory.json"), "/a/memory.json")
                    .has_value());

    const auto other = SessionStore::memory_store_mismatch_notice(saved("/a/memory.json"), "/b/memory.json");
    REQUIRE(other.has_value());
    CHECK_THAT(*other, ContainsSubstring(
        "This session's memory was /a/memory.json; this run's is /b/memory.json."));
    CHECK_THAT(*other, ContainsSubstring("--memory=/a/memory.json"));

    const auto was_off = SessionStore::memory_store_mismatch_notice(saved("off"), "/b/memory.json");
    REQUIRE(was_off.has_value());
    CHECK_THAT(*was_off, ContainsSubstring("memory was off;"));
    CHECK_THAT(*was_off, ContainsSubstring("--memory=off"));

    const auto now_off = SessionStore::memory_store_mismatch_notice(saved("/a/memory.json"), "off");
    REQUIRE(now_off.has_value());
    CHECK_THAT(*now_off, ContainsSubstring("this run's is off."));
}
