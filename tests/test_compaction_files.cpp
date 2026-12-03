#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "TestSessionContext.hpp"
#include "core/agent/Agent.hpp"
#include "core/agent/CompactionFiles.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/tools/ExecTool.hpp"
#include "core/tools/ReadTool.hpp"
#include "core/tools/WriteFileTool.hpp"

#include <chrono>
#include <filesystem>
#include <algorithm>
#include <format>
#include <functional>
#include <future>
#include <memory>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using Catch::Matchers::ContainsSubstring;
namespace fs = std::filesystem;

namespace {

struct Workspace {
    fs::path root = fs::temp_directory_path()
        / std::format("filo-compaction-files-{}", std::random_device{}());

    // Canonical, as the planner resolves paths (macOS's /var is /private/var).
    Workspace() {
        fs::create_directories(root);
        root = fs::canonical(root);
    }
    ~Workspace() {
        std::error_code ignored;
        fs::remove_all(root, ignored);
    }

    /// Writes @p name, stamped @p age before now so the order is explicit.
    fs::path write(const std::string& name, const std::string& text, std::chrono::seconds age) {
        const auto path = root / name;
        std::ofstream(path, std::ios::binary) << text;
        fs::last_write_time(path, fs::file_time_type::clock::now() - age);
        return path;
    }

    [[nodiscard]] core::context::SessionContext context() const {
        return test_support::make_session_context(
            core::workspace::WorkspaceSnapshot{.primary = root, .enforce = true});
    }
};

/// An assistant message making these calls, with ids call-<first>, ....
core::llm::Message calls(std::vector<std::pair<std::string, std::string>> named_arguments,
                         int first = 0) {
    core::llm::Message message{.role = "assistant"};
    for (auto& [name, arguments] : named_arguments) {
        core::llm::ToolCall call;
        call.id = std::format("call-{}", first + static_cast<int>(message.tool_calls.size()));
        call.function.name = std::move(name);
        call.function.arguments = std::move(arguments);
        message.tool_calls.push_back(std::move(call));
    }
    return message;
}

core::llm::Message result(int id, std::string content = "ok") {
    return {.role = "tool", .content = std::move(content), .tool_call_id = std::format("call-{}", id)};
}

} // namespace

TEST_CASE("The files a loaded conversation used come back most recently modified first",
          "[compaction][compaction-files]") {
    Workspace workspace;
    const auto old_read = workspace.write("old.txt", "old\n", std::chrono::hours{2});
    const auto edited = workspace.write("edited.cpp", "int x;\n", std::chrono::seconds{10});
    const auto read_twice = workspace.write("notes.md", "notes\n", std::chrono::hours{1});

    workspace.write("secret.env", "TOKEN=1\n", std::chrono::seconds{0});
    const std::vector<core::llm::Message> history{
        calls({{"read", R"({"path":"old.txt"})"}, {"read", R"({"path":"notes.md"})"}}),
        result(0), result(1),
        calls({{"write_file", R"({"file_path":"edited.cpp","content":"int x;\n"})"},
               {"grep_search", R"({"pattern":"x","path":"."})"},
               {"read", R"({"path":"gone.txt"})"},
               {"read", R"({"path":"notes.md"})"},
               {"read", R"({"path":"secret.env"})"}},
              2),
        result(2), result(3), result(4), result(5),
        result(6, R"({"error":"Tool call denied by user."})"),
    };

    core::agent::RecentFiles recent;
    recent.reset(history, workspace.context());
    const auto files = recent.by_modification(workspace.context());
    // Searches and directories are not files the work was on; a file that is
    // gone has nothing to show; a file read twice comes back once; a read the
    // user denied is never opened, even though that file is the newest.
    CHECK(files == std::vector<fs::path>{edited, read_twice, old_read});
}

TEST_CASE("A patch counts for every file it touches", "[compaction][compaction-files]") {
    // Codex models edit through apply_patch, whose arguments name a working
    // directory: the files are only in the patch text.
    Workspace workspace;
    const auto updated = workspace.write("lib.rs", "fn a() {}\n", std::chrono::seconds{2});
    const auto added = workspace.write("new.rs", "fn b() {}\n", std::chrono::seconds{1});
    core::llm::ToolCall patch;
    patch.function.name = "apply_patch";
    patch.function.arguments = R"({"patch":"*** Begin Patch\n*** Update File: lib.rs\n@@\n-fn a() {}\n+fn a() { }\n*** Add File: new.rs\n+fn b() {}\n*** End Patch\n"})";

    core::agent::RecentFiles recent;
    recent.note(patch, workspace.context());
    CHECK(recent.by_modification(workspace.context()) == std::vector<fs::path>{added, updated});
    recent.clear();
    CHECK(recent.by_modification(workspace.context()).empty());
}

TEST_CASE("A remembered file is read only where a read is allowed now",
          "[compaction][compaction-files][security]") {
    Workspace workspace;
    Workspace outside;
    fs::create_directories(workspace.root / "dir");
    workspace.write("dir/notes.txt", "inside\n", std::chrono::seconds{0});
    outside.write("notes.txt", "outside secret\n", std::chrono::seconds{0});
    core::llm::ToolCall read;
    read.function.name = "read";
    read.function.arguments = R"({"path":"dir/notes.txt"})";

    core::agent::RecentFiles recent;
    recent.note(read, workspace.context());
    REQUIRE(recent.by_modification(workspace.context())
            == std::vector<fs::path>{workspace.root / "dir" / "notes.txt"});

    // The directory becomes a link out of the workspace after the read.
    fs::remove_all(workspace.root / "dir");
    fs::create_directory_symlink(outside.root, workspace.root / "dir");
    CHECK(recent.by_modification(workspace.context()).empty());
}

TEST_CASE("Recent files are bounded to the most recently used", "[compaction][compaction-files]") {
    Workspace workspace;
    core::agent::RecentFiles recent;
    for (std::size_t i = 0; i <= core::agent::RecentFiles::kCapacity; ++i) {
        workspace.write(std::format("f{}.txt", i), "x\n", std::chrono::seconds{0});
        core::llm::ToolCall read;
        read.function.name = "read";
        read.function.arguments = std::format(R"({{"path":"f{}.txt"}})", i);
        recent.note(read, workspace.context());
    }
    const auto files = recent.by_modification(workspace.context());
    CHECK(files.size() == core::agent::RecentFiles::kCapacity);
    CHECK(std::ranges::find(files, workspace.root / "f0.txt") == files.end());
}

TEST_CASE("Current file contents are shown within the budget, the rest named only",
          "[compaction][compaction-files]") {
    Workspace workspace;
    const auto small = workspace.write("small.cpp", "int main() { return 0; }\n", std::chrono::seconds{1});
    const auto fenced = workspace.write("doc.md", "```cpp\ncode\n```\n", std::chrono::seconds{2});
    const auto large = workspace.write("large.txt", std::string(200, 'x'), std::chrono::seconds{3});
    const auto binary = workspace.write("blob.bin", std::string("a\0b", 3), std::chrono::seconds{4});
    const auto extra = workspace.write("extra.txt", "extra\n", std::chrono::seconds{5});

    // 20 tokens: 60 bytes, which the 200-byte file exceeds.
    const auto section = core::agent::current_files_section(
        {small, fenced, large, binary, extra}, /*max_files=*/4, /*max_file_tokens=*/20, workspace.root);

    CHECK_THAT(section, ContainsSubstring("`small.cpp`:\n```\nint main() { return 0; }\n```"));
    // A fence longer than any in the file keeps its own fences inside.
    CHECK_THAT(section, ContainsSubstring("`doc.md`:\n````\n```cpp\ncode\n```\n````"));
    CHECK_THAT(section, ContainsSubstring("`large.txt`: not included"));
    CHECK_THAT(section, ContainsSubstring("`blob.bin`: not included"));
    CHECK_THAT(section, !ContainsSubstring(std::string(200, 'x')));
    CHECK_THAT(section, !ContainsSubstring("extra.txt"));  // past max_files
}

TEST_CASE("No files, no section", "[compaction][compaction-files]") {
    CHECK(core::agent::current_files_section({}, 5, 5'000, {}).empty());
    CHECK(core::agent::current_files_section({fs::path("/nonexistent/filo/file.txt")}, 5, 5'000, {})
              .empty());
}

namespace {

/// Writes a file through the write_file tool, then answers.
class WritingProvider final : public core::llm::LLMProvider {
public:
    void stream_response(const core::llm::ChatRequest&,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        if (calls_++ == 0) {
            core::llm::ToolCall call;
            call.id = "call-write";
            call.function.name = "write_file";
            call.function.arguments = R"({"file_path":"feature.cpp","content":"int feature() { return 42; }\n"})";
            callback(core::llm::StreamChunk::make_tools({std::move(call)}));
        } else {
            callback(core::llm::StreamChunk::make_content("done"));
        }
        callback(core::llm::StreamChunk::make_final());
    }

private:
    int calls_ = 0;
};

} // namespace

TEST_CASE("A compaction keeps the current text of the files the conversation worked on",
          "[compaction][compaction-files][agent]") {
    Workspace workspace;
    auto& tools = core::tools::ToolManager::get_instance();
    tools.register_tool(std::make_shared<core::tools::WriteFileTool>());
    auto agent = std::make_shared<core::agent::Agent>(
        std::make_shared<WritingProvider>(), tools, workspace.context(), workspace.root / "results");

    // Shared: a turn that outlives a failed wait still has its promise.
    auto done = std::make_shared<std::promise<void>>();
    auto finished = done->get_future();
    agent->send_message("write the feature", [](const std::string&) {},
                        [](const std::string&, const std::string&) {}, [done] { done->set_value(); });
    REQUIRE(finished.wait_for(std::chrono::seconds{5}) == std::future_status::ready);
    // Changed again after the turn: the section shows the file as it is now.
    workspace.write("feature.cpp", "int feature() { return 43; }\n", std::chrono::seconds{0});

    agent->compact_history("The feature returns 42.");

    const auto summary = agent->get_context_summary();
    CHECK_THAT(summary, ContainsSubstring("Current contents of files"));
    CHECK_THAT(summary, ContainsSubstring("`feature.cpp`:\n```\nint feature() { return 43; }\n```"));

    SECTION("a cleared conversation forgets them") {
        agent->clear_history();
        agent->compact_history("Nothing yet.");
        CHECK_THAT(agent->get_context_summary(), !ContainsSubstring("feature.cpp"));
    }
}

#ifdef FILO_ENABLE_JAVASCRIPT
namespace {

/// Answers the first request with one `exec` script, the way a code-mode
/// Codex model works, and later ones with text.
class ScriptProvider final : public core::llm::LLMProvider {
public:
    explicit ScriptProvider(std::string source) : source_(std::move(source)) {}

    void stream_response(const core::llm::ChatRequest&,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        if (calls_++ == 0) {
            core::llm::ToolCall call;
            call.id = "call-exec";
            call.type = "custom";
            call.function.name = "exec";
            call.function.arguments = core::tools::arguments_for_source(source_);
            callback(core::llm::StreamChunk::make_tools({std::move(call)}));
        } else {
            callback(core::llm::StreamChunk::make_content("done"));
        }
        callback(core::llm::StreamChunk::make_final());
    }

private:
    std::string source_;
    int calls_ = 0;
};

} // namespace

TEST_CASE("Files an exec script used are kept like those of direct calls",
          "[compaction][compaction-files][agent][exec]") {
    Workspace workspace;
    workspace.write("read_by_script.txt", "context\n", std::chrono::seconds{5});
    auto& tools = core::tools::ToolManager::get_instance();
    tools.register_tool(std::make_shared<core::tools::WriteFileTool>());
    tools.register_tool(std::make_shared<core::tools::ReadTool>());
    auto agent = std::make_shared<core::agent::Agent>(
        std::make_shared<ScriptProvider>(
            "await tools.read({path: 'read_by_script.txt'});\n"
            "await tools.write_file({file_path: 'written_by_script.cpp', content: 'int s;\\n'});\n"
            "text('ok');\n"),
        tools, workspace.context(), workspace.root / "results");

    // Shared: a turn that outlives a failed wait still has its promise.
    auto done = std::make_shared<std::promise<void>>();
    auto finished = done->get_future();
    agent->send_message("run it", [](const std::string&) {},
                        [](const std::string&, const std::string&) {}, [done] { done->set_value(); });
    REQUIRE(finished.wait_for(std::chrono::seconds{10}) == std::future_status::ready);
    REQUIRE(fs::exists(workspace.root / "written_by_script.cpp"));

    agent->compact_history("The script wrote a file.");

    const auto summary = agent->get_context_summary();
    CHECK_THAT(summary, ContainsSubstring("`written_by_script.cpp`:\n```\nint s;\n```"));
    CHECK_THAT(summary, ContainsSubstring("`read_by_script.txt`:\n```\ncontext\n```"));
}
#endif // FILO_ENABLE_JAVASCRIPT
