#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/agent/Agent.hpp"
#include "core/agent/HistoryMicrocompaction.hpp"
#include "core/agent/ToolOutputHistory.hpp"
#include "core/agent/ToolResultStore.hpp"
#include "core/agent/TruncatedToolOutput.hpp"
#include "core/context/SteeringLoader.hpp"
#include "core/config/ConfigManager.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/llm/Models.hpp"
#include "core/tools/ExecTool.hpp"
#include "core/tools/Tool.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/utils/JsonUtils.hpp"
#include "core/tools/ToolNames.hpp"
#include "TestSessionContext.hpp"

#include <simdjson.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <format>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::string_view kLargeOutputToolName = "test_large_output_history_tool";
constexpr std::string_view kLargeErrorToolName = "test_large_error_history_tool";

class TempDir final {
public:
    TempDir()
        : path_(std::filesystem::temp_directory_path()
                / std::format(
                    "filo_tool_result_test_{}",
                    std::chrono::steady_clock::now().time_since_epoch().count())) {
        std::filesystem::create_directories(path_);
    }

    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

class LargeOutputTool final : public core::tools::Tool {
public:
    [[nodiscard]] core::tools::ToolDefinition get_definition() const override {
        return {
            .name = std::string(kLargeOutputToolName),
            .title = "Large Output Test Tool",
            .description = "Returns an intentionally large payload for history truncation tests.",
            .parameters = {},
            .annotations = {
                .read_only_hint = true,
                .idempotent_hint = true,
            },
        };
    }

    [[nodiscard]] std::string execute(
        const std::string&,
        const core::context::SessionContext&) override {
        return std::string(R"({"output":")") + std::string(120 * 1024, 'x') + R"("})";
    }
};

class LargeErrorTool final : public core::tools::Tool {
public:
    [[nodiscard]] core::tools::ToolDefinition get_definition() const override {
        return {
            .name = std::string(kLargeErrorToolName),
            .title = "Large Error Test Tool",
            .description = "Returns an intentionally large error payload for truncation tests.",
            .parameters = {},
            .annotations = {
                .read_only_hint = true,
                .idempotent_hint = true,
            },
        };
    }

    [[nodiscard]] std::string execute(
        const std::string&,
        const core::context::SessionContext&) override {
        return std::string(R"({"error":")") + std::string(120 * 1024, 'e') + R"("})";
    }
};

class MediumReadTool final : public core::tools::Tool {
public:
    [[nodiscard]] core::tools::ToolDefinition get_definition() const override {
        return {.name = "read", .title = "Test read", .description = "Returns test content.",
                .parameters = {}, .annotations = {.read_only_hint = true, .idempotent_hint = true}};
    }

    [[nodiscard]] std::string execute(const std::string&,
                                      const core::context::SessionContext&) override {
        return std::string(R"({"content":")") + std::string(6000, 'a') + R"("})";
    }
};

class ScopedCompressionConfig final {
public:
    explicit ScopedCompressionConfig(const std::filesystem::path& root) {
        if (const char* current = std::getenv("XDG_CONFIG_HOME")) previous_ = current;
        std::filesystem::create_directories(root / "config");
        std::filesystem::create_directories(root / ".filo");
        std::ofstream(root / ".filo" / "settings.json") << R"({"context_compression":"ultra"})";
        ::setenv("XDG_CONFIG_HOME", (root / "config").string().c_str(), 1);
        core::config::ConfigManager::get_instance().load(root);
    }
    ~ScopedCompressionConfig() {
        if (previous_) ::setenv("XDG_CONFIG_HOME", previous_->c_str(), 1);
        else ::unsetenv("XDG_CONFIG_HOME");
        core::config::ConfigManager::get_instance().load();
    }
    ScopedCompressionConfig(const ScopedCompressionConfig&) = delete;
    ScopedCompressionConfig& operator=(const ScopedCompressionConfig&) = delete;
private:
    std::optional<std::string> previous_;
};

class ToolThenFinalProvider final : public core::llm::LLMProvider {
public:
    explicit ToolThenFinalProvider(std::string tool_name, std::string arguments = "{}")
        : tool_name_(std::move(tool_name)), arguments_(std::move(arguments)) {}

    void stream_response(
        const core::llm::ChatRequest&,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        ++calls_;
        if (calls_ == 1) {
            core::llm::ToolCall tc;
            tc.index = 0;
            tc.id = "tc-1";
            tc.type = "function";
            tc.function.name = tool_name_;
            tc.function.arguments = arguments_;

            core::llm::StreamChunk chunk;
            chunk.tools = {tc};
            chunk.is_final = true;
            callback(chunk);
            return;
        }

        callback(core::llm::StreamChunk::make_content("final"));
        callback(core::llm::StreamChunk::make_final());
    }

private:
    std::string tool_name_;
    std::string arguments_;
    int calls_ = 0;
};

void send_and_wait(const std::shared_ptr<core::agent::Agent>& agent,
                   std::string_view prompt) {
    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;

    agent->send_message(
        std::string(prompt),
        [](const std::string&) {},
        [](const std::string&, const std::string&) {},
        [&]() {
            {
                std::lock_guard lock(done_mutex);
                done = true;
            }
            done_cv.notify_one();
        });

    std::unique_lock lock(done_mutex);
    REQUIRE(done_cv.wait_for(lock, std::chrono::seconds(5), [&]() { return done; }));
}

[[nodiscard]] std::size_t count_occurrences(std::string_view text, std::string_view needle) {
    std::size_t count = 0;
    std::size_t pos = 0;
    while ((pos = text.find(needle, pos)) != std::string_view::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}

[[nodiscard]] std::string large_grep_output() {
    std::string raw = R"({"matches":[)";
    bool first = true;
    for (int file = 0; file < 8; ++file) {
        for (int line = 0; line < 14; ++line) {
            if (!first) raw += ',';
            first = false;
            raw += R"({"path":"src/module_)";
            raw += std::to_string(file);
            raw += R"(/component.cpp","line":)";
            raw += std::to_string(line + 1);
            raw += R"(,"text":")";
            raw += core::utils::escape_json_string(
                "needle match with useful surrounding source context "
                + std::string(80, static_cast<char>('a' + file)));
            raw += R"("})";
        }
    }
    raw += "]}";
    return raw;
}

[[nodiscard]] std::string large_file_search_output() {
    std::string raw = R"({"files":[)";
    for (int i = 0; i < 180; ++i) {
        if (i > 0) raw += ',';
        raw += '"';
        raw += core::utils::escape_json_string(
            "/workspace/src/feature_" + std::to_string(i % 12)
            + "/very_long_component_name_" + std::to_string(i) + ".cpp");
        raw += '"';
    }
    raw += "]}";
    return raw;
}

[[nodiscard]] std::string large_list_directory_output() {
    std::string raw = R"({"entries":[)";
    bool first = true;
    for (int i = 0; i < 80; ++i) {
        if (!first) raw += ',';
        first = false;
        raw += R"({"type":"dir","name":")";
        raw += core::utils::escape_json_string("generated_directory_" + std::to_string(i));
        raw += R"("})";
    }
    for (int i = 0; i < 160; ++i) {
        if (!first) raw += ',';
        first = false;
        raw += R"({"type":"file","name":")";
        raw += core::utils::escape_json_string("generated_file_" + std::to_string(i) + ".hpp");
        raw += R"("})";
    }
    raw += "]}";
    return raw;
}

} // namespace

TEST_CASE("ToolOutputHistory leaves compact outputs unchanged", "[agent][tool-history]") {
    const std::string small = R"({"output":"ok"})";
    const std::string clamped = core::agent::tool_output_history::clamp_for_history("read", small);
    CHECK(clamped == small);
}

TEST_CASE("ToolOutputHistory scales limits from a regression-free token budget",
          "[agent][tool-history]") {
    using core::agent::tool_output_history::limits_for_tool;

    CHECK(limits_for_tool("read", 3072).max_chars == 12 * 1024);
    CHECK(limits_for_tool("run_terminal_command", 3072).max_chars == 10 * 1024);
    CHECK(limits_for_tool("read", 1536).max_chars == 6 * 1024);
    CHECK(limits_for_tool("run_terminal_command", 6144).max_chars == 20 * 1024);
    CHECK(limits_for_tool("activate_skill", 1536).max_chars == 2 * 1024 * 1024);
    CHECK(limits_for_tool("read_tool_result", 256).max_chars == 32 * 1024);
    // A fork wait or status carries whole deliveries, whatever the setting.
    CHECK(limits_for_tool("fork", 1536).max_chars == 64 * 1024);
    // Code mode follows the model's truncation policy, not Filo's setting.
    CHECK(limits_for_tool("exec", 1536).max_chars == 48'000);
    CHECK(limits_for_tool("wait", 6144).max_chars == 48'000);
}

TEST_CASE("Code-mode results stay plain text and are cut the way Codex cuts them",
          "[agent][tool-history][codex]") {
    namespace history = core::agent::tool_output_history;
    const auto limits = history::limits_for_tool("exec", 3072);

    // A 22 KB diff, which used to be cut to 8 KB, now reaches the model whole.
    const std::string diff = "Script completed\nWall time 0.1 seconds\nOutput:\n"
        + std::string(22'000, 'd');
    const auto kept = history::prepare_for_history("exec", diff, limits, "full", {});
    CHECK(kept.content == diff);
    CHECK_FALSE(kept.needs_recovery);

    std::string huge;
    for (int line = 0; line < 2'000; ++line) huge += std::format("line {:04} {}\n", line, std::string(40, 'x'));
    const auto cut = history::prepare_for_history("wait", huge, limits, "off", {});
    CHECK(cut.needs_recovery);
    CHECK(cut.plain_text);
    CHECK_THAT(cut.content, Catch::Matchers::StartsWith(std::format(
        "Warning: truncated output (original token count: {})\nTotal output lines: 2000\n\n"
        "line 0000 ", (huge.size() + 3) / 4)));
    CHECK_THAT(cut.content, Catch::Matchers::ContainsSubstring(" tokens truncated…"));
    CHECK_THAT(cut.content, Catch::Matchers::EndsWith("line 1999 " + std::string(40, 'x') + "\n"));
    CHECK_THAT(cut.content, !Catch::Matchers::ContainsSubstring(R"("truncated":true)"));
    CHECK(cut.content.size() < 48'000 + 200);

    core::llm::Message referenced{.content = cut.content};
    core::agent::ToolResultStore::attach_plain_reference(
        referenced, {.reference = "s/call-1.result", .original_bytes = huge.size()});
    CHECK_THAT(referenced.content, Catch::Matchers::EndsWith(std::format(
        "\n\n[The full output ({} bytes) is saved: read_tool_result with reference "
        "\"s/call-1.result\" returns it, paged by offset and limit.]", huge.size())));
}

TEST_CASE("ToolOutputHistory truncates oversized non-error outputs", "[agent][tool-history]") {
    const std::string large = std::string(R"({"output":")") + std::string(80 * 1024, 'a') + R"("})";
    const std::string clamped = core::agent::tool_output_history::clamp_for_history("write_file", large);

    CHECK(clamped.size() < large.size());
    CHECK_THAT(clamped, Catch::Matchers::ContainsSubstring(R"("truncated":true)"));
    CHECK_THAT(clamped, Catch::Matchers::ContainsSubstring(R"("original_chars":)"));
    CHECK_THAT(clamped, Catch::Matchers::ContainsSubstring(R"("digest_fnv1a64":)"));
    CHECK_THAT(clamped, Catch::Matchers::ContainsSubstring(R"("head":)"));
}

namespace {

/// Cuts `raw` the way history does, then rebuilds it the way the transcript does.
std::optional<core::agent::tool_output_history::TruncatedToolOutput> cut_and_reassemble(
    std::string_view tool, std::string_view raw, std::size_t head, std::size_t tail) {
    namespace history = core::agent::tool_output_history;
    const std::string envelope = history::clamp_for_history(
        tool, raw, history::Limits{.max_chars = head + tail, .head_chars = head, .tail_chars = tail});
    REQUIRE(envelope.size() < raw.size());
    return history::reassemble_truncated_output(envelope);
}

bool parses_as_object(std::string_view json) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded{json};
    simdjson::dom::object object;
    return parser.parse(padded).get(object) == simdjson::SUCCESS;
}

} // namespace

TEST_CASE("A truncated result is rebuilt into the tool's own shape",
          "[agent][tool-history][excerpt]") {
    namespace history = core::agent::tool_output_history;

    SECTION("a cut inside a top-level string joins head and tail around a marker") {
        const std::string raw = R"({"output":"first line\n)" + std::string(4000, 'x')
            + R"(\nlast line\n","exit_code":3})";
        const auto rebuilt = cut_and_reassemble("python", raw, 200, 100);
        REQUIRE(rebuilt.has_value());
        REQUIRE(parses_as_object(rebuilt->payload));
        CHECK(rebuilt->original_chars == raw.size());
        CHECK(rebuilt->omitted_chars == raw.size() - 300);
        const auto output = core::utils::json::first_string_field(rebuilt->payload, {"output"});
        REQUIRE(output.has_value());
        CHECK(output->starts_with("first line\n"));
        CHECK(output->ends_with("\nlast line\n"));
        CHECK_THAT(*output, Catch::Matchers::ContainsSubstring("KB omitted"));
        CHECK(core::utils::json::first_int64_field(rebuilt->payload, {"exit_code"}) == 3);
    }

    SECTION("a cut inside a list keeps the whole elements before it and drops the torn one") {
        std::string raw = R"({"matches":[)";
        for (int i = 0; i < 200; ++i) {
            if (i != 0) raw += ',';
            raw += std::format(R"({{"path":"src/file_{}.cpp","line":{},"text":"match"}})", i, i);
        }
        raw += "]}";
        const auto rebuilt = cut_and_reassemble("grep_search", raw, 500, 200);
        REQUIRE(rebuilt.has_value());
        simdjson::dom::parser parser;
        simdjson::padded_string padded{rebuilt->payload};
        simdjson::dom::object object;
        REQUIRE(parser.parse(padded).get(object) == simdjson::SUCCESS);
        simdjson::dom::array matches;
        REQUIRE(object["matches"].get_array().get(matches) == simdjson::SUCCESS);
        CHECK(matches.size() > 0);
        CHECK(matches.size() < 200);
        for (const auto match : matches) {
            std::string_view path;
            CHECK(match["path"].get(path) == simdjson::SUCCESS);
            CHECK(path.find("omitted") == std::string_view::npos);
        }
    }

    SECTION("a cut that splits an escape never leaves half of it") {
        // Every head length lands somewhere different in "\n" and "\u00e9".
        const std::string raw = R"({"content":")" + [] {
            std::string body;
            for (int i = 0; i < 400; ++i) body += R"(ab\n\u00e9\"\\)";
            return body;
        }() + R"("})";
        const auto original = core::utils::json::first_string_field(raw, {"content"});
        REQUIRE(original.has_value());
        int joined = 0;
        int cuts = 0;
        for (std::size_t head = 12; head < 40; ++head) {
            for (std::size_t tail = 20; tail < 40; ++tail) {
                const auto rebuilt = cut_and_reassemble("read", raw, head, tail);
                REQUIRE(rebuilt.has_value());
                const auto content = core::utils::json::first_string_field(rebuilt->payload, {"content"});
                REQUIRE(content.has_value());
                // What follows the marker is the original's own ending,
                // never a stray quote or backslash from a split escape.
                const auto marker_end = content->find(" omitted …]\n");
                REQUIRE(marker_end != std::string::npos);
                const std::string ending = content->substr(marker_end + std::string_view(" omitted …]\n").size());
                INFO("ending: " << ending);
                CHECK(original->ends_with(ending));
                ++cuts;
                if (!ending.empty()) ++joined;
            }
        }
        // A tail that starts inside an escape is still joined, not dropped.
        CHECK(joined == cuts);
    }

    SECTION("plain text comes back as text with the gap marked") {
        const std::string raw = "start\n" + std::string(4000, 'y') + "\nend";
        const auto rebuilt = cut_and_reassemble("run_terminal_command", raw, 100, 50);
        REQUIRE(rebuilt.has_value());
        CHECK(rebuilt->payload.starts_with("start\n"));
        CHECK(rebuilt->payload.ends_with("\nend"));
        CHECK_THAT(rebuilt->payload, Catch::Matchers::ContainsSubstring("omitted"));
    }

    SECTION("anything else is left alone") {
        CHECK_FALSE(history::reassemble_truncated_output(R"({"output":"short"})"));
        CHECK_FALSE(history::reassemble_truncated_output("plain text"));
        CHECK_FALSE(history::reassemble_truncated_output(
            R"({"truncated":true,"head":"{\"a\":1"})"));
    }
}

TEST_CASE("ToolOutputHistory keeps UTF-8 previews valid at byte boundaries",
          "[agent][tool-history]") {
    const std::string box = "\xE2\x94\x80"; // U+2500 BOX DRAWINGS LIGHT HORIZONTAL
    const std::string raw = std::string(R"({"output":")")
        + box + std::string(16, 'x') + box + R"("})";

    const std::string clamped = core::agent::tool_output_history::clamp_for_history(
        "replace", raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 16,
            .head_chars = 12,
            .tail_chars = 4,
        });

    simdjson::dom::parser parser;
    simdjson::padded_string padded{clamped};
    simdjson::dom::object document;
    REQUIRE(parser.parse(padded).get(document) == simdjson::SUCCESS);

    std::string_view head;
    std::string_view tail;
    REQUIRE(document["head"].get(head) == simdjson::SUCCESS);
    REQUIRE(document["tail"].get(tail) == simdjson::SUCCESS);
    CHECK(head == R"({"output":")");
    CHECK(tail == R"("})");
}

TEST_CASE("ToolOutputHistory light-compresses canonical read output", "[agent][tool-history][read]") {
    std::string source;
    for (int i = 0; i < 500; ++i) {
        source += "// filler line " + std::to_string(i) + "\n";
    }
    source += "#include <vector>\n";
    source += "class WidgetController {\n";
    source += "public:\n";
    source += "    void render() const;\n";
    source += "};\n";
    for (int i = 0; i < 500; ++i) {
        source += "int value_" + std::to_string(i) + " = " + std::to_string(i) + ";\n";
    }

    const std::string raw = std::string(R"({"content":")")
        + core::utils::escape_json_string(source)
        + R"("})";

    const std::string compressed = core::agent::tool_output_history::clamp_for_history(
        "read",
        raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 4 * 1024,
            .head_chars = 2 * 1024,
            .tail_chars = 1024,
        },
        "light",
        core::agent::tool_output_history::Context{
            .tool_arguments = R"({"path":"src/widgets/WidgetController.cpp"})",
            .session_id = "light-read-metadata-session",
        });

    CHECK(compressed.size() < raw.size());
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring(R"("compressed":true)"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring(R"("path":"src/widgets/WidgetController.cpp")"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring(R"("original_lines":)"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("[light read summary]"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("Original lines:"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("class WidgetController"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring(R"("digest_fnv1a64":)"));
}

TEST_CASE("ToolOutputHistory light-compresses oversized shell output", "[agent][tool-history]") {
    std::string output;
    for (int i = 0; i < 700; ++i) {
        output += "note line " + std::to_string(i) + "\n";
    }
    output += "ERROR: test_auth_flow failed at assertion 12\n";
    output += "warning: retrying flaky setup\n";
    for (int i = 0; i < 700; ++i) {
        output += "more noise " + std::to_string(i) + "\n";
    }

    const std::string raw = std::string(R"({"output":")")
        + core::utils::escape_json_string(output)
        + R"(","exit_code":1})";

    const std::string compressed = core::agent::tool_output_history::clamp_for_history(
        "run_terminal_command",
        raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 4 * 1024,
            .head_chars = 2 * 1024,
            .tail_chars = 1024,
        },
        "light",
        core::agent::tool_output_history::Context{
            .tool_arguments = R"({"command":"pytest tests/test_auth.py"})",
            .session_id = "light-shell-metadata-session",
        });

    CHECK(compressed.size() < raw.size());
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring(R"("command":"pytest tests/test_auth.py")"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring(R"("original_lines":)"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("[light shell summary]"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("Original lines:"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("ERROR: test_auth_flow failed"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("Exit code: 1"));
}

TEST_CASE("ToolOutputHistory leaves compact search and list outputs unchanged",
          "[agent][tool-history]") {
    const std::string grep = R"({"matches":[{"path":"src/a.cpp","line":7,"text":"needle"}]})";
    const std::string files = R"({"files":["src/a.cpp","src/b.cpp"]})";
    const std::string entries =
        R"({"entries":[{"type":"dir","name":"src"},{"type":"file","name":"README.md"}]})";

    CHECK(core::agent::tool_output_history::clamp_for_history(
        core::tools::names::kGrepSearch,
        grep,
        "full") == grep);
    CHECK(core::agent::tool_output_history::clamp_for_history(
        core::tools::names::kFileSearch,
        files,
        "light") == files);
    CHECK(core::agent::tool_output_history::clamp_for_history(
        core::tools::names::kListDirectory,
        entries,
        "ultra") == entries);
}

TEST_CASE("ToolOutputHistory full mode summarizes oversized grep_search output",
          "[agent][tool-history]") {
    const std::string raw = large_grep_output();
    const std::string compressed = core::agent::tool_output_history::clamp_for_history(
        core::tools::names::kGrepSearch,
        raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 2 * 1024,
            .head_chars = 1200,
            .tail_chars = 512,
        },
        "full");

    CHECK(compressed.size() < raw.size());
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring(R"("compression":"full")"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("[full grep_search summary]"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("Grouped matches:"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("src/module_0/component.cpp"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("needle match with useful"));
    CHECK_THAT(compressed, !Catch::Matchers::ContainsSubstring(R"("head":)"));
}

TEST_CASE("ToolOutputHistory light mode summarizes oversized file_search output",
          "[agent][tool-history]") {
    const std::string raw = large_file_search_output();
    const std::string compressed = core::agent::tool_output_history::clamp_for_history(
        core::tools::names::kFileSearch,
        raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 2 * 1024,
            .head_chars = 1200,
            .tail_chars = 512,
        },
        "light");

    CHECK(compressed.size() < raw.size());
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring(R"("compression":"light")"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("[light file_search summary]"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("Top path groups:"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("feature_"));
}

TEST_CASE("ToolOutputHistory ultra mode summarizes oversized list_directory output",
          "[agent][tool-history]") {
    const std::string raw = large_list_directory_output();
    const std::string compressed = core::agent::tool_output_history::clamp_for_history(
        core::tools::names::kListDirectory,
        raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 2 * 1024,
            .head_chars = 1200,
            .tail_chars = 512,
        },
        "ultra");

    CHECK(compressed.size() < raw.size());
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring(R"("compression":"ultra")"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("[ultra list_directory summary]"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("80 dirs, 160 files"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("Directories:"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("Files:"));
}

TEST_CASE("ToolOutputHistory full mode returns cached stubs for unchanged read output",
          "[agent][tool-history]") {
    std::string source;
    for (int i = 0; i < 120; ++i) {
        source += "int helper_" + std::to_string(i) + "() { return " + std::to_string(i) + "; }\n";
    }
    const std::string raw = std::string(R"({"content":")")
        + core::utils::escape_json_string(source)
        + R"("})";
    const core::agent::tool_output_history::Context ctx{
        .tool_arguments = R"({"path":"src/example.cpp"})",
        .session_id = "full-cache-test-session",
    };

    const auto limits = core::agent::tool_output_history::Limits{
        .max_chars = 8 * 1024,
        .head_chars = 5 * 1024,
        .tail_chars = 3 * 1024,
    };

    const std::string first = core::agent::tool_output_history::clamp_for_history(
        "read",
        raw,
        limits,
        "full",
        ctx);
    const auto second_result = core::agent::tool_output_history::prepare_for_history(
        "read",
        raw,
        limits,
        "full",
        ctx);
    const auto& second = second_result.content;

    CHECK(first == raw);
    CHECK(raw.size() < limits.max_chars);
    CHECK(second_result.needs_recovery);
    CHECK(second.size() < raw.size());
    CHECK_THAT(second, Catch::Matchers::ContainsSubstring(R"("compression":"full")"));
    CHECK_THAT(second, Catch::Matchers::ContainsSubstring("[cached read]"));
    CHECK_THAT(second, Catch::Matchers::ContainsSubstring("src/example.cpp"));
    CHECK_THAT(second, Catch::Matchers::ContainsSubstring("unchanged"));
    CHECK_THAT(second, !Catch::Matchers::ContainsSubstring(R"("ref":)"));
    CHECK_THAT(second, !Catch::Matchers::ContainsSubstring("[cached F"));
}

TEST_CASE("ToolOutputHistory forgets a session's reads once its history lost them",
          "[agent][tool-history][microcompact][regression]") {
    using namespace core::agent::tool_output_history;
    std::string source;
    for (int i = 0; i < 120; ++i) {
        source += "int helper_" + std::to_string(i) + "() { return " + std::to_string(i) + "; }\n";
    }
    const std::string raw = std::string(R"({"content":")")
        + core::utils::escape_json_string(source) + R"("})";
    const Limits limits{.max_chars = 8 * 1024, .head_chars = 5 * 1024, .tail_chars = 3 * 1024};
    const Context mine{.tool_arguments = R"({"path":"src/forget.cpp"})",
                       .session_id = "forget-cached-reads-mine"};
    const Context other{.tool_arguments = R"({"path":"src/forget.cpp"})",
                        .session_id = "forget-cached-reads-other"};

    (void)prepare_for_history("read", raw, limits, "full", mine);
    (void)prepare_for_history("read", raw, limits, "full", other);
    forget_cached_reads("forget-cached-reads-mine");

    // The earlier read is gone from this session's history: the content comes
    // back instead of a stub pointing at it.
    const auto again = prepare_for_history("read", raw, limits, "full", mine);
    CHECK(again.content == raw);
    // Another session's cache is untouched.
    const auto theirs = prepare_for_history("read", raw, limits, "full", other);
    CHECK_THAT(theirs.content, Catch::Matchers::ContainsSubstring("[cached read]"));
}

TEST_CASE("ToolOutputHistory reports recovery for ultra compression and passthrough",
          "[agent][tool-history]") {
    using namespace core::agent::tool_output_history;
    const Limits limits{.max_chars = 12 * 1024, .head_chars = 8 * 1024, .tail_chars = 4 * 1024};
    const std::string raw = std::string(R"({"content":")")
        + std::string(6000, 'a') + R"("})";
    const Context context{.tool_arguments = R"({"path":"example.txt"})",
                          .session_id = "ultra-recovery-test"};
    const auto compact = prepare_for_history("read", raw, limits, "ultra", context);
    REQUIRE(raw.size() < limits.max_chars);
    CHECK(compact.needs_recovery);
    CHECK(compact.content.size() < raw.size());

    const auto unchanged = prepare_for_history("read", raw, limits, "off", context);
    CHECK_FALSE(unchanged.needs_recovery);
    CHECK(unchanged.content == raw);
}

TEST_CASE("ToolOutputHistory full mode keeps explicit line-range reads",
          "[agent][tool-history]") {
    std::string source;
    for (int i = 1; i <= 220; ++i) {
        source += "    case .status" + std::to_string(i)
            + ": return handleStatus" + std::to_string(i) + "();\n";
    }
    // Pad so the JSON envelope crosses the default 12 KiB read clamp, matching
    // the Chat.swift:2820+220 screenshot (12,328-byte payload, 40 bytes over).
    while (source.size() < 12081) {
        source += "    // padding for history clamp reproduction\n";
    }
    const std::string raw = std::string(R"({"content":")")
        + core::utils::escape_json_string(source)
        + R"("})";
    REQUIRE(raw.size() > 12 * 1024);

    const std::string result = core::agent::tool_output_history::clamp_for_history(
        "read",
        raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 12 * 1024,
            .head_chars = 8 * 1024,
            .tail_chars = 4 * 1024,
        },
        "full",
        core::agent::tool_output_history::Context{
            .tool_arguments = R"({"path":"Chat.swift","offset_line":2820,"limit_lines":220})",
            .session_id = "line-range-keeps-source-session",
        });

    CHECK(result == raw);
    CHECK_THAT(result, !Catch::Matchers::ContainsSubstring("[full read summary]"));
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring("handleStatus1()"));
}

TEST_CASE("ToolOutputHistory full mode summarizes oversized first read",
          "[agent][tool-history]") {
    std::string source;
    for (int i = 0; i < 1200; ++i) {
        source += "int oversized_helper_" + std::to_string(i)
            + "() { return " + std::to_string(i) + "; }\n";
    }
    const std::string raw = std::string(R"({"content":")")
        + core::utils::escape_json_string(source)
        + R"("})";

    const std::string first = core::agent::tool_output_history::clamp_for_history(
        "read",
        raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 4 * 1024,
            .head_chars = 2 * 1024,
            .tail_chars = 1024,
        },
        "full",
        core::agent::tool_output_history::Context{
            .tool_arguments = R"({"path":"src/oversized.cpp"})",
            .session_id = "full-oversized-first-read-session",
        });

    CHECK(first.size() < raw.size());
    CHECK_THAT(first, Catch::Matchers::ContainsSubstring(R"("compression":"full")"));
    CHECK_THAT(first, Catch::Matchers::ContainsSubstring("[full read summary]"));
    CHECK_THAT(first, Catch::Matchers::ContainsSubstring("Use read with offset_line/limit_lines"));
    CHECK_THAT(first, Catch::Matchers::ContainsSubstring("int oversized_helper_"));
    CHECK_THAT(first, Catch::Matchers::ContainsSubstring("Tail:"));
}

TEST_CASE("ToolOutputHistory ultra mode summarizes moderately sized first read",
          "[agent][tool-history]") {
    std::string source;
    for (int i = 0; i < 300; ++i) {
        source += "int ultra_helper_" + std::to_string(i)
            + "() { return " + std::to_string(i) + "; }\n";
    }
    const std::string raw = std::string(R"({"content":")")
        + core::utils::escape_json_string(source)
        + R"("})";

    const std::string result = core::agent::tool_output_history::clamp_for_history(
        "read",
        raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 12 * 1024,
            .head_chars = 8 * 1024,
            .tail_chars = 4 * 1024,
        },
        "ultra",
        core::agent::tool_output_history::Context{
            .tool_arguments = R"({"path":"src/ultra.cpp"})",
            .session_id = "ultra-read-file-test-session",
        });

    CHECK(result.size() < raw.size());
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring(R"("compression":"ultra")"));
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring("[full read summary]"));
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring("src/ultra.cpp"));
}

TEST_CASE("ToolOutputHistory full mode never cache-stubs instruction files",
          "[agent][tool-history]") {
    std::string instructions;
    for (int i = 0; i < 160; ++i) {
        instructions += "- Always preserve instruction line " + std::to_string(i) + "\n";
    }
    const std::string raw = std::string(R"({"content":")")
        + core::utils::escape_json_string(instructions)
        + R"("})";
    const core::agent::tool_output_history::Context ctx{
        .tool_arguments = R"({"path":"AGENTS.md"})",
        .session_id = "instruction-cache-test-session",
    };

    const auto limits = core::agent::tool_output_history::Limits{
        .max_chars = 1024,
        .head_chars = 512,
        .tail_chars = 256,
    };

    const std::string first = core::agent::tool_output_history::clamp_for_history(
        "read",
        raw,
        limits,
        "full",
        ctx);
    const std::string second = core::agent::tool_output_history::clamp_for_history(
        "read",
        raw,
        limits,
        "full",
        ctx);

    CHECK(first == raw);
    CHECK(second == raw);
    CHECK_THAT(second, !Catch::Matchers::ContainsSubstring("[cached read]"));
}

/**
 * Every name the steering tables define must be recognized here as well.
 *
 * This file used to keep its own list of instruction filenames, which is how
 * CURSOR.md, COPILOT.md and AGENTS.override.md ended up summarized as ordinary
 * output while the prompt and the read-side guard both treated them as
 * steering. Deriving from the tables makes that divergence impossible; this
 * test makes it loud if a local list is ever reintroduced.
 */
TEST_CASE("ToolOutputHistory treats every steering name as an instruction file",
          "[agent][tool-history]") {
    std::string instructions;
    for (int i = 0; i < 160; ++i) {
        instructions += "- Always preserve instruction line " + std::to_string(i) + "\n";
    }
    const std::string raw = std::string(R"({"content":")")
        + core::utils::escape_json_string(instructions)
        + R"("})";
    const auto limits = core::agent::tool_output_history::Limits{
        .max_chars = 1024,
        .head_chars = 512,
        .tail_chars = 256,
    };

    const auto preserved = [&](std::string_view name) {
        // Context stores string_views, so both payloads have to outlive the
        // call: binding them to temporaries here would leave the compressor
        // reading freed bytes, and the failure would look like a misclassified
        // filename rather than a dangling test.
        const std::string arguments = std::format(R"({{"path":"{}"}})", name);
        // A distinct session per name, so a repeat read can never be mistaken
        // for the cache-stub path this test is asserting against.
        const std::string session = std::format("steering-names-{}", name);
        const auto context = core::agent::tool_output_history::Context{
            .tool_arguments = arguments,
            .session_id = session,
        };
        const auto result = core::agent::tool_output_history::clamp_for_history(
            "read", raw, limits, "full", context);
        INFO("steering name: " << name);
        CHECK(result == raw);
        CHECK_THAT(result, !Catch::Matchers::ContainsSubstring("[cached read]"));
    };

    for (const auto& name : core::context::hierarchical_steering_names()) {
        preserved(name);
    }
    for (const auto& name : core::context::root_steering_names()) {
        preserved(name);
    }
    // The steering directory counts whatever the file inside it is called.
    preserved(".filo/steering/anything.md");
}

TEST_CASE("ToolOutputHistory light mode keeps instruction files exact",
          "[agent][tool-history]") {
    std::string instructions;
    for (int i = 0; i < 220; ++i) {
        instructions += "- Preserve light-mode instruction line " + std::to_string(i) + "\n";
    }
    const std::string raw = std::string(R"({"content":")")
        + core::utils::escape_json_string(instructions)
        + R"("})";

    const std::string result = core::agent::tool_output_history::clamp_for_history(
        "read",
        raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 1024,
            .head_chars = 512,
            .tail_chars = 256,
        },
        "light",
        core::agent::tool_output_history::Context{
            .tool_arguments = R"({"path":".filo/steering/AGENTS.md"})",
            .session_id = "light-instruction-test-session",
        });

    CHECK(result == raw);
}

TEST_CASE("ToolOutputHistory full mode compresses known shell command output",
          "[agent][tool-history]") {
    std::string output;
    output += "On branch main\n";
    output += "Your branch is up to date with 'origin/main'.\n\n";
    output += "Changes not staged for commit:\n";
    output += "  modified:   src/core/agent/ToolOutputHistory.cpp\n";
    for (int i = 0; i < 200; ++i) {
        output += "verbose ignored status detail " + std::to_string(i) + "\n";
    }
    output += "Untracked files:\n";
    output += "  tests/new_test.cpp\n";

    const std::string raw = std::string(R"({"output":")")
        + core::utils::escape_json_string(output)
        + R"(","exit_code":0})";

    const std::string compressed = core::agent::tool_output_history::clamp_for_history(
        "run_terminal_command",
        raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 12 * 1024,
            .head_chars = 7 * 1024,
            .tail_chars = 3 * 1024,
        },
        "full",
        core::agent::tool_output_history::Context{
            .tool_arguments = R"({"command":"git status --short"})",
            .session_id = "full-shell-test-session",
        });

    CHECK(compressed.size() < raw.size());
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring(R"("compression":"full")"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("[full shell context pack]"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("Command family: git-status"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("modified:   src/core/agent/ToolOutputHistory.cpp"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("Untracked files:"));
}

TEST_CASE("ToolOutputHistory ultra mode uses tighter shell context packs",
          "[agent][tool-history]") {
    std::string output;
    for (int i = 0; i < 260; ++i) {
        output += "ERROR: repeated failing test shard " + std::to_string(i) + "\n";
    }
    for (int i = 0; i < 260; ++i) {
        output += "progress line " + std::to_string(i) + "\n";
    }

    const std::string raw = std::string(R"({"output":")")
        + core::utils::escape_json_string(output)
        + R"(","exit_code":0})";

    const std::string compressed = core::agent::tool_output_history::clamp_for_history(
        "run_terminal_command",
        raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 10 * 1024,
            .head_chars = 7 * 1024,
            .tail_chars = 3 * 1024,
        },
        "ultra",
        core::agent::tool_output_history::Context{
            .tool_arguments = R"({"command":"custom-check"})",
            .session_id = "ultra-shell-test-session",
        });

    CHECK(compressed.size() < raw.size());
    CHECK(compressed.size() < 6 * 1024);
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring(R"("compression":"ultra")"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("[full shell context pack]"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("ERROR: repeated failing test shard 0"));
    CHECK_THAT(compressed, !Catch::Matchers::ContainsSubstring("Head:"));
}

TEST_CASE("ToolOutputHistory full mode preserves git status porcelain entries",
          "[agent][tool-history]") {
    std::string output;
    output += "## main...origin/main [ahead 1]\n";
    output += " M README.md\n";
    output += "M  src/core/agent/ToolOutputHistory.cpp\n";
    output += "AM tests/test_tool_output_history.cpp\n";
    output += "?? docs/new-note.md\n";
    for (int i = 0; i < 400; ++i) {
        output += "ignored verbose status line " + std::to_string(i) + "\n";
    }

    const std::string raw = std::string(R"({"output":")")
        + core::utils::escape_json_string(output)
        + R"(","exit_code":0})";

    const std::string compressed = core::agent::tool_output_history::clamp_for_history(
        "run_terminal_command",
        raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 3 * 1024,
            .head_chars = 2 * 1024,
            .tail_chars = 512,
        },
        "full",
        core::agent::tool_output_history::Context{
            .tool_arguments = R"({"command":"git status --short"})",
            .session_id = "full-status-test-session",
        });

    CHECK(compressed.size() < raw.size());
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("## main...origin/main [ahead 1]"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring(" M README.md"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("M  src/core/agent/ToolOutputHistory.cpp"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("AM tests/test_tool_output_history.cpp"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("?? docs/new-note.md"));
}

TEST_CASE("ToolOutputHistory full mode preserves git diff structural lines verbatim",
          "[agent][tool-history]") {
    std::string output;
    output += "diff --git a/src/example.cpp b/src/example.cpp\n";
    output += "index 1111111..2222222 100644\n";
    output += "--- a/src/example.cpp\n";
    output += "+++ b/src/example.cpp\n";
    output += "@@ -10,8 +10,8 @@ bool enabled()\n";
    for (int i = 0; i < 300; ++i) {
        output += " context line " + std::to_string(i) + "\n";
    }
    output += "-    return false;\n";
    output += "+    return true;\n";
    output += "-    return false;\n";
    output += "+    return true;\n";

    const std::string raw = std::string(R"({"output":")")
        + core::utils::escape_json_string(output)
        + R"(","exit_code":0})";

    const std::string compressed = core::agent::tool_output_history::clamp_for_history(
        "run_terminal_command",
        raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 2 * 1024,
            .head_chars = 1024,
            .tail_chars = 512,
        },
        "full",
        core::agent::tool_output_history::Context{
            .tool_arguments = R"({"command":"git diff"})",
            .session_id = "full-diff-test-session",
        });

    CHECK(compressed.size() < raw.size());
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("[full shell context pack]"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("+    return true;"));
    CHECK(count_occurrences(compressed, "+    return true;") == 2);
    CHECK(count_occurrences(compressed, "-    return false;") == 2);
}

TEST_CASE("ToolOutputHistory full mode preserves git diff summary variants",
          "[agent][tool-history]") {
    std::string output;
    output += "M\tREADME.md\n";
    output += "A\tsrc/new_file.cpp\n";
    output += "D\tdocs/old_file.md\n";
    for (int i = 0; i < 400; ++i) {
        output += "ignored summary noise " + std::to_string(i) + "\n";
    }

    const std::string raw = std::string(R"({"output":")")
        + core::utils::escape_json_string(output)
        + R"(","exit_code":0})";

    const std::string compressed = core::agent::tool_output_history::clamp_for_history(
        "run_terminal_command",
        raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 3 * 1024,
            .head_chars = 2 * 1024,
            .tail_chars = 512,
        },
        "full",
        core::agent::tool_output_history::Context{
            .tool_arguments = R"({"command":"git diff --name-status"})",
            .session_id = "full-diff-summary-test-session",
        });

    CHECK(compressed.size() < raw.size());
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring("Command family: git-diff-summary"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring(R"(M\tREADME.md)"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring(R"(A\tsrc/new_file.cpp)"));
    CHECK_THAT(compressed, Catch::Matchers::ContainsSubstring(R"(D\tdocs/old_file.md)"));
}

TEST_CASE("ToolOutputHistory full mode keeps build diagnostics exact when bounded",
          "[agent][tool-history]") {
    std::string output;
    output += "Compiling filo v0.1.0\n";
    output += "error[E0425]: cannot find value `missing_symbol` in this scope\n";
    output += "  --> src/main.rs:42:13\n";
    output += "   |\n";
    output += "42 |     println!(\"{}\", missing_symbol);\n";
    output += "   |                    ^^^^^^^^^^^^^^ not found in this scope\n";

    const std::string raw = std::string(R"({"output":")")
        + core::utils::escape_json_string(output)
        + R"(","exit_code":101})";

    const std::string result = core::agent::tool_output_history::clamp_for_history(
        "run_terminal_command",
        raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 4 * 1024,
            .head_chars = 2 * 1024,
            .tail_chars = 1024,
        },
        "full",
        core::agent::tool_output_history::Context{
            .tool_arguments = R"({"command":"cargo test"})",
            .session_id = "full-build-diagnostics-test-session",
        });

    CHECK(result == raw);
    CHECK_THAT(result, !Catch::Matchers::ContainsSubstring("[full shell context pack]"));
}

TEST_CASE("ToolOutputHistory full mode falls back to verbatim truncation for huge build diagnostics",
          "[agent][tool-history]") {
    std::string output;
    output += "error: failed to compile crate\n";
    output += "  --> src/lib.rs:1:1\n";
    for (int i = 0; i < 700; ++i) {
        output += "diagnostic context line " + std::to_string(i)
            + " with file span src/lib.rs:" + std::to_string(i + 2) + ":7\n";
    }
    output += "final diagnostic: could not compile filo\n";

    const std::string raw = std::string(R"({"output":")")
        + core::utils::escape_json_string(output)
        + R"(","exit_code":101})";

    const std::string result = core::agent::tool_output_history::clamp_for_history(
        "run_terminal_command",
        raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 3 * 1024,
            .head_chars = 2 * 1024,
            .tail_chars = 512,
        },
        "full",
        core::agent::tool_output_history::Context{
            .tool_arguments = R"({"command":"cargo test"})",
            .session_id = "full-build-diagnostics-huge-test-session",
        });

    CHECK(result.size() < raw.size());
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring(R"("truncated":true)"));
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring("error: failed to compile crate"));
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring("final diagnostic"));
    CHECK_THAT(result, !Catch::Matchers::ContainsSubstring("[full shell context pack]"));
}

TEST_CASE("ToolOutputHistory full mode truncates oversized read errors",
          "[agent][tool-history]") {
    const std::string raw = std::string(R"({"error":")")
        + std::string(16 * 1024, 'x')
        + R"("})";

    const std::string result = core::agent::tool_output_history::clamp_for_history(
        "read",
        raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 1024,
            .head_chars = 640,
            .tail_chars = 256,
        },
        "full",
        core::agent::tool_output_history::Context{
            .tool_arguments = R"({"path":"missing.cpp"})",
            .session_id = "full-read-file-error-test-session",
        });

    CHECK(result.size() < raw.size());
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring("Tool output truncated for history"));
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring(R"("tool":"read")"));
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring(R"("digest_fnv1a64":)"));
}

TEST_CASE("ToolOutputHistory preserves error semantics when truncating", "[agent][tool-history]") {
    const std::string large_error = std::string(R"({"error":")") + std::string(80 * 1024, 'z') + R"("})";
    const std::string clamped = core::agent::tool_output_history::clamp_for_history("replace", large_error);

    CHECK(clamped.size() < large_error.size());
    CHECK_THAT(clamped, Catch::Matchers::ContainsSubstring(R"("error":"Tool output truncated for history)"));
    CHECK_THAT(clamped, Catch::Matchers::ContainsSubstring(R"("original_chars":)"));
}

TEST_CASE("ToolOutputHistory packs an oversized web search as verbatim excerpts",
          "[agent][tool-history]") {
    std::string answer = "Intro line.\n";
    for (int i = 0; i < 250; ++i) {
        answer += "filler sentence about nothing " + std::to_string(i) + "\n";
    }
    answer += "prepare_for_history keeps the verbatim citation line.\n";
    for (int i = 250; i < 500; ++i) {
        answer += "filler sentence about nothing " + std::to_string(i) + "\n";
    }
    answer += "Closing line.\n";

    std::string page;
    for (int i = 0; i < 80; ++i) page += "page filler " + std::to_string(i) + "\n";
    page += "exact snippet alpha-quota-77 remains.\n";
    for (int i = 0; i < 80; ++i) page += "page tail " + std::to_string(i) + "\n";

    const std::string long_url = "https://example.com/" + std::string(310, 'x') + "?source=exact";
    std::string raw = std::string(R"({"backend":"test","answer":")")
        + core::utils::escape_json_string(answer) + R"(","results":[)";
    for (int i = 0; i < 6; ++i) {
        if (i != 0) raw += ',';
        raw += R"({"title":"Hit )" + std::to_string(i)
            + R"(","url":")" + (i == 0 ? long_url : "https://example.com/hit-" + std::to_string(i))
            + R"(","snippet":"short","content":")"
            + core::utils::escape_json_string(i == 3 ? page : "brief")
            + "\"}";
    }
    raw += "]}";

    const auto prepared = core::agent::tool_output_history::prepare_for_history(
        "web_search",
        raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 6000,
            .head_chars = 3000,
            .tail_chars = 1500,
        },
        "light",
        core::agent::tool_output_history::Context{
            .tool_arguments = R"({"query":"prepare_for_history alpha-quota"})",
            .session_id = "extract-web",
        });

    using core::agent::tool_output_history::clamp_for_history;
    const core::agent::tool_output_history::Limits limits{6000, 3000, 1500};
    const auto baseline = clamp_for_history("web_search", raw, limits, "off");
    CHECK_THAT(baseline, Catch::Matchers::ContainsSubstring(R"("truncated":true)"));
    CHECK(prepared.content.size() <= baseline.size());

    // A useful excerpt is still rejected if its serialized representation
    // exceeds the preview it would replace.
    const core::agent::tool_output_history::Limits narrow_preview{6000, 32, 32};
    CHECK(clamp_for_history("web_search", raw, narrow_preview, "light")
          == clamp_for_history("web_search", raw, narrow_preview, "off"));

    REQUIRE(raw.size() > 6000);
    CHECK(prepared.needs_recovery);
    CHECK(prepared.content.size() < raw.size());
    CHECK_THAT(prepared.content, Catch::Matchers::ContainsSubstring(R"("compression":"extractive")"));
    CHECK_THAT(prepared.content, Catch::Matchers::ContainsSubstring("not a paraphrase"));
    CHECK_THAT(prepared.content, Catch::Matchers::ContainsSubstring(
        "prepare_for_history keeps the verbatim citation line."));
    CHECK_THAT(prepared.content, Catch::Matchers::ContainsSubstring("exact snippet alpha-quota-77 remains."));
    CHECK_THAT(prepared.content, !Catch::Matchers::ContainsSubstring("filler sentence about nothing 250"));
    const std::string orion_page = std::string(R"({"url":"https://example.com/manual/0","content":")") + std::string(3000, 'x') + "Orion daily quota is V-48291." + std::string(3000, 'y') + "\"}";
    const auto generic = core::agent::tool_output_history::Context{.tool_arguments = R"({"url":"https://example.com/manual/0"})"};
    CHECK(clamp_for_history("fetch_url", orion_page, limits, "light", generic) == clamp_for_history("fetch_url", orion_page, limits, "off", generic));
    auto asked = generic;
    asked.task = "What is the daily quota for Orion?";
    CHECK_THAT(clamp_for_history("fetch_url", orion_page, limits, "light", asked), Catch::Matchers::ContainsSubstring("Orion daily quota is V-48291."));

    CHECK_THAT(prepared.content, Catch::Matchers::ContainsSubstring(long_url));
    CHECK_THAT(prepared.content, Catch::Matchers::ContainsSubstring("Closing line."));
    for (int i = 1; i < 6; ++i) {
        CHECK_THAT(prepared.content, Catch::Matchers::ContainsSubstring(
            "https://example.com/hit-" + std::to_string(i)));
    }

    simdjson::dom::parser parser;
    simdjson::padded_string padded{prepared.content};
    simdjson::dom::element document;
    REQUIRE(parser.parse(padded).get(document) == simdjson::SUCCESS);
    std::string_view extract;
    REQUIRE(document["extract"].get(extract) == simdjson::SUCCESS);
    std::size_t cursor = 0;
    while (cursor < extract.size()) {
        const std::size_t end = extract.find('\n', cursor);
        const std::size_t stop = end == std::string_view::npos ? extract.size() : end;
        const std::string_view line = extract.substr(cursor, stop - cursor);
        const auto bar = line.find(" | ");
        if (bar != std::string_view::npos) {
            std::string_view excerpt = line.substr(bar + 3);
            if (excerpt.starts_with("...")) excerpt.remove_prefix(3);
            if (excerpt.ends_with("...")) excerpt.remove_suffix(3);
            if (!excerpt.empty()) {
                CHECK((answer.find(excerpt) != std::string::npos
                       || page.find(excerpt) != std::string::npos));
            }
        }
        if (end == std::string_view::npos) break;
        cursor = end + 1;
    }
}

TEST_CASE("ToolOutputHistory packs an oversized fetched page around the query",
          "[agent][tool-history]") {
    std::string page = "# Token budgets\n";
    for (int i = 0; i < 100; ++i) page += "nav filler " + std::to_string(i) + "\n";
    page += "The fetch pack keeps this middle sentence about token budgets.\n";
    for (int i = 0; i < 100; ++i) page += "footer filler " + std::to_string(i) + "\n";
    const std::string raw = std::string(
        R"({"url":"https://example.com/token-budgets","status_code":200,"content_type":"text/html","title":"Budgets","truncated":false,"content":")")
        + core::utils::escape_json_string(page) + "\"}";
    const auto prepared = core::agent::tool_output_history::prepare_for_history(
        "fetch_url",
        raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 2000,
            .head_chars = 1000,
            .tail_chars = 500,
        },
        "light",
        core::agent::tool_output_history::Context{
            .tool_arguments = R"({"url":"https://example.com/token-budgets"})",
            .session_id = "extract-fetch",
        });

    REQUIRE(raw.size() > 2000);
    CHECK(prepared.needs_recovery);
    CHECK(prepared.content.size() < raw.size());
    CHECK_THAT(prepared.content, Catch::Matchers::ContainsSubstring("https://example.com/token-budgets"));
    CHECK_THAT(prepared.content, Catch::Matchers::ContainsSubstring("Status: 200"));
    CHECK_THAT(prepared.content, Catch::Matchers::ContainsSubstring(
        "The fetch pack keeps this middle sentence about token budgets."));
    CHECK_THAT(prepared.content, !Catch::Matchers::ContainsSubstring("nav filler 50"));
}

TEST_CASE("ToolOutputHistory leaves a pasted unified diff verbatim at both ends",
          "[agent][tool-history]") {
    std::string diff = "diff --git a/src/a.cpp b/src/a.cpp\n"
                       "--- a/src/a.cpp\n"
                       "+++ b/src/a.cpp\n"
                       "@@ -1,2 +1,2 @@\n";
    for (int i = 0; i < 80; ++i) diff += "+added line " + std::to_string(i) + "\n";
    diff += "@@ -10,1 +10,1 @@\n trailing context\n";
    const std::string raw = std::string(R"({"output":")")
        + core::utils::escape_json_string(diff)
        + R"(","exit_code":0})";
    const std::string result = core::agent::tool_output_history::clamp_for_history(
        "run_terminal_command",
        raw,
        core::agent::tool_output_history::Limits{
            .max_chars = 800,
            .head_chars = 400,
            .tail_chars = 200,
        },
        "full",
        core::agent::tool_output_history::Context{
            .tool_arguments = R"({"command":"cat changes"})",
            .session_id = "extract-diff",
        });

    CHECK(result.size() < raw.size());
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring(R"("truncated":true)"));
    CHECK_THAT(result, !Catch::Matchers::ContainsSubstring("extractive"));
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring("diff --git a/src/a.cpp"));
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring("trailing context"));
}

TEST_CASE("ToolOutputHistory preserves large activate_skill payloads", "[agent][tool-history]") {
    const std::string large_skill =
        std::string(R"({"content":")") + std::string(300 * 1024, 's') + R"("})";
    const std::string clamped = core::agent::tool_output_history::clamp_for_history(
        core::tools::names::kActivateSkill,
        large_skill);

    CHECK(clamped == large_skill);
}

TEST_CASE("Agent stores oversized tool output in compact history format", "[agent][tool-history]") {
    TempDir offload_root;
    auto provider = std::make_shared<ToolThenFinalProvider>(std::string(kLargeOutputToolName));
    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(std::make_shared<LargeOutputTool>());

    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context(),
        offload_root.path());
    send_and_wait(agent, "Run large output tool");

    const auto history = agent->get_history();
    bool found = false;
    for (const auto& msg : history) {
        if (msg.role == "tool" && msg.name == kLargeOutputToolName) {
            found = true;
            CHECK(msg.tool_preview.length > 0);
            CHECK(msg.content.size() < 40 * 1024);
            CHECK_THAT(msg.content, Catch::Matchers::ContainsSubstring(R"("truncated":true)"));
            CHECK_THAT(msg.content, Catch::Matchers::ContainsSubstring(R"("original_chars":)"));
            CHECK_THAT(msg.content, Catch::Matchers::ContainsSubstring(R"("offload":)"));
            CHECK_THAT(msg.content, Catch::Matchers::ContainsSubstring(R"("reader":"read_tool_result")"));

            simdjson::dom::parser parser;
            simdjson::padded_string padded{msg.content};
            simdjson::dom::element document;
            REQUIRE(parser.parse(padded).get(document) == simdjson::SUCCESS);
            std::string_view reference;
            REQUIRE(document["offload"]["reference"].get(reference) == simdjson::SUCCESS);

            core::agent::ToolResultStore store(offload_root.path());
            std::string restored;
            std::uint64_t offset = 0;
            while (true) {
                const auto chunk = store.read({}, reference, offset, 4096);
                REQUIRE(chunk.has_value());
                restored += chunk->content;
                if (chunk->complete) break;
                REQUIRE(chunk->next_offset > offset);
                offset = chunk->next_offset;
            }
            const std::string expected =
                std::string(R"({"output":")") + std::string(120 * 1024, 'x') + R"("})";
            CHECK(restored == expected);
            CHECK_FALSE(store.read("another-session", reference, 0, 4096).has_value());
        }
    }
    REQUIRE(found);
}

TEST_CASE("Agent preserves the original tool result when offloading fails", "[agent][tool-history]") {
    TempDir root;
    const auto blocked_root = root.path() / "not-a-directory";
    std::ofstream(blocked_root) << "block directory creation";
    auto provider = std::make_shared<ToolThenFinalProvider>(std::string(kLargeOutputToolName));
    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(std::make_shared<LargeOutputTool>());
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager, test_support::make_workspace_session_context(), blocked_root);
    send_and_wait(agent, "Run large output tool");

    const std::string expected =
        std::string(R"({"output":")") + std::string(120 * 1024, 'x') + R"("})";
    bool found = false;
    for (const auto& msg : agent->get_history()) {
        if (msg.role == "tool" && msg.name == kLargeOutputToolName) {
            found = true;
            CHECK(msg.content == expected);
        }
    }
    REQUIRE(found);
}

TEST_CASE("Agent makes below-limit ultra compression recoverable", "[agent][tool-history]") {
    TempDir root;
    ScopedCompressionConfig config(root.path());
    REQUIRE(core::config::ConfigManager::get_instance().get_config().context_compression == "ultra");
    core::tools::ToolManager tools;
    tools.register_tool(std::make_shared<MediumReadTool>());
    auto provider = std::make_shared<ToolThenFinalProvider>("read");
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tools, test_support::make_workspace_session_context(), root.path() / "results");
    send_and_wait(agent, "Read test content");

    const std::string expected = std::string(R"({"content":")") + std::string(6000, 'a') + R"("})";
    REQUIRE(expected.size() < core::agent::tool_output_history::limits_for_tool("read").max_chars);
    bool found = false;
    auto history = agent->get_history();
    const auto now = std::chrono::system_clock::now();
    const auto last = now - std::chrono::hours(2);
    agent->set_session_id("other-session");
    auto switched = agent->get_history();
    agent->load_history(history, {}, "default");
    auto inherited = agent->get_history();
    for (auto* snapshot : {&switched, &inherited}) {
        const auto result = std::ranges::find(*snapshot, std::string_view{"tool"}, &core::llm::Message::role);
        REQUIRE(result != snapshot->end());
        CHECK(result->tool_preview.length == 0);
        CHECK_FALSE(core::agent::history_microcompaction::microcompact(
            *snapshot, last, now, {.keep_recent = 0}).changed());
    }
    const auto report = core::agent::history_microcompaction::microcompact(
        history, last, now, {.keep_recent = 0});
    REQUIRE(report.reads_cleared == 1);
    for (const auto& msg : history) {
        if (msg.role != "tool" || msg.name != "read") continue;
        found = true;
        simdjson::dom::parser parser;
        simdjson::padded_string padded{msg.content};
        simdjson::dom::element document;
        REQUIRE(parser.parse(padded).get(document) == simdjson::SUCCESS);
        std::string_view reference;
        REQUIRE(document["offload"]["reference"].get(reference) == simdjson::SUCCESS);
        core::agent::ToolResultStore store(root.path() / "results");
        std::string restored;
        std::uint64_t offset = 0;
        while (true) {
            const auto chunk = store.read({}, reference, offset);
            REQUIRE(chunk.has_value());
            restored += chunk->content;
            if (chunk->complete) break;
            REQUIRE(chunk->next_offset > offset);
            offset = chunk->next_offset;
        }
        CHECK(restored == expected);
    }
    REQUIRE(found);
}

TEST_CASE("Agent keeps error marker when compacting oversized error payloads", "[agent][tool-history]") {
    TempDir offload_root;
    auto provider = std::make_shared<ToolThenFinalProvider>(std::string(kLargeErrorToolName));
    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(std::make_shared<LargeErrorTool>());

    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context(),
        offload_root.path());
    send_and_wait(agent, "Run large error tool");

    const auto history = agent->get_history();
    bool found = false;
    for (const auto& msg : history) {
        if (msg.role == "tool" && msg.name == kLargeErrorToolName) {
            found = true;
            CHECK(msg.tool_preview.length == 0);
            CHECK(msg.content.size() < 40 * 1024);
            CHECK_THAT(msg.content, Catch::Matchers::ContainsSubstring(R"("error":"Tool output truncated for history)"));
            CHECK_THAT(msg.content, Catch::Matchers::ContainsSubstring(R"("offload":)"));
        }
    }
    REQUIRE(found);
}

#ifdef FILO_ENABLE_JAVASCRIPT
TEST_CASE("Only completed scripts can give up a saved preview", "[agent][tool-history]") {
    for (const std::string ending : {
             "", "yield_control(); await new Promise(resolve => setTimeout(resolve, 0))",
             "throw Error('failed')"}) {
        CAPTURE(ending);
        TempDir root;
        core::tools::ToolManager tools;
        auto provider = std::make_shared<ToolThenFinalProvider>("exec",
            core::tools::arguments_for_source("notify('a'.repeat(60000));" + ending));
        auto agent = std::make_shared<core::agent::Agent>(
            provider, tools, test_support::make_workspace_session_context(), root.path());
        send_and_wait(agent, "Run the script");
        auto history = agent->get_history();
        const auto now = std::chrono::system_clock::now();
        const auto report = core::agent::history_microcompaction::microcompact(
            history, now - std::chrono::hours(2), now, {.keep_recent = 0});
        CHECK(report.changed() == ending.empty());
        const auto result = std::ranges::find(history, std::string_view{"tool"}, &core::llm::Message::role);
        REQUIRE(result != history.end());
        CHECK(result->content.contains("read_tool_result"));
        CHECK(result->content.contains("aaaaaa") == !ending.empty());
        if (ending.starts_with("yield")) CHECK(result->content.contains("Script running with cell ID"));
        if (ending.starts_with("throw")) CHECK(result->content.contains("Script failed"));
    }
}
#endif
