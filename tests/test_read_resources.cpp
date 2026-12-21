#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "core/tools/ReadTool.hpp"
#include "core/config/ConfigManager.hpp"
#include "TestEnvironment.hpp"
#include "core/tools/ToolSchema.hpp"
#include "core/tools/read/ReaderProfile.hpp"
#include "core/tools/read/EvidenceSelector.hpp"
#include "core/tools/read/ReadTypes.hpp"
#include "core/tools/read/SerializedPathRecovery.hpp"
#include "core/tools/read/PathDiagnostics.hpp"
#include "core/context/SteeringLoader.hpp"
#include "core/tools/PathVisibilityToolDecorator.hpp"
#include "core/tools/WebBackendAdapters.hpp"
#include "core/agent/ToolOutputHistory.hpp"
#include "core/budget/BudgetTracker.hpp"
#include "core/session/SessionStats.hpp"
#include "TestSessionContext.hpp"
#include <simdjson.h>
#include <array>
#include <format>
#include <fstream>
#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <thread>

using namespace core::tools;
using Catch::Matchers::ContainsSubstring;
namespace {
struct Fixture {
    std::filesystem::path root;
    Fixture() {
        std::string pattern = (std::filesystem::temp_directory_path() / "filo-read-XXXXXX").string();
        const char* directory = ::mkdtemp(pattern.data());
        if (!directory) throw std::runtime_error("Cannot create read test directory.");
        root = directory;
    }
    ~Fixture() { std::error_code ec; std::filesystem::remove_all(root, ec); }
    auto context(std::string id = "unified-read-test") const {
        return test_support::make_session_context({.primary = root, .enforce = true},
            core::context::SessionTransport::cli, std::move(id));
    }
    void write(std::string_view name, std::string_view text) const {
        std::ofstream file(root / name, std::ios::binary);
        file.write(text.data(), text.size());
    }
};
std::string field(std::string_view json, std::string_view key) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded(json);
    simdjson::dom::element doc;
    REQUIRE(parser.parse(padded).get(doc) == simdjson::SUCCESS);
    std::string_view result;
    REQUIRE(doc[key].get(result) == simdjson::SUCCESS);
    return std::string(result);
}
class RecordingReader final : public core::llm::LLMProvider {
public:
    std::vector<core::llm::ChatRequest> requests;
    std::string response = R"({"answer":"The retry limit is three.","citations":[{"source":1,"first_line":2,"last_line":2}]})";
    bool block = false;
    bool retry = false;
    std::string fail_with;
    std::atomic<bool> cancelled = false;
    void stream_response(const core::llm::ChatRequest& request, std::function<void(const core::llm::StreamChunk&)> callback) override {
        requests.push_back(request);
        if (!fail_with.empty()) {
            callback(core::llm::StreamChunk::make_error(fail_with));
            return;
        }
        if (block) while (!cancelled.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (retry) {
            callback(core::llm::StreamChunk::make_content("Abandoned attempt"));
            callback(core::llm::StreamChunk::make_attempt_reset("Retrying upstream"));
        }
        set_last_usage(100, 20);
        callback({.content = response});
        callback(core::llm::StreamChunk::make_final());
    }
    void cancel() override { cancelled = true; }
    bool should_estimate_cost() const override { return false; }
};
read::ReaderWorker worker_for(const std::shared_ptr<RecordingReader>& provider,
                             std::chrono::milliseconds timeout = std::chrono::seconds(2)) {
    return read::ReaderWorker([provider]() -> std::expected<read::WorkerProfile, std::string> {
        return read::WorkerProfile{provider, "local-reader", "test-reader"};
    }, timeout);
}

}

TEST_CASE("Unified read preserves exact text without consulting a reader model", "[read][resources]") {
    Fixture fixture;
    fixture.write("text.txt", "alpha\r\nbeta\nlast");
    auto provider = std::make_shared<RecordingReader>();
    ReadTool tool(read::ResourceReader{}, worker_for(provider));
    CHECK(field(tool.execute(R"({"path":"text.txt"})", fixture.context()), "content") == "alpha\r\nbeta\nlast");
    CHECK(field(tool.execute(R"({"path":"text.txt","offset_line":2,"limit_lines":1})", fixture.context()), "content") == "beta\n");
    CHECK(provider->requests.empty());
    fixture.write("schema.db", "plain text with an arbitrary extension");
    CHECK(field(tool.execute(R"({"path":"schema.db"})", fixture.context()), "content") == "plain text with an arbitrary extension");
    fixture.write("large.txt", std::string(2 * 1024 * 1024, 'x'));
    const auto content = field(tool.execute(R"({"path":"large.txt"})", fixture.context()), "content");
    CHECK(content.size() < 1024 * 1024 + 100);
    CHECK_THAT(content, ContainsSubstring("TRUNCATED"));
}
TEST_CASE("Unified read decodes notebooks and returns exact selected cell sources", "[read][resources]") {
    Fixture fixture;
    fixture.write("book.ipynb", R"({"cells":[{"id":"intro","cell_type":"markdown","source":["# Title\n"]},{"id":"code","cell_type":"code","source":"answer = 42\n","outputs":[{"text":"SECRET OUTPUT"}]}]})");
    ReadTool tool;
    const auto output = tool.execute(R"({"path":"book.ipynb","select":{"cell":"code"}})", fixture.context());
    CHECK(field(output, "content") == "[cell 2 id=code: code]\nanswer = 42\n");
    CHECK(output.find("SECRET OUTPUT") == std::string::npos);
    CHECK_THAT(field(tool.execute(R"({"path":"book.ipynb"})", fixture.context()), "content"),
        ContainsSubstring("SECRET OUTPUT"));
    CHECK_THAT(tool.execute(R"({"path":"book.ipynb","select":{"cell":"missing"}})", fixture.context()), ContainsSubstring("not found"));
    CHECK_THAT(tool.execute(R"({"path":"book.ipynb","select":{"page":1}})", fixture.context()), ContainsSubstring("error"));
}
TEST_CASE("Unified read evidence worker is isolated and sources are freshly validated", "[read][worker]") {
    Fixture fixture;
    fixture.write("retry.cpp", "// retry policy\nconst int limit = 3;\n");
    auto provider = std::make_shared<RecordingReader>();
    ReadTool tool(read::ResourceReader{}, worker_for(provider));
    auto stats = std::make_shared<core::session::SessionStatsRegistry>();
    const ToolInvocationContext context{.session_context = fixture.context(), .tool_call_id = "read-call", .session_stats = stats};
    auto output = tool.execute(R"({"path":"retry.cpp","question":"What is the retry limit?"})", context);
    REQUIRE(provider->requests.size() == 1);
    const auto& request = provider->requests.front();
    CHECK(request.messages.size() == 2);
    CHECK(request.tools.empty());
    CHECK(request.previous_response_id.empty());
    CHECK(request.model == "test-reader");
    CHECK_THAT(request.messages.back().content, ContainsSubstring("const int limit = 3;"));
    CHECK(field(output, "read_view") == "answer");
    CHECK_THAT(output, ContainsSubstring("const int limit = 3;"));
    CHECK_THAT(output, ContainsSubstring("Generated answer"));
    CHECK(core::budget::BudgetTracker::get_instance().snapshot({.session_id = "unified-read-test", .actor = "reader"}).total_tokens >= 120);
    simdjson::dom::parser parser;
    const auto doc = parser.parse(output).value();
    const std::string digest(doc["sources"].at(0)["digest"].get_string().value());
    fixture.write("retry.cpp", "// changed\nconst int limit = 4;\n");
    const auto recovery = tool.execute("{\"path\":\"retry.cpp\",\"view\":\"exact\",\"expected_digest\":\"" + digest + "\",\"offset_line\":2,\"limit_lines\":1}", context);
    CHECK_THAT(recovery, ContainsSubstring("error"));
    CHECK_THAT(recovery, ContainsSubstring("changed since"));
    CHECK(recovery.find("limit = 4") == std::string::npos);
    CHECK(provider->requests.size() == 1);
}
TEST_CASE("Unified read fails back to source when model evidence is invalid", "[read][worker]") {
    Fixture fixture;
    fixture.write("source.txt", "one\ntwo\n");
    auto provider = std::make_shared<RecordingReader>();
    provider->response = R"({"answer":"invented","citations":[{"source":1,"first_line":200,"last_line":201}]})";
    ReadTool tool(read::ResourceReader{}, worker_for(provider));
    const auto output = tool.execute(R"({"path":"source.txt","question":"Explain"})", fixture.context());
    CHECK_THAT(output, ContainsSubstring("fallback_reason"));
    CHECK(output.find("invented") == std::string::npos);
    CHECK(field(output, "content") == "one\ntwo\n");
    provider->response = "not JSON";
    CHECK_THAT(tool.execute(R"({"path":"source.txt","question":"Explain"})", fixture.context()), ContainsSubstring("invalid evidence"));
}
TEST_CASE("Unified read cancels an isolated worker at its deadline", "[read][worker]") {
    Fixture fixture;
    auto provider = std::make_shared<RecordingReader>();
    provider->block = true;
    auto worker = worker_for(provider, std::chrono::milliseconds(30));
    std::vector<read::Resource> sources{{.text = "one\ntwo\n"}};
    auto answer = worker.answer(sources, "Explain", {.session_context = fixture.context()});
    REQUIRE_FALSE(answer);
    CHECK(provider->cancelled);
    CHECK_THAT(answer.error(), ContainsSubstring("timed out"));
}
TEST_CASE("Unified read requires explicit worker configuration and never routes instruction files", "[read][worker]") {
    Fixture fixture;
    fixture.write("AGENTS.md", "Project instructions must remain verbatim.\n");
    auto provider = std::make_shared<RecordingReader>();
    ReadTool tool(read::ResourceReader{}, worker_for(provider));
    const auto instructions = tool.execute(R"({"path":"AGENTS.md","question":"Summarize"})", fixture.context());
    CHECK(field(instructions, "content") == "Project instructions must remain verbatim.\n");
    // The caller must learn that its question was never put to the worker.
    CHECK_THAT(field(instructions, "fallback_reason"),
        ContainsSubstring("never routed to the reader worker"));
    CHECK(provider->requests.empty());
    fixture.write("source.txt", "one\ntwo\n");
    ReadTool unavailable(read::ResourceReader{}, read::ReaderWorker([]() -> std::expected<read::WorkerProfile, std::string> {
        return std::unexpected("Reader not configured");
    }));
    CHECK_THAT(unavailable.execute(R"({"path":"source.txt","question":"Explain"})", fixture.context()), ContainsSubstring("Reader not configured"));
}
TEST_CASE("Unified read keeps exact slices above the compact 8 KiB budget", "[read][resources]") {
    Fixture fixture;
    std::string source;
    for (int i = 1; i <= 400; ++i) {
        source += "line-" + std::to_string(i) + " " + std::string(40, 'x') + "\n";
    }
    fixture.write("wide.txt", source);
    ReadTool tool;
    simdjson::dom::parser parser;
    const auto envelope = parser.parse(
        tool.execute(R"({"path":"wide.txt","view":"auto"})", fixture.context())).value();
    const std::string snapshot(envelope["sources"].at(0)["digest"].get_string().value());
    const auto recovered = tool.execute(
        "{\"path\":\"wide.txt\",\"view\":\"exact\",\"expected_digest\":\"" + snapshot
            + "\",\"offset_line\":1,\"limit_lines\":300}",
        fixture.context());
    bool partial = true;
    REQUIRE(parser.parse(recovered).value()["partial"].get(partial) == simdjson::SUCCESS);
    CHECK_FALSE(partial);
    const auto content = field(recovered, "content");
    CHECK(content.size() > 8192);
    CHECK_THAT(content, ContainsSubstring("line-1 "));
    CHECK_THAT(content, ContainsSubstring("line-300 "));
    CHECK(content.find("line-301 ") == std::string::npos);
}

TEST_CASE("Unified read recovers session-scoped stored tool results", "[read][resources]") {
    Fixture fixture;
    core::agent::ToolResultStore store(fixture.root / "results");
    auto stored = store.store("owner", "call", "alpha\nbeta\n");
    REQUIRE(stored);
    ReadTool tool(read::ResourceReader(store), read::ReaderWorker{});
    const auto args = "{\"path\":\"result://" + stored->reference + "\",\"offset_line\":2,\"limit_lines\":1}";
    CHECK(field(tool.execute(args, fixture.context("owner")), "content") == "beta\n");
    CHECK_THAT(tool.execute(args, fixture.context("other")), ContainsSubstring("error"));
}
TEST_CASE("Unified read treats an empty select as no selection", "[read][resources]") {
    // Some models fill every optional field; an empty cell selects nothing,
    // as an empty question asks nothing.
    Fixture fixture;
    fixture.write("source.txt", "alpha\nbeta\n");
    ReadTool tool;
    for (const auto args : {R"({"path":"source.txt","select":{"cell":""}})",
                            R"({"path":"source.txt","select":{}})",
                            R"({"path":"source.txt","question":"","expected_digest":"","select":{"cell":""},"view":"exact","offset_line":1,"limit_lines":5})"}) {
        INFO(args);
        CHECK(field(tool.execute(args, fixture.context()), "content") == "alpha\nbeta\n");
    }
    CHECK_THAT(tool.execute(R"({"path":"source.txt","select":{"cell":7}})", fixture.context()),
               ContainsSubstring("error"));
}

TEST_CASE("Unified read rejects unsupported selectors and respects workspace boundaries", "[read][resources]") {
    Fixture fixture;
    fixture.write("source.txt", "data");
    ReadTool tool;
    for (const auto args : {R"({"path":[]})", R"({"path":"source.txt","select":{"page":1,"cell":"a"}})",
        R"({"path":"source.txt","view":"imaginary"})", R"({"path":["a","b"],"offset_line":1})",
        R"({"path":"source.txt","limit_lines":0})", R"({"path":"source.txt","select":{"member":"file"}})",
        R"({"path":"source.txt","question":"Explain","offset_line":2})"}) {
        CHECK_THAT(tool.execute(args, fixture.context()), ContainsSubstring("error"));
    }
    CHECK_THAT(tool.execute(R"({"path":"/etc/passwd","view":"auto"})", fixture.context()), ContainsSubstring("error"));
    CHECK_THAT(tool.execute(R"({"path":".","view":"auto"})", fixture.context()), ContainsSubstring("source.txt"));
    CHECK_THAT(tool.execute(R"({"path":"ssh://host/file"})", fixture.context()), ContainsSubstring("Unsupported resource scheme"));
}

TEST_CASE("Unified read advertises and validates non-empty bounded paths", "[read][schema]") {
    ReadTool tool;
    const auto definition = tool.get_definition();
    const auto schema = core::tools::schema::canonical_input_schema(definition);
    CHECK_THAT(schema, ContainsSubstring(R"("minLength":1)"));
    CHECK_THAT(schema, ContainsSubstring(R"("maxLength":1024)"));

    struct InvalidCall {
        std::string_view arguments;
        std::string_view parameter;
    };
    for (const auto& invalid : std::array{
             InvalidCall{R"({"path":""})", "path"},
             InvalidCall{R"({"path":[]})", "path"},
             InvalidCall{R"({"path":[""]})", "path[0]"},
             InvalidCall{R"({"path":["source.txt",""]})", "path[1]"},
         }) {
        const auto result = core::tools::schema::validate_arguments(
            definition, invalid.arguments);
        REQUIRE_FALSE(result.has_value());
        CHECK(result.error().code
              == core::tools::schema::ArgumentIssueCode::ConstraintViolation);
        CHECK(result.error().parameter == invalid.parameter);
    }

    const auto too_long = core::tools::schema::validate_arguments(
        definition,
        std::string(R"({"path":")") + std::string(1025, 'x') + R"("})");
    REQUIRE_FALSE(too_long.has_value());
    CHECK(too_long.error().code
          == core::tools::schema::ArgumentIssueCode::ConstraintViolation);
    CHECK(too_long.error().parameter == "path");

    CHECK(core::tools::schema::validate_arguments(
              definition, R"({"path":"source.txt"})")
              .has_value());
}
TEST_CASE("Unified read recovers paths from serialized argument text", "[read][resources]") {
    const auto recover = [](std::string_view arguments) {
        return read::recover_serialized_path(arguments);
    };
    // Verbatim corruptions recorded from grammar-constrained tool samplers.
    const auto window = recover(
        R"({"path":"[  \"src/tui/MainApp.cpp\",  \"offset_line\\\": 9600,  \"  ]  \"limit_lines\\\": 450"})");
    REQUIRE(window.has_value());
    CHECK(window->paths == std::vector<std::string>{"src/tui/MainApp.cpp"});
    CHECK(window->offset_line == 9600);
    CHECK(window->limit_lines == 450);
    CHECK(window->sliced);

    const auto leading_noise = recover(
        R"({"path":"[  \"  ]  \"src/tui/PromptComponents.hpp\",  \"offset_line\\\": 70,  \"  ]  \"limit_lines\\\": 50"})");
    REQUIRE(leading_noise.has_value());
    CHECK(leading_noise->paths == std::vector<std::string>{"src/tui/PromptComponents.hpp"});
    CHECK(leading_noise->offset_line == 70);
    CHECK(leading_noise->limit_lines == 50);

    const auto bare = recover(
        R"({"path":"[  \"src/core/config/ModelDefaultsPersistence.hpp\",  \"  ]"})");
    REQUIRE(bare.has_value());
    CHECK(bare->paths == std::vector<std::string>{"src/core/config/ModelDefaultsPersistence.hpp"});
    CHECK_FALSE(bare->sliced);

    // A corruption that parses as a JSON array is not a path list: its second
    // entry is an argument fragment, recovered as a window instead.
    const auto parses_as_array = recover(R"({"path":"[  \"src/app.cpp\",  \"offset_line\\\": 10,  \"  ]"})");
    REQUIRE(parses_as_array.has_value());
    CHECK(parses_as_array->paths == std::vector<std::string>{"src/app.cpp"});
    CHECK(parses_as_array->offset_line == 10);

    // A clean stringified path array becomes a real batched read.
    const auto batch = recover(
        R"({"path":"[\"Lampo/Layout.swift\", \"Lampo/Scheduler.swift\"]","view":"exact"})");
    REQUIRE(batch.has_value());
    CHECK(batch->paths == std::vector<std::string>{"Lampo/Layout.swift", "Lampo/Scheduler.swift"});

    // Spaces, non-ASCII and URLs survive; explicit arguments beat embedded ones.
    const auto spaced = recover(R"({"path":"[\"My Docs/résumé v2.md\"]","offset_line":3})");
    REQUIRE(spaced.has_value());
    CHECK(spaced->paths == std::vector<std::string>{"My Docs/résumé v2.md"});
    CHECK(spaced->offset_line == 3);
    const auto url = recover(R"({"path":"[  \"https://example.com/a.txt\",  \"  ]"})");
    REQUIRE(url.has_value());
    CHECK(url->paths == std::vector<std::string>{"https://example.com/a.txt"});
    const auto explicit_window = recover(
        R"({"path":"[  \"a.cpp\",  \"offset_line\\\": 9,  \"  ]","offset_line":2})");
    REQUIRE(explicit_window.has_value());
    CHECK(explicit_window->offset_line == 2);

    // Recovered arguments pass the ordinary contract or nothing is recovered.
    CHECK_FALSE(recover(R"({"path":"[\"a.cpp\",\"b.cpp\"]","offset_line":3})").has_value());
    CHECK_FALSE(recover(R"({"path":"[  \"  ]"})").has_value());
    // An overflowing embedded integer is ignored, never wrapped.
    const auto overflow = recover(
        R"({"path":"[  \"a.cpp\",  \"offset_line\\\": 99999999999999999999999999,  \"  ]"})");
    REQUIRE(overflow.has_value());
    CHECK_FALSE(overflow->sliced);
    // An in-range integer the contract forbids fails like the well-formed call.
    CHECK_FALSE(recover(
        R"({"path":"[  \"a.cpp\",  \"limit_lines\\\": 20000,  \"  ]"})").has_value());

    // Ordinary paths and arrays are never touched.
    CHECK_FALSE(recover(R"({"path":"missing.txt"})").has_value());
    CHECK_FALSE(recover(R"({"path":"[slug]/page.tsx"})").has_value());
    CHECK_FALSE(recover(R"({"path":["a.cpp","b.cpp"]})").has_value());
    CHECK_FALSE(recover("{oops").has_value());
}
TEST_CASE("Unified read executes recovered paths only when the literal path is absent", "[read][resources]") {
    Fixture fixture;
    std::filesystem::create_directories(fixture.root / "src");
    fixture.write("src/one.txt", "first\n");
    fixture.write("src/two.txt", "second\n");
    ReadTool tool;

    const auto recovered = tool.execute(R"({"path":"[  \"src/one.txt\",  \"  ]"})", fixture.context());
    CHECK_THAT(recovered, ContainsSubstring("first"));
    const auto batch = tool.execute(R"({"path":"[\"src/one.txt\",\"src/two.txt\"]"})", fixture.context());
    CHECK_THAT(batch, ContainsSubstring("[Source 2]"));
    CHECK_THAT(batch, ContainsSubstring("second"));

    // A file literally named like serialized text is read as named.
    fixture.write("two.txt", "second\n");
    fixture.write(R"(["two.txt"])", "literal\n");
    REQUIRE(std::filesystem::exists(fixture.root / R"(["two.txt"])"));
    const auto literal = tool.execute(R"({"path":"[\"two.txt\"]"})", fixture.context());
    CHECK_THAT(literal, ContainsSubstring("literal"));
    CHECK(literal.find("second") == std::string::npos);

    // Recovery never widens access: workspace enforcement still applies.
    const auto outside = tool.execute(R"({"path":"[  \"/etc/passwd\",  \"  ]"})", fixture.context());
    CHECK_THAT(outside, ContainsSubstring("error"));
    CHECK(outside.find("root:") == std::string::npos);
    const auto escape = tool.execute(R"({"path":"[  \"../../etc/hosts\",  \"  ]","view":"auto"})", fixture.context());
    CHECK_THAT(escape, ContainsSubstring("error"));
    CHECK(escape.find("localhost") == std::string::npos);
}
TEST_CASE("Unified read compact views reduce parent payload without losing exact recovery", "[read][resources]") {
    Fixture fixture;
    std::string source = "class Service {\npublic:\n void run();\n};\n";
    for (int i = 0; i < 5000; ++i) source += "// implementation detail and explanatory text for fixture\n";
    fixture.write("large.cpp", source);
    ReadTool tool;
    const auto output = tool.execute(R"({"path":"large.cpp","view":"auto"})", fixture.context());
    CHECK(output.size() * 10 < source.size());
    CHECK(field(output, "read_view") == "outline");
    CHECK_THAT(output, ContainsSubstring("omitted bodies are not analyzed"));
    CHECK(field(tool.execute(R"({"path":"large.cpp","offset_line":3,"limit_lines":1})", fixture.context()), "content") == " void run();\n");
    CHECK(core::agent::tool_output_history::clamp_for_history("read", output) == output);
}

TEST_CASE("Unified read sends relevant late lines and rejects references to omitted gaps", "[read][worker]") {
    Fixture fixture;
    std::string text;
    for (int i = 1; i <= 5000; ++i) text += "// unrelated boilerplate for fixture line\n";
    text += "const int retry_limit = 9;\n";
    fixture.write("large.cpp", text);
    auto provider = std::make_shared<RecordingReader>();
    provider->response = R"({"answer":"Nine retries.","citations":[{"source":1,"first_line":5001,"last_line":5001}]})";
    ReadTool tool(read::ResourceReader{}, worker_for(provider));
    const auto result = tool.execute(R"({"path":"large.cpp","question":"What is retry_limit?"})", fixture.context());
    CHECK(field(result, "read_view") == "answer");
    REQUIRE(provider->requests.size() == 1);
    CHECK_THAT(provider->requests[0].messages.back().content, ContainsSubstring("5001: const int retry_limit = 9;"));
    CHECK(provider->requests[0].messages.back().content.size() < 30000);
    CHECK(result.size() * 10 < text.size());
    provider->response = R"({"answer":"Claims omitted code was reviewed.","citations":[{"source":1,"first_line":4500,"last_line":4500}]})";
    const auto invalid = tool.execute(R"({"path":"large.cpp","question":"What is retry_limit?"})", fixture.context());
    CHECK_THAT(invalid, ContainsSubstring("cited nothing from its supplied evidence"));
    CHECK(invalid.find("Claims omitted code") == std::string::npos);
}
TEST_CASE("Unified read validates every batched source before invoking the worker", "[read][worker]") {
    Fixture fixture;
    fixture.write("first.txt", "first\n");
    fixture.write("second.txt", "second\n");
    auto provider = std::make_shared<RecordingReader>();
    provider->response = R"({"answer":"Both sources are supplied.","citations":[{"source":1,"first_line":1,"last_line":1},{"source":2,"first_line":1,"last_line":1}]})";
    ReadTool tool(read::ResourceReader{}, worker_for(provider));
    CHECK(field(tool.execute(R"({"path":["first.txt","second.txt"],"question":"Compare"})", fixture.context()), "read_view") == "answer");
    REQUIRE(provider->requests.size() == 1);
    CHECK_THAT(provider->requests[0].messages.back().content, ContainsSubstring("Source 2"));
    CHECK_THAT(tool.execute(R"({"path":["first.txt","/etc/passwd"],"question":"Compare"})", fixture.context()), ContainsSubstring("error"));
    CHECK(provider->requests.size() == 1);
}
TEST_CASE("Unified read rejects read argument names written inside the path array", "[read][resources][regression]") {
    Fixture fixture;
    fixture.write("source.txt", "one\ntwo\n");
    fixture.write("offset_line", "a file with an unlucky name\n");
    ReadTool tool;
    for (const auto args : {R"({"path":["source.txt","offset_line"]})",
                            R"({"limit_lines":5,"path":["source.txt","offset_line"]})",
                            R"({"path":["source.txt","offset_line","40","limit_lines","20"]})"}) {
        const auto result = tool.execute(args, fixture.context());
        CHECK_THAT(field(result, "error"), ContainsSubstring(R"(path[1] "offset_line")"));
        CHECK_THAT(result, ContainsSubstring("not inside its array"));
    }
    CHECK_THAT(field(tool.execute(R"({"path":["source.txt","offset_line","limit_lines"]})", fixture.context()), "error"),
               ContainsSubstring(R"(path[1] "offset_line", path[2] "limit_lines" are read argument names)"));
    CHECK_THAT(field(tool.execute(R"({"path":["first.txt","second.txt"],"limit_lines":1})", fixture.context()), "error"),
               ContainsSubstring("A sliced read accepts one path"));
    // A string path is never reinterpreted, and ./ still names such a file.
    CHECK_THAT(tool.execute(R"({"path":"offset_line"})", fixture.context()), ContainsSubstring("unlucky name"));
    CHECK_THAT(tool.execute(R"({"path":["source.txt","./offset_line"]})", fixture.context()), ContainsSubstring("unlucky name"));
}
TEST_CASE("Misplaced argument detection matches only exact read argument names", "[read][regression]") {
    using read::misplaced_argument_error;
    const std::vector<std::string> clean{"a.cpp", "./offset_line", "offset_line.txt", "src/view"};
    CHECK_FALSE(misplaced_argument_error(clean).has_value());
    for (const auto name : read::kArgumentNames) {
        const std::vector<std::string> paths{"a.cpp", std::string(name)};
        const auto error = misplaced_argument_error(paths);
        REQUIRE(error.has_value());
        CHECK_THAT(*error, ContainsSubstring("path[1] \"" + std::string(name) + "\" is a read argument name"));
    }
}
TEST_CASE("Unified read returns the readable part of a batch and names each entry it could not read", "[read][resources][regression]") {
    Fixture fixture;
    fixture.write("first.txt", "first body\n");
    ReadTool tool;
    const auto partial = tool.execute(R"({"path":["first.txt","missing.txt","/etc/passwd"]})", fixture.context());
    CHECK_THAT(partial, ContainsSubstring("first body"));
    simdjson::dom::parser parser;
    simdjson::padded_string padded(partial);
    simdjson::dom::element doc;
    REQUIRE(parser.parse(padded).get(doc) == simdjson::SUCCESS);
    CHECK(doc["error"].error() == simdjson::NO_SUCH_FIELD);
    simdjson::dom::array sources;
    REQUIRE(doc["sources"].get(sources) == simdjson::SUCCESS);
    REQUIRE(sources.size() == 1);
    CHECK(std::string_view(sources.at(0)["path"].get_string().value()) == "first.txt");
    simdjson::dom::array unread;
    REQUIRE(doc["unread"].get(unread) == simdjson::SUCCESS);
    REQUIRE(unread.size() == 2);
    CHECK(std::string_view(unread.at(0)["path"].get_string().value()) == "missing.txt");
    CHECK_THAT(std::string(unread.at(0)["error"].get_string().value()),
               ContainsSubstring("Cannot read path 'missing.txt': path does not exist"));
    CHECK(std::string_view(unread.at(1)["path"].get_string().value()) == "/etc/passwd");
    CHECK_THAT(std::string(unread.at(1)["error"].get_string().value()), ContainsSubstring("Access denied"));
    CHECK(partial.find("root:") == std::string::npos);

    const auto none = field(tool.execute(R"({"path":["missing.txt","gone.txt"]})", fixture.context()), "error");
    CHECK_THAT(none, ContainsSubstring("None of the 2 paths could be read."));
    CHECK_THAT(none, ContainsSubstring("'missing.txt'"));
    CHECK_THAT(none, ContainsSubstring("'gone.txt'"));
}
TEST_CASE("Unified read points a path with a stray leading colon at the readable file", "[read][resources][regression]") {
    Fixture fixture;
    fixture.write("source.txt", "data\n");
    ReadTool tool;
    const auto hint = "'source.txt' exists, so drop the leading ':'";
    CHECK_THAT(tool.execute(R"({"path":":source.txt"})", fixture.context()), ContainsSubstring(hint));
    CHECK_THAT(tool.execute(R"({"path":[":source.txt"]})", fixture.context()), ContainsSubstring(hint));
    CHECK_THAT(tool.execute(R"({"path":":source.txt","view":"auto"})", fixture.context()), ContainsSubstring(hint));
    const auto absolute = ":" + (fixture.root / "source.txt").string();
    CHECK_THAT(tool.execute(R"({"path":")" + absolute + R"("})", fixture.context()),
               ContainsSubstring("exists, so drop the leading ':'"));
    // No hint when the stripped path is missing or outside the session scope.
    CHECK(tool.execute(R"({"path":":absent.txt"})", fixture.context()).find("drop the leading") == std::string::npos);
    CHECK(tool.execute(R"({"path":":/etc/hosts"})", fixture.context()).find("drop the leading") == std::string::npos);
}
TEST_CASE("Unified read directory listings survive dangling symlinks", "[read][resources]") {
    Fixture fixture;
    fixture.write("visible.txt", "visible\n");
#ifndef _WIN32
    std::error_code ec;
    std::filesystem::create_symlink(fixture.root / "missing-target", fixture.root / "dangling", ec);
    if (ec) SKIP("Symlink creation is unavailable in this environment");
#endif
    ReadTool tool;
    const auto listing = tool.execute(R"({"path":".","view":"auto"})", fixture.context());
    CHECK_THAT(listing, ContainsSubstring("visible.txt"));
#ifndef _WIN32
    CHECK_THAT(listing, ContainsSubstring("dangling"));
#endif
}
TEST_CASE("Unified read directories and enhanced reads honor agent ignore", "[read][resources]") {
    Fixture fixture;
    fixture.write(".agentignore", "hidden.txt\n");
    fixture.write("hidden.txt", "do not disclose");
    fixture.write("visible.txt", "visible");
    auto tool = with_path_visibility(std::make_shared<ReadTool>());
    const auto listing = tool->execute(R"({"path":".","view":"auto"})", fixture.context());
    CHECK_THAT(listing, ContainsSubstring("visible.txt"));
    CHECK(listing.find("hidden.txt") == std::string::npos);
    CHECK_THAT(tool->execute(R"({"path":"hidden.txt","view":"auto"})", fixture.context()), ContainsSubstring("error"));
}
TEST_CASE("Unified read preserves URL text and propagates its policy to source-capable transports", "[read][resources]") {
    struct Backend final : web::IWebFetchBackend {
        mutable std::vector<web::FetchRequest> requests;
        bool preserves_bytes() const noexcept override { return true; }
        std::string_view name() const noexcept override { return "test-source-fetch"; }
        bool supports(const ToolInvocationContext&) const override { return true; }
        std::expected<web::FetchResponse, std::string> fetch(const web::FetchRequest& request, const ToolInvocationContext&) const override {
            requests.push_back(request);
            return web::FetchResponse{.final_url = request.url, .content_type = "text/plain", .text = "alpha\r\n  beta\n", .status_code = 200};
        }
    };
    Fixture fixture;
    auto backend = std::make_shared<Backend>();
    web::WebAccess web({}, {backend});
    ReadTool tool(read::ResourceReader(core::agent::ToolResultStore{}, &web), read::ReaderWorker{});
    const auto result = tool.execute(R"({"path":"https://example.com/source.txt","offset_line":2,"limit_lines":1})", fixture.context());
    CHECK(field(result, "content") == "  beta\n");
    REQUIRE(backend->requests.size() == 1);
    CHECK(backend->requests[0].policy_tool == "read");
    CHECK(backend->requests[0].preserve_bytes);

    // A URL written as text reaches the transport encoded, not refused.
    const auto spaced = tool.execute(R"({"path":"https://example.com/search?q=two words"})", fixture.context());
    CHECK_THAT(field(spaced, "content"), ContainsSubstring("beta"));
    REQUIRE(backend->requests.size() == 2);
    CHECK(backend->requests[1].url == "https://example.com/search?q=two%20words");
}

TEST_CASE("Unified read bounds remote slices at the fetch presentation cap",
          "[read][resources][web]") {
    struct Backend final : web::IWebFetchBackend {
        bool preserves_bytes() const noexcept override { return true; }
        std::string_view name() const noexcept override { return "test-bulk-fetch"; }
        bool supports(const ToolInvocationContext&) const override { return true; }
        std::expected<web::FetchResponse, std::string> fetch(const web::FetchRequest& request, const ToolInvocationContext&) const override {
            std::string body;
            for (int i = 0; i < 8000; ++i) body += "remote line " + std::to_string(i) + " with filler text\n";
            return web::FetchResponse{.final_url = request.url, .content_type = "text/plain", .text = std::move(body), .status_code = 200};
        }
    };
    Fixture fixture;
    auto backend = std::make_shared<Backend>();
    web::WebAccess web({}, {backend});
    ReadTool tool(read::ResourceReader(core::agent::ToolResultStore{}, &web), read::ReaderWorker{});
    simdjson::dom::parser parser;

    // A line slice must not import more remote bytes than fetch_url returns.
    const auto remote = tool.execute(
        R"({"path":"https://example.com/bulk.txt","offset_line":1,"limit_lines":8000})",
        fixture.context());
    CHECK(field(remote, "content").size() <= read::kMaxRemoteSliceChars);
    bool remote_partial = false;
    REQUIRE(parser.parse(remote).value()["partial"].get(remote_partial) == simdjson::SUCCESS);
    CHECK(remote_partial);

    // The same slice of a local file keeps the exact-recovery ceiling.
    std::string source;
    for (int i = 0; i < 8000; ++i) source += "local line " + std::to_string(i) + " with filler text\n";
    fixture.write("bulk.txt", source);
    const auto local = tool.execute(
        R"({"path":"bulk.txt","view":"auto","offset_line":1,"limit_lines":8000})",
        fixture.context());
    CHECK(field(local, "content").size() > read::kMaxRemoteSliceChars);
    uint64_t reported_lines = 0;
    REQUIRE(parser.parse(local).value()["sources"].at(0)["lines"].get(reported_lines) == simdjson::SUCCESS);
    CHECK(reported_lines == 8000);
}

TEST_CASE("Unified read stops waiting on a reader that ignores cancellation",
          "[read][worker]") {
    struct StubbornReader final : core::llm::LLMProvider {
        void stream_response(const core::llm::ChatRequest&,
                             std::function<void(const core::llm::StreamChunk&)>) override {
            // Deliberately unresponsive: cancel() is a no-op, as it is for a
            // provider blocked in a socket read.
            std::this_thread::sleep_for(std::chrono::seconds(2));
        }
        void cancel() override { }
        bool should_estimate_cost() const override { return false; }
    };
    Fixture fixture;
    auto provider = std::make_shared<StubbornReader>();
    read::ReaderWorker worker([provider]() -> std::expected<read::WorkerProfile, std::string> {
        return read::WorkerProfile{provider, "local-reader", "test-reader"};
    }, std::chrono::milliseconds(30));
    const std::vector<read::Resource> sources{{.text = "one\ntwo\n"}};

    const auto started_at = std::chrono::steady_clock::now();
    auto answer = worker.answer(sources, "Explain", {.session_context = fixture.context()});
    const auto elapsed = std::chrono::steady_clock::now() - started_at;

    REQUIRE_FALSE(answer);
    CHECK_THAT(answer.error(), ContainsSubstring("timed out"));
    // The turn is released at the deadline plus its bounded grace, never when
    // the orphaned request finally returns.
    CHECK(elapsed < std::chrono::seconds(1));
}

// ─── Reader profile resolution (pure policy) ─────────────────────────────────

namespace {
read::ReaderProfileSelection resolve(const core::config::AppConfig& config) {
    auto selection = read::resolve_reader_profile(config);
    REQUIRE(selection.has_value());
    return std::move(*selection);
}
core::llm::routing::RouteCandidate candidate(std::string provider,
                                             std::string model,
                                             std::string tier = {}) {
    return {.provider = std::move(provider), .model = std::move(model), .tier = std::move(tier)};
}
} // namespace

TEST_CASE("Reader profile prefers explicit subagents.reader configuration", "[read][reader-profile]") {
    core::config::AppConfig config;
    config.subagents["reader"] = {.provider = "ollama", .model = "qwen3"};
    config.router.default_policy = "main";
    config.router.policies["main"] = {.name = "main", .defaults = {candidate("openai", "gpt-5")}};
    const auto selection = resolve(config);
    CHECK(selection.provider == "ollama");
    CHECK(selection.model == "qwen3");
    CHECK(selection.effort.empty());
}

TEST_CASE("Reader effort applies to whichever model answers", "[read][reader-profile][effort]") {
    core::config::AppConfig config;
    config.subagents["reader"] = {.provider = "ollama", .model = "qwen3", .reasoning_effort = "low"};
    CHECK(resolve(config).effort == "low");

    config.subagents["reader"] = {.reasoning_effort = "none"};
    config.router.default_policy = "main";
    config.router.policies["main"] = {.name = "main", .defaults = {candidate("openai", "gpt-6-luna", "fast")}};
    const auto routed = resolve(config);
    CHECK(routed.model == "gpt-6-luna");
    CHECK(routed.effort == "none");
}

TEST_CASE("Reader profile falls back to the routing fast-tier candidate", "[read][reader-profile]") {
    core::config::AppConfig config;
    SECTION("disabled reader profile defers to routing") {
        config.subagents["reader"] = {.provider = "ollama", .model = "qwen3", .enabled = false};
    }
    SECTION("incomplete reader profile defers to routing") {
        config.subagents["reader"] = {.provider = "ollama"};
    }
    config.router.default_policy = "main";
    config.router.policies["main"] = {
        .name = "main",
        .defaults = {candidate("anthropic", "claude-opus-4", "powerful"),
                     candidate("openai", "gpt-5-mini", "fast")},
    };
    const auto selection = resolve(config);
    CHECK(selection.provider == "openai");
    CHECK(selection.model == "gpt-5-mini");
}

TEST_CASE("Reader profile fast tier is searched in rules when absent from defaults", "[read][reader-profile]") {
    core::config::AppConfig config;
    config.router.policies["main"] = {
        .name = "main",
        .defaults = {candidate("anthropic", "claude-opus-4")},
        .rules = {{
            .name = "codegen",
            .candidates = {candidate("openai", "gpt-5-mini", "fast")},
        }},
    };
    const auto selection = resolve(config);
    CHECK(selection.provider == "openai");
    CHECK(selection.model == "gpt-5-mini");
}

TEST_CASE("Reader profile never borrows an unpinned routing candidate", "[read][reader-profile]") {
    // An unpinned candidate says nothing about cost. Borrowing the first
    // default sent every question to the built-in policy's Grok model, which
    // failed with HTTP 402 for anyone without xAI credits.
    core::config::AppConfig config;
    config.router.enabled = true;
    config.router.default_policy = "smart-code";
    config.router.policies["smart-code"] = {
        .name = "smart-code",
        .defaults = {candidate("grok", "grok-4.6"), candidate("anthropic", "claude-opus-4", "powerful")},
        .rules = {{.name = "quick", .candidates = {candidate("grok-mini-fast", "grok-3-mini-fast")}}},
    };
    const auto selection = read::resolve_reader_profile(config);
    REQUIRE_FALSE(selection.has_value());
    CHECK_THAT(selection.error(), ContainsSubstring("subagents.reader"));
}

TEST_CASE("Reader profile selects policies deterministically without a named default", "[read][reader-profile]") {
    core::config::AppConfig config;
    config.router.policies["zebra"] = {.name = "zebra", .defaults = {candidate("zai", "glm", "fast")}};
    config.router.policies["alpha"] = {.name = "alpha", .defaults = {candidate("ollama", "qwen3", "fast")}};
    const auto selection = resolve(config);
    CHECK(selection.provider == "ollama");
}

TEST_CASE("Reader profile reports both configuration paths when nothing resolves", "[read][reader-profile]") {
    core::config::AppConfig config;
    const auto selection = read::resolve_reader_profile(config);
    REQUIRE_FALSE(selection.has_value());
    CHECK_THAT(selection.error(), ContainsSubstring("subagents.reader"));
    CHECK_THAT(selection.error(), ContainsSubstring("fast-tier"));
}

/**
 * Which files count as instructions is the steering tables' decision, not this
 * tool's. `is_instruction_resource` used to name AGENTS.md and CLAUDE.md
 * itself, so the other six steering names were treated as ordinary source:
 * a different size cap, and eligibility for worker routing that the guard would
 * then have to undo. Deriving from the tables removes the second list.
 */
TEST_CASE("read treats every steering name as an instruction resource", "[read][resources]") {
    for (const auto& name : core::context::hierarchical_steering_names()) {
        INFO("steering name: " << name);
        CHECK(read::is_instruction_resource(name));
    }
    for (const auto& name : core::context::root_steering_names()) {
        INFO("steering name: " << name);
        CHECK(read::is_instruction_resource(name));
    }

    // The steering directory counts by location, whatever the file is called.
    CHECK(read::is_instruction_resource("/repo/.filo/steering/style.md"));
    // Case-insensitively, because discovery is.
    CHECK(read::is_instruction_resource("agents.md"));
    CHECK(read::is_instruction_resource("Agents.MD"));

    // A skill manifest is an instruction resource but is *not* steering: the two
    // concepts overlap without being equal, and neither may absorb the other.
    CHECK(read::is_instruction_resource("SKILL.md"));
    CHECK_FALSE(core::context::is_steering_candidate("SKILL.md"));

    CHECK_FALSE(read::is_instruction_resource("src/main.cpp"));
    CHECK_FALSE(read::is_instruction_resource("README.md"));
}

/**
 * A steering *directory* is a location, not instruction text.
 *
 * `read` with the default view lists directories, while `is_instruction_resource`
 * diverts a single path to the verbatim text reader — so claiming the directory
 * itself turned `read .filo/steering` into "path is not a regular file" instead
 * of a listing. The files inside it are unaffected: they stay verbatim.
 */
TEST_CASE("read lists the steering directory instead of treating it as a file", "[read][resources]") {
    Fixture fixture;
    std::filesystem::create_directories(fixture.root / ".filo" / "steering");
    fixture.write(".filo/steering/style.md", "# Style\n");

    CHECK_FALSE(read::is_instruction_resource(".filo/steering"));
    CHECK(read::is_instruction_resource(".filo/steering/style.md"));

    ReadTool tool;
    const auto listing = tool.execute(R"({"path":".filo/steering","view":"auto"})", fixture.context());
    CHECK(listing.find("not a regular file") == std::string::npos);
    CHECK_THAT(listing, ContainsSubstring("style.md"));
}

TEST_CASE("Unified read slices keep line endings and bound a single huge line", "[read][resources]") {
    Fixture fixture;
    fixture.write("lines.txt", "alpha\r\nbeta\nlast");
    ReadTool tool;
    CHECK(field(tool.execute(R"({"path":"lines.txt","offset_line":1,"limit_lines":1})", fixture.context()), "content")
        == "alpha\r\n");

    fixture.write("wide-line.txt", std::string(2 * 1024 * 1024, 'x'));
    const auto wide = field(tool.execute(
        R"({"path":"wide-line.txt","offset_line":1,"limit_lines":1})", fixture.context()), "content");
    CHECK(wide.size() < read::kMaxSliceChars + 80);
    CHECK_THAT(wide, ContainsSubstring("TRUNCATED"));
    CHECK(wide.find(std::string(read::kMaxSliceChars + 1, 'x')) == std::string::npos);

    std::string skipped(1024 * 1024, 'y');
    skipped += "\nwanted\n";
    fixture.write("skipped-line.txt", skipped);
    CHECK(field(tool.execute(
        R"({"path":"skipped-line.txt","offset_line":2,"limit_lines":1})", fixture.context()), "content")
        == "wanted\n");
}

TEST_CASE("Unified read truncates whole files on a UTF-8 boundary", "[read][resources]") {
    Fixture fixture;
    std::string data(1024 * 1024 - 1, 'a');
    data += "\xC3\xA9";
    data += "TAIL";
    fixture.write("utf8.txt", data);
    ReadTool tool;
    const auto content = field(tool.execute(R"({"path":"utf8.txt"})", fixture.context()), "content");
    CHECK_THAT(content, ContainsSubstring("TRUNCATED"));
    CHECK(content.find("TAIL") == std::string::npos);
    CHECK(content.find("\xEF\xBF\xBD") == std::string::npos);
    CHECK(content.find('\xC3') == std::string::npos);
}

TEST_CASE("Unified read prefers a numeric notebook cell id over the same index", "[read][resources]") {
    Fixture fixture;
    fixture.write("ids.ipynb", R"({"cells":[{"id":"other","cell_type":"markdown","source":"INDEX1\n"},{"id":"1","cell_type":"code","source":"BYID\n"}]})");
    ReadTool tool;
    const auto by_id = tool.execute(R"({"path":"ids.ipynb","select":{"cell":"1"}})", fixture.context());
    CHECK_THAT(field(by_id, "content"), ContainsSubstring("BYID"));
    CHECK(field(by_id, "content").find("INDEX1") == std::string::npos);

    fixture.write("order.ipynb", R"({"cells":[{"id":"a","cell_type":"markdown","source":"FIRST\n"},{"id":"b","cell_type":"code","source":"SECOND\n"}]})");
    CHECK_THAT(field(tool.execute(R"({"path":"order.ipynb","select":{"cell":"2"}})", fixture.context()), "content"),
        ContainsSubstring("SECOND"));
}

TEST_CASE("Unified read directory listings hide symlinks that leave the workspace", "[read][resources]") {
    Fixture fixture;
    fixture.write("visible.txt", "visible\n");
    std::filesystem::create_directory(fixture.root / "nested");
#ifndef _WIN32
    std::error_code ec;
    std::filesystem::create_symlink("/etc/passwd", fixture.root / "escape", ec);
    if (ec) SKIP("Symlink creation is unavailable in this environment");
#endif
    ReadTool tool;
    const auto listing = tool.execute(R"({"path":".","view":"auto"})", fixture.context());
    CHECK_THAT(listing, ContainsSubstring("visible.txt"));
    CHECK_THAT(listing, ContainsSubstring("nested/"));
#ifndef _WIN32
    CHECK(listing.find("escape") == std::string::npos);
#endif
    CHECK_THAT(tool.execute(R"({"path":"missing.txt","view":"auto"})", fixture.context()),
        ContainsSubstring("does not exist"));
}

TEST_CASE("Reader excludes retry metadata and abandoned output", "[read][worker][retry]") {
    Fixture fixture;
    fixture.write("retry.cpp", "// retry policy\nconst int limit = 3;\n");
    auto provider = std::make_shared<RecordingReader>();
    provider->retry = true;
    ReadTool tool(read::ResourceReader{}, worker_for(provider));
    const auto output = tool.execute(R"({"path":"retry.cpp","question":"What is the retry limit?"})", fixture.context());
    CHECK(field(output, "read_view") == "answer");
    CHECK_THAT(output, ContainsSubstring("The retry limit is three."));
    CHECK_THAT(output, !ContainsSubstring("Retrying upstream"));
    CHECK_THAT(output, !ContainsSubstring("Abandoned attempt"));
}

TEST_CASE("Reader failure names the provider and keeps its reason", "[read][worker][regression]") {
    // A reader account out of credits used to surface only as a bare
    // "[HTTP] Error status=402" on stderr and a generic fallback reason.
    Fixture fixture;
    fixture.write("retry.cpp", "// retry policy\nconst int limit = 3;\n");
    auto provider = std::make_shared<RecordingReader>();
    provider->fail_with = "\n[xAI API Error 402: You have run out of credits.]";
    ReadTool tool(read::ResourceReader{}, worker_for(provider));
    const auto output = tool.execute(R"({"path":"retry.cpp","question":"What is the retry limit?"})", fixture.context());
    const auto reason = field(output, "fallback_reason");
    CHECK_THAT(reason, ContainsSubstring("local-reader · test-reader"));
    CHECK_THAT(reason, ContainsSubstring("402: You have run out of credits"));
    CHECK_THAT(output, ContainsSubstring("const int limit = 3;"));
}

TEST_CASE("read offers question only while a reader model is configured", "[read][reader-profile][regression]") {
    // An advertised question with no reader always fell back to an outline:
    // about forty wasted round trips a month in real sessions.
    Fixture fixture;
    const auto project = fixture.root / "project";
    std::filesystem::create_directories(project / ".filo");
    auto& config = core::config::ConfigManager::get_instance();
    const auto load = [&](std::string_view json) {
        std::ofstream(project / ".filo" / "config.json") << json;
        config.load(project);
    };
    {
        test_support::ScopedEnvVar xdg_config("XDG_CONFIG_HOME", (fixture.root / "xdg-config").string());
        test_support::ScopedEnvVar xdg_data("XDG_DATA_HOME", (fixture.root / "xdg-data").string());
        ReadTool tool;

        load(R"({"subagents":{"reader":{"provider":"openai","model":"gpt-6-luna"}}})");
        auto definition = tool.get_definition();
        CHECK_THAT(definition.input_schema, ContainsSubstring("\"question\""));
        CHECK_THAT(definition.description, ContainsSubstring("question"));

        load("{}");
        definition = tool.get_definition();
        CHECK_THAT(definition.input_schema, !ContainsSubstring("question"));
        CHECK_THAT(definition.description, !ContainsSubstring("question"));
        simdjson::dom::parser parser;
        CHECK(parser.parse(definition.input_schema).error() == simdjson::SUCCESS);
        // Without the option, a stray question is an unknown argument, not a
        // silent fallback.
        CHECK_FALSE(core::tools::schema::validate_arguments(
            definition, R"({"path":"a.txt","question":"why?"})").has_value());
    }
    config.load();
}

TEST_CASE("Reader citations are cut to supplied lines instead of discarding the answer", "[read][worker][regression]") {
    // GPT-6-luna answered correctly but cited a range crossing one omitted
    // line, or longer than 12 lines; the whole answer used to be thrown away.
    Fixture fixture;
    std::string text;
    for (int i = 1; i <= 4000; ++i) text += "// unrelated boilerplate for fixture line\n";
    for (int i = 1; i <= 30; ++i) text += std::format("int retry_limit_part_{} = {};\n", i, i);
    fixture.write("large.cpp", text);
    auto provider = std::make_shared<RecordingReader>();
    // 3990..4002 crosses omitted boilerplate; 4001..4030 is 30 lines long;
    // source 7 does not exist.
    provider->response = R"({"answer":"Thirty parts.","citations":[)"
        R"({"source":1,"first_line":3990,"last_line":4002},)"
        R"({"source":1,"first_line":4001,"last_line":4030},)"
        R"({"source":7,"first_line":1,"last_line":1}]})";
    ReadTool tool(read::ResourceReader{}, worker_for(provider));
    const auto result = tool.execute(R"({"path":"large.cpp","question":"What are the retry_limit_part values?"})", fixture.context());
    INFO(result);
    REQUIRE(field(result, "read_view") == "answer");
    simdjson::dom::parser parser;
    const auto doc = parser.parse(result).value();
    CHECK(doc["citations_trimmed"].get_bool().value());
    for (auto citation : doc["citations"].get_array().value()) {
        const auto first = citation["first_line"].get_int64().value();
        const auto last = citation["last_line"].get_int64().value();
        CHECK(last - first < 12);
        // Every quoted line is one the reader was actually given.
        for (auto line = first; line <= last; ++line)
            CHECK_THAT(provider->requests.back().messages.back().content,
                       ContainsSubstring(std::format("\\n{}: ", line)));
    }
    CHECK(provider->requests.back().messages.back().content.find("\\n3990: ") == std::string::npos);
}

TEST_CASE("Evidence selection favors rare question terms and keeps their surroundings", "[read][worker]") {
    // A term on most lines ("provider") must not crowd out the one place the
    // rare term ("smart_code") appears, nor the lines that follow it.
    read::Resource source{.uri = "config.cpp", .kind = "text"};
    for (int i = 0; i < 3000; ++i) source.text += std::format("provider_{} = default_model();\n", i);
    source.text += "policy smart_code {\n  first = grok;\n  second = openai;\n}\n";
    for (int i = 0; i < 3000; ++i) source.text += std::format("provider_late_{} = default_model();\n", i);
    const std::array sources{source};
    const auto evidence = read::select_evidence(sources, "Which provider is first in the smart_code default policy?", 8000);
    CHECK_THAT(evidence.text, ContainsSubstring("3001: policy smart_code {"));
    CHECK_THAT(evidence.text, ContainsSubstring("3002:   first = grok;"));
    CHECK_THAT(evidence.text, ContainsSubstring("3003:   second = openai;"));
}
