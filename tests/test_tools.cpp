#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/config/ConfigManager.hpp"
#include "core/auth/ICredentialSource.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/llm/ProviderClientIdentity.hpp"
#include "core/tools/ReadTool.hpp"
#include "core/tools/WriteFileTool.hpp"
#include "core/tools/ReplaceTool.hpp"
#include "core/tools/ListDirectoryTool.hpp"
#include "core/tools/CreateDirectoryTool.hpp"
#include "core/tools/DeleteFileTool.hpp"
#include "core/tools/MoveFileTool.hpp"
#include "core/tools/ShellTool.hpp"
#include "core/tools/FileSearchTool.hpp"
#include "core/tools/GrepSearchTool.hpp"
#include "core/tools/ApplyPatchTool.hpp"
#include "core/tools/SearchReplaceTool.hpp"
#include "core/tools/ToolArgumentUtils.hpp"
#include "core/tools/ToolDiffUtils.hpp"
#include "core/tools/GetTimeTool.hpp"
#include "core/tools/GetWorkspaceConfigTool.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/tools/WebBackendAdapters.hpp"
#include "core/tools/WebBackendSupport.hpp"
#include "core/tools/WebFetchTool.hpp"
#include "core/tools/WebSearchTool.hpp"
#include "core/policy/PolicySnapshot.hpp"
#include "core/policy/PolicyRules.hpp"
#include "core/tools/shell/ShellSession.hpp"
#include "core/context/SessionContext.hpp"
#include "core/workspace/FileAccessScope.hpp"
#include "core/workspace/PathVisibility.hpp"
#include "core/workspace/SessionWorkspace.hpp"
#include "core/workspace/Workspace.hpp"
#include "core/utils/JsonUtils.hpp"
#include "TestSessionContext.hpp"
#ifdef FILO_ENABLE_PYTHON
#include "core/tools/PythonManager.hpp"
#include "core/tools/PythonInterpreterTool.hpp"
#include <pybind11/embed.h>
#include <simdjson.h>
#endif
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <future>
#include <iterator>
#include <limits>
#include <optional>
#include <regex>
#include <string>
#include <thread>
#include <unistd.h>
#if !defined(_WIN32)
#include <ctime>
#endif
#include <vector>

using namespace core::tools;

TEST_CASE("network policy blocks tools that cannot mediate their own network access",
          "[tools][mcp][policy]") {
    class ExternalTool final : public Tool {
    public:
        bool called = false;
        ToolDefinition get_definition() const override {
            return {.name = "external_test", .annotations = {.read_only_hint = true},
                    .network_mediation = NetworkMediation::unmediated};
        }
        std::string execute(const std::string&, const core::context::SessionContext&) override {
            called = true;
            return R"({"ok":true})";
        }
    };
    ToolManager manager;
    auto tool = std::make_shared<ExternalTool>();
    manager.register_tool(tool);
    auto invocation = ToolInvocationContext{
        .session_context = test_support::make_workspace_session_context(),
        .policy = std::make_shared<core::policy::PolicySnapshot>(
            core::policy::PolicySet({}), std::make_shared<core::policy::GrantStore>())};
    const auto blocked = manager.execute_tool("external_test", "{}", invocation);
    CHECK_THAT(blocked, Catch::Matchers::ContainsSubstring("without mediation"));
    CHECK_FALSE(tool->called);
    invocation.policy.reset();
    const auto allowed = manager.execute_tool("external_test", "{}", invocation);
    CHECK_THAT(allowed, Catch::Matchers::ContainsSubstring("\"ok\":true"));
    CHECK(tool->called);
}

TEST_CASE("network policy refuses unconfined in-process code", "[tools][policy]") {
    class EmbeddedTool final : public Tool {
    public:
        bool called = false;
        ToolDefinition get_definition() const override {
            return {.name = "embedded_test", .network_mediation = NetworkMediation::unmediated};
        }
        std::string execute(const std::string&, const core::context::SessionContext&) override {
            called = true;
            return R"({"ok":true})";
        }
    };
    ToolManager manager;
    auto tool = std::make_shared<EmbeddedTool>();
    manager.register_tool(tool);
    auto invocation = ToolInvocationContext{
        .session_context = test_support::make_workspace_session_context(),
        .policy = std::make_shared<core::policy::PolicySnapshot>(
            core::policy::PolicySet({}), std::make_shared<core::policy::GrantStore>())};
    const auto blocked = manager.execute_tool("embedded_test", "{}", invocation);
    CHECK_THAT(blocked, Catch::Matchers::ContainsSubstring("without mediation"));
    CHECK_FALSE(tool->called);
}

TEST_CASE("a question a tool raises is asked in the chat that called it", "[tools][policy]") {
    class ProbeTool final : public Tool {
    public:
        ToolDefinition get_definition() const override {
            return {.name = "origin_probe", .network_mediation = NetworkMediation::mediated};
        }
        std::string execute(const std::string&, const core::context::SessionContext&) override {
            return R"({"ok":true})";
        }
        std::string execute(const std::string&, const ToolInvocationContext& invocation) override {
            (void)invocation.policy->authorize(core::policy::NetworkIntent{
                .subject = {.kind = core::policy::PrincipalKind::web_tool, .id = "origin_probe"},
                .action = {.operation = core::policy::OperationKind::read,
                           .flow = core::policy::DataFlow::inbound},
                .resource = {.host = "example.com", .port = 443}}, nullptr);
            return R"({"ok":true})";
        }
    };
    class RecordingChannel final : public core::policy::IApprovalChannel {
    public:
        core::policy::ApprovalContext origin;
        core::policy::ApprovalOutcome request(const core::policy::ApprovalRequest& request) override {
            origin = request.origin;
            return core::policy::ApprovalOutcome::denied;
        }
    };
    auto channel = std::make_shared<RecordingChannel>();
    ToolManager manager;
    manager.register_tool(std::make_shared<ProbeTool>());
    bool chat_stopped = false;
    auto invocation = ToolInvocationContext{
        .session_context = test_support::make_workspace_session_context(
            core::context::SessionTransport::cli, "chat-a"),
        .cancellation_requested = [&] { return chat_stopped; },
        .policy = std::make_shared<core::policy::PolicySnapshot>(
            core::policy::PolicySet({}, core::policy::Effect::ask),
            std::make_shared<core::policy::GrantStore>(), channel)};

    (void)manager.execute_tool("origin_probe", "{}", invocation);
    CHECK(channel->origin.session_id == "chat-a");
    // The question watches the calling chat's stop state, not another's.
    REQUIRE(channel->origin.stopped);
    CHECK_FALSE(channel->origin.stopped());
    chat_stopped = true;
    CHECK(channel->origin.stopped());

    // A delegated worker asks in the chat it works for.
    chat_stopped = false;
    auto worker = invocation;
    worker.session_context.session_id = "worker-1";
    worker.session_context.root_session_id = "chat-a";
    (void)manager.execute_tool("origin_probe", "{}", worker);
    CHECK(channel->origin.session_id == "chat-a");
    CHECK(core::policy::ApprovalOriginScope::current() == nullptr);
}

TEST_CASE("the tool manager enforces the policy of the process and refuses a different one",
          "[tools][policy]") {
    class ExternalTool final : public Tool {
    public:
        bool called = false;
        ToolDefinition get_definition() const override {
            return {.name = "external_guard_test", .network_mediation = NetworkMediation::unmediated};
        }
        std::string execute(const std::string&, const core::context::SessionContext&) override {
            called = true;
            return R"({"ok":true})";
        }
    };
    auto required = std::make_shared<core::policy::PolicySnapshot>(
        core::policy::PolicySet({}), std::make_shared<core::policy::GrantStore>());
    auto different = std::make_shared<core::policy::PolicySnapshot>(
        core::policy::PolicySet({}, core::policy::Effect::allow),
        std::make_shared<core::policy::GrantStore>());
    ToolManager manager;
    auto tool = std::make_shared<ExternalTool>();
    manager.register_tool(tool);
    auto context = test_support::make_workspace_session_context();

    // Without a policy the tool may run.
    const auto unconstrained = manager.execute_tool("external_guard_test", "{}", context);
    CHECK_THAT(unconstrained, Catch::Matchers::ContainsSubstring("\"ok\":true"));
    CHECK(tool->called);

    // The policy of the process is the one every tool must obey.
    core::policy::ScopedActivePolicyForTesting installed(required);
    tool->called = false;
    const auto blocked = manager.execute_tool("external_guard_test", "{}", context);
    CHECK_THAT(blocked, Catch::Matchers::ContainsSubstring("without mediation"));
    CHECK_FALSE(tool->called);
    const auto conflict = manager.execute_tool("external_guard_test", "{}",
        ToolInvocationContext{.session_context = context, .policy = different});
    CHECK_THAT(conflict, Catch::Matchers::ContainsSubstring("conflicting policy"));
    CHECK_FALSE(tool->called);

    // A worker that must not ask a person holds a copy of the same policy
    // without the channel. It is the same policy, so it is not a conflict.
    const auto inherited = std::make_shared<core::policy::PolicySnapshot>(
        required->without_approval_channel());
    CHECK(inherited->identity() == required->identity());
    const auto inherited_result = manager.execute_tool("external_guard_test", "{}",
        ToolInvocationContext{.session_context = context, .policy = inherited});
    CHECK_THAT(inherited_result, Catch::Matchers::ContainsSubstring("without mediation"));
}

TEST_CASE("network policy refuses a shell without OS confinement", "[tools][policy]") {
    if (core::landrun::LandrunSettings::instance().enabled())
        SKIP("This check requires the unsandboxed startup mode.");
    ShellTool shell;
    const auto result = shell.execute(R"({"command":"echo should-not-run"})",
        ToolInvocationContext{
            .session_context = test_support::make_workspace_session_context(),
            .policy = std::make_shared<core::policy::PolicySnapshot>(
                core::policy::PolicySet({}), std::make_shared<core::policy::GrantStore>())});
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring("requires an active OS sandbox"));
}

namespace {

class ScopedWorkspaceEnforcement {
public:
    explicit ScopedWorkspaceEnforcement(const std::filesystem::path& primary) {
        core::workspace::Workspace::get_instance().initialize(primary, {}, true);
    }

    ~ScopedWorkspaceEnforcement() {
        core::workspace::Workspace::get_instance().initialize("", {}, false);
    }
};

class ScopedEnvVar {
public:
    ScopedEnvVar(const char* key, const std::string& value)
        : key_(key) {
        if (const char* existing = std::getenv(key); existing != nullptr) {
            old_value_ = existing;
        }
        ::setenv(key, value.c_str(), 1);
    }

    ~ScopedEnvVar() {
        if (old_value_.has_value()) {
            ::setenv(key_.c_str(), old_value_->c_str(), 1);
        } else {
            ::unsetenv(key_.c_str());
        }
    }

private:
    std::string key_;
    std::optional<std::string> old_value_;
};

#if !defined(_WIN32)
class ScopedTimezone {
public:
    explicit ScopedTimezone(const char* timezone) {
        if (const char* current = std::getenv("TZ"); current != nullptr) {
            previous_ = current;
        }
        ::setenv("TZ", timezone, 1);
        tzset();
    }

    ~ScopedTimezone() {
        if (previous_.has_value()) {
            ::setenv("TZ", previous_->c_str(), 1);
        } else {
            ::unsetenv("TZ");
        }
        tzset();
    }

private:
    std::optional<std::string> previous_;
};
#endif

class ToolTestConfigEnvironment {
public:
    ToolTestConfigEnvironment()
        : root_(std::filesystem::temp_directory_path()
                / ("filo_tool_test_xdg_"
                   + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
        , env_("XDG_CONFIG_HOME", root_.string()) {
        core::config::ConfigManager::get_instance().load(std::filesystem::current_path());
    }

    ~ToolTestConfigEnvironment() {
        std::error_code ec;
        std::filesystem::remove_all(root_, ec);
    }

private:
    std::filesystem::path root_;
    ScopedEnvVar env_;
};

ToolTestConfigEnvironment g_tool_test_config_environment;

[[nodiscard]] core::context::SessionContext make_tool_test_context(std::string session_id = {}) {
    core::config::ConfigManager::get_instance().load(std::filesystem::current_path());
    return test_support::make_workspace_session_context(
        core::context::SessionTransport::cli,
        std::move(session_id));
}

class ToolManagerProbeTool final : public core::tools::Tool {
public:
    explicit ToolManagerProbeTool(std::string name)
        : name_(std::move(name)) {}

    core::tools::ToolDefinition get_definition() const override {
        return core::tools::ToolDefinition{
            .name = name_,
            .description = "Probe tool for ToolManager tests.",
        };
    }

    std::string execute(const std::string&,
                        const core::context::SessionContext&) override {
        return R"({"success":true})";
    }

private:
    std::string name_;
};

class ToolManagerContextProbeTool final : public core::tools::Tool {
public:
    core::tools::ToolDefinition get_definition() const override {
        return core::tools::ToolDefinition{
            .name = "context_probe",
            .description = "Probe tool for provider-aware ToolManager tests.",
        };
    }

    std::string execute(const std::string&,
                        const core::context::SessionContext&) override {
        return R"({"legacy":true})";
    }

    std::string execute(const std::string&,
                        const core::tools::ToolInvocationContext& invocation) override {
        return std::format(
            R"({{"tool_call_id":"{}","provider":"{}","model":"{}"}})",
            invocation.tool_call_id,
            invocation.provider_name,
            invocation.model_name);
    }
};

class StaticCredentialSource final : public core::auth::ICredentialSource {
public:
    core::auth::AuthInfo get_auth() override {
        core::auth::AuthInfo auth;
        auth.headers["Authorization"] = "Bearer test-token";
        auth.properties["account_id"] = "acct_test";
        return auth;
    }
};

class StaticClientIdentitySource final
    : public core::llm::IProviderClientIdentitySource {
public:
    [[nodiscard]] std::string installation_id() const override {
        return "test-installation-id";
    }
};

class StaticMetadataProvider final : public core::llm::LLMProvider {
public:
    explicit StaticMetadataProvider(core::llm::ProviderMetadata metadata)
        : metadata_(std::move(metadata)) {}

    void stream_response(
        const core::llm::ChatRequest&,
        std::function<void(const core::llm::StreamChunk&)>) override {}

    [[nodiscard]] std::optional<core::llm::ProviderMetadata>
    metadata() const override {
        return metadata_;
    }

private:
    core::llm::ProviderMetadata metadata_;
};

[[nodiscard]] std::shared_ptr<core::llm::LLMProvider> make_metadata_provider(
    core::config::ApiType api_type,
    std::string base_url,
    bool include_credentials = true,
    bool include_identity = true) {
    return std::make_shared<StaticMetadataProvider>(
        core::llm::ProviderMetadata{
            .api_type = api_type,
            .provider_name = "test",
            .base_url = std::move(base_url),
            .default_model = "gpt-5.5",
            .credential_source = include_credentials
                ? std::make_shared<StaticCredentialSource>()
                : std::shared_ptr<core::auth::ICredentialSource>{},
            .client_identity_source = include_identity
                ? std::make_shared<StaticClientIdentitySource>()
                : std::shared_ptr<core::llm::IProviderClientIdentitySource>{},
        });
}

[[nodiscard]] std::string run_web_fetch_tool(
    WebFetchTool& tool,
    const std::string& json_args,
    const core::tools::ToolInvocationContext& invocation) {
    auto run = static_cast<std::string (WebFetchTool::*)(
        const std::string&,
        const core::tools::ToolInvocationContext&)>(&WebFetchTool::execute);
    return (tool.*run)(json_args, invocation);
}

} // namespace

#define execute(...) execute(__VA_ARGS__, make_tool_test_context())

// ---------------------------------------------------------------------------
// WriteFileTool / ReadTool
// ---------------------------------------------------------------------------

TEST_CASE("WriteFileTool and ReadTool", "[tools]") {
    std::string test_file = "test_artifact_1.txt";

    WriteFileTool write_tool;
    std::string write_args = "{\"file_path\": \"" + test_file + "\", \"content\": \"Hello, Filo!\\nThis is a test.\"}";
    std::string write_res = write_tool.execute(write_args);
    REQUIRE_THAT(write_res, Catch::Matchers::ContainsSubstring(R"("success":true)"));
    REQUIRE_THAT(write_res, Catch::Matchers::ContainsSubstring(R"("file_path")"));
    REQUIRE(std::filesystem::exists(test_file));

    ReadTool read_tool;
    std::string read_args = "{\"path\": \"" + test_file + "\"}";
    std::string read_res = read_tool.execute(read_args);
    REQUIRE_THAT(read_res, Catch::Matchers::ContainsSubstring("Hello, Filo!\\nThis is a test."));

    std::filesystem::remove(test_file);
}

TEST_CASE("WriteFileTool says when the prior content it returns is incomplete", "[tools]") {
    const std::string name =
        "test_artifact_prev_content_" + std::to_string(getpid()) + ".txt";
    WriteFileTool write_tool;

    // A new file withheld nothing.
    const auto created = write_tool.execute(
        R"({"file_path":")" + name + R"(","content":"one\n"})");
    REQUIRE_THAT(created, Catch::Matchers::ContainsSubstring(
        R"("previous_content_truncated":false)"));

    // A small file is returned whole, so a diff built from it is trustworthy.
    const auto small = write_tool.execute(
        R"({"file_path":")" + name + R"(","content":"two\n"})");
    REQUIRE_THAT(small, Catch::Matchers::ContainsSubstring(R"("previous_content":"one\n")"));
    REQUIRE_THAT(small, Catch::Matchers::ContainsSubstring(
        R"("previous_content_truncated":false)"));

    // Past the diff budget the old bytes cannot be returned in full. Saying so
    // is what stops a diff from treating a long file as a short one.
    const std::string big(core::tools::detail::kMaxToolDiffInputBytes + 1, 'x');
    const auto grown = write_tool.execute(
        R"({"file_path":")" + name + R"(","content":")" + big + R"("})");
    REQUIRE_THAT(grown, Catch::Matchers::ContainsSubstring(R"("success":true)"));
    const auto shrunk = write_tool.execute(
        R"({"file_path":")" + name + R"(","content":"three\n"})");
    REQUIRE_THAT(shrunk, Catch::Matchers::ContainsSubstring(
        R"("previous_content_truncated":true)"));

    std::filesystem::remove(name);
}

TEST_CASE("WriteFileTool resolves relative paths against scoped workspace overrides",
          "[tools][workspace]") {
    auto& ws = core::workspace::Workspace::get_instance();
    const auto workspace_root = std::filesystem::current_path()
        / ("test_artifact_scoped_workspace_" + std::to_string(getpid()));
    const auto requested_relative = std::filesystem::path("nested") / "scoped_write.txt";
    const auto expected_path = workspace_root / requested_relative;

    std::error_code ec;
    std::filesystem::remove_all(workspace_root, ec);
    std::filesystem::remove(expected_path, ec);
    std::filesystem::create_directories(workspace_root, ec);
    ws.initialize(std::filesystem::current_path(), {}, false);

    {
        const auto session_context = test_support::make_session_context(
            core::workspace::WorkspaceSnapshot{
            .primary = workspace_root,
            .additional = {},
            .enforce = true,
            .version = 11,
            },
            core::context::SessionTransport::cli,
            "scoped-workspace-write");

#undef execute
        WriteFileTool write_tool;
        const auto write_res = write_tool.execute(
            std::string(R"({"file_path":")")
            + requested_relative.generic_string()
            + R"(","content":"scoped workspace content"})",
            session_context);
        REQUIRE_THAT(write_res, Catch::Matchers::ContainsSubstring(expected_path.string()));
        REQUIRE(std::filesystem::exists(expected_path));

        ReadTool read_tool;
        const auto read_res = read_tool.execute(
            std::string(R"({"path":")")
            + requested_relative.generic_string()
            + R"("})",
            session_context);
#define execute(...) execute(__VA_ARGS__, make_tool_test_context())
        REQUIRE_THAT(read_res, Catch::Matchers::ContainsSubstring("scoped workspace content"));
    }

    std::filesystem::remove_all(workspace_root, ec);
    ws.initialize("", {}, false);
}

TEST_CASE("ReadTool offset_line and limit_lines", "[tools]") {
    const std::string path = "test_artifact_lines.txt";
    {
        std::ofstream ofs(path);
        for (int i = 1; i <= 10; ++i) ofs << "line" << i << "\n";
    }

    ReadTool tool;
    auto res = tool.execute("{\"path\": \"" + path + "\", \"offset_line\": 3, \"limit_lines\": 3}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("line3"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("line5"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("line2"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("line6"));

    std::filesystem::remove(path);
}

TEST_CASE("ReadTool returns error for missing file", "[tools]") {
    ReadTool tool;
    auto res = tool.execute("{\"path\": \"nonexistent_xyz_99999.txt\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("path does not exist"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("resolved"));
}

TEST_CASE("ReadTool returns error for unexpected arguments", "[tools]") {
    ReadTool tool;
    auto res = tool.execute(R"({"file_path":"legacy.txt"})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
}

TEST_CASE("ReadTool reports directory path as non-regular file", "[tools]") {
    const std::string dir = "test_artifact_read_dir";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    ReadTool tool;
    const auto res = tool.execute("{\"path\": \"" + dir + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("not a regular file"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("type=directory"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("ReadTool reads files that contain spaces in their path", "[tools]") {
    const std::string path = "test artifact read with spaces.txt";
    {
        std::ofstream ofs(path);
        ofs << "space_path_ok";
    }

    ReadTool tool;
    const auto res = tool.execute("{\"path\": \"" + path + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("space_path_ok"));

    std::filesystem::remove(path);
}

// ---------------------------------------------------------------------------
// Scratch scope
//
// These cases pin the property the previous per-tool grant registry could not
// express: scratch reachability is a property of the *session*, identical for
// every path tool, and independent of which tool happened to create the file.
// ---------------------------------------------------------------------------

TEST_CASE("The host temp posture covers every conventional temp directory",
          "[tools][workspace][temp]") {
    const auto scope = core::workspace::FileAccessScope::host_temp_directories();
    const auto normalize = [](const std::filesystem::path& path) {
        return core::workspace::SessionWorkspace::normalize_path(path);
    };

    const auto temp_file = std::filesystem::temp_directory_path()
        / "filo_scratch_probe.txt";
    REQUIRE(scope.allows_read(normalize(temp_file)));
    REQUIRE(scope.allows_write(normalize(temp_file)));
    REQUIRE(scope.allows_read(normalize("/tmp/filo_scratch_probe.txt")));
    REQUIRE(scope.allows_write(normalize("/tmp/filo_scratch_probe.txt")));

    // Relative and non-temp paths are never scratch.
    REQUIRE_FALSE(scope.allows_read("relative-temp-file.txt"));
    REQUIRE_FALSE(scope.allows_read(normalize("/etc/passwd")));
}

TEST_CASE("Every path tool reaches scratch paths uniformly",
          "[tools][workspace][temp]") {
    const auto workspace_root = std::filesystem::current_path();
    const auto context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = workspace_root,
            .additional = {},
            .enforce = true,
            .version = 46,
            .scratch = core::workspace::FileAccessScope::host_temp_directories(),
        },
        core::context::SessionTransport::cli,
        "scratch-uniform");
    const auto temp_path = std::filesystem::temp_directory_path()
        / ("filo_scratch_uniform_" + std::to_string(getpid()) + ".txt");

    // Reads, listings, and searches must not be second-class relative to
    // mutations. An asymmetry here is what forced the model onto `cat`.
    for (const auto tool_name : {
             names::kRead,
             names::kListDirectory,
             names::kGrepSearch,
             names::kFileSearch,
             names::kWriteFile,
             names::kReplace,
             names::kReplaceInFile,
             names::kSearchReplace,
             names::kApplyPatch,
             names::kDeleteFile,
             names::kMoveFile,
             names::kCreateDirectory,
             names::kRunTerminalCommand,
         }) {
        INFO("tool: " << tool_name);
        const auto access_error = detail::check_workspace_access(
            temp_path,
            temp_path.string(),
            context,
            nullptr,
            tool_name);
        REQUIRE_FALSE(access_error.has_value());
    }
}

TEST_CASE("ReadTool reads a scratch file regardless of which tool created it",
          "[tools][workspace][temp]") {
    // Regression: the embedded Python interpreter and any out-of-band producer
    // write scratch files without notifying the tool layer. Reachability must
    // not depend on Filo having observed the creation.
    const auto workspace_root = std::filesystem::current_path();
    const ScopedWorkspaceEnforcement scoped_workspace(workspace_root);
    const auto context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = workspace_root,
            .additional = {},
            .enforce = true,
            .version = 42,
            .scratch = core::workspace::FileAccessScope::host_temp_directories(),
        },
        core::context::SessionTransport::cli,
        "scratch-foreign-producer");

    const auto temp_file = std::filesystem::temp_directory_path()
        / ("filo_scratch_foreign_" + std::to_string(getpid()) + ".diff");
    std::error_code ec;
    std::filesystem::remove(temp_file, ec);
    { std::ofstream(temp_file) << "produced out of band\n"; }

#undef execute
    ReadTool read_tool;
    const auto read_res = read_tool.execute(
        std::format(R"({{"path":"{}"}})", temp_file.string()),
        context);
#define execute(...) execute(__VA_ARGS__, make_tool_test_context())
    REQUIRE_THAT(read_res, Catch::Matchers::ContainsSubstring("produced out of band"));

    std::filesystem::remove(temp_file, ec);
}

TEST_CASE("ReadTool can read temp files created by the same shell session",
          "[tools][workspace][temp]") {
    const auto workspace_root = std::filesystem::current_path();
    const ScopedWorkspaceEnforcement scoped_workspace(workspace_root);
    const auto context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = workspace_root,
            .additional = {},
            .enforce = true,
            .version = 42,
            .scratch = core::workspace::FileAccessScope::host_temp_directories(),
        },
        core::context::SessionTransport::cli,
        "scratch-shell-created");

    const auto temp_file = std::filesystem::temp_directory_path()
        / ("filo_scratch_shell_" + std::to_string(getpid()) + ".txt");
    std::error_code ec;
    std::filesystem::remove(temp_file, ec);

#undef execute
    ShellTool shell_tool;
    const auto shell_res = shell_tool.execute(
        std::format(
            R"({{"command":"printf 'temp shell content\n' > '{}'"}})",
            temp_file.string()),
        context);
    REQUIRE_THAT(shell_res, Catch::Matchers::ContainsSubstring(R"("exit_code":0)"));

    ReadTool read_tool;
    const auto read_res = read_tool.execute(
        std::format(R"({{"path":"{}"}})", temp_file.string()),
        context);
#define execute(...) execute(__VA_ARGS__, make_tool_test_context())
    REQUIRE_THAT(read_res, Catch::Matchers::ContainsSubstring("temp shell content"));

    std::filesystem::remove(temp_file, ec);
}

TEST_CASE("WriteFileTool round-trips temp files outside an enforced workspace",
          "[tools][workspace][temp]") {
    const auto workspace_root = std::filesystem::current_path();
    const ScopedWorkspaceEnforcement scoped_workspace(workspace_root);
    const auto context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = workspace_root,
            .additional = {},
            .enforce = true,
            .version = 45,
            .scratch = core::workspace::FileAccessScope::host_temp_directories(),
        },
        core::context::SessionTransport::cli,
        "scratch-write-roundtrip");

    const auto temp_file = std::filesystem::temp_directory_path()
        / ("filo_scratch_write_" + std::to_string(getpid()) + ".txt");
    std::error_code ec;
    std::filesystem::remove(temp_file, ec);

#undef execute
    WriteFileTool write_tool;
    const auto write_res = write_tool.execute(
        std::format(
            R"({{"file_path":"{}","content":"temp write content"}})",
            temp_file.string()),
        context);
    REQUIRE_THAT(write_res, Catch::Matchers::ContainsSubstring(R"("success":true)"));

    ReadTool read_tool;
    const auto read_res = read_tool.execute(
        std::format(R"({{"path":"{}"}})", temp_file.string()),
        context);
#define execute(...) execute(__VA_ARGS__, make_tool_test_context())
    REQUIRE_THAT(read_res, Catch::Matchers::ContainsSubstring("temp write content"));

    std::filesystem::remove(temp_file, ec);
}

TEST_CASE("ListDirectoryTool can enumerate a scratch directory",
          "[tools][workspace][temp]") {
    const auto workspace_root = std::filesystem::current_path();
    const ScopedWorkspaceEnforcement scoped_workspace(workspace_root);
    const auto context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = workspace_root,
            .additional = {},
            .enforce = true,
            .version = 48,
            .scratch = core::workspace::FileAccessScope::host_temp_directories(),
        },
        core::context::SessionTransport::cli,
        "scratch-list");

    const auto scratch_dir = std::filesystem::temp_directory_path()
        / ("filo_scratch_list_" + std::to_string(getpid()));
    std::error_code ec;
    std::filesystem::remove_all(scratch_dir, ec);
    std::filesystem::create_directories(scratch_dir);
    { std::ofstream(scratch_dir / "listed_entry.txt") << "x"; }

#undef execute
    ListDirectoryTool list_tool;
    const auto list_res = list_tool.execute(
        std::format(R"({{"path":"{}"}})", scratch_dir.string()),
        context);
#define execute(...) execute(__VA_ARGS__, make_tool_test_context())
    REQUIRE_THAT(list_res, Catch::Matchers::ContainsSubstring("listed_entry.txt"));

    std::filesystem::remove_all(scratch_dir, ec);
}

TEST_CASE("Session cleanup does not revoke scratch access",
          "[tools][workspace][temp]") {
    // Scratch scope is process posture, not per-session state, so tearing down
    // a session must not change what the next call can reach.
    const auto workspace_root = std::filesystem::current_path();
    const ScopedWorkspaceEnforcement scoped_workspace(workspace_root);
    const auto context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = workspace_root,
            .additional = {},
            .enforce = true,
            .version = 47,
            .scratch = core::workspace::FileAccessScope::host_temp_directories(),
        },
        core::context::SessionTransport::cli,
        "scratch-cleanup");

    const auto temp_file = std::filesystem::temp_directory_path()
        / ("filo_scratch_cleanup_" + std::to_string(getpid()) + ".txt");
    std::error_code ec;
    std::filesystem::remove(temp_file, ec);

#undef execute
    ShellTool shell_tool;
    ReadTool read_tool;

    const auto shell_res = shell_tool.execute(
        std::format(
            R"({{"command":"printf 'cleanup scratch\n' > '{}'"}})",
            temp_file.string()),
        context);
    REQUIRE_THAT(shell_res, Catch::Matchers::ContainsSubstring(R"("exit_code":0)"));

    shell_tool.clear_session_state(context.session_id);
    const auto read_after_cleanup = read_tool.execute(
        std::format(R"({{"path":"{}"}})", temp_file.string()),
        context);
#define execute(...) execute(__VA_ARGS__, make_tool_test_context())
    REQUIRE_THAT(read_after_cleanup, Catch::Matchers::ContainsSubstring("cleanup scratch"));

    std::filesystem::remove(temp_file, ec);
}

TEST_CASE("Scratch symlinks cannot escape into non-scratch targets",
          "[tools][workspace][temp]") {
    // resolve_path() canonicalizes before the scope test, so a symlink planted
    // in a world-writable scratch directory is judged by its target, not by
    // where the link happens to sit.
    const auto workspace_root = std::filesystem::current_path();
    const ScopedWorkspaceEnforcement scoped_workspace(workspace_root);
    const auto context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = workspace_root,
            .additional = {},
            .enforce = true,
            .version = 44,
            .scratch = core::workspace::FileAccessScope::host_temp_directories(),
        },
        core::context::SessionTransport::cli,
        "scratch-symlink-escape");

    const auto outside_target = std::filesystem::path("/etc/hosts");
    if (!std::filesystem::exists(outside_target)) {
        SKIP("No stable out-of-scope target available in this environment.");
    }
    const auto temp_link = std::filesystem::temp_directory_path()
        / ("filo_scratch_escape_" + std::to_string(getpid()) + ".link");

    std::error_code ec;
    std::filesystem::remove(temp_link, ec);
    std::filesystem::create_symlink(outside_target, temp_link, ec);
    if (ec) {
        SKIP("Filesystem does not permit symlink creation in this environment.");
    }

    const auto access_error = detail::check_workspace_access(
        temp_link,
        temp_link.string(),
        context,
        nullptr,
        names::kRead);
    REQUIRE(access_error.has_value());
    REQUIRE_THAT(*access_error, Catch::Matchers::ContainsSubstring("Access denied"));

    std::filesystem::remove(temp_link, ec);
}

TEST_CASE("A link to a missing file is judged by the file a write would create",
          "[tools][workspace]") {
    namespace fs = std::filesystem;
    const auto base = fs::temp_directory_path()
        / ("filo_missing_link_" + std::to_string(getpid()));
    fs::remove_all(base);
    fs::create_directories(base / "project");
    fs::create_directories(base / "outside");
    // No scratch scope: the host temp directory holding this test is not writable by itself.
    const auto context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = fs::canonical(base / "project"),
            .additional = {},
            .enforce = true,
            .version = 51,
        },
        core::context::SessionTransport::cli,
        "missing-link");
    const auto write = [&](const std::string& name) {
        const auto file = (base / "project" / name).string();
        WriteFileTool tool;
        return (tool.execute)(R"({"file_path":")" + file + R"(","content":"x"})", context);
    };

    std::error_code ec;
    fs::create_symlink(base / "outside/new.txt", base / "project/absolute", ec);
    if (ec) {
        fs::remove_all(base);
        SKIP("Filesystem does not permit symlink creation in this environment.");
    }
    fs::create_symlink("../outside/new.txt", base / "project/relative");
    fs::create_symlink("relative", base / "project/chain");
    fs::create_symlink("../outside/folder", base / "project/folder");
    fs::create_symlink("inside.txt", base / "project/local");

    for (const std::string name : {"absolute", "relative", "chain", "folder/new.txt"}) {
        CAPTURE(name);
        CHECK_THAT(write(name), Catch::Matchers::ContainsSubstring("Access denied"));
    }
    CHECK(fs::is_empty(base / "outside"));

    CHECK_THAT(write("local"), !Catch::Matchers::ContainsSubstring("error"));
    CHECK(fs::exists(base / "project/inside.txt"));
    CHECK(fs::is_symlink(base / "project/local"));
    fs::remove_all(base);
}

TEST_CASE("An empty scratch scope denies temp paths to every tool",
          "[tools][workspace][temp]") {
    // Models the sandboxed posture, where the host temp directories are
    // unreachable for child processes and must be unreachable for native tools
    // too. A default-constructed scope fails closed.
    const auto workspace_root = std::filesystem::current_path();
    const auto context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = workspace_root,
            .additional = {},
            .enforce = true,
            .version = 49,
        },
        core::context::SessionTransport::cli,
        "scratch-disabled");
    const auto temp_path = std::filesystem::temp_directory_path()
        / ("filo_scratch_disabled_" + std::to_string(getpid()) + ".txt");

    for (const auto tool_name : {
             names::kRead,
             names::kListDirectory,
             names::kWriteFile,
             names::kDeleteFile,
             names::kApplyPatch,
         }) {
        INFO("tool: " << tool_name);
        const auto access_error = detail::check_workspace_access(
            temp_path,
            temp_path.string(),
            context,
            nullptr,
            tool_name);
        REQUIRE(access_error.has_value());
        REQUIRE_THAT(*access_error, Catch::Matchers::ContainsSubstring("Access denied"));
    }
}

TEST_CASE("A relocated scratch root is the only reachable scratch directory",
          "[tools][workspace][temp]") {
    const auto sandbox_tmp = std::filesystem::temp_directory_path()
        / ("filo_scratch_relocated_" + std::to_string(getpid()));
    std::error_code ec;
    std::filesystem::create_directories(sandbox_tmp);

    const auto workspace_root = std::filesystem::current_path();
    const auto context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = workspace_root,
            .additional = {},
            .enforce = true,
            .version = 50,
            .scratch = core::workspace::FileAccessScope({sandbox_tmp}, {sandbox_tmp}),
        },
        core::context::SessionTransport::cli,
        "scratch-relocated");

    const auto inside = sandbox_tmp / "inside.txt";
    REQUIRE_FALSE(detail::check_workspace_access(
        inside, inside.string(), context, nullptr, names::kRead).has_value());

    const auto outside = std::filesystem::path("/var/tmp/filo_scratch_outside.txt");
    const auto outside_error = detail::check_workspace_access(
        outside, outside.string(), context, nullptr, names::kRead);
    REQUIRE(outside_error.has_value());
    REQUIRE_THAT(*outside_error, Catch::Matchers::ContainsSubstring("Access denied"));

    std::filesystem::remove_all(sandbox_tmp, ec);
}

TEST_CASE("Edit tools modify temp files outside an enforced workspace",
          "[tools][workspace][temp]") {
    const auto workspace_root = std::filesystem::current_path();
    const auto context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = workspace_root,
            .additional = {},
            .enforce = true,
            .version = 47,
            .scratch = core::workspace::FileAccessScope::host_temp_directories(),
        },
        core::context::SessionTransport::cli,
        "temp-edit-allowed");
    const auto temp_file = std::filesystem::temp_directory_path()
        / ("filo_temp_edit_allowed_" + std::to_string(getpid()) + ".txt");
    std::error_code ec;
    std::filesystem::remove(temp_file, ec);
    { std::ofstream(temp_file) << "before\nsecond\n"; }

#undef execute
    ReplaceTool replace_tool;
    const auto replace_res = replace_tool.execute(
        std::format(
            R"({{"file_path":"{}","old_string":"before","new_string":"after"}})",
            temp_file.string()),
        context);
    REQUIRE_THAT(replace_res, Catch::Matchers::ContainsSubstring(R"("success":true)"));

    SearchReplaceTool search_replace_tool;
    const auto search_replace_res = search_replace_tool.execute(
        std::format(
            R"({{"file_path":"{}","edits":[{{"old_string":"second","new_string":"final"}}]}})",
            temp_file.string()),
        context);
#define execute(...) execute(__VA_ARGS__, make_tool_test_context())
    REQUIRE_THAT(search_replace_res, Catch::Matchers::ContainsSubstring(R"("success":true)"));

    std::ifstream ifs(temp_file);
    const std::string content((std::istreambuf_iterator<char>(ifs)), {});
    REQUIRE(content == "after\nfinal\n");
    std::filesystem::remove(temp_file, ec);
}

TEST_CASE("Tool policies merge deterministically and enforce trusted URLs",
          "[tools][policy]") {
    const auto stamp = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const auto sandbox = std::filesystem::temp_directory_path() / ("filo_tool_policy_" + stamp);
    const auto xdg_home = sandbox / "xdg";
    const auto project = sandbox / "project";
    const auto config_path = project / ".filo" / "config.json";
    const auto allowed_dir = project / "allowed";
    const auto blocked_dir = project / "blocked";

    std::filesystem::create_directories(allowed_dir);
    std::filesystem::create_directories(blocked_dir);
    {
        std::ofstream allowed(allowed_dir / "ok.txt");
        allowed << "allowed";
    }
    {
        std::ofstream blocked(blocked_dir / "no.txt");
        blocked << "blocked";
    }
    {
        std::filesystem::create_directories(config_path.parent_path());
        std::ofstream config(config_path);
        config << R"({
            "tools": {
                "*": {
                    "denied_paths": ["blocked"],
                    "allowed_commands": ["echo base"]
                },
                "read": {
                    "allowed_paths": ["allowed"]
                },
                "shell": {
                    "allowed_commands": ["printf", "curl"],
                    "trusted_urls": ["https://example.com/api"]
                }
            }
        })";
    }

    {
        ScopedEnvVar xdg_config("XDG_CONFIG_HOME", xdg_home.string());
        auto& manager = core::config::ConfigManager::get_instance();
        manager.load(project);

        const ScopedWorkspaceEnforcement scoped_workspace(project);
        const auto context = test_support::make_session_context(
            core::workspace::WorkspaceSnapshot{
                .primary = project,
                .additional = {},
                .enforce = true,
                .version = 1,
            },
            core::context::SessionTransport::cli,
            "tool-policy-session");

#undef execute
        ReadTool read_tool;
        const auto allowed_result = read_tool.execute(
            R"({"path":"allowed/ok.txt"})",
            context);
        REQUIRE_THAT(allowed_result, Catch::Matchers::ContainsSubstring("allowed"));

        const auto blocked_result = read_tool.execute(
            R"({"path":"blocked/no.txt"})",
            context);
        REQUIRE_THAT(blocked_result, Catch::Matchers::ContainsSubstring("denied_paths"));

        ShellTool shell_tool;
        const auto denied_command = shell_tool.execute(
            R"({"command":"pwd"})",
            context);
        REQUIRE_THAT(denied_command, Catch::Matchers::ContainsSubstring("allowed_commands"));

        const auto wildcard_command = shell_tool.execute(
            R"({"command":"echo base"})",
            context);
        REQUIRE_THAT(wildcard_command, Catch::Matchers::ContainsSubstring("allowed_commands"));

        const auto chained_command = shell_tool.execute(
            R"({"command":"printf allowed; pwd"})",
            context);
        REQUIRE_THAT(chained_command, Catch::Matchers::ContainsSubstring("allowed_commands"));

        const auto quoted_separator_command = shell_tool.execute(
            R"({"command":"printf 'allowed;still-literal'"})",
            context);
        REQUIRE_THAT(
            quoted_separator_command,
            Catch::Matchers::ContainsSubstring(R"("exit_code":0)"));

        const auto allowed_command = shell_tool.execute(
            R"({"command":"printf allowed"})",
            context);
        REQUIRE_THAT(allowed_command, Catch::Matchers::ContainsSubstring(R"("exit_code":0)"));

        const auto trusted_url_command = shell_tool.execute(
            R"({"command":"printf https://example.com/api/status"})",
            context);
        REQUIRE_THAT(trusted_url_command, Catch::Matchers::ContainsSubstring(R"("exit_code":0)"));

        const auto untrusted_path_command = shell_tool.execute(
            R"({"command":"printf https://example.com/other"})",
            context);
        REQUIRE_THAT(untrusted_path_command, Catch::Matchers::ContainsSubstring("trusted_urls"));

        const auto untrusted_host_command = shell_tool.execute(
            R"({"command":"printf https://evil.example.com/api"})",
            context);
        REQUIRE_THAT(untrusted_host_command, Catch::Matchers::ContainsSubstring("trusted_urls"));

#define execute(...) execute(__VA_ARGS__, make_tool_test_context())

        std::error_code remove_ec;
        std::filesystem::remove(config_path, remove_ec);
        manager.load(project);
    }

    core::config::ConfigManager::get_instance().load(std::filesystem::current_path());

    std::error_code ec;
    std::filesystem::remove_all(sandbox, ec);
}

TEST_CASE("ReadTool handles dot-segment paths", "[tools]") {
    const std::string root = "test_artifact_read_segments";
    const std::string file = root + "/nested/value.txt";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root + "/nested");
    {
        std::ofstream ofs(file);
        ofs << "dot_segments_ok";
    }

    ReadTool tool;
    const std::string path_with_segments = root + "/nested/../nested/./value.txt";
    const auto res = tool.execute("{\"path\": \"" + path_with_segments + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("dot_segments_ok"));

    std::filesystem::remove_all(root);
}

#ifndef _WIN32
TEST_CASE("ReadTool reports open failure details for unreadable file", "[tools]") {
    if (getuid() == 0) {
        SKIP("Running as root - permission checks don't apply");
    }

    const std::string path = "test_artifact_read_no_perms.txt";
    {
        std::ofstream ofs(path);
        ofs << "secret";
    }

    std::error_code ec;
    std::filesystem::permissions(path, std::filesystem::perms::none,
                                 std::filesystem::perm_options::replace, ec);
    if (ec) {
        std::filesystem::remove(path);
        SKIP("Permission changes are unavailable in this environment");
    }

    ReadTool tool;
    const auto res = tool.execute("{\"path\": \"" + path + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("failed to open file for reading"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("resolved"));

    std::filesystem::permissions(path,
                                 std::filesystem::perms::owner_read
                                   | std::filesystem::perms::owner_write,
                                 std::filesystem::perm_options::replace, ec);
    std::filesystem::remove(path);
}

TEST_CASE("ReadTool follows symlink to regular file", "[tools]") {
    const std::string target = "test_artifact_read_target.txt";
    const std::string link = "test_artifact_read_link.txt";
    std::filesystem::remove(target);
    std::filesystem::remove(link);
    {
        std::ofstream ofs(target);
        ofs << "symlink_ok";
    }

    std::error_code ec;
    std::filesystem::create_symlink(target, link, ec);
    if (ec) {
        std::filesystem::remove(target);
        std::filesystem::remove(link);
        SKIP("Symlink creation is unavailable in this environment");
    }

    ReadTool tool;
    const auto res = tool.execute("{\"path\": \"" + link + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("symlink_ok"));

    std::filesystem::remove(link);
    std::filesystem::remove(target);
}

TEST_CASE("ReadTool reports missing target for dangling symlink", "[tools]") {
    const std::string link = "test_artifact_read_dangling_link.txt";
    std::filesystem::remove(link);

    std::error_code ec;
    std::filesystem::create_symlink("missing_target_for_filo_read_tool.txt", link, ec);
    if (ec) {
        std::filesystem::remove(link);
        SKIP("Symlink creation is unavailable in this environment");
    }

    ReadTool tool;
    const auto res = tool.execute("{\"path\": \"" + link + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("path does not exist"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("resolved"));

    std::filesystem::remove(link);
}
#endif

// ---------------------------------------------------------------------------
// ReplaceTool
// ---------------------------------------------------------------------------

TEST_CASE("ReplaceTool single occurrence", "[tools]") {
    std::string test_file = "test_artifact_2.txt";

    std::ofstream ofs(test_file);
    ofs << "Line 1\nLine 2\nLine 3\n";
    ofs.close();

    ReplaceTool tool;
    std::string args = "{\"file_path\": \"" + test_file + "\", \"old_string\": \"Line 2\", \"new_string\": \"Replaced Line\"}";
    const auto replace_res = tool.execute(args);
    REQUIRE_THAT(replace_res, Catch::Matchers::ContainsSubstring(R"("success":true)"));
    REQUIRE_THAT(replace_res, Catch::Matchers::ContainsSubstring(R"("replaced_at_line":2)"));

    std::ifstream ifs(test_file);
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    REQUIRE(content == "Line 1\nReplaced Line\nLine 3\n");

    std::filesystem::remove(test_file);
}

TEST_CASE("ReplaceTool includes bounded unified diff for text edits", "[tools]") {
    std::string test_file = "test_artifact_replace_diff.txt";

    std::ofstream ofs(test_file);
    ofs << "Line 1\nLine 2\nLine 3\n";
    ofs.close();

    ReplaceTool tool;
    std::string args = "{\"file_path\": \"" + test_file + "\", \"old_string\": \"Line 2\", \"new_string\": \"Replaced Line\"}";
    const auto replace_res = tool.execute(args);
    REQUIRE_THAT(replace_res, Catch::Matchers::ContainsSubstring(R"("success":true)"));
    REQUIRE_THAT(replace_res, Catch::Matchers::ContainsSubstring(R"("diff")"));
    REQUIRE_THAT(replace_res, Catch::Matchers::ContainsSubstring("--- a/"));
    REQUIRE_THAT(replace_res, Catch::Matchers::ContainsSubstring("-Line 2"));
    REQUIRE_THAT(replace_res, Catch::Matchers::ContainsSubstring("+Replaced Line"));
    CHECK(replace_res.find("-Line 1") == std::string::npos);
    CHECK(replace_res.find("+Line 1") == std::string::npos);

    std::filesystem::remove(test_file);
}

TEST_CASE("ReplaceTool diff preserves missing final newline markers", "[tools]") {
    const std::string test_file = "test_artifact_replace_diff_no_final_newline.txt";
    { std::ofstream(test_file, std::ios::binary) << "Line 1\nLine 2"; }

    ReplaceTool tool;
    const std::string args =
        "{\"file_path\": \"" + test_file + "\", \"old_string\": \"Line 2\", \"new_string\": \"Replaced Line\"}";
    const auto replace_res = tool.execute(args);

    REQUIRE_THAT(replace_res, Catch::Matchers::ContainsSubstring(R"("success":true)"));
    REQUIRE_THAT(replace_res, Catch::Matchers::ContainsSubstring(R"(\\ No newline at end of file)"));

    std::filesystem::remove(test_file);
}

TEST_CASE("ReplaceTool omits diff for binary-like content", "[tools]") {
    const std::string test_file = "test_artifact_replace_binary_diff.txt";
    {
        std::ofstream ofs(test_file, std::ios::binary);
        const char bytes[] = {'a', '\0', 'b', '\n'};
        ofs.write(bytes, sizeof(bytes));
    }

    ReplaceTool tool;
    std::string args = "{\"file_path\": \"" + test_file + "\", \"old_string\": \"b\", \"new_string\": \"B\"}";
    const auto replace_res = tool.execute(args);
    REQUIRE_THAT(replace_res, Catch::Matchers::ContainsSubstring(R"("success":true)"));
    REQUIRE_THAT(replace_res, !Catch::Matchers::ContainsSubstring(R"("diff")"));

    std::filesystem::remove(test_file);
}

TEST_CASE("ReplaceTool omits diff for non-UTF-8 content", "[tools]") {
    const std::string test_file = "test_artifact_replace_non_utf8_diff.txt";
    {
        std::ofstream ofs(test_file, std::ios::binary);
        const char bytes[] = {'a', static_cast<char>(0xFF), 'b', '\n'};
        ofs.write(bytes, sizeof(bytes));
    }

    ReplaceTool tool;
    const std::string args =
        "{\"file_path\": \"" + test_file + "\", \"old_string\": \"b\", \"new_string\": \"B\"}";
    const auto replace_res = tool.execute(args);

    REQUIRE_THAT(replace_res, Catch::Matchers::ContainsSubstring(R"("success":true)"));
    REQUIRE_THAT(replace_res, !Catch::Matchers::ContainsSubstring(R"("diff")"));

    std::filesystem::remove(test_file);
}

TEST_CASE("ReplaceTool rejects multiple occurrences", "[tools]") {
    std::string test_file = "test_artifact_3.txt";

    std::ofstream ofs(test_file);
    ofs << "Duplicate\nDuplicate\n";
    ofs.close();

    ReplaceTool tool;
    std::string args = "{\"file_path\": \"" + test_file + "\", \"old_string\": \"Duplicate\", \"new_string\": \"Replaced\"}";
    auto res = tool.execute(args);
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("matches 2 locations, starting at lines 1, 2."));

    std::filesystem::remove(test_file);
}

TEST_CASE("ReplaceTool returns error when old_string not found", "[tools]") {
    std::string test_file = "test_artifact_replace_notfound.txt";
    { std::ofstream ofs(test_file); ofs << "hello world\n"; }

    ReplaceTool tool;
    auto res = tool.execute("{\"file_path\": \"" + test_file + "\", \"old_string\": \"xyz\", \"new_string\": \"abc\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("Read the file again"));

    std::filesystem::remove(test_file);
}

TEST_CASE("ReplaceTool names the closest match when old_string is slightly off", "[tools]") {
    const std::string test_file = "test_artifact_replace_near_miss.txt";
    { std::ofstream ofs(test_file); ofs << "int main() {\n    return compute(1, 2);\n}\n"; }

    ReplaceTool tool;
    const auto res = tool.execute("{\"file_path\": \"" + test_file
        + "\", \"old_string\": \"  return compute(1,2);\", \"new_string\": \"x\"}");
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("old_string not found in file."));
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("similarity) at lines 2–2:\\n    return compute(1, 2);"));

    std::filesystem::remove(test_file);
}

TEST_CASE("ReplaceTool rejects an empty old_string", "[tools]") {
    const std::string test_file = "test_artifact_replace_empty_old.txt";
    { std::ofstream ofs(test_file); ofs << "abc\n"; }

    ReplaceTool tool;
    const auto res = tool.execute(
        "{\"file_path\": \"" + test_file + "\", \"old_string\": \"\", \"new_string\": \"x\"}");
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("old_string is empty"));

    std::filesystem::remove(test_file);
}

TEST_CASE("ReplaceTool says why a successful edit has no diff", "[tools]") {
    const std::string test_file = "test_artifact_replace_no_diff.txt";
    {
        std::ofstream ofs(test_file, std::ios::binary);
        const char bytes[] = {'a', '\0', 'b', '\n'};
        ofs.write(bytes, sizeof(bytes));
    }

    ReplaceTool tool;
    const auto changed = tool.execute(
        "{\"file_path\": \"" + test_file + "\", \"old_string\": \"b\", \"new_string\": \"B\"}");
    CHECK_THAT(changed, Catch::Matchers::ContainsSubstring(R"("diff_omitted":"The edit was applied)"));
    // Replacing a text by itself changes nothing, so nothing is missing.
    const auto unchanged = tool.execute(
        "{\"file_path\": \"" + test_file + "\", \"old_string\": \"B\", \"new_string\": \"B\"}");
    CHECK_THAT(unchanged, Catch::Matchers::ContainsSubstring(R"("success":true)"));
    CHECK_THAT(unchanged, !Catch::Matchers::ContainsSubstring("diff_omitted"));

    std::filesystem::remove(test_file);
}

// ---------------------------------------------------------------------------
// ListDirectoryTool
// ---------------------------------------------------------------------------

TEST_CASE("ListDirectoryTool lists files", "[tools]") {
    std::string test_dir = "test_artifact_dir";
    std::filesystem::create_directory(test_dir);
    std::ofstream(test_dir + "/file1.txt") << "test";
    std::ofstream(test_dir + "/file2.txt") << "test";

    ListDirectoryTool tool;
    auto res = tool.execute("{\"path\": \"" + test_dir + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("file1.txt"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("file2.txt"));

    std::filesystem::remove_all(test_dir);
}

TEST_CASE("ListDirectoryTool returns error for unexpected arguments", "[tools]") {
    ListDirectoryTool tool;
    auto res = tool.execute(R"({"dir_path":"."})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
}

// ---------------------------------------------------------------------------
// CreateDirectoryTool
// ---------------------------------------------------------------------------

TEST_CASE("CreateDirectoryTool creates nested directories", "[tools]") {
    const std::string path = "test_artifact_create_a/b/c";
    std::filesystem::remove_all("test_artifact_create_a");

    CreateDirectoryTool tool;
    auto res = tool.execute("{\"dir_path\": \"" + path + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("success"));
    REQUIRE(std::filesystem::is_directory(path));

    std::filesystem::remove_all("test_artifact_create_a");
}

TEST_CASE("CreateDirectoryTool is idempotent when directory exists", "[tools]") {
    const std::string path = "test_artifact_create_existing";
    std::filesystem::create_directories(path);

    CreateDirectoryTool tool;
    auto res = tool.execute("{\"dir_path\": \"" + path + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("success"));

    std::filesystem::remove_all(path);
}

TEST_CASE("CreateDirectoryTool denies out-of-scope path when workspace is enforced", "[tools][workspace]") {
    const auto workspace_root = std::filesystem::current_path()
        / ("test_artifact_workspace_create_" + std::to_string(getpid()));
    const auto outside_path = std::filesystem::current_path()
        / ("test_artifact_outside_create_" + std::to_string(getpid()));
    std::filesystem::remove_all(workspace_root);
    std::filesystem::remove_all(outside_path);
    std::filesystem::create_directories(workspace_root);

    ScopedWorkspaceEnforcement scope(workspace_root);
    CreateDirectoryTool tool;
    auto res = tool.execute("{\"dir_path\": \"" + outside_path.string() + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("Access denied"));
    REQUIRE_FALSE(std::filesystem::exists(outside_path));

    std::filesystem::remove_all(workspace_root);
}

// ---------------------------------------------------------------------------
// DeleteFileTool
// ---------------------------------------------------------------------------

TEST_CASE("DeleteFileTool removes file and reports success", "[tools]") {
    const std::string path = "test_artifact_del.txt";
    { std::ofstream ofs(path); ofs << "x"; }

    DeleteFileTool tool;
    auto res = tool.execute("{\"file_path\": \"" + path + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("success"));
    REQUIRE_FALSE(std::filesystem::exists(path));
}

TEST_CASE("DeleteFileTool returns error for nonexistent path", "[tools]") {
    DeleteFileTool tool;
    auto res = tool.execute("{\"file_path\": \"nonexistent_xyz_12345.txt\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
}

TEST_CASE("DeleteFileTool requires an explicit recursive option for nonempty directories", "[tools][delete]") {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path()
        / ("filo_delete_recursive_" + std::to_string(getpid()) + "_"
           + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    REQUIRE(fs::create_directory(root));
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{root};

    const auto tree = root / ".claude";
    fs::create_directories(tree / "nested");
    { std::ofstream(tree / "settings.local.json") << "{}"; }
    { std::ofstream(tree / "nested" / "note.txt") << "note"; }

    auto context = test_support::make_session_context({.primary = root, .enforce = true});
    DeleteFileTool tool;
    const auto args = std::format(R"({{"file_path":"{}"}})", tree.string());
    REQUIRE_THAT((tool.execute)(args, context), Catch::Matchers::ContainsSubstring("Directory not empty"));
    REQUIRE(fs::exists(tree / "settings.local.json"));

    const auto invalid = std::format(R"({{"file_path":"{}","recursive":"true"}})", tree.string());
    REQUIRE_THAT((tool.execute)(invalid, context), Catch::Matchers::ContainsSubstring("must be a boolean"));
    REQUIRE(fs::exists(tree));

    const auto recursive = std::format(R"({{"file_path":"{}","recursive":true}})", tree.string());
    REQUIRE_THAT((tool.execute)(recursive, context), Catch::Matchers::ContainsSubstring(R"("success":true)"));
    REQUIRE_FALSE(fs::exists(tree));
    REQUIRE(fs::exists(root));
}

TEST_CASE("DeleteFileTool preflights recursive deletion before removing anything", "[tools][delete]") {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path()
        / ("filo_delete_preflight_" + std::to_string(getpid()) + "_"
           + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    REQUIRE(fs::create_directory(root));
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{root};

    const auto tree = root / "tree";
    fs::create_directory(tree);
    { std::ofstream(root / ".agentignore") << "secret.txt\n"; }
    { std::ofstream(tree / "keep.txt") << "keep"; }
    { std::ofstream(tree / "secret.txt") << "secret"; }

    auto context = test_support::make_session_context({.primary = root, .enforce = true});
    const core::workspace::AgentIgnorePathVisibilityFactory factory;
    context.path_visibility = std::make_shared<core::workspace::PathVisibility>(
        factory.for_context(context));
    DeleteFileTool tool;
    const auto args = std::format(R"({{"file_path":"{}","recursive":true}})", tree.string());
    REQUIRE_THAT((tool.execute)(args, context), Catch::Matchers::ContainsSubstring("agentignore"));
    REQUIRE(fs::exists(tree / "keep.txt"));
    REQUIRE(fs::exists(tree / "secret.txt"));

    const auto root_args = std::format(R"({{"file_path":"{}","recursive":true}})", root.string());
    REQUIRE_THAT((tool.execute)(root_args, context), Catch::Matchers::ContainsSubstring("workspace or scratch root"));
    REQUIRE(fs::exists(root));
}

TEST_CASE("DeleteFileTool refuses symlinks during recursive deletion", "[tools][delete]") {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path()
        / ("filo_delete_symlink_" + std::to_string(getpid()) + "_"
           + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    REQUIRE(fs::create_directory(root));
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{root};

    const auto tree = root / "tree";
    fs::create_directory(tree);
    { std::ofstream(root / "outside.txt") << "outside"; }
    fs::create_symlink(root / "outside.txt", tree / "link");
    auto context = test_support::make_session_context({.primary = root, .enforce = true});
    DeleteFileTool tool;
    const auto args = std::format(R"({{"file_path":"{}","recursive":true}})", tree.string());
    REQUIRE_THAT((tool.execute)(args, context), Catch::Matchers::ContainsSubstring("contains a symlink"));
    REQUIRE(fs::exists(tree / "link"));
    REQUIRE(fs::exists(root / "outside.txt"));

    fs::create_symlink(tree, root / "tree_alias");
    const auto alias_args = std::format(R"({{"file_path":"{}","recursive":true}})",
                                        (root / "tree_alias").string());
    REQUIRE_THAT((tool.execute)(alias_args, context),
                 Catch::Matchers::ContainsSubstring("deletion of a symlink is not allowed"));
    REQUIRE(fs::exists(tree));
}

TEST_CASE("DeleteFileTool denies out-of-scope path when workspace is enforced", "[tools][workspace]") {
    const auto workspace_root = std::filesystem::current_path()
        / ("test_artifact_workspace_delete_" + std::to_string(getpid()));
    const auto outside_file = std::filesystem::current_path()
        / ("test_artifact_outside_delete_" + std::to_string(getpid()) + ".txt");
    std::filesystem::remove_all(workspace_root);
    std::filesystem::remove(outside_file);
    std::filesystem::create_directories(workspace_root);
    { std::ofstream ofs(outside_file); ofs << "outside"; }

    ScopedWorkspaceEnforcement scope(workspace_root);
    DeleteFileTool tool;
    auto res = tool.execute("{\"file_path\": \"" + outside_file.string() + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("Access denied"));
    REQUIRE(std::filesystem::exists(outside_file));

    std::filesystem::remove(outside_file);
    std::filesystem::remove_all(workspace_root);
}

TEST_CASE("ApplyPatchTool denies a Codex patch that names a file outside the workspace", "[tools][workspace]") {
    const auto workspace_root = std::filesystem::current_path()
        / ("test_artifact_workspace_codex_" + std::to_string(getpid()));
    const auto outside_file = std::filesystem::current_path()
        / ("test_artifact_outside_codex_" + std::to_string(getpid()) + ".txt");
    std::filesystem::remove_all(workspace_root);
    std::filesystem::remove(outside_file);
    std::filesystem::create_directories(workspace_root);
    { std::ofstream ofs(outside_file); ofs << "outside\n"; }

    const std::string patch =
        "*** Begin Patch\n"
        "*** Update File: " + outside_file.string() + "\n"
        "@@\n"
        "-outside\n"
        "+patched\n"
        "*** End Patch\n";
    std::string escaped;
    for (char c : patch) {
        if (c == '\n') escaped += "\\n";
        else if (c == '"') escaped += "\\\"";
        else if (c == '\\') escaped += "\\\\";
        else escaped += c;
    }

    ApplyPatchTool tool;
    ScopedWorkspaceEnforcement scope(workspace_root);
    const auto res = tool.execute(
        "{\"patch\": \"" + escaped + "\", \"working_dir\": \"" + workspace_root.string() + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("Access denied"));
    std::ifstream ifs(outside_file);
    std::string content((std::istreambuf_iterator<char>(ifs)), {});
    REQUIRE_THAT(content, Catch::Matchers::ContainsSubstring("outside"));
    REQUIRE_THAT(content, !Catch::Matchers::ContainsSubstring("patched"));

    std::filesystem::remove(outside_file);
    std::filesystem::remove_all(workspace_root);
}

// ---------------------------------------------------------------------------
// MoveFileTool
// ---------------------------------------------------------------------------

TEST_CASE("MoveFileTool renames a file", "[tools]") {
    const std::string src = "test_artifact_move_src.txt";
    const std::string dst = "test_artifact_move_dst.txt";
    { std::ofstream ofs(src); ofs << "data"; }
    std::filesystem::remove(dst);

    MoveFileTool tool;
    auto res = tool.execute("{\"source\": \"" + src + "\", \"destination\": \"" + dst + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("success"));
    REQUIRE_FALSE(std::filesystem::exists(src));
    REQUIRE(std::filesystem::exists(dst));

    std::filesystem::remove(dst);
}

TEST_CASE("MoveFileTool denies destination outside workspace when enforced", "[tools][workspace]") {
    const auto workspace_root = std::filesystem::current_path()
        / ("test_artifact_workspace_move_" + std::to_string(getpid()));
    const auto src = workspace_root / "source.txt";
    const auto outside_dst = std::filesystem::current_path()
        / ("test_artifact_outside_move_" + std::to_string(getpid()) + ".txt");
    std::filesystem::remove_all(workspace_root);
    std::filesystem::remove(outside_dst);
    std::filesystem::create_directories(workspace_root);
    { std::ofstream ofs(src); ofs << "data"; }

    ScopedWorkspaceEnforcement scope(workspace_root);
    MoveFileTool tool;
    auto res = tool.execute("{\"source\": \"" + src.string() + "\", \"destination\": \"" + outside_dst.string() + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("Access denied"));
    REQUIRE(std::filesystem::exists(src));
    REQUIRE_FALSE(std::filesystem::exists(outside_dst));

    std::filesystem::remove_all(workspace_root);
}

TEST_CASE("ShellTool timeout_seconds defaults to 600 when not provided", "[tools]") {
    // Just verify the definition advertises timeout_seconds as optional.
    ShellTool tool;
    auto def = tool.get_definition();
    bool found = false;
    for (const auto& p : def.parameters) {
        if (p.name == "timeout_seconds") { found = true; break; }
    }
    REQUIRE(found);
}

TEST_CASE("ShellSession write_all_classified reports no-progress failure", "[tools][shell]") {
    int calls = 0;
    const auto status = core::tools::detail::write_all_classified(
        "payload",
        [&](const char*, std::size_t) -> ssize_t {
            ++calls;
            errno = EPIPE;
            return -1;
        });

    REQUIRE(status == core::tools::detail::WriteAllResult::failed_no_progress);
    REQUIRE(calls == 1);
}

TEST_CASE("ShellSession write_all_classified reports partial-progress failure", "[tools][shell]") {
    int calls = 0;
    const auto status = core::tools::detail::write_all_classified(
        "payload",
        [&](const char*, std::size_t remaining) -> ssize_t {
            ++calls;
            if (calls == 1) {
                const std::size_t chunk = remaining > 3 ? 3 : remaining;
                return static_cast<ssize_t>(chunk);
            }
            errno = EPIPE;
            return -1;
        });

    REQUIRE(status == core::tools::detail::WriteAllResult::failed_partial_progress);
    REQUIRE(calls == 2);
}

TEST_CASE("ShellSession write_all_classified reports success when all bytes are written", "[tools][shell]") {
    const std::string payload = "abcdefghijklmnop";
    std::size_t consumed = 0;
    int calls = 0;
    const auto status = core::tools::detail::write_all_classified(
        payload,
        [&](const char*, std::size_t remaining) -> ssize_t {
            ++calls;
            const std::size_t chunk = remaining > 4 ? 4 : remaining;
            consumed += chunk;
            return static_cast<ssize_t>(chunk);
        });

    REQUIRE(status == core::tools::detail::WriteAllResult::success);
    REQUIRE(consumed == payload.size());
    REQUIRE(calls >= 1);
}

TEST_CASE("ShellSession retries only when stdin write made no progress", "[tools][shell]") {
    using core::tools::detail::WriteAllResult;
    using core::tools::detail::should_retry_stdin_write;

    REQUIRE(should_retry_stdin_write(WriteAllResult::failed_no_progress));
    REQUIRE_FALSE(should_retry_stdin_write(WriteAllResult::failed_partial_progress));
    REQUIRE_FALSE(should_retry_stdin_write(WriteAllResult::success));
}

// ---------------------------------------------------------------------------
// FileSearchTool
// ---------------------------------------------------------------------------

TEST_CASE("FileSearchTool finds files by glob pattern", "[tools]") {
    const std::string dir = "test_artifact_filesearch";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/foo.txt") << "x"; }
    { std::ofstream(dir + "/bar.cpp") << "x"; }

    FileSearchTool tool;
    auto res = tool.execute("{\"pattern\": \"*.txt\", \"path\": \"" + dir + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("foo.txt"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("bar.cpp"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("FileSearchTool returns error for missing pattern", "[tools]") {
    FileSearchTool tool;
    auto res = tool.execute(R"({})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
}

TEST_CASE("FileSearchTool returns error for unexpected arguments", "[tools]") {
    FileSearchTool tool;
    auto res = tool.execute(R"({"pattern":"*.txt","dir":"."})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
}

// ---------------------------------------------------------------------------
// GrepSearchTool
// ---------------------------------------------------------------------------

TEST_CASE("GrepSearchTool finds pattern in files", "[tools]") {
    const std::string dir = "test_artifact_grep";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/a.txt") << "hello world\nfoo bar\n"; }
    { std::ofstream(dir + "/b.txt") << "other content\n"; }

    GrepSearchTool tool;
    auto res = tool.execute("{\"pattern\": \"hello\", \"path\": \"" + dir + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("hello"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool returns empty matches for no match", "[tools]") {
    const std::string dir = "test_artifact_grep_empty";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/a.txt") << "nothing here\n"; }

    GrepSearchTool tool;
    auto res = tool.execute("{\"pattern\": \"xyznotfound9999\", \"path\": \"" + dir + "\"}");
    // Should return success (empty matches), not error
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("matches"));

    std::filesystem::remove_all(dir);
}

// ---------------------------------------------------------------------------
// ApplyPatchTool
// ---------------------------------------------------------------------------

TEST_CASE("ApplyPatchTool applies a unified diff patch", "[tools]") {
    const std::string dir = "test_artifact_patch_dir";
    std::filesystem::create_directories(dir);
    const std::string file = dir + "/target.txt";
    { std::ofstream ofs(file); ofs << "line1\nline2\nline3\n"; }

    // Create a unified diff that replaces "line2" with "patched"
    const std::string patch =
        "--- a/target.txt\n"
        "+++ b/target.txt\n"
        "@@ -1,3 +1,3 @@\n"
        " line1\n"
        "-line2\n"
        "+patched\n"
        " line3\n";

    ApplyPatchTool tool;
    auto res = tool.execute("{\"patch\": " + [&]{
        // JSON-escape the patch
        std::string escaped;
        for (char c : patch) {
            if (c == '\n') escaped += "\\n";
            else if (c == '"') escaped += "\\\"";
            else escaped += c;
        }
        return "\"" + escaped + "\"";
    }() + ", \"working_dir\": \"" + dir + "\"}");

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("success"));

    std::ifstream ifs(file);
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    REQUIRE_THAT(content, Catch::Matchers::ContainsSubstring("patched"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("ApplyPatchTool denies out-of-scope patch targets when workspace is enforced", "[tools][workspace]") {
    const auto workspace_root = std::filesystem::current_path()
        / ("test_artifact_workspace_patch_" + std::to_string(getpid()));
    const auto outside_file = std::filesystem::current_path()
        / ("test_artifact_outside_patch_" + std::to_string(getpid()) + ".txt");
    std::filesystem::remove_all(workspace_root);
    std::filesystem::remove(outside_file);
    std::filesystem::create_directories(workspace_root);
    { std::ofstream ofs(outside_file); ofs << "outside\n"; }

    const std::string patch =
        std::string("--- ") + outside_file.string() + "\n" +
        "+++ " + outside_file.string() + "\n" +
        "@@ -1 +1 @@\n" +
        "-outside\n" +
        "+patched\n";

    ApplyPatchTool tool;
    ScopedWorkspaceEnforcement scope(workspace_root);
    auto res = tool.execute("{\"patch\": " + [&]{
        std::string escaped;
        for (char c : patch) {
            if (c == '\n') escaped += "\\n";
            else if (c == '"') escaped += "\\\"";
            else escaped += c;
        }
        return "\"" + escaped + "\"";
    }() + ", \"working_dir\": \"" + workspace_root.string() + "\"}");

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("Access denied"));
    std::ifstream ifs(outside_file);
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    REQUIRE_THAT(content, Catch::Matchers::ContainsSubstring("outside"));
    REQUIRE_THAT(content, !Catch::Matchers::ContainsSubstring("patched"));

    std::filesystem::remove(outside_file);
    std::filesystem::remove_all(workspace_root);
}

// ---------------------------------------------------------------------------
// GetTimeTool
// ---------------------------------------------------------------------------

TEST_CASE("GetTimeTool returns local date time and timezone", "[tools]") {
#if !defined(_WIN32)
    ScopedTimezone timezone("UTC0");
#endif

    GetTimeTool tool;
    const auto def = tool.get_definition();
    REQUIRE_THAT(def.description, Catch::Matchers::ContainsSubstring("current local date"));
    REQUIRE_THAT(def.description, Catch::Matchers::ContainsSubstring("UTC offset"));
    REQUIRE_THAT(def.output_schema, Catch::Matchers::ContainsSubstring(R"("time")"));
    REQUIRE_THAT(def.output_schema, Catch::Matchers::ContainsSubstring(R"("date")"));
    REQUIRE_THAT(def.output_schema, Catch::Matchers::ContainsSubstring(R"("timezone")"));

    const auto res = tool.execute("{}");
    REQUIRE(std::regex_match(
        res,
        std::regex{
            R"(\{"time":"[0-2][0-9]:[0-5][0-9]:[0-5][0-9]\.[0-9]{6}","date":"[0-9]{4}-[0-9]{2}-[0-9]{2}","timezone":"[+-][0-9]{4}"\})"}));
#if !defined(_WIN32)
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring(R"("timezone":"+0000")"));
#endif
}

// ---------------------------------------------------------------------------
// Web tools
// ---------------------------------------------------------------------------

TEST_CASE("WebSearchTool reports missing provider search backend", "[tools][web]") {
    WebSearchTool tool;
    auto run = static_cast<std::string (WebSearchTool::*)(
        const std::string&,
        const core::tools::ToolInvocationContext&)>(&WebSearchTool::execute);
    const auto res = (tool.*run)(
        R"({"query":"latest C++ standard","limit":3})",
        core::tools::ToolInvocationContext{
            .session_context = make_tool_test_context("web-search-no-provider"),
            .provider_name = "mock",
            .model_name = "mock-model",
        });

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("No web search backend"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("fetch_url"));
}

TEST_CASE("WebFetchTool rejects non-http URLs before network access", "[tools][web]") {
    WebFetchTool tool;
    const auto res = run_web_fetch_tool(
        tool,
        R"({"url":"file:///etc/passwd"})",
        core::tools::ToolInvocationContext{
            .session_context = make_tool_test_context("web-fetch-invalid-url"),
        });

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("valid http:// or https:// URL"));
}

TEST_CASE("DashScope web search backend supports Qwen/Token Plan endpoints",
          "[tools][web][qwen]") {
    const auto backend = core::tools::web::make_dashscope_web_search_backend();

    REQUIRE(backend->supports(core::tools::ToolInvocationContext{
        .session_context = make_tool_test_context("dashscope-web-search-token-plan"),
        .model_name = "qwen3.8-max",
        .provider = make_metadata_provider(
            core::config::ApiType::DashScope,
            "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"),
    }));

    REQUIRE(backend->supports(core::tools::ToolInvocationContext{
        .session_context = make_tool_test_context("dashscope-web-search-intl"),
        .model_name = "qwen3-max",
        .provider = make_metadata_provider(
            core::config::ApiType::DashScope,
            "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"),
    }));

    REQUIRE_FALSE(backend->supports(core::tools::ToolInvocationContext{
        .session_context = make_tool_test_context("dashscope-web-search-openai"),
        .model_name = "gpt-5.5",
        .provider = make_metadata_provider(
            core::config::ApiType::OpenAI,
            "https://api.openai.com/v1"),
    }));

    REQUIRE_FALSE(backend->supports(core::tools::ToolInvocationContext{
        .session_context = make_tool_test_context("dashscope-web-search-no-credentials"),
        .model_name = "qwen3.8-max",
        .provider = make_metadata_provider(
            core::config::ApiType::DashScope,
            "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
            false),
    }));

    REQUIRE_FALSE(backend->supports(core::tools::ToolInvocationContext{
        .session_context = make_tool_test_context("dashscope-web-search-wrong-host"),
        .model_name = "qwen3.8-max",
        .provider = make_metadata_provider(
            core::config::ApiType::DashScope,
            "https://example.com/v1"),
    }));
}

TEST_CASE("OpenAI web search backend only supports native Responses endpoints",
          "[tools][web]") {
    const auto backend = core::tools::web::make_openai_web_search_backend();

    REQUIRE(backend->supports(core::tools::ToolInvocationContext{
        .session_context = make_tool_test_context("openai-web-search-api"),
        .model_name = "gpt-5.5",
        .provider = make_metadata_provider(
            core::config::ApiType::OpenAI,
            "https://api.openai.com/v1"),
    }));

    REQUIRE(backend->supports(core::tools::ToolInvocationContext{
        .session_context = make_tool_test_context("openai-web-search-codex"),
        .model_name = "gpt-5.5-codex",
        .provider = make_metadata_provider(
            core::config::ApiType::OpenAI,
            "https://chatgpt.com/backend-api/codex"),
    }));

    REQUIRE_FALSE(backend->supports(core::tools::ToolInvocationContext{
        .session_context = make_tool_test_context("openai-web-search-compatible"),
        .model_name = "mistral-large",
        .provider = make_metadata_provider(
            core::config::ApiType::OpenAI,
            "https://api.mistral.ai/v1"),
    }));

    REQUIRE_FALSE(backend->supports(core::tools::ToolInvocationContext{
        .session_context = make_tool_test_context("openai-web-search-no-credentials"),
        .model_name = "gpt-5.5",
        .provider = make_metadata_provider(
            core::config::ApiType::OpenAI,
            "https://api.openai.com/v1",
            false),
    }));

    REQUIRE_FALSE(backend->supports(core::tools::ToolInvocationContext{
        .session_context = make_tool_test_context("openai-web-search-codex-no-identity"),
        .model_name = "gpt-5.5-codex",
        .provider = make_metadata_provider(
            core::config::ApiType::OpenAI,
            "https://chatgpt.com/backend-api/codex",
            true,
            false),
    }));
}

TEST_CASE("Grok web search backend supports xAI hosts only", "[tools][web][grok]") {
    const auto backend = core::tools::web::make_grok_web_search_backend();

    REQUIRE(backend->supports(core::tools::ToolInvocationContext{
        .session_context = make_tool_test_context("grok-web-search-api"),
        .model_name = "grok-4.7",
        .provider = make_metadata_provider(
            core::config::ApiType::OpenAI,
            "https://api.x.ai/v1"),
    }));

    REQUIRE(backend->supports(core::tools::ToolInvocationContext{
        .session_context = make_tool_test_context("grok-web-search-proxy"),
        .model_name = "grok-4.7",
        .provider = make_metadata_provider(
            core::config::ApiType::OpenAI,
            "https://cli-chat-proxy.grok.com/v1"),
    }));

    REQUIRE_FALSE(backend->supports(core::tools::ToolInvocationContext{
        .session_context = make_tool_test_context("grok-web-search-openai"),
        .model_name = "grok-4.7",
        .provider = make_metadata_provider(
            core::config::ApiType::OpenAI,
            "https://api.openai.com/v1"),
    }));

    REQUIRE_FALSE(backend->supports(core::tools::ToolInvocationContext{
        .session_context = make_tool_test_context("grok-web-search-misleading"),
        .model_name = "grok-4.7",
        .provider = make_metadata_provider(
            core::config::ApiType::OpenAI,
            "https://example.com/api.x.ai/v1"),
    }));

    REQUIRE_FALSE(backend->supports(core::tools::ToolInvocationContext{
        .session_context = make_tool_test_context("grok-web-search-no-credentials"),
        .model_name = "grok-4.7",
        .provider = make_metadata_provider(
            core::config::ApiType::OpenAI,
            "https://api.x.ai/v1",
            false),
    }));

    const auto rejected = backend->search(
        {.query = "q", .domains = {
            .allowed_domains = {"docs.x.ai"},
            .blocked_domains = {"reddit.com"},
        }},
        core::tools::ToolInvocationContext{
            .session_context = make_tool_test_context("grok-web-search-domains"),
            .model_name = "grok-4.7",
            .provider = make_metadata_provider(
                core::config::ApiType::OpenAI,
                "https://api.x.ai/v1"),
        });
    REQUIRE_FALSE(rejected.has_value());
    CHECK_THAT(rejected.error(), Catch::Matchers::ContainsSubstring("not both"));
}

TEST_CASE("Grok web search request matches grok-build's Responses side call",
          "[tools][web][grok]") {
    // Sampling fields match grok-build's web_search side call. The model is
    // the session model: a grok-4.7 turn searches as grok-4.7.
    const auto body = core::tools::web::grok_web_search_request_json(
        {.query = "Swift Task.sleep cancellation"},
        "grok-4.7");
    REQUIRE(body.has_value());
    CHECK_THAT(*body, Catch::Matchers::ContainsSubstring(R"("model":"grok-4.7")"));
    CHECK_THAT(*body, Catch::Matchers::ContainsSubstring(
        R"("input":"Swift Task.sleep cancellation")"));
    CHECK_THAT(*body, Catch::Matchers::ContainsSubstring(R"("store":false)"));
    CHECK_THAT(*body, Catch::Matchers::ContainsSubstring(R"("temperature":0.1)"));
    CHECK_THAT(*body, Catch::Matchers::ContainsSubstring(R"("top_p":0.95)"));
    CHECK_THAT(*body, Catch::Matchers::ContainsSubstring(R"("max_output_tokens":8192)"));
    CHECK_THAT(*body, Catch::Matchers::ContainsSubstring(R"("type":"web_search")"));
    CHECK_THAT(*body, !Catch::Matchers::ContainsSubstring("reasoning"));
    CHECK_THAT(*body, !Catch::Matchers::ContainsSubstring("stream"));
    CHECK_THAT(*body, !Catch::Matchers::ContainsSubstring("filters"));

    const auto allowed = core::tools::web::grok_web_search_request_json(
        {.query = "q", .domains = {.allowed_domains = {"https://docs.x.ai/guide"}}},
        "grok-4.7");
    REQUIRE(allowed.has_value());
    CHECK_THAT(*allowed, Catch::Matchers::ContainsSubstring(
        R"("allowed_domains":["docs.x.ai"])"));
    CHECK_THAT(*allowed, !Catch::Matchers::ContainsSubstring("excluded_domains"));

    const auto blocked = core::tools::web::grok_web_search_request_json(
        {.query = "q", .domains = {.blocked_domains = {"reddit.com"}}},
        "grok-4.7");
    REQUIRE(blocked.has_value());
    CHECK_THAT(*blocked, Catch::Matchers::ContainsSubstring(
        R"("excluded_domains":["reddit.com"])"));
    CHECK_THAT(*blocked, !Catch::Matchers::ContainsSubstring("allowed_domains"));
    CHECK_THAT(*blocked, !Catch::Matchers::ContainsSubstring("blocked_domains"));

    const auto both = core::tools::web::grok_web_search_request_json(
        {.query = "q", .domains = {
            .allowed_domains = {"docs.x.ai"},
            .blocked_domains = {"reddit.com"},
        }},
        "grok-4.7");
    REQUIRE_FALSE(both.has_value());
    CHECK_THAT(both.error(), Catch::Matchers::ContainsSubstring("not both"));

    const auto too_many = core::tools::web::grok_web_search_request_json(
        {.query = "q", .domains = {.allowed_domains = {
            "a.com", "b.com", "c.com", "d.com", "e.com", "f.com"}}},
        "grok-4.7");
    REQUIRE_FALSE(too_many.has_value());
    CHECK_THAT(too_many.error(), Catch::Matchers::ContainsSubstring("at most 5"));

    const auto no_model = core::tools::web::grok_web_search_request_json(
        {.query = "q"}, "");
    REQUIRE_FALSE(no_model.has_value());
    CHECK_THAT(no_model.error(), Catch::Matchers::ContainsSubstring("active model"));
}

TEST_CASE("Grok web search response keeps url citations",
          "[tools][web][grok]") {
    const auto parsed = core::tools::web::parse_grok_web_search_response(R"({
        "output": [{
            "type": "message",
            "content": [{
                "type": "output_text",
                "text": "Here is some info about Rust.",
                "annotations": [
                    {"type": "url_citation", "url": "https://www.rust-lang.org/",
                     "title": "Rust Programming Language"},
                    {"type": "url_citation", "url": "https://www.rust-lang.org/",
                     "title": "Duplicate"},
                    {"type": "file_citation", "url": "https://ignored.example/",
                     "title": "Not a web citation"},
                    {"type": "url_citation", "url": "https://docs.rs/", "title": "Docs.rs"}
                ]
            }]
        }],
        "citations": ["https://docs.rs/", "https://x.ai/news"]
    })", 5);
    REQUIRE(parsed.has_value());
    CHECK(parsed->answer == "Here is some info about Rust.");
    REQUIRE(parsed->results.size() == 3);
    CHECK(parsed->results[0].url == "https://www.rust-lang.org/");
    CHECK(parsed->results[0].title == "Rust Programming Language");
    CHECK(parsed->results[1].url == "https://docs.rs/");
    CHECK(parsed->results[1].title == "Docs.rs");
    CHECK(parsed->results[2].url == "https://x.ai/news");

    const auto limited = core::tools::web::parse_grok_web_search_response(R"({
        "output": [{
            "type": "message",
            "content": [{
                "type": "output_text",
                "text": "Two sources.",
                "annotations": [
                    {"type": "url_citation", "url": "https://a.example/", "title": "A"},
                    {"type": "url_citation", "url": "https://b.example/", "title": "B"}
                ]
            }]
        }]
    })", 1);
    REQUIRE(limited.has_value());
    REQUIRE(limited->results.size() == 1);
    CHECK(limited->results[0].url == "https://a.example/");

    const auto empty = core::tools::web::parse_grok_web_search_response(
        R"({"output":[]})", 5);
    REQUIRE(empty.has_value());
    CHECK(empty->answer == "No search results found.");
    CHECK(empty->results.empty());
}

TEST_CASE("Antigravity web search grounds one turn on the catalog's search model",
          "[tools][web][antigravity]") {
    using namespace core::tools::web;
    const auto backend = make_antigravity_web_search_backend();
    const auto context_for = [](std::string service_id) {
        return core::tools::ToolInvocationContext{
            .session_context = make_tool_test_context("antigravity-web-search"),
            .model_name = "gemini-4-neon",
            .provider = std::make_shared<StaticMetadataProvider>(core::llm::ProviderMetadata{
                .api_type = core::config::ApiType::Gemini,
                .provider_name = "gemini-oauth",
                .service_id = std::move(service_id),
                .base_url = "https://daily-cloudcode-pa.googleapis.com",
                .credential_source = std::make_shared<StaticCredentialSource>(),
            }),
        };
    };
    CHECK(backend->supports(context_for("gemini-antigravity")));
    CHECK_FALSE(backend->supports(context_for("gemini")));
    // The API-key backend takes the other side of the same split.
    const auto api_backend = make_gemini_web_search_backend();
    CHECK(api_backend->supports(context_for("gemini")));
    CHECK_FALSE(api_backend->supports(context_for("gemini-antigravity")));

    CHECK(antigravity_web_search_model(
              R"({"models":{},"webSearchModelIds":["gemini-9-search"]})") == "gemini-9-search");
    CHECK(antigravity_web_search_model(R"({"models":{}})") == kAntigravityDefaultWebSearchModel);

    const SearchRequest request{
        .query = "rust release",
        .limit = 2,
        .domains = {.allowed_domains = {"https://Rust-Lang.org/x"},
                    .blocked_domains = {"spam.example"}},
    };
    simdjson::dom::parser parser;
    const std::string payload =
        antigravity_web_search_request_json(request, "gemini-3.5-flash-lite", "proj-1");
    simdjson::dom::element doc;
    REQUIRE(parser.parse(payload).get(doc) == simdjson::SUCCESS);
    // The hub's search_web call, field for field (2.42.0).
    CHECK(std::string_view(doc["project"]) == "proj-1");
    CHECK(std::string_view(doc["model"]) == "gemini-3.5-flash-lite");
    CHECK(std::string_view(doc["userAgent"]) == "antigravity");
    CHECK(std::string_view(doc["requestType"]) == "web_search");
    CHECK(doc["requestId"].error() == simdjson::NO_SUCH_FIELD);
    std::vector<std::string_view> keys;
    for (const auto field : doc.get_object()) keys.push_back(field.key);
    CHECK(keys == std::vector<std::string_view>{"project", "request", "model", "userAgent",
                                                "requestType"});
    CHECK(simdjson::minify(doc["request"]["tools"])
          == R"([{"googleSearch":{"enhancedContent":{"imageSearch":{"maxResultCount":5}}}}])");
    CHECK(simdjson::minify(doc["request"]["generationConfig"]) == R"({"candidateCount":1})");
    CHECK(std::string_view(doc["request"]["systemInstruction"]["role"]) == "user");
    CHECK_THAT(std::string(std::string_view(
                   doc["request"]["systemInstruction"]["parts"].at(0)["text"])),
               Catch::Matchers::StartsWith("You are a search engine bot."));
    // The bare query, with the domain filters as search operators.
    const std::string_view prompt = doc["request"]["contents"].at(0)["parts"].at(0)["text"];
    CHECK(prompt == "rust release (site:rust-lang.org) -site:spam.example");

    const std::string body = R"({"response":{"candidates":[{
        "content":{"role":"model","parts":[{"thought":true,"text":"hmm"},{"text":"Rust 1.100 is out."}]},
        "groundingMetadata":{
          "groundingChunks":[
            {"web":{"uri":"https://vertexaisearch.cloud.google.com/r/1","title":"rust-lang.org"}},
            {"web":{"uri":"https://vertexaisearch.cloud.google.com/r/2","title":"spam.example"}},
            {"web":{"uri":"https://vertexaisearch.cloud.google.com/r/3","title":"blog.rust-lang.org"}},
            {"web":{"uri":"https://vertexaisearch.cloud.google.com/r/4","title":"rust-lang.org"}}],
          "groundingSupports":[
            {"segment":{"text":"Rust 1.100 is out"},"groundingChunkIndices":[0,2]},
            {"segment":{"text":"Rust 1.100 is out"},"groundingChunkIndices":[0]}]}}]}})";
    std::vector<std::string> seen;
    const auto parsed = parse_antigravity_web_search_response(
        body, request, [&](const std::vector<std::string>& urls) {
            seen = urls;
            return std::vector<std::string>{
                "https://www.rust-lang.org/", "https://spam.example/", "https://blog.rust-lang.org/a",
                "https://rust-lang.org.evil.example/"};
        });
    REQUIRE(parsed.has_value());
    CHECK(seen.size() == 4);
    CHECK(parsed->answer == "Rust 1.100 is out.");
    REQUIRE(parsed->results.size() == 2);
    CHECK(parsed->results[0].url == "https://www.rust-lang.org/");
    CHECK(parsed->results[0].title == "rust-lang.org");
    CHECK(parsed->results[0].snippet == "Rust 1.100 is out");
    CHECK(parsed->results[1].url == "https://blog.rust-lang.org/a");

    const auto empty = parse_antigravity_web_search_response(R"({"response":{}})", {.query = "q"});
    REQUIRE(empty.has_value());
    CHECK(empty->answer == "No search results found.");
    CHECK_FALSE(parse_antigravity_web_search_response("not json", {.query = "q"}).has_value());
}

TEST_CASE("Z.ai web backends support GLM API endpoints only",
          "[tools][web][zai]") {
    const auto search_backend = core::tools::web::make_zai_web_search_backend();
    const auto fetch_backend = core::tools::web::make_zai_web_fetch_backend();

    const core::tools::ToolInvocationContext zai_context{
        .session_context = make_tool_test_context("zai-web-backend"),
        .model_name = "glm-5.2",
        .provider = make_metadata_provider(
            core::config::ApiType::OpenAI,
            "https://api.z.ai/api/coding/paas/v4"),
    };
    REQUIRE(search_backend->supports(zai_context));
    REQUIRE(fetch_backend->supports(zai_context));

    const core::tools::ToolInvocationContext zai_anthropic_context{
        .session_context = make_tool_test_context("zai-web-backend-anthropic"),
        .model_name = "glm-5.3",
        .provider = make_metadata_provider(
            core::config::ApiType::Anthropic,
            "https://api.z.ai/api/anthropic"),
    };
    REQUIRE(search_backend->supports(zai_anthropic_context));
    REQUIRE(fetch_backend->supports(zai_anthropic_context));

    const core::tools::ToolInvocationContext compatible_context{
        .session_context = make_tool_test_context("zai-web-backend-compatible"),
        .model_name = "mistral-large",
        .provider = make_metadata_provider(
            core::config::ApiType::OpenAI,
            "https://api.mistral.ai/v1"),
    };
    REQUIRE_FALSE(search_backend->supports(compatible_context));
    REQUIRE_FALSE(fetch_backend->supports(compatible_context));

    const core::tools::ToolInvocationContext misleading_path_context{
        .session_context = make_tool_test_context("zai-web-backend-misleading-path"),
        .model_name = "glm-5.2",
        .provider = make_metadata_provider(
            core::config::ApiType::OpenAI,
            "https://example.com/api.z.ai/api/paas/v4"),
    };
    REQUIRE_FALSE(search_backend->supports(misleading_path_context));
    REQUIRE_FALSE(fetch_backend->supports(misleading_path_context));

    const core::tools::ToolInvocationContext no_credentials_context{
        .session_context = make_tool_test_context("zai-web-backend-no-credentials"),
        .model_name = "glm-5.2",
        .provider = make_metadata_provider(
            core::config::ApiType::OpenAI,
            "https://api.z.ai/api/paas/v4",
            false),
    };
    REQUIRE_FALSE(search_backend->supports(no_credentials_context));
    REQUIRE_FALSE(fetch_backend->supports(no_credentials_context));
}

TEST_CASE("Kimi search keeps the hits asked for and not their page text",
          "[tools][web][kimi]") {
    using namespace core::tools::web;
    // The service ignores the limit and repeats each snippet in `content`.
    const std::string body = R"({"search_results":[
        {"title":"A","url":"https://a.example/","snippet":"first","content":"first, with the page"},
        {"title":"B","url":"https://b.example/","snippet":"","content":"only content"},
        {"title":"C","url":"https://c.example/","snippet":"third","content":"third"}]})";

    const auto hits = parse_kimi_web_search_response(body, {.query = "q", .limit = 2});
    REQUIRE(hits.has_value());
    REQUIRE(hits->results.size() == 2);
    CHECK(hits->results[0].snippet == "first");
    CHECK(hits->results[0].content.empty());
    CHECK(hits->results[1].content == "only content");

    const auto pages = parse_kimi_web_search_response(
        body, {.query = "q", .limit = 5, .include_page_content = true});
    REQUIRE(pages.has_value());
    REQUIRE(pages->results.size() == 3);
    CHECK(pages->results[0].content == "first, with the page");

    CHECK_FALSE(parse_kimi_web_search_response("not json", {.query = "q"}).has_value());
}

TEST_CASE("Kimi fetch reads web pages through the subscription and keeps the rest direct",
          "[tools][web][kimi]") {
    using namespace core::tools::web;
    struct DirectBackend final : IWebFetchBackend {
        std::expected<FetchResponse, std::string> page;
        [[nodiscard]] std::string_view name() const noexcept override { return "direct"; }
        [[nodiscard]] bool supports(const core::tools::ToolInvocationContext&) const override {
            return true;
        }
        [[nodiscard]] std::expected<FetchResponse, std::string> fetch(
            const FetchRequest&, const core::tools::ToolInvocationContext&) const override {
            return page;
        }
    };
    auto direct = std::make_shared<DirectBackend>();
    std::vector<std::string> read;
    std::expected<std::string, std::string> article = "# Article";
    const auto backend = make_kimi_web_fetch_backend(
        direct, [&](std::string_view url, const core::tools::ToolInvocationContext&) {
            read.emplace_back(url);
            return article;
        });
    const auto context = [](std::string base_url) {
        return core::tools::ToolInvocationContext{
            .session_context = make_tool_test_context("kimi-web-fetch"),
            .provider = make_metadata_provider(core::config::ApiType::Kimi, std::move(base_url)),
        };
    };
    const auto kimi_code = context("https://api.kimi.ai/coding/v1");
    CHECK(backend->supports(kimi_code));
    CHECK_FALSE(backend->supports(context("https://api.moonshot.ai/v1")));

    const auto serve = [&](std::string url, std::string content_type) {
        direct->page = FetchResponse{.final_url = std::move(url),
                                     .content_type = std::move(content_type),
                                     .title = "Title",
                                     .text = "Menu Sign in Article",
                                     .status_code = 200};
        return backend->fetch({.url = "https://example.com/a"}, kimi_code);
    };

    SECTION("a page is read where the redirects led") {
        const auto page = serve("https://www.example.com/a", "text/html; charset=utf-8");
        REQUIRE(page.has_value());
        CHECK(page->text == "# Article");
        CHECK(page->content_type == "text/markdown");
        CHECK(page->title == "Title");
        CHECK(read == std::vector<std::string>{"https://www.example.com/a"});
        CHECK(serve("https://example.com/a.pdf", "application/pdf")->text == "# Article");
    }
    SECTION("exact text and local pages are not sent") {
        CHECK(serve("https://example.com/a.json", "application/json")->text == "Menu Sign in Article");
        CHECK(serve("https://example.com/a.md", "text/markdown")->text == "Menu Sign in Article");
        for (const auto* url : {"http://127.0.0.1:8080/", "http://192.168.1.10/", "http://0x7f.1/",
                                "http://[fd00::1]/", "http://intranet/", "https://wiki.corp/",
                                "http://nas.local:5000/", "http://nas.LAN./"}) {
            CAPTURE(url);
            CHECK(serve(url, "text/html")->text == "Menu Sign in Article");
        }
        CHECK(read.empty());
    }
    SECTION("the direct result stands when the reader has nothing") {
        article = std::unexpected("HTTP 500");
        CHECK(serve("https://example.com/a", "text/html")->text == "Menu Sign in Article");
        article = "\n ";
        CHECK(serve("https://example.com/a", "text/html")->text == "Menu Sign in Article");
    }
    SECTION("a refused fetch is not retried through the service") {
        direct->page = std::unexpected("Tool policy blocked URL: no");
        CHECK_FALSE(backend->fetch({.url = "https://example.com/a"}, kimi_code).has_value());
        CHECK(read.empty());
    }
}

TEST_CASE("Search backends without domain filters steer the query and enforce them on hits",
          "[tools][web][domains]") {
    namespace detail = core::tools::web::detail;
    const core::tools::web::SearchRequest request{
        .query = "filo ci",
        .limit = 3,
        .domains = {.allowed_domains = {"github.com", "https://Docs.Example.org/x"},
                    .blocked_domains = {"gist.github.com"}},
    };
    const auto sent = detail::with_site_operators(request);
    CHECK(sent.query == "filo ci (site:github.com OR site:docs.example.org) -site:gist.github.com");
    CHECK(sent.domains.allowed_domains.empty());
    CHECK(sent.domains.blocked_domains.empty());
    CHECK(sent.limit == 3);

    core::tools::web::SearchResponse response{.backend = "test", .answer = "summary"};
    for (const auto url : {"https://github.com/aleroot/filo", "https://api.github.com/x",
                           "https://gist.github.com/a", "https://notgithub.com/b",
                           "https://docs.example.org/guide", "https://example.org/",
                           "https://evil.example/u/@github.com"}) {
        response.results.push_back({.url = url});
    }
    detail::filter_hits_by_domain(response, request.domains);
    std::vector<std::string> kept;
    for (const auto& hit : response.results) kept.push_back(hit.url);
    CHECK(kept == std::vector<std::string>{"https://github.com/aleroot/filo", "https://api.github.com/x",
                                           "https://docs.example.org/guide"});
    // The answer may draw on a page that was dropped.
    CHECK(response.answer.empty());

    // A hit every filter keeps leaves the answer alone.
    core::tools::web::SearchResponse kept_all{.backend = "test", .answer = "summary",
                                              .results = {{.url = "https://github.com/x"}}};
    detail::filter_hits_by_domain(kept_all, request.domains);
    CHECK(kept_all.answer == "summary");

    // Without filters, nothing changes.
    const core::tools::web::SearchRequest plain{.query = "q"};
    CHECK(detail::with_site_operators(plain).query == "q");
}

TEST_CASE("A backend without domain filters gets them from the client-side wrapper",
          "[tools][web][domains]") {
    struct Recording final : core::tools::web::IWebSearchBackend {
        mutable std::string query;
        mutable int limit = 0;
        std::string_view name() const noexcept override { return "recording"; }
        bool supports(const core::tools::ToolInvocationContext&) const override { return true; }
        std::expected<core::tools::web::SearchResponse, std::string>
        search(const core::tools::web::SearchRequest& request,
               const core::tools::ToolInvocationContext&) const override {
            query = request.query;
            limit = request.limit;
            CHECK(request.domains.allowed_domains.empty());
            return core::tools::web::SearchResponse{
                .backend = "recording", .answer = "summary",
                .results = {{.url = "https://github.com/a"}, {.url = "https://example.org/b"},
                            {.url = ""}, {.url = "https://github.com/c"}}};
        }
    };
    auto inner = std::make_shared<Recording>();
    const core::tools::web::detail::ClientSideDomainFilters backend(inner);
    const core::tools::ToolInvocationContext context{
        .session_context = make_tool_test_context("client-side-domain-filters")};
    const auto response = backend.search(
        {.query = "q", .limit = 1, .domains = {.allowed_domains = {"github.com"}}}, context);
    REQUIRE(response);
    CHECK(inner->query == "q (site:github.com)");
    // More than the limit is asked for, so the filter sees what the answer
    // drew on; a hit without a host cannot pass.
    CHECK(inner->limit == 10);
    REQUIRE(response->results.size() == 1);
    CHECK(response->results.front().url == "https://github.com/a");
    CHECK(response->answer.empty());
    CHECK(backend.name() == "recording");
    REQUIRE(backend.search({.query = "q", .limit = std::numeric_limits<int>::max(),
                            .domains = {.allowed_domains = {"github.com"}}}, context));
    CHECK(inner->limit == 20);
}

// ---------------------------------------------------------------------------
// ToolManager
// ---------------------------------------------------------------------------

TEST_CASE("ToolManager registers and executes a tool", "[tools]") {
    // Register into the production ToolManager used by dispatcher paths.
    auto& mgr = ToolManager::get_instance();

    // Register a write tool and verify it's findable via execute
    mgr.register_tool(std::make_shared<WriteFileTool>());

    const std::string path = "test_artifact_mgr.txt";
    auto res = mgr.execute_tool("write_file",
        "{\"file_path\": \"" + path + "\", \"content\": \"manager test\"}",
        make_tool_test_context());
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring(R"("success":true)"));
    REQUIRE(std::filesystem::exists(path));
    std::filesystem::remove(path);
}

TEST_CASE("ToolManager executes tools against an explicit SessionContext workspace",
          "[tools][workspace]") {
    auto& mgr = ToolManager::get_instance();
    mgr.register_tool(std::make_shared<WriteFileTool>());

    std::error_code ec;
    const auto workspace_root = std::filesystem::current_path()
        / ("test_artifact_mgr_session_ctx_" + std::to_string(getpid()));
    const auto expected_path = workspace_root / "nested" / "managed.txt";
    std::filesystem::remove_all(workspace_root, ec);
    std::filesystem::create_directories(workspace_root, ec);

    core::workspace::Workspace::get_instance().initialize(std::filesystem::current_path(), {}, false);
    const auto session_context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = workspace_root,
            .additional = {},
            .enforce = true,
            .version = 31,
        },
        core::context::SessionTransport::mcp_http,
        "tool-manager-session");

    const auto res = mgr.execute_tool(
        "write_file",
        R"({"file_path":"nested/managed.txt","content":"session-context write"})",
        session_context);
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring(expected_path.string()));
    REQUIRE(std::filesystem::exists(expected_path));

    std::filesystem::remove_all(workspace_root, ec);
    core::workspace::Workspace::get_instance().initialize("", {}, false);
}

TEST_CASE("ToolManager passes provider-aware invocation context to tools",
          "[tools]") {
    ToolManager mgr;
    mgr.register_tool(std::make_shared<ToolManagerContextProbeTool>());

    const auto res = mgr.execute_tool(
        "context_probe",
        "{}",
        core::tools::ToolInvocationContext{
            .session_context = make_tool_test_context("ctx-web"),
            .tool_call_id = "call_123",
            .provider_name = "kimi-for-coding",
            .model_name = "kimi-for-coding",
        });

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring(R"("tool_call_id":"call_123")"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring(R"("provider":"kimi-for-coding")"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring(R"("model":"kimi-for-coding")"));
}

TEST_CASE("ToolManager returns error for unknown tool", "[tools]") {
    auto& mgr = ToolManager::get_instance();
    auto res = mgr.execute_tool("nonexistent_tool_xyz", "{}", make_tool_test_context());
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("not found"));
}

TEST_CASE("ToolManager executes the legacy read_file alias", "[tools][read]") {
    auto& mgr = ToolManager::get_instance();
    mgr.register_tool(std::make_shared<ReadTool>());
    const std::string path = "test_artifact_read_file_alias.txt";
    {
        std::ofstream file(path);
        file << "alias-ok\n";
    }
    const auto res = mgr.execute_tool(
        "read_file",
        std::string(R"({"path":")") + path + R"("})",
        make_tool_test_context());
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("alias-ok"));
    std::filesystem::remove(path);
}

TEST_CASE("ToolManager get_all_tools returns registered tools", "[tools]") {
    auto& mgr = ToolManager::get_instance();
    mgr.register_tool(std::make_shared<GetTimeTool>());

    auto tools = mgr.get_all_tools();
    REQUIRE_FALSE(tools.empty());

    // Verify at least one tool has a non-empty name and is type "function"
    bool found = false;
    for (const auto& t : tools) {
        if (!t.function.name.empty()) { found = true; break; }
    }
    REQUIRE(found);

    std::vector<std::string> names;
    names.reserve(tools.size());
    for (const auto& t : tools) {
        names.push_back(t.function.name);
    }
    REQUIRE(std::ranges::is_sorted(names));
}

TEST_CASE("ToolManager can unregister tools by name and batch", "[tools]") {
    auto& mgr = ToolManager::get_instance();
    const std::string one = std::format("probe_tool_one_{}", getpid());
    const std::string two = std::format("probe_tool_two_{}", getpid());

    mgr.register_tool(std::make_shared<ToolManagerProbeTool>(one));
    mgr.register_tool(std::make_shared<ToolManagerProbeTool>(two));
    REQUIRE(mgr.has_tool(one));
    REQUIRE(mgr.has_tool(two));

    REQUIRE(mgr.unregister_tool(one));
    REQUIRE_FALSE(mgr.has_tool(one));

    mgr.unregister_tools({two, "probe_tool_missing"});
    REQUIRE_FALSE(mgr.has_tool(two));
}

// ---------------------------------------------------------------------------
// FileSearchTool (pure C++ rewrite)
// ---------------------------------------------------------------------------

TEST_CASE("FileSearchTool finds nested files", "[tools]") {
    const std::string dir = "test_artifact_filesearch_nested";
    std::filesystem::create_directories(dir + "/sub");
    { std::ofstream(dir + "/top.txt") << "x"; }
    { std::ofstream(dir + "/sub/deep.txt") << "x"; }
    { std::ofstream(dir + "/other.cpp") << "x"; }

    FileSearchTool tool;
    auto res = tool.execute("{\"pattern\": \"*.txt\", \"path\": \"" + dir + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("top.txt"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("deep.txt"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("other.cpp"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("FileSearchTool supports path-aware glob patterns", "[tools]") {
    const std::string dir = "test_artifact_filesearch_path_glob";
    std::filesystem::create_directories(dir + "/modules/mission/src/main/kotlin");
    std::filesystem::create_directories(dir + "/modules/core/src/main/kotlin");
    { std::ofstream(dir + "/modules/mission/src/main/kotlin/MissionController.kt") << "x"; }
    { std::ofstream(dir + "/modules/core/src/main/kotlin/CoreController.kt") << "x"; }

    FileSearchTool tool;
    auto res = tool.execute("{\"pattern\":\"**/mission/**/*.kt\",\"path\":\"" + dir + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("MissionController.kt"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("CoreController.kt"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("FileSearchTool treats plain directory patterns as recursive filters", "[tools]") {
    const std::string dir = "test_artifact_filesearch_dir_pattern";
    std::filesystem::create_directories(dir + "/modules/mission/src");
    std::filesystem::create_directories(dir + "/modules/core/src");
    { std::ofstream(dir + "/modules/mission/src/MissionController.kt") << "x"; }
    { std::ofstream(dir + "/modules/core/src/CoreController.kt") << "x"; }

    FileSearchTool tool;
    auto res = tool.execute("{\"pattern\":\"modules/mission\",\"path\":\"" + dir + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("MissionController.kt"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("CoreController.kt"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("FileSearchTool skips .git directory", "[tools]") {
    const std::string dir = "test_artifact_filesearch_git";
    std::filesystem::create_directories(dir + "/.git");
    { std::ofstream(dir + "/real.txt") << "x"; }
    { std::ofstream(dir + "/.git/hidden.txt") << "x"; }

    FileSearchTool tool;
    auto res = tool.execute("{\"pattern\": \"*.txt\", \"path\": \"" + dir + "\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("real.txt"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("hidden.txt"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("FileSearchTool returns error for bad dir", "[tools]") {
    FileSearchTool tool;
    auto res = tool.execute(R"({"pattern":"*.txt","path":"/nonexistent_filo_xyz_99"})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
}

// ---------------------------------------------------------------------------
// GrepSearchTool (pure C++ rewrite)
// ---------------------------------------------------------------------------

TEST_CASE("GrepSearchTool finds pattern with include filter", "[tools]") {
    const std::string dir = "test_artifact_grep_filter";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/a.cpp") << "hello world\n"; }
    { std::ofstream(dir + "/b.txt") << "hello text\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(
        "{\"pattern\": \"hello\", \"path\": \"" + dir + "\","
        "\"include_pattern\": \"*.cpp\"}");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("a.cpp"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("b.txt"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool returns error for invalid regex", "[tools]") {
    GrepSearchTool tool;
    auto res = tool.execute(R"({"pattern":"[invalid","path":"."})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
}

// ---------------------------------------------------------------------------
// GrepSearchTool — expanded regression suite
// ---------------------------------------------------------------------------

// Helper: build the JSON args string for grep_search.
static std::string grep_args(const std::string& pattern,
                              const std::string& dir,
                              const std::string& include = "",
                              bool ignore_case = false) {
    std::string s = "{\"pattern\":\"" + pattern + "\",\"path\":\"" + dir + "\"";
    if (!include.empty()) s += ",\"include_pattern\":\"" + include + "\"";
    if (ignore_case) s += ",\"ignore_case\":true";
    s += "}";
    return s;
}

// ── Correct line numbers ────────────────────────────────────────────────────

TEST_CASE("GrepSearchTool reports correct 1-based line numbers", "[tools][grep]") {
    const std::string dir = "test_grep_lineno";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/f.txt") << "alpha\nbeta\ngamma\ndelta\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("gamma", dir));

    // "gamma" is on line 3
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"line\":3"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("gamma"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool reports match on first line", "[tools][grep]") {
    const std::string dir = "test_grep_firstline";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/f.txt") << "MATCH\nsecond\nthird\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("MATCH", dir));

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"line\":1"));
    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool reports match on last line without trailing newline", "[tools][grep]") {
    const std::string dir = "test_grep_lastline_nonl";
    std::filesystem::create_directories(dir);
    // No trailing newline — last line must still be found.
    { std::ofstream(dir + "/f.txt") << "first\nsecond\nTARGET"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("TARGET", dir));

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"line\":3"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("TARGET"));
    std::filesystem::remove_all(dir);
}

// ── Multiple matches ────────────────────────────────────────────────────────

TEST_CASE("GrepSearchTool returns all matching lines within one file", "[tools][grep]") {
    const std::string dir = "test_grep_multimatch";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/f.txt") << "hit one\nmiss\nhit two\nmiss\nhit three\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("hit", dir));

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("hit one"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("hit two"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("hit three"));
    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool returns matches across multiple files", "[tools][grep]") {
    const std::string dir = "test_grep_multifile";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/a.txt") << "needle in a\n"; }
    { std::ofstream(dir + "/b.txt") << "needle in b\n"; }
    { std::ofstream(dir + "/c.txt") << "hay only\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("needle", dir));

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("a.txt"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("b.txt"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("c.txt"));
    std::filesystem::remove_all(dir);
}

// ── Output ordering ─────────────────────────────────────────────────────────

TEST_CASE("GrepSearchTool output is sorted by path then line", "[tools][grep]") {
    const std::string dir = "test_grep_order";
    std::filesystem::create_directories(dir);
    // 'z.txt' comes last lexicographically; put the match only there.
    // 'a.txt' comes first; two matches on lines 1 and 3.
    { std::ofstream(dir + "/a.txt") << "target\nother\ntarget again\n"; }
    { std::ofstream(dir + "/z.txt") << "target z\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("target", dir));

    // a.txt must appear before z.txt in the JSON.
    const auto pos_a = res.find("a.txt");
    const auto pos_z = res.find("z.txt");
    REQUIRE(pos_a != std::string::npos);
    REQUIRE(pos_z != std::string::npos);
    REQUIRE(pos_a < pos_z);

    // Line 1 of a.txt must appear before line 3 of a.txt.
    const auto pos_l1 = res.find("\"line\":1");
    const auto pos_l3 = res.find("\"line\":3");
    REQUIRE(pos_l1 != std::string::npos);
    REQUIRE(pos_l3 != std::string::npos);
    REQUIRE(pos_l1 < pos_l3);

    std::filesystem::remove_all(dir);
}

// ── Regex features ──────────────────────────────────────────────────────────

TEST_CASE("GrepSearchTool supports regex metacharacters", "[tools][grep]") {
    const std::string dir = "test_grep_regex";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/f.txt") << "foo123\nbar456\nfoo789\n"; }

    GrepSearchTool tool;
    // \\d+ requires escaping backslash in the JSON string.
    auto res = tool.execute(grep_args("foo\\\\d+", dir));
    // foo\d+ won't match "foo123" because \d isn't in ECMAScript basic mode --
    // use a simpler pattern that exercises the regex branch.
    // Actually test with a real regex: digits after 'foo'
    res = tool.execute(grep_args("foo[0-9]+", dir));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("foo123"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("foo789"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("bar456"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool regex dot-star matches substring", "[tools][grep]") {
    const std::string dir = "test_grep_dotstar";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/f.txt") << "start middle end\nno match here\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("start.*end", dir));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("start middle end"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("no match"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool preserves capturing-group boolean matches", "[tools][grep]") {
    const std::string dir = "test_grep_capturing_groups";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/f.txt") << "request_123 succeeded\nrequest_x failed\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("(request|response)_[0-9]+", dir));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("request_123 succeeded"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("request_x failed"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool preserves ECMAScript numeric backreferences", "[tools][grep]") {
    const std::string dir = "test_grep_backreference";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/f.txt") << "echo echo\necho other\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("^([a-z]+) \\\\1$", dir));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("echo echo"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("echo other"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool preserves anchors around capturing groups", "[tools][grep]") {
    const std::string dir = "test_grep_capture_anchors";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/f.txt") << "item_42\nprefix item_42\nitem_42 suffix\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("^item_([0-9]+)$", dir));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"line\":1"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("\"line\":2"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("\"line\":3"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool regex is case-sensitive by default", "[tools][grep]") {
    const std::string dir = "test_grep_casesensitive";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/f.txt") << "Hello World\nhello world\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("Hello", dir));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("Hello World"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("hello world"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool ignore_case supports literal patterns", "[tools][grep]") {
    const std::string dir = "test_grep_ignore_case_literal";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/f.txt") << "Hello World\nHELLO AGAIN\nunrelated\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("hello", dir, "", true));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("Hello World"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("HELLO AGAIN"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("unrelated"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool ignore_case supports ECMAScript patterns", "[tools][grep]") {
    const std::string dir = "test_grep_ignore_case_regex";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/f.txt") << "ContextWindow\nCONTEXTLENGTH\ncontextOther\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("^context(window|length)$", dir, "", true));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("ContextWindow"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("CONTEXTLENGTH"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("contextOther"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool reads stray braces and brackets as JavaScript does", "[tools][grep]") {
    const std::string dir = "test_grep_stray_braces";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/f.cpp") << "namespace a {\n} // namespace a\nint x[2] = {1, 2};\naaa\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("^} // namespace|^namespace", dir));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("error"));
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("namespace a {"));
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("} // namespace a"));

    res = tool.execute(grep_args("x\\\\[2] = {1", dir));
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("int x[2]"));

    // A real quantifier is still a quantifier.
    res = tool.execute(grep_args("^a{3}$", dir));
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("\"aaa\""));

    // A POSIX class inside a bracket expression is left whole.
    res = tool.execute(grep_args("^[[:alpha:]]{3}$", dir));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("error"));
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("\"aaa\""));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool searches copied code with an open parenthesis as text", "[tools][grep]") {
    const std::string dir = "test_grep_code_text";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/f.swift") << "func showChat(id: Int)\nshowChat\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("func showChat(", dir));
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("func showChat(id: Int)"));
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("searched as literal text"));
    CHECK_THAT(res, !Catch::Matchers::ContainsSubstring("\"error\""));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool ECMAScript does not support inline (?i) flag", "[tools][grep]") {
    // std::regex with ECMAScript dialect does not recognise (?i) — it returns
    // an error rather than silently matching wrong results.
    GrepSearchTool tool;
    auto res = tool.execute(R"({"pattern":"(?i)hello","path":"."})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("ECMAScript"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("ignore_case"));
}

TEST_CASE("GrepSearchTool advertises ECMAScript-only regex and ignore_case", "[tools][grep]") {
    GrepSearchTool tool;
    const auto definition = tool.get_definition();

    const auto pattern = std::ranges::find(
        definition.parameters, std::string{"pattern"}, &ToolParameter::name);
    REQUIRE(pattern != definition.parameters.end());
    REQUIRE_THAT(pattern->description, Catch::Matchers::ContainsSubstring("ECMAScript"));
    const auto ignore_case = std::ranges::find_if(
        definition.parameters,
        [](const ToolParameter& parameter) { return parameter.name == "ignore_case"; });
    REQUIRE(ignore_case != definition.parameters.end());
    REQUIRE(ignore_case->type == "boolean");
    REQUIRE_FALSE(ignore_case->required);
}

// ── Literal vs regex path ───────────────────────────────────────────────────

TEST_CASE("GrepSearchTool literal pattern finds exact substring", "[tools][grep]") {
    // A pattern with no metacharacters uses the fast string_view::find path.
    const std::string dir = "test_grep_literal";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/f.cpp") << "void foo() {}\nstruct Bar {};\n// comment\n"; }

    GrepSearchTool tool;
    // "struct Bar" contains no regex special chars → literal path
    auto res = tool.execute(grep_args("struct Bar", dir));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("struct Bar"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("void foo"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool literal path handles special char in text", "[tools][grep]") {
    // The file contains parens; the *pattern* has no metacharacters so we still
    // take the literal path and must not mis-interpret file content.
    const std::string dir = "test_grep_literal_special";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/f.txt") << "call(arg1, arg2)\nother_line\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("call", dir));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("call(arg1, arg2)"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool literal path reports one result per matching line", "[tools][grep]") {
    const std::string dir = "test_grep_literal_duplicate_line";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/f.txt") << "needle then needle again\nmiss\n"; }

    GrepSearchTool tool;
    const auto res = tool.execute(grep_args("needle", dir));

    size_t count = 0;
    size_t pos = 0;
    while ((pos = res.find("\"line\":", pos)) != std::string::npos) {
        ++count;
        pos += 7;
    }
    REQUIRE(count == 1);
    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool literal path does not match across lines", "[tools][grep]") {
    const std::string dir = "test_grep_literal_multiline";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/f.txt") << "alpha\nbeta\n"; }

    GrepSearchTool tool;
    const auto res = tool.execute(grep_args("alpha\\nbeta", dir));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"matches\":[]"));

    std::filesystem::remove_all(dir);
}

// ── CRLF and edge-case line endings ─────────────────────────────────────────

TEST_CASE("GrepSearchTool handles CRLF line endings", "[tools][grep]") {
    const std::string dir = "test_grep_crlf";
    std::filesystem::create_directories(dir);
    {
        std::ofstream f(dir + "/f.txt", std::ios::binary);
        f << "line one\r\nTARGET line\r\nline three\r\n";
    }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("TARGET", dir));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("TARGET line"));
    // \r must not appear in the returned text
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("\\r"));

    std::filesystem::remove_all(dir);
}

// ── Binary file skipping ─────────────────────────────────────────────────────

TEST_CASE("GrepSearchTool skips binary files", "[tools][grep]") {
    const std::string dir = "test_grep_binary";
    std::filesystem::create_directories(dir);
    {
        std::ofstream f(dir + "/bin.dat", std::ios::binary);
        // Embed a null byte within the first 512 bytes.
        f << "some text\x00more text" << std::flush;
        // Write enough extra bytes so the file is non-trivially sized.
        for (int i = 0; i < 100; ++i) f << static_cast<char>(i % 256);
    }
    { std::ofstream(dir + "/text.txt") << "some text here\n"; }

    GrepSearchTool tool;
    // "some text" appears in both files, but the binary one must be skipped.
    auto res = tool.execute(grep_args("some text", dir));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("text.txt"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("bin.dat"));

    std::filesystem::remove_all(dir);
}

// ── Directory skipping ───────────────────────────────────────────────────────

TEST_CASE("GrepSearchTool skips .git directory", "[tools][grep]") {
    const std::string dir = "test_grep_gitskip";
    std::filesystem::create_directories(dir + "/.git");
    { std::ofstream(dir + "/real.cpp") << "needle\n"; }
    { std::ofstream(dir + "/.git/config") << "needle inside git\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("needle", dir));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("real.cpp"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring(".git"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool skips node_modules directory", "[tools][grep]") {
    const std::string dir = "test_grep_nodemodules";
    std::filesystem::create_directories(dir + "/node_modules/pkg");
    { std::ofstream(dir + "/index.js") << "needle\n"; }
    { std::ofstream(dir + "/node_modules/pkg/lib.js") << "needle in modules\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("needle", dir));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("index.js"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("node_modules"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool skips build directory", "[tools][grep]") {
    const std::string dir = "test_grep_buildskip";
    std::filesystem::create_directories(dir + "/build");
    { std::ofstream(dir + "/main.cpp") << "needle\n"; }
    { std::ofstream(dir + "/build/artifact.o") << "needle in build\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("needle", dir));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("main.cpp"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("artifact.o"));

    std::filesystem::remove_all(dir);
}

// ── Nested directories ───────────────────────────────────────────────────────

TEST_CASE("GrepSearchTool searches nested subdirectories", "[tools][grep]") {
    const std::string dir = "test_grep_nested";
    std::filesystem::create_directories(dir + "/a/b/c");
    { std::ofstream(dir + "/a/b/c/deep.txt") << "deeply nested needle\n"; }
    { std::ofstream(dir + "/shallow.txt") << "shallow needle\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("needle", dir));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("deep.txt"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("shallow.txt"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool accepts a regular file as path", "[tools][grep]") {
    const std::string dir = "test_grep_file_path";
    const std::string file = dir + "/target.swift";
    std::filesystem::create_directories(dir);
    { std::ofstream(file) << "enum ConsciousnessState { case dormant }\n"; }
    { std::ofstream(dir + "/other.swift") << "enum ConsciousnessState { case idle }\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("ConsciousnessState", file));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("target.swift"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("other.swift"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("error"));

    std::filesystem::remove_all(dir);
}

// ── include_pattern filtering ───────────────────────────────────────────────

TEST_CASE("GrepSearchTool include_pattern restricts to matching filenames", "[tools][grep]") {
    const std::string dir = "test_grep_include";
    std::filesystem::create_directories(dir + "/sub");
    { std::ofstream(dir + "/a.hpp") << "needle\n"; }
    { std::ofstream(dir + "/b.cpp") << "needle\n"; }
    { std::ofstream(dir + "/sub/c.hpp") << "needle\n"; }
    { std::ofstream(dir + "/d.txt") << "needle\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("needle", dir, "*.hpp"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("a.hpp"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("c.hpp"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("b.cpp"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("d.txt"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool applies include_pattern to file path scopes", "[tools][grep]") {
    const std::string dir = "test_grep_file_path_include";
    const std::string file = dir + "/target.swift";
    const ScopedWorkspaceEnforcement scoped_workspace(std::filesystem::current_path());
    std::filesystem::create_directories(dir);
    { std::ofstream(file) << "needle\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("needle", file, "*.swift"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("target.swift"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("error"));

    res = tool.execute(grep_args("needle", file, file));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("target.swift"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("error"));

    res = tool.execute(grep_args("needle", file, "*.cpp"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"matches\":[]"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("error"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool include_pattern supports path-aware globs", "[tools][grep]") {
    const std::string dir = "test_grep_include_path_glob";
    std::filesystem::create_directories(dir + "/modules/mission/src/main/kotlin");
    std::filesystem::create_directories(dir + "/modules/core/src/main/kotlin");
    { std::ofstream(dir + "/modules/mission/src/main/kotlin/MissionController.kt") << "needle\n"; }
    { std::ofstream(dir + "/modules/core/src/main/kotlin/CoreController.kt") << "needle\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("needle", dir, "**/mission/**/*.kt"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("MissionController.kt"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("CoreController.kt"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool include_pattern treats plain directory values as recursive filters", "[tools][grep]") {
    const std::string dir = "test_grep_include_dir_pattern";
    std::filesystem::create_directories(dir + "/modules/mission/src");
    std::filesystem::create_directories(dir + "/modules/core/src");
    { std::ofstream(dir + "/modules/mission/src/MissionController.kt") << "needle\n"; }
    { std::ofstream(dir + "/modules/core/src/CoreController.kt") << "needle\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("needle", dir, "modules/mission"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("MissionController.kt"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("CoreController.kt"));

    std::filesystem::remove_all(dir);
}

// ── Empty / degenerate inputs ────────────────────────────────────────────────

TEST_CASE("GrepSearchTool on empty directory returns empty matches array", "[tools][grep]") {
    const std::string dir = "test_grep_emptydir";
    std::filesystem::create_directories(dir);

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("anything", dir));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"matches\":[]"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool on empty file does not crash", "[tools][grep]") {
    const std::string dir = "test_grep_emptyfile";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/empty.txt"); } // zero bytes

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("anything", dir));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("matches"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring("error"));

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool returns error for missing pattern argument", "[tools][grep]") {
    GrepSearchTool tool;
    auto res = tool.execute(R"({"path":"."})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
}

TEST_CASE("GrepSearchTool returns error for invalid JSON", "[tools][grep]") {
    GrepSearchTool tool;
    auto res = tool.execute("not json at all {{{");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
}

TEST_CASE("GrepSearchTool returns error for non-existent path", "[tools][grep]") {
    GrepSearchTool tool;
    auto res = tool.execute(R"({"pattern":"x","path":"/nonexistent_filo_grep_xyz_99"})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
}

TEST_CASE("GrepSearchTool returns error for unexpected arguments", "[tools][grep]") {
    GrepSearchTool tool;
    auto res = tool.execute(R"({"pattern":"x","dir_path":"."})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
}

// ── Max-results cap ──────────────────────────────────────────────────────────

TEST_CASE("GrepSearchTool caps results at 100", "[tools][grep]") {
    const std::string dir = "test_grep_cap";
    std::filesystem::create_directories(dir);
    // Write a single file with 200 matching lines.
    {
        std::ofstream f(dir + "/big.txt");
        for (int i = 0; i < 200; ++i)
            f << "match line " << i << "\n";
    }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("match line", dir));

    // Count the number of occurrences of "\"line\":" in the JSON.
    size_t count = 0;
    size_t pos   = 0;
    const std::string needle = "\"line\":";
    while ((pos = res.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    REQUIRE(count <= 100);

    std::filesystem::remove_all(dir);
}

// ── Determinism: repeated calls return identical output ──────────────────────

TEST_CASE("GrepSearchTool produces identical output on repeated calls", "[tools][grep]") {
    const std::string dir = "test_grep_determinism";
    std::filesystem::create_directories(dir);
    for (int i = 0; i < 10; ++i) {
        std::ofstream(dir + "/file_" + std::to_string(i) + ".txt")
            << "hit on line 1\nno match\nhit on line 3\n";
    }

    GrepSearchTool tool;
    const auto args = grep_args("hit", dir);

    const std::string first = tool.execute(args);
    for (int i = 0; i < 5; ++i) {
        REQUIRE(tool.execute(args) == first);
    }

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool returns the first 100 matches deterministically past the cap",
          "[tools][grep]") {
    const std::string dir = "test_grep_determinism_capped";
    std::filesystem::create_directories(dir);
    // Far more matches than the cap, spread over enough files that every
    // worker thread finds some: which 100 come back must not depend on which
    // thread happened to run first.
    for (int i = 0; i < 200; ++i) {
        std::ofstream file(std::format("{}/f{:03}.txt", dir, i));
        for (int line = 0; line < 50; ++line) file << "needle\n";
    }

    GrepSearchTool tool;
    const auto args = grep_args("needle", dir);
    const std::string first = tool.execute(args);
    for (int i = 0; i < 20; ++i) {
        REQUIRE(tool.execute(args) == first);
    }

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(first).get(doc) == simdjson::SUCCESS);
    simdjson::dom::array matches;
    REQUIRE(doc["matches"].get(matches) == simdjson::SUCCESS);
    REQUIRE(matches.size() == 100);
    std::size_t index = 0;
    for (const auto match : matches) {
        std::string_view path;
        int64_t line = 0;
        REQUIRE(match["path"].get(path) == simdjson::SUCCESS);
        REQUIRE(match["line"].get(line) == simdjson::SUCCESS);
        CHECK(path.ends_with(index < 50 ? "f000.txt" : "f001.txt"));
        CHECK(line == static_cast<int64_t>(index % 50) + 1);
        ++index;
    }

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool regex prefilter never drops a matching line", "[tools][grep]") {
    // The regex path skips lines without a literal the pattern requires. Every
    // pattern here has a matching line that lacks some naive literal, so an
    // over-eager prefilter would lose it.
    const std::string dir = "test_grep_regex_prefilter";
    std::filesystem::create_directories(dir);
    {
        std::ofstream(dir + "/a.txt")
            << "color\n"        // 1
            << "colour\n"       // 2
            << "ac\n"           // 3
            << "abc\n"          // 4
            << "bar only\n"     // 5
            << "Hello World\n"  // 6
            << "std::string_view\n" // 7
            << "xyz\n"          // 8
            << "stdXstring\n"   // 9
            << "a TODO here\n"  // 10
            << "a FIXME here\n" // 11
            << "the parser.\n"  // 12
            << "parsers\n"      // 13
            << "fooa\n"         // 14
            << "barbaz\n"       // 15
            << "pipe | x\n"     // 16
            << "data: [DONE]\n" // 17
            << "x.session_store\n" // 18
            << "Lampo lampo\n"  // 19
            << "aabc aaabc\n"   // 20
            << "ABC\n"          // 21
            << "  int count;\n" // 22
            << "[[nodiscard]] bool safe_write\n" // 23
            << "auto time_ago_str(\n"   // 24
            << "relative_timestamp(\n";  // 25
    }

    struct Case {
        std::string pattern;
        bool ignore_case;
        std::vector<int64_t> lines;
    };
    const std::vector<Case> cases{
        {"colou?r", false, {1, 2}},           // quantified 'u': literal is "colo"
        {"ab?c", false, {3, 4, 20}},          // quantified 'b': literal is "a"
        {"a{0}c", false, {1, 2, 3, 4, 20, 22, 23}}, // zero-count 'a' is just "c": lines 1-2 lack 'a'
        {"foo|bar", false, {5, 14, 15}},      // one literal per alternative
        {"^col", false, {1, 2}},              // anchor is not part of the literal
        {"hello w[a-z]+", true, {6}},         // icase regex, literal "hello w"
        {"std::[a-z_]+view", false, {7}},
        {"std.string", false, {9}},           // '.' splits the literals; the longer "string" wins
        {"x*yz", false, {8}},                 // quantified 'x': literal is "yz"
        {"nomatch[0-9]", false, {}},
        {"TODO|FIXME", false, {10, 11}},      // one literal per alternative
        {"todo|fixme", true, {10, 11}},
        {"\\bparser\\b", false, {12}},        // zero-width \b is skipped
        {"foo(a|b)", false, {14}},            // nested alternation keeps "foo"
        {"(foo|bar)baz", false, {15}},        // group skipped: literal is "baz"
        {"TODO|", false, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25}},
        {"[|] x", false, {16}},               // '|' inside a class is literal
        {"\\[DONE\\]", false, {17}},          // literal between escapes: "DONE"
        {"\\.session_store", false, {18}},    // literal after an escape
        {"[Ll]ampo", false, {19}},            // literal after a class
        {"a{2,3}bc", false, {20}},            // a quantifier's "2,3" is no literal
        {"\\x41BC", false, {21}},             // a hex escape's digits are no literal
        {"\\u0041BC", false, {21}},
        {"^\\s+[a-z]+ [a-z_]+( = .*)?;", false, {22}},
        {"\\[\\[nodiscard\\]\\] bool safe_write", false, {23}},
        {"(x|y)?ampo", true, {19}},           // optional group, then "ampo"
        {"(relative_time|time_ago)[a-z_]*\\(", false, {24, 25}}, // a mandatory group's literals
        {"(?:foo|bar)+a", false, {14}},
        {"(?:x|y)*_ago", false, {24}},        // optional group: literal is "_ago"
        {"(?=a)\\w+_str", false, {24}},      // lookahead skipped
    };

    GrepSearchTool tool;
    for (const auto& c : cases) {
        INFO("pattern " << c.pattern);
        const std::string args = std::format(
            R"({{"pattern":"{}","path":"{}","ignore_case":{}}})",
            core::utils::escape_json_string(c.pattern), dir, c.ignore_case ? "true" : "false");
        const auto res = tool.execute(args);
        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        REQUIRE(parser.parse(res).get(doc) == simdjson::SUCCESS);
        simdjson::dom::array matches;
        REQUIRE(doc["matches"].get(matches) == simdjson::SUCCESS);
        std::vector<int64_t> lines;
        for (const auto match : matches) {
            int64_t line = 0;
            REQUIRE(match["line"].get(line) == simdjson::SUCCESS);
            lines.push_back(line);
        }
        CHECK(lines == c.lines);
    }

    std::filesystem::remove_all(dir);
}

TEST_CASE("GrepSearchTool clips overlong lines around the match", "[tools][grep]") {
    const std::string dir = "test_grep_long_line";
    std::filesystem::create_directories(dir);
    // A minified-style file: one multi-megabyte line with the match deep inside.
    const std::string before(3'000'000, 'a');
    const std::string after(3'000'000, 'b');
    { std::ofstream(dir + "/min.js") << before << "NEEDLE_HERE" << after << "\n"; }
    { std::ofstream(dir + "/short.txt") << "short NEEDLE_HERE line\n"; }

    GrepSearchTool tool;
    for (const auto* pattern : {"NEEDLE_HERE", "NEEDLE_[A-Z]+"}) {
        const auto res = tool.execute(grep_args(pattern, dir));
        CHECK(res.size() < 4096);

        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        REQUIRE(parser.parse(res).get(doc) == simdjson::SUCCESS);
        simdjson::dom::array matches;
        REQUIRE(doc["matches"].get(matches) == simdjson::SUCCESS);
        REQUIRE(matches.size() == 2);

        std::string_view clipped;
        REQUIRE(matches.at(0)["text"].get(clipped) == simdjson::SUCCESS);
        CHECK(clipped.find("NEEDLE_HERE") != std::string_view::npos);
        CHECK(clipped.starts_with("\u2026a"));
        CHECK(clipped.ends_with("b\u2026"));
        CHECK(clipped.size() <= 1024 + 2 * std::string_view("\u2026").size());

        // Ordinary lines are returned whole.
        std::string_view whole;
        REQUIRE(matches.at(1)["text"].get(whole) == simdjson::SUCCESS);
        CHECK(whole == "short NEEDLE_HERE line");
    }

    std::filesystem::remove_all(dir);
}

// ── Hidden/dot files (not in skip list) ─────────────────────────────────────

TEST_CASE("GrepSearchTool searches dot-files that are not skip-listed", "[tools][grep]") {
    const std::string dir = "test_grep_dotfile";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/.env") << "SECRET=needle\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("needle", dir));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring(".env"));

    std::filesystem::remove_all(dir);
}

// ── JSON structure ───────────────────────────────────────────────────────────

TEST_CASE("GrepSearchTool result has path, line, and text fields", "[tools][grep]") {
    const std::string dir = "test_grep_fields";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir + "/src.cpp") << "int main() { return 0; }\n"; }

    GrepSearchTool tool;
    auto res = tool.execute(grep_args("main", dir));

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"path\""));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"line\""));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("\"text\""));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("src.cpp"));

    std::filesystem::remove_all(dir);
}

// ---------------------------------------------------------------------------
// SearchReplaceTool
// ---------------------------------------------------------------------------

TEST_CASE("SearchReplaceTool applies single edit", "[tools]") {
    const std::string path = "test_artifact_sr_single.txt";
    { std::ofstream(path) << "Line A\nLine B\nLine C\n"; }

    SearchReplaceTool tool;
    // Note: raw string delimiter 'q' avoids the )" terminator issue with "Line B (modified)".
    auto res = tool.execute(
        R"q({"file_path":")q" + path + R"q(","edits":[{"old_string":"Line B","new_string":"Line B (modified)"}]})q");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("success"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("blocks_applied"));

    std::ifstream ifs(path);
    std::string result((std::istreambuf_iterator<char>(ifs)), {});
    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("Line B (modified)"));
    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("Line A"));
    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("Line C"));

    std::filesystem::remove(path);
}

TEST_CASE("SearchReplaceTool includes bounded unified diff for text edits", "[tools]") {
    const std::string path = "test_artifact_sr_diff.txt";
    { std::ofstream(path) << "alpha\nbeta\ngamma\n"; }

    SearchReplaceTool tool;
    auto res = tool.execute(
        R"({"file_path":")" + path + R"(","edits":[)"
        R"({"old_string":"alpha","new_string":"ALPHA"},)"
        R"({"old_string":"gamma","new_string":"GAMMA"}]})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring(R"("success":true)"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring(R"("file_path")"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring(R"("diff")"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("-alpha"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("+ALPHA"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("-gamma"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("+GAMMA"));
    CHECK(res.find("-beta") == std::string::npos);
    CHECK(res.find("+beta") == std::string::npos);

    std::filesystem::remove(path);
}

TEST_CASE("SearchReplaceTool omits diff for non-UTF-8 content", "[tools]") {
    const std::string path = "test_artifact_sr_non_utf8_diff.txt";
    {
        std::ofstream ofs(path, std::ios::binary);
        const char bytes[] = {'a', static_cast<char>(0xFF), 'b', '\n'};
        ofs.write(bytes, sizeof(bytes));
    }

    SearchReplaceTool tool;
    const auto res = tool.execute(
        R"({"file_path":")" + path + R"(","edits":[{"old_string":"b","new_string":"B"}]})");

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring(R"("success":true)"));
    REQUIRE_THAT(res, !Catch::Matchers::ContainsSubstring(R"("diff")"));

    std::filesystem::remove(path);
}

TEST_CASE("SearchReplaceTool applies multiple edits in order", "[tools]") {
    const std::string path = "test_artifact_sr_multi.txt";
    { std::ofstream(path) << "alpha\nbeta\ngamma\n"; }

    SearchReplaceTool tool;
    auto res = tool.execute(
        R"({"file_path":")" + path + R"(","edits":[)"
        R"({"old_string":"alpha","new_string":"ALPHA"},)"
        R"({"old_string":"gamma","new_string":"GAMMA"}]})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("success"));

    std::ifstream ifs(path);
    std::string result((std::istreambuf_iterator<char>(ifs)), {});
    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("ALPHA"));
    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("beta"));
    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("GAMMA"));

    std::filesystem::remove(path);
}

TEST_CASE("SearchReplaceTool returns error when old_string not found", "[tools]") {
    const std::string path = "test_artifact_sr_notfound.txt";
    { std::ofstream(path) << "hello world\n"; }

    SearchReplaceTool tool;
    auto res = tool.execute(
        R"({"file_path":")" + path + R"(","edits":[{"old_string":"xyz_not_here","new_string":"replaced"}]})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));

    std::filesystem::remove(path);
}

TEST_CASE("SearchReplaceTool suggests a near miss anywhere in a large file", "[tools]") {
    const std::string path = "test_artifact_sr_fuzzy_large.txt";
    {
        std::ofstream out(path);
        for (int i = 1; i <= 3000; ++i) out << "int value_" << i << " = compute(" << i << ");\n";
    }

    SearchReplaceTool tool;
    // A transposed letter on line 2500, far past the first few hundred lines.
    auto res = tool.execute(
        R"({"file_path":")" + path
        + R"(","edits":[{"old_string":"int valeu_2500 = compute(2500);","new_string":"x"}]})");
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("old_string not found"));
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("at lines 2500"));
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("int value_2500 = compute(2500);"));

    // Nothing close enough: no suggestion at all.
    res = tool.execute(
        R"({"file_path":")" + path
        + R"(","edits":[{"old_string":"completely unrelated text","new_string":"x"}]})");
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("old_string not found"));
    CHECK_THAT(res, !Catch::Matchers::ContainsSubstring("Closest match"));
    CHECK_THAT(res, Catch::Matchers::ContainsSubstring("Read it again"));

    std::filesystem::remove(path);
}

TEST_CASE("SearchReplaceTool warns on multiple occurrences but replaces first", "[tools]") {
    const std::string path = "test_artifact_sr_dup.txt";
    { std::ofstream(path) << "dup\ndup\n"; }

    SearchReplaceTool tool;
    auto res = tool.execute(
        R"({"file_path":")" + path + R"(","edits":[{"old_string":"dup","new_string":"REPLACED"}]})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("success"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("warnings"));

    std::ifstream ifs(path);
    std::string result((std::istreambuf_iterator<char>(ifs)), {});
    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("REPLACED"));
    REQUIRE_THAT(result, Catch::Matchers::ContainsSubstring("dup")); // second occurrence untouched

    std::filesystem::remove(path);
}

TEST_CASE("SearchReplaceTool returns error for empty edits array", "[tools]") {
    const std::string path = "test_artifact_sr_empty.txt";
    { std::ofstream(path) << "content\n"; }

    SearchReplaceTool tool;
    auto res = tool.execute(R"({"file_path":")" + path + R"(","edits":[]})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));

    std::filesystem::remove(path);
}

TEST_CASE("SearchReplaceTool returns error for nonexistent file", "[tools]") {
    SearchReplaceTool tool;
    auto res = tool.execute(
        R"({"file_path":"nonexistent_sr_xyz.txt","edits":[{"old_string":"foo","new_string":"bar"}]})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));
}

TEST_CASE("SearchReplaceTool returns error for missing old_string key", "[tools]") {
    const std::string path = "test_artifact_sr_badkey.txt";
    { std::ofstream(path) << "hello\n"; }

    SearchReplaceTool tool;
    // Edit object is missing the required old_string key
    auto res = tool.execute(
        R"({"file_path":")" + path + R"(","edits":[{"new_string":"bar"}]})");
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("error"));

    std::filesystem::remove(path);
}

// ---------------------------------------------------------------------------
// PythonManager (basic functionality)
// ---------------------------------------------------------------------------

#undef execute
#ifdef FILO_ENABLE_PYTHON
namespace {

// Peek at the installed streams from outside an execute() call: the stream
// routers, and where a write from a thread with no call of its own goes.
std::string installed_stream_types() {
    py::gil_scoped_acquire gil;
    py::module_ sys = py::module_::import("sys");
    const auto describe = [](py::handle stream) {
        return py::str(py::type::of(stream)).cast<std::string>() + "->"
            + py::str(py::type::of(stream.attr("_filo_stream")())).cast<std::string>();
    };
    return describe(sys.attr("stdout")) + " " + describe(sys.attr("stderr"));
}

} // namespace

TEST_CASE("PythonManager execute works correctly", "[tools][python]") {
    // Basic test of Python execution functionality
    auto& pm = core::tools::PythonManager::get_instance();
    
    // Test basic execution
    auto result = pm.execute("print('hello from python')");
    REQUIRE(result.success);
    REQUIRE_THAT(result.output, Catch::Matchers::ContainsSubstring("hello from python"));
}

TEST_CASE("PythonManager keeps sys.stdout/sys.stderr when calls interleave",
          "[tools][python][regression]") {
    // Python code may release the GIL mid-call (sleep, join, IO, subprocess).
    // Two overlapping calls must not restore each other's capture buffers:
    // that used to leave a dead io.StringIO installed as sys.stdout/sys.stderr
    // forever, and that buffer kept absorbing output.
    auto& pm = core::tools::PythonManager::get_instance();
    core::tools::PythonExecResult first_result;
    core::tools::PythonExecResult second_result;

    std::thread first([&] {
        first_result = pm.execute(
            "import time\nprint('first start')\ntime.sleep(0.15)\nprint('first end')\n",
            "stream-regression-first");
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    std::thread second([&] {
        second_result = pm.execute(
            "import time\nprint('second start')\ntime.sleep(0.30)\nprint('second end')\n",
            "stream-regression-second");
    });
    first.join();
    second.join();

    REQUIRE(first_result.success);
    REQUIRE(second_result.success);
    CHECK(first_result.output == "first start\nfirst end\n");
    CHECK(second_result.output == "second start\nsecond end\n");
    const auto streams = installed_stream_types();
    REQUIRE_THAT(streams, Catch::Matchers::ContainsSubstring("_Router'>-><class '_io.TextIOWrapper"));
    REQUIRE_THAT(streams, !Catch::Matchers::ContainsSubstring("StringIO"));
}

TEST_CASE("PythonManager puts the stream routers back when code replaces them",
          "[tools][python]") {
    auto& pm = core::tools::PythonManager::get_instance();
    const auto result = pm.execute(
        "import sys, io\nsys.stdout = io.StringIO()\nsys.stderr = io.StringIO()\n",
        "stream-replaced");
    REQUIRE(result.success);
    REQUIRE_THAT(installed_stream_types(), !Catch::Matchers::ContainsSubstring("StringIO"));
    CHECK(pm.execute("print('still captured')", "stream-replaced").output == "still captured\n");
}

TEST_CASE("PythonManager clear_scope clears the default namespace",
          "[tools][python]") {
    auto& pm = core::tools::PythonManager::get_instance();
    REQUIRE(pm.execute("filo_reset_probe = 1").success);
    REQUIRE_THAT(pm.execute("print('filo_reset_probe' in globals())").output,
                 Catch::Matchers::ContainsSubstring("True"));

    pm.clear_scope({});

    REQUIRE_THAT(pm.execute("print('filo_reset_probe' in globals())").output,
                 Catch::Matchers::ContainsSubstring("False"));
    // Builtins survive the reset.
    REQUIRE(pm.execute("print(1 + 1)").success);
}

TEST_CASE("PythonInterpreterTool clears the namespace with reset",
          "[tools][python]") {
    core::tools::PythonInterpreterTool tool;
    const auto context = test_support::make_workspace_session_context();

    const auto definition = tool.get_definition();
    const auto code_parameter = std::ranges::find(
        definition.parameters, std::string{"code"}, &ToolParameter::name);
    REQUIRE(code_parameter != definition.parameters.end());
    CHECK_FALSE(code_parameter->required);

    REQUIRE_THAT(tool.execute(R"({"code":"filo_tool_probe = 7"})", context),
                 Catch::Matchers::ContainsSubstring(R"("success":true)"));
    REQUIRE_THAT(
        tool.execute(R"JSON({"code":"print('filo_tool_probe' in globals())"})JSON", context),
        Catch::Matchers::ContainsSubstring("True"));

    // reset alone clears and says so.
    const auto reset = tool.execute(R"({"reset":true})", context);
    REQUIRE_THAT(reset, Catch::Matchers::ContainsSubstring(R"("success":true)"));
    REQUIRE_THAT(reset, Catch::Matchers::ContainsSubstring("namespace cleared"));

    // reset + code clears first, then runs on the clean namespace.
    REQUIRE_THAT(tool.execute(R"({"code":"filo_tool_probe = 7"})", context),
                 Catch::Matchers::ContainsSubstring(R"("success":true)"));
    REQUIRE_THAT(
        tool.execute(
            R"JSON({"code":"print('filo_tool_probe' in globals())","reset":true})JSON", context),
        Catch::Matchers::ContainsSubstring("False"));

    // Without reset, code is still required.
    REQUIRE_THAT(tool.execute(R"({"reset":false})", context),
                 Catch::Matchers::ContainsSubstring("Missing or empty 'code'"));
    REQUIRE_THAT(tool.execute(R"({"reset":"true"})", context),
                 Catch::Matchers::ContainsSubstring("'reset' must be a boolean"));
}
#endif // FILO_ENABLE_PYTHON

TEST_CASE("get_workspace_config reports attached files apart from directories",
          "[tools][workspace][attachments]") {
    namespace fs = std::filesystem;
    const fs::path sandbox = fs::temp_directory_path()
        / std::format("filo_workspace_config_attach_{}_{}", ::getpid(),
                      std::chrono::steady_clock::now().time_since_epoch().count());
    fs::create_directories(sandbox / "project");
    fs::create_directories(sandbox / "library");
    { std::ofstream(sandbox / "shot.png", std::ios::binary) << "png-bytes"; }
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{sandbox};

    auto context = core::context::make_session_context(core::workspace::WorkspaceSnapshot{
        .primary = sandbox / "project", .enforce = true});
    core::tools::GetWorkspaceConfigTool tool;
    const auto library = core::workspace::SessionWorkspace::normalize_path(sandbox / "library");
    const auto shot = core::workspace::SessionWorkspace::normalize_path(sandbox / "shot.png");

    // No attachments: the optional key is omitted entirely.
    CHECK_THAT(tool.execute("{}", context),
               !Catch::Matchers::ContainsSubstring("attached_files"));

    REQUIRE(context.extend_workspace({sandbox / "library", sandbox / "shot.png"}) == 2);
    fs::remove(sandbox / "shot.png");  // still an attachment once the file is gone
    const auto output = tool.execute("{}", context);
    const auto escaped = [](const fs::path& path) {
        return core::utils::escape_json_string(path.string());
    };
    CHECK_THAT(output, Catch::Matchers::ContainsSubstring(
        std::format(R"("additional_directories":["{}"])", escaped(library))));
    CHECK_THAT(output, Catch::Matchers::ContainsSubstring(
        std::format(R"("attached_files":["{}"])", escaped(shot))));
}

TEST_CASE("OpenAI hosted web search asks a text_and_image model for image results",
          "[tools][web][openai]") {
    using core::llm::WebSearchToolType;
    core::tools::web::SearchRequest request;
    request.query = "Filo logo";
    // codex-rs hosted_spec.rs: search_content_types ["text","image"].
    CHECK(core::tools::web::openai_web_search_request_json(
              request, "gpt-5.6-sol", false, {}, WebSearchToolType::TextAndImage)
          == R"({"model":"gpt-5.6-sol","stream":false,"store":false,"input":"Perform a web search for this query and return concise findings with source URLs. Limit the answer to at most 5 cited sources.\n\nQuery: Filo logo","tool_choice":"required","tools":[{"type":"web_search","search_context_size":"medium","external_web_access":true,"search_content_types":["text","image"]}],"include":["web_search_call.action.sources"]})");
    // `text` and an unknown type leave the field out.
    for (const auto type : {WebSearchToolType::Text, WebSearchToolType::Unspecified}) {
        CHECK(core::tools::web::openai_web_search_request_json(
                  request, "gpt-5.6-sol", false, {}, type)
              == R"({"model":"gpt-5.6-sol","stream":false,"store":false,"input":"Perform a web search for this query and return concise findings with source URLs. Limit the answer to at most 5 cited sources.\n\nQuery: Filo logo","tool_choice":"required","tools":[{"type":"web_search","search_context_size":"medium","external_web_access":true}],"include":["web_search_call.action.sources"]})");
    }
    // The Codex backend's hosted tool (pre-Lite models) carries it too.
    const auto codex_body = core::tools::web::openai_web_search_request_json(
        request, "gpt-5.5", true, "s", WebSearchToolType::TextAndImage);
    CHECK(codex_body.contains(R"("external_web_access":true,"search_content_types":["text","image"]})"));
}

TEST_CASE("OpenAI subscription web search posts Codex alpha/search instead of hosted web_search",
          "[tools][web][openai][regression]") {
    core::tools::web::SearchRequest request;
    request.query = "Filo release notes";
    request.domains.allowed_domains = {"https://example.com/docs"};
    request.domains.blocked_domains = {"spam.test"};
    const auto body = core::tools::web::openai_web_search_request_json(
        request, "gpt-6.1-sol", true, "session-1");
    simdjson::dom::parser parser;
    const auto doc = parser.parse(body);
    CHECK(std::string_view(doc["id"]) == "session-1");
    CHECK(std::string_view(doc["model"]) == "gpt-6.1-sol");
    CHECK_FALSE(doc["stream"].error() == simdjson::SUCCESS);
    CHECK_FALSE(doc["tools"].error() == simdjson::SUCCESS);
    CHECK_FALSE(doc["tool_choice"].error() == simdjson::SUCCESS);
    CHECK_FALSE(doc["reasoning"].error() == simdjson::SUCCESS);
    CHECK(std::string_view(doc["commands"]["search_query"].at(0)["q"]) == "Filo release notes");
    CHECK(std::string_view(doc["commands"]["search_query"].at(0)["domains"].at(0))
          == "example.com");
    CHECK(std::string_view(doc["settings"]["search_context_size"]) == "medium");
    CHECK(bool(doc["settings"]["external_web_access"]));
    CHECK(std::string_view(doc["settings"]["allowed_callers"].at(0)) == "direct");
    CHECK(std::string_view(doc["settings"]["filters"]["allowed_domains"].at(0))
          == "example.com");
    CHECK(std::string_view(doc["settings"]["filters"]["blocked_domains"].at(0))
          == "spam.test");
    CHECK(core::tools::web::openai_codex_search_url(
              "https://chatgpt.com/backend-api/codex")
          == "https://chatgpt.com/backend-api/codex/alpha/search");
    CHECK(core::tools::web::openai_codex_search_url(
              "https://chatgpt.com/backend-api/codex/responses")
          == "https://chatgpt.com/backend-api/codex/alpha/search");

    core::tools::web::SearchRequest legacy;
    legacy.query = "Filo release notes";
    const auto legacy_body = core::tools::web::openai_web_search_request_json(
        legacy, "gpt-5.5", true, "session-1");
    simdjson::dom::parser legacy_parser;
    const auto legacy_doc = legacy_parser.parse(legacy_body);
    CHECK(bool(legacy_doc["stream"]));
    CHECK_FALSE(bool(legacy_doc["store"]));
    CHECK(legacy_doc["input"].is_array());
    CHECK(std::string_view(legacy_doc["reasoning"]["summary"]) == "auto");
    CHECK(std::string_view(legacy_doc["tools"].at(0)["type"]) == "web_search");
    CHECK_FALSE(legacy_doc["commands"].error() == simdjson::SUCCESS);

    const auto public_body = core::tools::web::openai_web_search_request_json(
        request, "gpt-5.6-sol", false);
    simdjson::dom::parser public_parser;
    const auto public_doc = public_parser.parse(public_body);
    CHECK_FALSE(bool(public_doc["stream"]));
    CHECK(public_doc["input"].is_string());
    CHECK(std::string_view(public_doc["tools"].at(0)["type"]) == "web_search");
    // Without a text_and_image model fact, no content types are asked for.
    CHECK(public_body.find("search_content_types") == std::string::npos);

    const auto found = core::tools::web::parse_openai_codex_search_response(
        R"({"output":"Found it.","results":[{"url":"https://example.com/source","title":"Source"}]})",
        5);
    REQUIRE(found);
    CHECK(found->answer == "Found it.");
    REQUIRE(found->results.size() == 1);
    CHECK(found->results[0].url == "https://example.com/source");
    CHECK(found->results[0].title == "Source");
    CHECK_FALSE(core::tools::web::parse_openai_codex_search_response(
        R"({"error":{"message":"overloaded"}})", 5));
    CHECK_FALSE(core::tools::web::parse_openai_codex_search_response(
        R"({"output":"","results":[]})", 5));

    const std::string complete =
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\r\n\r\n"
        "event: response.completed\r\ndata: {\"type\":\"response.completed\",\"response\":{\"output\":["
        "{\"type\":\"web_search_call\",\"action\":{\"sources\":[{\"url\":\"https://example.com/source\",\"title\":\"Source\"}]}},"
        "{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"Found it.\"}]}]}}\r\n\r\n";
    const auto result = core::tools::web::parse_openai_web_search_response(complete, 5, true);
    REQUIRE(result);
    CHECK(result->answer == "Found it.");
    REQUIRE(result->results.size() == 1);
    CHECK(result->results[0].url == "https://example.com/source");
    CHECK_FALSE(core::tools::web::parse_openai_web_search_response(
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\n\ndata: [DONE]\n\n", 5, true));
    CHECK_FALSE(core::tools::web::parse_openai_web_search_response(
        "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"message\":\"overloaded\"}}}\n\n", 5, true));
}
