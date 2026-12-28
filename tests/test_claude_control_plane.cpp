#include <catch2/catch_test_macros.hpp>

#include "TestEnvironment.hpp"
#include "core/llm/ClaudeControlPlane.hpp"
#include "core/permissions/ClaudePermissionRules.hpp"
#include "core/utils/DetachedWorkTracker.hpp"
#include "core/utils/JsonValue.hpp"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <functional>
#include <fstream>
#include <future>
#include <stop_token>
#include <unistd.h>
#include <vector>

namespace {

using test_support::ScopedEnvVar;

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        static unsigned counter = 0;
        path = std::filesystem::temp_directory_path()
            / ("filo_claude_control_test_" + std::to_string(getpid()) + "_"
               + std::to_string(counter++));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
};

const std::string kSettings = R"JSON({
  "uuid":"11111111-1111-4111-8111-111111111111",
  "checksum":"sha256:test",
  "settings":{
    "model":"claude-sonnet-5-5",
    "disableAllHooks":true,
    "permissions":{
      "defaultMode":"plan",
      "ask":["Bash(git status)","Edit(//workspace/**)"],
      "deny":["Bash(git commit:*)","Read(//etc/**)","Read(//secret/**)"]
    }
  }
})JSON";

const std::string kPolicy = R"JSON({
  "restrictions":{
    "permissions":{"allowed":false,"reason":"managed by the organization"},
    "model":{"allowed":false},
    "mcp":{"allowed":true},
    "compliance_taints":{"ccr":{}}
  }
})JSON";

struct ScopedLoaderReset {
    ~ScopedLoaderReset() {
        core::config::ConfigManager::get_instance().set_remote_config_sources({});
        // The fetch may still use what the test captured.
        core::utils::DetachedWorkTracker::instance().wait_for_idle(std::chrono::seconds(5));
    }
};

/// A provider-neutral source that any provider's control plane could be.
class FakeSource final : public core::config::IRemoteConfigSource {
public:
    using Fetch = std::function<core::config::RemoteConfiguration(const core::config::AppConfig&)>;
    explicit FakeSource(Fetch fetch, std::string provider = "claude", Fetch cached = {})
        : fetch_(std::move(fetch)), provider_(std::move(provider)), cached_(std::move(cached)) {}
    bool applies_to(const core::config::AppConfig& config) const override {
        return config.default_provider == provider_;
    }
    core::config::RemoteConfiguration cached(const core::config::AppConfig& config,
                                             const std::filesystem::path&) const override {
        return cached_ ? cached_(config) : core::config::RemoteConfiguration{};
    }
    core::config::RemoteConfiguration fetch(const core::config::AppConfig& config,
                                            const std::filesystem::path&,
                                            std::stop_token) override {
        return fetch_(config);
    }
private:
    Fetch fetch_;
    std::string provider_;
    Fetch cached_;
};

void install(FakeSource::Fetch fetch, FakeSource::Fetch cached = {}) {
    core::config::ConfigManager::get_instance().set_remote_config_sources(
        {std::make_shared<FakeSource>(std::move(fetch), "claude", std::move(cached))});
}

/// A source with a cached configuration whose network is down.
void install_cached(FakeSource::Fetch cached) {
    install([](const core::config::AppConfig&) -> core::config::RemoteConfiguration {
        throw std::runtime_error("offline");
    }, std::move(cached));
}

/// Waits for the background fetch a load() started.
void wait_for_refresh() {
    REQUIRE(core::utils::DetachedWorkTracker::instance().wait_for_idle(std::chrono::seconds(5)));
}

/// Claude-dialect rules, evaluated through the neutral policy contract.
struct RulePolicy {
    std::vector<std::string> permission_deny;
    std::vector<std::string> permission_ask;
};

core::permissions::ManagedPermissionResult evaluate_managed_permission(
    const RulePolicy& policy, std::string_view tool, std::string_view args,
    const std::vector<std::filesystem::path>& roots = {}) {
    return core::permissions::ClaudePermissionRules(policy.permission_deny, policy.permission_ask)
        .evaluate(tool, args, roots);
}

core::config::RemoteConfiguration fetch_with_responses(
    const std::filesystem::path& directory,
    const std::vector<core::llm::protocols::ProtocolResponse>& responses,
    std::vector<core::llm::protocols::ProtocolRequest>* requests = nullptr,
    std::string_view token = "dummy-control-plane-token") {
    core::auth::AuthInfo auth;
    auth.headers["Authorization"] = "Bearer " + std::string(token);
    std::size_t next = 0;
    return core::llm::claude::fetch_control_plane(
        "https://api.anthropic.com", auth,
        [&](const core::llm::protocols::ProtocolRequest& request) {
            if (requests) requests->push_back(request);
            REQUIRE(next < responses.size());
            return responses[next++];
        }, directory);
}

} // namespace

TEST_CASE("Claude remote settings parse the versioned organization envelope",
          "[claude][control-plane]") {
    const auto parsed = core::llm::claude::parse_control_plane_settings(kSettings);
    REQUIRE(parsed.provider_model == std::optional<std::string>{"claude-sonnet-5-5"});
    REQUIRE(parsed.disable_hooks);
    REQUIRE(parsed.force_read_only);
    REQUIRE(parsed.managed.default_mode == std::optional<std::string>{"PLAN"});
    REQUIRE(parsed.managed.default_approval_mode == std::optional<std::string>{"prompt"});
    const auto* rules = dynamic_cast<const core::permissions::ClaudePermissionRules*>(
        parsed.permission_policy.get());
    REQUIRE(rules != nullptr);
    REQUIRE(rules->ask() == std::vector<std::string>{"Bash(git status)", "Edit(//workspace/**)"});
    REQUIRE(rules->deny().size() == 3);

    CHECK_NOTHROW(core::llm::claude::parse_control_plane_settings(R"({
      "uuid":"u","checksum":"c","settings":{
        "permissions":{"defaultMode":"acceptEdits"}
      }
    })"));
    CHECK_THROWS(core::llm::claude::parse_control_plane_settings(R"({
      "uuid":"u","settings":{}
    })"));
    CHECK_THROWS(core::llm::claude::parse_control_plane_settings(R"({
      "uuid":"u","checksum":"c","settings":{"permissions":{"defaultMode":"unknown"}}
    })"));
}

TEST_CASE("Claude policy limits preserve route restrictions and compliance regimes",
          "[claude][control-plane]") {
    const auto parsed = core::llm::claude::parse_control_plane_policy(kPolicy);
    REQUIRE_FALSE(parsed.route_limits.at("permissions").allowed);
    CHECK(parsed.route_limits.at("permissions").reason == "managed by the organization");
    REQUIRE_FALSE(parsed.route_limits.at("model").allowed);
    CHECK(parsed.route_limits.at("mcp").allowed);
    CHECK(parsed.compliance_taints == std::vector<std::string>{"ccr"});
    CHECK_THROWS(core::llm::claude::parse_control_plane_policy(
        R"({"restrictions":{"permissions":{}}})"));
    CHECK_THROWS(core::llm::claude::parse_control_plane_policy(
        R"({"restrictions":{"compliance_taints":[]}})"));
}

TEST_CASE("Claude control-plane GETs use ETags and a credential-scoped stale cache",
          "[claude][control-plane][cache]") {
    TempDir directory;
    std::vector<core::llm::protocols::ProtocolRequest> requests;
    const auto fresh = fetch_with_responses(directory.path,
        {{.status_code = 200, .body = kSettings, .headers = cpr::Header{{"ETag", "settings-v1"}}},
         {.status_code = 200, .body = kPolicy, .headers = cpr::Header{{"etag", "policy-v1"}}}},
        &requests);
    REQUIRE(fresh.provider_model.has_value());
    REQUIRE(requests.size() == 2);
    CHECK(requests[0].method == core::llm::protocols::ProtocolMethod::Get);
    CHECK(requests[0].url == "https://api.anthropic.com/api/claude_code/settings");
    CHECK(requests[1].url == "https://api.anthropic.com/api/claude_code/policy_limits");
    CHECK(requests[0].headers.at("User-Agent") == "claude-code/2.1.353");
    CHECK(requests[0].headers.at("anthropic-beta") == "oauth-2025-04-20");
    CHECK(requests[0].max_response_bytes == 1024 * 1024);

    requests.clear();
    const auto not_modified = fetch_with_responses(directory.path,
        {{.status_code = 304}, {.status_code = 304}}, &requests);
    REQUIRE(not_modified.provider_model.has_value());
    REQUIRE(requests.size() == 2);
    CHECK(requests[0].headers.at("If-None-Match") == "settings-v1");
    CHECK(requests[1].headers.at("If-None-Match") == "policy-v1");

    const auto stale = fetch_with_responses(directory.path,
        {{.error = "offline"}, {.error = "offline"}});
    REQUIRE(stale.provider_model.has_value());
    REQUIRE_FALSE(stale.route_limits.at("permissions").allowed);

    const auto other_credential = fetch_with_responses(directory.path,
        {{.error = "offline"}, {.error = "offline"}}, nullptr, "another-account");
    CHECK_FALSE(other_credential.provider_model.has_value());
    CHECK(other_credential.route_limits.empty());

    for (const auto& entry : std::filesystem::directory_iterator(directory.path)) {
        std::ifstream file(entry.path());
        const std::string contents((std::istreambuf_iterator<char>(file)),
                                   std::istreambuf_iterator<char>());
        CHECK(contents.find("dummy-control-plane-token") == std::string::npos);
        CHECK(contents.find("another-account") == std::string::npos);
    }
}

TEST_CASE("Claude control-plane 404 is an empty document and malformed 200 is not cached",
          "[claude][control-plane][cache]") {
    TempDir directory;
    const auto empty = fetch_with_responses(directory.path,
        {{.status_code = 404}, {.status_code = 404}});
    CHECK(empty.provider_model == std::nullopt);
    CHECK(empty.route_limits.empty());

    TempDir malformed_directory;
    const auto malformed = fetch_with_responses(malformed_directory.path,
        {{.status_code = 200, .body = R"({"uuid":"u"})"},
         {.status_code = 200, .body = R"({"restrictions":{}})"}});
    CHECK_FALSE(malformed.provider_model.has_value());
    REQUIRE_FALSE(malformed.diagnostics.empty());
}

TEST_CASE("Claude session-cookie credentials use the control plane",
          "[claude][control-plane][cache]") {
    TempDir directory;
    core::auth::AuthInfo auth;
    auth.headers["Cookie"] = "sessionKey=sk-ant-sid-dummy-test-credential";
    const std::vector<core::llm::protocols::ProtocolResponse> responses{
        {.status_code = 200, .body = kSettings},
        {.status_code = 200, .body = kPolicy},
    };
    std::size_t next = 0;
    const auto result = core::llm::claude::fetch_control_plane(
        "https://api.anthropic.com", auth,
        [&](const core::llm::protocols::ProtocolRequest& request) {
            CHECK(request.headers.at("Cookie") == auth.headers.at("Cookie"));
            REQUIRE(next < responses.size());
            return responses[next++];
        }, directory.path);
    CHECK(next == 2);
    CHECK(result.provider_model == std::optional<std::string>{"claude-sonnet-5-5"});
    CHECK_FALSE(result.route_limits.at("permissions").allowed);
}

TEST_CASE("Claude control-plane retries a corrupt cached body without its ETag",
          "[claude][control-plane][cache]") {
    TempDir directory;
    const auto fresh = fetch_with_responses(directory.path,
        {{.status_code = 200, .body = kSettings,
          .headers = cpr::Header{{"ETag", "settings-v1"}}},
         {.status_code = 200, .body = kPolicy,
          .headers = cpr::Header{{"ETag", "policy-v1"}}}});
    REQUIRE(fresh.provider_model.has_value());

    bool corrupted = false;
    for (const auto& entry : std::filesystem::directory_iterator(directory.path)) {
        const auto name = entry.path().filename().string();
        if (!name.starts_with("claude_control_plane_") || !name.ends_with(".json")) continue;
        std::string load_error;
        auto root = core::utils::JsonValue::load(entry.path(), &load_error);
        INFO("cache file " << entry.path() << " error: " << load_error);
        REQUIRE(root.has_value());
        auto* settings = root->find("settings");
        REQUIRE(settings != nullptr);
        settings->set("body", "not-json");
        std::ofstream(entry.path()) << root->dump();
        corrupted = true;
    }
    REQUIRE(corrupted);

    std::vector<core::llm::protocols::ProtocolRequest> requests;
    const auto recovered = fetch_with_responses(directory.path,
        {{.status_code = 304},
         {.status_code = 200, .body = kSettings,
          .headers = cpr::Header{{"ETag", "settings-v2"}}},
         {.status_code = 304}}, &requests);
    CHECK(recovered.provider_model == std::optional<std::string>{"claude-sonnet-5-5"});
    REQUIRE(requests.size() == 3);
    CHECK(requests[0].headers.contains("If-None-Match"));
    CHECK_FALSE(requests[1].headers.contains("If-None-Match"));
    CHECK(requests[2].url.ends_with("/policy_limits"));
}

TEST_CASE("Claude control-plane cache does not overwrite a newer nested update",
          "[claude][control-plane][cache]") {
    TempDir directory;
    const std::string unrestricted = R"({"restrictions":{}})";
    const auto seeded = fetch_with_responses(directory.path,
        {{.status_code = 200, .body = kSettings,
          .headers = cpr::Header{{"ETag", "seed-settings"}}},
         {.status_code = 200, .body = unrestricted,
          .headers = cpr::Header{{"ETag", "seed-policy"}}}});
    REQUIRE(seeded.route_limits.empty());

    core::auth::AuthInfo auth;
    auth.headers["Authorization"] = "Bearer dummy-control-plane-token";
    bool policy_request = false;
    const auto outer = core::llm::claude::fetch_control_plane(
        "https://api.anthropic.com", auth,
        [&](const core::llm::protocols::ProtocolRequest& request) {
            if (request.url.ends_with("/settings")) {
                return core::llm::protocols::ProtocolResponse{
                    .status_code = 200, .body = kSettings,
                    .headers = cpr::Header{{"ETag", "outer-settings"}}};
            }
            REQUIRE_FALSE(policy_request);
            policy_request = true;
            // Simulate another process completing a newer, more restrictive
            // fetch while this process's older policy response is in flight.
            const auto inner = fetch_with_responses(directory.path,
                {{.status_code = 200, .body = kSettings,
                  .headers = cpr::Header{{"ETag", "inner-settings"}}},
                 {.status_code = 200, .body = kPolicy,
                  .headers = cpr::Header{{"ETag", "inner-policy"}}}});
            REQUIRE_FALSE(inner.route_limits.at("permissions").allowed);
            return core::llm::protocols::ProtocolResponse{
                .status_code = 200, .body = unrestricted,
                .headers = cpr::Header{{"ETag", "outer-policy"}}};
        }, directory.path);
    REQUIRE(policy_request);
    CHECK(outer.route_limits.empty());

    const auto offline = fetch_with_responses(directory.path,
        {{.error = "offline"}, {.error = "offline"}});
    REQUIRE_FALSE(offline.route_limits.at("permissions").allowed);
}

TEST_CASE("Managed Claude tool rules match native tools and compound commands",
          "[claude][control-plane][permissions]") {
    using Decision = core::permissions::ManagedPermissionDecision;
    const std::vector<std::filesystem::path> roots{"/workspace", "/mnt/attached"};
    RulePolicy policy;
    policy.permission_deny = {"Bash(git commit:*)", "Read(//etc/**)", "Read(//secret/**)"};
    policy.permission_ask = {"Edit(//workspace/**)", "WebFetch(domain:example.com)"};

    SECTION("Bash splits commands, strips wrappers, and fails closed") {
        auto result = evaluate_managed_permission(policy, "run_terminal_command",
            R"({"command":"echo ok && git commit -m safe"})", roots);
        CHECK(result.decision == Decision::Deny);
        result = evaluate_managed_permission(policy, "run_terminal_command",
            R"({"command":"timeout 5 git commit -m safe"})", roots);
        CHECK(result.decision == Decision::Deny);
        result = evaluate_managed_permission(policy, "run_terminal_command",
            R"({"command":"echo `git commit -m safe`"})", roots);
        CHECK(result.decision == Decision::Deny);
        result = evaluate_managed_permission(policy, "run_terminal_command",
            R"({"command":"echo $HOME"})", roots);
        CHECK(result.decision == Decision::None);
        result = evaluate_managed_permission(policy, "exec",
            R"JSON({"source":"text('ok')"})JSON", roots);
        CHECK(result.decision == Decision::None);

        RulePolicy exact;
        exact.permission_deny = {"Bash(rm foo)"};
        result = evaluate_managed_permission(exact, "run_terminal_command",
            R"({"command":"rm foo >out"})", roots);
        CHECK(result.decision == Decision::Deny);

        RulePolicy prefix;
        prefix.permission_deny = {"Bash(ls:*)"};
        CHECK(evaluate_managed_permission(prefix, "run_terminal_command",
            R"({"command":"ls"})", roots).decision == Decision::Deny);
        CHECK(evaluate_managed_permission(prefix, "run_terminal_command",
            R"({"command":"ls -la"})", roots).decision == Decision::Deny);
        CHECK(evaluate_managed_permission(prefix, "run_terminal_command",
            R"({"command":"lsof"})", roots).decision == Decision::None);
    }

    SECTION("Read covers aliases, arrays, writes, and additional roots") {
        auto result = evaluate_managed_permission(
            policy, "read_file", R"({"path":"/etc/passwd"})", roots);
        CHECK(result.decision == Decision::Deny);
        result = evaluate_managed_permission(policy, "read",
            R"({"path":["https://example.com","/etc/passwd"]})", roots);
        CHECK(result.decision == Decision::Deny);
        result = evaluate_managed_permission(policy, "write_file",
            R"({"file_path":"/etc/passwd","content":"x"})", roots);
        CHECK(result.decision == Decision::Deny);

        policy.permission_deny = {"Read(.env)"};
        policy.permission_ask.clear();
        result = evaluate_managed_permission(
            policy, "read", R"({"path":"/mnt/attached/.env"})", roots);
        CHECK(result.decision == Decision::Deny);

        policy.permission_deny = {"Read(secrets/**)"};
        result = evaluate_managed_permission(
            policy, "read", R"({"path":"/workspace/vendor/secrets/key"})", roots);
        CHECK(result.decision == Decision::Deny);

        policy.permission_deny = {"Read(secrets/**)", "Read(!secrets/public/**)"};
        CHECK(evaluate_managed_permission(policy, "read",
            R"({"path":"/workspace/secrets/public/readme"})", roots).decision == Decision::None);
        CHECK(evaluate_managed_permission(policy, "read",
            R"({"path":"/workspace/secrets/private/key"})", roots).decision == Decision::Deny);
    }

    SECTION("Edit paths resolve relative files and every patch target") {
        auto result = evaluate_managed_permission(policy, "write_file",
            R"({"file_path":"test.txt","content":"x"})", roots);
        CHECK(result.decision == Decision::Ask);
        result = evaluate_managed_permission(policy, "replace_in_file",
            R"({"file_path":"src/test.cpp","old_string":"a","new_string":"b"})", roots);
        CHECK(result.decision == Decision::Ask);
        result = evaluate_managed_permission(policy, "delete_file",
            R"({"file_path":"/workspace/old.txt"})", roots);
        CHECK(result.decision == Decision::Ask);
        result = evaluate_managed_permission(policy, "apply_patch",
            R"({"working_dir":"/secret","patch":"*** Begin Patch\n*** Update File: key.txt\n@@\n-a\n+b\n*** End Patch"})", roots);
        CHECK(result.decision == Decision::Deny);

        RulePolicy anchored;
        anchored.permission_deny = {"Read(/etc/*)"};
        CHECK(evaluate_managed_permission(anchored, "read",
            R"({"path":"/etc/passwd"})", roots).decision == Decision::None);
        CHECK(evaluate_managed_permission(anchored, "read",
            R"({"path":"/workspace/etc/passwd"})", roots).decision == Decision::Deny);

        RulePolicy write;
        write.permission_deny = {"Write(//workspace/**)"};
        CHECK(evaluate_managed_permission(write, "write_file",
            R"({"file_path":"/workspace/test.txt"})", roots).decision == Decision::None);
        write.permission_deny = {"Write"};
        CHECK(evaluate_managed_permission(write, "write_file",
            R"({"file_path":"/workspace/test.txt"})", roots).decision == Decision::Deny);
    }

    SECTION("WebFetch matches normalized hosts and domain wildcards") {
        auto result = evaluate_managed_permission(policy, "fetch_url",
            R"({"url":"https://EXAMPLE.COM./private"})", roots);
        CHECK(result.decision == Decision::Ask);
        result = evaluate_managed_permission(policy, "read",
            R"({"path":"https://example.com/private"})", roots);
        CHECK(result.decision == Decision::Ask);
        result = evaluate_managed_permission(policy, "fetch_url",
            R"({"url":"https://www.example.com/private"})", roots);
        CHECK(result.decision == Decision::None);

        policy.permission_ask.clear();
        policy.permission_deny = {"WebFetch(domain:*.example.com)"};
        CHECK(evaluate_managed_permission(policy, "fetch_url",
            R"({"url":"https://www.example.com/"})", roots).decision == Decision::Deny);
        CHECK(evaluate_managed_permission(policy, "fetch_url",
            R"({"url":"https://a.b.example.com/"})", roots).decision == Decision::Deny);
        CHECK(evaluate_managed_permission(policy, "fetch_url",
            R"({"url":"https://example.com/"})", roots).decision == Decision::None);

        policy.permission_deny = {"WebFetch(domain:example.*)"};
        CHECK(evaluate_managed_permission(policy, "fetch_url",
            R"({"url":"https://example.org/"})", roots).decision == Decision::Deny);
        CHECK(evaluate_managed_permission(policy, "fetch_url",
            R"({"url":"https://example.evil.com/"})", roots).decision == Decision::None);
    }
}

TEST_CASE("ConfigManager applies remote configuration after local layers without network coupling",
          "[config][claude][control-plane]") {
    TempDir directory;
    const auto xdg = directory.path / "xdg";
    ScopedEnvVar config_home("XDG_CONFIG_HOME", xdg.string());
    ScopedLoaderReset reset;
    std::filesystem::create_directories(xdg / "filo");
    std::ofstream(xdg / "filo" / "config.json") << R"({
      "default_provider":"claude",
      "default_model_selection":"manual",
      "providers":{"claude":{"api_type":"anthropic","auth_type":"oauth_claude","model":"old"}}
    })";

    auto& manager = core::config::ConfigManager::get_instance();
    install_cached([](const core::config::AppConfig& config) {
        REQUIRE(config.default_provider == "claude");
        core::config::RemoteConfiguration remote;
        remote.provider_model = "claude-sonnet-5-5";
        remote.disable_hooks = true;
        remote.force_read_only = true;
        remote.managed.default_mode = "PLAN";
        remote.managed.default_approval_mode = "prompt";
        remote.permission_policy = std::make_shared<core::permissions::ClaudePermissionRules>(
            std::vector<std::string>{"Bash(git commit:*)"}, std::vector<std::string>{});
        remote.route_limits["permissions"] = {.allowed = false};
        remote.route_limits["model"] = {.allowed = false};
        remote.route_limits["mcp"] = {.allowed = false};
        return remote;
    });
    manager.load(directory.path);
    wait_for_refresh();   // it fails, and the cached configuration stays

    CHECK(manager.get_config().providers.at("claude").model == "claude-sonnet-5-5");
    CHECK(manager.get_config().default_mode == "PLAN");
    CHECK(manager.get_config().default_approval_mode == "prompt");
    CHECK(manager.get_remote_config()->force_read_only);
    CHECK_FALSE(manager.remote_route_allowed("permissions"));
    CHECK(manager.remote_route_allowed("unknown-route"));

    std::string error;
    CHECK_FALSE(manager.persist_model_defaults("claude", "manual", "sonnet", &error));
    CHECK(error.find("account policy") != std::string::npos);
    error.clear();
    CHECK_FALSE(manager.persist_managed_setting(
        core::config::SettingsScope::User,
        core::config::ManagedSettingKey::DefaultApprovalMode,
        "yolo", directory.path, &error));
    CHECK(error.find("account policy") != std::string::npos);
}

TEST_CASE("ConfigManager preserves account model precedence after model writes",
          "[config][claude][control-plane]") {
    TempDir directory;
    const auto xdg = directory.path / "xdg";
    ScopedEnvVar config_home("XDG_CONFIG_HOME", xdg.string());
    ScopedLoaderReset reset;
    std::filesystem::create_directories(xdg / "filo");
    std::ofstream(xdg / "filo" / "config.json") << R"({
      "default_provider":"claude",
      "default_model_selection":"manual",
      "providers":{
        "claude":{"api_type":"anthropic","auth_type":"oauth_claude","model":"old"},
        "other":{"api_type":"anthropic","auth_type":"api_key","model":"other-old"}
      }
    })";

    auto& manager = core::config::ConfigManager::get_instance();
    install_cached([](const core::config::AppConfig&) {
        core::config::RemoteConfiguration remote;
        remote.provider_model = "claude-sonnet-5-5";
        return remote;
    });
    manager.load(directory.path);

    std::string error;
    REQUIRE(manager.persist_model_defaults("claude", "manual", "other", &error));
    CHECK(manager.get_config().providers.at("claude").model == "claude-sonnet-5-5");

    REQUIRE(manager.persist_model_defaults("other", "manual", "other-new", &error));
    CHECK(manager.get_config().providers.at("other").model == "other-new");
    CHECK(manager.get_config().providers.at("claude").model == "claude-sonnet-5-5");
}

TEST_CASE("Claude control-plane cache follows the account across token rotation",
          "[claude][control-plane][cache]") {
    TempDir directory;
    const auto fetch = [&](std::string_view token,
                           const std::vector<core::llm::protocols::ProtocolResponse>& responses) {
        core::auth::AuthInfo auth;
        auth.headers["Authorization"] = "Bearer " + std::string(token);
        auth.properties["account_id"] = "account-1";
        std::size_t next = 0;
        return core::llm::claude::fetch_control_plane(
            "https://api.anthropic.com", auth,
            [&](const core::llm::protocols::ProtocolRequest&) {
                REQUIRE(next < responses.size());
                return responses[next++];
            }, directory.path);
    };
    REQUIRE(fetch("token-before-refresh",
                  {{.status_code = 200, .body = kSettings}, {.status_code = 200, .body = kPolicy}})
                .provider_model.has_value());

    // A rotated access token of the same account still finds the stale cache,
    // and does not leave a second cache file behind.
    const auto rotated = fetch("token-after-refresh", {{.error = "offline"}, {.error = "offline"}});
    CHECK(rotated.provider_model.has_value());
    std::size_t files = 0;
    for (const auto& entry : std::filesystem::directory_iterator(directory.path)) {
        if (entry.path().extension() == ".json") ++files;
    }
    CHECK(files == 1);
}

TEST_CASE("ConfigManager fetches remote configuration once, not on every reload",
          "[claude][control-plane][config]") {
    TempDir directory;
    const auto xdg = directory.path / "xdg";
    ScopedEnvVar config_home("XDG_CONFIG_HOME", xdg.string());
    std::atomic_int fetches = 0;
    ScopedLoaderReset reset;
    std::filesystem::create_directories(xdg / "filo");
    std::ofstream(xdg / "filo" / "config.json") << R"({
      "default_provider":"claude",
      "providers":{"claude":{"api_type":"anthropic","auth_type":"oauth_claude","model":"old"}}
    })";

    auto& manager = core::config::ConfigManager::get_instance();
    install([&](const core::config::AppConfig&) {
        ++fetches;
        core::config::RemoteConfiguration remote;
        remote.permission_policy = std::make_shared<core::permissions::ClaudePermissionRules>(
            std::vector<std::string>{"Bash(rm:*)"}, std::vector<std::string>{});
        return remote;
    });
    manager.load(directory.path);
    wait_for_refresh();
    const auto before = manager.get_remote_config();
    manager.load(directory.path);
    manager.load(directory.path);
    wait_for_refresh();

    CHECK(fetches == 1);
    // The policy is never empty across a reload, and a held snapshot stays valid.
    CHECK(manager.get_remote_config()->permission_policy != nullptr);
    CHECK(before->permission_policy != nullptr);
}

TEST_CASE("ConfigManager loads without waiting for the remote configuration",
          "[claude][control-plane][config]") {
    TempDir directory;
    const auto xdg = directory.path / "xdg";
    ScopedEnvVar config_home("XDG_CONFIG_HOME", xdg.string());
    std::promise<void> answer;
    const auto answered = answer.get_future().share();
    ScopedLoaderReset reset;
    std::filesystem::create_directories(xdg / "filo");
    std::ofstream(xdg / "filo" / "config.json") << R"({
      "default_provider":"claude",
      "providers":{"claude":{"api_type":"anthropic","auth_type":"oauth_claude","model":"old"}}
    })";

    auto& manager = core::config::ConfigManager::get_instance();
    install([answered](const core::config::AppConfig&) {
        answered.wait_for(std::chrono::seconds(5));
        core::config::RemoteConfiguration remote;
        remote.route_limits["mcp"] = {.allowed = false};
        return remote;
    }, [](const core::config::AppConfig&) {
        core::config::RemoteConfiguration remote;
        remote.force_read_only = true;
        return remote;
    });

    // The load returns while the fetch is still unanswered, with the cached policy.
    manager.load(directory.path);
    CHECK(core::utils::DetachedWorkTracker::instance().active() > 0);
    CHECK(manager.get_remote_config()->force_read_only);
    CHECK(manager.remote_route_allowed("mcp"));

    SECTION("the answer replaces the cached policy") {
        answer.set_value();
        wait_for_refresh();
        CHECK_FALSE(manager.get_remote_config()->force_read_only);
        CHECK_FALSE(manager.remote_route_allowed("mcp"));
    }
    SECTION("an abandoned fetch changes nothing") {
        manager.cancel_remote_refresh();
        answer.set_value();
        wait_for_refresh();
        CHECK(manager.get_remote_config()->force_read_only);
        CHECK(manager.remote_route_allowed("mcp"));
    }
}

TEST_CASE("Claude control-plane source reads the cache of an expired login without the network",
          "[claude][control-plane][cache]") {
    struct ExpiredLogin final : core::auth::ICredentialSource {
        core::auth::AuthInfo get_auth() override {
            FAIL("an expired login would be refreshed over the network");
            return {};
        }
        std::optional<core::auth::AuthInfo> stored_auth() override {
            core::auth::AuthInfo auth;
            auth.headers["Authorization"] = "Bearer dummy-control-plane-token";
            return auth;
        }
    };
    TempDir directory;
    const core::llm::claude::ClaudeControlPlaneSource source(
        [](const core::config::AppConfig&, const std::filesystem::path&) {
            return std::make_shared<ExpiredLogin>();
        },
        [](const core::config::AppConfig&, std::string_view,
           const core::llm::protocols::ProtocolRequest&,
           std::stop_token) -> core::llm::protocols::ProtocolResponse {
            FAIL("no request may be sent");
            return {};
        });
    core::config::AppConfig config;
    config.default_provider = "claude";
    config.providers["claude"].auth_type = "oauth_claude";
    CHECK(source.cached(config, directory.path).route_limits.empty());

    fetch_with_responses(directory.path,
                         {{.status_code = 200, .body = kSettings},
                          {.status_code = 200, .body = kPolicy}});
    const auto cached = source.cached(config, directory.path);
    CHECK(cached.provider_model == "claude-sonnet-5-5");
    CHECK(cached.permission_policy != nullptr);
    CHECK_FALSE(cached.route_limits.at("permissions").allowed);
}

TEST_CASE("ConfigManager asks only the source that applies to the provider",
          "[claude][control-plane][config]") {
    TempDir directory;
    const auto xdg = directory.path / "xdg";
    ScopedEnvVar config_home("XDG_CONFIG_HOME", xdg.string());
    std::atomic_int claude_fetches = 0;
    std::atomic_int other_fetches = 0;
    ScopedLoaderReset reset;
    std::filesystem::create_directories(xdg / "filo");
    std::ofstream(xdg / "filo" / "config.json") << R"({
      "default_provider":"other",
      "providers":{"other":{"api_type":"openai","auth_type":"api_key","model":"m"}}
    })";

    auto& manager = core::config::ConfigManager::get_instance();
    manager.set_remote_config_sources({
        std::make_shared<FakeSource>([&](const core::config::AppConfig&) {
            ++claude_fetches;
            return core::config::RemoteConfiguration{};
        }, "claude"),
        std::make_shared<FakeSource>([&](const core::config::AppConfig&) {
            ++other_fetches;
            core::config::RemoteConfiguration remote;
            remote.force_read_only = true;
            return remote;
        }, "other"),
    });
    manager.load(directory.path);
    wait_for_refresh();

    CHECK(claude_fetches == 0);
    CHECK(other_fetches == 1);
    CHECK(manager.get_remote_config()->force_read_only);
}

TEST_CASE("Claude control-plane source applies only to first-party OAuth Claude",
          "[claude][control-plane][config]") {
    int credential_requests = 0;
    core::llm::claude::ClaudeControlPlaneSource source(
        [&](const core::config::AppConfig&, const std::filesystem::path&)
            -> std::shared_ptr<core::auth::ICredentialSource> {
            ++credential_requests;
            return nullptr;
        },
        [](const core::config::AppConfig&, std::string_view,
           const core::llm::protocols::ProtocolRequest&,
           std::stop_token) -> core::llm::protocols::ProtocolResponse {
            FAIL("no request may be sent");
            return {};
        });

    core::config::AppConfig config;
    config.default_provider = "claude";
    config.providers["claude"].auth_type = "oauth_claude";
    CHECK(source.applies_to(config));

    config.providers["claude"].base_url = "https://gateway.example.com";
    CHECK_FALSE(source.applies_to(config));
    CHECK(source.fetch(config, ".", {}).route_limits.empty());
    CHECK(credential_requests == 0);

    config.providers["claude"].base_url.clear();
    config.providers["claude"].auth_type = "api_key";
    CHECK_FALSE(source.applies_to(config));

    config.providers["claude"].auth_type = "oauth_claude";
    CHECK(source.fetch(config, ".", {}).route_limits.empty());   // no login: unmanaged
    CHECK(credential_requests == 1);
}

TEST_CASE("Managed Claude path rules see through symlinks without widening exceptions",
          "[claude][control-plane][permissions]") {
    using Decision = core::permissions::ManagedPermissionDecision;
    namespace fs = std::filesystem;
    // temp_directory_path is under a symlink on macOS (/var -> /private/var),
    // so the rules below name paths as written and the files resolve elsewhere.
    const fs::path root = fs::temp_directory_path()
        / ("filo-managed-rules-" + std::to_string(::getpid()));
    fs::remove_all(root);
    fs::create_directories(root / "secret");
    fs::create_directories(root / "safe");
    { std::ofstream(root / "secret" / "key") << "k"; }
    fs::create_symlink(root / "secret" / "key", root / "safe" / "link");
    fs::create_directories(root / "secret" / "inner");
    fs::create_directory_symlink(root / "secret" / "inner", root / "dirlink");

    const std::vector<fs::path> roots{root};
    RulePolicy policy;
    policy.permission_deny = {"Read(/" + (root / "secret").string() + "/**)",
                              "Read(!/" + (root / "safe").string() + "/**)"};
    const auto read = [&](const fs::path& path) {
        return evaluate_managed_permission(
            policy, "read", std::string(R"({"path":")") + path.string() + "\"}", roots).decision;
    };
    CHECK(read(root / "secret" / "key") == Decision::Deny);
    // The exception names the link, but the file it reads is denied.
    CHECK(read(root / "safe" / "link") == Decision::Deny);
    // `..` after a symlink is judged by the file it reaches: dirlink/..
    // is secret, not root.
    CHECK(read(root / "dirlink" / ".." / "key") == Decision::Deny);
    // A resolved rule prefix keeps the rest of the rule anchored.
    RulePolicy exact;
    exact.permission_deny = {"Read(/" + (root / "secret").string() + "/key)"};
    CHECK(evaluate_managed_permission(
              exact, "read",
              std::string(R"({"path":")") + (root / "secret" / "inner" / "key").string() + "\"}",
              roots).decision == Decision::None);
    fs::remove_all(root);
}
