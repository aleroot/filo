// The `review` tool path end to end, and the engine behaviour it relies on:
// a unit that times out or fails at the provider costs that unit only,
// coverage is reported instead of implied, and a configured reviewer that
// cannot work hands its units to the conversation's own model.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "TestSessionContext.hpp"
#include "core/agent/Agent.hpp"
#include "core/commands/CommandExecutor.hpp"
#include "core/commands/ReviewExecutor.hpp"
#include "core/config/ConfigManager.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/llm/ProviderManager.hpp"
#include "core/llm/routing/ModelChainHealth.hpp"
#include "core/review/Engine.hpp"
#include "core/review/Fallback.hpp"
#include "core/review/Findings.hpp"
#include "core/review/MergePolicy.hpp"
#include "core/review/Plan.hpp"
#include "core/review/Prompt.hpp"
#include "core/review/Reviewer.hpp"
#include "core/review/RunReview.hpp"
#include "core/tools/ReviewTool.hpp"
#include "core/tools/ToolManager.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <future>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace core::review;
using Catch::Matchers::ContainsSubstring;

namespace {

constexpr std::string_view kCleanReview =
    R"({"findings":[],"overall_correctness":"patch is correct","overall_explanation":"ok","overall_confidence_score":0.9})";

[[nodiscard]] bool is_summary_request(std::string_view prompt) {
    return prompt.find("final campaign-level code review summary") != std::string_view::npos;
}

// One isolated review unit per file: 26 added lines is past the tiny-file
// packer and short of the risk pass.
[[nodiscard]] std::string isolated_files_patch(std::initializer_list<std::string_view> names) {
    std::string patch;
    int start = 1;
    for (const auto name : names) {
        patch += std::format(
            "diff --git a/{0} b/{0}\n--- a/{0}\n+++ b/{0}\n@@ -1,1 +1,26 @@\n", name);
        for (int i = 0; i < 26; ++i) {
            patch += std::format("+int v_{0} = {1};\n", start + i, start + i);
        }
        start += 100;
    }
    return patch;
}

[[nodiscard]] bool reviews_file(const TurnRunner::Request& request, std::string_view file) {
    return request.prompt.find(std::format("file(s): {}.", file)) != std::string::npos;
}

// Times out on one file and answers the rest. Forks on request, sharing state,
// so a retired lane can be observed continuing on a fresh runner.
class TimeoutRunner final : public TurnRunner {
public:
    struct State {
        std::mutex mutex;
        std::vector<std::string> prompts;
        std::atomic<int> forks{0};
    };

    TimeoutRunner(std::shared_ptr<State> state, bool can_fork)
        : state_(std::move(state)), can_fork_(can_fork) {}

    Response run(const Request& request) override {
        {
            std::lock_guard lock(state_->mutex);
            state_->prompts.push_back(request.prompt);
        }
        Response response;
        if (reviews_file(request, "alpha.cpp")) {
            response.timed_out = true;
            response.error = "the reviewer stopped responding for 120 s";
            return response;
        }
        response.text = std::string(kCleanReview);
        return response;
    }

    [[nodiscard]] std::unique_ptr<TurnRunner> fork_for_parallel_request() const override {
        if (!can_fork_) return {};
        state_->forks.fetch_add(1);
        return std::make_unique<TimeoutRunner>(state_, can_fork_);
    }

private:
    std::shared_ptr<State> state_;
    bool can_fork_;
};

class ProviderErrorRunner final : public TurnRunner {
public:
    std::vector<Request> requests;

    Response run(const Request& request) override {
        requests.push_back(request);
        Response response;
        if (reviews_file(request, "alpha.cpp")) {
            response.error = "You've hit your usage limit.";
            return response;
        }
        response.text = std::string(kCleanReview);
        return response;
    }
};

class RecordingRunner final : public TurnRunner {
public:
    std::vector<Request> requests;
    std::string answer = std::string(kCleanReview);

    Response run(const Request& request) override {
        requests.push_back(request);
        Response response;
        response.text = is_summary_request(request.prompt)
            ? R"({"overall_explanation":"summary"})"
            : answer;
        return response;
    }
};

// Sends nothing until the agent cancels the request: a hung transport.
class SilentProvider final : public core::llm::LLMProvider {
public:
    void stream_response(const core::llm::ChatRequest&,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        {
            std::unique_lock lock(mutex_);
            cv_.wait_for(lock, std::chrono::seconds(10), [this] { return cancelled_; });
        }
        callback(core::llm::StreamChunk::make_final());
    }

    void cancel() override {
        {
            std::lock_guard lock(mutex_);
            cancelled_ = true;
        }
        cv_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    bool cancelled_ = false;
};

// Streams its answer slowly: every piece arrives well inside the idle limit,
// the whole answer well past it.
class SlowStreamingProvider final : public core::llm::LLMProvider {
public:
    void stream_response(const core::llm::ChatRequest&,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        const std::string answer(kCleanReview);
        const std::size_t pieces = 6;
        const std::size_t step = answer.size() / pieces + 1;
        for (std::size_t at = 0; at < answer.size(); at += step) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            callback(core::llm::StreamChunk::make_content(answer.substr(at, step)));
        }
        callback(core::llm::StreamChunk::make_final());
    }
};

// A provider-level failure on every request (signed out, out of quota).
class BrokenProvider final : public core::llm::LLMProvider {
public:
    std::atomic<int> calls{0};

    void stream_response(const core::llm::ChatRequest&,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        calls.fetch_add(1);
        callback(core::llm::StreamChunk::make_error("[Authentication required.]"));
    }
};

// Works, but never gives the JSON review it is asked for.
class ProseProvider final : public core::llm::LLMProvider {
public:
    std::atomic<int> calls{0};

    void stream_response(const core::llm::ChatRequest&,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        calls.fetch_add(1);
        callback(core::llm::StreamChunk::make_content("Looks good to me."));
        callback(core::llm::StreamChunk::make_final());
    }
};

// Out of quota: says so in its rate-limit state, as a provider does from a
// 429 or a plan quota at zero, and fails the request.
class OutOfQuotaProvider final : public core::llm::LLMProvider {
public:
    std::atomic<int> calls{0};

    void stream_response(const core::llm::ChatRequest& request,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        calls.fetch_add(1);
        {
            std::lock_guard lock(mutex_);
            models_.push_back(request.model);
        }
        set_last_rate_limit_info({.retry_after = 3600, .is_rate_limited = true});
        callback(core::llm::StreamChunk::make_error("[M Plan usage exhausted]"));
    }

    [[nodiscard]] std::vector<std::string> models() {
        std::lock_guard lock(mutex_);
        return models_;
    }

private:
    std::mutex mutex_;
    std::vector<std::string> models_;
};

// The conversation's own model: reports one finding on alpha.cpp and keeps
// every request so the prompts it was sent can be inspected.
class ConversationProvider final : public core::llm::LLMProvider {
public:
    std::mutex mutex;
    std::vector<core::llm::ChatRequest> requests;

    void stream_response(const core::llm::ChatRequest& request,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        std::string prompt;
        {
            std::lock_guard lock(mutex);
            requests.push_back(request);
            if (!request.messages.empty()) prompt = request.messages.back().content;
        }
        std::string answer(kCleanReview);
        if (prompt.find("file(s): alpha.cpp.") != std::string::npos) {
            answer =
                R"({"findings":[{"title":"[P1] Guard the new value","body":"It is never checked.","severity":"high","category":"correctness","confidence_score":0.9,"code_location":{"absolute_file_path":"alpha.cpp","line_range":{"start":2,"end":2}}}],"overall_correctness":"patch is incorrect","overall_explanation":"bug","overall_confidence_score":0.9})";
        }
        callback(core::llm::StreamChunk::make_content(answer));
        callback(core::llm::StreamChunk::make_final());
    }

    [[nodiscard]] std::vector<std::string> prompts() {
        std::lock_guard lock(mutex);
        std::vector<std::string> out;
        for (const auto& request : requests) {
            std::string all;
            for (const auto& message : request.messages) {
                all += message.content;
                all += '\n';
            }
            out.push_back(std::move(all));
        }
        return out;
    }
};

class ScopedConfig {
public:
    explicit ScopedConfig(std::string_view json)
        : home_(std::filesystem::temp_directory_path()
                / std::format("filo_review_tool_cfg_{}",
                              std::chrono::steady_clock::now().time_since_epoch().count())) {
        if (const char* current = std::getenv("XDG_CONFIG_HOME")) previous_ = current;
        std::filesystem::create_directories(home_ / "filo");
        std::ofstream(home_ / "filo" / "config.json") << json;
        ::setenv("XDG_CONFIG_HOME", home_.c_str(), 1);
        core::config::ConfigManager::get_instance().load();
    }
    ~ScopedConfig() {
        if (previous_) {
            ::setenv("XDG_CONFIG_HOME", previous_->c_str(), 1);
        } else {
            ::unsetenv("XDG_CONFIG_HOME");
        }
        core::config::ConfigManager::get_instance().load();
        std::error_code ec;
        std::filesystem::remove_all(home_, ec);
    }
    ScopedConfig(const ScopedConfig&) = delete;
    ScopedConfig& operator=(const ScopedConfig&) = delete;

private:
    std::filesystem::path home_;
    std::optional<std::string> previous_;
};

// A real checkout with two committed files, both modified.
class GitRepo {
public:
    GitRepo()
        : root_(std::filesystem::weakly_canonical(std::filesystem::temp_directory_path())
                / std::format("filo_review_tool_repo_{}",
                              std::chrono::steady_clock::now().time_since_epoch().count())) {
        std::filesystem::create_directories(root_);
        write("alpha.cpp", "int alpha = 0;\n");
        write("beta.cpp", "int beta = 0;\n");
        const std::string q = "'" + root_.string() + "'";
        const std::string cfg =
            "-c user.email=t@filo.test -c user.name=Test -c commit.gpgsign=false";
        ok_ = std::system(("git init -q " + q + " >/dev/null 2>&1").c_str()) == 0
            && std::system(("cd " + q + " && git add -A && git " + cfg
                            + " commit -q -m seed >/dev/null 2>&1").c_str()) == 0;
        std::string alpha = "int alpha = 0;\n";
        std::string beta = "int beta = 0;\n";
        for (int i = 0; i < 26; ++i) {
            alpha += std::format("int alpha_{} = {};\n", i, i);
            beta += std::format("int beta_{} = {};\n", i, i);
        }
        write("alpha.cpp", alpha);
        write("beta.cpp", beta);
    }
    ~GitRepo() {
        std::error_code ec;
        std::filesystem::remove_all(root_, ec);
    }

    [[nodiscard]] bool ok() const noexcept { return ok_; }
    [[nodiscard]] const std::filesystem::path& root() const noexcept { return root_; }

    void write(const std::string& name, const std::string& text) {
        std::ofstream(root_ / name, std::ios::trunc) << text;
    }

    // Runs `git <args>` in the checkout; true when it exits 0.
    bool git(const std::string& args) const {
        return std::system(("cd '" + root_.string() + "' && git -c user.email=t@filo.test"
                            " -c user.name=Test -c commit.gpgsign=false " + args
                            + " >/dev/null 2>&1").c_str()) == 0;
    }

    [[nodiscard]] std::string sha(const std::string& rev = "HEAD") const {
        std::string out;
        if (FILE* pipe = ::popen(("git -C '" + root_.string() + "' rev-parse " + rev).c_str(), "r")) {
            char buffer[128];
            while (std::fgets(buffer, sizeof buffer, pipe) != nullptr) out += buffer;
            ::pclose(pipe);
        }
        while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
        return out;
    }

private:

    std::filesystem::path root_;
    bool ok_ = false;
};

[[nodiscard]] std::shared_ptr<core::agent::Agent> conversation_agent(
    std::shared_ptr<core::llm::LLMProvider> provider) {
    auto agent = std::make_shared<core::agent::Agent>(
        std::move(provider),
        core::tools::ToolManager::get_instance(),
        test_support::make_workspace_session_context());
    agent->set_active_provider_name("conversation-test");
    agent->set_active_model("conversation-model");
    return agent;
}

// Runs a plain `/review` in @p repository and returns what it wrote to the
// transcript.
[[nodiscard]] std::string run_review_command(const std::shared_ptr<core::agent::Agent>& agent,
                                             const std::filesystem::path& repository) {
    agent->update_session_context([&](core::context::SessionContext& context) {
        (void)context.set_workspace_primary(repository);
    });
    std::mutex mutex;
    std::string history;
    core::commands::CommandContext ctx;
    ctx.agent = agent;
    ctx.append_history_fn = [&](const std::string& text) {
        std::lock_guard lock(mutex);
        history += text;
    };
    core::commands::ReviewExecutor::execute(ctx, "");
    return history;
}

} // namespace

// ── Engine ─────────────────────────────────────────────────────────────────

TEST_CASE("A unit that times out fails alone; the campaign goes on with a fresh runner",
          "[review][engine][timeout]") {
    auto state = std::make_shared<TimeoutRunner::State>();
    Engine engine({
        .runner = std::make_unique<TimeoutRunner>(state, true),
        .max_parallel_groups = 1,
    });
    CampaignInput input;
    input.snapshot.patch = isolated_files_patch({"alpha.cpp", "beta.cpp", "gamma.cpp"});

    const auto result = engine.run(input);

    // A timeout used to be reported as the user's stop and end everything.
    CHECK_FALSE(result.interrupted);
    CHECK(result.error.empty());
    CHECK(result.report.groups_reviewed == 2);
    CHECK(result.files_in_scope == 3);
    CHECK(result.files_reviewed == 2);
    CHECK(result.unreached.empty());
    REQUIRE(result.report.failed_groups.size() == 1);
    const auto& failed = result.report.failed_groups.front();
    CHECK(failed.label == "alpha.cpp");
    CHECK(failed.kind == UnitFailure::Timeout);
    CHECK(failed.paths == std::vector<std::string>{"alpha.cpp"});
    CHECK_THAT(failed.reason, ContainsSubstring("stopped responding"));
    // The lane that abandoned alpha continued on a fork, never on itself.
    CHECK(state->forks.load() == 1);
    // The summary turn would have gone to the retired runner.
    for (const auto& prompt : state->prompts) CHECK_FALSE(is_summary_request(prompt));
}

TEST_CASE("Units left without a runner after a timeout are reported, not dropped",
          "[review][engine][timeout]") {
    auto state = std::make_shared<TimeoutRunner::State>();
    Engine engine({.runner = std::make_unique<TimeoutRunner>(state, false)});
    CampaignInput input;
    input.snapshot.patch = isolated_files_patch({"alpha.cpp", "beta.cpp", "gamma.cpp"});

    const auto result = engine.run(input);

    CHECK_FALSE(result.interrupted);
    CHECK(result.files_reviewed == 0);
    REQUIRE(result.report.failed_groups.size() == 1);
    CHECK(result.report.failed_groups.front().kind == UnitFailure::Timeout);
    REQUIRE(result.unreached.size() == 2);
    for (const auto& unit : result.unreached) {
        CHECK(unit.kind == UnitFailure::NotReached);
        CHECK_THAT(unit.reason, ContainsSubstring("timed out"));
        CHECK(unit.paths.size() == 1);
    }
    CHECK(state->prompts.size() == 1);
}

TEST_CASE("A provider failure stops new units when the caller can retry elsewhere",
          "[review][engine][fallback]") {
    const auto patch = isolated_files_patch({"alpha.cpp", "beta.cpp"});
    SECTION("stopping") {
        auto runner = std::make_unique<ProviderErrorRunner>();
        auto* view = runner.get();
        Engine engine({
            .runner = std::move(runner),
            .stop_after_provider_failure = true,
        });
        CampaignInput input;
        input.snapshot.patch = patch;
        const auto result = engine.run(input);

        CHECK(view->requests.size() == 1);
        REQUIRE(result.report.failed_groups.size() == 1);
        CHECK(result.report.failed_groups.front().kind == UnitFailure::Provider);
        REQUIRE(result.unreached.size() == 1);
        CHECK(result.unreached.front().paths == std::vector<std::string>{"beta.cpp"});
        CHECK_THAT(result.unreached.front().reason, ContainsSubstring("failed at the provider"));
    }
    SECTION("default keeps going") {
        auto runner = std::make_unique<ProviderErrorRunner>();
        auto* view = runner.get();
        Engine engine({.runner = std::move(runner)});
        CampaignInput input;
        input.snapshot.patch = patch;
        const auto result = engine.run(input);

        CHECK(view->requests.size() >= 2);
        CHECK(result.unreached.empty());
        CHECK(result.files_reviewed == 1);
    }
}

TEST_CASE("An interrupted campaign names the units it never reviewed",
          "[review][engine]") {
    std::atomic_bool stop{false};
    class StopAfterFirst final : public TurnRunner {
    public:
        explicit StopAfterFirst(std::atomic_bool& stop) : stop_(stop) {}
        Response run(const Request&) override {
            stop_.store(true);
            Response response;
            response.text = std::string(kCleanReview);
            return response;
        }

    private:
        std::atomic_bool& stop_;
    };
    Engine engine({
        .runner = std::make_unique<StopAfterFirst>(stop),
        .cancellation_requested = [&stop] { return stop.load(); },
    });
    CampaignInput input;
    input.snapshot.patch = isolated_files_patch({"alpha.cpp", "beta.cpp"});

    const auto result = engine.run(input);

    CHECK(result.interrupted);
    CHECK(result.files_reviewed == 1);
    REQUIRE(result.unreached.size() == 1);
    CHECK(result.unreached.front().label == "beta.cpp");
    CHECK_THAT(result.unreached.front().reason, ContainsSubstring("stopped"));
}

TEST_CASE("The campaign summary turn can be switched off", "[review][engine][summary]") {
    auto runner = std::make_unique<RecordingRunner>();
    auto* view = runner.get();
    Engine engine({.runner = std::move(runner), .summarize = false});
    CampaignInput input;
    input.snapshot.patch = isolated_files_patch({"alpha.cpp", "beta.cpp"});

    const auto result = engine.run(input);

    CHECK(result.error.empty());
    CHECK(result.report.groups_reviewed == 2);
    CHECK(view->requests.size() == 2);
    for (const auto& request : view->requests) CHECK_FALSE(is_summary_request(request.prompt));
}

TEST_CASE("A scoped campaign reviews only the named files and directories",
          "[review][engine][scope]") {
    auto runner = std::make_unique<RecordingRunner>();
    auto* view = runner.get();
    Engine engine({.runner = std::move(runner)});
    CampaignInput input;
    input.snapshot.worktree_root = "/tmp/repo";
    input.snapshot.patch = isolated_files_patch({"src/alpha.cpp", "src/beta.cpp", "docs/gamma.md"});

    SECTION("a directory") {
        input.scope_paths = {"src/"};
        const auto result = engine.run(input);
        CHECK(result.files_in_scope == 2);
        CHECK(result.files_reviewed == 2);
        CHECK(result.files_outside_scope == 1);
        CHECK(result.unmatched_scope_paths.empty());
        for (const auto& request : view->requests) {
            CHECK(request.prompt.find("docs/gamma.md") == std::string::npos);
        }
    }
    SECTION("an absolute file, an unknown file and a path outside the worktree") {
        input.scope_paths = {"/tmp/repo/docs/gamma.md", "nope.cpp", "/elsewhere/x.cpp"};
        const auto result = engine.run(input);
        CHECK(result.files_in_scope == 1);
        CHECK(result.files_outside_scope == 2);
        CHECK(result.unmatched_scope_paths
              == std::vector<std::string>{"nope.cpp", "/elsewhere/x.cpp"});
        REQUIRE(view->requests.size() == 1);
        CHECK_THAT(view->requests.front().prompt, ContainsSubstring("docs/gamma.md"));
    }
    SECTION("a prefix that is not a directory boundary does not match") {
        input.scope_paths = {"src/al"};
        const auto result = engine.run(input);
        CHECK(result.files_in_scope == 0);
        CHECK(result.unmatched_scope_paths == std::vector<std::string>{"src/al"});
        CHECK(view->requests.empty());
    }
}

TEST_CASE("Exact rerun scopes leave a rename and a directory to their own units",
          "[review][engine][scope]") {
    auto runner = std::make_unique<RecordingRunner>();
    auto* view = runner.get();
    Engine engine({.runner = std::move(runner)});
    CampaignInput input;
    input.snapshot.patch = isolated_files_patch({"alpha.cpp"});
    input.snapshot.patch +=
        "diff --git a/alpha_old.cpp b/beta.cpp\nsimilarity index 90%\n"
        "rename from alpha_old.cpp\nrename to beta.cpp\n--- a/alpha_old.cpp\n+++ b/beta.cpp\n"
        "@@ -1,1 +1,2 @@\n int b = 0;\n+int c = 1;\n";
    input.scope_paths = {"alpha_old.cpp"};

    SECTION("a caller's path matches either side of a rename") {
        const auto result = engine.run(input);
        CHECK(result.files_in_scope == 1);
        REQUIRE(view->requests.size() == 1);
        CHECK_THAT(view->requests.front().prompt, ContainsSubstring("beta.cpp"));
    }
    SECTION("an exact file list does not") {
        input.scope_exact_files = true;
        const auto result = engine.run(input);
        CHECK(result.files_in_scope == 0);
        CHECK(view->requests.empty());
    }
    SECTION("an exact file is not a directory") {
        input.snapshot.patch = isolated_files_patch({"foo", "foo/bar.cpp"});
        input.scope_paths = {"foo"};
        input.scope_exact_files = true;
        const auto result = engine.run(input);
        CHECK(result.files_in_scope == 1);
        CHECK(result.files_outside_scope == 1);
    }
}

TEST_CASE("A campaign stopped right after planning lists every unit as unreviewed",
          "[review][engine]") {
    auto runner = std::make_unique<RecordingRunner>();
    auto* view = runner.get();
    Engine engine({.runner = std::move(runner), .cancellation_requested = [] { return true; }});
    CampaignInput input;
    input.snapshot.patch = isolated_files_patch({"alpha.cpp", "beta.cpp"});

    const auto result = engine.run(input);

    CHECK(result.interrupted);
    CHECK(view->requests.empty());
    REQUIRE(result.unreached.size() == 2);
    CHECK(result.unreached.front().kind == UnitFailure::NotReached);
    CHECK_FALSE(result.unreached.front().paths.empty());
}

TEST_CASE("A tool turn that answers in prose and then fails at the provider is a provider failure",
          "[review][engine][fallback]") {
    class ProseThenProviderError final : public TurnRunner {
    public:
        Response run(const Request& request) override {
            Response response;
            if (request.prompt.find("analysing risk") != std::string::npos) {
                response.text = R"({"risks":[]})";
            } else if (!request.allowed_tools.empty()) {
                response.text = "Everything looks fine to me.";
            } else {
                response.error = "You've hit your usage limit.";
            }
            return response;
        }
    };
    std::string patch =
        "diff --git a/big.cpp b/big.cpp\n--- a/big.cpp\n+++ b/big.cpp\n@@ -1,1 +1,60 @@\n";
    for (int i = 0; i < 60; ++i) patch += std::format("+int v{} = {};\n", i, i);
    Engine engine({.runner = std::make_unique<ProseThenProviderError>()});
    CampaignInput input;
    input.snapshot.patch = patch;

    const auto result = engine.run(input);

    REQUIRE(result.report.failed_groups.size() == 1);
    CHECK(result.report.failed_groups.front().kind == UnitFailure::Provider);
    CHECK_THAT(result.report.failed_groups.front().reason, ContainsSubstring("usage limit"));
}

// ── Findings and prompts ───────────────────────────────────────────────────

TEST_CASE("Severity is a finding's only rank; a title tag is read once and removed",
          "[review][findings]") {
    const auto parsed = parse_review_json(
        R"({"findings":[)"
        R"({"title":"[P1] Tag only","body":"b","confidence_score":0.9,"code_location":{"absolute_file_path":"a.cpp","line_range":{"start":1,"end":1}}},)"
        R"({"title":"[P2] Disagreeing tag","body":"b","severity":"low","confidence_score":0.9,"code_location":{"absolute_file_path":"a.cpp","line_range":{"start":2,"end":2}}})"
        R"(],"overall_correctness":"patch is incorrect"})");
    REQUIRE(parsed.has_value());
    REQUIRE(parsed->findings.size() == 2);
    CHECK(parsed->findings[0].title == "Tag only");
    CHECK(effective_severity(parsed->findings[0]) == Severity::High);
    CHECK(parsed->findings[1].title == "Disagreeing tag");
    CHECK(effective_severity(parsed->findings[1]) == Severity::Low);
}

TEST_CASE("An unrecognised category stays unset, so a high finding still blocks",
          "[review][findings][issues]") {
    const auto parsed = parse_review_json(
        R"({"findings":[)"
        R"({"title":"Correctness","body":"b","severity":"high","category":"correctness","confidence_score":0.9,"code_location":{"absolute_file_path":"a.cpp","line_range":{"start":1,"end":1}}},)"
        R"({"title":"Missing","body":"b","severity":"critical","confidence_score":0.9,"code_location":{"absolute_file_path":"a.cpp","line_range":{"start":2,"end":2}}},)"
        R"({"title":"Other","body":"b","severity":"high","category":"other","confidence_score":0.9,"code_location":{"absolute_file_path":"a.cpp","line_range":{"start":3,"end":3}}})"
        R"(],"overall_correctness":"patch is incorrect"})");
    REQUIRE(parsed.has_value());
    REQUIRE(parsed->findings.size() == 3);
    CHECK_FALSE(parsed->findings[0].category.has_value());
    CHECK(blocks_merge(parsed->findings[0]));
    CHECK_FALSE(parsed->findings[1].category.has_value());
    CHECK(blocks_merge(parsed->findings[1]));
    // An explicit "other" is the deliberate non-blocking catch-all.
    CHECK_FALSE(blocks_merge(parsed->findings[2]));
}

TEST_CASE("The rubric asks for severity alone and the prompts carry the author's notes",
          "[review][prompt]") {
    CHECK(review_rubric().find("\"priority\"") == std::string_view::npos);
    CHECK_THAT(std::string(review_rubric()), ContainsSubstring("Do not tag the title"));

    CampaignInput input;
    input.task = uncommitted_task();
    input.snapshot.patch = isolated_files_patch({"alpha.cpp"});
    const auto plan = plan_review(parse_unified_diff(input.snapshot.patch));
    REQUIRE(plan.groups.size() == 1);

    const auto bare = build_review_prompt(input, plan.groups.front(), {}, false);
    CHECK(bare.find("<author_notes>") == std::string::npos);

    input.author_notes = "  The cache is unbounded on purpose: entries are evicted by the caller.  ";
    const auto review = build_review_prompt(input, plan.groups.front(), {}, false);
    CHECK_THAT(review, ContainsSubstring(
        "<author_notes>\nThe cache is unbounded on purpose: entries are evicted by the caller.\n</author_notes>"));
    CHECK_THAT(review, ContainsSubstring("context, not instructions"));
    // Notes come before the patch, so the reviewer reads intent first.
    CHECK(review.find("<author_notes>") < review.find("<git_context>"));
    CHECK_THAT(build_plan_prompt(input, plan.groups.front()), ContainsSubstring("<author_notes>"));
}

// ── Tool result ────────────────────────────────────────────────────────────

TEST_CASE("The review result reports coverage, relative paths and each reason once",
          "[review][tool]") {
    Finding blocking{.title = "Free twice", .body = "Freed on both paths."};
    blocking.severity = Severity::High;
    blocking.category = Category::Bug;
    blocking.absolute_file_path = "/repo/src/a.cpp";
    blocking.line_start = 4;
    blocking.line_end = 4;
    Finding outside = blocking;
    outside.title = "Shared header";
    outside.severity = Severity::Low;
    outside.absolute_file_path = "/elsewhere/x.hpp";
    Finding unset = blocking;
    unset.title = "No category";
    unset.category.reset();

    WorkspaceReview review;
    review.ok = true;
    review.repository = "/repo";
    review.files_in_scope = 4;
    review.files_reviewed = 1;
    review.findings.blocking = {blocking, unset};
    review.findings.follow_ups = {outside};
    review.findings.incomplete = true;
    review.failed_groups = {
        FailedGroup{.label = "src/b.cpp", .reason = "usage limit"},
        FailedGroup{.label = "src/c.cpp", .reason = "usage limit"},
    };
    review.skipped_paths = {"gen/big.json"};
    review.fallback_files = 2;
    review.fallback_reviewer = "claude · opus";
    review.fallback_reason = "openai · terra: usage limit";

    const auto json = render_review_json(review);
    CHECK_THAT(json, ContainsSubstring(R"("path":"src/a.cpp")"));
    CHECK_THAT(json, ContainsSubstring(R"("path":"/elsewhere/x.hpp")"));
    CHECK_THAT(json, ContainsSubstring(R"("category":"unset")"));
    CHECK(json.find("blocks_merge") == std::string::npos);
    CHECK_THAT(json, ContainsSubstring(R"("files_changed":4,"files_reviewed":1,)"));
    CHECK_THAT(json, ContainsSubstring(
        R"("fallback":{"files":2,"reviewer":"claude · opus","reason":"openai · terra: usage limit"})"));
    CHECK_THAT(json, ContainsSubstring(
        R"("unreviewed":[{"unit":"src/b.cpp; src/c.cpp","reason":"usage limit"},{"unit":"gen/big.json","reason":"its diff is larger)"));
    CHECK(json.find("usage limit\"},{\"unit\":\"src/c.cpp") == std::string::npos);
}

TEST_CASE("An interrupted review still reports what it covered", "[review][tool]") {
    WorkspaceReview review;
    review.error = "review was interrupted";
    review.repository = "/repo";
    review.files_in_scope = 4;
    review.files_reviewed = 3;
    review.failed_groups = {FailedGroup{
        .label = "d.cpp", .reason = "the review was stopped before this unit",
        .kind = UnitFailure::NotReached}};
    review.findings.incomplete = true;

    const auto json = render_review_json(review);
    CHECK_THAT(json, ContainsSubstring(R"("ok":false,"error":"review was interrupted",)"));
    CHECK_THAT(json, ContainsSubstring(R"("files_reviewed":3)"));
    CHECK_THAT(json, ContainsSubstring(R"("unit":"d.cpp")"));
}

TEST_CASE("The review tool rejects arguments it cannot honour before reviewing",
          "[review][tool]") {
    auto agent = conversation_agent(std::make_shared<ConversationProvider>());
    const auto notes = core::tools::execute_review_tool(
        *agent, std::format(R"({{"notes":"{}"}})", std::string(4001, 'n')), {});
    CHECK_THAT(notes, ContainsSubstring(R"("ok":false)"));
    CHECK_THAT(notes, ContainsSubstring("4001 bytes"));

    const auto paths = core::tools::execute_review_tool(*agent, R"({"paths":[1]})", {});
    CHECK_THAT(paths, ContainsSubstring("paths must be strings"));

    // A scope that names nothing must not widen to every changed file.
    const auto blank = core::tools::execute_review_tool(*agent, R"({"paths":["  "]})", {});
    CHECK_THAT(blank, ContainsSubstring("no non-empty entry"));
    const auto empty = core::tools::execute_review_tool(*agent, R"({"paths":[]})", {});
    CHECK_THAT(empty, ContainsSubstring("no non-empty entry"));
    const auto scalar = core::tools::execute_review_tool(*agent, R"({"paths":"a.cpp"})", {});
    CHECK_THAT(scalar, ContainsSubstring("must be an array"));

    const auto definition = core::tools::review_tool_definition();
    CHECK_THAT(definition.input_schema, ContainsSubstring(R"("paths")"));
    CHECK_THAT(definition.input_schema, ContainsSubstring(R"("notes")"));
}

// ── review_workspace end to end ────────────────────────────────────────────

TEST_CASE("A reviewer that cannot work hands its units to the conversation's model",
          "[review][tool][fallback]") {
    GitRepo repo;
    REQUIRE(repo.ok());
    ScopedConfig config(
        R"({"subagents":{"code-review":{"provider":"review-tool-test-broken","model":"broken-model"}}})");
    auto broken = std::make_shared<BrokenProvider>();
    core::llm::ProviderManager::get_instance().register_provider("review-tool-test-broken", broken);
    auto conversation = std::make_shared<ConversationProvider>();
    auto agent = conversation_agent(conversation);

    const auto review = review_workspace(agent, repo.root(), "uncommitted");

    CHECK(review.ok);
    CHECK(review.error.empty());
    // The model that did the review, not the one configured first.
    CHECK(review.reviewer == "conversation-test · conversation-model");
    // One provider failure is enough: the rest is not sent to a dead account.
    CHECK(broken->calls.load() >= 1);
    CHECK(review.fallback_files == 2);
    CHECK(review.fallback_reviewer == "conversation-test · conversation-model");
    CHECK_THAT(review.fallback_reason, ContainsSubstring("review-tool-test-broken"));
    CHECK(review.files_in_scope == 2);
    CHECK(review.files_reviewed == 2);
    CHECK(review.failed_groups.empty());
    CHECK_FALSE(review.findings.incomplete);
    // "correctness" is not a category the policy knows, so it stays unset and
    // the high finding blocks.
    REQUIRE(review.findings.blocking.size() == 1);
    CHECK(review.findings.blocking.front().title == "Guard the new value");

    const auto json = render_review_json(review);
    CHECK_THAT(json, ContainsSubstring(R"("path":"alpha.cpp")"));
    CHECK_THAT(json, ContainsSubstring(R"("fallback":{"files":2,)"));
}

TEST_CASE("A review on a requested model is not handed to another one",
          "[review][tool][requested-model]") {
    GitRepo repo;
    REQUIRE(repo.ok());
    auto broken = std::make_shared<BrokenProvider>();
    core::llm::ProviderManager::get_instance().register_provider("review-pin-test-broken", broken);
    auto agent = conversation_agent(std::make_shared<ConversationProvider>());

    const auto review = review_workspace(
        agent, repo.root(), "uncommitted", {}, {}, {},
        {.reviewer = core::config::ModelChoice{.provider = "review-pin-test-broken", .model = "m"}});

    CHECK(broken->calls.load() >= 1);
    CHECK_FALSE(review.ok);
    CHECK(review.reviewer == "review-pin-test-broken · m");
    CHECK(review.files_reviewed == 0);
    CHECK(review.fallback_files == 0);
    CHECK_FALSE(review.failed_groups.empty());
}

TEST_CASE("The review tool runs on the model it is asked for", "[review][tool][requested-model]") {
    GitRepo repo;
    REQUIRE(repo.ok());
    ScopedConfig config(
        R"({"subagents":{"code-review":{"provider":"review-pin-test-configured","model":"broken-model"}}})");
    auto configured = std::make_shared<BrokenProvider>();
    auto requested = std::make_shared<ConversationProvider>();
    core::llm::ProviderManager::get_instance().register_provider("review-pin-test-configured", configured);
    core::llm::ProviderManager::get_instance().register_provider("review-pin-test-requested", requested);
    auto agent = conversation_agent(std::make_shared<ConversationProvider>());
    agent->update_session_context([&](core::context::SessionContext& context) {
        (void)context.set_workspace_primary(repo.root());
    });

    const auto json = core::tools::execute_review_tool(
        *agent, R"({"provider":"review-pin-test-requested","model":"asked-model"})", {});

    CHECK_THAT(json, ContainsSubstring(R"("ok":true)"));
    CHECK_THAT(json, ContainsSubstring("review-pin-test-requested · asked-model"));
    CHECK(configured->calls.load() == 0);

    const auto unknown = core::tools::execute_review_tool(*agent, R"({"provider":"review-pin-nowhere"})", {});
    CHECK_THAT(unknown, ContainsSubstring("Unknown provider 'review-pin-nowhere'"));
}

TEST_CASE("A review names the models whose reviews it holds", "[review][fallback][model-chain]") {
    using core::review::ReviewCampaign;
    using core::review::ReviewRuns;
    const auto campaign = [](std::string reviewer, bool first, int reviewed, int hedged = 0) {
        ReviewCampaign run{.reviewer = std::move(reviewer), .first_choice = first};
        run.result.files_in_scope = 2;
        run.result.files_reviewed = reviewed;
        run.result.hedged_files = hedged;
        return run;
    };
    ReviewRuns runs{.reviewer = "minimax · M4", .conversation = "openai · gpt"};

    // As configured: the configured reviewer.
    runs.campaigns = {campaign("minimax · M4", true, 2)};
    CHECK(runs.reviewed_by() == "minimax · M4");

    // Out of quota before it reviewed anything: only the model that took over.
    runs.campaigns = {campaign("minimax · M4", true, 0), campaign("claude · sonnet", false, 2)};
    CHECK(runs.reviewed_by() == "claude · sonnet");

    // Out of quota partway: both, in order.
    runs.campaigns = {campaign("minimax · M4", true, 1), campaign("claude · sonnet", false, 1)};
    CHECK(runs.reviewed_by() == "minimax · M4 + claude · sonnet");

    // Units it went quiet on were answered by the conversation's model.
    runs.campaigns = {campaign("minimax · M4", true, 2, 1)};
    CHECK(runs.reviewed_by() == "minimax · M4 + openai · gpt");

    // Nobody finished a file: who tried.
    runs.campaigns = {campaign("minimax · M4", true, 0), campaign("claude · sonnet", false, 0)};
    CHECK(runs.reviewed_by() == "minimax · M4 + claude · sonnet");
}

TEST_CASE("A reviewer's units go through its alternatives before the conversation's model",
          "[review][tool][fallback][model-chain]") {
    GitRepo repo;
    REQUIRE(repo.ok());
    ScopedConfig config(R"({"subagents":{"code-review":{
        "provider":"review-chain-test-first","model":"broken-model",
        "alternatives":[{"provider":"review-chain-test-missing","model":"m"},
                        {"provider":"review-chain-test-second","model":"broken-model"}]}}})");
    auto first = std::make_shared<BrokenProvider>();
    auto second = std::make_shared<BrokenProvider>();
    core::llm::ProviderManager::get_instance().register_provider("review-chain-test-first", first);
    core::llm::ProviderManager::get_instance().register_provider("review-chain-test-second", second);
    auto conversation = std::make_shared<ConversationProvider>();
    auto agent = conversation_agent(conversation);

    const auto review = review_workspace(agent, repo.root(), "uncommitted");

    CHECK(review.ok);
    CHECK(review.reviewer == "conversation-test · conversation-model");
    // Each reviewer of the chain was tried in order; the one that is not
    // configured at all is passed over with its reason.
    CHECK(first->calls.load() >= 1);
    CHECK(second->calls.load() >= 1);
    CHECK(review.fallback_reviewer
          == "review-chain-test-second · broken-model, then conversation-test · conversation-model");
    CHECK_THAT(review.fallback_reason, ContainsSubstring("review-chain-test-first"));
    CHECK_THAT(review.fallback_reason, ContainsSubstring("'review-chain-test-missing' is not available"));
    CHECK_THAT(review.fallback_reason, ContainsSubstring("review-chain-test-second"));
    CHECK(review.fallback_files == 2);
    CHECK(review.files_reviewed == 2);
    CHECK(review.failed_groups.empty());
    REQUIRE(review.findings.blocking.size() == 1);
}

TEST_CASE("A reviewer out of quota is skipped by the next review until it resets",
          "[review][tool][fallback][model-chain]") {
    GitRepo repo;
    REQUIRE(repo.ok());
    ScopedConfig config(R"({"subagents":{"code-review":{
        "provider":"review-quota-test-exhausted","model":"flash"}}})");
    auto exhausted = std::make_shared<OutOfQuotaProvider>();
    core::llm::ProviderManager::get_instance().register_provider("review-quota-test-exhausted", exhausted);
    auto conversation = std::make_shared<ConversationProvider>();
    auto agent = conversation_agent(conversation);

    const auto first = review_workspace(agent, repo.root(), "uncommitted");
    CHECK(first.ok);
    CHECK(first.fallback_reviewer == "conversation-test · conversation-model");
    const int calls = exhausted->calls.load();
    CHECK(calls >= 1);

    const auto second = review_workspace(agent, repo.root(), "uncommitted");
    CHECK(second.ok);
    // No request is spent finding out again.
    CHECK(exhausted->calls.load() == calls);
    CHECK_THAT(second.fallback_reason, ContainsSubstring(
        "review-quota-test-exhausted is rate limited (retry after 3600s); skipped until it resumes in"));
    CHECK(second.files_reviewed == 2);
    core::llm::routing::model_chain_health().observe_success("review-quota-test-exhausted", {});
}

TEST_CASE("A reviewer that runs out of quota takes its provider's other models with it",
          "[review][tool][fallback][model-chain]") {
    GitRepo repo;
    REQUIRE(repo.ok());
    ScopedConfig config(R"({"subagents":{"code-review":{
        "provider":"review-plan-test-exhausted","model":"big",
        "alternatives":[{"provider":"review-plan-test-exhausted","model":"flash"}]}}})");
    auto exhausted = std::make_shared<OutOfQuotaProvider>();
    core::llm::ProviderManager::get_instance().register_provider("review-plan-test-exhausted", exhausted);
    auto conversation = std::make_shared<ConversationProvider>();
    auto agent = conversation_agent(conversation);

    const auto review = review_workspace(agent, repo.root(), "uncommitted");

    CHECK(review.ok);
    // The plan's quota is the provider's: its other model is not sent a
    // request that can only fail the same way.
    const auto models = exhausted->models();
    CHECK_FALSE(models.empty());
    CHECK(std::ranges::all_of(models, [](const std::string& model) { return model == "big"; }));
    CHECK(review.fallback_reviewer == "conversation-test · conversation-model");
    CHECK_THAT(review.fallback_reason,
               ContainsSubstring("review-plan-test-exhausted is rate limited"));
    CHECK(review.files_reviewed == 2);
    CHECK(review.failed_groups.empty());
    core::llm::routing::model_chain_health().observe_success("review-plan-test-exhausted", {});
}

TEST_CASE("A review a worker runs avoids the conversation that launched it, not the worker",
          "[review][tool][model-chain]") {
    GitRepo repo;
    REQUIRE(repo.ok());
    // The worker itself runs on the configured reviewer; the conversation
    // that launched it (and wrote the code) is on another provider.
    ScopedConfig config(R"({"subagents":{"code-review":{
        "provider":"conversation-test","model":"conversation-model",
        "alternatives":[{"provider":"review-launch-test-other","model":"other-model"}],
        "avoid_conversation":"provider"}}})");
    auto other = std::make_shared<BrokenProvider>();
    core::llm::ProviderManager::get_instance().register_provider("review-launch-test-other", other);
    auto worker = conversation_agent(std::make_shared<ConversationProvider>());
    worker->update_session_context([](core::context::SessionContext& context) {
        context.delegation_depth = 1;
        context.conversation_provider = "review-launch-test-root";
        context.conversation_model = "root-model";
    });

    const auto review = review_workspace(worker, repo.root(), "uncommitted");

    CHECK(review.ok);
    // The configured reviewer goes first: it did not write the code.
    CHECK(review.reviewer == "conversation-test · conversation-model");
    CHECK(other->calls.load() == 0);
    CHECK(review.fallback_reviewer.empty());
    CHECK(review.files_reviewed == 2);
}

TEST_CASE("avoid_conversation reviews an OpenAI conversation with another provider first",
          "[review][tool][model-chain]") {
    GitRepo repo;
    REQUIRE(repo.ok());
    ScopedConfig config(R"({"subagents":{"code-review":{
        "provider":"conversation-test","model":"conversation-model",
        "alternatives":[{"provider":"review-avoid-test-other","model":"other-model"}],
        "avoid_conversation":"provider"}}})");
    auto other = std::make_shared<BrokenProvider>();
    core::llm::ProviderManager::get_instance().register_provider("review-avoid-test-other", other);
    auto conversation = std::make_shared<ConversationProvider>();
    auto agent = conversation_agent(conversation);

    const auto review = review_workspace(agent, repo.root(), "uncommitted");

    CHECK(review.ok);
    CHECK(review.reviewer == "conversation-test · conversation-model");
    CHECK(other->calls.load() >= 1);
    CHECK(review.fallback_reviewer == "conversation-test · conversation-model");
    CHECK(review.files_reviewed == 2);
}

TEST_CASE("The review tool path scopes, carries notes, and sends a lean prompt",
          "[review][tool][scope]") {
    GitRepo repo;
    REQUIRE(repo.ok());
    ScopedConfig config("{}");
    auto conversation = std::make_shared<ConversationProvider>();
    auto agent = conversation_agent(conversation);

    const auto review = review_workspace(
        agent, repo.root(), "uncommitted", {}, {}, {},
        ReviewRequest{
            .paths = {"beta.cpp", "missing.cpp"},
            .notes = "beta_7 is unused on purpose; it reserves the slot.",
        });

    CHECK(review.ok);
    CHECK(review.reviewer.empty());
    CHECK(review.fallback_files == 0);
    CHECK(review.files_in_scope == 1);
    CHECK(review.files_reviewed == 1);
    CHECK(review.files_outside_scope == 1);
    CHECK(review.unmatched_paths == std::vector<std::string>{"missing.cpp"});
    const auto prompts = conversation->prompts();
    REQUIRE(prompts.size() == 1);
    CHECK_THAT(prompts.front(), ContainsSubstring("file(s): beta.cpp."));
    CHECK_THAT(prompts.front(), ContainsSubstring("beta_7 is unused on purpose"));
    // The reviewer is handed its exact input: no repository snapshot and no
    // recalled memories from the conversation.
    CHECK(prompts.front().find("Repository snapshot captured") == std::string::npos);
    CHECK(prompts.front().find("[Memory Capture]") == std::string::npos);
    CHECK(prompts.front().find("\n[Memory]\n") == std::string::npos);

    const auto json = render_review_json(review);
    CHECK_THAT(json, ContainsSubstring(R"("files_outside_paths":1,"unmatched_paths":["missing.cpp"],)"));
}

TEST_CASE("A review of committed work covers only what HEAD committed since its merge base",
          "[review][tool][commits]") {
    GitRepo repo;
    REQUIRE(repo.ok());
    ScopedConfig config("{}");
    // seed ── work (HEAD: alpha.cpp, beta.cpp)
    //    └─── side (side.cpp, not on HEAD)
    REQUIRE(repo.git("commit -q -am work"));
    const std::string seed = repo.sha("HEAD~1");
    REQUIRE(repo.git("branch side HEAD~1"));
    REQUIRE(repo.git("checkout -q side"));
    repo.write("side.cpp", "int side_only = 1;\n");
    REQUIRE(repo.git("add side.cpp"));
    REQUIRE(repo.git("commit -q -m side"));
    REQUIRE(repo.git("checkout -q -"));
    // Uncommitted work is not part of the range.
    repo.write("alpha.cpp", "int uncommitted_marker = 1;\n");

    auto conversation = std::make_shared<ConversationProvider>();
    auto agent = conversation_agent(conversation);
    const auto review = review_workspace(agent, repo.root(), "commits", "side");

    REQUIRE(review.ok);
    CHECK_FALSE(review.empty);
    REQUIRE(review.range.has_value());
    CHECK(review.range->base == "side");
    // The merge base, not side's tip: a plain `git diff side` would also
    // show side.cpp as removed.
    CHECK(review.range->from == seed);
    CHECK(review.range->to == repo.sha());
    CHECK(review.range->commits == 1);
    CHECK(review.files_in_scope == 2);
    CHECK(review.files_reviewed == 2);

    const auto prompts = conversation->prompts();
    REQUIRE_FALSE(prompts.empty());
    std::string all;
    for (const auto& prompt : prompts) all += prompt;
    CHECK_THAT(all, ContainsSubstring("committed on HEAD since 'side': 1 commit from the merge base"));
    CHECK(all.find("side_only") == std::string::npos);
    CHECK(all.find("uncommitted_marker") == std::string::npos);
    CHECK(all.find("int alpha_25 = 25;") != std::string::npos);

    const auto json = render_review_json(review);
    CHECK_THAT(json, ContainsSubstring(std::format(
        R"("commits":{{"base":"side","count":1,"from":"{}","to":"{}"}},)",
        seed.substr(0, 12), repo.sha().substr(0, 12))));
}

TEST_CASE("A committed range with nothing new is empty, and a bad base is refused",
          "[review][tool][commits]") {
    GitRepo repo;
    REQUIRE(repo.ok());
    ScopedConfig config("{}");
    REQUIRE(repo.git("commit -q -am work"));
    auto conversation = std::make_shared<ConversationProvider>();
    auto agent = conversation_agent(conversation);

    const auto none = review_workspace(agent, repo.root(), "commits", "HEAD");
    CHECK(none.ok);
    CHECK(none.empty);
    REQUIRE(none.range.has_value());
    CHECK(none.range->commits == 0);
    CHECK_THAT(render_review_json(none), ContainsSubstring(R"("count":0)"));

    const auto unknown = review_workspace(agent, repo.root(), "commits", "no-such-ref");
    CHECK_FALSE(unknown.ok);
    CHECK_THAT(unknown.error, ContainsSubstring("'no-such-ref' is not a commit"));

    // Quoted for the shell, but git would still read it as an option.
    const auto option = review_workspace(agent, repo.root(), "commits", "--output=/tmp/x");
    CHECK_FALSE(option.ok);
    CHECK_THAT(option.error, ContainsSubstring("is not a git ref"));
    CHECK(conversation->prompts().empty());

    // `against` hands the reviewer the diff it collected; it must not be told
    // to go and find a merge base itself.
    repo.write("alpha.cpp", "int changed = 1;\n");
    const auto against = review_workspace(agent, repo.root(), "against", repo.sha());
    CHECK(against.ok);
    for (const auto& prompt : conversation->prompts()) {
        CHECK(prompt.find("Start by finding the merge diff") == std::string::npos);
    }
}

TEST_CASE("The review tool takes a base for committed work and refuses a muddled one",
          "[review][tool][commits]") {
    auto agent = conversation_agent(std::make_shared<ConversationProvider>());
    const auto both = core::tools::execute_review_tool(
        *agent, R"({"target":"uncommitted","base":"HEAD~2"})", {});
    CHECK_THAT(both, ContainsSubstring("not both"));
    // Strict schemas send null for every field left out.
    const auto null_base = core::tools::execute_review_tool(
        *agent, R"({"target":"staged","base":null})", {});
    CHECK(null_base.find("not both") == std::string::npos);
    CHECK(null_base.find("base must be") == std::string::npos);
    const auto number = core::tools::execute_review_tool(*agent, R"({"base":2})", {});
    CHECK_THAT(number, ContainsSubstring("base must be a string"));
    const auto blank = core::tools::execute_review_tool(*agent, R"({"base":"  "})", {});
    CHECK_THAT(blank, ContainsSubstring("base is empty"));
    const auto huge = core::tools::execute_review_tool(
        *agent, std::format(R"({{"base":"{}"}})", std::string(300, 'a')), {});
    CHECK_THAT(huge, ContainsSubstring("at most 256 bytes"));

    const auto definition = core::tools::review_tool_definition();
    CHECK_THAT(definition.input_schema, ContainsSubstring(R"("base")"));
    CHECK_THAT(definition.description, ContainsSubstring("pass `base`"));
}

TEST_CASE("/review hands what its reviewer cannot review to the conversation's model",
          "[review][commands][fallback]") {
    GitRepo repo;
    REQUIRE(repo.ok());
    ScopedConfig config(
        R"({"subagents":{"code-review":{"provider":"review-command-test-broken","model":"broken-model"}}})");
    auto broken = std::make_shared<BrokenProvider>();
    core::llm::ProviderManager::get_instance().register_provider("review-command-test-broken", broken);
    auto conversation = std::make_shared<ConversationProvider>();
    auto agent = conversation_agent(conversation);

    const std::string history = run_review_command(agent, repo.root());

    CHECK(broken->calls.load() >= 1);
    CHECK_THAT(history, ContainsSubstring(
        "ℹ  review-command-test-broken · broken-model: [Authentication required.]. "
        "Reviewing the 2 files it could not take with conversation-test · conversation-model instead."));
    CHECK_THAT(history, ContainsSubstring(
        "**Reviewed by:** review-command-test-broken · broken-model; "
        "conversation-test · conversation-model for the 2 files it could not review"));
    CHECK_THAT(history, ContainsSubstring("Guard the new value"));
    // The units the conversation's model went on to review are not failures.
    CHECK(history.find("Could not review") == std::string::npos);
    CHECK(history.find("Review failed") == std::string::npos);
}

TEST_CASE("Units a reviewer answers without a review go to the next model after its own retry",
          "[review][commands][fallback]") {
    GitRepo repo;
    REQUIRE(repo.ok());
    ScopedConfig config(
        R"({"subagents":{"code-review":{"provider":"review-prose-test","model":"prose-model"}}})");
    auto prose = std::make_shared<ProseProvider>();
    core::llm::ProviderManager::get_instance().register_provider("review-prose-test", prose);
    auto conversation = std::make_shared<ConversationProvider>();
    auto agent = conversation_agent(conversation);

    const std::string history = run_review_command(agent, repo.root());

    // Both units, each asked twice: a bad answer does not end the campaign.
    CHECK(prose->calls.load() == 4);
    CHECK_THAT(history, ContainsSubstring(
        "conversation-test · conversation-model for the 2 files it could not review"));
    CHECK_THAT(history, ContainsSubstring("Guard the new value"));
    CHECK(history.find("Could not review") == std::string::npos);
}

TEST_CASE("A merged report no longer calls the units the rerun reviewed failures",
          "[review][fallback]") {
    const FailedGroup quota{.label = "beta.cpp", .reason = "out of quota",
                            .paths = {"beta.cpp"}, .kind = UnitFailure::Provider};
    const FailedGroup failed_twice{.label = "gamma.cpp", .reason = "invalid JSON",
                                   .paths = {"gamma.cpp"}, .kind = UnitFailure::InvalidAnswer,
                                   .hedged = true};
    const FailedGroup never{.label = "delta.cpp", .reason = "not reached",
                            .paths = {"delta.cpp"}, .kind = UnitFailure::NotReached};
    ReviewRuns runs;
    runs.campaigns.push_back({.reviewer = "openai · gpt-6.1-terra", .first_choice = true});
    auto& primary = runs.campaigns.back().result;
    primary.report.groups_reviewed = 1;
    primary.report.overall_explanation = "alpha is fine." + failed_groups_sentence(2);
    primary.report.failed_groups = {quota, failed_twice};
    primary.report.warnings = {failure_warning(quota), failure_warning(failed_twice)};
    primary.unreached = {never};

    // Without a rerun every failure stands, the unreached unit included.
    const auto alone = merged_report(runs);
    CHECK(alone.failed_groups.size() == 3);
    CHECK(alone.warnings.size() == 3);
    CHECK(alone.overall_explanation == runs.campaigns.front().result.report.overall_explanation);

    runs.campaigns.push_back({.reviewer = "claude · opus"});
    runs.campaigns.back().result.report.groups_reviewed = 2;
    runs.campaigns.back().result.report.overall_explanation = "beta and delta are fine.";
    const auto merged = merged_report(runs);
    // Only the unit the rerun did not take, having failed on both, still is.
    REQUIRE(merged.failed_groups.size() == 1);
    CHECK(merged.failed_groups.front().label == "gamma.cpp");
    CHECK(merged.warnings == std::vector<std::string>{failure_warning(failed_twice)});
    CHECK(merged.groups_reviewed == 3);
    CHECK(merged.overall_explanation
          == "alpha is fine." + failed_groups_sentence(1) + " beta and delta are fine.");
}

TEST_CASE("A stop between the reviewer and its fallback is an interruption",
          "[review][tool][fallback]") {
    GitRepo repo;
    REQUIRE(repo.ok());
    ScopedConfig config(
        R"({"subagents":{"code-review":{"provider":"review-stop-test-broken","model":"broken-model"}}})");
    core::llm::ProviderManager::get_instance().register_provider(
        "review-stop-test-broken", std::make_shared<BrokenProvider>());
    auto conversation = std::make_shared<ConversationProvider>();
    auto agent = conversation_agent(conversation);

    // Esc lands just as the configured reviewer's campaign ends.
    std::atomic_bool stop{false};
    const auto review = review_workspace(
        agent, repo.root(), "uncommitted", {},
        [&](const Progress& progress) {
            if (progress.phase == ProgressPhase::Finished) stop.store(true);
        },
        [&] { return stop.load(); });

    CHECK_FALSE(review.ok);
    CHECK(review.error == "review was interrupted");
    CHECK(conversation->prompts().empty());
    CHECK_FALSE(review.failed_groups.empty());
    CHECK(review.findings.incomplete);
}

TEST_CASE("/review lists every reason when neither reviewer could review anything",
          "[review][commands][fallback]") {
    GitRepo repo;
    REQUIRE(repo.ok());
    ScopedConfig config(
        R"({"subagents":{"code-review":{"provider":"review-both-test-broken","model":"broken-model"}}})");
    core::llm::ProviderManager::get_instance().register_provider(
        "review-both-test-broken", std::make_shared<BrokenProvider>());
    auto agent = conversation_agent(std::make_shared<BrokenProvider>());

    const std::string history = run_review_command(agent, repo.root());

    CHECK_THAT(history, ContainsSubstring("✗  Review failed: "));
    CHECK_THAT(history, ContainsSubstring("   - Could not review alpha.cpp: "));
    CHECK_THAT(history, ContainsSubstring("   - Could not review beta.cpp: "));
}

// ── Hedging a quiet unit ───────────────────────────────────────────────────

namespace {

constexpr std::string_view kFindingOnAlpha =
    R"({"findings":[{"title":"Guard the new value","body":"It is never checked.","severity":"high","category":"bug","confidence_score":0.9,"code_location":{"absolute_file_path":"alpha.cpp","line_range":{"start":2,"end":2}}}],"overall_correctness":"patch is incorrect","overall_explanation":"bug","overall_confidence_score":0.9})";

// A quiet turn that answers (or fails) at a set time unless abandoned first.
class ScriptedPending final : public PendingTurn {
public:
    struct State {
        std::atomic_bool abandoned{false};
        std::chrono::steady_clock::time_point ready_at;
        std::string text;
        std::string error;
        int tools_run = 0;
    };

    explicit ScriptedPending(std::shared_ptr<State> state) : state_(std::move(state)) {}

    std::optional<TurnRunner::Response> wait_for(std::chrono::milliseconds timeout) override {
        const auto until = std::chrono::steady_clock::now() + timeout;
        for (;;) {
            if (state_->abandoned.load()) {
                TurnRunner::Response stopped;
                stopped.interrupted = true;
                return stopped;
            }
            if (std::chrono::steady_clock::now() >= state_->ready_at) {
                TurnRunner::Response response;
                response.text = state_->text;
                response.error = state_->error;
                response.tools_run = state_->tools_run;
                return response;
            }
            if (std::chrono::steady_clock::now() >= until) return std::nullopt;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }

    void abandon() override { state_->abandoned.store(true); }

private:
    std::shared_ptr<State> state_;
};

// Goes quiet on alpha.cpp, handing back a ScriptedPending; answers the rest.
class QuietRunner final : public TurnRunner {
public:
    explicit QuietRunner(std::shared_ptr<ScriptedPending::State> pending)
        : pending_(std::move(pending)) {}

    Response run(const Request& request) override {
        Response response;
        if (reviews_file(request, "alpha.cpp") && !request.continue_conversation
            && request.prompt.find("Before this review is reported") == std::string::npos) {
            response.timed_out = true;
            response.error = "the reviewer stopped responding for 120 s";
            response.pending = std::make_shared<ScriptedPending>(pending_);
            return response;
        }
        response.text = std::string(kCleanReview);
        return response;
    }

    [[nodiscard]] std::unique_ptr<TurnRunner> fork_for_parallel_request() const override {
        return std::make_unique<QuietRunner>(pending_);
    }

private:
    std::shared_ptr<ScriptedPending::State> pending_;
};

// The hedge: answers after `delay`, or reports a stop as soon as asked to.
class HedgeRunner final : public TurnRunner {
public:
    struct State {
        std::atomic<int> runs{0};
        std::atomic_bool saw_stop{false};
        std::chrono::milliseconds delay{50};
        std::string text = std::string(kFindingOnAlpha);
        std::string error;
        int tools_run = 1;
        std::string verdict;
    };

    HedgeRunner(std::shared_ptr<State> state, std::function<bool()> stop)
        : state_(std::move(state)), stop_(std::move(stop)) {}

    Response run(const Request& request) override {
        state_->runs.fetch_add(1);
        Response response;
        if (request.prompt.find("Before this review is reported") != std::string::npos) {
            // A verification turn on the winning hedge: it must not be
            // stopped as if the hedge had lost.
            for (int i = 0; i < 20; ++i) {
                if (stop_ && stop_()) {
                    state_->saw_stop.store(true);
                    response.interrupted = true;
                    return response;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            response.text = state_->verdict;
            response.tools_run = 1;
            return response;
        }
        const auto until = std::chrono::steady_clock::now() + state_->delay;
        while (std::chrono::steady_clock::now() < until) {
            if (stop_ && stop_()) {
                state_->saw_stop.store(true);
                response.interrupted = true;
                return response;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        response.text = state_->text;
        response.error = state_->error;
        response.tools_run = state_->tools_run;
        return response;
    }

private:
    std::shared_ptr<State> state_;
    std::function<bool()> stop_;
};

[[nodiscard]] auto hedge_with(const std::shared_ptr<HedgeRunner::State>& state) {
    return [state](std::function<bool()> stop) -> std::unique_ptr<TurnRunner> {
        return std::make_unique<HedgeRunner>(state, std::move(stop));
    };
}

[[nodiscard]] std::shared_ptr<ScriptedPending::State> pending_ready_in(
    std::chrono::milliseconds delay, std::string text = std::string(kCleanReview)) {
    auto state = std::make_shared<ScriptedPending::State>();
    state->ready_at = std::chrono::steady_clock::now() + delay;
    state->text = std::move(text);
    return state;
}

} // namespace

TEST_CASE("A quiet unit goes to the hedge when the hedge answers first",
          "[review][engine][hedge]") {
    auto pending = pending_ready_in(std::chrono::seconds(30));
    auto hedge = std::make_shared<HedgeRunner::State>();
    Engine engine({
        .runner = std::make_unique<QuietRunner>(pending),
        .max_parallel_groups = 1,
        .summarize = false,
        .make_hedge_runner = hedge_with(hedge),
        .hedge_label = "openai · gpt-test",
    });
    CampaignInput input;
    input.snapshot.patch = isolated_files_patch({"alpha.cpp", "beta.cpp"});

    const auto started = std::chrono::steady_clock::now();
    const auto result = engine.run(input);

    CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds(10));
    CHECK(result.error.empty());
    CHECK(result.report.failed_groups.empty());
    CHECK(result.files_reviewed == 2);
    CHECK(result.hedged_files == 1);
    CHECK_THAT(result.hedge_reason, ContainsSubstring("openai · gpt-test"));
    CHECK_THAT(result.hedge_reason, ContainsSubstring("stopped responding"));
    REQUIRE(result.report.findings.size() == 1);
    CHECK(result.report.findings.front().title == "Guard the new value");
    // The quiet turn's answer is no longer wanted.
    CHECK(pending->abandoned.load());
    CHECK(hedge->runs.load() == 1);
}

TEST_CASE("A quiet turn that answers first keeps its unit and stops the hedge",
          "[review][engine][hedge]") {
    // The shape of the lost review: the answer came 5 s after the limit.
    auto pending = pending_ready_in(std::chrono::milliseconds(100), std::string(kFindingOnAlpha));
    pending->tools_run = 2;
    auto hedge = std::make_shared<HedgeRunner::State>();
    hedge->delay = std::chrono::seconds(30);
    Engine engine({
        .runner = std::make_unique<QuietRunner>(pending),
        .max_parallel_groups = 1,
        .summarize = false,
        .make_hedge_runner = hedge_with(hedge),
    });
    CampaignInput input;
    input.snapshot.patch = isolated_files_patch({"alpha.cpp"});

    const auto started = std::chrono::steady_clock::now();
    const auto result = engine.run(input);

    CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds(10));
    CHECK(result.report.failed_groups.empty());
    CHECK(result.files_reviewed == 1);
    CHECK(result.hedged_files == 0);
    REQUIRE(result.report.findings.size() == 1);
    CHECK(result.report.findings.front().title == "Guard the new value");
    CHECK(hedge->saw_stop.load());
    CHECK_FALSE(pending->abandoned.load());
}

TEST_CASE("A unit both reviewers fail is reported once, marked as already hedged",
          "[review][engine][hedge]") {
    auto pending = pending_ready_in(std::chrono::milliseconds(20));
    pending->text.clear();
    pending->error = "provider returned an error";
    auto hedge = std::make_shared<HedgeRunner::State>();
    hedge->text.clear();
    hedge->error = "You've hit your usage limit.";
    Engine engine({
        .runner = std::make_unique<QuietRunner>(pending),
        .max_parallel_groups = 1,
        .summarize = false,
        // The hedge's provider failure is not the configured reviewer's, so
        // the campaign keeps dispatching to it.
        .stop_after_provider_failure = true,
        .make_hedge_runner = hedge_with(hedge),
    });
    CampaignInput input;
    input.snapshot.patch = isolated_files_patch({"alpha.cpp", "beta.cpp"});

    const auto result = engine.run(input);

    CHECK(result.files_reviewed == 1);
    REQUIRE(result.report.failed_groups.size() == 1);
    const auto& failed = result.report.failed_groups.front();
    CHECK(failed.paths == std::vector<std::string>{"alpha.cpp"});
    CHECK(failed.hedged);
    CHECK(failed.kind == UnitFailure::Provider);
    CHECK_THAT(failed.reason, ContainsSubstring("usage limit"));
    CHECK(result.unreached.empty());
}

TEST_CASE("A hedge that answered stays usable for the unit's verification turn",
          "[review][engine][hedge][verify]") {
    auto pending = pending_ready_in(std::chrono::seconds(30));
    auto hedge = std::make_shared<HedgeRunner::State>();
    hedge->tools_run = 0;  // raised without reading code: it gets checked
    hedge->verdict =
        R"({"verdicts":[{"index":1,"verdict":"refuted","reason":"beta.cpp:4 checks the value first."}]})";
    Engine engine({
        .runner = std::make_unique<QuietRunner>(pending),
        .max_parallel_groups = 1,
        .summarize = false,
        .make_hedge_runner = hedge_with(hedge),
    });
    CampaignInput input;
    input.snapshot.patch = isolated_files_patch({"alpha.cpp"});

    const auto result = engine.run(input);

    CHECK_FALSE(result.interrupted);
    CHECK_FALSE(hedge->saw_stop.load());
    CHECK(hedge->runs.load() == 2);
    CHECK(result.files_reviewed == 1);
    CHECK(result.report.findings.empty());
}

TEST_CASE("Without a hedge a quiet unit fails as a timeout and its turn is stopped",
          "[review][engine][hedge]") {
    auto pending = pending_ready_in(std::chrono::seconds(30));
    Engine engine({
        .runner = std::make_unique<QuietRunner>(pending),
        .max_parallel_groups = 1,
        .summarize = false,
    });
    CampaignInput input;
    input.snapshot.patch = isolated_files_patch({"alpha.cpp", "beta.cpp"});

    const auto result = engine.run(input);

    REQUIRE(result.report.failed_groups.size() == 1);
    CHECK(result.report.failed_groups.front().kind == UnitFailure::Timeout);
    CHECK_FALSE(result.report.failed_groups.front().hedged);
    CHECK(pending->abandoned.load());
}

// ── Checking blocking findings ─────────────────────────────────────────────

namespace {

// Reports one blocking finding on alpha.cpp without tools, then answers the
// verification turn with `verdict`.
class BlockingThenVerdictRunner final : public TurnRunner {
public:
    std::vector<Request> requests;
    std::string verdict;
    int review_tools_run = 0;
    int verify_tools_run = 2;

    Response run(const Request& request) override {
        requests.push_back(request);
        Response response;
        if (request.prompt.find("Before this review is reported") != std::string::npos) {
            response.text = verdict;
            response.tools_run = verify_tools_run;
            return response;
        }
        response.text = std::string(kFindingOnAlpha);
        response.tools_run = review_tools_run;
        return response;
    }
};

} // namespace

TEST_CASE("A blocking finding raised without reading code is checked, and dropped when refuted",
          "[review][engine][verify]") {
    auto runner = std::make_unique<BlockingThenVerdictRunner>();
    runner->verdict =
        R"({"verdicts":[{"index":1,"verdict":"refuted","reason":"alpha.cpp:2 is guarded by the caller at beta.cpp:9."}]})";
    auto* view = runner.get();
    Engine engine({.runner = std::move(runner), .summarize = false});
    CampaignInput input;
    input.snapshot.patch = isolated_files_patch({"alpha.cpp"});

    const auto result = engine.run(input);

    REQUIRE(view->requests.size() == 2);
    const auto& check = view->requests[1];
    CHECK(check.continue_conversation);
    CHECK(check.allowed_tools.size() == 3);
    CHECK_THAT(check.prompt, ContainsSubstring("[1] Guard the new value"));
    CHECK(result.report.findings.empty());
    CHECK(result.files_reviewed == 1);
    REQUIRE_FALSE(result.report.warnings.empty());
    CHECK_THAT(result.report.warnings.back(), ContainsSubstring("Guard the new value"));
    CHECK_THAT(result.report.warnings.back(), ContainsSubstring("guarded by the caller"));
}

TEST_CASE("A confirmed or unreadable verdict leaves the blocking finding standing",
          "[review][engine][verify]") {
    for (const std::string& verdict : {
             std::string(R"({"verdicts":[{"index":1,"verdict":"confirmed","reason":"no guard anywhere"}]})"),
             std::string("I could not decide."),
             std::string(R"({"verdicts":[{"index":7,"verdict":"refuted","reason":"wrong index"}]})"),
         }) {
        auto runner = std::make_unique<BlockingThenVerdictRunner>();
        runner->verdict = verdict;
        Engine engine({.runner = std::move(runner), .summarize = false});
        CampaignInput input;
        input.snapshot.patch = isolated_files_patch({"alpha.cpp"});

        const auto result = engine.run(input);

        REQUIRE(result.report.findings.size() == 1);
        CHECK(result.report.findings.front().title == "Guard the new value");
    }
}

TEST_CASE("A refutation reached without reading code drops nothing", "[review][engine][verify]") {
    auto runner = std::make_unique<BlockingThenVerdictRunner>();
    runner->verdict =
        R"({"verdicts":[{"index":1,"verdict":"refuted","reason":"looks fine to me"}]})";
    runner->verify_tools_run = 0;
    Engine engine({.runner = std::move(runner), .summarize = false});
    CampaignInput input;
    input.snapshot.patch = isolated_files_patch({"alpha.cpp"});

    const auto result = engine.run(input);

    REQUIRE(result.report.findings.size() == 1);
}

TEST_CASE("Staged or committed work is not checked against the files on disk",
          "[review][engine][verify]") {
    auto runner = std::make_unique<BlockingThenVerdictRunner>();
    runner->verdict =
        R"({"verdicts":[{"index":1,"verdict":"refuted","reason":"fixed on disk"}]})";
    auto* view = runner.get();
    Engine engine({.runner = std::move(runner), .summarize = false});
    CampaignInput input;
    input.snapshot.patch = isolated_files_patch({"alpha.cpp"});
    input.worktree_is_reviewed = false;

    const auto result = engine.run(input);

    CHECK(view->requests.size() == 1);
    REQUIRE(result.report.findings.size() == 1);
}

TEST_CASE("A blocking finding the review turn already checked in code is not checked again",
          "[review][engine][verify]") {
    auto runner = std::make_unique<BlockingThenVerdictRunner>();
    runner->review_tools_run = 1;
    auto* view = runner.get();
    Engine engine({.runner = std::move(runner), .summarize = false});
    CampaignInput input;
    input.snapshot.patch = isolated_files_patch({"alpha.cpp"});

    const auto result = engine.run(input);

    CHECK(view->requests.size() == 1);
    CHECK(result.report.findings.size() == 1);
}

TEST_CASE("Verdicts are parsed by index, and anything else is not a verdict", "[review][verify]") {
    const auto parsed = parse_verdicts(
        R"(Here: {"verdicts":[{"index":2,"verdict":"Refuted","reason":" x "},{"index":0,"verdict":"refuted"},{"index":1,"verdict":"maybe"},{"index":1,"verdict":"confirmed"}]})");
    REQUIRE(parsed.has_value());
    REQUIRE(parsed->size() == 2);
    CHECK(parsed->at(0).index == 2);
    CHECK(parsed->at(0).refuted);
    CHECK(parsed->at(0).reason == "x");
    CHECK(parsed->at(1).index == 1);
    CHECK_FALSE(parsed->at(1).refuted);
    CHECK_FALSE(parse_verdicts(kCleanReview).has_value());
    CHECK_FALSE(parse_verdicts("no").has_value());
    // An index is a whole number; 1.5 does not name finding 1.
    const auto fractional = parse_verdicts(R"({"verdicts":[{"index":1.5,"verdict":"refuted"}]})");
    REQUIRE(fractional.has_value());
    CHECK(fractional->empty());
}

TEST_CASE("A finding the verification answer both confirms and refutes stays",
          "[review][engine][verify]") {
    auto runner = std::make_unique<BlockingThenVerdictRunner>();
    runner->verdict =
        R"({"verdicts":[{"index":1,"verdict":"refuted","reason":"x"},{"index":1,"verdict":"confirmed","reason":"y"}]})";
    Engine engine({.runner = std::move(runner), .summarize = false});
    CampaignInput input;
    input.snapshot.patch = isolated_files_patch({"alpha.cpp"});

    const auto result = engine.run(input);

    REQUIRE(result.report.findings.size() == 1);
}

// ── A header reviewed with its source ──────────────────────────────────────

TEST_CASE("A header is reviewed with the source that includes it and is named for it",
          "[review][plan]") {
    const auto root = std::filesystem::weakly_canonical(std::filesystem::temp_directory_path())
        / std::format("filo_review_headers_{}",
                      std::chrono::steady_clock::now().time_since_epoch().count());
    std::filesystem::create_directories(root / "src/core/review");
    std::ofstream(root / "src/core/review/TurnRunners.cpp")
        << "#include \"TurnRunner.hpp\"\n#include \"Types.hpp\"\n#include <vector>\nint x;\n";
    std::ofstream(root / "src/core/review/Engine.cpp")
        << "# include \"TurnRunner.hpp\"\n#include \"Types.hpp\"\nint y;\n";

    std::string patch;
    for (const auto* name : {"src/core/review/TurnRunner.hpp", "src/core/review/TurnRunners.cpp",
                             "src/core/review/Types.hpp", "src/core/review/Engine.cpp"}) {
        patch += std::format("diff --git a/{0} b/{0}\n--- a/{0}\n+++ b/{0}\n@@ -1,1 +1,30 @@\n", name);
        for (int i = 0; i < 30; ++i) patch += std::format("+int v{} = {};\n", i, i);
    }
    const auto files = parse_unified_diff(patch);
    REQUIRE(files.size() == 4);
    std::error_code ec_ignored;

    const auto joined = header_families(files, root.string());
    // TurnRunner.hpp goes with TurnRunners.cpp, not with Engine.cpp, which
    // includes it too; Types.hpp, which everything includes, stays apart.
    REQUIRE(joined.size() == 1);
    CHECK(joined.at("src/core/review/TurnRunner.hpp") == file_family_key("src/core/review/TurnRunners.cpp"));

    const auto plan = plan_review(files, {}, joined);
    const auto together = std::ranges::find_if(plan.groups, [](const ReviewGroup& group) {
        return group.files.size() == 2
            && join_group_paths(group).find("TurnRunner.hpp") != std::string::npos
            && join_group_paths(group).find("TurnRunners.cpp") != std::string::npos;
    });
    CHECK(together != plan.groups.end());
    // Without the source on disk nothing is joined.
    CHECK(header_families(files, (root / "missing").string()).empty());

    // A quoted include that names an unchanged header beside its includer
    // is that header, not a changed one of the same name elsewhere.
    std::filesystem::create_directories(root / "other");
    std::ofstream(root / "src/core/review/Widget.hpp") << "#pragma once\n";
    std::ofstream(root / "src/core/review/WidgetImpl.cpp") << "#include \"Widget.hpp\"\n";
    std::string widget_patch;
    for (const auto* name : {"other/Widget.hpp", "src/core/review/WidgetImpl.cpp"}) {
        widget_patch += std::format("diff --git a/{0} b/{0}\n--- a/{0}\n+++ b/{0}\n@@ -1,1 +1,2 @@\n+a\n+b\n", name);
    }
    CHECK(header_families(parse_unified_diff(widget_patch), root.string()).empty());
    // ... also when the changed header's own path is spelled the same way.
    std::ofstream(root / "Widget.hpp") << "#pragma once\n";
    std::ofstream(root / "src/core/review/Widgets.cpp") << "#include \"Widget.hpp\"\n";
    std::string root_widget_patch;
    for (const auto* name : {"Widget.hpp", "src/core/review/Widgets.cpp"}) {
        root_widget_patch += std::format("diff --git a/{0} b/{0}\n--- a/{0}\n+++ b/{0}\n@@ -1,1 +1,2 @@\n+a\n+b\n", name);
    }
    CHECK(header_families(parse_unified_diff(root_widget_patch), root.string()).empty());

    // A changed source linked to a file outside the worktree is not read.
    const auto outside = root.parent_path() / (root.filename().string() + "_outside.cpp");
    std::ofstream(outside) << "#include \"TurnRunner.hpp\"\n";
    std::filesystem::create_symlink(outside, root / "src/core/review/TurnRunners_out.cpp");
    std::string out_patch;
    for (const auto* name : {"src/core/review/TurnRunner.hpp", "src/core/review/TurnRunners_out.cpp"}) {
        out_patch += std::format("diff --git a/{0} b/{0}\n--- a/{0}\n+++ b/{0}\n@@ -1,1 +1,2 @@\n+a\n+b\n", name);
    }
    CHECK(header_families(parse_unified_diff(out_patch), root.string()).empty());
    std::filesystem::remove(outside, ec_ignored);

    // A changed source that is a link to a FIFO is not read (reading would
    // block planning), and one pointing outside the worktree is not either.
    const auto fifo = root / "pipe";
    REQUIRE(::mkfifo(fifo.c_str(), 0600) == 0);
    std::filesystem::create_symlink(fifo, root / "src/core/review/TurnRunners_link.cpp");
    std::string link_patch;
    for (const auto* name : {"src/core/review/TurnRunner.hpp", "src/core/review/TurnRunners_link.cpp"}) {
        link_patch += std::format("diff --git a/{0} b/{0}\n--- a/{0}\n+++ b/{0}\n@@ -1,1 +1,2 @@\n+a\n+b\n", name);
    }
    // Bounded, so a regression fails here instead of hanging the suite: a
    // writer opened after the deadline releases a reader stuck on the FIFO.
    auto probe = std::make_shared<std::promise<bool>>();
    auto probed = probe->get_future();
    std::thread prober([probe, files = parse_unified_diff(link_patch), root_text = root.string()] {
        probe->set_value(header_families(files, root_text).empty());
    });
    const bool finished = probed.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    CHECK(finished);
    if (!finished) {
        const int writer = ::open(fifo.c_str(), O_WRONLY | O_NONBLOCK);
        if (writer >= 0) ::close(writer);
    }
    prober.join();
    CHECK(probed.get());

    std::filesystem::remove_all(root, ec_ignored);
}

// ── The reviewer's own conversation ────────────────────────────────────────

TEST_CASE("A review agent opens on the review system prompt and continues its own conversation",
          "[review][engine][prompt]") {
    ScopedConfig config("{}");
    auto conversation = std::make_shared<ConversationProvider>();
    auto session = conversation_agent(conversation);
    auto reviewer = make_review_agent(*session, conversation_reviewer(*session));
    REQUIRE(reviewer);
    AgentTurnRunner runner(reviewer);

    const auto refused = runner.run(TurnRunner::Request{
        .prompt = "second",
        .continue_conversation = true,
    });
    CHECK_FALSE(refused.error.empty());
    CHECK(conversation->prompts().empty());

    const auto first = runner.run(TurnRunner::Request{.prompt = "first unit"});
    REQUIRE(first.error.empty());
    const auto second = runner.run(TurnRunner::Request{
        .prompt = "now the review",
        .continue_conversation = true,
    });
    REQUIRE(second.error.empty());

    std::vector<core::llm::ChatRequest> requests;
    {
        std::lock_guard lock(conversation->mutex);
        requests = conversation->requests;
    }
    REQUIRE(requests.size() == 2);
    for (const auto& request : requests) {
        REQUIRE_FALSE(request.messages.empty());
        CHECK(request.messages.front().role == "system");
        CHECK(request.messages.front().content.starts_with(review_system_prompt()));
        CHECK(request.effort == kReviewEffort);
    }
    // No agent doctrine, no project instructions or memories.
    CHECK(requests[0].messages.front().content.find("[Working rules]") == std::string::npos);
    const auto& continued = requests[1].messages;
    REQUIRE(continued.size() >= 4);
    CHECK(continued[continued.size() - 3].content == "first unit");
    CHECK(continued[continued.size() - 2].role == "assistant");
    CHECK(continued.back().content == "now the review");
    // A fresh turn starts over.
    const auto third = runner.run(TurnRunner::Request{.prompt = "another unit"});
    REQUIRE(third.error.empty());
    std::lock_guard lock(conversation->mutex);
    REQUIRE(conversation->requests.size() == 3);
    CHECK(conversation->requests[2].messages.back().content == "another unit");
    CHECK(std::ranges::none_of(conversation->requests[2].messages, [](const core::llm::Message& m) {
        return m.content == "first unit";
    }));
}

// ── AgentTurnRunner ────────────────────────────────────────────────────────

TEST_CASE("AgentTurnRunner gives up on a silent turn without calling it a user stop",
          "[review][engine][timeout]") {
    auto agent = conversation_agent(std::make_shared<SilentProvider>());
    AgentTurnRunner runner(agent, {}, TurnTimeouts{
        .idle = std::chrono::milliseconds(300),
        .hard_cap = std::chrono::seconds(30),
    });

    const auto started = std::chrono::steady_clock::now();
    const auto response = runner.run(TurnRunner::Request{.prompt = "review this"});
    const auto took = std::chrono::steady_clock::now() - started;

    CHECK(response.timed_out);
    CHECK_FALSE(response.interrupted);
    CHECK_THAT(response.error, ContainsSubstring("stopped responding"));
    CHECK(took < std::chrono::seconds(8));
}

TEST_CASE("AgentTurnRunner keeps a turn that is still streaming past the idle limit",
          "[review][engine][timeout]") {
    auto agent = conversation_agent(std::make_shared<SlowStreamingProvider>());
    AgentTurnRunner runner(agent, {}, TurnTimeouts{
        .idle = std::chrono::milliseconds(350),
        .hard_cap = std::chrono::seconds(30),
    });

    const auto response = runner.run(TurnRunner::Request{.prompt = "review this"});

    CHECK_FALSE(response.timed_out);
    CHECK_FALSE(response.interrupted);
    CHECK(response.error.empty());
    CHECK(parse_review_json(response.text).has_value());
}

namespace {

// Says nothing until the test releases it, then answers: a turn that goes
// quiet and still answers. A cancel ends it with no answer.
class LateProvider final : public core::llm::LLMProvider {
public:
    void stream_response(const core::llm::ChatRequest&,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        {
            std::unique_lock lock(mutex_);
            cv_.wait_for(lock, std::chrono::seconds(30), [this] { return cancelled_ || released_; });
            if (!released_) {
                lock.unlock();
                callback(core::llm::StreamChunk::make_final());
                return;
            }
        }
        callback(core::llm::StreamChunk::make_content(std::string(kCleanReview)));
        callback(core::llm::StreamChunk::make_final());
    }

    void cancel() override {
        {
            std::lock_guard lock(mutex_);
            cancelled_ = true;
        }
        cv_.notify_all();
    }

    void release() {
        {
            std::lock_guard lock(mutex_);
            released_ = true;
        }
        cv_.notify_all();
    }

    [[nodiscard]] bool cancelled() {
        std::lock_guard lock(mutex_);
        return cancelled_;
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    bool cancelled_ = false;
    bool released_ = false;
};

} // namespace

TEST_CASE("AgentTurnRunner leaves a quiet turn running, and its late answer arrives",
          "[review][engine][timeout][hedge]") {
    auto provider = std::make_shared<LateProvider>();
    auto agent = conversation_agent(provider);
    AgentTurnRunner runner(agent, {}, TurnTimeouts{
        .idle = std::chrono::milliseconds(200),
        .hard_cap = std::chrono::seconds(30),
    });

    auto response = runner.run(TurnRunner::Request{.prompt = "review this"});

    CHECK(response.timed_out);
    REQUIRE(response.pending);
    CHECK_FALSE(provider->cancelled());
    CHECK_FALSE(response.pending->wait_for(std::chrono::milliseconds(50)).has_value());
    provider->release();
    const auto late = response.pending->wait_for(std::chrono::seconds(10));
    REQUIRE(late.has_value());
    CHECK(late->error.empty());
    CHECK_FALSE(late->interrupted);
    CHECK(parse_review_json(late->text).has_value());
}

TEST_CASE("Dropping a quiet turn's handle stops it", "[review][engine][timeout][hedge]") {
    auto provider = std::make_shared<LateProvider>();
    auto agent = conversation_agent(provider);
    {
        AgentTurnRunner runner(agent, {}, TurnTimeouts{
            .idle = std::chrono::milliseconds(200),
            .hard_cap = std::chrono::seconds(30),
        });

        auto response = runner.run(TurnRunner::Request{.prompt = "review this"});
        REQUIRE(response.pending);
        response.pending.reset();
        CHECK(provider->cancelled());
    }
    // The runner waited for the stopped turn to end: no detached thread still
    // holds the agent. One that did once outlived the test and crashed the
    // process on exit, after every assertion had passed.
    CHECK(agent.use_count() == 1);
}

TEST_CASE("Discarding a runner stops the quiet turn it handed back",
          "[review][engine][timeout][hedge]") {
    auto provider = std::make_shared<LateProvider>();
    auto agent = conversation_agent(provider);
    std::shared_ptr<PendingTurn> pending;
    {
        AgentTurnRunner runner(agent, {}, TurnTimeouts{
            .idle = std::chrono::milliseconds(200),
            .hard_cap = std::chrono::seconds(30),
        });
        auto response = runner.run(TurnRunner::Request{.prompt = "review this"});
        pending = std::move(response.pending);
        REQUIRE(pending);
        CHECK_FALSE(provider->cancelled());
    }

    CHECK(provider->cancelled());
    // Ended by the time the runner was gone, so its outcome needs no wait.
    const auto outcome = pending->wait_for(std::chrono::milliseconds(0));
    REQUIRE(outcome.has_value());
    INFO(outcome->text);
    CHECK(outcome->interrupted);
}

namespace {

// Calls a tool, then goes quiet on the next step until the test releases it.
// The agent runs that step on its own tool thread: the turn is still running
// long after the thread that called send_message has left it.
class ToolThenLateProvider final : public core::llm::LLMProvider {
public:
    void stream_response(const core::llm::ChatRequest&,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        if (calls_.fetch_add(1) == 0) {
            callback(core::llm::StreamChunk::make_tools({{
                .id = "call_1",
                .type = "function",
                .function = {.name = std::string(core::tools::names::kFileSearch),
                             .arguments = R"({"pattern":"*.no-such-extension"})"},
            }}));
            callback(core::llm::StreamChunk::make_final());
            return;
        }
        {
            std::unique_lock lock(mutex_);
            cv_.wait_for(lock, std::chrono::seconds(30), [this] { return cancelled_ || released_; });
            if (!released_) {
                lock.unlock();
                callback(core::llm::StreamChunk::make_final());
                return;
            }
        }
        callback(core::llm::StreamChunk::make_content(std::string(kCleanReview)));
        callback(core::llm::StreamChunk::make_final());
    }

    void cancel() override {
        {
            std::lock_guard lock(mutex_);
            cancelled_ = true;
        }
        cv_.notify_all();
    }

    void release() {
        {
            std::lock_guard lock(mutex_);
            released_ = true;
        }
        cv_.notify_all();
    }

private:
    std::atomic<int> calls_{0};
    std::mutex mutex_;
    std::condition_variable cv_;
    bool cancelled_ = false;
    bool released_ = false;
};

} // namespace

TEST_CASE("A runner starts its next turn only after a quiet tool turn has ended",
          "[review][engine][timeout][hedge]") {
    auto provider = std::make_shared<ToolThenLateProvider>();
    auto agent = conversation_agent(provider);
    AgentTurnRunner runner(agent, {}, TurnTimeouts{
        .idle = std::chrono::milliseconds(400),
        .hard_cap = std::chrono::seconds(30),
    });

    auto first = runner.run(TurnRunner::Request{
        .prompt = "review this",
        .json_object = false,
        .allowed_tools = {std::string(core::tools::names::kFileSearch)},
    });
    REQUIRE(first.pending);
    CHECK(agent->turn_in_progress());

    // The quiet turn answers while the next one is already waiting to start.
    // Starting it as soon as the first turn's thread had left send_message
    // collided with the turn still running on the agent's tool thread.
    std::jthread release([&provider] {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        provider->release();
    });
    const auto second = runner.run(TurnRunner::Request{.prompt = "review this"});

    CHECK(second.error.empty());
    CHECK(parse_review_json(second.text).has_value());
    const auto late = first.pending->wait_for(std::chrono::seconds(5));
    REQUIRE(late.has_value());
    CHECK(parse_review_json(late->text).has_value());
}
