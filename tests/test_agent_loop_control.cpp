#include "core/llm/ToolDeclarations.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "TestSessionContext.hpp"
#include "WorkerCompletionSupport.hpp"
#include "core/agent/Agent.hpp"
#include "core/agent/RepositoryContextMessage.hpp"
#include "core/changes/TurnChangeTracker.hpp"
#include "core/scm/GitWorkspaceCoordinator.hpp"
#include "core/context/PromptFramingFactory.hpp"
#include "core/context/SessionContext.hpp"
#include "core/commands/CommandExecutor.hpp"
#include "core/commands/GoalExecutor.hpp"
#include "core/utils/DetachedWorkTracker.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/llm/Models.hpp"
#include "core/llm/transport/StreamResilience.hpp"
#include "core/llm/protocols/AnthropicProtocol.hpp"
#include "core/llm/protocols/ClaudeProtocol.hpp"
#include "core/memory/MemoryStore.hpp"
#include "core/memory/MemorySystem.hpp"
#include "core/memory/ToolRecoveryMemory.hpp"
#include "core/session/ExecutionJournal.hpp"
#include "core/session/SessionStore.hpp"
#include "core/tools/ShellTool.hpp"
#include "core/tools/Tool.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/tools/ToolNames.hpp"
#include "core/tools/MemoryTool.hpp"
#include "core/tools/ReadTool.hpp"
#include "core/tools/TaskTool.hpp"
#include "core/tools/VerificationTool.hpp"
#include "core/tools/WriteFileTool.hpp"
#include "core/utils/Base64.hpp"

#include <algorithm>
#include <filesystem>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <format>
#include <fstream>
#include <future>
#include <iterator>
#include <mutex>
#include <ranges>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr std::string_view kLoopToolName = "test_loop_control_noop";

class ScopedCurrentPath {
public:
    explicit ScopedCurrentPath(std::filesystem::path target)
        : old_path_(std::filesystem::current_path()) {
        std::filesystem::current_path(std::move(target));
    }

    ~ScopedCurrentPath() {
        std::error_code ec;
        std::filesystem::current_path(old_path_, ec);
    }

private:
    std::filesystem::path old_path_;
};

class TempDir {
public:
    explicit TempDir(std::filesystem::path path)
        : path_(std::move(path)) {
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

class NamedNoopTool final : public core::tools::Tool {
public:
    explicit NamedNoopTool(std::string name, bool destructive = false)
        : name_(std::move(name)), destructive_(destructive) {}

    [[nodiscard]] core::tools::ToolDefinition get_definition() const override {
        return {
            .name = name_,
            .title = "Named No-op",
            .description = "No-op tool used for request filtering tests.",
            .parameters = {},
            .annotations = {
                .read_only_hint = !destructive_,
                .destructive_hint = destructive_,
                .idempotent_hint = true,
            },
        };
    }

    [[nodiscard]] std::string execute(
        const std::string&,
        const core::context::SessionContext&) override {
        return R"({"ok":true})";
    }

private:
    std::string name_;
    bool destructive_;
};

class NoopLoopTool final : public core::tools::Tool {
public:
    [[nodiscard]] core::tools::ToolDefinition get_definition() const override {
        return {
            .name = std::string(kLoopToolName),
            .title = "Loop Control No-op",
            .description = "No-op tool used for loop-control tests.",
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
        return R"({"ok":true})";
    }
};

class CountingTool final : public core::tools::Tool {
public:
    explicit CountingTool(std::string name)
        : name_(std::move(name)) {}

    [[nodiscard]] core::tools::ToolDefinition get_definition() const override {
        return {
            .name = name_,
            .title = name_,  // titles are unique among registered tools
            .description = "Records executions for failed-turn safety tests.",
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
        executions_.fetch_add(1, std::memory_order_acq_rel);
        return R"({"ok":true})";
    }

    [[nodiscard]] int execution_count() const noexcept {
        return executions_.load(std::memory_order_acquire);
    }

private:
    std::string name_;
    std::atomic<int> executions_{0};
};

class ToolThenErrorProvider final : public core::llm::LLMProvider {
public:
    explicit ToolThenErrorProvider(std::string tool_name)
        : tool_name_(std::move(tool_name)) {}

    void stream_response(
        const core::llm::ChatRequest&,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        calls_.fetch_add(1, std::memory_order_acq_rel);

        core::llm::ToolCall tool_call;
        tool_call.index = 0;
        tool_call.id = "failed-turn-call";
        tool_call.type = "function";
        tool_call.function.name = tool_name_;
        tool_call.function.arguments = "{}";

        core::llm::StreamChunk tool_chunk;
        tool_chunk.tools = {std::move(tool_call)};
        tool_chunk.continuation_items.push_back(core::llm::ContinuationItem{
            .provider = "openai",
            .kind = "reasoning",
            .payload = R"({"type":"reasoning","id":"failed-reasoning"})",
        });
        callback(tool_chunk);
        callback(core::llm::StreamChunk::make_error("\n[provider stream failed]"));
    }

    [[nodiscard]] int call_count() const noexcept {
        return calls_.load(std::memory_order_acquire);
    }

private:
    std::string tool_name_;
    std::atomic<int> calls_{0};
};

class MixedValidAndNamelessToolProvider final : public core::llm::LLMProvider {
public:
    explicit MixedValidAndNamelessToolProvider(std::string valid_tool_name)
        : valid_tool_name_(std::move(valid_tool_name)) {}

    void stream_response(
        const core::llm::ChatRequest&,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        const int call = calls_.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (call == 1) {
            core::llm::ToolCall valid;
            valid.index = 0;
            valid.id = "valid-tool-call";
            valid.type = "function";
            valid.function.name = valid_tool_name_;
            valid.function.arguments = "{}";

            core::llm::ToolCall nameless;
            nameless.index = 1;
            nameless.id = "nameless-tool-call";
            nameless.type = "function";
            nameless.function.arguments = "{}";

            callback(core::llm::StreamChunk{
                .tools = {std::move(valid), std::move(nameless)},
                .is_final = true,
            });
            return;
        }

        callback(core::llm::StreamChunk::make_content("finished"));
        callback(core::llm::StreamChunk::make_final());
    }

    [[nodiscard]] int call_count() const noexcept {
        return calls_.load(std::memory_order_acquire);
    }

private:
    std::string valid_tool_name_;
    std::atomic<int> calls_{0};
};

class InfiniteToolLoopProvider final : public core::llm::LLMProvider {
public:
    void stream_response(
        const core::llm::ChatRequest&,
        std::function<void(const core::llm::StreamChunk&)> callback) override {

        const int call = calls_.fetch_add(1, std::memory_order_acq_rel) + 1;

        core::llm::ToolCall tool_call;
        tool_call.index = 0;
        tool_call.id = std::format("loop-call-{}", call);
        tool_call.type = "function";
        tool_call.function.name = std::string(kLoopToolName);
        tool_call.function.arguments = "{}";

        core::llm::StreamChunk chunk;
        chunk.tools = {tool_call};
        chunk.is_final = true;
        callback(chunk);
    }

    [[nodiscard]] int call_count() const noexcept {
        return calls_.load(std::memory_order_acquire);
    }

private:
    std::atomic<int> calls_{0};
};

class CapturingProvider final : public core::llm::LLMProvider {
public:
    int context_size = 0;
    bool remote_cache = false;
    bool local = false;

    [[nodiscard]] int max_context_size() const noexcept override { return context_size; }
    [[nodiscard]] core::llm::ProviderCapabilities capabilities() const override {
        return {.is_local = local};
    }
    [[nodiscard]] core::llm::PromptCacheProfile prompt_cache_profile(std::string_view) const noexcept override {
        return remote_cache
            ? core::llm::PromptCacheProfile::estimated(std::chrono::minutes(5))
            : core::llm::PromptCacheProfile::none();
    }

    void stream_response(
        const core::llm::ChatRequest& request,
        std::function<void(const core::llm::StreamChunk&)> callback) override {

        {
            std::lock_guard lock(mutex_);
            requests_.push_back(request);
        }

        callback(core::llm::StreamChunk::make_content("ok"));
        callback(core::llm::StreamChunk::make_final());
    }

    [[nodiscard]] std::vector<core::llm::ChatRequest> requests_snapshot() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }

private:
    mutable std::mutex mutex_;
    std::vector<core::llm::ChatRequest> requests_;
};

// A provider that changes the reasoning effort with a durable item in the
// conversation, the way the ChatGPT Codex subscription does.
class EffortUpdateProvider final : public core::llm::LLMProvider {
public:
    explicit EffortUpdateProvider(bool restates_request = false)
        : restates_request_(restates_request) {}

    void stream_response(
        const core::llm::ChatRequest& request,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        {
            std::lock_guard lock(mutex_);
            requests_.push_back(request);
        }
        callback(core::llm::StreamChunk::make_content("ok"));
        callback(core::llm::StreamChunk::make_final());
    }

    [[nodiscard]] std::vector<core::llm::ContinuationItem>
    conversation_control_items(const core::llm::ChatRequest& request) const override {
        return {core::llm::ContinuationItem{
            .provider = "openai",
            .kind = std::string(core::llm::kReasoningEffortContinuationKind),
            .payload = std::string(R"({"type":"configuration_update","reasoning":{"effort":")")
                + request.effort + R"("}})",
            .origin_model = "gpt-6.1-sol",
            .origin_service = "openai-codex|https://chatgpt.com/backend-api/codex",
            .restates_request = restates_request_,
        }};
    }

    [[nodiscard]] std::vector<core::llm::ChatRequest> requests_snapshot() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }

private:
    bool restates_request_;
    mutable std::mutex mutex_;
    std::vector<core::llm::ChatRequest> requests_;
};

// A provider whose standing guidance holds while the effort is `persistent`
// and is retired when it ends, the way the ChatGPT backend's persistent
// mode is.
class StandingGuidanceProvider final : public core::llm::LLMProvider {
public:
    void stream_response(
        const core::llm::ChatRequest& request,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        {
            std::lock_guard lock(mutex_);
            requests_.push_back(request);
        }
        callback(core::llm::StreamChunk::make_content("ok"));
        callback(core::llm::StreamChunk::make_final());
    }

    [[nodiscard]] std::vector<core::llm::ContinuationItem>
    conversation_control_items(const core::llm::ChatRequest& request) const override {
        const bool active = request.effort == "persistent";
        return {core::llm::ContinuationItem{
            .provider = "openai",
            .kind = std::string(core::llm::kPersistentModeContinuationKind),
            .payload = active ? R"({"guidance":"on"})" : R"({"guidance":"retired"})",
            .origin_model = "gpt-6.3-astra",
            .origin_service = "openai-codex|https://chatgpt.com/backend-api/codex",
            .retraction = !active,
        }};
    }

    [[nodiscard]] std::vector<core::llm::ChatRequest> requests_snapshot() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }

private:
    mutable std::mutex mutex_;
    std::vector<core::llm::ChatRequest> requests_;
};

[[nodiscard]] std::size_t control_items_in(const core::llm::ChatRequest& request) {
    std::size_t count = 0;
    for (const auto& message : request.messages) {
        for (const auto& item : message.continuation_items) {
            if (item.kind == core::llm::kReasoningEffortContinuationKind) ++count;
        }
    }
    return count;
}

class MemoryFailureProvider final : public core::llm::LLMProvider {
public:
    explicit MemoryFailureProvider(bool correct, bool unsolicited = false,
                                   bool denied = false)
        : correct_(correct), unsolicited_(unsolicited), denied_(denied) {}

    void stream_response(const core::llm::ChatRequest& request,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        requests_.push_back(request);
        const auto call = requests_.size();
        if (call <= 2 || (call == 3 && unsolicited_)) {
            core::llm::ToolCall tool;
            tool.index = 0;
            tool.id = std::format("memory-failure-{}", call);
            tool.type = "function";
            tool.function.name = std::string(core::tools::names::kMemory);
            tool.function.arguments = std::format(
                R"({{"action":"remember","content":"{}"}})",
                call == 2 && correct_ ? "A concise durable fact"
                                      : std::string(core::memory::kAutoMemoryRefusalBytes + 75, 'x'));
            std::vector<core::llm::ToolCall> calls{std::move(tool)};
            if (call == 3 && denied_) {
                core::llm::ToolCall other;
                other.index = 1;
                other.id = "denied-companion";
                other.type = "function";
                other.function.name = "memory_denied_companion";
                other.function.arguments = "{}";
                calls.push_back(std::move(other));
            }
            callback(core::llm::StreamChunk{.tools = std::move(calls), .is_final = true});
        } else if (call == 3 && !correct_) {
            core::llm::ToolCall tool;
            tool.index = 0;
            tool.id = "other-work";
            tool.type = "function";
            tool.function.name = std::string(kLoopToolName);
            tool.function.arguments = "{}";
            callback(core::llm::StreamChunk{.tools = {std::move(tool)}, .is_final = true});
        } else {
            callback(core::llm::StreamChunk::make_content("The requested answer."));
            callback(core::llm::StreamChunk::make_final());
        }
    }

    std::vector<core::llm::ChatRequest> requests_;
private:
    bool correct_;
    bool unsolicited_;
    bool denied_;
};

class AutoQualityProvider final : public core::llm::LLMProvider {
public:
  void stream_response(
      const core::llm::ChatRequest &request,
      std::function<void(const core::llm::StreamChunk &)> callback) override {
    {
      std::lock_guard lock(mutex_);
      requests_.push_back(request);
    }

    if (std::ranges::any_of(
            request.messages, [](const core::llm::Message &message) {
              return message.content.contains(
                  "You are the planning module of an autonomous coding agent");
            })) {
      callback(core::llm::StreamChunk::make_content(
          R"({"nodes":[{"name":"implement","kind":"work","directive":"Implement the requested change","workspace_access":"exclusive_write"}],"edges":[]})"));
      callback(core::llm::StreamChunk::make_final());
      return;
    }

    const int call = calls_.fetch_add(1, std::memory_order_acq_rel) + 1;
    if (call == 1) {
      emit_tool(callback, "auto-write", core::tools::names::kWriteFile,
                R"({"file_path":"auto-quality.txt","content":"verified\n"})");
      return;
    }
    if (call == 2) {
      callback(
          core::llm::StreamChunk::make_content("Implementation complete."));
      callback(core::llm::StreamChunk::make_final());
      return;
    }
    callback(core::llm::StreamChunk::make_content("Unexpected extra turn."));
    callback(core::llm::StreamChunk::make_final());
  }

  [[nodiscard]] int call_count() const noexcept {
    return calls_.load(std::memory_order_acquire);
  }

  [[nodiscard]] std::vector<core::llm::ChatRequest> requests_snapshot() const {
    std::lock_guard lock(mutex_);
    return requests_;
  }

private:
  static void
  emit_tool(const std::function<void(const core::llm::StreamChunk &)> &callback,
            std::string id, std::string_view name, std::string arguments) {
    core::llm::ToolCall tool_call;
    tool_call.index = 0;
    tool_call.id = std::move(id);
    tool_call.type = "function";
    tool_call.function.name = std::string(name);
    tool_call.function.arguments = std::move(arguments);

    core::llm::StreamChunk chunk;
    chunk.tools = {std::move(tool_call)};
    chunk.is_final = true;
    callback(chunk);
  }

  mutable std::mutex mutex_;
  std::vector<core::llm::ChatRequest> requests_;
  std::atomic<int> calls_{0};
};

class AutoExploreProvider final : public core::llm::LLMProvider {
public:
  void stream_response(
      const core::llm::ChatRequest &request,
      std::function<void(const core::llm::StreamChunk &)> callback) override {
    if (test_support::answer_completion_check(request, callback)) return;
    {
      std::lock_guard lock(mutex_);
      requests_.push_back(request);
    }

    const bool planning = std::ranges::any_of(
        request.messages, [](const core::llm::Message &message) {
          return message.content.contains(
              "You are the planning module of an autonomous coding agent");
        });
    if (planning) {
      callback(core::llm::StreamChunk::make_content(
          R"({"nodes":[
                {"name":"inspect-api","kind":"work","directive":"inspect api","workspace_access":"shared_read","parallel":true},
                {"name":"inspect-tests","kind":"work","directive":"inspect tests","workspace_access":"shared_read","parallel":true},
                {"name":"implement","kind":"work","directive":"implement the fix","workspace_access":"exclusive_write"}
              ],
              "edges":[
                {"from":"inspect-api","to":"implement","condition":"always"},
                {"from":"inspect-tests","to":"implement","condition":"always"}
              ]})"));
      callback(core::llm::StreamChunk::make_final());
      return;
    }

    if (std::ranges::any_of(request.messages, [](const auto &message) {
          return message.content.contains("You are Filo's independent BOOST reviewer");
        })) {
      callback(core::llm::StreamChunk::make_content(
          R"({"verdict":"pass","evidence":"Scheduler inspection covers the requested diagnosis; no changes to verify."})"));
      callback(core::llm::StreamChunk::make_final());
      return;
    }

    const bool delegated = std::ranges::any_of(
        request.messages, [](const core::llm::Message &message) {
          return message.role == "system" &&
                 message.content.contains("running in RESEARCH mode");
        });
    if (delegated) {
      explores_.fetch_add(1, std::memory_order_acq_rel);
      callback(core::llm::StreamChunk::make_content("Found the scheduler."));
      callback(core::llm::StreamChunk::make_final());
      return;
    }

    callback(core::llm::StreamChunk::make_content(
        "Used the preflight findings; no further edits."));
    callback(core::llm::StreamChunk::make_final());
  }

  [[nodiscard]] int explore_count() const noexcept {
    return explores_.load(std::memory_order_acquire);
  }

  [[nodiscard]] std::vector<core::llm::ChatRequest> requests_snapshot() const {
    std::lock_guard lock(mutex_);
    return requests_;
  }

private:
  mutable std::mutex mutex_;
  std::vector<core::llm::ChatRequest> requests_;
  std::atomic<int> explores_{0};
};

class ResetThenRecoverProvider final : public core::llm::LLMProvider {
public:
    void stream_response(
        const core::llm::ChatRequest&,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        callback(core::llm::StreamChunk::make_content("partial "));
        callback(core::llm::StreamChunk::make_tools({{
            .id = "provisional_call", .type = "function",
            .function = {.name = "provisional_tool", .arguments = "{}"},
        }}));
        core::llm::StreamChunk opaque;
        opaque.continuation_items.push_back({
            .provider = "openai", .kind = "reasoning",
            .payload = R"({"type":"reasoning","encrypted_content":"provisional"})",
        });
        callback(opaque);
        auto reset = core::llm::StreamChunk::make_attempt_reset(
            "[grok_responses retrying after a generation failure (1/3)]");
        using core::llm::transport::FailureInfo;
        reset.failure_info = std::make_shared<FailureInfo>(FailureInfo{
            .transport = "http", .cause = "provider_error", .action = "retry",
            .status = 200, .reused = false, .elapsed = std::chrono::milliseconds(42)});
        callback(reset);
        callback(core::llm::StreamChunk::make_content("recovered after generation failure"));
        callback(core::llm::StreamChunk::make_final());
    }
};

class LoopingReasoningProvider final : public core::llm::LLMProvider {
public:
    explicit LoopingReasoningProvider(int looping_calls) : looping_calls_(looping_calls) {}

    void stream_response(
        const core::llm::ChatRequest& request,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        {
            std::lock_guard lock(mutex_);
            requests_.push_back(request);
        }
        if (calls.fetch_add(1) >= looping_calls_) {
            callback(core::llm::StreamChunk::make_content("Done."));
            callback(core::llm::StreamChunk::make_final("end_turn"));
            return;
        }
        cancelled.store(false);
        sent.store(0);
        callback(core::llm::StreamChunk::make_content("Looking at it. "));
        for (int i = 0; i < 1000 && !cancelled.load(); ++i) {
            sent.fetch_add(1);
            callback(core::llm::StreamChunk::make_reasoning("Now.\nWriting.\nGo.\n"));
        }
        callback(core::llm::StreamChunk::make_final("end_turn"));
    }
    void cancel() override { cancelled.store(true); }

    [[nodiscard]] std::vector<core::llm::ChatRequest> requests_snapshot() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }

    std::atomic<bool> cancelled{false};
    std::atomic<int> sent{0};
    std::atomic<int> calls{0};

private:
    const int looping_calls_;
    mutable std::mutex mutex_;
    std::vector<core::llm::ChatRequest> requests_;
};

class RecoveringMaxOutputProvider final : public core::llm::LLMProvider {
public:
    void stream_response(
        const core::llm::ChatRequest& request,
        std::function<void(const core::llm::StreamChunk&)> callback) override {

        {
            std::lock_guard lock(mutex_);
            requests_.push_back(request);
        }

        const int call = calls_.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (call == 1) {
            callback(core::llm::StreamChunk::make_final("max_tokens", true));
            return;
        }

        callback(core::llm::StreamChunk::make_content("continued after recovery"));
        callback(core::llm::StreamChunk::make_final());
    }

    [[nodiscard]] int call_count() const noexcept {
        return calls_.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::vector<core::llm::ChatRequest> requests_snapshot() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }

private:
    mutable std::mutex mutex_;
    std::vector<core::llm::ChatRequest> requests_;
    std::atomic<int> calls_{0};
};

/// A provider that cuts its own reply for repeating itself, @p cuts times.
class RepetitionCutProvider final : public core::llm::LLMProvider {
public:
    explicit RepetitionCutProvider(int cuts, std::string partial_content = "so far")
        : cuts_(cuts), partial_content_(std::move(partial_content)) {}

    void stream_response(
        const core::llm::ChatRequest& request,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        int call = 0;
        {
            std::lock_guard lock(mutex_);
            requests_.push_back(request);
            call = static_cast<int>(requests_.size());
        }
        if (call <= cuts_) {
            if (!partial_content_.empty()) {
                callback(core::llm::StreamChunk::make_content(partial_content_));
            }
            callback(core::llm::StreamChunk::make_final("repetition_truncation"));
            return;
        }
        callback(core::llm::StreamChunk::make_content("the whole answer"));
        callback(core::llm::StreamChunk::make_final("stop"));
    }

    [[nodiscard]] std::vector<core::llm::ChatRequest> requests_snapshot() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }

private:
    int cuts_;
    std::string partial_content_;
    mutable std::mutex mutex_;
    std::vector<core::llm::ChatRequest> requests_;
};

/// A provider whose first attempt loses the stream after the answer has
/// started, the way a gateway that caps SSE connection lifetime does.
class CutStreamProvider final : public core::llm::LLMProvider {
public:
    void stream_response(
        const core::llm::ChatRequest& request,
        std::function<void(const core::llm::StreamChunk&)> callback) override {

        {
            std::lock_guard lock(mutex_);
            requests_.push_back(request);
        }

        const int call = calls_.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (call == 1) {
            callback(core::llm::StreamChunk::make_content("the answer started"));
            auto cut = core::llm::StreamChunk::make_error(
                "\n[dashscope stream ended before the terminal event; response may be incomplete]");
            cut.transport_cut = true;
            callback(std::move(cut));
            return;
        }

        callback(core::llm::StreamChunk::make_content(" and then it finished"));
        callback(core::llm::StreamChunk::make_final());
    }

    [[nodiscard]] int call_count() const noexcept {
        return calls_.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::vector<core::llm::ChatRequest> requests_snapshot() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }

private:
    mutable std::mutex mutex_;
    std::vector<core::llm::ChatRequest> requests_;
    std::atomic<int> calls_{0};
};

/// A provider that leaves the first `open_calls` answers open (end_turn=false
/// or an interrupted response, the way the Responses API reports them), then
/// finishes the task.
class OpenTurnProvider final : public core::llm::LLMProvider {
public:
    explicit OpenTurnProvider(int open_calls,
                              core::llm::OpenTurn open_turn = core::llm::OpenTurn::Unfinished,
                              bool native_guidance = false)
        : open_calls_(open_calls), open_turn_(open_turn), native_guidance_(native_guidance) {}

    void stream_response(
        const core::llm::ChatRequest& request,
        std::function<void(const core::llm::StreamChunk&)> callback) override {

        {
            std::lock_guard lock(mutex_);
            requests_.push_back(request);
        }

        const int call = calls_.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (call <= open_calls_) {
            callback(core::llm::StreamChunk::make_content("part " + std::to_string(call) + ". "));
            // A provider names what the model hears first, as the Responses
            // protocol does after a content filter.
            const bool filtered = open_turn_ == core::llm::OpenTurn::ContentFiltered;
            std::optional<core::llm::ContinuationItem> native;
            if (filtered && native_guidance_) {
                native = core::llm::ContinuationItem{
                    .provider = "openai",
                    .kind = std::string(core::llm::kNativeMessageContinuationKind),
                    .payload = R"({"type":"message","role":"developer","content":[]})",
                };
            }
            callback(core::llm::StreamChunk::make_final(
                "", false, open_turn_,
                filtered ? "Your previous response was blocked by a content filter." : "",
                std::move(native)));
            return;
        }

        callback(core::llm::StreamChunk::make_content("the task is finished"));
        callback(core::llm::StreamChunk::make_final());
    }

    [[nodiscard]] int call_count() const noexcept {
        return calls_.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::vector<core::llm::ChatRequest> requests_snapshot() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }

private:
    int open_calls_;
    core::llm::OpenTurn open_turn_;
    bool native_guidance_;
    mutable std::mutex mutex_;
    std::vector<core::llm::ChatRequest> requests_;
    std::atomic<int> calls_{0};
};

class AlwaysMaxOutputProvider final : public core::llm::LLMProvider {
public:
    void stream_response(
        const core::llm::ChatRequest& request,
        std::function<void(const core::llm::StreamChunk&)> callback) override {

        {
            std::lock_guard lock(mutex_);
            requests_.push_back(request);
        }

        calls_.fetch_add(1, std::memory_order_acq_rel);
        callback(core::llm::StreamChunk::make_final("max_tokens", true));
    }

    [[nodiscard]] int call_count() const noexcept {
        return calls_.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::vector<core::llm::ChatRequest> requests_snapshot() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }

private:
    mutable std::mutex mutex_;
    std::vector<core::llm::ChatRequest> requests_;
    std::atomic<int> calls_{0};
};

class BlockingProvider final : public core::llm::LLMProvider {
public:
    void stream_response(
        const core::llm::ChatRequest&,
        std::function<void(const core::llm::StreamChunk&)> callback) override {

        entered_.set_value();
        release_.get_future().wait();
        callback(core::llm::StreamChunk::make_content("first done"));
        callback(core::llm::StreamChunk::make_final());
    }

    void wait_until_entered() {
        entered_.get_future().wait();
    }

    void release() {
        release_.set_value();
    }

private:
    std::promise<void> entered_;
    std::promise<void> release_;
};

class DeferredFinalProvider final : public core::llm::LLMProvider {
public:
    void stream_response(
        const core::llm::ChatRequest&,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        {
            std::lock_guard lock(mutex_);
            entered_ = true;
        }
        cv_.notify_all();
        {
            std::unique_lock lock(mutex_);
            cv_.wait(lock, [&] { return released_; });
        }
        callback(core::llm::StreamChunk::make_content("late response"));
        callback(core::llm::StreamChunk::make_final());
    }

    void wait_until_entered() {
        std::unique_lock lock(mutex_);
        REQUIRE(cv_.wait_for(
            lock,
            std::chrono::seconds(3),
            [&] { return entered_; }));
    }

    void release() {
        {
            std::lock_guard lock(mutex_);
            released_ = true;
        }
        cv_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    bool entered_ = false;
    bool released_ = false;
};

class BlockingHistoryTool final : public core::tools::Tool {
public:
    explicit BlockingHistoryTool(std::string name)
        : name_(std::move(name)) {}

    [[nodiscard]] core::tools::ToolDefinition get_definition() const override {
        return {
            .name = name_,
            .title = "Blocking history tool",
            .description = "Waits until released by the transcript race test.",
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
        {
            std::lock_guard lock(mutex_);
            entered_ = true;
        }
        cv_.notify_all();
        {
            std::unique_lock lock(mutex_);
            cv_.wait(lock, [&] { return released_; });
        }
        return R"({"ok":true})";
    }

    void wait_until_entered() {
        std::unique_lock lock(mutex_);
        REQUIRE(cv_.wait_for(
            lock,
            std::chrono::seconds(3),
            [&] { return entered_; }));
    }

    void release() {
        {
            std::lock_guard lock(mutex_);
            released_ = true;
        }
        cv_.notify_all();
    }

private:
    std::string name_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool entered_ = false;
    bool released_ = false;
};

class FileEditingProvider final : public core::llm::LLMProvider {
public:
    explicit FileEditingProvider(std::vector<std::string> write_arguments)
        : write_arguments_(std::move(write_arguments)) {}

    void stream_response(
        const core::llm::ChatRequest&,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        const auto call = calls_.fetch_add(1, std::memory_order_acq_rel);
        if (call < write_arguments_.size()) {
            core::llm::ToolCall tool_call;
            tool_call.index = 0;
            tool_call.id = std::format("write-{}", call);
            tool_call.type = "function";
            tool_call.function.name = "write_file";
            tool_call.function.arguments = write_arguments_[call];

            core::llm::StreamChunk chunk;
            chunk.tools = {std::move(tool_call)};
            chunk.is_final = true;
            callback(chunk);
            return;
        }
        callback(core::llm::StreamChunk::make_content("edited"));
        callback(core::llm::StreamChunk::make_final());
    }

private:
    std::vector<std::string> write_arguments_;
    std::atomic<std::size_t> calls_{0};
};

// Edits a file, runs a failing command, then claims success. As the judge it
// keeps the prompt it was given.
class OverclaimingProvider final : public core::llm::LLMProvider {
public:
    void stream_response(
        const core::llm::ChatRequest& request,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        const auto& asked = request.messages.back().content;
        if (asked.contains("verification judge")) {
            judged = asked;
            answer(callback, "PASS\nfine");
            return;
        }
        if (request.tools.empty()) {
            answer(callback, "no plan");  // the planner falls back to its linear plan
            return;
        }
        switch (calls_++) {
        case 0: call(callback, "write_file", R"({"file_path":"notes.txt","content":"observed line\n"})"); return;
        case 1: call(callback, "run_terminal_command", R"json({"command":"echo two broken; (exit 3)"})json"); return;
        default: answer(callback, "All tests pass.");
        }
    }

    std::string judged;

private:
    static void answer(const std::function<void(const core::llm::StreamChunk&)>& callback, std::string text) {
        callback(core::llm::StreamChunk::make_content(std::move(text)));
        callback(core::llm::StreamChunk::make_final());
    }
    void call(const std::function<void(const core::llm::StreamChunk&)>& callback, std::string name,
              std::string arguments) {
        core::llm::ToolCall tool_call;
        tool_call.index = 0;
        tool_call.id = std::format("call-{}", calls_);
        tool_call.function.name = std::move(name);
        tool_call.function.arguments = std::move(arguments);
        core::llm::StreamChunk chunk;
        chunk.tools = {std::move(tool_call)};
        chunk.is_final = true;
        callback(chunk);
    }

    int calls_ = 0;
};

// Asks `read` for one path, then answers.
class ImageReadingProvider final : public core::llm::LLMProvider {
public:
    void stream_response(
        const core::llm::ChatRequest&,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        if (calls_.fetch_add(1, std::memory_order_acq_rel) == 0) {
            core::llm::ToolCall tool_call;
            tool_call.index = 0;
            tool_call.id = "read-image";
            tool_call.type = "function";
            tool_call.function.name = "read";
            tool_call.function.arguments = R"({"path":"shot.png"})";
            core::llm::StreamChunk chunk;
            chunk.tools = {std::move(tool_call)};
            chunk.is_final = true;
            callback(chunk);
            return;
        }
        callback(core::llm::StreamChunk::make_content("seen"));
        callback(core::llm::StreamChunk::make_final());
    }

private:
    std::atomic<int> calls_{0};
};

// The real `read`, after which the file is rewritten: what a render the
// agent runs again, or a parallel call, does to a file it just read.
class RewrittenReadTool final : public core::tools::Tool {
public:
    RewrittenReadTool(std::filesystem::path file, std::optional<std::string> rewrite)
        : file_(std::move(file)), rewrite_(std::move(rewrite)) {}

    [[nodiscard]] core::tools::ToolDefinition get_definition() const override {
        return read_.get_definition();
    }

    [[nodiscard]] std::string execute(
        const std::string& arguments,
        const core::context::SessionContext& context) override {
        auto result = read_.execute(arguments, context);
        if (rewrite_) std::ofstream(file_, std::ios::binary | std::ios::trunc) << *rewrite_;
        return result;
    }

private:
    core::tools::ReadTool read_;
    std::filesystem::path file_;
    std::optional<std::string> rewrite_;
};

[[nodiscard]] std::string png_bytes(std::uint32_t width, std::uint32_t height) {
    std::string bytes("\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR", 16);
    for (const auto value : {width, height})
        for (int shift = 24; shift >= 0; shift -= 8) bytes.push_back(static_cast<char>(value >> shift & 0xFF));
    bytes += std::string("\x08\x06\0\0\0", 5);
    return bytes;
}

class ToolThenTextCapturingProvider final : public core::llm::LLMProvider {
public:
    explicit ToolThenTextCapturingProvider(std::string tool_name)
        : tool_name_(std::move(tool_name)) {}

    void stream_response(
        const core::llm::ChatRequest& request,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        {
            std::lock_guard lock(mutex_);
            requests_.push_back(request);
        }
        const int call = calls_.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (call == 1) {
            core::llm::ToolCall tool_call;
            tool_call.index = 0;
            tool_call.id = "history-race-tool-call";
            tool_call.type = "function";
            tool_call.function.name = tool_name_;
            tool_call.function.arguments = "{}";

            core::llm::StreamChunk chunk;
            chunk.tools = {std::move(tool_call)};
            chunk.is_final = true;
            callback(chunk);
            return;
        }
        callback(core::llm::StreamChunk::make_content("finished"));
        callback(core::llm::StreamChunk::make_final());
    }

    [[nodiscard]] int call_count() const noexcept {
        return calls_.load(std::memory_order_acquire);
    }

private:
    std::string tool_name_;
    std::mutex mutex_;
    std::vector<core::llm::ChatRequest> requests_;
    std::atomic<int> calls_{0};
};

class RotatingToolLoopProvider final : public core::llm::LLMProvider {
public:
    void stream_response(
        const core::llm::ChatRequest& request,
        std::function<void(const core::llm::StreamChunk&)> callback) override {

        {
            std::lock_guard lock(mutex_);
            requests_.push_back(request);
        }

        const int call = calls_.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (call <= 10) {
            // The rotation reads the history size the provider reports (calibrated),
            // so the grown prompt reports a heavy history.
            set_last_usage(call <= 4 ? 4'000 : 60'000, call <= 4 ? 400 : 800);

            core::llm::ToolCall tool_call;
            tool_call.index = 0;
            tool_call.id = std::format("rotate-{}", call);
            tool_call.type = "function";
            tool_call.function.name = std::string(kLoopToolName);
            tool_call.function.arguments = "{}";

            core::llm::StreamChunk chunk;
            chunk.tools = {tool_call};
            chunk.is_final = true;
            callback(chunk);
            return;
        }

        set_last_usage(3'000, 300);
        callback(core::llm::StreamChunk::make_content("rotation complete"));
        callback(core::llm::StreamChunk::make_final());
    }

    void reset_conversation_state() override {
        reset_calls_.fetch_add(1, std::memory_order_acq_rel);
    }

    [[nodiscard]] int call_count() const noexcept {
        return calls_.load(std::memory_order_acquire);
    }

    [[nodiscard]] int reset_count() const noexcept {
        return reset_calls_.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::vector<core::llm::ChatRequest> requests_snapshot() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }

private:
    mutable std::mutex mutex_;
    std::vector<core::llm::ChatRequest> requests_;
    std::atomic<int> calls_{0};
    std::atomic<int> reset_calls_{0};
};

class ParallelExploreProvider final : public core::llm::LLMProvider {
public:
    explicit ParallelExploreProvider(std::string subagent_type = "explore")
        : subagent_type_(std::move(subagent_type)) {}

    [[nodiscard]] core::llm::ProviderCapabilities capabilities() const override {
        return {
            .supports_tool_calls = true,
            .is_local = false,
            .supports_parallel_requests = true,
        };
    }

    void stream_response(
        const core::llm::ChatRequest& request,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        if (test_support::answer_completion_check(request, callback)) return;
        const bool parent_follow_up = std::ranges::any_of(
            request.messages,
            [](const core::llm::Message& message) { return message.role == "tool"; });
        if (parent_follow_up) {
            callback(core::llm::StreamChunk::make_content("parallel exploration complete"));
            callback(core::llm::StreamChunk::make_final());
            return;
        }

        const bool delegated_worker = std::ranges::any_of(
            request.messages,
            [](const core::llm::Message& message) {
                return message.role == "user" && message.content.contains("worker-");
            });
        if (delegated_worker) {
            run_worker(std::move(callback));
            return;
        }

        std::vector<core::llm::ToolCall> calls;
        calls.reserve(6);
        for (int i = 0; i < 6; ++i) {
            core::llm::ToolCall call;
            call.index = i;
            call.id = std::format("parallel-task-{}", i);
            call.type = "function";
            call.function.name = "task";
            call.function.arguments = std::format(
                R"({{"description":"worker {}","prompt":"worker-{} inspect independently","subagent_type":"{}"}})",
                i,
                i,
                subagent_type_);
            calls.push_back(std::move(call));
        }
        core::llm::StreamChunk chunk;
        chunk.tools = std::move(calls);
        chunk.is_final = true;
        callback(chunk);
    }

    [[nodiscard]] int max_active() const {
        std::lock_guard lock(mutex_);
        return max_active_;
    }

    [[nodiscard]] int completed() const {
        std::lock_guard lock(mutex_);
        return completed_;
    }

private:
    void run_worker(std::function<void(const core::llm::StreamChunk&)> callback) {
        {
            std::unique_lock lock(mutex_);
            ++active_;
            max_active_ = std::max(max_active_, active_);
            if (max_active_ >= core::agent::SubagentOrchestrator::kMaxParallelSubagents) {
                ready_.notify_all();
            }
            (void)ready_.wait_for(lock, std::chrono::milliseconds(500), [&] {
                return max_active_
                    >= core::agent::SubagentOrchestrator::kMaxParallelSubagents;
            });
        }

        callback(core::llm::StreamChunk::make_content("worker complete"));
        callback(core::llm::StreamChunk::make_final());

        {
            std::lock_guard lock(mutex_);
            --active_;
            ++completed_;
        }
        ready_.notify_all();
    }

    std::string subagent_type_;
    mutable std::mutex mutex_;
    std::condition_variable ready_;
    int active_ = 0;
    int max_active_ = 0;
    int completed_ = 0;
};

// Mirrors LlamaCppProvider, which serializes inference with a non-recursive
// mutex it legitimately holds across every callback. A provider owns its own
// locking; what it cannot survive is the Agent re-entering stream_response()
// from inside that callback, which self-deadlocks on the very lock the provider
// is holding. Truncated-turn recovery and completion-hook continuations both
// used to chain the next step that way.
class LockAcrossCallbackProvider : public core::llm::LLMProvider {
public:
    void stream_response(const core::llm::ChatRequest&,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        std::scoped_lock lock(inference_mutex_);
        const int call = call_count_.fetch_add(1, std::memory_order_acq_rel);

        core::llm::StreamChunk partial;
        partial.content = "partial answer ";
        callback(partial);

        core::llm::StreamChunk terminal;
        terminal.is_final = true;
        if (call == 0) {
            // Truncated turn: the Agent recovers by chaining another step.
            terminal.stop_reason = "max_tokens";
        } else {
            terminal.content = "finished";
        }
        callback(terminal);
    }

    [[nodiscard]] int call_count() const noexcept {
        return call_count_.load(std::memory_order_acquire);
    }

private:
    std::mutex inference_mutex_;  // deliberately not recursive
    std::atomic<int> call_count_{0};
};

// Returns from stream_response() at once and delivers the response later from
// its own thread, which the LLMProvider contract allows. A continuation the
// Agent defers until stream_response() returns must still run when the final
// chunk only arrives after that.
class AsyncTruncatingProvider : public core::llm::LLMProvider {
public:
    void stream_response(const core::llm::ChatRequest&,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        const int call = call_count_.fetch_add(1, std::memory_order_acq_rel);
        std::lock_guard lock(workers_mutex_);
        workers_.emplace_back([callback = std::move(callback), call] {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            core::llm::StreamChunk partial;
            partial.content = "partial answer ";
            callback(partial);

            core::llm::StreamChunk terminal;
            terminal.is_final = true;
            if (call == 0) {
                terminal.stop_reason = "max_tokens";
            } else {
                terminal.content = "finished";
            }
            callback(terminal);
        });
    }

    [[nodiscard]] int call_count() const noexcept {
        return call_count_.load(std::memory_order_acquire);
    }

    // Joined by the test, never from a worker: the last reference to the Agent
    // (and so to this provider) may be released on one.
    void join_all() {
        for (std::size_t joined = 0;;) {
            std::thread worker;
            {
                std::lock_guard lock(workers_mutex_);
                if (joined == workers_.size()) return;
                worker = std::move(workers_[joined++]);
            }
            if (worker.joinable()) worker.join();
        }
    }

private:
    std::atomic<int> call_count_{0};
    std::mutex workers_mutex_;
    std::vector<std::thread> workers_;
};

void send_and_wait(const std::shared_ptr<core::agent::Agent>& agent,
                   const std::string& prompt,
                   core::agent::Agent::TurnCallbacks callbacks,
                   std::function<void(const std::string&)> on_text = [](const std::string&) {}) {
    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;

    agent->send_message(
        prompt,
        std::move(on_text),
        [](const std::string&, const std::string&) {},
        [&]() {
            {
                std::lock_guard lock(done_mutex);
                done = true;
            }
            done_cv.notify_one();
        },
        std::move(callbacks));

    std::unique_lock lock(done_mutex);
    REQUIRE(done_cv.wait_for(lock, std::chrono::seconds(5), [&]() { return done; }));
}

void send_and_wait(const std::shared_ptr<core::agent::Agent>& agent,
                   const std::string& prompt) {
    send_and_wait(agent, prompt, core::agent::Agent::TurnCallbacks{});
}

} // namespace

TEST_CASE("Memory write failures cannot prevent the agent completing the task",
          "[agent][memory][loop][regression]") {
    bool correct = false;
    bool unsolicited = false;
    SECTION("a corrected write is accepted") { correct = true; }
    SECTION("repeated failures leave other tools available") {}
    SECTION("unsolicited memory calls are rejected and get a final response") { unsolicited = true; }

    TempDir temp(std::filesystem::temp_directory_path() /
        std::format("filo_memory_loop_{}", std::chrono::steady_clock::now().time_since_epoch().count()));
    core::tools::ToolManager tools;
    tools.register_tool(std::make_shared<core::tools::MemoryTool>(
        core::memory::MemoryStore{temp.path() / "memory.json"}));
    tools.register_tool(std::make_shared<NoopLoopTool>());
    auto provider = std::make_shared<MemoryFailureProvider>(correct, unsolicited);
    auto context = test_support::make_session_context(core::workspace::WorkspaceSnapshot{
        .primary = temp.path(), .enforce = true, .version = 1});
    auto agent = std::make_shared<core::agent::Agent>(provider, tools, context);
    agent->set_permission_fn([](std::string_view, std::string_view) { return true; });
    int loop_breaks = 0;
    agent->set_loop_break_fn([&](int) { ++loop_breaks; });
    send_and_wait(agent, "Answer the question.");
    CHECK(loop_breaks == 0);
    CHECK(std::ranges::any_of(agent->get_history(), [](const auto& message) {
        return message.role == "assistant" && message.content == "The requested answer.";
    }));
    REQUIRE(provider->requests_.size() == (correct ? 3 : 4));
    const auto has_tool = [](const auto& request, std::string_view name) {
        return std::ranges::any_of(request.tools, [&](const auto& tool) {
            return tool.function.name == name;
        });
    };
    CHECK(has_tool(provider->requests_[1], core::tools::names::kMemory));
    // Withdrawing the tool would cost the provider's cache; a call is refused.
    CHECK(has_tool(provider->requests_[2], core::tools::names::kMemory));
    if (correct) {
        CHECK(std::ranges::any_of(agent->get_history(), [](const auto& message) {
            return message.role == "tool" && message.name == core::tools::names::kMemory
                && message.content.contains("\"ok\":true");
        }));
    }
    if (!correct) {
        CHECK(has_tool(provider->requests_[2], kLoopToolName));
        CHECK(std::ranges::any_of(provider->requests_[2].messages, [](const auto& message) {
            return message.synthetic && message.content.contains("Memory writes failed repeatedly");
        }));
        if (unsolicited) CHECK(provider->requests_[3].tools.empty());
        const auto history = agent->get_history();
        CHECK(std::ranges::count_if(history, [](const auto& message) {
            return message.role == "tool" && message.content.contains("memory_content_too_long");
        }) == 2);
        if (unsolicited) CHECK(std::ranges::any_of(history, [](const auto& message) {
            return message.role == "tool" && message.content.contains("Memory is unavailable");
        }));
    }
    send_and_wait(agent, "A new turn.");
    CHECK(has_tool(provider->requests_.back(), core::tools::names::kMemory));
}

TEST_CASE("A denied tool pauses even alongside a disabled memory call",
          "[agent][memory][loop][permission]") {
    TempDir temp(std::filesystem::temp_directory_path() /
        std::format("filo_memory_denial_{}", std::chrono::steady_clock::now().time_since_epoch().count()));
    core::tools::ToolManager tools;
    tools.register_tool(std::make_shared<core::tools::MemoryTool>(
        core::memory::MemoryStore{temp.path() / "memory.json"}));
    tools.register_tool(std::make_shared<NamedNoopTool>("memory_denied_companion", true));
    auto provider = std::make_shared<MemoryFailureProvider>(false, true, true);
    auto agent = std::make_shared<core::agent::Agent>(provider, tools,
        test_support::make_session_context(core::workspace::WorkspaceSnapshot{
            .primary = temp.path(), .enforce = true, .version = 1}));
    agent->set_permission_fn([](std::string_view name, std::string_view) {
        return name != "memory_denied_companion";
    });

    send_and_wait(agent, "Answer the question.");
    CHECK(provider->requests_.size() == 3);
    const auto history = agent->get_history();
    CHECK(std::ranges::any_of(history, [](const auto& message) {
        return message.role == "tool" && message.content.contains("denied by user");
    }));
    CHECK(std::ranges::none_of(history, [](const auto& message) {
        return message.role == "assistant" && message.content == "The requested answer.";
    }));
}

TEST_CASE("Agent prepares owned high-context requests without losing history",
          "[agent][context-edit][regression]") {
    auto provider = std::make_shared<CapturingProvider>();
    provider->context_size = 200'000;
    core::tools::ToolManager tools;
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tools, test_support::make_workspace_session_context());
    std::vector<core::llm::Message> history;
    bool expects_edit = false;

    SECTION("no eligible observation results") {
        for (int i = 0; i < 12; ++i)
            history.push_back({.role = "user", .content = std::string(44'000, 'a' + i)});
    }
    SECTION("only superseded request observations are edited") {
        expects_edit = true;
        for (const std::string id : {"old", "latest"}) {
            core::llm::ToolCall call;
            call.id = id;
            call.function.name = "read";
            call.function.arguments = R"({"path":"src/a.cpp"})";
            history.push_back({.role = "assistant", .tool_calls = {std::move(call)}});
            history.push_back({.role = "tool",
                .content = R"({"content":")" + std::string(200'000, 'x') + R"("})",
                .name = "read", .tool_call_id = id});
        }
        for (int i = 0; i < 8; ++i)
            history.push_back({.role = "assistant", .content = std::string(16'000, 'a' + i)});
    }

    agent->load_history(history, "", "BUILD");
    send_and_wait(agent, "Continue using the existing evidence.");
    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 1);
    REQUIRE(requests.front().messages.size() >= history.size());
    CHECK(std::ranges::any_of(requests.front().messages, [](const auto& message) {
        return message.content.contains("Continue using the existing evidence.");
    }));
    const auto durable = agent->get_history();
    for (const auto& original : history)
        CHECK(std::ranges::any_of(durable, [&](const auto& message) {
            return message.role == original.role && message.content == original.content
                && message.tool_call_id == original.tool_call_id;
        }));

    if (expects_edit) {
        const auto old = std::ranges::find_if(requests.front().messages, [](const auto& message) {
            return message.role == "tool" && message.tool_call_id == "old";
        });
        REQUIRE(old != requests.front().messages.end());
        CHECK(old->content.contains("superseded_tool_result"));
    } else {
        for (const auto& original : history)
            CHECK(std::ranges::any_of(requests.front().messages, [&](const auto& message) {
                return message.role == original.role && message.content == original.content;
            }));
    }
}

TEST_CASE("Agent preserves the remote cache prefix until context pressure is critical",
          "[agent][context-edit][prompt]") {
    auto provider = std::make_shared<CapturingProvider>();
    provider->remote_cache = true;
    core::tools::ToolManager tools;
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tools, test_support::make_workspace_session_context());
    std::vector<core::llm::Message> history;
    for (const std::string id : {"old", "latest"}) {
        core::llm::ToolCall call;
        call.id = id;
        call.function.name = "read";
        call.function.arguments = R"({"path":"src/a.cpp"})";
        history.push_back({.role = "assistant", .tool_calls = {std::move(call)}});
        history.push_back({.role = "tool", .content = R"({"content":")"
            + std::string(200'000, 'x') + R"("})", .name = "read", .tool_call_id = id});
    }
    for (int i = 0; i < 8; ++i)
        history.push_back({.role = "assistant", .content = std::string(16'000, 'a' + i)});

    SECTION("the previous request stays unchanged across turns") {
        provider->context_size = 200'000;
        agent->load_history(history, "", "BUILD");
        send_and_wait(agent, "Continue.");
        send_and_wait(agent, "Continue again.");
        const auto requests = provider->requests_snapshot();
        REQUIRE(requests.size() == 2);
        REQUIRE(requests[1].messages.size() >= requests[0].messages.size());
        for (std::size_t i = 0; i < requests[0].messages.size(); ++i) {
            CHECK(core::session::SessionStore::message_json(requests[0].messages[i])
                  == core::session::SessionStore::message_json(requests[1].messages[i]));
        }
        const auto old = std::ranges::find_if(requests[1].messages, [](const auto& message) {
            return message.tool_call_id == "old";
        });
        REQUIRE(old != requests[1].messages.end());
        CHECK_FALSE(old->content.contains("superseded_tool_result"));
    }
    SECTION("critical pressure can still shrink the request") {
        provider->context_size = 145'000;
        agent->load_history(history, "", "BUILD");
        send_and_wait(agent, "Continue.");
        const auto requests = provider->requests_snapshot();
        REQUIRE(requests.size() == 1);
        const auto old = std::ranges::find_if(requests[0].messages, [](const auto& message) {
            return message.tool_call_id == "old";
        });
        REQUIRE(old != requests[0].messages.end());
        CHECK(old->content.contains("superseded_tool_result"));
    }
    SECTION("a requested output budget can trigger earlier reduction") {
        provider->context_size = 200'000;
        agent->load_history(history, "", "BUILD");
        send_and_wait(agent, "Continue.",
            core::agent::Agent::TurnCallbacks{.max_tokens_override = 50'000});
        const auto requests = provider->requests_snapshot();
        REQUIRE(requests.size() == 1);
        const auto old = std::ranges::find_if(requests[0].messages, [](const auto& message) {
            return message.tool_call_id == "old";
        });
        REQUIRE(old != requests[0].messages.end());
        CHECK(old->content.contains("superseded_tool_result"));
    }
    SECTION("a local provider uses the original threshold even with a cache profile") {
        provider->context_size = 200'000;
        provider->local = true;
        agent->load_history(history, "", "BUILD");
        send_and_wait(agent, "Continue.");
        const auto requests = provider->requests_snapshot();
        REQUIRE(requests.size() == 1);
        const auto old = std::ranges::find_if(requests[0].messages, [](const auto& message) {
            return message.tool_call_id == "old";
        });
        REQUIRE(old != requests[0].messages.end());
        CHECK(old->content.contains("superseded_tool_result"));
    }
}

TEST_CASE("Agent appends history-only user messages without model turn", "[agent][history]") {
    auto provider = std::make_shared<CapturingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    agent->append_history_message(core::llm::Message{
        .role = "user",
        .content =
            "I ran the following shell command:\n"
            "```sh\n"
            "pwd\n"
            "```\n\n"
            "This produced the following result:\n"
            "```\n"
            "/tmp\n"
            "```",
    });

    const auto history = agent->get_history();
    REQUIRE(history.size() == 1);
    CHECK(history[0].role == "user");
    REQUIRE_THAT(history[0].content,
                 Catch::Matchers::ContainsSubstring("I ran the following shell command"));
    REQUIRE_THAT(history[0].content,
                 Catch::Matchers::ContainsSubstring("This produced the following result"));
    CHECK(provider->requests_snapshot().empty());
}

TEST_CASE("Agent never executes tool calls from a failed terminal response",
          "[agent][tool][error][regression]") {
    const std::string tool_name = "failed_terminal_counting_tool";
    auto tool = std::make_shared<CountingTool>(tool_name);
    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(tool);
    auto provider = std::make_shared<ToolThenErrorProvider>(tool_name);
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    send_and_wait(agent, "Do not run a provisional tool after failure.");

    CHECK(provider->call_count() == 1);
    CHECK(tool->execution_count() == 0);
    const auto history = agent->get_history();
    CHECK(std::ranges::none_of(history, [](const core::llm::Message& message) {
        return !message.tool_calls.empty()
            || !message.continuation_items.empty()
            || message.role == "tool";
    }));
    REQUIRE_FALSE(history.empty());
    CHECK_THAT(history.back().content,
               Catch::Matchers::ContainsSubstring("provider stream failed"));
}

TEST_CASE("Agent drops terminal nameless tool calls before they enter history",
          "[agent][tool][history][replay][regression]") {
    const std::string valid_tool_name = "mixed_valid_and_nameless_tool";
    auto tool = std::make_shared<CountingTool>(valid_tool_name);
    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(tool);
    auto provider = std::make_shared<MixedValidAndNamelessToolProvider>(valid_tool_name);
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    send_and_wait(agent, "Run the valid tool only.");

    CHECK(provider->call_count() == 2);
    CHECK(tool->execution_count() == 1);
    const auto history = agent->get_history();
    const auto tool_use = std::ranges::find_if(
        history,
        [](const core::llm::Message& message) {
            return message.role == "assistant" && !message.tool_calls.empty();
        });
    REQUIRE(tool_use != history.end());
    REQUIRE(tool_use->tool_calls.size() == 1);
    CHECK(tool_use->tool_calls.front().id == "valid-tool-call");
    CHECK(tool_use->tool_calls.front().function.name == valid_tool_name);
    CHECK(std::ranges::none_of(history, [](const core::llm::Message& message) {
        return message.role == "tool" && message.tool_call_id == "nameless-tool-call";
    }));
}

TEST_CASE("Clearing history invalidates a late provider callback",
          "[agent][history][generation][regression]") {
    auto provider = std::make_shared<DeferredFinalProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;
    std::jthread sender([&] {
        agent->send_message(
            "old session request",
            [](const std::string&) {},
            [](const std::string&, const std::string&) {},
            [&] {
                {
                    std::lock_guard lock(done_mutex);
                    done = true;
                }
                done_cv.notify_one();
            });
    });

    provider->wait_until_entered();
    REQUIRE(agent->turn_in_progress());
    agent->clear_history();
    provider->release();

    {
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(
            lock,
            std::chrono::seconds(3),
            [&] { return done; }));
    }
    sender.join();
    CHECK_FALSE(agent->turn_in_progress());
    CHECK(agent->get_history().empty());
}

TEST_CASE("Clearing history discards late tool results and prevents stale recursion",
          "[agent][history][tool][generation][regression]") {
    const std::string tool_name = "blocking_history_generation_tool";
    auto tool = std::make_shared<BlockingHistoryTool>(tool_name);
    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(tool);
    auto provider = std::make_shared<ToolThenTextCapturingProvider>(tool_name);
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;
    agent->send_message(
        "run the blocking tool",
        [](const std::string&) {},
        [](const std::string&, const std::string&) {},
        [&] {
            {
                std::lock_guard lock(done_mutex);
                done = true;
            }
            done_cv.notify_one();
        });

    tool->wait_until_entered();
    const auto in_flight_snapshot = agent->get_history();
    CHECK(std::ranges::none_of(
        in_flight_snapshot,
        [](const core::llm::Message& message) {
            return !message.tool_calls.empty();
        }));

    agent->clear_history();
    tool->release();
    {
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(
            lock,
            std::chrono::seconds(3),
            [&] { return done; }));
    }

    CHECK(provider->call_count() == 1);
    CHECK(agent->get_history().empty());
}

namespace {

// Runs until its invocation is cancelled, like a tool that honours Ctrl+C.
class CancellableWaitTool final : public core::tools::Tool {
public:
    explicit CancellableWaitTool(std::string name) : name_(std::move(name)) {}

    [[nodiscard]] core::tools::ToolDefinition get_definition() const override {
        return {
            .name = name_,
            .title = "Cancellable wait tool",
            .description = "Waits until its invocation is cancelled.",
            .parameters = {},
            .annotations = {.read_only_hint = true, .idempotent_hint = true},
        };
    }

    [[nodiscard]] std::string execute(const std::string&,
                                      const core::context::SessionContext&) override {
        return R"({"error":"needs an invocation"})";
    }

    [[nodiscard]] std::string execute(
        const std::string&,
        const core::tools::ToolInvocationContext& invocation) override {
        entered_.store(true, std::memory_order_release);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!(invocation.cancellation_requested && invocation.cancellation_requested())) {
            if (std::chrono::steady_clock::now() > deadline) return R"({"output":"timed out"})";
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return R"({"output":"partial"})";
    }

    void wait_until_entered() const {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!entered_.load(std::memory_order_acquire)) {
            REQUIRE(std::chrono::steady_clock::now() < deadline);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }

private:
    std::string name_;
    std::atomic<bool> entered_{false};
};

} // namespace

TEST_CASE("Interrupting running tools cancels the tool but not the turn",
          "[agent][tool][interrupt]") {
    const std::string tool_name = "cancellable_wait_interrupt_tool";
    auto tool = std::make_shared<CancellableWaitTool>(tool_name);
    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(tool);
    auto provider = std::make_shared<ToolThenTextCapturingProvider>(tool_name);
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    CHECK_FALSE(agent->tools_running());
    CHECK_FALSE(agent->interrupt_running_tools());

    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;
    agent->send_message(
        "run the waiting tool",
        [](const std::string&) {},
        [](const std::string&, const std::string&) {},
        [&] {
            {
                std::lock_guard lock(done_mutex);
                done = true;
            }
            done_cv.notify_one();
        });

    tool->wait_until_entered();
    CHECK(agent->tools_running());
    CHECK(agent->interrupt_running_tools());
    {
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(lock, std::chrono::seconds(3), [&] { return done; }));
    }

    // The turn went on: the model saw the interrupted result and answered.
    CHECK_FALSE(agent->is_stop_requested());
    CHECK_FALSE(agent->tools_running());
    CHECK(provider->call_count() == 2);
    const auto history = agent->get_history();
    const auto tool_message = std::ranges::find(history, std::string("tool"), &core::llm::Message::role);
    REQUIRE(tool_message != history.end());
    CHECK_THAT(tool_message->content, Catch::Matchers::StartsWith(R"({"interrupted_by_user":")"));
    CHECK_THAT(tool_message->content, Catch::Matchers::ContainsSubstring(R"("output":"partial")"));
    CHECK(history.back().role == "assistant");
    CHECK(history.back().content == "finished");
}

TEST_CASE("Provider changes apply after the complete tool turn",
          "[agent][provider][tool][regression]") {
    const std::string tool_name = "blocking_provider_freeze_tool";
    auto tool = std::make_shared<BlockingHistoryTool>(tool_name);
    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(tool);
    auto original_provider =
        std::make_shared<ToolThenTextCapturingProvider>(tool_name);
    auto replacement_provider = std::make_shared<CapturingProvider>();
    auto agent = std::make_shared<core::agent::Agent>(
        original_provider,
        tool_manager,
        test_support::make_workspace_session_context());

    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;
    agent->send_message(
        "keep this turn on one provider",
        [](const std::string&) {},
        [](const std::string&, const std::string&) {},
        [&] {
            {
                std::lock_guard lock(done_mutex);
                done = true;
            }
            done_cv.notify_one();
        });

    tool->wait_until_entered();
    agent->set_provider(replacement_provider);
    agent->set_active_provider_name("replacement");
    agent->set_active_model("replacement-model");
    tool->release();
    {
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(
            lock,
            std::chrono::seconds(3),
            [&] { return done; }));
    }

    CHECK(original_provider->call_count() == 2);
    CHECK(replacement_provider->requests_snapshot().empty());
}

TEST_CASE("Loading a malformed tool transcript keeps only its complete prefix",
          "[agent][history][load][regression]") {
    auto provider = std::make_shared<CapturingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    core::llm::Message tool_use{
        .role = "assistant",
        .content = "starting",
    };
    tool_use.tool_calls.push_back(core::llm::ToolCall{
        .id = "missing-result",
        .type = "function",
        .function = {
            .name = "grep_search",
            .arguments = "{}",
        },
    });
    agent->load_history(
        {
            core::llm::Message{.role = "user", .content = "keep me"},
            std::move(tool_use),
            core::llm::Message{.role = "assistant", .content = "interleaved"},
        },
        {},
        "BUILD");

    const auto restored = agent->get_history();
    REQUIRE(restored.size() == 1);
    CHECK(restored.front().role == "user");
    CHECK(restored.front().content == "keep me");

    send_and_wait(agent, "continue safely");
    REQUIRE(provider->requests_snapshot().size() == 1);
}

TEST_CASE("Loading a complete transcript scrubs malformed tool arguments",
          "[agent][history][load][tool-call][regression]") {
    auto provider = std::make_shared<CapturingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    core::llm::Message assistant{
        .role = "assistant",
        .tool_calls = {core::llm::ToolCall{
            .id = "call_replayed",
            .type = "function",
            .function = {
                .name = "edit",
                .arguments = "{\"path\":",
            },
        }},
    };
    core::llm::Message result{
        .role = "tool",
        .content = R"({"error":"Invalid tool arguments"})",
        .name = "edit",
        .tool_call_id = "call_replayed",
    };
    agent->load_history(
        {std::move(assistant), std::move(result)},
        {},
        "BUILD");

    const auto restored = agent->get_history();
    REQUIRE(restored.size() == 2);
    REQUIRE(restored.front().tool_calls.size() == 1);
    CHECK(restored.front().tool_calls.front().function.arguments == "{}");
}

TEST_CASE("Loading a legacy transcript removes nameless calls without truncating later history",
          "[agent][history][load][tool-call][replay][regression]") {
    auto provider = std::make_shared<CapturingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    core::llm::Message assistant{
        .role = "assistant",
        .content = "I will inspect the project.",
        .tool_calls = {
            {
                .id = "call_valid",
                .type = "function",
                .function = {.name = "read", .arguments = R"({"path":"README.md"})"},
            },
            {
                .id = "call_nameless",
                .type = "function",
                .function = {.name = "", .arguments = "{}"},
            },
        },
    };
    agent->load_history(
        {
            core::llm::Message{.role = "user", .content = "Inspect the project."},
            std::move(assistant),
            core::llm::Message{
                .role = "tool",
                .content = R"({"output":"README"})",
                .name = "read",
                .tool_call_id = "call_valid",
            },
            core::llm::Message{
                .role = "tool",
                .content = R"({"error":"Invalid tool arguments: tool not found"})",
                .tool_call_id = "call_nameless",
            },
            core::llm::Message{.role = "assistant", .content = "The README is present."},
        },
        {},
        "BUILD");

    const auto restored = agent->get_history();
    REQUIRE(restored.size() == 4);
    REQUIRE(restored[1].tool_calls.size() == 1);
    CHECK(restored[1].tool_calls.front().id == "call_valid");
    CHECK(restored[1].tool_calls.front().function.name == "read");
    CHECK(std::ranges::none_of(restored, [](const core::llm::Message& message) {
        return message.role == "tool" && message.tool_call_id == "call_nameless";
    }));
    CHECK(restored.back().content == "The README is present.");

    core::llm::ChatRequest claude_request;
    claude_request.model = "claude-opus-5";
    claude_request.messages = restored;
    const auto payload = core::llm::protocols::ClaudeSerializer::serialize(claude_request);
    CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("name":"")"));
}

TEST_CASE("Appending assistant tool history scrubs malformed arguments",
          "[agent][history][append][tool-call][regression]") {
    auto provider = std::make_shared<CapturingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    agent->append_history_message(core::llm::Message{
        .role = "assistant",
        .tool_calls = {core::llm::ToolCall{
            .id = "call_appended",
            .function = {
                .name = "edit",
                .arguments = "{\"path\":",
            },
        }},
    });
    agent->append_history_message(core::llm::Message{
        .role = "tool",
        .content = "{}",
        .name = "edit",
        .tool_call_id = "call_appended",
    });

    const auto history = agent->get_history();
    REQUIRE(history.size() == 2);
    REQUIRE(history.front().tool_calls.size() == 1);
    CHECK(history.front().tool_calls.front().function.arguments == "{}");
}

TEST_CASE("Agent exposes one delegation API even when the MCP registry is shared",
          "[agent][orchestration][tools]") {
    auto provider = std::make_shared<CapturingProvider>();
    auto& tools = core::tools::ToolManager::get_instance();
    tools.register_tool(std::make_shared<core::tools::TaskTool>());
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tools, test_support::make_workspace_session_context());
    send_and_wait(agent, "Inspect the available tools");
    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 1);
    CHECK(std::ranges::any_of(requests.front().tools, [](const auto& tool) { return tool.function.name == "task"; }));
    CHECK(std::ranges::none_of(requests.front().tools, [](const auto& tool) { return tool.function.name == "delegate_task"; }));
}

TEST_CASE("Agent runs writing subagents concurrently, as codex-rs agents share one checkout",
          "[agent][orchestration][parallel]") {
    auto provider = std::make_shared<ParallelExploreProvider>("general");
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());
    agent->set_permission_profile(core::agent::PermissionProfile::Autonomous);

    send_and_wait(agent, "Run independent parallel changes");

    CHECK(provider->completed() == 6);
    CHECK(provider->max_active() == core::agent::SubagentOrchestrator::kMaxParallelSubagents);
}

TEST_CASE("Agent runs independent explore subagents concurrently with a bounded fan-out",
          "[agent][orchestration][parallel]") {
    auto provider = std::make_shared<ParallelExploreProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());
    std::atomic<int> permission_requests{0};
    agent->set_permission_profile(core::agent::PermissionProfile::Interactive);
    agent->set_permission_fn([&](std::string_view, std::string_view) {
        permission_requests.fetch_add(1, std::memory_order_relaxed);
        return false;
    });

    send_and_wait(agent, "Run independent parallel explorations");

    CHECK(provider->completed() == 6);
    CHECK(permission_requests.load(std::memory_order_relaxed) == 0);
    CHECK(provider->max_active()
          == core::agent::SubagentOrchestrator::kMaxParallelSubagents);

    const auto history = agent->get_history();
    CHECK(std::ranges::count_if(history, [](const core::llm::Message& message) {
        return message.role == "tool" && message.name == "task";
    }) == 6);
}

TEST_CASE("Agent rejects overlapping turns", "[agent][loop]") {
    auto provider = std::make_shared<BlockingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    std::promise<void> first_done;
    std::thread first_turn([&]() {
        agent->send_message(
            "first",
            [](const std::string&) {},
            [](const std::string&, const std::string&) {},
            [&]() { first_done.set_value(); });
    });

    provider->wait_until_entered();

    std::string second_output;
    int second_done_count = 0;
    agent->send_message(
        "second",
        [&](const std::string& chunk) { second_output += chunk; },
        [](const std::string&, const std::string&) {},
        [&]() { ++second_done_count; });

    CHECK(second_done_count == 1);
    CHECK(second_output.find("another agent turn is already running") != std::string::npos);

    provider->release();
    REQUIRE(first_done.get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    first_turn.join();

    auto history = agent->get_history();
    std::erase_if(history, [](const core::llm::Message& message) {
        return message.synthetic;
    });
    REQUIRE(history.size() == 2);
    CHECK(history[0].role == "user");
    CHECK(history[0].content == "first");
    CHECK(history[1].role == "assistant");
    CHECK(history[1].content == "first done");
}

TEST_CASE("Agent enforces a per-turn model step bound", "[agent][loop]") {
    auto provider = std::make_shared<InfiniteToolLoopProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(std::make_shared<NoopLoopTool>());

    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());
    agent->set_loop_limits({.max_steps_per_turn = 3});

    std::mutex output_mutex;
    std::string streamed_text;
    std::atomic<int> done_calls{0};
    std::promise<void> done_promise;
    auto done_future = done_promise.get_future();

    agent->send_message(
        "Run until bounded.",
        [&](const std::string& chunk) {
            std::lock_guard lock(output_mutex);
            streamed_text += chunk;
        },
        [](const std::string&, const std::string&) {},
        [&]() {
            if (done_calls.fetch_add(1, std::memory_order_acq_rel) == 0) {
                done_promise.set_value();
            }
        });

    REQUIRE(done_future.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    CHECK(done_calls.load(std::memory_order_acquire) == 1);
    CHECK(provider->call_count() == 3);
    CHECK_THAT(streamed_text, Catch::Matchers::ContainsSubstring("step limit"));

    const auto history = agent->get_history();
    std::size_t tool_messages = 0;
    bool found_limit_message = false;
    for (const auto& message : history) {
        if (message.role == "tool") {
            ++tool_messages;
        }
        if (message.role == "assistant"
            && message.content.find("step limit") != std::string::npos) {
            found_limit_message = true;
        }
    }

    CHECK(tool_messages == 3);
    CHECK(found_limit_message);
}

TEST_CASE("Agent retracts in-progress output when the transport resets an attempt",
          "[agent][loop][retry]") {
    auto provider = std::make_shared<ResetThenRecoverProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context(
            core::context::SessionTransport::cli, "attempt-reset-journal"));
    const auto journal_root = std::filesystem::temp_directory_path()
        / ("filo-attempt-reset-" + std::to_string(::getpid()));
    std::filesystem::remove_all(journal_root);
    auto journal = std::make_shared<core::session::ExecutionJournal>(journal_root);
    agent->set_execution_journal(journal);

    std::mutex capture_mutex;
    std::string streamed_text;
    std::vector<std::string> status_logs;
    int reset_count = 0;
    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;

    agent->send_message(
        "continue the task",
        [&](const std::string& chunk) {
            std::lock_guard lock(capture_mutex);
            streamed_text += chunk;
        },
        [](const std::string&, const std::string&) {},
        [&]() {
            {
                std::lock_guard lock(done_mutex);
                done = true;
            }
            done_cv.notify_one();
        },
        core::agent::Agent::TurnCallbacks{
            .on_status_log = [&](const std::string& status) {
                std::lock_guard lock(capture_mutex);
                status_logs.push_back(status);
            },
            .on_attempt_reset = [&]() {
                std::lock_guard lock(capture_mutex);
                ++reset_count;
                streamed_text.clear();
            },
        });

    {
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(lock, std::chrono::seconds(5), [&]() { return done; }));
    }

    {
        std::lock_guard lock(capture_mutex);
        CHECK(streamed_text == "recovered after generation failure");
        REQUIRE(status_logs.size() == 1);
        CHECK_THAT(status_logs.front(),
                   Catch::Matchers::ContainsSubstring("retrying after a generation failure"));
        CHECK(reset_count == 1);
    }

    const auto history = agent->get_history();
    REQUIRE_FALSE(history.empty());
    CHECK(history.back().role == "assistant");
    CHECK(history.back().content == "recovered after generation failure");
    CHECK(history.back().tool_calls.empty());
    CHECK(history.back().continuation_items.empty());
    CHECK_FALSE(agent->last_turn_failed());

    // The journal keeps why the attempt restarted, not only that it did.
    std::vector<std::string> resets;
    for (const auto& line : journal->records("attempt-reset-journal")) {
        if (line.find(R"("event":"attempt_reset")") != std::string::npos) resets.push_back(line);
    }
    REQUIRE(resets.size() == 1);
    CHECK_THAT(resets.front(), Catch::Matchers::ContainsSubstring(R"("network":{"transport":"http")"));
    CHECK_THAT(resets.front(), Catch::Matchers::ContainsSubstring(R"("connection_reused":false)"));
    CHECK_THAT(resets.front(), Catch::Matchers::ContainsSubstring(R"("elapsed_ms":42)"));
    CHECK_THAT(resets.front(), Catch::Matchers::ContainsSubstring("retrying after a generation failure (1/3)"));
    std::filesystem::remove_all(journal_root);
}

namespace {

/// Runs one turn and returns what it streamed.
std::string run_looping_turn(const std::shared_ptr<core::agent::Agent>& agent) {
    std::mutex capture_mutex;
    std::string streamed_text;
    send_and_wait(agent, "write the file", {}, [&](const std::string& chunk) {
        std::lock_guard lock(capture_mutex);
        streamed_text += chunk;
    });
    std::lock_guard lock(capture_mutex);
    return streamed_text;
}

} // namespace

TEST_CASE("Agent goes on from before a reply loop", "[agent][loop][loop-guard]") {
    auto provider = std::make_shared<LoopingReasoningProvider>(/*looping_calls=*/1);
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    const std::string streamed = run_looping_turn(agent);

    // Three units per chunk: the 256-unit window fills on the 86th chunk.
    CHECK(provider->sent.load() == 86);
    CHECK(provider->calls.load() == 2);
    CHECK_THAT(streamed, Catch::Matchers::ContainsSubstring("the model's reasoning was stuck in a loop"));
    CHECK_THAT(streamed, Catch::Matchers::ContainsSubstring("Continuing from before the loop (1/2)"));
    CHECK_FALSE(agent->last_turn_failed());

    // The second request carries the answer before the loop and the notice,
    // never the loop itself.
    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 2);
    const auto& replay = requests[1].messages;
    REQUIRE(replay.size() >= 2);
    CHECK(replay[replay.size() - 2].role == "assistant");
    CHECK_THAT(replay[replay.size() - 2].content, Catch::Matchers::StartsWith("Looking at it."));
    CHECK(replay[replay.size() - 2].reasoning_content.find("Writing.") == std::string::npos);
    CHECK(replay.back().role == "user");
    CHECK_THAT(replay.back().content, Catch::Matchers::ContainsSubstring("repeating near-identical content"));

    const auto history = agent->get_history();
    REQUIRE_FALSE(history.empty());
    CHECK(history.back().content == "Done.");
}

TEST_CASE("Agent ends a turn whose replies keep looping", "[agent][loop][loop-guard]") {
    auto provider = std::make_shared<LoopingReasoningProvider>(/*looping_calls=*/100);
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    const std::string streamed = run_looping_turn(agent);

    // Two recoveries, then the third loop ends the turn.
    CHECK(provider->calls.load() == 3);
    CHECK(provider->cancelled.load());
    CHECK_THAT(streamed, Catch::Matchers::ContainsSubstring("(2/2)"));
    CHECK_THAT(streamed, Catch::Matchers::ContainsSubstring("Ask again."));
    CHECK(agent->last_turn_failed());
    const auto history = agent->get_history();
    REQUIRE_FALSE(history.empty());
    CHECK(history.back().role == "assistant");
    // The looped reasoning leaves the history; the answer before it and the notice remain.
    CHECK(history.back().reasoning_content.find("Writing.") == std::string::npos);
    CHECK_THAT(history.back().content, Catch::Matchers::StartsWith("Looking at it."));
    CHECK_THAT(history.back().content, Catch::Matchers::ContainsSubstring("stuck in a loop"));
}

TEST_CASE("Agent continues a turn the provider left open", "[agent][loop][responses][continuation]") {
    auto provider = std::make_shared<OpenTurnProvider>(/*open_calls=*/2);
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context(
            core::context::SessionTransport::cli, "open-turn-journal"));
    agent->set_active_provider_name("openai");
    const auto journal_root = std::filesystem::temp_directory_path()
        / ("filo-open-turn-" + std::to_string(::getpid()));
    std::filesystem::remove_all(journal_root);
    auto journal = std::make_shared<core::session::ExecutionJournal>(journal_root);
    agent->set_execution_journal(journal);

    std::mutex capture_mutex;
    std::string streamed_text;
    std::vector<std::string> status_logs;
    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;

    agent->send_message(
        "fix the bug",
        [&](const std::string& chunk) {
            std::lock_guard lock(capture_mutex);
            streamed_text += chunk;
        },
        [](const std::string&, const std::string&) {},
        [&]() {
            {
                std::lock_guard lock(done_mutex);
                done = true;
            }
            done_cv.notify_one();
        },
        core::agent::Agent::TurnCallbacks{
            .on_status_log = [&](const std::string& status) {
                std::lock_guard lock(capture_mutex);
                status_logs.push_back(status);
            },
        });

    {
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(lock, std::chrono::seconds(5), [&]() { return done; }));
    }

    CHECK(provider->call_count() == 3);
    CHECK_FALSE(agent->last_turn_failed());
    {
        std::lock_guard lock(capture_mutex);
        CHECK_THAT(streamed_text, Catch::Matchers::ContainsSubstring("part 1. "));
        CHECK_THAT(streamed_text, Catch::Matchers::ContainsSubstring("part 2. "));
        CHECK_THAT(streamed_text, Catch::Matchers::ContainsSubstring("the task is finished"));
        REQUIRE_FALSE(status_logs.empty());
        CHECK_THAT(status_logs.front(),
                   Catch::Matchers::ContainsSubstring("continuing automatically (1/5)"));
    }

    // Each continuation sends the conversation again as it stands, as Codex
    // samples again after end_turn=false: what arrived ends it, and no
    // message is added in the model's or the user's name.
    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 3);
    // The transport hands an open turn back only to a caller that asked.
    for (const auto& request : requests) {
        CHECK(request.continue_open_turns);
    }
    REQUIRE_FALSE(requests[1].messages.empty());
    CHECK(requests[1].messages.back().role == "assistant");
    CHECK(requests[1].messages.back().content == "part 1. ");
    CHECK(requests[2].messages.back().content == "part 2. ");
    CHECK(requests[2].messages.size() == requests[0].messages.size() + 2);

    // The journal keeps why each response left the turn open.
    std::size_t open_usages = 0;
    for (const auto& line : journal->records("open-turn-journal")) {
        if (line.find(R"("event":"usage")") != std::string::npos
            && line.find(R"("open_turn":"unfinished")") != std::string::npos) {
            ++open_usages;
        }
    }
    CHECK(open_usages == 2);
    std::filesystem::remove_all(journal_root);
}

TEST_CASE("Agent asks for a permitted alternative after a content filter",
          "[agent][loop][responses][continuation]") {
    // A provider may give its own form of the guidance; one that does not
    // keeps the plain message.
    const bool native_guidance = GENERATE(false, true);
    auto provider = std::make_shared<OpenTurnProvider>(
        /*open_calls=*/1, core::llm::OpenTurn::ContentFiltered, native_guidance);
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());
    agent->set_active_provider_name("openai");

    std::mutex capture_mutex;
    std::vector<std::string> status_logs;
    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;

    agent->send_message(
        "fix the bug",
        [](const std::string&) {},
        [](const std::string&, const std::string&) {},
        [&]() {
            {
                std::lock_guard lock(done_mutex);
                done = true;
            }
            done_cv.notify_one();
        },
        core::agent::Agent::TurnCallbacks{
            .on_status_log = [&](const std::string& status) {
                std::lock_guard lock(capture_mutex);
                status_logs.push_back(status);
            },
        });

    {
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(lock, std::chrono::seconds(5), [&]() { return done; }));
    }

    CHECK(provider->call_count() == 2);
    CHECK_FALSE(agent->last_turn_failed());
    {
        std::lock_guard lock(capture_mutex);
        REQUIRE_FALSE(status_logs.empty());
        CHECK_THAT(status_logs.front(),
                   Catch::Matchers::ContainsSubstring("content filter"));
        CHECK_THAT(status_logs.front(), Catch::Matchers::ContainsSubstring("(1/3)"));
    }

    // The retry tells the model what the provider asked it to hear.
    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 2);
    REQUIRE_FALSE(requests[1].messages.empty());
    const auto& guidance = requests[1].messages.back();
    CHECK(guidance.role == "user");
    CHECK(guidance.synthetic);
    CHECK_THAT(guidance.content, Catch::Matchers::ContainsSubstring("blocked by a content filter"));
    if (native_guidance) {
        REQUIRE(guidance.continuation_items.size() == 1);
        CHECK(guidance.continuation_items[0].kind == core::llm::kNativeMessageContinuationKind);
    } else {
        CHECK(guidance.continuation_items.empty());
    }
}

namespace {

/// Discards its first response the way Anthropic ends one that did not match
/// the request's schema: text and a complete strict call arrive first, then
/// the stop reason throws the whole response away.
class SchemaDiscardingProvider final : public core::llm::LLMProvider {
public:
    void stream_response(const core::llm::ChatRequest& request,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        {
            std::lock_guard lock(mutex_);
            requests_.push_back(request);
        }
        if (calls_.fetch_add(1, std::memory_order_acq_rel) == 0) {
            callback(core::llm::StreamChunk::make_content("Writing the file."));
            core::llm::ToolCall call;
            call.id = "toolu_discarded";
            call.function.name = "write_file";
            call.function.arguments = R"({"file_path":"discarded.txt","content":"x"})";
            callback(core::llm::StreamChunk::make_tools({call}));
            callback(core::llm::StreamChunk::make_final(
                "schema_enforcement_failed", false, core::llm::OpenTurn::Discarded));
            return;
        }
        callback(core::llm::StreamChunk::make_content("the task is finished"));
        callback(core::llm::StreamChunk::make_final("end_turn"));
    }

    [[nodiscard]] std::vector<core::llm::ChatRequest> requests_snapshot() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }

private:
    mutable std::mutex mutex_;
    std::vector<core::llm::ChatRequest> requests_;
    std::atomic<int> calls_{0};
};

} // namespace

TEST_CASE("Agent sends a request again after the provider discards the reply",
          "[agent][loop][schema]") {
    auto provider = std::make_shared<SchemaDiscardingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager, test_support::make_workspace_session_context());
    agent->set_active_provider_name("claude");

    std::mutex capture_mutex;
    std::string streamed_text;
    std::vector<std::string> status_logs;
    int reset_count = 0;
    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;

    agent->send_message(
        "write the file",
        [&](const std::string& chunk) {
            std::lock_guard lock(capture_mutex);
            streamed_text += chunk;
        },
        [](const std::string&, const std::string&) {},
        [&]() {
            {
                std::lock_guard lock(done_mutex);
                done = true;
            }
            done_cv.notify_one();
        },
        core::agent::Agent::TurnCallbacks{
            .on_status_log = [&](const std::string& status) {
                std::lock_guard lock(capture_mutex);
                status_logs.push_back(status);
            },
            .on_attempt_reset = [&]() {
                std::lock_guard lock(capture_mutex);
                ++reset_count;
                streamed_text.clear();
            },
        });

    {
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(lock, std::chrono::seconds(5), [&]() { return done; }));
    }

    {
        std::lock_guard lock(capture_mutex);
        // What was shown of the discarded reply was taken back.
        CHECK(reset_count == 1);
        CHECK(streamed_text == "the task is finished");
        REQUIRE_FALSE(status_logs.empty());
        CHECK_THAT(status_logs.front(),
                   Catch::Matchers::ContainsSubstring("did not match the request's schema"));
    }

    // The same request went again, with nothing of the discarded reply.
    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 2);
    REQUIRE(requests[1].messages.size() == requests[0].messages.size());
    CHECK(requests[1].messages.back().role == "user");
    CHECK(requests[1].messages.back().content == requests[0].messages.back().content);

    // Its tool call never ran, and only the answer stays.
    const auto history = agent->get_history();
    for (const auto& message : history) {
        CHECK(message.role != "tool");
        CHECK(message.tool_calls.empty());
    }
    REQUIRE_FALSE(history.empty());
    CHECK(history.back().content == "the task is finished");
    CHECK_FALSE(agent->last_turn_failed());
}

TEST_CASE("Agent ends a turn that stays open with a notice at the continuation limit",
          "[agent][loop][responses][continuation]") {
    // Each way of leaving a turn open has its own bound.
    const auto [open_turn, expected_calls] = GENERATE(table<core::llm::OpenTurn, int>({
        {core::llm::OpenTurn::Unfinished, 6},
        {core::llm::OpenTurn::ContentFiltered, 4},
    }));
    auto provider = std::make_shared<OpenTurnProvider>(/*open_calls=*/1000, open_turn);
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());
    agent->set_active_provider_name("openai");

    std::mutex capture_mutex;
    std::string streamed_text;
    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;

    agent->send_message(
        "fix the bug",
        [&](const std::string& chunk) {
            std::lock_guard lock(capture_mutex);
            streamed_text += chunk;
        },
        [](const std::string&, const std::string&) {},
        [&]() {
            {
                std::lock_guard lock(done_mutex);
                done = true;
            }
            done_cv.notify_one();
        },
        core::agent::Agent::TurnCallbacks{});

    {
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(lock, std::chrono::seconds(10), [&]() { return done; }));
    }

    // One request plus the bounded continuations, then the turn ends.
    CHECK(provider->call_count() == expected_calls);
    std::lock_guard lock(capture_mutex);
    CHECK_THAT(streamed_text, Catch::Matchers::ContainsSubstring("continuation limit was reached"));
}

TEST_CASE("Agent continues an answer the transport cut", "[agent][loop][qwen]") {
    auto provider = std::make_shared<CutStreamProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());
    agent->set_active_provider_name("qwen-token-plan");

    std::mutex capture_mutex;
    std::string streamed_text;
    std::vector<std::string> status_logs;
    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;

    agent->send_message(
        "write a long answer",
        [&](const std::string& chunk) {
            std::lock_guard lock(capture_mutex);
            streamed_text += chunk;
        },
        [](const std::string&, const std::string&) {},
        [&]() {
            {
                std::lock_guard lock(done_mutex);
                done = true;
            }
            done_cv.notify_one();
        },
        core::agent::Agent::TurnCallbacks{
            .on_status_log = [&](const std::string& status) {
                std::lock_guard lock(capture_mutex);
                status_logs.push_back(status);
            },
        });

    {
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(lock, std::chrono::seconds(5), [&]() { return done; }));
    }

    {
        std::lock_guard lock(capture_mutex);
        // The answer the user sees is the whole answer: the prefix that
        // arrived plus the continuation, with the transport notice kept out
        // of it.
        CHECK_THAT(streamed_text, Catch::Matchers::ContainsSubstring("the answer started"));
        CHECK_THAT(streamed_text, Catch::Matchers::ContainsSubstring("and then it finished"));
        CHECK(streamed_text.find("stream ended before the terminal event") == std::string::npos);
        REQUIRE_FALSE(status_logs.empty());
        CHECK_THAT(status_logs.front(),
                   Catch::Matchers::ContainsSubstring("continuing automatically (1/3)"));
    }

    CHECK(provider->call_count() == 2);
    CHECK_FALSE(agent->last_turn_failed());

    // The model is asked to resume from what arrived, not to start over.
    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 2);
    REQUIRE_FALSE(requests[1].messages.empty());
    const auto& recovery_message = requests[1].messages.back();
    CHECK(recovery_message.role == "user");
    CHECK_THAT(recovery_message.content,
               Catch::Matchers::ContainsSubstring("The connection dropped mid-response"));
    const auto& prefix_message = requests[1].messages[requests[1].messages.size() - 2];
    CHECK(prefix_message.role == "assistant");
    CHECK(prefix_message.content == "the answer started");

    const auto history = agent->get_history();
    bool found_recovery_prompt = false;
    for (const auto& message : history) {
        if (message.role == "user"
            && message.content.find("The connection dropped mid-response") != std::string::npos) {
            found_recovery_prompt = true;
        }
        CHECK(message.content.find("stream ended before the terminal event") == std::string::npos);
    }
    CHECK(found_recovery_prompt);
}

TEST_CASE("Agent goes on from a reply the provider cut for repetition", "[agent][loop][mimo]") {
    const auto [cuts, partial_content, expected_requests, expected_text] =
        GENERATE(table<int, std::string, std::size_t, std::string>({
            {1, "so far", 2, "the whole answer"},
            {100, "so far", 3, "kept repeating itself; this answer may be incomplete"},
            {100, "", 3, "stop_reason=repetition_truncation"},
        }));
    CAPTURE(cuts, partial_content);
    auto provider = std::make_shared<RepetitionCutProvider>(cuts, partial_content);
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        core::tools::ToolManager::get_instance(),
        test_support::make_workspace_session_context());
    agent->set_active_provider_name("mimo");

    std::mutex capture_mutex;
    std::string streamed_text;
    std::promise<void> done;
    agent->send_message(
        "explain",
        [&](const std::string& chunk) {
            std::lock_guard lock(capture_mutex);
            streamed_text += chunk;
        },
        [](const std::string&, const std::string&) {},
        [&]() { done.set_value(); });
    REQUIRE(done.get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready);

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == expected_requests);
    CHECK_THAT(requests[1].messages.back().content,
               Catch::Matchers::ContainsSubstring("repeating near-identical content"));
    std::lock_guard lock(capture_mutex);
    CHECK_THAT(streamed_text, Catch::Matchers::ContainsSubstring(expected_text));
}

TEST_CASE("Agent automatically recovers from truncated Claude turns",
          "[agent][loop][claude]") {
    auto provider = std::make_shared<RecoveringMaxOutputProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());
    agent->set_active_provider_name("claude");

    std::mutex capture_mutex;
    std::string streamed_text;
    std::vector<std::string> status_logs;
    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;

    agent->send_message(
        "complete a tool-heavy task",
        [&](const std::string& chunk) {
            std::lock_guard lock(capture_mutex);
            streamed_text += chunk;
        },
        [](const std::string&, const std::string&) {},
        [&]() {
            {
                std::lock_guard lock(done_mutex);
                done = true;
            }
            done_cv.notify_one();
        },
        core::agent::Agent::TurnCallbacks{
            .on_status_log = [&](const std::string& status) {
                std::lock_guard lock(capture_mutex);
                status_logs.push_back(status);
            },
        });

    {
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(lock, std::chrono::seconds(5), [&]() { return done; }));
    }

    {
        std::lock_guard lock(capture_mutex);
        CHECK_THAT(streamed_text, Catch::Matchers::ContainsSubstring("continued after recovery"));
        CHECK(streamed_text.find("ended this turn with no visible text") == std::string::npos);
        REQUIRE(status_logs.size() == 1);
        CHECK_THAT(status_logs.front(),
                   Catch::Matchers::ContainsSubstring("continuing automatically (1/3)"));
    }

    CHECK(provider->call_count() == 2);

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 2);
    REQUIRE_FALSE(requests[1].messages.empty());
    const auto& recovery_message = requests[1].messages.back();
    CHECK(recovery_message.role == "user");
    CHECK_THAT(recovery_message.content,
               Catch::Matchers::ContainsSubstring("Output token limit hit"));

    const auto history = agent->get_history();
    bool found_recovery_prompt = false;
    bool found_final_assistant = false;
    bool found_empty_turn_notice = false;
    for (const auto& message : history) {
        if (message.role == "user"
            && message.content.find("Output token limit hit") != std::string::npos) {
            found_recovery_prompt = true;
        }
        if (message.role == "assistant"
            && message.content.find("continued after recovery") != std::string::npos) {
            found_final_assistant = true;
        }
        if (message.role == "assistant"
            && message.content.find("ended this turn with no visible text") != std::string::npos) {
            found_empty_turn_notice = true;
        }
    }

    CHECK(found_recovery_prompt);
    CHECK(found_final_assistant);
    CHECK_FALSE(found_empty_turn_notice);
}

TEST_CASE("Agent bounds automatic recovery for repeated truncated Claude turns",
          "[agent][loop][claude]") {
    auto provider = std::make_shared<AlwaysMaxOutputProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());
    agent->set_active_provider_name("claude");

    std::mutex capture_mutex;
    std::string streamed_text;
    std::vector<std::string> status_logs;
    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;

    agent->send_message(
        "repeat truncation",
        [&](const std::string& chunk) {
            std::lock_guard lock(capture_mutex);
            streamed_text += chunk;
        },
        [](const std::string&, const std::string&) {},
        [&]() {
            {
                std::lock_guard lock(done_mutex);
                done = true;
            }
            done_cv.notify_one();
        },
        core::agent::Agent::TurnCallbacks{
            .on_status_log = [&](const std::string& status) {
                std::lock_guard lock(capture_mutex);
                status_logs.push_back(status);
            },
        });

    {
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(lock, std::chrono::seconds(5), [&]() { return done; }));
    }

    CHECK(provider->call_count() == 4);

    {
        std::lock_guard lock(capture_mutex);
        REQUIRE(status_logs.size() == 3);
        CHECK_THAT(status_logs.back(),
                   Catch::Matchers::ContainsSubstring("continuing automatically (3/3)"));
        CHECK_THAT(streamed_text,
                   Catch::Matchers::ContainsSubstring("claude ended this turn"));
        CHECK_THAT(streamed_text,
                   Catch::Matchers::ContainsSubstring("stream ended before the provider completed a tool call"));
    }

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 4);
    int recovery_prompt_count = 0;
    for (const auto& request : requests) {
        if (!request.messages.empty()
            && request.messages.back().role == "user"
            && request.messages.back().content.find("Output token limit hit") != std::string::npos) {
            ++recovery_prompt_count;
        }
    }
    CHECK(recovery_prompt_count == 3);
}

TEST_CASE("Agent keeps stable prompt prefix cached across turns", "[agent][prompt]") {
    TempDir tmp{
        std::filesystem::temp_directory_path()
        / std::format("filo_prompt_cache_test_{}", std::chrono::steady_clock::now().time_since_epoch().count())
    };
    ScopedCurrentPath scoped_cwd(tmp.path());

    {
        std::ofstream alpha(tmp.path() / "alpha.txt");
        alpha << "alpha\n";
    }

    auto provider = std::make_shared<CapturingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    const auto session_context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = tmp.path(),
            .additional = {},
            .enforce = true,
            .version = 1,
        },
        core::context::SessionTransport::cli,
        "prompt-cache-session");
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        session_context);

    send_and_wait(agent, "first");

    {
        std::ofstream beta(tmp.path() / "beta.txt");
        beta << "beta\n";
    }

    send_and_wait(agent, "second");

    {
        std::ofstream beta(tmp.path() / "beta.txt", std::ios::trunc);
        beta << "beta changed without changing repository facts\n";
    }

    send_and_wait(agent, "third");

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 3);
    REQUIRE_FALSE(requests[0].messages.empty());
    REQUIRE_FALSE(requests[1].messages.empty());
    REQUIRE_FALSE(requests[2].messages.empty());
    REQUIRE(requests[0].messages[0].role == "system");
    REQUIRE(requests[1].messages[0].role == "system");
    REQUIRE(requests[2].messages[0].role == "system");

    const auto& first_system_prompt = requests[0].messages[0].content;
    const auto& second_system_prompt = requests[1].messages[0].content;
    const auto& third_system_prompt = requests[2].messages[0].content;
    const auto first_prompt_plan = requests[0].prompt_plan.render();
    const auto second_prompt_plan = requests[1].prompt_plan.render();
    const auto third_prompt_plan = requests[2].prompt_plan.render();

    CHECK(first_system_prompt == second_system_prompt);
    CHECK(second_system_prompt == third_system_prompt);
    CHECK(first_prompt_plan == second_prompt_plan);
    CHECK(second_prompt_plan == third_prompt_plan);
    CHECK(first_prompt_plan == first_system_prompt);
    CHECK(first_system_prompt.find("[Project Context]") == std::string::npos);
    CHECK(first_system_prompt.find("alpha.txt") == std::string::npos);
    CHECK(second_system_prompt.find("beta.txt") == std::string::npos);
    CHECK(second_prompt_plan.find("beta.txt") == std::string::npos);

    const auto synthetic_messages = [](const core::llm::ChatRequest& request) {
        std::vector<core::llm::Message> messages;
        std::ranges::copy_if(
            request.messages,
            std::back_inserter(messages),
            [](const core::llm::Message& message) {
                return core::agent::is_repository_context_message(message);
            });
        return messages;
    };
    const auto first_context = synthetic_messages(requests[0]);
    const auto second_context = synthetic_messages(requests[1]);
    const auto third_context = synthetic_messages(requests[2]);
    REQUIRE(first_context.size() == 1);
    REQUIRE(second_context.size() == 2);
    REQUIRE(third_context.size() == 2);
    CHECK_THAT(first_context[0].content, Catch::Matchers::ContainsSubstring("alpha.txt"));
    CHECK_THAT(second_context[1].content,
               Catch::Matchers::ContainsSubstring("[Project Context Update]"));
    CHECK_THAT(second_context[1].content, Catch::Matchers::ContainsSubstring("beta.txt"));
    CHECK(second_context[1].content.find("Status:") == std::string::npos);

    REQUIRE(requests[1].messages.size() >= requests[0].messages.size());
    for (std::size_t i = 0; i < requests[0].messages.size(); ++i) {
        CHECK(requests[1].messages[i].role == requests[0].messages[i].role);
        CHECK(requests[1].messages[i].content == requests[0].messages[i].content);
        CHECK(requests[1].messages[i].synthetic == requests[0].messages[i].synthetic);
    }

    const auto first_payload =
        core::llm::protocols::ClaudeSerializer::serialize(requests[0]);
    const auto second_payload =
        core::llm::protocols::ClaudeSerializer::serialize(requests[1]);
    const auto third_payload =
        core::llm::protocols::ClaudeSerializer::serialize(requests[2]);
    const auto first_messages = first_payload.find(R"(,"messages":[)");
    const auto second_messages = second_payload.find(R"(,"messages":[)");
    const auto third_messages = third_payload.find(R"(,"messages":[)");
    REQUIRE(first_messages != std::string::npos);
    REQUIRE(second_messages != std::string::npos);
    REQUIRE(third_messages != std::string::npos);
    // `cch` signs the whole body, so it differs on every request by design;
    // everything else before the messages must stay byte-identical.
    const auto unsigned_prefix = [](const std::string& payload, std::size_t end) {
        auto prefix = payload.substr(0, end);
        if (const auto token = prefix.find("cch="); token != std::string::npos) prefix.replace(token + 4, 5, "00000");
        return prefix;
    };
    CHECK(unsigned_prefix(first_payload, first_messages)
          == unsigned_prefix(second_payload, second_messages));
    CHECK(unsigned_prefix(second_payload, second_messages)
          == unsigned_prefix(third_payload, third_messages));
}

TEST_CASE("Agent keeps live task state out of the cached prompt prefix",
          "[agent][prompt][cache]") {
    TempDir tmp{
        std::filesystem::temp_directory_path()
        / std::format("filo_prompt_task_state_{}",
                      std::chrono::steady_clock::now().time_since_epoch().count())
    };
    ScopedCurrentPath scoped_cwd(tmp.path());

    auto provider = std::make_shared<CapturingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    const auto session_context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = tmp.path(),
            .additional = {},
            .enforce = true,
            .version = 1,
        },
        core::context::SessionTransport::cli,
        "prompt-task-state-session");
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        session_context);

    std::string graph_state = "GRAPH_V1";
    agent->set_goal_graph_context_fn([&graph_state] { return graph_state; });

    send_and_wait(agent, "QUESTION_ALPHA");
    graph_state = "GRAPH_V2";
    send_and_wait(agent, "QUESTION_BETA");
    send_and_wait(agent, "QUESTION_GAMMA");

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 3);
    const auto& first_plan = requests[0].prompt_plan;
    const auto& second_plan = requests[1].prompt_plan;

    // The task state is the plan's Dynamic tail, frozen for the conversation:
    // Anthropic and Codex wires place the whole system prompt ahead of the
    // conversation, so a churning tail would re-write the entire conversation
    // to the provider's cache at every change.
    CHECK_THAT(first_plan.render_from(core::context::PromptStability::Dynamic),
               Catch::Matchers::ContainsSubstring("GRAPH_V1"));
    CHECK(first_plan.render() == second_plan.render());
    CHECK(first_plan.render() == requests[2].prompt_plan.render());
    CHECK(first_plan.render_through(core::context::PromptStability::Session)
              .find("GRAPH_") == std::string::npos);

    // The change reaches the model once, as an update ahead of the prompt it
    // applies to, and an unchanged state is not repeated.
    const auto updates = [](const core::llm::ChatRequest& request) {
        std::vector<std::size_t> found;
        for (std::size_t i = 0; i < request.messages.size(); ++i) {
            if (request.messages[i].content.starts_with("[Task State Update]")) found.push_back(i);
        }
        return found;
    };
    CHECK(updates(requests[0]).empty());
    const auto second_updates = updates(requests[1]);
    REQUIRE(second_updates.size() == 1);
    const auto& update = requests[1].messages[second_updates.front()];
    CHECK(update.synthetic);
    CHECK_THAT(update.content, Catch::Matchers::ContainsSubstring("GRAPH_V2"));
    CHECK(requests[1].messages.back().content.contains("QUESTION_BETA"));
    CHECK(second_updates.front() < requests[1].messages.size() - 1);
    CHECK(updates(requests[2]) == second_updates);

    // The system message keeps the full render for legacy consumers; the wire
    // layout is the serializer's job.
    CHECK(requests[0].messages[0].content == first_plan.render());

    // On the wire the task state appears only after the conversation, as the
    // trailing system message — outside the prefix an implicit cache keys on.
    core::llm::Serializer::Options options;
    options.system_prompt_layout =
        core::llm::Serializer::SystemPromptLayout::DynamicTail;
    const auto first_payload = core::llm::Serializer::serialize(requests[0], options);
    const auto graph_at = first_payload.find("GRAPH_V1");
    const auto question_at = first_payload.find("QUESTION_ALPHA");
    REQUIRE(graph_at != std::string::npos);
    REQUIRE(question_at != std::string::npos);
    CHECK(graph_at > question_at);
    CHECK(first_payload.find("GRAPH_V1", graph_at + 1) == std::string::npos);
}

TEST_CASE("Agent keeps attached files out of the stable prompt prefix",
          "[agent][prompt][attachments]") {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    TempDir tmp{std::filesystem::temp_directory_path()
                / std::format("filo_prompt_attach_project_{}", stamp)};
    TempDir outside{std::filesystem::temp_directory_path()
                    / std::format("filo_prompt_attach_outside_{}", stamp)};
    ScopedCurrentPath scoped_cwd(tmp.path());
    const auto screenshot = outside.path() / "Screenshot.png";
    {
        std::ofstream out(screenshot, std::ios::binary);
        out << "png-bytes";
    }
    std::filesystem::create_directories(outside.path() / "library");

    auto provider = std::make_shared<CapturingProvider>();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        core::tools::ToolManager::get_instance(),
        test_support::make_session_context(
            core::workspace::WorkspaceSnapshot{
                .primary = tmp.path(),
                .enforce = true,
                .version = 1,
            },
            core::context::SessionTransport::cli,
            "prompt-attach-session"));

    send_and_wait(agent, "first");
    REQUIRE(agent->grant_workspace_paths({screenshot}) == 1);
    REQUIRE(agent->workspace_snapshot().allows_read(screenshot));
    send_and_wait(agent, "second");
    REQUIRE(agent->grant_workspace_paths({outside.path() / "library"}) == 1);
    send_and_wait(agent, "third");

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 3);
    const auto first = requests[0].prompt_plan.render();
    const auto second = requests[1].prompt_plan.render();
    const auto third = requests[2].prompt_plan.render();

    // Attaching a file leaves the cached prefix byte-identical ...
    CHECK(first == second);
    CHECK(second.find("Screenshot.png") == std::string::npos);
    CHECK(second.find("Additional directories:") == std::string::npos);
    // ... and so does a real directory, which an update names instead.
    CHECK(third == second);
    const auto update = std::ranges::find_if(requests[2].messages, [](const auto& message) {
        return message.synthetic && message.content.starts_with("[Session Update]");
    });
    REQUIRE(update != requests[2].messages.end());
    CHECK_THAT(update->content, Catch::Matchers::ContainsSubstring("library"));
    CHECK(update->content.find("Screenshot.png") == std::string::npos);
}

TEST_CASE("Agent exposes write_todos and injects its current plan", "[agent][prompt][todos]") {
    auto provider = std::make_shared<CapturingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    const auto added = agent->add_todo("Inspect the request pipeline");
    REQUIRE(added.has_value());
    send_and_wait(agent, "continue");

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 1);
    CHECK(std::ranges::any_of(requests[0].tools, [](const core::llm::Tool& tool) {
        return tool.function.name == core::tools::names::kWriteTodos;
    }));
    const auto prompt = requests[0].prompt_plan.render();
    CHECK_THAT(prompt, Catch::Matchers::ContainsSubstring("Current task plan"));
    CHECK_THAT(prompt, Catch::Matchers::ContainsSubstring("t1: Inspect the request pipeline"));
}

TEST_CASE("Agent restores repository snapshot continuity across resume",
          "[agent][prompt][resume]") {
    TempDir tmp{
        std::filesystem::temp_directory_path()
        / std::format("filo_prompt_resume_test_{}",
                      std::chrono::steady_clock::now().time_since_epoch().count())
    };
    {
        std::ofstream alpha(tmp.path() / "alpha.txt");
        alpha << "alpha\n";
    }

    auto& tool_manager = core::tools::ToolManager::get_instance();
    const auto session_context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = tmp.path(),
            .additional = {},
            .enforce = true,
            .version = 1,
        },
        core::context::SessionTransport::cli,
        "prompt-resume-session");

    auto first_provider = std::make_shared<CapturingProvider>();
    auto first_agent = std::make_shared<core::agent::Agent>(
        first_provider, tool_manager, session_context);
    send_and_wait(first_agent, "first");
    const auto saved_history = first_agent->get_history();
    const auto initial_context_count = std::ranges::count_if(
        saved_history,
        core::agent::is_repository_context_message);
    REQUIRE(initial_context_count == 1);
    const auto initial_context = std::ranges::find_if(
        saved_history,
        core::agent::is_repository_context_message);
    REQUIRE(initial_context != saved_history.end());
    CHECK_FALSE(initial_context->input_text.empty());

    auto resumed_provider = std::make_shared<CapturingProvider>();
    auto resumed_agent = std::make_shared<core::agent::Agent>(
        resumed_provider, tool_manager, session_context);
    resumed_agent->load_history(saved_history, {}, "BUILD");
    send_and_wait(resumed_agent, "second");

    {
        std::ofstream beta(tmp.path() / "beta.txt");
        beta << "beta\n";
    }
    send_and_wait(resumed_agent, "third");

    const auto requests = resumed_provider->requests_snapshot();
    REQUIRE(requests.size() == 2);
    CHECK(std::ranges::count_if(
              requests[0].messages,
              core::agent::is_repository_context_message) == 1);
    CHECK(std::ranges::count_if(
              requests[1].messages,
              core::agent::is_repository_context_message) == 2);
    CHECK(std::ranges::count_if(
              requests[1].messages,
              [](const core::llm::Message& message) {
                  return core::agent::is_repository_context_message(message)
                      && !message.input_text.empty();
              }) == 1);
}

TEST_CASE("Agent project context follows the explicit SessionContext workspace",
          "[agent][prompt][workspace]") {
    const auto base = std::filesystem::temp_directory_path()
        / std::format("filo_agent_session_workspace_{}",
                      std::chrono::steady_clock::now().time_since_epoch().count());
    TempDir workspace_dir(base / "workspace");
    TempDir cwd_dir(base / "cwd");

    {
        std::ofstream workspace_file(workspace_dir.path() / "workspace_marker.txt");
        workspace_file << "workspace\n";
    }
    {
        std::ofstream cwd_file(cwd_dir.path() / "cwd_marker.txt");
        cwd_file << "cwd\n";
    }

    ScopedCurrentPath scoped_cwd(cwd_dir.path());

    auto provider = std::make_shared<CapturingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    const auto session_context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = workspace_dir.path(),
            .additional = {},
            .enforce = true,
            .version = 1,
        },
        core::context::SessionTransport::cli,
        "agent-workspace-session");
    auto agent = std::make_shared<core::agent::Agent>(provider, tool_manager, session_context);

    send_and_wait(agent, "hello");

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 1);
    REQUIRE_FALSE(requests[0].messages.empty());
    REQUIRE(requests[0].messages[0].role == "system");

    const auto& system_prompt = requests[0].messages[0].content;
    CHECK(system_prompt.find("workspace_marker.txt") == std::string::npos);
    const auto context_message = std::ranges::find_if(
        requests[0].messages,
        [](const core::llm::Message& message) {
            return core::agent::is_repository_context_message(message);
        });
    REQUIRE(context_message != requests[0].messages.end());
    CHECK(context_message->content.find("workspace_marker.txt") != std::string::npos);
    CHECK(context_message->content.find("cwd_marker.txt") == std::string::npos);
}

TEST_CASE("Agent loads FILO steering files into the system prompt",
          "[agent][prompt][steering]") {
    const auto base = std::filesystem::temp_directory_path()
        / std::format("filo_agent_steering_{}",
                      std::chrono::steady_clock::now().time_since_epoch().count());
    TempDir workspace_dir(base / "workspace");

    {
        std::ofstream filo_md(workspace_dir.path() / "FILO.md");
        filo_md << "Project steering from FILO.md\n";
    }
    {
        std::ofstream agents_md(workspace_dir.path() / "AGENTS.md");
        agents_md << "Repository rules from AGENTS.md\n";
    }
    {
        std::filesystem::create_directories(workspace_dir.path() / ".filo" / "steering");
        std::ofstream steering_md(workspace_dir.path() / ".filo" / "steering" / "backend.md");
        steering_md << "Backend steering document\n";
    }

    auto provider = std::make_shared<CapturingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    const auto session_context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = workspace_dir.path(),
            .additional = {},
            .enforce = true,
            .version = 1,
        },
        core::context::SessionTransport::cli,
        "agent-steering-session");
    auto agent = std::make_shared<core::agent::Agent>(provider, tool_manager, session_context);

    send_and_wait(agent, "hello");

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 1);
    REQUIRE_FALSE(requests[0].messages.empty());

    const auto& system_prompt = requests[0].messages[0].content;
    CHECK(system_prompt.find("[Project Steering]") != std::string::npos);
    CHECK(system_prompt.find("FILO.md") != std::string::npos);
    CHECK(system_prompt.find("AGENTS.md") != std::string::npos);
    CHECK(system_prompt.find("backend.md") != std::string::npos);
    CHECK(system_prompt.find("Project steering from FILO.md") != std::string::npos);
}

TEST_CASE("Agent loads AGENTS.md hierarchically from repo root to workspace root",
          "[agent][prompt][steering]") {
    const auto base = std::filesystem::temp_directory_path()
        / std::format("filo_agent_hierarchical_{}",
                      std::chrono::steady_clock::now().time_since_epoch().count());
    TempDir repo_dir(base / "repo");
    const auto workspace_dir = repo_dir.path() / "workspace" / "crate_a";
    std::filesystem::create_directories(workspace_dir);

    {
        std::filesystem::create_directories(repo_dir.path() / ".git");
    }
    {
        std::ofstream root_agents(repo_dir.path() / "AGENTS.md");
        root_agents << "Repository-wide rules\n";
    }
    {
        std::ofstream nested_agents(workspace_dir / "AGENTS.md");
        nested_agents << "Crate-specific rules\n";
    }

    auto provider = std::make_shared<CapturingProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    const auto session_context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = workspace_dir,
            .additional = {},
            .enforce = true,
            .version = 1,
        },
        core::context::SessionTransport::cli,
        "agent-hierarchical-steering-session");
    auto agent = std::make_shared<core::agent::Agent>(provider, tool_manager, session_context);

    send_and_wait(agent, "hello");

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 1);
    REQUIRE_FALSE(requests[0].messages.empty());

    const auto& system_prompt = requests[0].messages[0].content;
    const auto root_pos = system_prompt.find("Repository-wide rules");
    const auto nested_pos = system_prompt.find("Crate-specific rules");

    CHECK(root_pos != std::string::npos);
    CHECK(nested_pos != std::string::npos);
    CHECK(root_pos < nested_pos);
    CHECK(system_prompt.find("workspace/crate_a/AGENTS.md") != std::string::npos);
}

TEST_CASE("Agent enforces per-turn model and tool constraints",
          "[agent][turn][constraints]") {
    auto provider = std::make_shared<CapturingProvider>();
    core::tools::ToolManager tool_manager;
    tool_manager.register_tool(std::make_shared<NamedNoopTool>("allowed_tool"));
    tool_manager.register_tool(std::make_shared<NamedNoopTool>("blocked_tool"));

    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    send_and_wait(
        agent,
        "use constrained tools",
        core::agent::Agent::TurnCallbacks{
            .model_override = "skill-model",
            .allowed_tools = {"allowed_tool"},
        });

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 1);
    CHECK(requests[0].model == "skill-model");

    std::vector<std::string> tool_names;
    tool_names.reserve(requests[0].tools.size());
    for (const auto& tool : requests[0].tools) {
        tool_names.push_back(tool.function.name);
    }

    CHECK(std::ranges::find(tool_names, std::string("allowed_tool")) != tool_names.end());
    CHECK(std::ranges::find(tool_names, std::string("blocked_tool")) == tool_names.end());
    CHECK(std::ranges::find(tool_names, std::string("task")) == tool_names.end());
}

TEST_CASE("Agent writes the prompt for the model each turn targets",
          "[agent][turn][model_guidance]") {
    auto provider = std::make_shared<CapturingProvider>();
    core::tools::ToolManager tool_manager;
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());
    agent->set_active_model("gpt-6.2-sol");

    send_and_wait(agent, "this is broken");
    send_and_wait(agent, "and this", core::agent::Agent::TurnCallbacks{
        .model_override = "claude-opus-5-5",
    });
    send_and_wait(agent, "back to the active model");

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 3);
    const auto prompt = [&](std::size_t i) { return requests[i].prompt_plan.render(); };
    constexpr std::string_view kSharedRule = "do not edit unless asked";

    CHECK(prompt(0).find("You are Codex, an agent based on GPT-6") != std::string::npos);
    CHECK(prompt(0).find("Autonomy and persistence") != std::string::npos);
    CHECK(prompt(0).find("<collaboration_mode>") != std::string::npos);
    CHECK(prompt(0).find(kSharedRule) == std::string::npos);
    CHECK(prompt(0).find("smallest correct change") == std::string::npos);
    // The history's system message says the same as the plan.
    CHECK(requests[0].messages[0].content.find("You are Codex, an agent based on GPT-6")
          != std::string::npos);

    CHECK(requests[1].model == "claude-opus-5-5");
    CHECK(prompt(1).find("You are Codex") == std::string::npos);
    CHECK(prompt(1).find(kSharedRule) != std::string::npos);

    CHECK(prompt(2).find("Autonomy and persistence") != std::string::npos);
}

namespace {

/// Answers each request through @c respond, after recording it.
class ScriptedProvider : public core::llm::LLMProvider {
public:
    std::function<void(std::size_t, const core::llm::ChatRequest&,
                       const std::function<void(const core::llm::StreamChunk&)>&)> respond;

    void stream_response(
        const core::llm::ChatRequest& request,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        std::size_t index = 0;
        {
            std::lock_guard lock(mutex_);
            index = requests_.size();
            requests_.push_back(request);
        }
        respond(index, request, callback);
    }

    [[nodiscard]] std::vector<core::llm::ChatRequest> requests_snapshot() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }

private:
    mutable std::mutex mutex_;
    std::vector<core::llm::ChatRequest> requests_;
};

[[nodiscard]] bool offers(const core::llm::ChatRequest& request, std::string_view name) {
    return std::ranges::any_of(request.tools, [&](const core::llm::Tool& tool) {
        return tool.function.name == name;
    });
}

} // namespace

TEST_CASE("A Codex-instructed turn reads a message the user sends while it runs",
          "[agent][turn][steering]") {
    auto provider = std::make_shared<ScriptedProvider>();
    core::tools::ToolManager tool_manager;
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager, test_support::make_workspace_session_context());
    agent->set_active_model("gpt-6.2-sol");
    CHECK_FALSE(agent->steer({.role = "user", .content = "no turn runs"}));

    std::atomic<bool> steered{false};
    provider->respond = [&](std::size_t index, const core::llm::ChatRequest&,
                            const auto& callback) {
        if (index == 0) {
            // The user answers while the model is still producing its answer.
            steered = agent->steer({.role = "user", .content = "use Postgres"});
            callback(core::llm::StreamChunk::make_content("Done, assuming SQLite."));
        } else {
            callback(core::llm::StreamChunk::make_content("Switched to Postgres."));
        }
        callback(core::llm::StreamChunk::make_final());
    };
    send_and_wait(agent, "set up the database");

    CHECK(steered.load());
    const auto requests = provider->requests_snapshot();
    // The turn took another step to answer instead of ending.
    REQUIRE(requests.size() == 2);
    const auto& messages = requests[1].messages;
    REQUIRE(messages.size() >= 2);
    CHECK(messages[messages.size() - 2].role == "assistant");
    CHECK(messages.back().role == "user");
    CHECK(messages.back().content == "use Postgres");
}

TEST_CASE("A user's message ends the response in flight, a report from Filo does not",
          "[agent][turn][steering]") {
    class EndableProvider final : public ScriptedProvider {
    public:
        std::atomic<int> early_ends{0};
        void end_response_early() override { ++early_ends; }
    };
    using Sender = core::agent::Agent::SteeringSender;
    auto provider = std::make_shared<EndableProvider>();
    core::tools::ToolManager tool_manager;
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager, test_support::make_workspace_session_context());
    agent->set_active_model("gpt-6.2-sol");

    // More messages than one turn may recover from: these are not failures.
    constexpr std::size_t kMessages = 8;
    provider->respond = [&](std::size_t index, const core::llm::ChatRequest&,
                            const auto& callback) {
        if (index == 0) {
            CHECK(agent->steer({.role = "user", .content = "[Fork report] done"}, Sender::Filo));
            CHECK(provider->early_ends == 0);
        }
        auto last = core::llm::StreamChunk::make_final();
        if (index < kMessages) {
            CHECK(agent->steer({.role = "user", .content = std::format("change {}", index)}));
            callback(core::llm::StreamChunk::make_content(std::format("partial {}", index)));
            last.open_turn = core::llm::OpenTurn::Interrupted;
        } else {
            callback(core::llm::StreamChunk::make_content("Changed."));
        }
        callback(last);
    };
    send_and_wait(agent, "set up the database");

    CHECK(provider->early_ends == static_cast<int>(kMessages));
    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == kMessages + 1);
    const auto& messages = requests.back().messages;
    CHECK(messages.back().content == "change 7");
    CHECK(messages[messages.size() - 2].content == "partial 7");
    CHECK(std::ranges::none_of(messages, [](const auto& message) {
        return message.content.contains("stopped before finishing");
    }));
}

TEST_CASE("Any running turn reads a message Filo sends, but only Codex the user's",
          "[agent][turn][steering]") {
    auto provider = std::make_shared<ScriptedProvider>();
    core::tools::ToolManager tool_manager;
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager, test_support::make_workspace_session_context());
    agent->set_active_model("claude-opus-5-5");
    using Sender = core::agent::Agent::SteeringSender;
    CHECK_FALSE(agent->steer({.role = "user", .content = "no turn runs"}, Sender::Filo));

    std::atomic<bool> user_taken{true};
    std::atomic<bool> filo_taken{false};
    provider->respond = [&](std::size_t index, const core::llm::ChatRequest&,
                            const auto& callback) {
        if (index == 0) {
            user_taken = agent->steer({.role = "user", .content = "use Postgres"});
            filo_taken = agent->steer({.role = "user", .content = "[Fork report] done",
                                       .synthetic = true},
                                      Sender::Filo);
            callback(core::llm::StreamChunk::make_content("Done."));
        } else {
            callback(core::llm::StreamChunk::make_content("Read the report."));
        }
        callback(core::llm::StreamChunk::make_final());
    };
    send_and_wait(agent, "set up the database");

    CHECK_FALSE(user_taken.load());
    CHECK(filo_taken.load());
    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 2);
    CHECK(requests[1].messages.back().content == "[Fork report] done");
    CHECK(requests[1].messages.back().synthetic);
}

TEST_CASE("A reply with no answer and no tool call is asked again", "[agent][turn][empty-stop]") {
    auto provider = std::make_shared<ScriptedProvider>();
    core::tools::ToolManager tool_manager;
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager, test_support::make_workspace_session_context());
    provider->respond = [&](std::size_t index, const core::llm::ChatRequest&, const auto& callback) {
        if (index == 0) {
            callback(core::llm::StreamChunk::make_reasoning("Thinking it over."));
        } else {
            callback(core::llm::StreamChunk::make_content("Answer."));
        }
        callback(core::llm::StreamChunk::make_final("end_turn"));
    };
    send_and_wait(agent, "hello");

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 2);
    CHECK(requests[1].messages.back().role == "user");
    CHECK_THAT(requests[1].messages.back().content,
               Catch::Matchers::ContainsSubstring("ended without an answer or a tool call"));
    const auto history = agent->get_history();
    CHECK(history.back().content == "Answer.");
    for (const auto& message : history) {
        CHECK(message.content.find("no visible text or tool calls") == std::string::npos);
    }
}

TEST_CASE("A reply that keeps coming back empty ends after three retries", "[agent][turn][empty-stop]") {
    auto provider = std::make_shared<ScriptedProvider>();
    core::tools::ToolManager tool_manager;
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager, test_support::make_workspace_session_context());
    provider->respond = [&](std::size_t, const core::llm::ChatRequest&, const auto& callback) {
        callback(core::llm::StreamChunk::make_final("end_turn"));
    };
    send_and_wait(agent, "hello");

    CHECK(provider->requests_snapshot().size() == 4);
    CHECK_THAT(agent->get_history().back().content,
               Catch::Matchers::ContainsSubstring("no visible text or tool calls"));
}

TEST_CASE("A refusal with no text is not asked again", "[agent][turn][empty-stop]") {
    auto provider = std::make_shared<ScriptedProvider>();
    core::tools::ToolManager tool_manager;
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager, test_support::make_workspace_session_context());
    provider->respond = [&](std::size_t, const core::llm::ChatRequest&, const auto& callback) {
        callback(core::llm::StreamChunk::make_final("refusal"));
    };
    send_and_wait(agent, "hello");
    CHECK(provider->requests_snapshot().size() == 1);
}

TEST_CASE("A reply that announces its next step and ends is asked to go on",
          "[agent][turn][unexpected-stop]") {
    auto provider = std::make_shared<ScriptedProvider>();
    auto agent = std::make_shared<core::agent::Agent>(
        provider, core::tools::ToolManager::get_instance(), test_support::make_workspace_session_context());
    provider->respond = [&](std::size_t index, const core::llm::ChatRequest&, const auto& callback) {
        callback(core::llm::StreamChunk::make_content(
            index < 3 ? "The parser drops a token. Let me check the tokenizer." : "Fixed."));
        callback(core::llm::StreamChunk::make_final("end_turn"));
    };
    send_and_wait(agent, "fix the parser");

    const auto requests = provider->requests_snapshot();
    REQUIRE_FALSE(requests.front().tools.empty());
    // Asked twice, then the third announcement ends the turn as it stands.
    REQUIRE(requests.size() == 3);
    CHECK_THAT(requests[1].messages.back().content,
               Catch::Matchers::ContainsSubstring("You said you would continue"));
    CHECK(agent->get_history().back().content == "The parser drops a token. Let me check the tokenizer.");
}

TEST_CASE("An output limit hit while reasoning asks for the next step only", "[agent][turn][claude]") {
    auto provider = std::make_shared<ScriptedProvider>();
    core::tools::ToolManager tool_manager;
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager, test_support::make_workspace_session_context());
    provider->respond = [&](std::size_t index, const core::llm::ChatRequest&, const auto& callback) {
        if (index == 0) {
            callback(core::llm::StreamChunk::make_reasoning("Planning every file in detail..."));
            callback(core::llm::StreamChunk::make_final("max_tokens"));
            return;
        }
        callback(core::llm::StreamChunk::make_content("Wrote the first file."));
        callback(core::llm::StreamChunk::make_final("end_turn"));
    };
    send_and_wait(agent, "write the project");
    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 2);
    CHECK_THAT(requests[1].messages.back().content,
               Catch::Matchers::ContainsSubstring("while still reasoning"));
}

TEST_CASE("A turn whose prompt says nothing about mid-turn messages refuses them",
          "[agent][turn][steering]") {
    auto provider = std::make_shared<ScriptedProvider>();
    core::tools::ToolManager tool_manager;
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager, test_support::make_workspace_session_context());
    agent->set_active_model("claude-opus-5-5");
    std::atomic<bool> steered{true};
    provider->respond = [&](std::size_t, const core::llm::ChatRequest& request, const auto& callback) {
        steered = agent->steer({.role = "user", .content = "late"});
        CHECK_FALSE(offers(request, "send_message_to_user_async"));
        callback(core::llm::StreamChunk::make_content("ok"));
        callback(core::llm::StreamChunk::make_final());
    };
    send_and_wait(agent, "hello");
    CHECK_FALSE(steered.load());
    CHECK(provider->requests_snapshot().size() == 1);
}

namespace {

[[nodiscard]] bool is_session_update(const core::llm::Message& message) {
    return message.role == "user" && message.synthetic
        && message.content.starts_with("[Session Update]");
}

[[nodiscard]] core::llm::StreamChunk write_file_call(std::string id,
                                                     const std::filesystem::path& file,
                                                     std::string_view content) {
    core::llm::ToolCall call;
    call.id = std::move(id);
    call.type = "function";
    call.function.name = "write_file";
    call.function.arguments = std::format(R"({{"file_path":"{}","content":"{}"}})",
                                          file.string(), content);
    core::llm::StreamChunk chunk;
    chunk.tools = {std::move(call)};
    chunk.is_final = true;
    return chunk;
}

/// A project and a sibling folder outside it, canonical so paths compare
/// as the tools and the change tracker spell them.
struct ProjectWithSibling {
    TempDir root;
    std::filesystem::path project;
    std::filesystem::path sibling;

    explicit ProjectWithSibling(std::string_view label)
        : root(std::filesystem::temp_directory_path()
               / std::format("filo_{}_{}", label,
                             std::chrono::steady_clock::now().time_since_epoch().count())) {
        const auto base = std::filesystem::canonical(root.path());
        project = base / "project";
        sibling = base / "sibling";
        std::filesystem::create_directories(project);
        std::filesystem::create_directories(sibling);
    }
};

} // namespace

TEST_CASE("A folder added while a turn runs reaches the model at its next step",
          "[agent][workspace]") {
    ProjectWithSibling dirs("midturn_workspace");
    std::ofstream(dirs.sibling / "existing.txt") << "kept\n";

    core::tools::ToolManager tool_manager;
    tool_manager.register_tool(std::make_shared<core::tools::WriteFileTool>());
    auto provider = std::make_shared<ScriptedProvider>();
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager,
        test_support::make_session_context(core::workspace::WorkspaceSnapshot{
            .primary = dirs.project,
            .enforce = true,
            .version = 1,
        }));
    agent->set_permission_fn([](std::string_view, std::string_view) { return true; });

    std::atomic<std::size_t> granted{0};
    provider->respond = [&](std::size_t index, const core::llm::ChatRequest&,
                            const auto& callback) {
        if (index == 0) {
            // The user adds the folder from the settings while the model answers.
            granted = agent->grant_workspace_paths({dirs.sibling});
            callback(write_file_call("call-1", dirs.project / "notes.txt", "notes"));
        } else if (index == 1) {
            callback(write_file_call("call-2", dirs.sibling / "made.txt", "made"));
        } else {
            callback(core::llm::StreamChunk::make_content("done"));
            callback(core::llm::StreamChunk::make_final());
        }
    };
    std::mutex published_mutex;
    std::vector<core::changes::TurnChanges> published;
    send_and_wait(agent, "Write the notes.",
                  core::agent::Agent::TurnCallbacks{
                      .on_turn_changes =
                          [&](const core::changes::TurnChanges& changes) {
                              std::lock_guard lock(published_mutex);
                              published.push_back(changes);
                          },
                  });
    send_and_wait(agent, "Anything else?");

    REQUIRE(granted.load() == 1);
    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 4);
    const auto prompt = [&](std::size_t i) { return requests[i].prompt_plan.render(); };

    // The next step is told, after the tool result it follows; the turn was
    // neither interrupted nor made to take an extra step.
    const auto& step = requests[1].messages;
    REQUIRE(step.size() >= 2);
    CHECK(step[step.size() - 2].role == "tool");
    CHECK(is_session_update(step.back()));
    CHECK_THAT(step.back().content, Catch::Matchers::ContainsSubstring(dirs.sibling.string()));
    // The running turn keeps the prefix its requests are cached under.
    CHECK(prompt(1) == prompt(0));
    CHECK(prompt(0).find(dirs.sibling.string()) == std::string::npos);

    // That step's tools reach the folder, and the turn's summary lists the
    // file written there, so /changes and /revert cover it.
    CHECK(std::filesystem::exists(dirs.sibling / "made.txt"));
    std::lock_guard lock(published_mutex);
    REQUIRE(published.size() == 1);
    const auto& files = published[0].files;
    CHECK(std::ranges::any_of(files, [](const core::changes::FileChange& change) {
        return std::filesystem::path(change.path).filename() == "made.txt"
            && change.kind == core::changes::FileChangeKind::Added;
    }));
    CHECK_FALSE(std::ranges::any_of(files, [](const core::changes::FileChange& change) {
        return std::filesystem::path(change.path).filename() == "existing.txt";
    }));

    // The next turn keeps the prefix too, and the update is not repeated.
    CHECK(prompt(3) == prompt(0));
    CHECK(std::ranges::count_if(requests[3].messages, is_session_update) == 1);
}

TEST_CASE("A folder added between turns is announced before the next prompt",
          "[agent][workspace]") {
    ProjectWithSibling dirs("idle_workspace");
    const auto early = dirs.sibling / "early";
    const auto late = dirs.sibling / "late";
    std::filesystem::create_directories(early);
    std::filesystem::create_directories(late);
    const auto screenshot = dirs.sibling / "shot.png";
    std::ofstream(screenshot, std::ios::binary) << "png";

    core::tools::ToolManager tool_manager;
    auto provider = std::make_shared<ScriptedProvider>();
    provider->respond = [](std::size_t, const core::llm::ChatRequest&, const auto& callback) {
        callback(core::llm::StreamChunk::make_content("ok"));
        callback(core::llm::StreamChunk::make_final());
    };
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager,
        test_support::make_session_context(core::workspace::WorkspaceSnapshot{
            .primary = dirs.project,
            .enforce = true,
            .version = 1,
        }));

    REQUIRE(agent->grant_workspace_paths({early}) == 1);
    send_and_wait(agent, "first");
    REQUIRE(agent->grant_workspace_paths({late}) == 1);
    send_and_wait(agent, "second");
    REQUIRE(agent->grant_workspace_paths({screenshot}) == 1);
    send_and_wait(agent, "third");

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 3);
    const auto prompt = [&](std::size_t i) { return requests[i].prompt_plan.render(); };

    // Before the first prompt there is nothing to update: the system prompt
    // of the first request already describes the folder.
    CHECK(std::ranges::none_of(requests[0].messages, is_session_update));
    CHECK_THAT(prompt(0), Catch::Matchers::ContainsSubstring(early.string()));

    // Between turns the update comes right before the prompt, naming only
    // what changed; the system prompt keeps the cached conversation.
    const auto& second = requests[1].messages;
    const auto update = std::ranges::find_if(second, is_session_update);
    REQUIRE(update != second.end());
    REQUIRE(std::next(update) != second.end());
    CHECK(std::next(update)->content == "second");
    CHECK_THAT(update->content, Catch::Matchers::ContainsSubstring(late.string()));
    CHECK(update->content.find(early.string()) == std::string::npos);
    CHECK(prompt(1) == prompt(0));

    // An attached file is not a workspace change: no update, same prefix.
    CHECK(std::ranges::count_if(requests[2].messages, is_session_update) == 1);
    CHECK(prompt(2) == prompt(1));
}

TEST_CASE("A workspace update survives neither a cleared nor a rewound conversation",
          "[agent][workspace]") {
    ProjectWithSibling dirs("reset_workspace");
    core::tools::ToolManager tool_manager;
    auto provider = std::make_shared<ScriptedProvider>();
    provider->respond = [](std::size_t, const core::llm::ChatRequest&, const auto& callback) {
        callback(core::llm::StreamChunk::make_content("ok"));
        callback(core::llm::StreamChunk::make_final());
    };
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager,
        test_support::make_session_context(core::workspace::WorkspaceSnapshot{
            .primary = dirs.project,
            .enforce = true,
            .version = 1,
        }));

    send_and_wait(agent, "first");
    SECTION("cleared") {
        agent->clear_history();
    }
    SECTION("rewound") {
        agent->undo_last();
    }
    REQUIRE(agent->grant_workspace_paths({dirs.sibling}) == 1);
    send_and_wait(agent, "again");

    // The conversation the update would refer to is gone; the system prompt
    // describes the workspace instead.
    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 2);
    CHECK(std::ranges::none_of(requests[1].messages, is_session_update));
    CHECK_THAT(requests[1].prompt_plan.render(),
               Catch::Matchers::ContainsSubstring(dirs.sibling.string()));
}

TEST_CASE("A session update names the new mode with its rules",
          "[agent][session-update]") {
    using core::agent::AgentMode;
    using core::agent::render_session_update;
    using core::agent::SessionSettings;
    using Catch::Matchers::ContainsSubstring;
    const SessionSettings build{.workspace = {.primary = "/work/app"}, .mode = AgentMode::Build};

    auto research = build;
    research.mode = AgentMode::Research;
    const auto to_research = render_session_update(build, research, "Only plan.");
    CHECK(to_research.starts_with("[Session Update]\n"));
    CHECK_THAT(to_research, ContainsSubstring("not a new instruction"));
    CHECK_THAT(to_research, ContainsSubstring(
        "Mode is now RESEARCH (was BUILD): Inspect and plan without modifying the workspace. "
        "Do not modify files; calls to the tools that would are refused."));
    CHECK_THAT(to_research, ContainsSubstring("Its rules replace those of any earlier mode:\nOnly plan."));
    CHECK(to_research.find("workspace is now") == std::string::npos);
    CHECK_FALSE(to_research.ends_with('\n'));

    CHECK_THAT(render_session_update(research, build, {}),
               ContainsSubstring("Mode is now BUILD (was RESEARCH): Build software methodically "
                                 "with normal agent autonomy. You may modify files again."));

    // One message carries every change, the mode first.
    auto both = research;
    both.workspace.directories = {"/work/lib"};
    const auto combined = render_session_update(build, both, {});
    const auto mode_at = combined.find("Mode is now RESEARCH");
    const auto added_at = combined.find("Added to the workspace");
    REQUIRE(mode_at != std::string::npos);
    REQUIRE(added_at != std::string::npos);
    CHECK(mode_at < added_at);

    CHECK(render_session_update(build, build, "Unused.").empty());

    // An earlier update may have told the instructions that go now.
    auto instructed = build;
    instructed.steering = "Use tabs.";
    CHECK_THAT(render_session_update(build, instructed, {}), ContainsSubstring("Use tabs."));
    CHECK_THAT(render_session_update(instructed, build, {}),
               ContainsSubstring("The project instructions in the system prompt and in earlier updates no longer apply."));
}

TEST_CASE("Switching mode between turns tells the model and keeps the cached prompt",
          "[agent][session-update][cache][regression]") {
    auto provider = std::make_shared<CapturingProvider>();
    auto agent = std::make_shared<core::agent::Agent>(
        provider, core::tools::ToolManager::get_instance(),
        test_support::make_workspace_session_context());
    const auto* const model = GENERATE("claude-opus-5-5", "gpt-6.3-astra");
    agent->set_active_model(model);

    send_and_wait(agent, "first");
    agent->set_mode("PLAN");
    send_and_wait(agent, "second");
    send_and_wait(agent, "third");

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 3);
    for (const auto& request : requests) {
        CHECK(request.prompt_plan.render() == requests[0].prompt_plan.render());
        CHECK(request.messages.front().content == requests[0].messages.front().content);
    }
    // The model gets the new mode's rules in full, once, ahead of the prompt.
    const auto& messages = requests[2].messages;
    REQUIRE(std::ranges::count_if(messages, is_session_update) == 1);
    const auto update = std::ranges::find_if(messages, is_session_update);
    CHECK(update->content.contains("Mode is now RESEARCH (was BUILD)"));
    const auto rules = core::context::prompt_framing_for(model, "RESEARCH", nullptr)->mode_rules("RESEARCH");
    REQUIRE_FALSE(rules.empty());
    CHECK(update->content.contains(rules));
    CHECK(std::ranges::find(messages, std::string_view("second"), &core::llm::Message::content) > update);

    // Compaction costs the cache anyway, so the prompt states the mode from then on.
    agent->compact_history("What happened so far.");
    send_and_wait(agent, "fourth");
    const auto compacted = provider->requests_snapshot().back();
    CHECK(compacted.prompt_plan.render().contains(rules));
    CHECK(std::ranges::none_of(compacted.messages, is_session_update));
}

TEST_CASE("A mode switched while a turn runs reaches the model at its next step",
          "[agent][session-update]") {
    core::tools::ToolManager tool_manager;
    tool_manager.register_tool(std::make_shared<core::tools::WriteFileTool>());
    tool_manager.register_tool(std::make_shared<NamedNoopTool>("probe"));
    auto provider = std::make_shared<ScriptedProvider>();
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager, test_support::make_workspace_session_context());
    agent->set_active_model("claude-opus-5-5");
    agent->set_permission_fn([](std::string_view, std::string_view) { return true; });

    provider->respond = [&](std::size_t index, const core::llm::ChatRequest&,
                            const auto& callback) {
        if (index == 0) {
            // The user presses F2 while the model answers.
            agent->set_mode("RESEARCH");
            core::llm::ToolCall call;
            call.id = "call-probe";
            call.type = "function";
            call.function.name = "probe";
            call.function.arguments = "{}";
            core::llm::StreamChunk chunk;
            chunk.tools = {std::move(call)};
            chunk.is_final = true;
            callback(chunk);
            return;
        }
        callback(core::llm::StreamChunk::make_content("planned"));
        callback(core::llm::StreamChunk::make_final());
    };
    send_and_wait(agent, "Refactor the parser.");
    send_and_wait(agent, "And then?");

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 3);
    const auto prompt = [&](std::size_t i) { return requests[i].prompt_plan.render(); };

    // The next step is told, after the tool result, with the new mode's rules,
    // and is offered the tools that mode allows: the two agree.
    const auto& step = requests[1].messages;
    REQUIRE(step.size() >= 2);
    CHECK(step[step.size() - 2].role == "tool");
    REQUIRE(is_session_update(step.back()));
    CHECK_THAT(step.back().content,
               Catch::Matchers::ContainsSubstring("Mode is now RESEARCH (was BUILD)"));
    CHECK(offers(requests[0], "write_file"));
    CHECK_FALSE(offers(requests[1], "write_file"));
    // The conversation keeps its cached prompt.
    CHECK(prompt(1) == prompt(0));
    CHECK(prompt(2) == prompt(0));
    CHECK(std::ranges::count_if(requests[2].messages, is_session_update) == 1);
}

TEST_CASE("send_message_to_user_async shows the user a message and the turn goes on",
          "[agent][turn][steering]") {
    auto provider = std::make_shared<ScriptedProvider>();
    core::tools::ToolManager tool_manager;
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager, test_support::make_workspace_session_context());
    agent->set_active_model("gpt-6.2-sol");
    provider->respond = [&](std::size_t index, const core::llm::ChatRequest& request,
                            const auto& callback) {
        if (index == 0) {
            CHECK(offers(request, "send_message_to_user_async"));
            CHECK(offers(request, "request_user_input_async"));
            core::llm::ToolCall call;
            call.id = "call_async";
            call.function.name = "send_message_to_user_async";
            call.function.arguments = R"({"message":"**Which database?**"})";
            core::llm::StreamChunk chunk;
            chunk.tools = {call};
            chunk.is_final = true;
            callback(chunk);
            return;
        }
        if (index == 1) {
            // The reply arrives while the model keeps working.
            CHECK(agent->steer({.role = "user", .content = "Postgres"}));
        }
        callback(core::llm::StreamChunk::make_content(index == 1 ? "Working." : "Using Postgres."));
        callback(core::llm::StreamChunk::make_final());
    };

    std::mutex shown_mutex;
    std::string shown;
    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;
    agent->send_message(
        "set up the database",
        [&](const std::string& text) {
            std::lock_guard lock(shown_mutex);
            shown += text;
        },
        [](const std::string&, const std::string&) {},
        [&] {
            std::lock_guard lock(done_mutex);
            done = true;
            done_cv.notify_one();
        });
    {
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(lock, std::chrono::seconds(5), [&] { return done; }));
    }

    CHECK_THAT(shown, Catch::Matchers::ContainsSubstring("**Which database?**"));
    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 3);
    const auto result = std::ranges::find_if(requests[1].messages, [](const auto& message) {
        return message.role == "tool" && message.tool_call_id == "call_async";
    });
    REQUIRE(result != requests[1].messages.end());
    CHECK(result->content == R"({"accepted":true})");
    CHECK(requests[2].messages.back().content == "Postgres");
}

TEST_CASE("request_user_input_async opens a question and the turn goes on",
          "[agent][turn][steering]") {
    auto provider = std::make_shared<ScriptedProvider>();
    core::tools::ToolManager tool_manager;
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager, test_support::make_workspace_session_context());
    agent->set_active_model("gpt-6.2-sol");
    provider->respond = [&](std::size_t index, const core::llm::ChatRequest& request,
                            const auto& callback) {
        if (index == 0) {
            CHECK(offers(request, "send_message_to_user_async"));
            CHECK(offers(request, "request_user_input_async"));
            core::llm::ToolCall call;
            call.id = "call_async";
            call.function.name = "request_user_input_async";
            call.function.arguments = R"({"questions":[{"title":"Which database?","options":["Postgres","SQLite"]}]})";
            core::llm::StreamChunk chunk;
            chunk.tools = {call};
            chunk.is_final = true;
            callback(chunk);
            return;
        }
        if (index == 1) {
            // The reply arrives while the model keeps working.
            CHECK(agent->steer({.role = "user", .content = "Postgres"}));
        }
        callback(core::llm::StreamChunk::make_content(index == 1 ? "Working." : "Using Postgres."));
        callback(core::llm::StreamChunk::make_final());
    };

    std::mutex shown_mutex;
    std::string shown;
    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;
    core::agent::Agent::TurnCallbacks callbacks;
    std::atomic<int> questions_shown{0};
    callbacks.on_async_question = [&](core::tools::QuestionRequest request) {
        CHECK(request.asynchronous);
        REQUIRE(request.questions.size() == 1);
        CHECK(request.questions[0].options[0].label == "Postgres");
        ++questions_shown;
    };
    agent->send_message(
        "set up the database",
        [&](const std::string& text) {
            std::lock_guard lock(shown_mutex);
            shown += text;
        },
        [](const std::string&, const std::string&) {},
        [&] {
            std::lock_guard lock(done_mutex);
            done = true;
            done_cv.notify_one();
        }, callbacks);
    {
        std::unique_lock lock(done_mutex);
        REQUIRE(done_cv.wait_for(lock, std::chrono::seconds(5), [&] { return done; }));
    }

    CHECK(questions_shown == 1);
    CHECK_THAT(shown, Catch::Matchers::ContainsSubstring("Which database?"));
    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 3);
    const auto result = std::ranges::find_if(requests[1].messages, [](const auto& message) {
        return message.role == "tool" && message.tool_call_id == "call_async";
    });
    REQUIRE(result != requests[1].messages.end());
    CHECK(result->content == R"({"accepted":true})");
    CHECK(requests[2].messages.back().content == "Postgres");
}


TEST_CASE("Agent can rotate transparently between tool-loop steps", "[agent][loop][rotation]") {
    auto provider = std::make_shared<RotatingToolLoopProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(std::make_shared<NoopLoopTool>());

    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    int rotations = 0;
    bool saw_rotate_decision = false;
    agent->set_efficiency_decision_fn(
        [agent, &rotations, &saw_rotate_decision](const core::session::SessionEfficiencyDecision& decision) {
            ++rotations;
            saw_rotate_decision =
                decision.action == core::session::SessionEfficiencyDecision::Action::Rotate;
            agent->compact_history("Carry forward the loop rotation state.");
        });

    send_and_wait(agent, std::string(200'000, 'x'));

    CHECK(rotations == 1);
    CHECK(saw_rotate_decision);
    CHECK(provider->call_count() == 11);
    CHECK(provider->reset_count() == 1);

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 11);

    bool retained_user_request = false;
    for (const auto& message : requests.back().messages) {
        if (message.role == "user"
            && message.content.find(std::string(100, 'x')) != std::string::npos) {
            retained_user_request = true;
            break;
        }
    }

    CHECK(retained_user_request);
}

TEST_CASE("Agent can gate efficiency rotation by minimum context utilization",
          "[agent][loop][rotation]") {
    auto provider = std::make_shared<RotatingToolLoopProvider>();
    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(std::make_shared<NoopLoopTool>());

    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    int rotations = 0;
    agent->set_efficiency_decision_fn(
        [agent, &rotations](const core::session::SessionEfficiencyDecision&) {
            ++rotations;
            agent->compact_history("Rotation should be suppressed for this turn.");
        });

    send_and_wait(
        agent,
        std::string(200'000, 'x'),
        core::agent::Agent::TurnCallbacks{
            .min_context_utilization_for_rotation = 0.90,
        });

    CHECK(rotations == 0);
    CHECK(provider->reset_count() == 0);
    CHECK(provider->call_count() == 11);
}

TEST_CASE("AUTO enforces fresh verification after a successful mutation",
          "[agent][auto][loop][quality]") {
  const auto temp_path =
      std::filesystem::temp_directory_path() /
      std::format("filo_auto_quality_{}",
                  std::chrono::steady_clock::now().time_since_epoch().count());
  TempDir temp(temp_path);
  ScopedCurrentPath cwd(temp.path());
  std::filesystem::create_directories(temp.path() / ".filo");
  {
    std::ofstream config(temp.path() / ".filo" / "verification.json");
    config << R"({"version":1,"recipes":[{"id":"quality","name":"Project quality","kind":"test","executable":"test","arguments":["-f","auto-quality.txt"],"required":true}]})";
  }

  auto &tool_manager = core::tools::ToolManager::get_instance();
  tool_manager.register_tool(std::make_shared<core::tools::WriteFileTool>());
  tool_manager.register_tool(std::make_shared<core::tools::ShellTool>(tool_manager.shell_sessions()));
  tool_manager.register_tool(std::make_shared<core::tools::VerificationTool>());

  auto provider = std::make_shared<AutoQualityProvider>();
  auto agent = std::make_shared<core::agent::Agent>(
      provider, tool_manager,
      test_support::make_session_context(core::workspace::WorkspaceSnapshot{
          .primary = temp.path(),
          .enforce = true,
          .version = 1,
      }));
  agent->set_mode("AUTO");
  agent->set_permission_fn(
      [](std::string_view, std::string_view) { return true; });

  std::string statuses;
  // Debugging work takes the orchestrated path, so the turn is planned first.
  send_and_wait(agent, "Debug the file change and verify it.",
                core::agent::Agent::TurnCallbacks{
                    .on_status_log =
                        [&](const std::string &status) { statuses += status; },
                });

  CHECK(provider->call_count() == 2);
  CHECK(std::filesystem::exists(temp.path() / "auto-quality.txt"));
  CHECK_FALSE(agent->last_turn_failed());
  CHECK_THAT(statuses,
             Catch::Matchers::ContainsSubstring("AUTO · orchestrated path"));
  CHECK_THAT(statuses, Catch::Matchers::ContainsSubstring(
                           "AUTO · completion quality gate passed"));

  const auto requests = provider->requests_snapshot();
  REQUIRE(requests.size() == 3);
  // The contract describes one turn, so it follows the prompt: the system
  // prompt keeps the cached conversation.
  CHECK_FALSE(requests[1].prompt_plan.render().contains("[AUTO execution contract"));
  const auto contracts = std::ranges::count_if(
      requests.back().messages, [](const core::llm::Message &message) {
        return message.synthetic && message.content.starts_with("[AUTO execution contract")
            && message.content.contains("Repository verification recipes");
      });
  CHECK(contracts == 1);
  CHECK_FALSE(std::ranges::any_of(
      requests.back().messages, [](const core::llm::Message &message) {
        return message.synthetic && message.content.contains("AUTO quality gate");
      }));
}

TEST_CASE("AUTO explore subagents complete under a parent writer transaction",
          "[agent][auto][loop][lease]") {
  const auto temp_path =
      std::filesystem::temp_directory_path() /
      std::format("filo_auto_explore_{}",
                  std::chrono::steady_clock::now().time_since_epoch().count());
  TempDir temp(temp_path);
  ScopedCurrentPath cwd(temp.path());

  auto &tool_manager = core::tools::ToolManager::get_instance();
  auto provider = std::make_shared<AutoExploreProvider>();
  auto leases = std::make_shared<core::scm::WorkspaceLeaseRegistry>();
  auto agent = std::make_shared<core::agent::Agent>(
      provider, tool_manager,
      test_support::make_session_context(core::workspace::WorkspaceSnapshot{
          .primary = temp.path(),
          .enforce = true,
          .version = 1,
      }),
      core::agent::ToolResultStore::default_root(),
      std::shared_ptr<core::power::SleepInhibitor>{},
      std::shared_ptr<core::session::SessionStatsRegistry>{},
      nullptr,
      std::shared_ptr<core::memory::MemorySystem>{},
      leases);
  agent->set_mode("AUTO");
  agent->set_permission_fn(
      [](std::string_view, std::string_view) { return true; });

  send_and_wait(
      agent,
      "Debug the deadlock in the task scheduler, fix it, and add regression tests.");

  CHECK_FALSE(agent->last_turn_failed());
  CHECK(provider->explore_count() == 2);
  const auto requests = provider->requests_snapshot();
  CHECK(std::ranges::any_of(requests, [](const core::llm::ChatRequest &request) {
    return std::ranges::any_of(request.messages, [](const auto &message) {
      return message.role == "system" &&
             message.content.contains("running in RESEARCH mode");
    });
  }));
  CHECK_FALSE(std::ranges::any_of(
      requests, [](const core::llm::ChatRequest &request) {
        const bool delegated = std::ranges::any_of(
            request.messages, [](const auto &message) {
              return message.content.contains("[Delegated worker]");
            });
        const bool auto_system = std::ranges::any_of(
            request.messages, [](const auto &message) {
              return message.role == "system" &&
                     message.content.contains("running in AUTO mode");
            });
        return delegated && auto_system;
      }));
}

TEST_CASE("The goal judge reads what a work turn really did, not only its claim", "[goal][evidence][agent]") {
    TempDir temp(std::filesystem::temp_directory_path()
                 / std::format("filo_goal_evidence_{}", ::getpid()));
    core::tools::ToolManager tools;
    tools.register_tool(std::make_shared<core::tools::WriteFileTool>());
    tools.register_tool(std::make_shared<core::tools::ShellTool>());
    auto provider = std::make_shared<OverclaimingProvider>();
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tools,
        test_support::make_session_context(core::workspace::WorkspaceSnapshot{
            .primary = temp.path(), .enforce = true, .version = 1}));
    agent->set_permission_fn([](std::string_view, std::string_view) { return true; });
    const core::commands::CommandContext ctx{
        .clear_input_fn = [] {},
        .append_history_fn = [](const std::string&) {},
        .agent = agent,
    };
    const auto engine = core::commands::GoalExecutor::make_engine(ctx);
    core::commands::GoalExecutor::plan(ctx, engine, "Extend the notes.");
    core::commands::GoalExecutor::run(ctx, engine);

    CAPTURE(provider->judged);
    CHECK(provider->judged.contains("All tests pass."));
    CHECK(provider->judged.contains("- added notes.txt +1 -0"));
    CHECK(provider->judged.contains("+observed line"));
    CHECK(provider->judged.contains("$ echo two broken; (exit 3)\nexit code 3\ntwo broken"));
}

TEST_CASE("A turn publishes and records the net changes of its file tools",
          "[agent][changes]") {
    const auto temp_path =
        std::filesystem::temp_directory_path() /
        std::format("filo_turn_file_changes_{}",
                    std::chrono::steady_clock::now().time_since_epoch().count());
    TempDir temp(temp_path);
    {
        std::ofstream(temp.path() / "notes.txt") << "first\n";
    }

    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(std::make_shared<core::tools::WriteFileTool>());
    auto provider = std::make_shared<FileEditingProvider>(std::vector<std::string>{
        R"({"file_path":"notes.txt","content":"first\nsecond\n"})",
        R"({"file_path":"notes.txt","content":"first\nsecond\nthird\n"})",
    });
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager,
        test_support::make_session_context(core::workspace::WorkspaceSnapshot{
            .primary = temp.path(),
            .enforce = true,
            .version = 1,
        }));
    agent->set_permission_fn([](std::string_view, std::string_view) { return true; });

    std::mutex events_mutex;
    std::vector<std::string> events;
    std::vector<core::changes::TurnChanges> published;
    send_and_wait(agent, "Extend the notes.",
                  core::agent::Agent::TurnCallbacks{
                      .on_step_begin = [&] {
                          std::lock_guard lock(events_mutex);
                          events.emplace_back("step");
                      },
                      .on_tool_finish =
                          [&](const core::llm::ToolCall&, const core::llm::Message&) {
                              std::lock_guard lock(events_mutex);
                              events.emplace_back("tool");
                          },
                      .on_turn_changes =
                          [&](const core::changes::TurnChanges& changes) {
                              std::lock_guard lock(events_mutex);
                              events.emplace_back("changes");
                              published.push_back(changes);
                          },
                  });

    // Published once, after the last step of the turn, never while it runs.
    REQUIRE(!events.empty());
    CHECK(events.back() == "changes");
    CHECK(std::ranges::count(events, std::string("changes")) == 1);
    CHECK(std::ranges::count(events, std::string("tool")) == 2);
    REQUIRE(published.size() == 1);
    REQUIRE(published[0].files.size() == 1);
    const auto& change = published[0].files[0];
    CHECK(change.path == "notes.txt");
    CHECK(change.kind == core::changes::FileChangeKind::Modified);
    CHECK(change.added == 2);
    CHECK(change.deleted == 0);

    const auto history = agent->get_history();
    const auto last_assistant = std::ranges::find_if(
        history | std::views::reverse,
        [](const core::llm::Message& message) { return message.role == "assistant"; });
    REQUIRE(last_assistant != (history | std::views::reverse).end());
    CHECK(last_assistant->content == "edited");
    CHECK(last_assistant->turn_changes == published[0]);
    CHECK(std::ranges::count_if(history, [](const core::llm::Message& message) {
        return !message.turn_changes.empty();
    }) == 1);
}

TEST_CASE("An image read keeps the bytes it showed, whatever the file becomes",
          "[agent][read][image][regression]") {
    const auto temp_path =
        std::filesystem::temp_directory_path() /
        std::format("filo_pinned_read_image_{}",
                    std::chrono::steady_clock::now().time_since_epoch().count());
    TempDir temp(temp_path);
    const auto file = std::filesystem::canonical(temp.path()) / "shot.png";
    const auto original = png_bytes(4, 2);
    std::ofstream(file, std::ios::binary) << original;

    auto& tool_manager = core::tools::ToolManager::get_instance();
    const bool had_read = tool_manager.has_tool("read");
    const auto run = [&](std::optional<std::string> rewrite) {
        tool_manager.register_tool(std::make_shared<RewrittenReadTool>(file, std::move(rewrite)));
        auto agent = std::make_shared<core::agent::Agent>(
            std::make_shared<ImageReadingProvider>(), tool_manager,
            test_support::make_session_context(core::workspace::WorkspaceSnapshot{
                .primary = temp.path(),
                .enforce = true,
                .version = 1,
            }));
        agent->set_permission_fn([](std::string_view, std::string_view) { return true; });
        send_and_wait(agent, "Look at the render.");
        const auto history = agent->get_history();
        const auto tool = std::ranges::find_if(history, [](const core::llm::Message& message) {
            return message.role == "tool";
        });
        REQUIRE(tool != history.end());
        return *tool;
    };

    SECTION("rewritten after the read: history still sends what the model saw") {
        const auto tool = run(std::nullopt);
        REQUIRE(tool.content_parts.size() == 1);
        CHECK(tool.content_parts[0].path == file.string());
        CHECK(tool.content_parts[0].url
              == "data:image/png;base64," + core::utils::Base64::encode(original));

        // The render is truncated by its next run, which then fails.
        { std::ofstream truncate(file, std::ios::binary | std::ios::trunc); }
        core::llm::ChatRequest request;
        request.model = "claude-sonnet-4-5";
        request.messages.push_back({.role = "user", .content = "Look at the render."});
        request.messages.push_back({.role = "assistant", .tool_calls = {
            {.id = tool.tool_call_id, .function = {.name = "read", .arguments = "{}"}}}});
        request.messages.push_back(tool);
        const auto payload = core::llm::protocols::AnthropicProtocol{}.serialize(request);
        CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
            R"("data":")" + core::utils::Base64::encode(original) + "\""));
    }

    SECTION("rewritten while it was read: the result says so, with no image") {
        const auto tool = run(png_bytes(8, 8) + "different");
        CHECK(tool.content_parts.empty());
        CHECK_THAT(tool.content, Catch::Matchers::ContainsSubstring("changed while it was being read"));
    }

    SECTION("emptied while it was read: no empty image enters history") {
        const auto tool = run(std::string{});
        CHECK(tool.content_parts.empty());
        CHECK_THAT(tool.content, Catch::Matchers::ContainsSubstring("Read it again"));
    }

    if (had_read) tool_manager.register_tool(std::make_shared<core::tools::ReadTool>());
    else (void)tool_manager.unregister_tool("read");
}

TEST_CASE("Marking a turn reverted stamps the newest summary, and only once",
          "[agent][changes]") {
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto provider = std::make_shared<FileEditingProvider>(std::vector<std::string>{});
    core::agent::Agent agent(
        provider, tool_manager,
        test_support::make_session_context(core::workspace::WorkspaceSnapshot{
            .primary = std::filesystem::temp_directory_path(),
            .enforce = true,
            .version = 1,
        }));

    // Nothing has been recorded yet, so there is nothing to mark.
    CHECK_FALSE(agent.mark_latest_turn_changes_reverted());

    core::llm::Message answer{.role = "assistant", .content = "done"};
    answer.turn_changes.files = {core::changes::FileChange{
        .kind = core::changes::FileChangeKind::Modified,
        .path = "notes.txt",
        .diff = "--- a/notes.txt\n+++ b/notes.txt\n@@ -1 +1 @@\n-first\n+second\n",
        .added = 1,
        .deleted = 1,
    }};
    agent.append_history_message(core::llm::Message{.role = "user", .content = "edit"});
    agent.append_history_message(answer);

    CHECK(agent.mark_latest_turn_changes_reverted());
    const auto history = agent.get_history();
    const auto marked = std::ranges::find_if(
        history, [](const core::llm::Message& message) {
            return !message.turn_changes.empty();
        });
    REQUIRE(marked != history.end());
    // The summary is still what the turn did; only its standing changed, and it
    // changed in the history a resumed session is built from.
    CHECK(marked->turn_changes.reverted);
    CHECK(marked->turn_changes.files == answer.turn_changes.files);

    // A second revert of the same turn is the caller's to refuse, and says so.
    CHECK_FALSE(agent.mark_latest_turn_changes_reverted());
}

TEST_CASE("Review comments are kept with the turn they belong to",
          "[agent][changes]") {
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto provider = std::make_shared<FileEditingProvider>(std::vector<std::string>{});
    core::agent::Agent agent(
        provider, tool_manager,
        test_support::make_session_context(core::workspace::WorkspaceSnapshot{
            .primary = std::filesystem::temp_directory_path(),
            .enforce = true,
            .version = 1,
        }));

    core::llm::Message answer{.role = "assistant", .content = "done"};
    answer.turn_changes.id = "turn-1";
    answer.turn_changes.files = {core::changes::FileChange{.path = "notes.txt", .diff = "@@ -1 +1 @@\n-a\n+b\n"}};
    agent.append_history_message(core::llm::Message{.role = "user", .content = "edit"});
    agent.append_history_message(answer);

    const std::vector<core::review::Annotation> comments{{
        .id = "15319332-3c51-4bd8-a391-30de79a90551",
        .path = "notes.txt",
        .side = "new",
        .start_line = 1,
        .end_line = 1,
        .selected_text = "b",
        .comment = "Keep a.",
        .revision = "revision-1",
    }};
    CHECK(agent.set_turn_annotations("turn-1", comments));
    const auto history = agent.get_history();
    CHECK(history.back().turn_changes.annotations == comments);
    CHECK(history.back().turn_changes.files == answer.turn_changes.files);

    // A turn the conversation no longer has, or one saved before turns had an id.
    CHECK_FALSE(agent.set_turn_annotations("turn-2", comments));
    CHECK_FALSE(agent.set_turn_annotations("", comments));
}

TEST_CASE("Agent records the provider's conversation control items once per change",
          "[agent][effort][continuity]") {
    auto provider = std::make_shared<EffortUpdateProvider>();
    core::tools::ToolManager tools;
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tools, test_support::make_workspace_session_context());
    agent->set_effort_level("high");

    send_and_wait(agent, "first question");
    send_and_wait(agent, "second question");

    auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 2);
    // The first turn records the selection once.
    CHECK(control_items_in(requests[0]) == 1);
    // The second turn keeps the recorded item instead of repeating it.
    CHECK(control_items_in(requests[1]) == 1);

    // A new selection is recorded where it happened.
    agent->set_effort_level("low");
    send_and_wait(agent, "third question");
    requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 3);
    CHECK(control_items_in(requests[2]) == 2);

    // The durable history carries the change, not only the request.
    const auto history = agent->get_history();
    std::vector<std::string> efforts;
    for (const auto& message : history) {
        for (const auto& item : message.continuation_items) {
            if (item.kind != core::llm::kReasoningEffortContinuationKind) continue;
            efforts.push_back(item.payload);
        }
    }
    REQUIRE(efforts.size() == 2);
    CHECK(efforts[0].contains(R"("effort":"high")"));
    CHECK(efforts[1].contains(R"("effort":"low")"));
}

TEST_CASE("A new conversation's first control item is a baseline the wire does not send",
          "[agent][effort][continuity]") {
    // codex-rs #68979: the first request of a new thread establishes the
    // effort; only a later change is an update.
    auto provider = std::make_shared<EffortUpdateProvider>(/*restates_request=*/true);
    core::tools::ToolManager tools;
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tools, test_support::make_workspace_session_context());
    agent->set_effort_level("high");

    send_and_wait(agent, "first question");
    send_and_wait(agent, "second question");
    agent->set_effort_level("low");
    send_and_wait(agent, "third question");

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 3);
    const auto items_of = [](const core::llm::ChatRequest& request) {
        std::vector<core::llm::ContinuationItem> items;
        for (const auto& message : request.messages) {
            for (const auto& item : message.continuation_items) {
                if (item.kind == core::llm::kReasoningEffortContinuationKind) items.push_back(item);
            }
        }
        return items;
    };
    auto first = items_of(requests[0]);
    REQUIRE(first.size() == 1);
    CHECK(first[0].baseline);
    CHECK_FALSE(first[0].restates_request);
    CHECK(items_of(requests[1]).size() == 1);
    auto third = items_of(requests[2]);
    REQUIRE(third.size() == 2);
    CHECK(third[0].baseline);
    CHECK_FALSE(third[1].baseline);
    CHECK(third[1].payload.contains(R"("effort":"low")"));
}

// A provider whose endpoint takes tool changes as conversation messages, the
// way Kimi's dynamic tools do.
class DeclaredToolsProvider final : public core::llm::LLMProvider {
public:
    explicit DeclaredToolsProvider(bool declares) : declares_(declares) {}

    void stream_response(
        const core::llm::ChatRequest& request,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        {
            std::lock_guard lock(mutex_);
            requests_.push_back(request);
        }
        callback(core::llm::StreamChunk::make_content("ok"));
        callback(core::llm::StreamChunk::make_final());
    }

    [[nodiscard]] core::llm::PromptCacheProfile prompt_cache_profile(std::string_view) const noexcept override {
        auto profile = core::llm::PromptCacheProfile::documented(std::chrono::minutes{5}, false);
        profile.tool_changes_in_conversation = declares_;
        return profile;
    }

    [[nodiscard]] std::vector<core::llm::ChatRequest> requests_snapshot() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }

private:
    bool declares_;
    mutable std::mutex mutex_;
    std::vector<core::llm::ChatRequest> requests_;
};

[[nodiscard]] bool offers_tool(const core::llm::ChatRequest& request, std::string_view name) {
    return std::ranges::any_of(request.tools, [&](const core::llm::Tool& tool) {
        return tool.function.name == name;
    });
}

TEST_CASE("Agent records tool-set changes where they happen for a provider that declares them",
          "[agent][tool-declarations]") {
    auto provider = std::make_shared<DeclaredToolsProvider>(true);
    core::tools::ToolManager tools;
    tools.register_tool(std::make_shared<NamedNoopTool>("alpha"));
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tools, test_support::make_workspace_session_context());

    send_and_wait(agent, "first question");
    tools.register_tool(std::make_shared<NamedNoopTool>("beta"));
    send_and_wait(agent, "second question");

    const auto history = agent->get_history();
    std::vector<const core::llm::Message*> recorded;
    for (const auto& message : history) {
        if (!message.tool_declarations.empty()) recorded.push_back(&message);
    }
    REQUIRE(recorded.size() == 2);
    CHECK(recorded[0]->content == "first question");
    CHECK(recorded[0]->tool_declarations.baseline);
    CHECK(recorded[1]->content == "second question");
    REQUIRE(recorded[1]->tool_declarations.declared.size() == 1);
    CHECK(recorded[1]->tool_declarations.declared[0].function.name == "beta");
    CHECK(recorded[1]->tool_declarations.removed.empty());

    // The request carries the same record the history keeps.
    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 2);
    CHECK(offers_tool(requests[1], "beta"));
    CHECK(core::llm::declared_tools(requests[1].messages).has_value());
}

TEST_CASE("Agent records no tool declarations for a provider that cannot replay them",
          "[agent][tool-declarations]") {
    auto provider = std::make_shared<DeclaredToolsProvider>(false);
    core::tools::ToolManager tools;
    tools.register_tool(std::make_shared<NamedNoopTool>("alpha"));
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tools, test_support::make_workspace_session_context());

    send_and_wait(agent, "first question");
    for (const auto& message : agent->get_history()) {
        CHECK(message.tool_declarations.empty());
    }
}

TEST_CASE("Agent offers a deferred tool only through select_tools until it is selected",
          "[agent][select-tools]") {
    auto provider = std::make_shared<DeclaredToolsProvider>(false);
    core::tools::ToolManager tools;
    tools.register_tool(std::make_shared<NamedNoopTool>("alpha"));
    tools.register_tool(std::make_shared<NamedNoopTool>("lazy_search"),
                        core::tools::ToolRegistration{.loading = core::tools::ToolLoading::on_demand});
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tools, test_support::make_workspace_session_context());

    send_and_wait(agent, "first question");
    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 1);
    CHECK(offers_tool(requests[0], "alpha"));
    CHECK_FALSE(offers_tool(requests[0], "lazy_search"));
    REQUIRE(offers_tool(requests[0], core::tools::names::kSelectTools));
    const auto select = std::ranges::find_if(requests[0].tools, [](const core::llm::Tool& tool) {
        return tool.function.name == core::tools::names::kSelectTools;
    });
    CHECK(select->function.description.contains("- lazy_search"));
}

TEST_CASE("Agent records a retraction only after the item it retires",
          "[agent][effort][continuity][persistent]") {
    auto provider = std::make_shared<StandingGuidanceProvider>();
    core::tools::ToolManager tools;
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tools, test_support::make_workspace_session_context());
    const auto guidance = [&] {
        std::vector<std::string> payloads;
        for (const auto& message : agent->get_history()) {
            for (const auto& item : message.continuation_items) {
                if (item.kind == core::llm::kPersistentModeContinuationKind) {
                    payloads.push_back(item.payload);
                }
            }
        }
        return payloads;
    };

    // Nothing was ever in effect, so nothing is retired.
    agent->set_effort_level("low");
    send_and_wait(agent, "first question");
    CHECK(guidance().empty());

    agent->set_effort_level("persistent");
    send_and_wait(agent, "second question");
    send_and_wait(agent, "third question");
    CHECK(guidance() == std::vector<std::string>{R"({"guidance":"on"})"});

    // Leaving the mode retires it once.
    agent->set_effort_level("low");
    send_and_wait(agent, "fourth question");
    send_and_wait(agent, "fifth question");
    CHECK(guidance()
          == std::vector<std::string>{R"({"guidance":"on"})", R"({"guidance":"retired"})"});
    REQUIRE(provider->requests_snapshot().size() == 5);
}

TEST_CASE("A delegated worker records into the tracker it inherited and publishes nothing",
          "[agent][changes]") {
    const auto temp_path =
        std::filesystem::temp_directory_path() /
        std::format("filo_inherited_changes_{}",
                    std::chrono::steady_clock::now().time_since_epoch().count());
    TempDir temp(temp_path);
    {
        std::ofstream(temp.path() / "notes.txt") << "first\n";
    }

    auto& tool_manager = core::tools::ToolManager::get_instance();
    tool_manager.register_tool(std::make_shared<core::tools::WriteFileTool>());
    auto provider = std::make_shared<FileEditingProvider>(std::vector<std::string>{
        R"({"file_path":"notes.txt","content":"first\nsecond\n"})",
    });
    // The turn that spawned this worker owns the summary; the worker only
    // contributes to it.
    auto owner = std::make_shared<core::changes::TurnChangeTracker>(temp.path());
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tool_manager,
        test_support::make_session_context(core::workspace::WorkspaceSnapshot{
            .primary = temp.path(),
            .enforce = true,
            .version = 1,
        }),
        core::agent::ToolResultStore::default_root(),
        std::shared_ptr<core::power::SleepInhibitor>{},
        std::shared_ptr<core::session::SessionStatsRegistry>{},
        nullptr,
        std::shared_ptr<core::memory::MemorySystem>{},
        std::shared_ptr<core::scm::WorkspaceLeaseRegistry>{},
        owner);
    agent->set_permission_fn([](std::string_view, std::string_view) { return true; });

    std::size_t published = 0;
    send_and_wait(agent, "Extend the notes.",
                  core::agent::Agent::TurnCallbacks{
                      .on_turn_changes =
                          [&](const core::changes::TurnChanges&) { ++published; },
                  });

    // The owner publishes once, at its own turn end; a worker never pre-empts it.
    CHECK(published == 0);
    const auto summary = owner->changes();
    REQUIRE(summary.files.size() == 1);
    CHECK(summary.files[0].path == "notes.txt");
    CHECK(summary.files[0].added == 1);

    // The worker's own history carries no summary to be resurrected later.
    CHECK(std::ranges::count_if(agent->get_history(), [](const core::llm::Message& message) {
        return !message.turn_changes.empty();
    }) == 0);
}

TEST_CASE("Recalled memories are ranked against the prompt that opened the conversation",
          "[agent][memory][relevance]") {
    const auto temp_path =
        std::filesystem::temp_directory_path() /
        std::format("filo_memory_rank_{}",
                    std::chrono::steady_clock::now().time_since_epoch().count());
    TempDir temp(temp_path);
    ScopedCurrentPath cwd(temp.path());

    const auto context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = temp.path(),
            .enforce = true,
            .version = 1,
        });
    core::memory::MemoryStore store{temp.path() / "memory.json"};
    auto scoped = store.for_context(context);
    // Saved in the order recency would recall them, so the relevant one is last:
    // a block that still leads with it proves the query decided the order.
    REQUIRE(scoped.remember("TurnRevert replays the hunks of a turn backwards.").ok);
    REQUIRE(scoped.remember("The diff comparer opens patches in Lampo.").ok);
    REQUIRE(scoped.remember("PromptEditor launches the external editor.").ok);

    auto provider = std::make_shared<CapturingProvider>();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        core::tools::ToolManager::get_instance(),
        context,
        core::agent::ToolResultStore::default_root(),
        std::shared_ptr<core::power::SleepInhibitor>{},
        std::shared_ptr<core::session::SessionStatsRegistry>{},
        nullptr,
        std::make_shared<core::memory::MemorySystem>(
            store, std::make_shared<core::memory::NullToolRecoveryMemory>()));

    const auto system_prompt = [](const core::llm::ChatRequest& request) {
        const auto found = std::ranges::find_if(
            request.messages, [](const core::llm::Message& message) {
                return message.role == "system";
            });
        return found == request.messages.end() ? std::string{} : found->content;
    };

    send_and_wait(agent, "PromptEditor never launches the external editor");
    auto requests = provider->requests_snapshot();
    REQUIRE_FALSE(requests.empty());
    const auto first = system_prompt(requests.front());
    const auto editor = first.find("PromptEditor launches the external editor.");
    const auto revert = first.find("TurnRevert replays the hunks");
    REQUIRE(editor != std::string::npos);
    REQUIRE(revert != std::string::npos);
    CHECK(editor < revert);

    // The block lives in the cached prompt prefix, so a later turn on another
    // topic must not re-rank it: that would rewrite the prefix every turn and
    // cost the provider's prompt cache.
    send_and_wait(agent, "Now check what TurnRevert restores");
    requests = provider->requests_snapshot();
    const auto later = system_prompt(requests.back());
    const auto later_editor = later.find("PromptEditor launches the external editor.");
    const auto later_revert = later.find("TurnRevert replays the hunks");
    REQUIRE(later_editor != std::string::npos);
    REQUIRE(later_revert != std::string::npos);
    CHECK(later_editor < later_revert);
}

TEST_CASE("Insights settings reach provider requests and corrections replace the cached prefix",
          "[agent][memory][insights]") {
    TempDir temp(std::filesystem::temp_directory_path() /
        std::format("filo_insights_{}", core::session::SessionStore::generate_id()));
    ScopedCurrentPath cwd(temp.path());
    const auto context = test_support::make_session_context(core::workspace::WorkspaceSnapshot{
        .primary = temp.path(), .enforce = true, .version = 1});
    core::memory::MemoryStore store{temp.path() / "memory.json"};
    core::session::SessionStore sessions{temp.path() / "sessions"};
    for (const auto* id : {"aaaaaaaa", "bbbbbbbb", "cccccccc"}) {
        core::session::SessionData data;
        data.session_id = id;
        data.created_at = data.last_active_at = "2026-09-01T10:00:00Z";
        data.memory.emplace().store = store.path().string();
        data.messages.push_back({.role = "user", .content = "Please add unit tests. Run benchmarks then commit. Check compatibility then push."});
        REQUIRE(sessions.save(data));
    }
    auto memory = std::make_shared<core::memory::MemorySystem>(
        store, nullptr, std::make_shared<core::memory::UserInsights>(sessions, store.path()));
    auto provider = std::make_shared<CapturingProvider>();
    core::tools::ToolManager tools;
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tools, context, temp.path() / "results", nullptr, nullptr, nullptr, memory);
    core::commands::CommandExecutor executor;
    std::string report;
    core::commands::CommandContext cmd{
        .clear_input_fn = [] {},
        .append_history_fn = [&](const std::string& text) { report += text; },
        .agent = agent,
        .memory_state_fn = [&] { return store.for_context(context).load(); },
        .audit_insights_fn = [&](const auto& settings) { return memory->audit_insights(settings); },
        .set_memory_settings_fn = [&](auto settings) {
            return core::commands::CommandOperationResult{.ok = store.save_settings(settings)};
        },
    };
    const auto run = [&](std::string text) {
        report.clear();
        cmd.text = std::move(text);
        REQUIRE(executor.try_execute(cmd.text, cmd));
    };
    const auto request = [&] {
        send_and_wait(agent, "Review this change.");
        return provider->requests_snapshot().back().prompt_plan.render();
    };
    // Enable mid-conversation, after the agent has already frozen its prefix.
    CHECK_FALSE(request().contains("[Insights]"));
    run("/memory insights on");
    REQUIRE(store.settings().insights);
    REQUIRE(core::utils::DetachedWorkTracker::instance().wait_for_idle(std::chrono::seconds(10)));
    auto first = request();
    run("/memory insights");
    CHECK(report.contains("3 conversations"));
    REQUIRE(first.contains("[Insights]"));
    CHECK(first.contains("focused automated tests"));
    CHECK_FALSE(first.contains("then push"));
    const auto turn = [&](std::string prompt) {
        send_and_wait(agent, std::move(prompt));
        return provider->requests_snapshot().back();
    };
    // The checks follow the prompt they apply to, so the system prompt, and
    // with it the cached conversation, stays as it was.
    const auto checks = [](const core::llm::ChatRequest& sent) {
        const auto& last = sent.messages.back();
        return last.synthetic ? last.content : std::string{};
    };
    const auto commit = turn("Commit the changes, but don't push.");
    CHECK(checks(commit).starts_with("[Insights]\n"));
    CHECK(checks(commit).contains("performance against baseline"));
    CHECK_FALSE(checks(commit).contains("backward compatibility"));
    const auto push = turn("Now push.");
    CHECK(checks(push).contains("backward compatibility"));
    CHECK_FALSE(checks(push).contains("performance against baseline"));
    const auto review = turn("Review this change.");
    CHECK(checks(review).empty());
    for (const auto* sent : {&commit, &push, &review}) {
        CHECK(sent->prompt_plan.render() == first);
        CHECK(sent->messages.front().content == commit.messages.front().content);
    }
    REQUIRE(push.messages.size() > commit.messages.size());
    CHECK(std::ranges::equal(commit.messages, push.messages | std::views::take(commit.messages.size()),
                             {}, &core::llm::Message::content, &core::llm::Message::content));
    run("/memory insights hide before-commit-benchmark");
    CHECK_FALSE(checks(turn("Commit.")).contains("performance against baseline"));
    run("/memory insights restore before-commit-benchmark");
    CHECK(checks(turn("Commit.")).contains("performance against baseline"));
    run("/memory insights hide tests");
    CHECK_FALSE(request().contains("[Insights]"));
    run("/memory insights restore tests");
    CHECK(request().contains("[Insights]"));
    run("/memory insights off");
    CHECK_FALSE(request().contains("[Insights]"));
    CHECK(checks(turn("Commit and push.")).empty());
    CHECK_FALSE(store.settings().insights);
}

TEST_CASE("A memory the agent saves leaves the cached prompt prefix untouched",
          "[agent][memory][prompt][cache][regression]") {
    TempDir temp(std::filesystem::temp_directory_path() /
        std::format("filo_memory_prefix_{}", std::chrono::steady_clock::now().time_since_epoch().count()));
    ScopedCurrentPath cwd(temp.path());
    const auto context = test_support::make_session_context(core::workspace::WorkspaceSnapshot{
        .primary = temp.path(), .enforce = true, .version = 1});
    core::memory::MemoryStore store{temp.path() / "memory.json"};
    REQUIRE(store.for_context(context).remember("An earlier durable fact.").ok);

    core::tools::ToolManager tools;
    tools.register_tool(std::make_shared<core::tools::MemoryTool>(store));
    // The second request saves "A concise durable fact"; the third answers.
    auto provider = std::make_shared<MemoryFailureProvider>(/*correct=*/true);
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tools, context,
        core::agent::ToolResultStore::default_root(),
        std::shared_ptr<core::power::SleepInhibitor>{},
        std::shared_ptr<core::session::SessionStatsRegistry>{},
        nullptr,
        std::make_shared<core::memory::MemorySystem>(
            store, std::make_shared<core::memory::NullToolRecoveryMemory>()));
    agent->set_permission_fn([](std::string_view, std::string_view) { return true; });

    send_and_wait(agent, "Remember the fact, then answer.");
    send_and_wait(agent, "Answer the next question.");

    REQUIRE(provider->requests_.size() == 4);
    REQUIRE(std::ranges::any_of(agent->get_history(), [](const auto& message) {
        return message.role == "tool" && message.name == core::tools::names::kMemory
            && message.content.contains("\"ok\":true");
    }));
    const auto first = provider->requests_.front().prompt_plan.render();
    const auto next_turn = provider->requests_.back().prompt_plan.render();
    REQUIRE_THAT(first, Catch::Matchers::ContainsSubstring("An earlier durable fact."));
    // A rebuilt memory block would re-write the whole conversation to the
    // provider's cache; the saved fact is already in the conversation.
    CHECK(next_turn == first);
    CHECK(next_turn.find("A concise durable fact") == std::string::npos);
}

namespace {

/// A conversation one turn old whose project then gained a memory: a prompt
/// written again for no reason of its own would recall it and differ.
struct CachedConversation {
    TempDir temp{std::filesystem::temp_directory_path() /
        std::format("filo_cached_prompt_{}", core::session::SessionStore::generate_id())};
    std::filesystem::path project = temp.path() / "project";
    std::shared_ptr<CapturingProvider> provider = std::make_shared<CapturingProvider>();
    core::tools::ToolManager tools;
    std::shared_ptr<core::agent::Agent> agent;

    CachedConversation() {
        std::filesystem::create_directories(project);
        auto context = test_support::make_session_context(core::workspace::WorkspaceSnapshot{
            .primary = project, .enforce = true, .version = 1});
        // The instructions of an added folder apply when the project has none.
        context.steering_policy = {.mode = core::context::SteeringMode::Fallback};
        const core::memory::MemoryStore store{temp.path() / "memory.json"};
        agent = std::make_shared<core::agent::Agent>(
            provider, tools, context, temp.path() / "results", nullptr, nullptr, nullptr,
            std::make_shared<core::memory::MemorySystem>(
                store, std::make_shared<core::memory::NullToolRecoveryMemory>()));
        REQUIRE(store.for_context(context).remember("A fact known from the start.").ok);
        send_and_wait(agent, "first");
        REQUIRE(store.for_context(context).remember("A fact learned later.").ok);
    }

    core::llm::ChatRequest next(const std::string& prompt = "next") {
        send_and_wait(agent, prompt);
        return provider->requests_snapshot().back();
    }
    [[nodiscard]] std::string first_prompt() const {
        return provider->requests_snapshot().front().prompt_plan.render();
    }
};

} // namespace

TEST_CASE("What happens between turns leaves the cached prompt prefix untouched",
          "[agent][prompt][cache][regression]") {
    CachedConversation chat;
    REQUIRE(chat.first_prompt().contains("A fact known from the start."));

    SECTION("a fork report, a shell command or a review joins the history") {
        REQUIRE(chat.agent->append_history_message(
            {.role = "user", .content = "[Fork report] done", .synthetic = true}));
    }
    SECTION("the session is branched") {
        chat.agent->set_session_id("branch01");
    }
    SECTION("the mode is cycled back to where it was") {
        chat.agent->set_mode("PLAN");
        chat.agent->set_mode("BUILD");
    }
    SECTION("a review unit borrows the agent") {
        using Load = core::agent::Agent::HistoryLoad;
        const auto history = chat.agent->get_history();
        chat.agent->load_history({}, "", "BUILD", Load::Detach);
        CHECK(chat.next("Review this unit.").prompt_plan.render().contains("A fact learned later."));
        chat.agent->load_history(history, "", "BUILD", Load::Reattach);
    }
    SECTION("the conversation is rewound") {
        const auto kept = chat.agent->get_history();
        chat.next("A prompt sent by mistake.");
        chat.agent->load_history(kept, "", "BUILD", core::agent::Agent::HistoryLoad::Rewind);
    }
    CHECK(chat.next().prompt_plan.render() == chat.first_prompt());

    // What the user asks to change about memory does rewrite it.
    chat.agent->refresh_system_prompt();
    CHECK(chat.next().prompt_plan.render().contains("A fact learned later."));
}

TEST_CASE("A folder added mid-conversation brings its instructions in the update",
          "[agent][workspace][cache]") {
    CachedConversation chat;
    const auto folder = chat.temp.path() / "library";
    std::filesystem::create_directories(folder);
    std::ofstream(folder / "AGENTS.md") << "Always use the library naming rules.";
    REQUIRE(chat.agent->grant_workspace_paths({folder}) == 1);

    const auto told = chat.next();
    CHECK(told.prompt_plan.render() == chat.first_prompt());
    const auto update = std::ranges::find_if(told.messages, is_session_update);
    REQUIRE(update != told.messages.end());
    CHECK(update->content.contains(folder.string()));
    CHECK(update->content.contains("Always use the library naming rules."));

    // Compaction costs the cache anyway, so the prompt states it from then on.
    chat.agent->compact_history("What happened so far.");
    const auto compacted = chat.next();
    CHECK(compacted.prompt_plan.render().contains("Always use the library naming rules."));
    CHECK(compacted.prompt_plan.render().contains(folder.string()));
}

TEST_CASE("The system message says what the frozen prompt says when the plan of work changes",
          "[agent][prompt][cache][todos][regression]") {
    CachedConversation chat;
    REQUIRE(chat.agent->add_todo("Measure the cache."));
    const auto next = chat.next();
    // Gemini's wire reads the system message rather than the plan.
    REQUIRE(next.messages.front().role == "system");
    CHECK(next.messages.front().content == chat.first_prompt());
    CHECK(next.messages.front().content
          == chat.provider->requests_snapshot().front().messages.front().content);
    const auto told = [](const core::llm::ChatRequest& request) {
        return std::ranges::count_if(request.messages, [](const auto& message) {
            return message.synthetic && message.content.contains("Measure the cache.");
        });
    };
    CHECK(told(next) == 1);

    // Undoing the turn drops the update with it, so the next one repeats it.
    chat.agent->undo_last();
    chat.agent->undo_last();
    CHECK(told(chat.next()) == 1);
}

TEST_CASE("A fork that adopts its parent's prompt seed starts with the parent's request",
          "[agent][fork][prompt][cache][regression]") {
    // Observed 2026-12-11 (fork 7119df00): a fork in its parent's directory
    // rebuilt its system prompt from a memory store the parent had changed
    // since its prompt froze, so the provider cached 12k of its 243k tokens.
    TempDir temp(std::filesystem::temp_directory_path() /
        std::format("filo_fork_seed_{}", std::chrono::steady_clock::now().time_since_epoch().count()));
    ScopedCurrentPath cwd(temp.path());
    const core::workspace::WorkspaceSnapshot workspace{
        .primary = temp.path(), .enforce = true, .version = 1};
    const auto parent_context = test_support::make_session_context(
        workspace, core::context::SessionTransport::cli, "parent01");
    core::memory::MemoryStore store{temp.path() / "memory.json"};
    REQUIRE(store.for_context(parent_context).remember("PromptEditor launches the external editor.").ok);
    REQUIRE(store.for_context(parent_context).remember("TurnRevert replays hunks backwards.").ok);
    const auto memory = std::make_shared<core::memory::MemorySystem>(
        store, std::make_shared<core::memory::NullToolRecoveryMemory>());
    const auto make_agent = [&](const std::shared_ptr<CapturingProvider>& provider,
                                std::string session_id) {
        return std::make_shared<core::agent::Agent>(
            provider, core::tools::ToolManager::get_instance(),
            test_support::make_session_context(workspace, core::context::SessionTransport::cli,
                                               std::move(session_id)),
            core::agent::ToolResultStore::default_root(),
            std::shared_ptr<core::power::SleepInhibitor>{},
            std::shared_ptr<core::session::SessionStatsRegistry>{}, nullptr, memory);
    };

    auto parent_provider = std::make_shared<CapturingProvider>();
    const auto parent = make_agent(parent_provider, "parent01");
    send_and_wait(parent, "Check how PromptEditor opens the editor");
    send_and_wait(parent, "Now look at the hunks");
    const auto parent_request = parent_provider->requests_snapshot().back();
    // The parent saves a memory after its prompt froze, as parents do.
    REQUIRE(store.for_context(parent_context).remember("A fact saved mid-session.").ok);

    const auto first_request_of = [&](bool adopt) {
        auto provider = std::make_shared<CapturingProvider>();
        const auto fork = make_agent(provider, adopt ? "fork0001" : "fork0002");
        fork->load_history(parent->get_history(), {}, parent->get_mode());
        if (adopt) fork->adopt_prompt_seed(parent->prompt_seed());
        send_and_wait(fork, "[Fork assignment]\nDo the side work.");
        return provider->requests_snapshot().front();
    };
    const auto rebuilt = first_request_of(false);
    const auto adopted = first_request_of(true);

    REQUIRE_FALSE(parent_request.messages.empty());
    // Without the seed the memory block is ranked again and the prefix breaks.
    CHECK(rebuilt.prompt_plan.render() != parent_request.prompt_plan.render());
    CHECK_THAT(rebuilt.prompt_plan.render(), Catch::Matchers::ContainsSubstring("A fact saved mid-session."));
    // With it, the fork's request begins with every message the parent sent.
    CHECK(adopted.prompt_plan.render() == parent_request.prompt_plan.render());
    REQUIRE(adopted.messages.size() > parent_request.messages.size());
    for (std::size_t i = 0; i < parent_request.messages.size(); ++i) {
        CAPTURE(i);
        CHECK(adopted.messages[i].role == parent_request.messages[i].role);
        CHECK(adopted.messages[i].content == parent_request.messages[i].content);
    }
}

TEST_CASE("A fork that adopts its parent's prompt hears that the parent's plan is not its own",
          "[agent][fork][prompt]") {
    auto parent_provider = std::make_shared<CapturingProvider>();
    const auto parent = std::make_shared<core::agent::Agent>(
        parent_provider, core::tools::ToolManager::get_instance(),
        test_support::make_workspace_session_context());
    parent->restore_todos({{.id = "1", .text = "Wire the endpoint"}});
    send_and_wait(parent, "Plan the work");
    const auto parent_request = parent_provider->requests_snapshot().back();
    REQUIRE_THAT(parent_request.prompt_plan.render(), Catch::Matchers::ContainsSubstring("Wire the endpoint"));

    auto provider = std::make_shared<CapturingProvider>();
    const auto fork = std::make_shared<core::agent::Agent>(
        provider, core::tools::ToolManager::get_instance(),
        test_support::make_workspace_session_context());
    fork->load_history(parent->get_history(), {}, parent->get_mode());
    fork->adopt_prompt_seed(parent->prompt_seed());
    send_and_wait(fork, "[Fork assignment]\nDo the side work.");

    const auto request = provider->requests_snapshot().front();
    // The prompt stays the parent's, and an update after the inherited
    // history tells the fork it has no plan of its own.
    CHECK(request.prompt_plan.render() == parent_request.prompt_plan.render());
    CHECK(std::ranges::any_of(request.messages, [](const core::llm::Message& message) {
        return message.content.starts_with("[Task State Update]")
            && message.content.contains("No goal or task plan is active.");
    }));
}

TEST_CASE("Agent chains a truncated-turn continuation only after the provider stream unwinds",
          "[agent][loop][provider][regression][deadlock]") {
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto provider = std::make_shared<LockAcrossCallbackProvider>();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    // send_and_wait() bounds the turn at 5s, so a self-deadlock on the
    // provider's own lock fails here instead of hanging the suite.
    send_and_wait(agent, "Continue past the output limit.");

    // Two streams: the truncated turn and its recovery. While the recovery was
    // started from inside the terminal chunk callback, it re-entered
    // stream_response() while the provider still held inference_mutex_ and
    // blocked forever on it.
    CHECK(provider->call_count() == 2);
    const auto history = agent->get_history();
    CHECK(std::ranges::any_of(history, [](const core::llm::Message& message) {
        return message.role == "assistant" && message.content.find("finished") != std::string::npos;
    }));
}

TEST_CASE("Agent runs a truncated-turn continuation from a provider that finishes asynchronously",
          "[agent][loop][provider][regression]") {
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto provider = std::make_shared<AsyncTruncatingProvider>();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context());

    // A continuation parked "until stream_response() returns" would wait for a
    // return that has already happened, and the turn would never finish.
    send_and_wait(agent, "Continue past the output limit.");
    provider->join_all();

    CHECK(provider->call_count() == 2);
    const auto history = agent->get_history();
    CHECK(std::ranges::any_of(history, [](const core::llm::Message& message) {
        return message.role == "assistant" && message.content.find("finished") != std::string::npos;
    }));
}

namespace {

// Calls `tool_name` once, then answers; records every request.
class OneToolCallProvider final : public core::llm::LLMProvider {
public:
    explicit OneToolCallProvider(std::string tool_name) : tool_name_(std::move(tool_name)) {}

    [[nodiscard]] core::llm::ProviderCapabilities capabilities() const override {
        return {.supports_tool_calls = true};
    }

    void stream_response(
        const core::llm::ChatRequest& request,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        bool first = false;
        {
            std::lock_guard lock(mutex_);
            requests_.push_back(request);
            first = requests_.size() == 1;
        }
        if (!first) {
            callback(core::llm::StreamChunk::make_content("done"));
            callback(core::llm::StreamChunk::make_final());
            return;
        }
        core::llm::ToolCall call;
        call.index = 0;
        call.id = "withheld-call";
        call.type = "function";
        call.function.name = tool_name_;
        call.function.arguments = "{}";
        core::llm::StreamChunk chunk;
        chunk.tools = {std::move(call)};
        chunk.is_final = true;
        callback(chunk);
    }

    [[nodiscard]] std::vector<core::llm::ChatRequest> requests_snapshot() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }

private:
    std::string tool_name_;
    mutable std::mutex mutex_;
    std::vector<core::llm::ChatRequest> requests_;
};

} // namespace

TEST_CASE("A read-only mode refuses a write tool the conversation still declares",
          "[agent][tools][mode]") {
    core::tools::ToolManager tools;
    auto write = std::make_shared<CountingTool>(std::string(core::tools::names::kWriteFile));
    tools.register_tool(write);
    const auto provider = std::make_shared<OneToolCallProvider>(std::string(core::tools::names::kWriteFile));
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tools, test_support::make_workspace_session_context());
    agent->set_permission_profile(core::agent::PermissionProfile::Autonomous);

    SECTION("PLAN") {
        agent->set_mode("PLAN");
        send_and_wait(agent, "plan it");
        CHECK(write->execution_count() == 0);
        const auto requests = provider->requests_snapshot();
        REQUIRE(requests.size() == 2);
        CHECK_THAT(requests[1].messages.back().content,
                   Catch::Matchers::ContainsSubstring("read-only"));
    }
    SECTION("BUILD") {
        agent->set_mode("BUILD");
        send_and_wait(agent, "write it");
        CHECK(write->execution_count() == 1);
    }
}

TEST_CASE("A read-only mode keeps the declared tools where dropping them costs the cache",
          "[agent][tools][mode][cache][regression]") {
    core::tools::ToolManager tools;
    tools.register_tool(std::make_shared<CountingTool>(std::string(core::tools::names::kWriteFile)));
    const bool wire_takes_changes = GENERATE(false, true);
    const auto provider = std::make_shared<DeclaredToolsProvider>(wire_takes_changes);
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tools, test_support::make_workspace_session_context());

    send_and_wait(agent, "build it");
    agent->set_mode("PLAN");
    send_and_wait(agent, "plan it");
    agent->set_mode("BUILD");
    send_and_wait(agent, "go on");

    const auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 3);
    const auto names = [](const core::llm::ChatRequest& request) {
        std::vector<std::string> declared;
        for (const auto& tool : request.tools) declared.push_back(tool.function.name);
        return declared;
    };
    CHECK(offers_tool(requests[1], core::tools::names::kWriteFile) == !wire_takes_changes);
    CHECK((names(requests[1]) == names(requests[0])) == !wire_takes_changes);
    CHECK(names(requests[2]) == names(requests[0]));
}

namespace {

/// A model whose live catalog card can change while a conversation runs.
class CatalogProvider final : public core::llm::LLMProvider {
public:
    core::llm::ModelInfo card;

    void stream_response(const core::llm::ChatRequest& request,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        requests.push_back(request);
        callback(core::llm::StreamChunk::make_content("ok"));
        callback(core::llm::StreamChunk::make_final());
    }
    [[nodiscard]] std::optional<core::llm::ModelInfo> catalog_card(std::string_view) const override {
        return card;
    }
    [[nodiscard]] core::llm::PromptCacheProfile prompt_cache_profile(std::string_view) const noexcept override {
        auto profile = core::llm::PromptCacheProfile::documented(std::chrono::minutes{5}, true);
        profile.tool_changes_in_conversation = true;
        return profile;
    }

    std::vector<core::llm::ChatRequest> requests;
};

} // namespace

TEST_CASE("A catalog card that changes mid-conversation keeps the cached prompt",
          "[agent][tools][cache][regression]") {
    namespace names = core::tools::names;
    core::tools::ToolManager tools;
    const auto provider = std::make_shared<CatalogProvider>();
    provider->card.instructions_template = "You are Codex.";
    provider->card.experimental_supported_tools = {std::string(names::kSendMessageToUserAsync), "clock"};
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tools, test_support::make_workspace_session_context());
    agent->set_active_model("gpt-6.3-astra");

    send_and_wait(agent, "first");
    provider->card.experimental_supported_tools = {"clock"};
    SECTION("only the tools it lists") {}
    SECTION("its instructions too") { provider->card.instructions_template = "You are Codex, revised."; }
    send_and_wait(agent, "second");

    REQUIRE(provider->requests.size() == 2);
    const auto& first = provider->requests[0];
    const auto& second = provider->requests[1];
    CHECK(offers_tool(first, names::kSendMessageToUserAsync));
    CHECK_FALSE(offers_tool(second, names::kSendMessageToUserAsync));
    CHECK(second.prompt_plan.render() == first.prompt_plan.render());
    // The tools first declared stay, and the change is recorded where it happened.
    const auto declared = [](const core::llm::Message& message) { return message.tool_declarations.baseline; };
    const auto before = std::ranges::find_if(first.messages, declared);
    const auto after = std::ranges::find_if(second.messages, declared);
    REQUIRE(before != first.messages.end());
    REQUIRE(after != second.messages.end());
    CHECK(after->content == before->content);
    CHECK(after->tool_declarations.declared.size() == before->tool_declarations.declared.size());
    CHECK(second.messages.back().tool_declarations.removed
          == std::vector<std::string>{std::string(names::kSendMessageToUserAsync)});

    // Another model has nothing cached, so it reads its own prompt.
    const auto cached = first.prompt_plan.render();
    provider->card = {};
    agent->set_active_model("claude-opus-5-5");
    send_and_wait(agent, "third");
    CHECK(provider->requests.back().prompt_plan.render() != cached);
}

TEST_CASE("A tool selection withholds built-in tools from requests, prompt and execution",
          "[agent][tools]") {
    core::tools::ToolManager tools;
    auto shell = std::make_shared<CountingTool>(std::string(core::tools::names::kRunTerminalCommand));
    auto read = std::make_shared<CountingTool>(std::string(core::tools::names::kRead));
    auto mcp = std::make_shared<CountingTool>("linear_list_issues");
    tools.register_tool(shell);
    tools.register_tool(read);
    tools.register_tool(mcp);
    auto provider = std::make_shared<OneToolCallProvider>(std::string(core::tools::names::kRead));
    auto agent = std::make_shared<core::agent::Agent>(
        provider, tools, test_support::make_workspace_session_context());
    agent->set_permission_fn([](std::string_view, std::string_view) { return true; });
    agent->set_tool_selection(core::tools::ToolSelection::of(core::tools::ToolPreset::Minimal));

    send_and_wait(agent, "Read the file.");
    auto requests = provider->requests_snapshot();
    REQUIRE(requests.size() == 2);
    const auto& first = requests.front();
    CHECK(offers_tool(first, core::tools::names::kRunTerminalCommand));
    CHECK(offers_tool(first, "linear_list_issues"));
    CHECK(offers_tool(first, core::tools::names::kReadToolResult));
    CHECK_FALSE(offers_tool(first, core::tools::names::kRead));
    CHECK_FALSE(offers_tool(first, core::tools::names::kTask));
    CHECK_FALSE(offers_tool(first, core::tools::names::kWriteTodos));
    REQUIRE_FALSE(first.messages.empty());
    CHECK(first.messages.front().content.find("`task` tool") == std::string::npos);
    CHECK(first.messages.front().content.find("one command or script") != std::string::npos);
    // The model named a withheld tool anyway: it never ran.
    CHECK(read->execution_count() == 0);

    // A workflow that names its tools still gets them.
    core::agent::Agent::TurnCallbacks review;
    review.allowed_tools = {std::string(core::tools::names::kRead)};
    send_and_wait(agent, "Review.", std::move(review));
    requests = provider->requests_snapshot();
    CHECK(offers_tool(requests.back(), core::tools::names::kRead));

    // Every tool again, and the prompt describes subagents again.
    agent->set_tool_selection(core::tools::ToolSelection::all());
    send_and_wait(agent, "Anything.");
    requests = provider->requests_snapshot();
    CHECK(offers_tool(requests.back(), core::tools::names::kRead));
    CHECK(offers_tool(requests.back(), core::tools::names::kTask));
    CHECK(requests.back().messages.front().content.find("`task` tool") != std::string::npos);
}

namespace {

/// Fails every request; the first one with a 429 it reports, the later ones
/// before any response arrives (as a dropped connection would).
class RateLimitedThenOfflineProvider final : public core::llm::LLMProvider {
public:
    void stream_response(const core::llm::ChatRequest&,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        if (calls_.fetch_add(1, std::memory_order_acq_rel) == 0) {
            core::llm::protocols::RateLimitInfo info;
            info.is_rate_limited = true;
            info.retry_after = 600;
            set_last_rate_limit_info(info);
            callback(core::llm::StreamChunk::make_error("\n[HTTP 429: rate limited]"));
            return;
        }
        callback(core::llm::StreamChunk::make_error("\n[connection reset]"));
    }

protected:
    core::llm::protocols::QuotaReading read_rate_limit(
        std::string_view, core::llm::protocols::RateLimitInfo& info) override {
        info.is_rate_limited = true;
        info.retry_after = 3600;
        return core::llm::protocols::QuotaReading::Read;
    }

private:
    std::atomic<int> calls_{0};
};

} // namespace

TEST_CASE("A turn's rate limit is the one reported during it, not an older one",
          "[agent][rate-limit][fork][regression]") {
    // A fork that hit a quota, was continued and then failed for another
    // reason read as still out of quota: the provider's last report was the
    // old 429, and nothing told it apart from the new failure.
    auto provider = std::make_shared<RateLimitedThenOfflineProvider>();
    auto agent = std::make_shared<core::agent::Agent>(
        provider, core::tools::ToolManager::get_instance(),
        test_support::make_workspace_session_context());
    CHECK_FALSE(agent->last_turn_rate_limit().has_value());

    send_and_wait(agent, "first");
    REQUIRE(agent->last_turn_failed());
    const auto limited = agent->last_turn_rate_limit();
    REQUIRE(limited.has_value());
    CHECK(limited->is_rate_limited);

    send_and_wait(agent, "second");
    REQUIRE(agent->last_turn_failed());
    CHECK_FALSE(agent->last_turn_rate_limit().has_value());
    // The provider still remembers the 429; only the turn's own report counts.
    CHECK(provider->get_last_rate_limit_info().is_rate_limited);
    // Nor does a quota read that lands after the turn explain its failure.
    REQUIRE(provider->refresh_rate_limit({}) == core::llm::protocols::QuotaReading::Read);
    CHECK(provider->get_last_rate_limit_info().retry_after == 3600);
    CHECK_FALSE(agent->last_turn_rate_limit().has_value());
}

namespace {

/// Passes on another provider's rate-limit state, as RouterProvider does.
class RelayingProvider final : public core::llm::LLMProvider {
public:
    void stream_response(const core::llm::ChatRequest&,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        callback(core::llm::StreamChunk::make_final());
    }
    void relay(const core::llm::LLMProvider& source, std::uint64_t revision) {
        relay_rate_limit_info(source, revision);
    }
};

} // namespace

TEST_CASE("A relayed rate limit counts as a report only when its source got a new one",
          "[agent][rate-limit][router][regression]") {
    // A router passed on its target's cached 429 after a request the target
    // never got an answer to, so that old limit read as this request's.
    auto target = std::make_shared<RateLimitedThenOfflineProvider>();
    target->stream_response({}, [](const core::llm::StreamChunk&) {});  // the 429
    RelayingProvider router;

    const auto before = target->rate_limit_revision();
    router.relay(*target, before);
    CHECK(router.rate_limit_revision() == 0);
    CHECK(router.get_last_rate_limit_info().is_rate_limited);  // still shown

    router.relay(*target, before - 1);
    CHECK(router.rate_limit_revision() == 1);
    CHECK(router.last_response_rate_limit().is_rate_limited);

    // A quota read that landed after the answer is shown, but is not what
    // answered the request.
    REQUIRE(target->refresh_rate_limit({}) == core::llm::protocols::QuotaReading::Read);
    router.relay(*target, before - 1);
    CHECK(router.last_response_rate_limit().retry_after == 600);
    CHECK(router.get_last_rate_limit_info().retry_after == 3600);
}
