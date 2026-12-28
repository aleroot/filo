#include "Prompter.hpp"

#include "ProviderRuntime.hpp"
#include "core/agent/Agent.hpp"
#include "core/memory/MemorySystem.hpp"
#include "core/budget/BudgetTracker.hpp"
#include "core/cli/TrustFlagResolver.hpp"
#include "core/config/ConfigManager.hpp"
#include "core/config/SessionModelOverride.hpp"
#include "core/llm/ModelCatalogDiscovery.hpp"
#include "core/llm/ProviderFactory.hpp"
#include "core/llm/ProviderManager.hpp"
#include "core/llm/ReasoningEffortResolution.hpp"
#include "core/logging/Logger.hpp"
#include "core/mcp/McpConnectionManager.hpp"
#include "core/session/SessionData.hpp"
#include "core/session/GoalManager.hpp"
#include "core/session/SessionHandoff.hpp"
#include "core/session/SessionStats.hpp"
#include "core/session/SessionStore.hpp"
#include "core/tools/BuiltinToolRegistry.hpp"
#include "core/tools/ApplyPatchTool.hpp"
#include "core/tools/AskUserQuestionTool.hpp"
#include "core/tools/CreateDirectoryTool.hpp"
#include "core/tools/DeleteFileTool.hpp"
#include "core/tools/FileSearchTool.hpp"
#include "core/tools/GetTimeTool.hpp"
#include "core/tools/GrepSearchTool.hpp"
#include "core/tools/ListDirectoryTool.hpp"
#include "core/tools/MoveFileTool.hpp"
#include "core/tools/ReadTool.hpp"
#include "core/tools/ReplaceTool.hpp"
#include "core/tools/SearchReplaceTool.hpp"
#include "core/tools/ShellTool.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/tools/ToolPolicy.hpp"
#include "core/tools/WriteFileTool.hpp"
#include "core/tools/ActivateSkillTool.hpp"
#include "core/tools/SkillRegistry.hpp"
#include "core/utils/JsonWriter.hpp"
#include "core/utils/JsonUtils.hpp"
#include "core/utils/InterruptSignal.hpp"
#include "core/utils/StringUtils.hpp"
#ifdef FILO_ENABLE_PYTHON
#include "core/tools/PythonInterpreterTool.hpp"
#include "core/tools/SkillLoader.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <future>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <ranges>
#include <sstream>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace exec::prompter {

namespace {

enum class OutputFormat {
    Text,
    Json,
    StreamJson,
};

enum class InputFormat {
    Text,
    StreamJson,
};

struct ToolNameStats {
    int calls = 0;
    int success = 0;
    int failed = 0;
};

struct ToolStats {
    int total_calls = 0;
    int success_calls = 0;
    int failed_calls = 0;
    std::map<std::string, ToolNameStats, std::less<>> by_name;
};

[[nodiscard]] std::optional<OutputFormat> parse_output_format(std::string_view value) {
    const std::string lowered = core::utils::str::to_lower_ascii_copy(
        core::utils::str::trim_ascii_copy(value));
    if (lowered.empty() || lowered == "text") {
        return OutputFormat::Text;
    }
    if (lowered == "json") {
        return OutputFormat::Json;
    }
    if (lowered == "stream-json" || lowered == "stream_json") {
        return OutputFormat::StreamJson;
    }
    return std::nullopt;
}

[[nodiscard]] std::optional<InputFormat> parse_input_format(std::string_view value) {
    const std::string lowered = core::utils::str::to_lower_ascii_copy(
        core::utils::str::trim_ascii_copy(value));
    if (lowered.empty() || lowered == "text") {
        return InputFormat::Text;
    }
    if (lowered == "stream-json" || lowered == "stream_json") {
        return InputFormat::StreamJson;
    }
    return std::nullopt;
}

[[nodiscard]] bool stdin_has_data() {
#if defined(_WIN32)
    return _isatty(_fileno(stdin)) == 0;
#else
    return isatty(STDIN_FILENO) == 0;
#endif
}

[[nodiscard]] std::string read_stdin_all(std::istream& in = std::cin) {
    std::ostringstream oss;
    oss << in.rdbuf();
    return oss.str();
}

[[nodiscard]] std::string random_uuid_v4() {
    static std::random_device rd;
    static std::mt19937 gen(rd());
    static std::uniform_int_distribution<int> dis(0, 15);

    const auto hex = [](int value) -> char {
        static constexpr std::string_view kHex = "0123456789abcdef";
        return kHex[static_cast<std::size_t>(value & 0x0f)];
    };

    std::string out;
    out.reserve(36);
    for (int i = 0; i < 8; ++i) out.push_back(hex(dis(gen)));
    out.push_back('-');
    for (int i = 0; i < 4; ++i) out.push_back(hex(dis(gen)));
    out.push_back('-');

    // UUID v4 + RFC 4122 variant
    out.push_back('4');
    for (int i = 0; i < 3; ++i) out.push_back(hex(dis(gen)));
    out.push_back('-');

    out.push_back("89ab"[static_cast<std::size_t>(dis(gen) & 0x3)]);
    for (int i = 0; i < 3; ++i) out.push_back(hex(dis(gen)));
    out.push_back('-');

    for (int i = 0; i < 12; ++i) out.push_back(hex(dis(gen)));
    return out;
}

[[nodiscard]] std::string maybe_abbreviate_home(std::string path) {
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
        const std::string_view home_sv{home};
        if (std::string_view(path).starts_with(home_sv)) {
            return "~" + path.substr(home_sv.size());
        }
    }
    return path;
}

[[nodiscard]] std::string normalize_newlines(std::string input) {
    std::string output;
    output.reserve(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        if (input[i] == '\r') {
            if (i + 1 < input.size() && input[i + 1] == '\n') {
                ++i;
            }
            output.push_back('\n');
            continue;
        }
        output.push_back(input[i]);
    }
    return output;
}

[[nodiscard]] std::string compose_prompt(const std::optional<std::string>& prompt,
                                         std::string_view stdin_data) {
    const std::string prompt_text = prompt.has_value() ? core::utils::str::trim_ascii_copy(*prompt) : std::string{};
    const std::string piped_text = core::utils::str::trim_ascii_copy(stdin_data);

    if (prompt_text.empty()) {
        return piped_text;
    }

    if (piped_text.empty()) {
        return prompt_text;
    }

    std::string combined;
    combined.reserve(prompt_text.size() + piped_text.size() + 64);
    combined += prompt_text;
    combined += "\n\n";
    combined += "Input from stdin:\n";
    combined += piped_text;
    return combined;
}

[[nodiscard]] std::optional<core::session::SessionData>
resolve_resume_request(const RunOptions& options,
                       const core::session::SessionStore& store,
                       const std::filesystem::path& cwd,
                       std::string& error) {
    error.clear();

    if (options.continue_last && options.resume_session.has_value()) {
        error = "--continue cannot be combined with --resume in prompter mode.";
        return std::nullopt;
    }

    if (options.continue_last) {
        auto resumed = store.load_most_recent_for_project(cwd.string());
        if (!resumed.has_value()) {
            error = "No resumable session found for the current project.";
        }
        return resumed;
    }

    if (!options.resume_session.has_value()) {
        return std::nullopt;
    }

    const auto& req = *options.resume_session;
    auto resumed = req.empty() ? store.load_most_recent() : store.load(req);
    if (!resumed.has_value()) {
        error = req.empty()
            ? "No resumable session found."
            : std::format("Could not find session '{}'", req);
    }
    return resumed;
}

void register_default_tools(core::tools::ToolManager& tool_manager,
                            const core::memory::MemoryStore& memory_store) {
    auto options = core::tools::agent_builtin_tool_options();
    options.memory_store = memory_store;
    options.ask_user_question_callback = [](core::tools::QuestionRequest request) {
        if (request.promise) {
            request.promise->set_value(std::nullopt);
        }
    };
    core::tools::register_builtin_tools(tool_manager, std::move(options));
}

[[nodiscard]] std::string format_double(double value, int precision = 6) {
    return std::format("{:.{}f}", value, precision);
}

[[nodiscard]] std::string build_stats_json(const core::session::SessionStats::Snapshot& snapshot,
                                           const core::llm::TokenUsage& totals,
                                           double cost_usd,
                                           const ToolStats& tool_stats) {
    core::utils::JsonWriter writer(4096);
    {
        auto _obj = writer.object();

        writer.key("models");
        {
            auto _models = writer.object();
            bool first_model = true;
            for (const auto& model : snapshot.per_model) {
                if (!first_model) {
                    writer.comma();
                }
                first_model = false;

                writer.key(model.model);
                {
                    auto _model = writer.object();
                    writer.kv_num("calls", model.call_count).comma();
                    writer.key("tokens");
                    {
                        auto _tokens = writer.object();
                        writer.kv_num("input", model.prompt_tokens).comma()
                              .kv_num("output", model.completion_tokens).comma()
                              .kv_num("total", model.prompt_tokens + model.completion_tokens);
                    }
                    writer.comma().key("cost_usd").raw(format_double(model.cost_usd));
                }
            }
        }

        writer.comma().key("usage");
        {
            auto _usage = writer.object();
            writer.kv_num("prompt_tokens", totals.prompt_tokens).comma()
                  .kv_num("completion_tokens", totals.completion_tokens).comma()
                  .kv_num("total_tokens", totals.total_tokens).comma()
                  .kv_num("cached_prompt_tokens", totals.cached_prompt_tokens).comma()
                  .kv_num("cache_creation_prompt_tokens", totals.cache_creation_prompt_tokens).comma()
                  .kv_num("reasoning_tokens", totals.reasoning_tokens).comma()
                  .key("cost_usd").raw(format_double(cost_usd));
        }

        writer.comma().key("tools");
        {
            auto _tools = writer.object();
            writer.kv_num("total_calls", tool_stats.total_calls).comma()
                  .kv_num("success", tool_stats.success_calls).comma()
                  .kv_num("failed", tool_stats.failed_calls).comma()
                  .key("by_name");

            {
                auto _by_name = writer.object();
                bool first_name = true;
                for (const auto& [name, counts] : tool_stats.by_name) {
                    if (!first_name) {
                        writer.comma();
                    }
                    first_name = false;

                    writer.key(name);
                    {
                        auto _counts = writer.object();
                        writer.kv_num("calls", counts.calls).comma()
                              .kv_num("success", counts.success).comma()
                              .kv_num("failed", counts.failed);
                    }
                }
            }

            writer.comma().key("per_tool");
            {
                auto _per_tool = writer.array();
                bool first_tool = true;
                for (const auto& tool : snapshot.per_tool) {
                    if (!first_tool) {
                        writer.comma();
                    }
                    first_tool = false;

                    {
                        auto _tool = writer.object();
                        writer.kv_str("name", tool.tool).comma()
                              .kv_num("calls", tool.call_count).comma()
                              .kv_num("success", tool.success_count).comma()
                              .kv_num("failed", tool.call_count - tool.success_count).comma()
                              .kv_num("output_tokens", tool.attributed_completion_tokens).comma()
                              .key("cost_usd").raw(format_double(tool.attributed_cost_usd)).comma()
                              .kv_num("argument_tokens", tool.argument_tokens).comma()
                              .kv_num("result_tokens", tool.result_tokens);
                    }
                }
            }
        }
    }

    return std::move(writer).take();
}

[[nodiscard]] std::string make_session_start_event(std::string_view session_id,
                                                   std::string_view provider,
                                                   std::string_view model,
                                                   std::string_view mode,
                                                   bool resumed) {
    core::utils::JsonWriter writer(512);
    {
        auto _obj = writer.object();
        writer.kv_str("type", "system").comma()
              .kv_str("subtype", "session_start").comma()
              .kv_str("uuid", random_uuid_v4()).comma()
              .kv_str("session_id", session_id).comma()
              .kv_str("timestamp", core::session::SessionStore::now_iso8601()).comma()
              .kv_str("provider", provider).comma()
              .kv_str("model", model).comma()
              .kv_str("mode", mode).comma()
              .kv_bool("resumed", resumed);
    }
    return std::move(writer).take();
}

[[nodiscard]] std::string make_assistant_delta_event(std::string_view session_id,
                                                     std::string_view delta) {
    core::utils::JsonWriter writer(512 + delta.size());
    {
        auto _obj = writer.object();
        writer.kv_str("type", "assistant").comma()
              .kv_str("subtype", "content_delta").comma()
              .kv_str("uuid", random_uuid_v4()).comma()
              .kv_str("session_id", session_id).comma()
              .kv_str("timestamp", core::session::SessionStore::now_iso8601()).comma()
              .kv_str("delta", delta);
    }
    return std::move(writer).take();
}

[[nodiscard]] std::string make_tool_event(std::string_view session_id,
                                          std::string_view subtype,
                                          std::string_view tool_name,
                                          std::string_view payload,
                                          bool include_success,
                                          bool success = false) {
    core::utils::JsonWriter writer(768 + payload.size());
    {
        auto _obj = writer.object();
        writer.kv_str("type", "tool").comma()
              .kv_str("subtype", subtype).comma()
              .kv_str("uuid", random_uuid_v4()).comma()
              .kv_str("session_id", session_id).comma()
              .kv_str("timestamp", core::session::SessionStore::now_iso8601()).comma()
              .kv_str("name", tool_name);

        if (!payload.empty()) {
            writer.comma().kv_str("payload", payload);
        }

        if (include_success) {
            writer.comma().kv_bool("success", success);
        }
    }
    return std::move(writer).take();
}

[[nodiscard]] std::string make_assistant_message_event(std::string_view session_id,
                                                        std::string_view model,
                                                        std::string_view message) {
    core::utils::JsonWriter writer(1024 + message.size());
    {
        auto _obj = writer.object();
        writer.kv_str("type", "assistant").comma()
              .kv_str("uuid", random_uuid_v4()).comma()
              .kv_str("session_id", session_id).comma()
              .kv_str("timestamp", core::session::SessionStore::now_iso8601()).comma()
              .key("message");
        {
            auto _msg = writer.object();
            writer.kv_str("id", random_uuid_v4()).comma()
                  .kv_str("type", "message").comma()
                  .kv_str("role", "assistant").comma()
                  .kv_str("model", model).comma()
                  .key("content");
            {
                auto _arr = writer.array();
                {
                    auto _item = writer.object();
                    writer.kv_str("type", "text").comma()
                          .kv_str("text", message);
                }
            }
        }
    }
    return std::move(writer).take();
}

[[nodiscard]] std::string make_result_event(std::string_view session_id,
                                            bool is_error,
                                            std::int64_t duration_ms,
                                            std::string_view result,
                                            std::string_view stats_json,
                                            const core::agent::Agent::SpeedStatus& speed) {
    core::utils::JsonWriter writer(2048 + result.size() + stats_json.size());
    {
        auto _obj = writer.object();
        writer.kv_str("type", "result").comma()
              .kv_str("subtype", is_error ? "error" : "success").comma()
              .kv_str("uuid", random_uuid_v4()).comma()
              .kv_str("session_id", session_id).comma()
              .kv_str("timestamp", core::session::SessionStore::now_iso8601()).comma()
              .kv_bool("is_error", is_error).comma()
              .kv_num("duration_ms", duration_ms).comma()
              .kv_str("result", result);
        // What fast mode did, when it was asked for or the last response ran fast.
        if (speed.requested == core::llm::Speed::Fast
            || (speed.last && speed.last->served == core::llm::Speed::Fast)) {
            writer.comma().key("speed");
            auto _speed = writer.object();
            writer.kv_str("requested", !speed.requested ? "default"
                                         : *speed.requested == core::llm::Speed::Fast ? "fast" : "standard");
            if (speed.last) {
                writer.comma().kv_str("served",
                                      speed.last->served == core::llm::Speed::Fast ? "fast" : "standard");
                if (!speed.last->note.empty()) writer.comma().kv_str("note", speed.last->note);
            }
        }
        writer.comma().key("stats").raw(stats_json);
    }
    return std::move(writer).take();
}

[[nodiscard]] std::string join_json_array(const std::vector<std::string>& events) {
    std::string out;
    std::size_t total = 2;
    for (const auto& e : events) {
        total += e.size() + 1;
    }
    out.reserve(total);

    out.push_back('[');
    for (std::size_t i = 0; i < events.size(); ++i) {
        if (i > 0) {
            out.push_back(',');
        }
        out += events[i];
    }
    out.push_back(']');
    return out;
}

[[nodiscard]] bool ends_with_line_break(std::string_view text) {
    return !text.empty() && (text.back() == '\n' || text.back() == '\r');
}

/// The run's MCP servers: connecting in the background from construction, and
/// disconnected, their processes with them, when the run ends.
class McpConnections {
public:
    McpConnections(const RuntimeContext& runtime, core::tools::ToolManager& tool_manager)
        : active_(!runtime.mcp_servers.empty()) {
        if (!active_) return;
        core::config::AppConfig config;
        config.mcp_servers = runtime.mcp_servers;
        manager_.connect_all_async(config, tool_manager, runtime.provider, runtime.model_name);
    }
    ~McpConnections() {
        if (active_) manager_.shutdown_all();
    }
    McpConnections(const McpConnections&) = delete;
    McpConnections& operator=(const McpConnections&) = delete;

    /// Wait for the servers, or until a Ctrl-C. False when some are not ready.
    [[nodiscard]] bool wait() const {
        return !active_
            || manager_.wait_until_settled(core::mcp::McpConnectionManager::kTurnSettleWait,
                                           &core::utils::InterruptSignal::interrupted);
    }

private:
    core::mcp::McpConnectionManager& manager_ = core::mcp::McpConnectionManager::get_instance();
    bool active_;
};

[[nodiscard]] RuntimeContext build_runtime_context(
    const RunOptions& options,
    std::string& error) {
    error.clear();
    const auto loaded = load_provider_runtime(options.startup_model);
    if (!loaded.error.empty()) {
        error = loaded.error;
        return {};
    }
    RuntimeContext runtime;
    runtime.provider = loaded.provider;
    runtime.provider_name = loaded.provider_name;
    runtime.model_name = loaded.model_name;
    runtime.default_mode = loaded.default_mode;
    runtime.mcp_servers = core::config::ConfigManager::get_instance().get_config().mcp_servers;
    return runtime;
}

} // namespace

bool should_run(bool explicit_prompter,
                bool prompt_provided,
                bool has_stdin_data,
                bool output_format_provided,
                bool input_format_provided,
                bool include_partial_messages,
                bool continue_last) {
    return explicit_prompter
        || prompt_provided
        || has_stdin_data
        || output_format_provided
        || input_format_provided
        || include_partial_messages
        || continue_last;
}

RunDiagnostics run_for_test(const RunOptions& options,
                            const RuntimeContext& runtime,
                            const StreamInput& input,
                            std::ostream& out,
                            std::ostream& err,
                            std::optional<std::filesystem::path> session_dir_override) {
    RunDiagnostics diagnostics;

    if (!runtime.provider) {
        diagnostics.exit_code = 1;
        err << "Prompter mode failed: no provider is available.\n";
        return diagnostics;
    }

    const auto output_format_opt = parse_output_format(options.output_format);
    if (!output_format_opt.has_value()) {
        diagnostics.exit_code = 2;
        err << "Invalid --output-format. Supported values: text, json, stream-json.\n";
        return diagnostics;
    }

    const auto input_format_opt = parse_input_format(options.input_format);
    if (!input_format_opt.has_value()) {
        diagnostics.exit_code = 2;
        err << "Invalid --input-format. Supported values: text, stream-json.\n";
        return diagnostics;
    }

    const auto output_format = *output_format_opt;
    const auto input_format = *input_format_opt;

    if (options.include_partial_messages && output_format != OutputFormat::StreamJson) {
        diagnostics.exit_code = 2;
        err << "--include-partial-messages requires --output-format stream-json.\n";
        return diagnostics;
    }

    if (input_format == InputFormat::StreamJson) {
        diagnostics.exit_code = 2;
        err << "--input-format stream-json is not implemented yet in prompter mode.\n";
        return diagnostics;
    }

    std::string stdin_data = input.has_stdin_data
        ? normalize_newlines(input.stdin_data)
        : std::string{};

    diagnostics.final_prompt = compose_prompt(options.prompt, stdin_data);
    if (core::utils::str::trim_ascii_copy(diagnostics.final_prompt).empty()) {
        diagnostics.exit_code = 2;
        err << "Prompter mode requires a prompt via --prompt/-p or stdin input.\n";
        return diagnostics;
    }

    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto memory_system = core::memory::make_memory_system(
        core::memory::MemoryConfig{
            .tool_recovery = core::config::ConfigManager::get_instance()
                                 .get_config()
                                 .tool_recovery});
    register_default_tools(tool_manager, memory_system->semantic());
    const McpConnections mcp_connections(runtime, tool_manager);

    auto agent_session_context = core::context::make_session_context(
        core::workspace::Workspace::get_instance().snapshot(),
        core::context::SessionTransport::cli);
    agent_session_context.steering_policy = options.steering_policy;
    auto session_stats_registry =
        core::session::SessionStatsRegistry::shared_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        runtime.provider,
        tool_manager,
        agent_session_context,
        core::agent::ToolResultStore::default_root(),
        std::shared_ptr<core::power::SleepInhibitor>{},
        session_stats_registry,
        &core::budget::BudgetTracker::get_instance(),
        memory_system);
    agent->set_active_provider_name(runtime.provider_name);
    if (!runtime.default_mode.empty()) {
        agent->set_mode(runtime.default_mode);
    }
    if (!runtime.model_name.empty()) {
        agent->set_active_model(runtime.model_name);
    }
    if (options.startup_effort.has_value()) {
        agent->set_effort_level(*options.startup_effort);
    }
    agent->set_speed(options.startup_speed
        ? options.startup_speed
        : core::llm::parse_speed(core::config::ConfigManager::get_instance().get_config().fast_mode));
    agent->apply_tool_setting(core::config::ConfigManager::get_instance().get_config());
    if (options.startup_tools.has_value()) {
        agent->set_tool_selection(core::tools::ToolSelection::from_setting(*options.startup_tools));
    }
    // The advisor this process asked for.
    const auto startup_advisor = options.startup_advisor.has_value()
        ? core::llm::parse_advisor_selection(*options.startup_advisor)
        : std::optional<std::string>{};

    const auto trust_resolution =
        core::cli::resolve_trust_flags(options.yolo, options.trusted_tools);

    if (trust_resolution.trust_all_tools) {
        agent->set_permission_profile(core::agent::PermissionProfile::Autonomous);
    } else if (!trust_resolution.trusted_tool_names.empty()) {
        std::unordered_set<std::string> trusted_sensitive_tools{
            trust_resolution.trusted_tool_names.begin(),
            trust_resolution.trusted_tool_names.end(),
        };
        agent->set_permission_profile(core::agent::PermissionProfile::Interactive);
        agent->set_permission_fn(
            [trusted_tools = std::move(trusted_sensitive_tools)](
                std::string_view tool_name,
                std::string_view /*tool_args*/) {
                const auto canonical =
                    core::tools::policy::canonical_tool_name(tool_name);
                return trusted_tools.contains(canonical);
            });
    }

    auto& budget_tracker = core::budget::BudgetTracker::get_instance();
    budget_tracker.reset_session(std::string_view{});

    const auto session_dir = session_dir_override.value_or(
        core::session::SessionStore::default_sessions_dir());
    core::session::SessionStore store(session_dir);
    agent->set_execution_journal(std::make_shared<core::session::ExecutionJournal>(
        core::session::ExecutionJournal::root_in(session_dir)));

    std::string session_id = core::session::SessionStore::generate_id();
    std::string session_name;
    std::string created_at = core::session::SessionStore::now_iso8601();
    core::session::GoalManager goal_manager{&core::session::SessionStore::now_iso8601};

    std::optional<core::session::SessionData> resumed_session;
    {
        std::string resume_error;
        resumed_session = resolve_resume_request(
            options,
            store,
            std::filesystem::current_path(),
            resume_error);

        if ((options.continue_last || options.resume_session.has_value())
            && !resumed_session.has_value()) {
            diagnostics.exit_code = 1;
            err << "Prompter mode: " << resume_error << "\n";
            return diagnostics;
        }

        // Warn (non-fatal) when --resume pulls in a session from another
        // project directory. --continue can't mismatch (it is already scoped
        // to the current dir), but checking unconditionally keeps this DRY
        // with the TUI: working_dir_mismatch_notice returns nullopt on a match.
        if (resumed_session.has_value()) {
            if (auto notice = core::session::SessionStore::working_dir_mismatch_notice(
                    resumed_session->working_dir,
                    std::filesystem::current_path().string());
                notice.has_value()) {
                err << *notice << "\n";
            }
        }
    }

    if (resumed_session.has_value()) {
        diagnostics.used_resumed_session = true;
        diagnostics.resumed_session_id = resumed_session->session_id;
        goal_manager.restore(resumed_session->goal);
        agent->restore_todos(resumed_session->todos);
        agent->restore_session_memory(resumed_session->memory);
        if (auto notice = core::session::SessionStore::memory_store_mismatch_notice(
                resumed_session->memory, agent->session_memory().store);
            notice.has_value()) {
            err << *notice << "\n";
        }
        if (options.continue_last) {
            resumed_session->goal.reset();
            agent->load_history(
                {},
                core::session::build_handoff_summary(*resumed_session),
                resumed_session->mode);
            agent->set_session_goal(goal_manager.active_goal());
        } else {
            session_id = resumed_session->session_id;
            session_name = resumed_session->name;
            created_at = resumed_session->created_at;
            agent->set_session_id(session_id);
            agent->load_history(
                std::move(resumed_session->messages),
                resumed_session->context_summary,
                resumed_session->mode);
            agent->restore_prompt_cache(*resumed_session);
            agent->set_session_goal(goal_manager.active_goal());
        }
        resumed_session.reset();
    }

    agent->set_session_id(session_id);
    session_stats_registry->reset(session_id);

    // Keep one stable external session id for the entire prompter run even if
    // the internal persisted session rotates between tool-loop steps.
    const std::string emitted_session_id = session_id;

    agent->set_efficiency_decision_fn(
        [owner = std::weak_ptr{agent}, session_stats_registry,
         &store, &session_id, &session_name, &created_at, &runtime](
            const core::session::SessionEfficiencyDecision&) {
            const auto agent = owner.lock();
            if (!agent) return;
            auto snap_mode = agent->get_mode();
            auto snap_context = agent->get_context_summary();

            core::session::SessionData archived;
            archived.session_id = session_id;
            archived.name = session_name;
            archived.created_at = created_at;
            archived.last_active_at = core::session::SessionStore::now_iso8601();
            archived.working_dir = std::filesystem::current_path().string();
            archived.provider = runtime.provider_name;
            archived.model = runtime.model_name;
            archived.mode = snap_mode;
            archived.context_summary = snap_context;
            archived.messages = agent->get_history();
            archived.todos = agent->get_todos();
            archived.memory = agent->session_memory();

            const auto& budget = core::budget::BudgetTracker::get_instance();
            const auto total = budget.session_total(session_id);
            archived.stats.prompt_tokens = total.prompt_tokens;
            archived.stats.completion_tokens = total.completion_tokens;
            archived.stats.cost_usd = budget.session_cost_usd(session_id);
            const auto stats_snapshot = session_stats_registry->snapshot(session_id);
            archived.stats.turn_count = stats_snapshot.turn_count;
            archived.stats.tool_calls_total = stats_snapshot.tool_calls_total;
            archived.stats.tool_calls_success = stats_snapshot.tool_calls_success;
            archived.handoff_summary = core::session::build_handoff_summary(archived);

            std::string save_error;
            if (!store.save(archived, &save_error)) {
                core::logging::warn(
                    "Skipping prompter session rotation for {} because archival save failed: {}",
                    archived.session_id,
                    save_error);
                return;
            }

            agent->compact_history(archived.handoff_summary);
            core::budget::BudgetTracker::get_instance().reset_session(session_id);

            session_id = core::session::SessionStore::generate_id();
            created_at = core::session::SessionStore::now_iso8601();
            agent->set_session_id(session_id);
            session_stats_registry->reset(session_id);
        });

    // The run has a single turn, so its first request has to offer the tools.
    if (!mcp_connections.wait()) {
        if (core::utils::InterruptSignal::interrupted()) {
            diagnostics.exit_code = 130;
            return diagnostics;
        }
        err << "Some MCP servers are still connecting; their tools may be missing from this run.\n";
    }

    std::mutex emit_mutex;
    std::vector<std::string> buffered_events;

    auto emit_text = [&](std::string_view text) {
        std::lock_guard lock(emit_mutex);
        out << text;
        out.flush();
        diagnostics.rendered_output.append(text);
    };

    auto emit_line = [&](std::string_view line) {
        std::lock_guard lock(emit_mutex);
        out << line << '\n';
        out.flush();
        diagnostics.rendered_output.append(line);
        diagnostics.rendered_output.push_back('\n');
    };

    auto emit_event = [&](std::string event_json) {
        if (output_format == OutputFormat::StreamJson) {
            emit_line(event_json);
        } else if (output_format == OutputFormat::Json) {
            std::lock_guard lock(emit_mutex);
            buffered_events.push_back(std::move(event_json));
        }
    };

    if (output_format != OutputFormat::Text) {
        const std::string mode_name = agent->get_mode();
        emit_event(make_session_start_event(
            emitted_session_id,
            runtime.provider_name,
            runtime.model_name,
            mode_name,
            diagnostics.used_resumed_session));
    }

    const auto history_before = agent->get_history().size();

    ToolStats tool_stats;
    std::mutex state_mutex;
    std::string streamed_text;

    // The advisor notice and the tool events are written from the agent's
    // thread, so they take the same lock.
    std::mutex advisor_notice_mutex;

    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool done = false;

    const auto start_time = std::chrono::steady_clock::now();

    // `ultrathink` counts only in what the user wrote: the -p prompt, or stdin
    // when it is the prompt. Piped input next to a -p prompt is data.
    const bool has_prompt_argument = options.prompt.has_value()
        && !core::utils::str::trim_ascii_view(*options.prompt).empty();
    const std::string_view typed_prompt =
        has_prompt_argument ? std::string_view(*options.prompt) : std::string_view(stdin_data);
    const std::string effort_floor = core::llm::ultrathink_requested(typed_prompt)
        ? std::string(core::llm::kUltrathinkEffort)
        : std::string{};

    // The turn runs on its own thread, so that a Ctrl-C can stop it: the
    // agent stops the request it is serving, and the endpoint is told to stop
    // the response before the connection goes away.
    std::thread turn_thread([&] {
        agent->send_message(
            diagnostics.final_prompt,
            [&](const std::string& chunk) {
                {
                    std::lock_guard lock(state_mutex);
                    streamed_text += chunk;
                }

                if (output_format == OutputFormat::Text) {
                    emit_text(chunk);
                } else if (output_format == OutputFormat::StreamJson
                           && options.include_partial_messages
                           && !chunk.empty()) {
                    emit_event(make_assistant_delta_event(emitted_session_id, chunk));
                }
            },
            [&](const std::string& tool_name, const std::string& tool_payload) {
                {
                    std::lock_guard lock(state_mutex);
                    auto& stats = tool_stats.by_name[tool_name];
                    stats.calls += 1;
                    tool_stats.total_calls += 1;
                }

                if (output_format == OutputFormat::StreamJson) {
                    emit_event(make_tool_event(
                        emitted_session_id,
                        "start",
                        tool_name,
                        tool_payload,
                        false));
                }
            },
            [&]() {
                std::lock_guard lock(done_mutex);
                done = true;
                done_cv.notify_all();
            },
            core::agent::Agent::TurnCallbacks{
                .on_step_begin = {},
                .on_tool_start = {},
                .on_tool_finish = [&](const core::llm::ToolCall& tool_call,
                                      const core::llm::Message& result) {
                    const bool success = result.content.find("\"error\"") == std::string::npos;

                    {
                        std::lock_guard lock(state_mutex);
                        auto& stats = tool_stats.by_name[tool_call.function.name];
                        if (success) {
                            stats.success += 1;
                            tool_stats.success_calls += 1;
                        } else {
                            stats.failed += 1;
                            tool_stats.failed_calls += 1;
                        }
                    }

                    if (output_format == OutputFormat::StreamJson) {
                        emit_event(make_tool_event(
                            emitted_session_id,
                            "finish",
                            tool_call.function.name,
                            result.content,
                            true,
                            success));
                    }
                },
                .effort_floor = effort_floor,
                .advisor_override = startup_advisor.value_or(std::string{}),
                .on_advisor_event = [&](const core::llm::AdvisorEvent& event) {
                    // The advisor runs inside the provider's turn: the client only
                    // learns that it happened. The notice goes to stderr, so the
                    // answer on stdout stays exactly what the caller asked for.
                    const std::string label = event.advisor_model.empty()
                        ? std::string("the advisor")
                        : event.advisor_model;
                    std::lock_guard lock(advisor_notice_mutex);
                    switch (event.state) {
                        case core::llm::AdvisorCallState::Pending:
                            err << "[advisor] consulting " << label << ".\n";
                            break;
                        case core::llm::AdvisorCallState::Reviewed:
                            err << "[advisor] " << label << " answered.\n";
                            break;
                        case core::llm::AdvisorCallState::Unavailable:
                            err << "[advisor] the consultation failed";
                            if (!event.error_code.empty()) {
                                err << " (" << event.error_code << ")";
                            }
                            err << ".\n";
                            break;
                        case core::llm::AdvisorCallState::Refused:
                            err << "[advisor] the provider refused to run the advisor";
                            if (!event.detail.empty()) err << ": " << event.detail;
                            err << ".\n";
                            break;
                    }
                },
            });
    });

    bool timed_out = false;
    bool interrupted = false;
    {
        std::unique_lock lock(done_mutex);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(30);
        bool stop_requested = false;
        while (!done_cv.wait_for(lock, std::chrono::milliseconds(100), [&] { return done; })) {
            if (stop_requested) continue;
            if (core::utils::InterruptSignal::interrupted()) {
                // The user asked the turn to stop: the provider tells the
                // endpoint to stop the response it is serving.
                interrupted = true;
                stop_requested = true;
                agent->request_stop();
            } else if (std::chrono::steady_clock::now() >= deadline) {
                timed_out = true;
                stop_requested = true;
                agent->request_stop();
            }
        }
    }
    // The thread owns the turn, and the turn reads the state around it: it
    // has to end before that state goes away.
    turn_thread.join();

    if (timed_out) {
        diagnostics.exit_code = 1;
        err << "Prompter mode timed out while waiting for the agent response.\n";
        return diagnostics;
    }

    const auto finished_at = std::chrono::steady_clock::now();
    const auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        finished_at - start_time).count();

    if (output_format == OutputFormat::Text
        && !diagnostics.rendered_output.empty()
        && !ends_with_line_break(diagnostics.rendered_output)) {
        emit_text("\n");
    }

    auto history_after = agent->get_history();
    if (history_after.size() >= history_before) {
        for (const auto& msg : std::span<const core::llm::Message>(
                 history_after.data() + history_before,
                 history_after.size() - history_before)) {
            if (msg.role == "assistant" && !msg.content.empty()) {
                // Each step's text is its own paragraph (a progress note,
                // then the answer), not the continuation of the last one.
                if (!diagnostics.final_text_response.empty()) diagnostics.final_text_response += "\n\n";
                diagnostics.final_text_response += msg.content;
            }
        }
    }

    if (diagnostics.final_text_response.empty()) {
        std::lock_guard lock(state_mutex);
        diagnostics.final_text_response = streamed_text;
    }

    const auto totals = core::budget::BudgetTracker::get_instance().session_total(session_id);
    const auto cost_usd =
        core::budget::BudgetTracker::get_instance().session_cost_usd(session_id);
    const auto snapshot = session_stats_registry->snapshot(session_id);
    const auto stats_json = build_stats_json(snapshot, totals, cost_usd, tool_stats);
    const bool request_failed = snapshot.api_calls_total > snapshot.api_calls_success;

    if (output_format != OutputFormat::Text) {
        emit_event(make_assistant_message_event(
            emitted_session_id,
            runtime.model_name,
            diagnostics.final_text_response));

        emit_event(make_result_event(
            emitted_session_id,
            request_failed,
            duration_ms,
            diagnostics.final_text_response,
            stats_json,
            agent->speed_status()));
    }

    if (output_format == OutputFormat::Json) {
        std::vector<std::string> events_copy;
        {
            std::lock_guard lock(emit_mutex);
            events_copy = buffered_events;
        }
        const std::string json_array = join_json_array(events_copy);
        emit_line(json_array);
    }

    core::session::SessionData data;
    data.session_id = session_id;
    data.name = session_name;
    data.created_at = created_at;
    data.last_active_at = core::session::SessionStore::now_iso8601();
    data.working_dir = std::filesystem::current_path().string();
    data.provider = runtime.provider_name;
    data.model = runtime.model_name;
    data.mode = agent->get_mode();
    data.context_summary = agent->get_context_summary();
    data.messages = std::move(history_after);
    data.goal = goal_manager.current();
    data.todos = agent->get_todos();
    data.memory = agent->session_memory();
    data.prompt = agent->saved_prompt();
    data.stats.prompt_tokens = totals.prompt_tokens;
    data.stats.completion_tokens = totals.completion_tokens;
    data.stats.cost_usd = cost_usd;
    data.stats.turn_count = snapshot.turn_count;
    data.stats.tool_calls_total = snapshot.tool_calls_total;
    data.stats.tool_calls_success = snapshot.tool_calls_success;
    data.handoff_summary = core::session::build_handoff_summary(data);

    std::string save_error;
    if (!store.save(data, &save_error)) {
        core::logging::warn("Prompter session save failed: {}", save_error);
    }

    diagnostics.session_id = session_id;
    diagnostics.session_file_path = maybe_abbreviate_home(store.compute_path(data).string());
    diagnostics.exit_code = interrupted ? 130 : (request_failed ? 1 : 0);
    return diagnostics;
}

int run(const RunOptions& options) {
    // A Ctrl-C stops the turn instead of killing the process: the endpoint is
    // told to stop the response it is serving. An earlier interrupt does not
    // belong to this run.
    core::utils::InterruptSignal::clear();
    const core::utils::InterruptSignal interrupt_watcher;

    std::string runtime_error;
    RuntimeContext runtime = build_runtime_context(options, runtime_error);
    if (!runtime_error.empty()) {
        std::cerr << "Prompter mode failed: " << runtime_error << "\n";
        return 1;
    }

    StreamInput input;
    input.has_stdin_data = stdin_has_data();
    if (input.has_stdin_data) {
        input.stdin_data = read_stdin_all();
    }

    auto diagnostics = run_for_test(options, runtime, input, std::cout, std::cerr);
    return diagnostics.exit_code;
}

} // namespace exec::prompter
