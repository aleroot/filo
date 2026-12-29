#pragma once

#include <functional>
#include <map>
#include <string>
#include <vector>
#include <unordered_map>
#include <optional>
#include <filesystem>
#include <string_view>
#include <memory>
#include <mutex>
#include <stop_token>
#include "core/llm/ResponseFormat.hpp"
#include "core/llm/routing/PolicyConfig.hpp"
#include "core/permissions/ManagedPermissionPolicy.hpp"
#include "core/tools/ToolLoading.hpp"
#include "ModelChain.hpp"
#include "SubagentOverlay.hpp"

namespace core::config {

class ConfigSource;
struct ConfigDocument;

enum class SettingsScope {
    User,
    Workspace,
};

enum class ManagedSettingKey {
    DefaultMode,
    DefaultApprovalMode,
    DefaultRouterPolicy,
    PromptEditor,
    DiffComparer,
    UiBanner,
    UiFooter,
    UiModelInfo,
    UiContextUsage,
    UiTimestamps,
    UiSpinner,
    UiReasoning,
    UiEffort,
    UiTheme,
    UiInputHeight,
    ReasoningEffort,
    AutoCompactThreshold,
    ContextCompression,
    AdvisorModel,
    FastMode,
    SteeringMode,
    PromptCacheGuardTokens,
    PromptCacheNoticeSeconds,
    PromptCacheKeepWarm,
    SessionRetentionDays,
    RevertHistoryDays,
    BuiltinTools,
    WorkParallelForks,
    WorkListMode,
    WorkPick,
    WorkEndTime,
    ForkTabAutoClose,
};

/// The managed `prompt_cache_notice_seconds` value that selects the lead
/// scaled with the cache lifetime, overriding a number in a lower layer.
inline constexpr std::string_view kPromptCacheNoticeAutomatic = "auto";

/// Settings about Filo's own storage rather than a project. They are read
/// from the user's settings.json only: a workspace file, which a cloned
/// repository may supply, must not decide what gets deleted. They are not
/// part of AppConfig; read them from the user settings overlay.
[[nodiscard]] constexpr bool is_user_only_setting(ManagedSettingKey key) noexcept {
    return key == ManagedSettingKey::SessionRetentionDays
        || key == ManagedSettingKey::RevertHistoryDays;
}

struct ManagedSettings {
    std::optional<std::string> default_mode;
    std::optional<std::string> default_approval_mode;
    std::optional<std::string> default_router_policy;
    std::optional<std::string> prompt_editor;
    std::optional<std::string> diff_comparer;
    std::optional<std::string> ui_banner;
    std::optional<std::string> ui_footer;
    std::optional<std::string> ui_model_info;
    std::optional<std::string> ui_context_usage;
    std::optional<std::string> ui_timestamps;
    std::optional<std::string> ui_spinner;
    std::optional<std::string> ui_reasoning;
    std::optional<std::string> ui_effort;
    std::optional<std::string> ui_theme;
    std::optional<std::string> ui_input_height;
    /// The effort every provider starts from; see AppConfig::reasoning_effort.
    std::optional<std::string> reasoning_effort;
    std::optional<std::string> auto_compact_threshold;
    std::optional<std::string> context_compression;
    /// The advisor the session asks for ("model" or "provider/model"),
    /// empty for none.
    std::optional<std::string> advisor_model;
    /// `/fast`: "on" or "off"; see AppConfig::fast_mode.
    std::optional<std::string> fast_mode;
    std::optional<std::string> steering_mode;
    std::optional<std::string> prompt_cache_guard_tokens;
    std::optional<std::string> prompt_cache_notice_seconds;
    std::optional<std::string> prompt_cache_keep_warm;
    std::optional<std::string> session_retention_days;
    std::optional<std::string> revert_history_days;
    /// The built-in tools offered; see AppConfig::builtin_tools.
    std::optional<std::string> builtin_tools;
    /// Work mode (/note work); see AppConfig::work_parallel_forks.
    std::optional<std::string> work_parallel_forks;
    std::optional<std::string> work_list_mode;
    std::optional<std::string> work_pick;
    std::optional<std::string> work_end_time;
    /// See AppConfig::fork_tab_auto_close.
    std::optional<std::string> fork_tab_auto_close;
    /// One provider's own effort, by provider name. Stored the way
    /// config.json spells it: `"providers": {"<name>": {"reasoning_effort": …}}`.
    std::map<std::string, std::string, std::less<>> provider_efforts;
    /// How one MCP server's tools reach the model, by server name:
    /// kMcpToolsLoaded or kMcpToolsOnDemand. Stored as
    /// `"mcp_tool_loading": {"<name>": "on_demand"}`; overrides the server's
    /// own `deferred`.
    std::map<std::string, std::string, std::less<>> mcp_tool_loading;
    /// The tools switched off per MCP server, by server name, as a
    /// comma-separated list. Stored as `"mcp_tool_disabled": {"<name>": "a,b"}`.
    /// A server's workspace list replaces its user list.
    std::map<std::string, std::string, std::less<>> mcp_tool_disabled;

    [[nodiscard]] bool empty() const;
};

/// A provider `reasoning_effort` that hands the choice back to the level set
/// for all providers, over a level a lower configuration layer gave it.
inline constexpr std::string_view kInheritedEffort = "inherit";

/// The `ui_effort` values: name the effort in the footer's model badge on
/// every turn, or only once /effort changed it for the session.
inline constexpr std::string_view kUiEffortAlways = "always";
inline constexpr std::string_view kUiEffortChanged = "changed";

/// The `mcp_tool_loading` values (core::tools::ToolLoading): every tool of the
/// server is offered with its schema, listed by `select_tools` and offered
/// once the model loads it, or withheld only while the tools would take more
/// than their share of the context window.
inline constexpr std::string_view kMcpToolsLoaded =
    core::tools::tool_loading_name(core::tools::ToolLoading::loaded);
inline constexpr std::string_view kMcpToolsOnDemand =
    core::tools::tool_loading_name(core::tools::ToolLoading::on_demand);
inline constexpr std::string_view kMcpToolsAutomatic =
    core::tools::tool_loading_name(core::tools::ToolLoading::automatic);
[[nodiscard]] constexpr bool is_mcp_tool_loading(std::string_view value) noexcept {
    return core::tools::parse_tool_loading(value).has_value();
}

/// Account-delivered configuration, kept separate from persisted user files.
/// Provider-neutral: each provider that has such a control plane supplies an
/// IRemoteConfigSource through the composition root, and ConfigManager itself
/// never opens a socket. Remote rules can only restrict: they may not widen
/// local permissions.
struct RemoteRouteLimit {
    bool allowed = true;
    std::string reason;
};

struct RemoteConfiguration {
    ManagedSettings managed;
    std::optional<std::string> provider_model;
    bool disable_hooks = false;
    bool force_read_only = false;
    /// Managed tool-call rules, in the delivering provider's own dialect.
    std::shared_ptr<const core::permissions::IManagedPermissionPolicy> permission_policy;
    std::map<std::string, RemoteRouteLimit> route_limits;
    std::vector<std::string> compliance_taints;
    std::vector<std::string> diagnostics;
};

struct AppConfig;

/**
 * @brief Where one provider's account-managed configuration comes from.
 *
 * Implemented per provider (Claude's remote settings and policy limits today)
 * and registered at the composition root. ConfigManager asks the first source
 * that applies to the active configuration; a provider without a control plane
 * simply has no source. The cached configuration is in force from the start and
 * a fetch replaces it in the background; when that fetch throws, the cached one
 * stays, and with no cache the session runs unmanaged.
 */
class IRemoteConfigSource {
public:
    virtual ~IRemoteConfigSource() = default;

    /// Whether the active default provider is one this source manages.
    [[nodiscard]] virtual bool applies_to(const AppConfig& config) const = 0;

    /// The configuration last fetched for the account, or an empty one. Runs
    /// while Filo starts, so it must not touch the network.
    [[nodiscard]] virtual RemoteConfiguration cached(
        const AppConfig& config, const std::filesystem::path& config_directory) const = 0;

    /// Fetches the account's configuration. Runs on a background thread, may
    /// block on the network, and should give up once @p stop is requested.
    [[nodiscard]] virtual RemoteConfiguration fetch(
        const AppConfig& config, const std::filesystem::path& config_directory,
        std::stop_token stop) = 0;
};

/// What decides the effort a provider applies when the session names none.
enum class EffortOrigin {
    Model,         ///< Nothing is configured: the model's own default.
    Provider,      ///< The provider's own `reasoning_effort`.
    AllProviders,  ///< The top-level `reasoning_effort`.
};

// ---------------------------------------------------------------------------
// ApiType — wire protocol used by an HTTP provider.
//
// Unlike a provider name ("openai", "grok", "my-endpoint"), ApiType describes
// only the HTTP wire format.  Built-in providers have their ApiType inferred
// from their name by ProviderFactory; user-defined providers must specify it
// explicitly via the `"api_type"` field in settings.json:
//
//   "providers": {
//     "my-groq": {
//       "api_type": "openai",
//       "base_url": "https://api.groq.com/openai/v1",
//       "api_key":  "gsk_…",
//       "model":    "llama-3.3-70b-versatile"
//     }
//   }
//
// Built-in names ("openai", "grok", "claude", "gemini", "mistral", "kimi",
// "ollama") do not need an explicit api_type — ProviderFactory fills it in.
// ---------------------------------------------------------------------------
enum class ApiType {
    Unknown,       ///< Not specified; inferred from provider name by factory
    OpenAI,        ///< OpenAI Chat Completions SSE (also Grok, Mistral, etc.)
    Kimi,          ///< Kimi Code OpenAI-compatible with X-Msh-* headers
    Anthropic,     ///< Anthropic Messages named-SSE
    Gemini,        ///< Google Gemini SSE (`?alt=sse`)
    Ollama,        ///< Ollama NDJSON streaming (`/api/chat`)
    LlamaCppLocal, ///< llama.cpp in-process (not HTTP)
    DashScope,     ///< Alibaba Cloud DashScope / Qwen (OpenAI-compatible + X-DashScope-* headers)
};

[[nodiscard]] std::string_view to_string(ApiType type) noexcept;
[[nodiscard]] ApiType api_type_from_string(std::string_view s) noexcept;

// ---------------------------------------------------------------------------
// McpServerConfig — configuration for one external MCP tool server.
// ---------------------------------------------------------------------------
struct McpServerConfig {
    std::string name;
    std::string transport;   // "stdio" or "http"
    // stdio transport
    std::string command;
    std::vector<std::string> args;
    std::vector<std::string> env;  // additional env vars in KEY=VALUE form
    // http transport
    std::string url;         // e.g. "https://mcp.linear.app/mcp"
    // Extra HTTP headers for Streamable HTTP servers (Authorization, etc.).
    // Values may contain ${ENV_VAR} / $ENV_VAR placeholders expanded at connect time.
    std::vector<std::pair<std::string, std::string>> headers;
    // HTTP auth mode:
    //   ""       — auto (OAuth for https without Authorization header)
    //   "oauth"  — always use interactive MCP OAuth session store
    //   "none"   — never attach OAuth tokens (headers only)
    std::string auth;
    // Per-request timeout for MCP JSON-RPC calls (HTTP cpr timeout / stdio wait).
    // 0 = transport default (HTTP 120s, stdio 60s).
    int request_timeout_ms = 0;
    // Optional OAuth login hints (used by /mcp login and discovery defaults).
    std::vector<std::string> oauth_scopes;
    std::string oauth_client_id;     // skip DCR when pre-registered
    std::string oauth_client_secret; // confidential clients only (0600 store)
    // How the server's tools reach the model (core/tools/ToolLoading.hpp).
    // The configuration file's `"deferred": true` is on_demand; without it the
    // tools load automatically. settings.json `mcp_tool_loading` can also
    // choose loaded.
    core::tools::ToolLoading loading = core::tools::ToolLoading::automatic;
    /// The server's tools the user switched off (/settings → Tools). Applied
    /// from settings.json `mcp_tool_disabled`; not part of the persisted
    /// server configuration.
    std::vector<std::string> disabled_tools;
    /// Runtime context; not part of the persisted server configuration.
    std::shared_ptr<const ConfigSource> config_source = {};
};

// ---------------------------------------------------------------------------
// Engine-specific configuration blocks for local inference engines.
// ---------------------------------------------------------------------------

/// llama.cpp (GGUF / CPU-GPU via ggml) — engine-specific inference settings.
struct LlamaCppConfig {
    std::optional<int>  context_size = {};   ///< llama_context_params.n_ctx
    std::optional<int>  batch_size   = {};   ///< llama_context_params.n_batch
    std::optional<int>  threads      = {};   ///< llama_context_params.n_threads
    std::optional<int>  threads_batch = {};  ///< llama_context_params.n_threads_batch
    std::optional<int>  gpu_layers   = {};   ///< llama_model_params.n_gpu_layers
    std::optional<bool> use_mmap     = {};   ///< llama_model_params.load_mode mmap bit
    std::optional<bool> use_mlock    = {};   ///< llama_model_params.load_mode mlock bit
};

// ---------------------------------------------------------------------------
// LocalModelConfig — settings common to ALL local inference engines.
// ---------------------------------------------------------------------------
struct LocalModelConfig {
    std::string model_path    = {};  ///< Model file or directory on disk
    std::string chat_template = {};  ///< Jinja2 chat-template override (empty = auto-detect)

    std::optional<float> temperature = {};
    std::optional<float> top_p       = {};
    std::optional<int>   top_k       = {};
    std::optional<int>   seed        = {};

    std::optional<LlamaCppConfig> llamacpp = {};
};

// ---------------------------------------------------------------------------
// ProviderConfig — complete configuration for one named provider entry.
//
// For built-in providers ("openai", "grok", "claude", …) the api_type and
// base_url are optional — ProviderFactory fills in sensible defaults.
// For user-defined providers both fields are required.
//
// Protocol extensions are expressed as flat fields to keep JSON simple:
//   "reasoning_effort": "low"   → injected for OpenAI-compatible reasoning models
//   "thinking_budget": 8000     → enables extended thinking (Anthropic)
//   "stream_usage": true        → appends stream_options to OpenAI requests
//   "wire_api": "responses"     → OpenAI wire API ("chat_completions" or "responses")
//   "service_tier": "priority"  → Responses API service tier override
//   "prompt_cache_ttl": "1h"    → one-hour prompt cache (Anthropic; "5m" default)
//   "message_threads": "off"    → never use Anthropic message threads ("auto" default)
//   "use_credits": true        → spend the account's paid credits once the plan
//                                 quota is spent, where requests opt in (Antigravity)
// ---------------------------------------------------------------------------
struct ProviderConfig {
    ApiType     api_type    = ApiType::Unknown;  ///< Inferred from name when Unknown
    std::string api_key{};
    std::string model;
    std::string base_url{};         ///< Empty = use built-in default for this name
    std::string auth_type{};        ///< "" / "oauth_google" / "oauth_claude" / etc.

    // Protocol extensions (flat; applied per api_type by ProviderFactory)
    /// Effort applied when the session names none: auto/off/low/…/ultra, or
    /// kInheritedEffort. Once ConfigManager has loaded, a provider that sets
    /// none carries the level set for all providers here, and
    /// reasoning_effort_origin says which of the two it is.
    std::string reasoning_effort{};
    EffortOrigin reasoning_effort_origin = EffortOrigin::Model;
    std::string wire_api{};         ///< "chat_completions" / "responses" for OpenAI APIs
    std::string service_tier{};     ///< Responses API service_tier (e.g. "priority", "flex")
    std::string prompt_cache_ttl{}; ///< "" / "5m" or "1h"; honoured where the wire can request it
    std::string message_threads{};  ///< "" / "auto" or "off"; Anthropic message threads (not ZDR eligible)
    int         context_window    = 0;     ///< Explicit endpoint working limit; 0 uses vendor default
    int         thinking_budget   = 0;     ///< >0 enables extended thinking (Anthropic)
    bool        stream_usage      = false; ///< Append stream_options (OpenAI)
    /// Let requests draw on the account's supplemental credits once the plan
    /// quota is spent; only a wire with a per-request opt-in needs it. Unset
    /// means off; an explicit false in an overlay turns a base's true off.
    std::optional<bool> use_credits{};

    /// Populated only when api_type is LlamaCppLocal.
    std::optional<LocalModelConfig> local;
    /// Runtime context; not part of the persisted provider configuration.
    std::shared_ptr<const ConfigSource> config_source = {};
};

struct SubagentConfig {
    std::string description = {};
    std::string prompt = {};
    std::string provider;
    std::string model = {};
    /// `reasoning_effort`, canonical as parse_effort_selection returns it:
    /// "" for auto (the model's default), "none" for off, else the level.
    /// Unset keeps what the subagent runs at without it (a task worker the
    /// parent turn's effort, a review medium).
    std::optional<std::string> reasoning_effort = {};
    /// `alternatives`: the models to run on, in order, when this one cannot
    /// (see ModelChain.hpp). Unset inherits a lower layer's; [] clears it.
    std::optional<std::vector<ModelChoice>> alternatives = {};
    /// `avoid_conversation`: "model" or "provider" moves the conversation's
    /// own model, or its provider, after every other choice.
    std::optional<AvoidConversation> avoid_conversation = {};
    std::optional<core::llm::ResponseFormat> response_format = {};

    std::optional<std::vector<std::string>> allowed_tools = {};
    std::optional<bool> use_allow_list = {};
    std::optional<bool> allow_task_tool = {};
    std::optional<bool> enabled = {};
    std::optional<int>  max_steps = {};
    /// Run the worker without the parent's project instructions (AGENTS.md
    /// and friends), skill catalog and memories; see SubagentOrchestrator.
    std::optional<bool> isolated = {};
    /// Only tools whose annotations declare them read-only.
    std::optional<bool> read_only = {};
    /// `fork_turns` (parse_fork_turns): whether a new worker inherits the
    /// delegating conversation when the task call does not say.
    std::optional<bool> inherit_conversation = {};
};

/// A `fork_turns` value, from configuration or a task call: "all" inherits
/// the delegating conversation, "none" starts without it. Case and
/// surrounding white space are ignored; any other value is unset.
[[nodiscard]] std::optional<bool> parse_fork_turns(std::string_view value);

struct ToolPolicyConfig {
    std::optional<std::vector<std::string>> allowed_paths;
    std::optional<std::vector<std::string>> denied_paths;
    std::optional<std::vector<std::string>> allowed_commands;
    std::optional<std::vector<std::string>> trusted_urls;
};

struct HookCommandConfig {
    std::string name;
    std::string command;
    // Optional regular expression evaluated against the event payload. This
    // keeps hooks narrowly scoped without coupling configuration to tool names.
    std::string matcher;
    std::string working_dir;
    std::vector<std::string> env;
    int timeout_seconds = 15;
    bool enabled = true;
    // A failing hook is normally advisory. Policy and quality hooks can opt
    // into fail-closed semantics so an execution error cannot silently bypass
    // the gate.
    bool fail_closed = false;
    // Stop hooks marked as quality gates provide authoritative project-owned
    // verification evidence when they complete successfully.
    bool quality_gate = false;
};

struct HookConfig {
    std::vector<HookCommandConfig> user_prompt_submit;
    std::vector<HookCommandConfig> pre_tool_use;
    std::vector<HookCommandConfig> post_tool_use;
    std::vector<HookCommandConfig> post_tool_batch;
    std::vector<HookCommandConfig> stop;

    [[nodiscard]] bool empty() const {
        return user_prompt_submit.empty()
            && pre_tool_use.empty()
            && post_tool_use.empty()
            && post_tool_batch.empty()
            && stop.empty();
    }
};

struct AppConfig {
    std::string default_provider;
    std::string default_model_selection;
    std::string default_mode;
    std::string default_approval_mode;
    std::string prompt_editor;
    std::string diff_comparer;
    std::string ui_banner;
    std::string ui_footer;
    std::string ui_model_info;
    std::string ui_context_usage;
    std::string ui_timestamps;
    std::string ui_spinner;
    std::string ui_reasoning;
    // kUiEffortAlways | kUiEffortChanged.
    std::string ui_effort;
    // The effort every provider starts from when the session names none and
    // the provider sets no `reasoning_effort` of its own: auto (the model's
    // default), off, low, medium, high, xhigh, max or ultra.
    std::string reasoning_effort;
    // auto | dark | light — see tui::theme_preference_options().
    std::string ui_theme;
    // Share of the terminal's rows the prompt box may grow to while a
    // multi-line prompt is typed, kMinInputHeightPercent-kMaxInputHeightPercent;
    // 0 in an overlay means "not set here".
    int         ui_input_height_percent = 0;
    int         auto_compact_threshold = 0;
    bool        auto_compact_threshold_explicit = false;
    // 1-100 when auto-compaction is a share of the model's context window
    // (auto_compact_threshold then only applies when the window is unknown).
    int         auto_compact_percent = 0;
    int         tool_output_token_limit = 0;
    // Learn from rejected/failed tool calls so a repeated argument mistake is
    // answered with a concrete correction instead of the same opaque error.
    bool        tool_recovery = true;
    // Distinguishes "absent" from "explicitly set" so a profile overlay can
    // re-enable the feature after the base configuration disabled it.
    bool        tool_recovery_explicit = false;
    // Send tool schemas under the provider's strict (constrained-decoding)
    // contract where the model documents support, so a mis-shaped argument is
    // unrepresentable rather than repaired after the fact. Opt-in: a provider
    // that does not recognise the strict contract rejects the whole request,
    // and no vendor advertises support over the wire.
    bool        strict_tool_schemas = false;
    bool        strict_tool_schemas_explicit = false;
    std::string context_compression;
    // The built-in tools the conversation offers: a preset ("minimal",
    // "basic", "advanced", "full"), "none", or a comma-separated list of
    // tool names; empty offers them all. See core/tools/ToolSelection.hpp.
    std::string builtin_tools;
    // Work mode (/note work, core::work::work_settings_from); empty keeps
    // the default:
    //   work_parallel_forks — forks working at once, "1".."4"
    //   work_list_mode      — a list note: "in_order", "parallel" or "whole"
    //   work_pick           — with an end time, pick unqueued notes: "on" or "off"
    //   work_end_time       — when `/note work until` stops, "07:30"
    std::string work_parallel_forks;
    std::string work_list_mode;
    std::string work_pick;
    std::string work_end_time;
    // How long the tab of a fork the model started stays open once the fork
    // delivered and nobody touched it: whole seconds, "off" (or "0") for
    // never, empty for the default (tui::fork_tab_close_delay).
    std::string fork_tab_auto_close;
    // The advisor the session asks for ("model" or "provider/model"),
    // empty for none.
    std::string advisor_model;
    // Fast mode (`/fast`): "on" asks every provider that has one for its
    // fast speed (Anthropic `speed`, OpenAI/Codex/xAI priority tier), "off"
    // for standard speed, empty to follow each provider's default.
    std::string fast_mode;
    // Cold prompt-cache protection; unset keeps the built-in defaults of
    // core::agent::PromptCacheGuardSettings. Zero turns each part off.
    //   prompt_cache_guard_tokens   — context size from which an expired
    //                                 cache asks before a prompt is sent
    //   prompt_cache_notice_seconds — lead before expiry for the notice;
    //                                 unset scales it with the cache lifetime
    //   prompt_cache_keep_warm      — "ask" (empty) or "auto" at that notice
    std::optional<std::int64_t> prompt_cache_guard_tokens;
    std::optional<std::int64_t> prompt_cache_notice_seconds;
    std::string prompt_cache_keep_warm;
    // Canonical steering token ("default", "fallback", "none"); empty means
    // "not persisted", in which case --steering and then the built-in default
    // decide. Precedence lives in main.cpp: an explicit flag wins over this.
    std::string steering_mode;
    std::unordered_map<std::string, ProviderConfig> providers;
    std::unordered_map<std::string, SubagentConfig> subagents;
    std::unordered_map<std::string, ToolPolicyConfig> tool_policies;
    HookConfig hooks;
    std::vector<McpServerConfig> mcp_servers;
    core::llm::routing::RouterConfig router;
    bool has_router_section = false;
};

struct ProfileConfig {
    std::string description;
    std::vector<std::string> extends_from;
    AppConfig overlay;
};

/// Atomically replace the user-level model-selection overlay without requiring
/// a process-wide ConfigManager instance. Authentication flows use this when a
/// newly saved credential is explicitly made the active provider.
[[nodiscard]] bool persist_model_defaults_overlay(
    const std::filesystem::path& config_dir,
    std::string_view default_provider,
    std::string_view default_model_selection,
    std::string_view specific_model = {},
    std::string* error = nullptr);

/// Canonical form of an `auto_compact_threshold` value: "auto" (75% of the
/// model's window), "0" (disabled), a token count, or "<1-100>%" of the
/// window. Accepts "default", "off", "disabled", a k/m suffix ("400k") and
/// stray spaces; nullopt when @p token is none of these.
[[nodiscard]] std::optional<std::string> normalize_auto_compact_setting(std::string_view token);

/// The canonical auto-compaction token @p config currently holds.
[[nodiscard]] std::string auto_compact_setting_token(const AppConfig& config);

/// Bounds and default of `ui_input_height`. Below the minimum a multi-line
/// prompt barely grows; above the maximum the transcript would be squeezed
/// out while typing.
inline constexpr int kMinInputHeightPercent = 10;
inline constexpr int kMaxInputHeightPercent = 90;
inline constexpr int kDefaultInputHeightPercent = 50;

/// Canonical form ("<10-90>%") of a `ui_input_height` value. Accepts the
/// number with or without '%', stray spaces, and "default"; nullopt
/// for anything else, out-of-range shares included.
[[nodiscard]] std::optional<std::string> normalize_input_height_setting(std::string_view token);

/// The canonical `ui_input_height` token for @p config ("50%").
[[nodiscard]] std::string input_height_setting_token(const AppConfig& config);

/// The config.json Filo writes on first start. Anything that creates
/// config.json itself must start from this, or the file would shadow the
/// shipped defaults forever.
[[nodiscard]] std::string default_user_config_json();

class ConfigManager {
public:
    static ConfigManager& get_instance() {
        static ConfigManager instance;
        return instance;
    }

    void load(std::optional<std::filesystem::path> working_dir = std::nullopt);
    void set_config_override(std::optional<std::filesystem::path> input);
    [[nodiscard]] std::shared_ptr<const ConfigSource> get_config_source() const { return config_source_; }

    const AppConfig& get_config() const { return config_; }

    /// Registers the providers' account-configuration sources. The applicable
    /// source runs on the first load() and again only when the default
    /// provider changes, never on a reload that keeps it, so settings writes
    /// do not touch the network.
    void set_remote_config_sources(std::vector<std::shared_ptr<IRemoteConfigSource>> sources);
    /// Abandons a background fetch still running; its result is discarded.
    void cancel_remote_refresh();
    /// A snapshot that stays valid however the configuration reloads; readers
    /// on other threads must hold it rather than a reference into the manager.
    [[nodiscard]] std::shared_ptr<const RemoteConfiguration> get_remote_config() const;
    [[nodiscard]] bool remote_route_allowed(std::string_view route) const;

    bool persist_model_defaults(std::string_view default_provider,
                                std::string_view default_model_selection,
                                std::string_view specific_model = {},
                                std::string* error = nullptr);

    bool persist_active_profile(std::optional<std::string> profile_name,
                                std::optional<std::filesystem::path> working_dir = std::nullopt,
                                std::string* error = nullptr);

    bool persist_login_profile(std::string_view login_provider,
                               std::string* error = nullptr);

    bool persist_local_provider(std::string_view model_path,
                                std::string_view model_label,
                                std::string* error = nullptr);

    bool persist_managed_setting(SettingsScope scope,
                                 ManagedSettingKey key,
                                 std::optional<std::string> value,
                                 std::optional<std::filesystem::path> working_dir = std::nullopt,
                                 std::string* error = nullptr);

    /// Saves (or, with nullopt, clears) how one MCP server's tools reach the
    /// model (kMcpToolsLoaded / kMcpToolsOnDemand) in the scope's
    /// settings.json, then reloads the configuration.
    bool persist_mcp_tool_loading(SettingsScope scope,
                                  std::string_view server,
                                  std::optional<std::string> value,
                                  std::optional<std::filesystem::path> working_dir = std::nullopt,
                                  std::string* error = nullptr);

    /// Saves (or, with nullopt, clears) the comma-separated list of switched
    /// off tools of one MCP server in the scope's settings.json, then reloads.
    bool persist_mcp_tool_disabled(SettingsScope scope,
                                   std::string_view server,
                                   std::optional<std::string> value,
                                   std::optional<std::filesystem::path> working_dir = std::nullopt,
                                   std::string* error = nullptr);

    /// Saves (or, with nullopt, clears) one provider's own `reasoning_effort`
    /// in the scope's settings.json, then reloads the configuration.
    bool persist_provider_effort(SettingsScope scope,
                                 std::string_view provider,
                                 std::optional<std::string> value,
                                 std::optional<std::filesystem::path> working_dir = std::nullopt,
                                 std::string* error = nullptr);

    bool persist_mcp_server(const McpServerConfig& server,
                            SettingsScope scope = SettingsScope::Workspace,
                            std::optional<std::filesystem::path> working_dir = std::nullopt,
                            std::string* error = nullptr);

    bool remove_mcp_server(std::string_view server_name,
                           SettingsScope scope = SettingsScope::Workspace,
                           std::optional<std::filesystem::path> working_dir = std::nullopt,
                           std::string* error = nullptr);

    std::string get_config_dir() const;
    /// Provider selected by the authentication overlay, before model defaults
    /// choose a session provider. Endpoint-sensitive model pickers use this to
    /// retain the route associated with the saved credential.
    [[nodiscard]] std::string get_auth_default_provider() const;
    std::filesystem::path get_profile_defaults_path() const;
    std::filesystem::path get_mcp_overlay_path(
        SettingsScope scope,
        std::optional<std::filesystem::path> working_dir = std::nullopt) const;

    std::filesystem::path get_settings_path(
        SettingsScope scope,
        std::optional<std::filesystem::path> working_dir = std::nullopt) const;

    /// The scope's subagents.json (see SubagentOverlay.hpp).
    std::filesystem::path get_subagent_overlay_path(
        SettingsScope scope,
        std::optional<std::filesystem::path> working_dir = std::nullopt) const;

    /// Saves (or, with nullopt, clears) one subagent's provider, model and
    /// effort in the scope's subagents.json, then reloads the configuration.
    bool persist_subagent_model(SettingsScope scope,
                                std::string_view subagent,
                                const std::optional<SubagentModelChoice>& choice,
                                std::optional<std::filesystem::path> working_dir = std::nullopt,
                                std::string* error = nullptr);

    const ManagedSettings& get_settings_overlay(SettingsScope scope) const {
        return scope == SettingsScope::User ? user_settings_ : workspace_settings_;
    }

    const std::unordered_map<std::string, ProfileConfig>& get_profiles() const {
        return profiles_;
    }

    const std::string& get_active_profile() const {
        return active_profile_;
    }

private:
    ConfigManager() = default;
    void apply_config_override(const ConfigDocument& document,
                               const std::vector<std::string>& applied_profiles);
    void apply_remote_config();
    /// Rewrites the scope's settings.json with `change` applied to what it
    /// holds, then reloads the configuration.
    bool update_settings_file(SettingsScope scope,
                              std::optional<std::filesystem::path> working_dir,
                              std::string* error,
                              const std::function<void(ManagedSettings&)>& change);
    AppConfig config_;
    ManagedSettings user_settings_;
    ManagedSettings workspace_settings_;
    std::unordered_map<std::string, ProfileConfig> profiles_;
    std::string active_profile_;
    std::filesystem::path last_working_dir_;
    std::shared_ptr<const ConfigSource> config_source_;
    /// Publishes @p config unless @p stop was requested.
    void publish_remote_config(RemoteConfiguration config, const std::stop_token& stop = {});
    /// Publishes the cached remote configuration and fetches the current one on
    /// a background thread. That thread only replaces the snapshot, never
    /// config_, which has no lock: what is merged there follows on the next load.
    void start_remote_refresh(const std::filesystem::path& config_dir);
    std::stop_source remote_refresh_;  ///< Guarded by remote_mutex_.
    std::vector<std::shared_ptr<IRemoteConfigSource>> remote_sources_;
    mutable std::mutex remote_mutex_;
    std::shared_ptr<const RemoteConfiguration> remote_config_ =
        std::make_shared<const RemoteConfiguration>();
    bool remote_fetched_ = false;
    std::string remote_fetched_for_;
};

} // namespace core::config
