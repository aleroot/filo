#pragma once

#include "../config/ConfigManager.hpp"
#include "../context/SessionContext.hpp"
#include "../llm/LLMProvider.hpp"
#include "../memory/MemoryStore.hpp"

#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace core::tools {
class ToolManager;
}

namespace core::memory {
class MemorySystem;
}

namespace core::agent {

/**
 * Background maintenance of semantic memories: a model rechecks a batch of the
 * project's memories against its code, its git history and past conversations,
 * and the store keeps, rewrites, merges or archives each one accordingly.
 *
 * Why maintenance and not more note taking: memories are written during a turn
 * and then never looked at again, so they go stale while still being injected
 * as facts. Measured on the real store before this existed: 120 active entries
 * still claimed work was "uncommitted" (every one checked named code that had
 * since been committed), 36 named files that no longer existed, and 20
 * corrections had been saved beside the entry they corrected instead of
 * replacing it. Reflection that writes new notes ("dreaming") measured no gain
 * for the strongest models over searchable history; keeping the existing store
 * true is the part that cannot be recovered by search.
 *
 * The model only proposes: it gets read-only tools and answers with one verdict
 * per memory, keep, edit (exact replacements) or obsolete. Filo applies edits
 * that pass its checks and reports obsolete memories to the user instead of
 * removing them, so a memory the model was not shown is never touched, a fact
 * revised meanwhile is never overwritten (expected-content checks), the
 * original of an edit stays archived, and manual or imported memories are left
 * alone.
 */

/// The subagents.json name that picks the maintenance model, set in
/// /settings → Agents like the other workers. Not spawnable with `task`.
inline constexpr std::string_view kMemoryMaintainerProfile = "memory";

/// Memories rechecked per run.
inline constexpr std::size_t kMaintenanceBatchSize = 12;

/// A project is maintained at most this often unless asked explicitly.
inline constexpr std::chrono::hours kMaintenanceInterval{20};

struct MaintenanceVerdict {
    enum class Action { Keep, Edit, Obsolete };
    struct Replacement {
        std::string find;
        std::string replace;
    };
    std::string id;
    Action action = Action::Keep;
    /// Exact replacements in the memory's text (edit). A rewrite is never
    /// accepted: measured on the first audited runs, models asked to rewrite
    /// a stale memory also "condensed" it, dropping measurements and details
    /// that still held. Replacements leave everything they do not name intact.
    std::vector<Replacement> edits;
    /// A memory that states all of this one (obsolete).
    std::string duplicate_of;
    std::string reason;
};

struct MaintenanceOutcome {
    bool ran = false;
    /// Why nothing ran (disabled, checked recently, nothing to check, error).
    std::string skipped;
    std::size_t kept = 0;
    std::size_t edited = 0;
    /// Memories the model judged obsolete as a whole. They are reported to the
    /// user, not archived: audited against the projects, such judgements were
    /// wrong more often than right (24 correct, 39 harmful of 65), because a
    /// finished task's memory usually still records an API or a measurement.
    std::vector<std::string> obsolete;
    /// Verdicts that could not be applied (content changed meanwhile, unknown
    /// id, over the size limit) or memories the model gave no verdict for;
    /// they stay unchecked and come up again.
    std::size_t unresolved = 0;
    std::string model;
    /// Evidence gathered: tool calls the model made.
    std::size_t tool_calls = 0;
    /// What the model proposed, for logs and audits.
    std::vector<MaintenanceVerdict> verdicts;

    [[nodiscard]] std::string summary() const;
};

/// The batch to recheck: automatic memories never checked first, then the
/// longest unchecked; empty when @p force is false and the project was
/// checked within kMaintenanceInterval.
[[nodiscard]] std::vector<core::memory::MemoryEntry> select_maintenance_batch(
    std::span<const core::memory::MemoryEntry> visible_active,
    std::chrono::system_clock::time_point now,
    std::size_t batch_size,
    bool force);

/// The task given to the maintenance model: the batch, each with what Filo
/// checked about the files it names and the memories most similar to it
/// (candidates for duplicate_of), and the verdict format.
[[nodiscard]] std::string build_maintenance_prompt(
    std::span<const core::memory::MemoryEntry> batch,
    std::span<const core::memory::MemoryEntry> visible_active,
    std::string_view project_root);

/// The verdicts in the model's final answer (a JSON array, fenced or not).
[[nodiscard]] std::vector<MaintenanceVerdict> parse_maintenance_verdicts(std::string_view text);

/// Whether a commit id an edit introduces exists; edits naming a commit that
/// does not exist are refused (a model invents plausible hashes).
using CommitExists = std::function<bool(std::string_view)>;

/// Applies @p verdicts to @p store for the memories in @p batch only.
[[nodiscard]] MaintenanceOutcome apply_maintenance_verdicts(
    const core::memory::MemoryStore& store,
    std::span<const core::memory::MemoryEntry> batch,
    std::span<const core::memory::MemoryEntry> visible_active,
    std::span<const MaintenanceVerdict> verdicts,
    const CommitExists& commit_exists = {});

/// Which provider/model runs maintenance: subagents.memory when set (a model
/// with no provider means the conversation's provider), otherwise the
/// conversation's own.
struct MaintainerSelection {
    std::string provider;
    std::string model;
    /// subagents.memory.reasoning_effort; empty = the provider's configured effort.
    std::string effort = {};
};
/// The models that run maintenance, in order: `subagents.memory`'s chain,
/// which ends with the conversation's own. A provider @p unavailable names
/// is passed over.
[[nodiscard]] core::config::ModelChain memory_maintainer_chain(
    const core::config::AppConfig& config,
    std::string_view conversation_provider,
    std::string_view conversation_model,
    const core::config::CandidateCheck& unavailable = {});
[[nodiscard]] MaintainerSelection maintainer_selection(const core::config::ModelCandidate& candidate);

struct MaintenanceRequest {
    core::tools::ToolManager& tool_manager;
    core::context::SessionContext session_context;
    std::shared_ptr<core::memory::MemorySystem> memory_system;
    std::shared_ptr<core::llm::LLMProvider> conversation_provider;
    std::string conversation_provider_name;
    std::string conversation_model;
    /// Ignore the interval and the maintenance setting (an explicit request).
    bool force = false;
    std::function<bool()> cancellation_requested = {};
};

/// Runs one batch synchronously. Never throws.
[[nodiscard]] MaintenanceOutcome run_memory_maintenance(MaintenanceRequest request);

/// A background maintenance worker's admission ticket: while one is alive, a
/// host's shutdown (stop_memory_maintenance) waits for it, so the worker can
/// still report into the host. None is granted once shutdown began.
class MaintenanceLease {
public:
    [[nodiscard]] static std::optional<MaintenanceLease> acquire();
    MaintenanceLease(MaintenanceLease&& other) noexcept;
    MaintenanceLease& operator=(MaintenanceLease&&) = delete;
    MaintenanceLease(const MaintenanceLease&) = delete;
    MaintenanceLease& operator=(const MaintenanceLease&) = delete;
    ~MaintenanceLease();

private:
    MaintenanceLease() = default;
    bool held_ = true;
};

/// Refuses new maintenance, cancels the run in progress, and waits up to
/// @p timeout for every leased worker (and its report) to end, so a host can
/// shut down without one still reaching into it. False at the timeout.
bool stop_memory_maintenance(std::chrono::milliseconds timeout);

} // namespace core::agent
