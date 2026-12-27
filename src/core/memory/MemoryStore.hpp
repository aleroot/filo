#pragma once

#include "MemoryLocation.hpp"
#include "../persistence/AmendedFile.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::context { struct SessionContext; }

namespace core::memory {

/// Active memories kept per project, scope, and session. A prompt never carries
/// this many (see kDefaultPromptEntries). Past the ceiling the store archives
/// the least-recalled automatic notes. Manual and imported notes stay, and a
/// new fact is never refused because the ceiling was reached.
inline constexpr int kDefaultMaxActiveEntries = 1024;

struct MemorySettings {
    bool enabled = true;
    bool auto_capture = true;
    bool background_review = false;
    bool consolidation = false;
    bool skill_curation = false;
    /// The [Insights] header and lookup: what the user keeps asking for,
    /// derived from their conversations (UserInsights).
    bool insights = false;
    std::vector<std::string> hidden_insights = {};
    /// Background maintenance: a model checks memories against the project's
    /// code and history and corrects the ones no longer true
    /// (core::agent::run_memory_maintenance). Opt-in: audited, its corrections
    /// were right 83% of the time with GPT-6.1 Terra and 62-77% with GPT-6
    /// Luna, and on 32 questions about the corrected facts the agent's answers
    /// did not measurably improve (30 vs 26 of 64 current, sign test p = 0.39).
    bool maintenance = false;
    int min_rate_limit_remaining_percent = 15;
    int max_active_entries = kDefaultMaxActiveEntries;
};

struct MemoryEntry {
    std::string id;
    std::string content;
    std::string scope = "global";
    std::vector<std::string> tags = {};
    std::string source = "manual";
    std::string created_at = {};
    std::string updated_at = {};
    std::string last_used_at = {};
    int use_count = 0;
    bool archived = false;
    std::string project_root = {};
    /// Set only for session-scoped entries: the session the entry belongs to.
    std::string session_id = {};
    /// The conversation that wrote this content (any scope), so a reader can
    /// open the evidence behind it with the `conversation` tool. Empty for
    /// entries written before it was recorded or outside a session.
    std::string origin_session_id = {};
    /// Visible message in that conversation, when cited. Zero means no
    /// citation (message zero itself is a mutable compaction summary).
    std::size_t origin_message = 0;
    /// When background maintenance last confirmed this content still holds.
    std::string checked_at = {};
    // Archived originals retained by an atomic revision or merge.
    std::vector<std::string> supersedes = {};
};

struct MemoryScopeUsage {
    std::string scope;
    std::size_t active_entries = 0;
    std::size_t limit = kDefaultMaxActiveEntries;

    [[nodiscard]] bool near_capacity() const noexcept {
        return active_entries >= limit - limit / 5;
    }
};

struct MemoryState {
    static constexpr int kVersion = 1;

    int version = kVersion;
    MemorySettings settings;
    std::vector<MemoryEntry> entries;
    // Derived before prompt selection; never persisted as store data.
    std::vector<MemoryScopeUsage> scope_usage = {};
    /// Derived for a session-bound store: the projects whose memories it
    /// shows, the one it saves to first (see MemoryStore::for_context).
    std::vector<std::string> project_roots = {};
    /// Derived by load_for_prompt: visible active entries the projection left
    /// out, which the agent can still find with the memory tool.
    std::size_t unselected_entries = 0;
    /// Derived: where the store was read from (see MemoryLocation).
    MemoryLocation location = {};
};

// Only new automatic captures/revisions are bounded. Existing entries and
// explicit manual/imported memories remain readable without truncation.
/// The size automatic memories are asked to stay within.
inline constexpr std::size_t kMaxAutoMemoryBytes = 1200;
/// The size above which one is refused. A model cannot count bytes exactly:
/// of 839 recorded memory writes, 30 were refused at the budget itself, 27 of
/// them within 300 bytes of it, and two sessions gave up and lost the memory.
/// Models are still asked for kMaxAutoMemoryBytes.
inline constexpr std::size_t kAutoMemoryRefusalBytes = kMaxAutoMemoryBytes + 300;

struct MemoryRevisionTarget {
    std::string id;
    std::string expected_content;
};

/// How many memories one prompt carries at most.
inline constexpr std::size_t kDefaultPromptEntries = 24;

/// Total memory content one prompt carries, in characters.
inline constexpr std::size_t kDefaultPromptBlockChars = 24'000;

/// The tools the memory block may tell the model to call: a conversation
/// can withhold them (/settings → Tools).
struct MemoryPromptTools {
    bool memory = true;
    bool conversation = true;
};

/// What one prompt may carry from semantic memory, and what it is ranked
/// against. See MemoryRelevance.hpp for the ordering and budget rules.
struct PromptProjection {
    std::size_t max_entries = kDefaultPromptEntries;
    std::size_t max_block_chars = kDefaultPromptBlockChars;
    std::string relevance_query;
    MemoryPromptTools tools = {};
};

struct MemoryMutationResult {
    bool ok = false;
    std::string message;
    std::optional<MemoryEntry> entry = {};
    std::string code = {};
};

struct MemoryFileResult {
    bool ok = false;
    std::string message;
    std::size_t count = 0;
};

struct MemoryImportResult {
    bool ok = false;
    std::string message;
    std::size_t added = 0;
    /// Entries whose fact already exists (active or archived) in the same
    /// project/scope/session bucket.
    std::size_t duplicates = 0;
    /// Automatic notes archived to keep a bucket within the active-entry limit.
    std::size_t archived = 0;
};

class MemoryStore {
public:
    /// The store this process chose (process_memory_location()).
    MemoryStore();
    explicit MemoryStore(std::filesystem::path path);
    explicit MemoryStore(const MemoryLocation& location);

    [[nodiscard]] static std::filesystem::path default_path();
    [[nodiscard]] static std::string now_iso8601();

    // A session-bound view of the same file; settings remain shared across
    // projects. Every directory of the session's workspace is a project, keyed
    // by its Git checkout: the view shows the memories of all of them, and
    // saves new ones to the primary's unless for_project() names another.
    // Mutations by id act on the memory's own project; bulk ones (clean,
    // clear, the markdown export) only on the project it saves to.
    [[nodiscard]] MemoryStore for_context(const core::context::SessionContext& context,
                                          std::size_t origin_message = 0) const;
    /// The same view saving to the open project that contains @p path
    /// (relative paths resolve against the primary directory). nullopt, with
    /// @p error set, when no project open in the session contains it.
    [[nodiscard]] std::optional<MemoryStore> for_project(std::string_view path,
                                                         std::string* error = nullptr) const;
    /// The project new memories are saved to; empty for an unbound store.
    [[nodiscard]] const std::string& project_root() const noexcept { return project_root_; }

    [[nodiscard]] MemoryState load(std::string* error = nullptr) const;
    /// Selects and orders the active entries one prompt may carry. The returned
    /// state holds only those entries, in render order (best match first).
    [[nodiscard]] MemoryState load_for_prompt(const PromptProjection& projection = {},
                                              std::string* error = nullptr) const;
    /// Records one user-turn recall for ids that were actually included in a
    /// submitted prompt. Inactive or out-of-scope entries are left untouched.
    ///
    /// A recall is recorded as a change to the store, not a rewrite of it (see
    /// core::persistence::AmendedFile): it happens every turn, and the store
    /// can be megabytes.
    [[nodiscard]] bool record_prompt_recall(
        const std::vector<std::string>& entry_ids,
        std::string* error = nullptr) const;
    [[nodiscard]] bool save(const MemoryState& state, std::string* error = nullptr) const;

    [[nodiscard]] MemorySettings settings(std::string* error = nullptr) const;
    [[nodiscard]] bool save_settings(MemorySettings settings, std::string* error = nullptr) const;

    [[nodiscard]] std::vector<MemoryEntry> list(bool include_archived = false,
                                                std::string* error = nullptr) const;

    [[nodiscard]] MemoryMutationResult remember(std::string_view content,
                                                std::string_view scope = {},
                                                std::vector<std::string> tags = {},
                                                std::string_view source = "manual") const;
    /// Replaces one fact, or merges overlapping facts in one scope, retaining
    /// archived originals. Expected contents guard against concurrent edits.
    [[nodiscard]] MemoryMutationResult revise(
        const std::vector<MemoryRevisionTarget>& targets,
        std::string_view content,
        std::string_view source = "agent") const;
    [[nodiscard]] MemoryMutationResult forget(std::string_view selector) const;
    /// Stamps checked_at = now on the active, visible entries among @p ids.
    [[nodiscard]] bool mark_checked(const std::vector<std::string>& ids,
                                    std::string* error = nullptr) const;
    [[nodiscard]] MemoryMutationResult clean() const;
    [[nodiscard]] MemoryMutationResult clear() const;
    [[nodiscard]] MemoryFileResult save_markdown(const std::filesystem::path& output_path) const;
    [[nodiscard]] MemoryFileResult load_markdown(const std::filesystem::path& input_path) const;
    /// Adds entries carried over from another store, keeping their project,
    /// scope, provenance and usage history. Each one receives a fresh local id
    /// (and loses `supersedes`, whose ids only meant something in the source
    /// store). A fact already present in its bucket is counted, not re-added:
    /// an archived local copy stays archived. Archived or empty input entries
    /// are ignored. Buckets that grow past the active-entry limit are trimmed
    /// like after `remember`. With `dry_run`, nothing is written.
    [[nodiscard]] MemoryImportResult import_entries(std::vector<MemoryEntry> entries,
                                                    bool dry_run = false) const;

    /// Empty when the store is off.
    [[nodiscard]] std::filesystem::path path() const noexcept { return path_; }
    /// An off store reads as empty and disabled, never touches the disk, and
    /// refuses every change with memory_off_notice().
    [[nodiscard]] bool is_off() const noexcept { return path_.empty(); }
    [[nodiscard]] const MemoryLocation& location() const noexcept { return location_; }

private:
    /// @p position, when given, receives where the store was read, so a
    /// change can be recorded after it.
    [[nodiscard]] MemoryState load_unlocked(
        std::string* error = nullptr,
        std::optional<core::persistence::AmendedFile::Position>* position = nullptr) const;
    [[nodiscard]] bool save_unlocked(const MemoryState& state,
                                     std::string* error = nullptr) const;

    [[nodiscard]] static std::string normalize_for_match(std::string_view value);
    [[nodiscard]] static std::string next_id(const std::vector<MemoryEntry>& entries);
    [[nodiscard]] bool visible(const MemoryEntry& entry) const;
    /// Visible and in the project this view saves to.
    [[nodiscard]] bool in_target_project(const MemoryEntry& entry) const;
    void populate_scope_usage(MemoryState& state) const;
    /// What an off store reads as.
    [[nodiscard]] MemoryState off_state() const;

    /// One directory of the session's workspace and the project it belongs to.
    struct OpenProject {
        std::filesystem::path directory;
        std::string root;
    };

    std::filesystem::path path_;
    MemoryLocation location_;
    bool context_bound_ = false;
    std::string project_root_;
    /// The primary directory first; several may share one project.
    std::vector<OpenProject> open_projects_;
    std::string session_id_;
    std::size_t origin_message_ = 0;
};

/// The persisted JSON form of one entry, as stored in memory.json.
[[nodiscard]] std::string serialize_memory_entry(const MemoryEntry& entry);
/// Inverse of serialize_memory_entry; nullopt when the id or content is missing.
[[nodiscard]] std::optional<MemoryEntry> parse_memory_entry(std::string_view json);

/// Without the `memory` tool there is no capture section and no pointer to
/// the memories left out; without `conversation`, no pointer to earlier
/// conversations.
[[nodiscard]] std::string build_memory_prompt_block(const MemoryState& state,
                                                    std::size_t max_entries = 24,
                                                    bool allow_auto_capture = true,
                                                    MemoryPromptTools tools = {});

} // namespace core::memory
