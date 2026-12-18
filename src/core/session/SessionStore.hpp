#pragma once

#include "../persistence/BundleFile.hpp"

#include "SessionData.hpp"
#include <chrono>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::session {

/// Brief metadata for listing sessions without loading full message history.
struct SessionInfo {
    std::string           session_id;
    std::string           name;
    std::string           created_at;
    std::string           last_active_at;
    std::string           working_dir; ///< project directory at session start
    std::string           provider;
    std::string           model;
    std::string           mode;
    /// Collapsed first user-message preview used as the thread title fallback.
    std::string           preview;
    int32_t               turn_count = 0;
    std::filesystem::path path;
};

// ---------------------------------------------------------------------------
// SessionStore — persists sessions as Filo bundles under sessions_dir.
//
// File naming: session-YYYYMMDD-HHMMSS-<8hex-id>.filo
//   (lexicographic sort equals chronological sort). A bundle
//   (core::persistence::BundleFile) holds the session and the records that
//   amend it in one file, compressed; it is not JSON, so it is never mistaken
//   for the conversation: `filo --dump-session <id|file>` prints that.
//
// Older builds saved `<stem>.json` (plain JSON, later gzip) amended by
//   `<stem>.json.log`. Those are still read; a save, or the retention pass
//   once the session is idle, rewrites them as a bundle and deletes them.
//   Should both exist (an older build saved again after the bundle was
//   written), the one written last is the session. Locks keep the names older
//   builds use, `<stem>.json.lock` and `<stem>.json.active.lock`, so builds of
//   either format exclude each other.
//
// Incremental saves: a conversation grows by a turn at a time, so rewriting
//   the whole file at every save wrote the conversation over and over —
//   quadratic in its length. After its first save in a process, a store
//   appends only what changed: the session without the messages it keeps
//   unchanged.
//
// Concurrency safety:
//   save()       — cross-process lock; a durable record, or a whole bundle
//                  through a unique fsynced temp file + atomic rename.
//   list/load    — read-only; safe for concurrent reads.
//   remove()     — serialized with save and rejects actively leased sessions.
// ---------------------------------------------------------------------------
class SessionStore {
public:
    explicit SessionStore(std::filesystem::path sessions_dir);

    // Serialize and atomically write session data under a cross-process lock.
    bool save(const SessionData& data, std::string* error = nullptr) const;

    // Load by 8-char hex session ID.
    [[nodiscard]] std::optional<SessionData> load_by_id(std::string_view session_id) const;

    // Load by user-assigned name (most recently active match wins).
    [[nodiscard]] std::optional<SessionData> load_by_name(std::string_view name) const;

    // The load_* functions prepare this store to save what they return as an
    // append to the file. A caller that only reads a session (another
    // conversation it refers to) reads it with these instead.
    [[nodiscard]] std::optional<SessionData> read_by_id(std::string_view session_id) const;
    [[nodiscard]] std::optional<SessionData> read_by_name(std::string_view name) const;

    // Load by 1-based index from the sorted list (1 = most recent).
    [[nodiscard]] std::optional<SessionData> load_by_index(int index) const;

    // Load the most recent session.
    [[nodiscard]] std::optional<SessionData> load_most_recent() const;

    // Load the most recent session whose working_dir matches @p working_dir.
    // This is what powers `--continue`: it scopes to the current project so a
    // session from another repo is never silently resumed.
    [[nodiscard]] std::optional<SessionData> load_most_recent_for_project(
        std::string_view working_dir) const;

    // Unified load: tries integer index first, then session ID, then name.
    [[nodiscard]] std::optional<SessionData> load(std::string_view id_or_index) const;

    // List all sessions sorted by last-active time (most recent first).
    // Rows come from a stat-validated catalogue cache in sessions_dir, so
    // unchanged sessions are never re-read.
    [[nodiscard]] std::vector<SessionInfo> list() const;

    // Delete a session by ID with everything stored for it: journal, revert
    // checkpoints, offloaded tool results, lock files and bookmarks (returns
    // true even when not found).
    bool remove(std::string_view session_id, std::string* error = nullptr) const;

    /// remove(), unless the session is bookmarked. The bookmarks are read
    /// under their lock, held until the session is gone, so a bookmark made
    /// meanwhile keeps it. False with an empty @p error when it was kept.
    bool remove_unless_bookmarked(std::string_view session_id, std::string* error = nullptr) const;

    /// Rewrites a session an older build saved (`<stem>.json` and its log)
    /// as a bundle, with the revert checkpoints it owns, keeping its contents
    /// and modification time, then deletes the old files. Skips a session a
    /// Filo process holds open. False when there was nothing to do or it
    /// failed (then @p error says why).
    bool migrate_saved(const std::filesystem::path& path, std::string* error = nullptr) const;

    /// Reads the session saved at @p path, in either format, wherever it is.
    [[nodiscard]] std::optional<SessionData> read_by_path(const std::filesystem::path& path) const;

    /// The whole session as one JSON document, as `filo --dump-session` prints it.
    [[nodiscard]] static std::string to_json(const SessionData& data);

    // Compute the canonical file path for the given session data.
    [[nodiscard]] std::filesystem::path compute_path(const SessionData& data) const;

    /// Shared lossless message encoding for snapshots and execution journals.
    [[nodiscard]] static std::string message_json(const core::llm::Message& message);
    /// Inverse of message_json; nullopt when @p json is not a JSON object.
    [[nodiscard]] static std::optional<core::llm::Message> message_from_json(std::string_view json);

    // ── Static helpers ───────────────────────────────────────────────────────

    /// Generate a random 8-hex-character session ID.
    [[nodiscard]] static std::string generate_id();

    /// Current UTC time formatted as ISO 8601.
    [[nodiscard]] static std::string now_iso8601();

    /// Format an arbitrary UTC time point as ISO 8601 (shared by now_iso8601
    /// and callers that persist in-memory timestamps, e.g. live-thread
    /// activity).
    [[nodiscard]] static std::string to_iso8601(
        std::chrono::system_clock::time_point when);

    /// Normalize a working-directory string into a canonical absolute path so
    /// that two logically-identical directories compare equal regardless of
    /// relative form, trailing separators, or symlinks. Falls back to a lexical
    /// normalization when the filesystem resolution fails (e.g. a deleted dir).
    /// An empty @p dir yields an empty path.
    [[nodiscard]] static std::filesystem::path canonicalize_working_dir(std::string_view dir);

    /// True when @p a and @p b resolve to the same project directory. Returns
    /// true when either side is empty (the working dir is unknown, e.g. for a
    /// legacy session written before working_dir was tracked) so callers never
    /// raise a spurious mismatch warning.
    [[nodiscard]] static bool working_dirs_match(std::string_view a, std::string_view b);

    /// Returns a human-readable warning when a resumed session's working
    /// directory differs from the process's current directory, or std::nullopt
    /// when they agree (or are unknown). Centralizes the message so every
    /// resume entry point (TUI startup, /resume, session picker, prompter)
    /// stays in sync — one place to change the wording.
    [[nodiscard]] static std::optional<std::string>
    working_dir_mismatch_notice(std::string_view session_dir, std::string_view current_dir);

    /// Returns a warning when a resumed session ran with another memory store
    /// than @p current_store (a path, or kSessionMemoryOff), or std::nullopt
    /// when they agree or the session predates the record. The session keeps
    /// this run's store: --memory decides, a saved session does not.
    [[nodiscard]] static std::optional<std::string>
    memory_store_mismatch_notice(const std::optional<SessionMemory>& saved,
                                 std::string_view current_store);

    /// XDG-aware default session storage directory.
    [[nodiscard]] static std::filesystem::path default_sessions_dir();

    /// Where offloaded tool results of the sessions in @p sessions_dir live:
    /// `tool-results/<session-id>/` beside that directory.
    [[nodiscard]] static std::filesystem::path tool_results_dir(
        const std::filesystem::path& sessions_dir);

    /// The offloaded tool results directory of session @p session_id, or an
    /// empty path when that ID never names one.
    [[nodiscard]] static std::filesystem::path tool_results_dir(
        const std::filesystem::path& sessions_dir, std::string_view session_id);

    /// Where the media snapshots of the sessions in @p sessions_dir live
    /// (see core::llm::MediaSnapshots): `media/<session-id>/` beside it.
    [[nodiscard]] static std::filesystem::path media_dir(
        const std::filesystem::path& sessions_dir);

    /// Where forks' worktrees live: `worktrees/` beside @p sessions_dir. A
    /// worktree holds work on a branch, so it is never pruned with sessions.
    [[nodiscard]] static std::filesystem::path worktrees_dir(
        const std::filesystem::path& sessions_dir);

    /// The media snapshot directory of session @p session_id, or an empty
    /// path when that ID never names one.
    [[nodiscard]] static std::filesystem::path media_dir(
        const std::filesystem::path& sessions_dir, std::string_view session_id);

    /// Where the search index of session @p session_id lives (see
    /// SessionSearch): `search/<session-id>.idx` inside @p sessions_dir, or an
    /// empty path when that ID never names one. Derived data, deleted with the
    /// session.
    [[nodiscard]] static std::filesystem::path search_index_path(
        const std::filesystem::path& sessions_dir, std::string_view session_id);

    /// The session ID a saved session's file name carries (`…-<id>.filo`,
    /// or `…-<id>.json` as older builds saved it), or nullopt when
    /// @p file_name does not name a saved session.
    [[nodiscard]] static std::optional<std::string_view> session_id_from_filename(
        std::string_view file_name);

    /// The bundle of the session saved at @p path, in either format.
    [[nodiscard]] static std::filesystem::path bundle_path(const std::filesystem::path& path);
    /// Where an older build saved the session at @p path: `<stem>.json`.
    [[nodiscard]] static std::filesystem::path legacy_path(const std::filesystem::path& path);
    /// The save lock of the session at @p path, named as older builds name it.
    [[nodiscard]] static std::filesystem::path lock_path(const std::filesystem::path& path);
    /// The file holding the session at @p path now: its bundle, or its
    /// older-format file when that was written later; nullopt when neither
    /// exists.
    [[nodiscard]] static std::optional<std::filesystem::path> current_file(
        const std::filesystem::path& path);

    [[nodiscard]] const std::filesystem::path& sessions_dir() const noexcept {
        return sessions_dir_;
    }

private:
    /// remove() without the bookmarks: every lock it takes is released when
    /// it returns, so callers may take the bookmarks' lock around it, never
    /// the other way round.
    bool remove_files(std::string_view session_id, std::string* error) const;

    // Builds one catalogue row from a bounded read of the file (header, first
    // user message, legacy trailing stats) without decoding the conversation.
    [[nodiscard]] std::optional<SessionInfo> read_session_header(
        const std::filesystem::path& path) const;
    /// @p position, when given, receives where a read of a bundle left it;
    /// it stays empty for a file in the older format, which is never extended.
    [[nodiscard]] std::optional<SessionData> load_by_path(
        const std::filesystem::path& path,
        std::optional<core::persistence::BundleFile::Position>* position = nullptr) const;
    /// Remembers that the bundle at @p path holds @p data as `read` left it at
    /// @p position, so the first save of a session opened through this store
    /// appends to it without reading the whole file again.
    void remember(const std::filesystem::path& path, const SessionData& data,
                  std::optional<core::persistence::BundleFile::Position> position) const;
    /// load_by_path, then remember() what it read.
    [[nodiscard]] std::optional<SessionData> load_and_remember(
        const std::filesystem::path& path) const;
    [[nodiscard]] std::optional<SessionData> find_by_id(std::string_view session_id,
                                                        bool remember_for_save) const;
    [[nodiscard]] std::optional<SessionData> find_by_name(std::string_view name,
                                                          bool remember_for_save) const;

    /// @p keep, when given, receives how many saved messages a log record
    /// keeps; it is left alone when the document has none.
    [[nodiscard]] static std::optional<SessionData> from_json(std::string_view json, std::size_t* keep = nullptr);
    bool ensure_dir(std::string* error = nullptr) const;
    /// Appends what changed since this store's last save of the file at
    /// @p path; false when only a whole snapshot can commit @p data.
    /// @p message_json gives the JSON message @p i is saved as; only the
    /// messages from the first changed one on are kept while encoding.
    [[nodiscard]] bool append(const std::filesystem::path& path, const SessionData& data,
                              const std::function<std::string(std::size_t)>& message_json) const;

    struct Log;
    std::filesystem::path sessions_dir_;
    std::shared_ptr<Log> log_;  ///< Shared by copies: they save the same files.
};

} // namespace core::session
