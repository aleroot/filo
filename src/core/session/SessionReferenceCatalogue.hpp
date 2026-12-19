#pragma once

#include "SessionReference.hpp"
#include "SessionStore.hpp"

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace core::session {

/// Where a conversation lives relative to the open workspace.
enum class SessionReferenceScope {
    Primary,    ///< the primary project (every row, when the catalogue has no project)
    Workspace,  ///< one of the workspace's additional directories
    Outside,    ///< any other directory, or an unknown one
};

/// One `#` picker row. Text fields are display-ready.
struct SessionReferenceSuggestion {
    std::string session_id;
    std::string title;
    std::string project;        ///< basename of the session's working dir
    std::string model;          ///< "provider/model" or model alone
    std::string last_active_at; ///< ISO 8601, as stored
    int turn_count = 0;
    int ordinal = 0;            ///< `#N` shortcut in this project; 0 elsewhere
    SessionReferenceScope scope = SessionReferenceScope::Primary;
    bool bookmarked = false;    ///< drawn with the ★ /sessions uses
};

/// The conversations a `#` picker can offer, built once per catalogue refresh
/// so the per-keystroke search does no I/O: the current session is removed and
/// the sessions of the project are numbered newest-first, like `/resume`.
/// The picker browses the workspace only: the primary project and the
/// additional directories. A conversation of any other directory is offered
/// only when its full id is typed, and still resolves for highlighting.
class SessionReferenceCatalogue {
public:
    SessionReferenceCatalogue() = default;
    /// @p sessions in SessionStore::list() order (most recent first). An empty
    /// @p project_dir means no workspace: every session is browsable.
    SessionReferenceCatalogue(std::vector<SessionInfo> sessions,
                              std::string_view project_dir,
                              std::string_view current_session_id,
                              const std::vector<std::filesystem::path>& additional_dirs = {},
                              std::unordered_set<std::string> bookmarked = {});

    /// Rows for @p query. An ordinal (see parse_session_ordinal) yields that
    /// one conversation of this project. Otherwise every term must match the
    /// title, id, project or model; ranking is id prefix, title prefix, every
    /// term at a word start of the title, then any match; within a tier the
    /// primary project comes before the other workspace directories, then
    /// recency. A bare number that is not an ordinal in range (`#123` is
    /// an issue), and prose typed after an accepted `#<id>`, yield nothing.
    [[nodiscard]] std::vector<SessionReferenceSuggestion> search(std::string_view query,
                                                                 std::size_t max_results) const;

    [[nodiscard]] std::size_t project_size() const noexcept { return project_rows_.size(); }

    /// The conversation @p token names, matched the way resolve_session_reference
    /// loads it (id first, then a quoted name), without touching the disk.
    /// nullopt for the current session, which the catalogue leaves out.
    [[nodiscard]] std::optional<SessionReferenceSuggestion> resolve(
        const SessionReferenceToken& token) const;

private:
    [[nodiscard]] std::vector<SessionReferenceSuggestion> search_ordinal(int ordinal) const;
    [[nodiscard]] std::vector<SessionReferenceSuggestion> search_terms(
        const std::vector<std::string>& terms,
        std::size_t max_results) const;
    [[nodiscard]] SessionReferenceSuggestion row(std::size_t index) const;
    [[nodiscard]] bool contains_id(std::string_view session_id) const noexcept;

    std::vector<SessionInfo> sessions_;
    std::vector<int> ordinals_;              ///< parallel to sessions_
    std::vector<SessionReferenceScope> scopes_;  ///< parallel to sessions_
    std::vector<std::size_t> project_rows_;  ///< indexes into sessions_, newest first
    std::unordered_set<std::string> bookmarked_;
};

} // namespace core::session
