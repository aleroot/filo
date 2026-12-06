#pragma once

#include "SessionStore.hpp"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace core::session {

/// One place in a saved conversation that matches a search.
struct SessionSearchHit {
    std::string session_id;
    std::string title;
    std::string last_active_at;
    /// Transcript entry number: `conversation` read with from = this number
    /// opens the conversation here.
    std::size_t message = 0;
    std::string snippet;
    /// The conversation the search was made from.
    bool current = false;
};

struct SessionSearchRequest {
    std::string_view query;
    /// Searches the conversations started in this project directory; empty
    /// searches every project. Ignored when @ref session_id is set.
    std::string_view project_dir;
    /// Searches only this conversation, whatever its project.
    std::string_view session_id;
    std::string_view current_session_id;
    std::size_t limit = 10;
};

/**
 * Lexical search over saved conversations, so an agent can find what an
 * earlier conversation established instead of relying on someone to name it.
 *
 * What is searched is each conversation's complete transcript
 * (with_recorded_history): user prompts, assistant replies and the tool calls
 * they made, compacted turns included; tool output is not, because it is the
 * bulk of a transcript and describes files that may have changed since.
 *
 * Ranking is BM25 over the transcript entries of every searched conversation.
 * A conversation ranks by the sum of its three best entries, and contributes
 * at most two of them, so one long conversation cannot fill the result list
 * (all of them when the search is limited to that conversation). The first
 * hits carry longer snippets, enough to answer from; the rest only point.
 * Measured on the 18 real prompts whose user had to name an earlier
 * conversation by hand (`#<id>`), using the prompt itself as the query (an
 * agent writes a sharper one): that conversation came first 7 times, in the
 * top three 10 times and in the top five 12 times; without search the agent
 * had no way to find it at all.
 *
 * The text of each transcript is kept in a per-conversation index file
 * (SessionStore::search_index_path), analyzed, and rebuilt only when the
 * conversation or its journal changed. Measured on 368 saved sessions
 * (RelWithDebInfo): a warm search of the largest project (188 sessions, 724 MB
 * of journals) takes 65-105 ms; the first search, which builds its indexes,
 * 3.3 s, about what every search would cost without them.
 */
class SessionSearch final {
public:
    explicit SessionSearch(SessionStore store);

    /// Best hits first; empty when nothing matches.
    [[nodiscard]] std::vector<SessionSearchHit> search(const SessionSearchRequest& request) const;

private:
    SessionStore store_;
};

} // namespace core::session
