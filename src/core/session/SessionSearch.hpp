#pragma once

#include "RecurringPrompts.hpp"
#include "SessionStore.hpp"

#include <cstddef>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::session {

class SessionEmbeddings;

/// The surrounding messages of a hit. The last reply can be provisional.
struct ExchangeSnippet {
    std::size_t message;
    std::string_view part;
    std::string snippet;
};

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
    bool semantic = false;
    std::vector<ExchangeSnippet> exchange = {};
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
    const SessionEmbeddings* embeddings = nullptr;
};

struct LiteralMatch {
    std::size_t message;
    std::string snippet;
};

struct SessionScan {
    std::vector<LiteralMatch> matches;
    std::size_t total_messages = 0;
    std::optional<std::size_t> next_from;
};

/// One user prompt, where a conversation's subject is stated.
struct ListedPrompt {
    /// Transcript entry number, as in SessionSearchHit::message.
    std::size_t message = 0;
    std::string text;
};

/// One saved conversation in a listing: when it ran and what it was asked.
struct SessionListing {
    std::string session_id;
    std::string created_at;
    std::string last_active_at;
    /// The number of its last transcript entry.
    std::size_t messages = 0;
    /// How many user prompts it holds; @ref shown lists some of them.
    std::size_t prompts = 0;
    /// The opening prompt and the latest ones, shortened.
    std::vector<ListedPrompt> shown;
    bool current = false;
};

struct SessionListRequest {
    /// As in SessionSearchRequest.
    std::string_view project_dir;
    /// Only conversations active on or after this UTC date (YYYY-MM-DD).
    std::string_view since;
    /// Only conversations started on or before this UTC date (YYYY-MM-DD).
    std::string_view until;
    std::string_view current_session_id;
    std::size_t limit = 10;
};

/**
 * Search over saved conversations, so an agent can find what an
 * earlier conversation established instead of relying on someone to name it.
 *
 * What is searched is each conversation's complete transcript
 * (with_recorded_history): user prompts, assistant replies and the tool calls
 * they made, compacted turns included; tool output is not, because it is the
 * bulk of a transcript and describes files that may have changed since.
 *
 * BM25 matches always come first. With an optional local embedding model,
 * semantically similar messages can fill the slots left over.
 * A conversation ranks by the sum of its three best entries, and contributes
 * at most two of them, so one long conversation cannot fill the result list
 * (all of them when the search is limited to that conversation). The first
 * hits carry longer snippets. Unused snippet space can show the exchange
 * around the first two hits, without repeating a message or changing ranks.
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

    /// One match per visible message, in transcript order. Case and whitespace
    /// are significant. A failed read must never look like an empty result.
    [[nodiscard]] std::expected<SessionScan, std::string> scan(
        std::string_view session_id, std::string_view literal,
        std::size_t from = 1, std::size_t limit = 10) const;

    /// Most recently active first. What a search cannot reach: "the last
    /// session" or "yesterday" names a time, not a word in the transcript.
    [[nodiscard]] std::vector<SessionListing> list(const SessionListRequest& request) const;

    /// Most recently written session files, newest first. Reads directory
    /// metadata only, without materializing the full searchable catalogue.
    [[nodiscard]] std::vector<std::filesystem::path> recent_files(std::size_t limit) const;

    /// Only visible prompts of a non-fork session explicitly saved with
    /// generation enabled in this memory store may supply preference evidence.
    [[nodiscard]] ConversationSignals preference_signals(
        const std::filesystem::path& file, const std::filesystem::path& memory_store) const;

private:
    SessionStore store_;
};

} // namespace core::session
