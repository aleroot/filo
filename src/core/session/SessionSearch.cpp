#include "SessionSearch.hpp"

#include "ExecutionJournal.hpp"
#include "SessionDigest.hpp"
#include "SessionHistory.hpp"
#include "../persistence/AmendedFile.hpp"
#include "../utils/InterprocessFile.hpp"
#include "../utils/StringUtils.hpp"
#include "../utils/TextRelevance.hpp"
#include "../utils/UniqueFd.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <filesystem>
#include <format>
#include <fcntl.h>
#include <limits>
#include <optional>
#include <system_error>
#include <unordered_set>
#include <unistd.h>
#include <utility>

namespace core::session {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view kIndexMagic = "filo-session-search 1\n";
constexpr std::string_view kIndexEnd = "end\n";
/// A conversation ranks by the sum of its best entries' scores and shows at
/// most kHitsPerSession of them (see the class comment for the measurement).
constexpr std::size_t kRankingEntries = 3;
constexpr std::size_t kHitsPerSession = 2;
/// The best hits carry enough text to answer from; the rest only point.
constexpr std::size_t kLeadingHits = 3;
constexpr std::size_t kLeadingSnippetBytes = 1200;
constexpr std::size_t kSnippetBytes = 400;
constexpr std::size_t kMaxTitleBytes = 80;
/// A listing shows the opening prompt and the latest ones: where a
/// conversation started and where it ended up.
constexpr std::size_t kListedPrompts = 5;
constexpr std::size_t kListedPromptBytes = 200;
/// Shorter prompts ("go ahead", "commit it") say nothing about the subject.
constexpr std::size_t kMinListedPromptBytes = 20;
constexpr std::string_view kUserPrefix = "User: ";

struct IndexedEntry {
    std::size_t number = 0;
    std::string text;
    /// Bm25Query::terms_of(text), kept so a search does not analyze the whole
    /// history again.
    std::string terms;
};

/// Fingerprint the snapshot, legacy amendments and both journal files by
/// size and modification time. Any append changes the signature.
[[nodiscard]] std::string source_signature(const fs::path& session_file,
                                           const ExecutionJournal& journal,
                                           std::string_view id) {
    std::string signature;
    const auto append = [&](const fs::path& path) {
        std::error_code ec;
        const auto size = fs::file_size(path, ec);
        if (ec) {
            signature += "-;";
            return;
        }
        const auto modified = fs::last_write_time(path, ec);
        signature += std::format("{}@{};", size, ec ? 0 : modified.time_since_epoch().count());
    };
    append(session_file);
    if (session_file.extension() == ".json") append(core::persistence::AmendedFile::log_path(session_file));
    append(journal.legacy_path_for(id));
    append(journal.path_for(id));
    return signature;
}

/// The entry's text without its "[n] " number, which would otherwise match
/// queries that contain numbers.
[[nodiscard]] std::string entry_body(const TranscriptEntry& entry) {
    std::string_view text = entry.text;
    if (text.starts_with('[')) {
        if (const auto close = text.find("] "); close != std::string_view::npos) {
            text.remove_prefix(close + 2);
        }
    }
    while (!text.empty() && (text.back() == '\n' || text.back() == ' ')) text.remove_suffix(1);
    return std::string(text);
}

[[nodiscard]] std::optional<std::vector<IndexedEntry>> read_index(const fs::path& path,
                                                                  std::string_view signature) {
    const auto file = core::utils::read_regular_file(path, std::numeric_limits<std::size_t>::max());
    if (!file) return std::nullopt;
    std::string_view rest = file->bytes;
    if (!rest.starts_with(kIndexMagic)) return std::nullopt;
    rest.remove_prefix(kIndexMagic.size());
    const auto line_end = rest.find('\n');
    if (line_end == std::string_view::npos || rest.substr(0, line_end) != signature) {
        return std::nullopt;
    }
    rest.remove_prefix(line_end + 1);

    // A length-prefixed field followed by a newline.
    const auto take = [&](std::size_t length, std::string& out) {
        if (length >= rest.size() || rest[length] != '\n') return false;
        out = std::string(rest.substr(0, length));
        rest.remove_prefix(length + 1);
        return true;
    };
    const auto parse = [](std::string_view field, std::size_t& out) {
        return std::from_chars(field.data(), field.data() + field.size(), out).ec == std::errc{};
    };
    std::vector<IndexedEntry> entries;
    while (rest != kIndexEnd) {
        // "<number> <text bytes> <terms bytes>\n<text>\n<terms>\n"
        IndexedEntry entry;
        const auto header_end = rest.find('\n');
        if (header_end == std::string_view::npos) return std::nullopt;
        const auto header = rest.substr(0, header_end);
        const auto first = header.find(' ');
        const auto second = first == std::string_view::npos ? first : header.find(' ', first + 1);
        std::size_t text_bytes = 0;
        std::size_t terms_bytes = 0;
        if (second == std::string_view::npos || !parse(header.substr(0, first), entry.number)
            || !parse(header.substr(first + 1, second - first - 1), text_bytes)
            || !parse(header.substr(second + 1), terms_bytes)) {
            return std::nullopt;
        }
        rest.remove_prefix(header_end + 1);
        if (!take(text_bytes, entry.text) || !take(terms_bytes, entry.terms)) return std::nullopt;
        entries.push_back(std::move(entry));
    }
    return entries;
}

/// Written whole to a private temporary file of its own and renamed into
/// place, so a reader sees the old index or the new one. No fsync: the index is
/// derived data, and a damaged one fails validation and is rebuilt.
void write_index(const fs::path& path, std::string_view signature,
                 const std::vector<IndexedEntry>& entries) {
    std::string out;
    out += kIndexMagic;
    out += signature;
    out += '\n';
    for (const auto& entry : entries) {
        out += std::format("{} {} {}\n", entry.number, entry.text.size(), entry.terms.size());
        out += entry.text;
        out += '\n';
        out += entry.terms;
        out += '\n';
    }
    out += kIndexEnd;

    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    if (ec) return;
    static std::atomic<unsigned> sequence{0};
    auto temporary = path;
    temporary += std::format(".{}.{}.tmp", ::getpid(), sequence.fetch_add(1));
    // Created owner-only: the index holds conversation text.
    const core::utils::UniqueFd fd(
        ::open(temporary.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600));
    if (fd.get() < 0) return;
    std::size_t written = 0;
    while (written < out.size()) {
        const auto count = ::write(fd.get(), out.data() + written, out.size() - written);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) {
            fs::remove(temporary, ec);
            return;
        }
        written += static_cast<std::size_t>(count);
    }
    fs::rename(temporary, path, ec);
    if (ec) fs::remove(temporary, ec);
}

/// nullopt when the conversation could not be read, which must not be
/// remembered as an empty one.
[[nodiscard]] std::optional<std::vector<IndexedEntry>> build_entries(
    const SessionStore& store, const ExecutionJournal& journal, std::string_view id) {
    auto saved = store.read_by_id(id);
    if (!saved) return std::nullopt;
    std::vector<IndexedEntry> entries;
    const auto session = with_recorded_history(std::move(*saved), journal);
    for (const auto& entry : render_transcript_entries(session)) {
        auto body = entry_body(entry);
        if (body.empty()) continue;
        auto terms = core::utils::Bm25Query::terms_of(body);
        entries.push_back({.number = entry.number, .text = std::move(body), .terms = std::move(terms)});
    }
    return entries;
}

/// Whitespace collapsed and cut at a character boundary within @p max_bytes.
[[nodiscard]] std::string shortened(std::string_view text, std::size_t max_bytes) {
    auto out = core::utils::str::collapse_ascii_whitespace_copy(text);
    if (out.size() > max_bytes) {
        std::size_t cut = max_bytes;
        while (cut > 0 && (static_cast<unsigned char>(out[cut]) & 0xC0U) == 0x80U) --cut;
        out.resize(cut);
        out += "…";
    }
    return out;
}

[[nodiscard]] std::string title_of(const SessionInfo& info) {
    auto title = shortened(info.name.empty() ? info.preview : info.name, kMaxTitleBytes);
    return title.empty() ? std::string("(untitled)") : title;
}

[[nodiscard]] bool in_project(const SessionInfo& info, std::string_view project_dir) {
    return project_dir.empty()
        || (!info.working_dir.empty() && SessionStore::working_dirs_match(info.working_dir, project_dir));
}

/// The conversation's indexed entries, from its index file while that is
/// current, otherwise rebuilt (and the index rewritten). Empty when the
/// conversation cannot be read.
[[nodiscard]] std::vector<IndexedEntry> transcript_of(const SessionStore& store,
                                                      const ExecutionJournal& journal,
                                                      const SessionInfo& info,
                                                      std::string_view signature) {
    const auto index_path = SessionStore::search_index_path(store.sessions_dir(), info.session_id);
    auto entries = index_path.empty() ? std::nullopt : read_index(index_path, signature);
    if (!entries) {
        entries = build_entries(store, journal, info.session_id);
        // A live conversation can grow during replay. Its snapshot is still
        // useful for listing and ranking, but cannot be cached as this version.
        if (entries && !index_path.empty()
            && source_signature(info.path, journal, info.session_id) == signature) {
            write_index(index_path, signature, *entries);
        }
    }
    return entries ? std::move(*entries) : std::vector<IndexedEntry>{};
}

} // namespace

SessionSearch::SessionSearch(SessionStore store) : store_(std::move(store)) {}

std::vector<SessionSearchHit> SessionSearch::search(const SessionSearchRequest& request) const {
    const core::utils::Bm25Query query(request.query);
    if (query.empty() || request.limit == 0) return {};

    const ExecutionJournal journal{ExecutionJournal::root_in(store_.sessions_dir())};
    const auto wanted_id = core::utils::str::to_lower_ascii_copy(request.session_id);
    std::vector<SessionInfo> sessions;
    for (auto& info : store_.list()) {
        const bool wanted = !wanted_id.empty() ? info.session_id == wanted_id
                                               : in_project(info, request.project_dir);
        if (wanted) sessions.push_back(std::move(info));
    }

    // Every entry of every searched conversation is one BM25 document, so IDF
    // reflects how common a term is across this project's whole history.
    // Keep only term counts and the document range of each conversation.
    // Reopen just the winning indexes for snippets, using the same signature
    // so a concurrent rewrite cannot put another message at a ranked offset.
    struct Range {
        std::string signature;
        std::size_t begin;
        std::size_t end;
    };
    std::vector<Range> ranges;
    ranges.reserve(sessions.size());
    core::utils::Bm25Query::Corpus corpus(query);
    std::vector<IndexedEntry> single;
    for (const auto& info : sessions) {
        auto signature = source_signature(info.path, journal, info.session_id);
        auto entries = transcript_of(store_, journal, info, signature);
        const auto begin = corpus.size();
        for (const auto& entry : entries) corpus.add_terms(entry.terms);
        ranges.push_back({std::move(signature), begin, corpus.size()});
        if (sessions.size() == 1) single = std::move(entries);
    }
    const auto scores = corpus.scores();

    // Per conversation: its matching entries, best first.
    std::vector<std::vector<std::pair<double, std::size_t>>> matches(sessions.size());
    std::vector<std::pair<double, std::size_t>> ranked;  // (aggregate, session)
    for (std::size_t s = 0; s < matches.size(); ++s) {
        auto& found = matches[s];
        const auto& range = ranges[s];
        for (auto d = range.begin; d < range.end; ++d) {
            if (scores[d] > 0.0) found.emplace_back(scores[d], d - range.begin);
        }
        if (found.empty()) continue;
        std::ranges::sort(found, [](const auto& lhs, const auto& rhs) {
            return lhs.first != rhs.first ? lhs.first > rhs.first : lhs.second < rhs.second;
        });
        double aggregate = 0.0;
        for (std::size_t i = 0; i < std::min(kRankingEntries, found.size()); ++i) {
            aggregate += found[i].first;
        }
        ranked.emplace_back(aggregate, s);
    }
    // Ties go to the more recent conversation (list() is most recent first).
    std::ranges::sort(ranked, [](const auto& lhs, const auto& rhs) {
        return lhs.first != rhs.first ? lhs.first > rhs.first : lhs.second < rhs.second;
    });

    // Within one named conversation every match is wanted: a long one holds
    // the parts of an answer in different places.
    const std::size_t per_session = wanted_id.empty() ? kHitsPerSession : request.limit;
    std::vector<SessionSearchHit> hits;
    for (const auto& [aggregate, s] : ranked) {
        if (hits.size() == request.limit) break;
        const auto& info = sessions[s];
        const auto& range = ranges[s];
        auto entries = std::move(single);
        if (sessions.size() > 1) {
            const auto path = SessionStore::search_index_path(store_.sessions_dir(), info.session_id);
            if (auto cached = read_index(path, range.signature)) {
                entries = std::move(*cached);
            } else {
                // An unwritable or evicted index can be reconstructed only
                // while the source still matches the ranked conversation.
                if (source_signature(info.path, journal, info.session_id) != range.signature) continue;
                auto rebuilt = build_entries(store_, journal, info.session_id);
                if (!rebuilt || source_signature(info.path, journal, info.session_id) != range.signature) continue;
                entries = std::move(*rebuilt);
            }
        }
        if (entries.size() != range.end - range.begin) continue;
        for (std::size_t i = 0; i < std::min(per_session, matches[s].size()); ++i) {
            if (hits.size() == request.limit) return hits;
            const auto& entry = entries[matches[s][i].second];
            hits.push_back({
                .session_id = info.session_id,
                .title = title_of(info),
                .last_active_at = info.last_active_at,
                .message = entry.number,
                .snippet = query.snippet(
                    entry.text, hits.size() < kLeadingHits ? kLeadingSnippetBytes : kSnippetBytes),
                .current = info.session_id == request.current_session_id,
            });
        }
    }
    return hits;
}

std::vector<SessionListing> SessionSearch::list(const SessionListRequest& request) const {
    std::vector<SessionInfo> sessions;
    for (auto& info : store_.list()) {
        if (!in_project(info, request.project_dir)) continue;
        if (!request.since.empty() && info.last_active_at.substr(0, 10) < request.since) continue;
        if (!request.until.empty() && info.created_at.substr(0, 10) > request.until) continue;
        sessions.push_back(std::move(info));
    }
    std::ranges::stable_sort(sessions, [](const SessionInfo& lhs, const SessionInfo& rhs) {
        return lhs.last_active_at > rhs.last_active_at;
    });

    const ExecutionJournal journal{ExecutionJournal::root_in(store_.sessions_dir())};
    std::vector<SessionListing> listings;
    for (const auto& info : sessions) {
        if (listings.size() == request.limit) break;
        SessionListing listing{
            .session_id = info.session_id,
            .created_at = info.created_at,
            .last_active_at = info.last_active_at,
            .current = info.session_id == request.current_session_id,
        };
        std::vector<ListedPrompt> prompts;
        const auto signature = source_signature(info.path, journal, info.session_id);
        for (const auto& entry : transcript_of(store_, journal, info, signature)) {
            listing.messages = std::max(listing.messages, entry.number);
            if (!entry.text.starts_with(kUserPrefix)) continue;
            ++listing.prompts;
            const auto text = std::string_view(entry.text).substr(kUserPrefix.size());
            // The opening prompt states the subject however short it is.
            if (listing.prompts == 1 || text.size() >= kMinListedPromptBytes) {
                prompts.push_back({.message = entry.number, .text = shortened(text, kListedPromptBytes)});
            }
        }
        if (prompts.size() > kListedPrompts) {
            prompts.erase(prompts.begin() + 1, prompts.end() - (kListedPrompts - 1));
        }
        listing.shown = std::move(prompts);
        // A conversation opened and left without a prompt holds nothing to find.
        if (listing.prompts > 0 || listing.current) listings.push_back(std::move(listing));
    }
    return listings;
}

std::vector<fs::path> SessionSearch::recent_files(std::size_t limit) const {
    // At most two snapshots (legacy JSON and a bundle) can represent a
    // session. Resolve ties and duplicates only for the final shortlist.
    if (!limit || !fs::exists(store_.sessions_dir())) return {};
    using File = std::pair<fs::file_time_type, fs::path>;
    std::vector<File> newest;
    const auto newest_first = std::greater<File>{};
    for (const auto& entry : fs::directory_iterator(store_.sessions_dir())) {
        const auto& path = entry.path();
        const auto name = path.filename().string();
        if (!name.starts_with("session-") || !SessionStore::session_id_from_filename(name)) continue;
        std::error_code ec;
        const auto written = name.ends_with(".json")
            ? core::persistence::AmendedFile::last_written(path)
            : std::optional{entry.last_write_time(ec)};
        if (ec || !written) continue;
        if (newest.size() / 2 >= limit) {
            const auto& [oldest_time, oldest_path] = newest.front();
            if (*written < oldest_time || (*written == oldest_time && path <= oldest_path)) continue;
            std::ranges::pop_heap(newest, newest_first);
            newest.pop_back();
        }
        newest.emplace_back(*written, path);
        std::ranges::push_heap(newest, newest_first);
    }
    std::ranges::sort_heap(newest, newest_first);
    std::unordered_set<std::string> seen;
    std::vector<fs::path> files;
    for (const auto& [time, path] : newest) {
        const auto name = path.filename().string();
        const auto id = *SessionStore::session_id_from_filename(name);
        if (SessionStore::search_index_path(".", id).empty() || !seen.emplace(id).second) continue;
        if (auto current = SessionStore::current_file(path)) files.push_back(*current);
        if (files.size() == limit) break;
    }
    return files;
}

ConversationSignals SessionSearch::preference_signals(
    const fs::path& file, const fs::path& memory_store) const {
    const auto name = file.filename().string();
    auto id = SessionStore::session_id_from_filename(name);
    if (!id) return {};
    ConversationSignals result{std::string(*id), {}};
    auto saved = store_.read_by_path(file);
    if (!saved || saved->session_id != *id || saved->forks.origin
        || !saved->memory || !saved->memory->policy.generate_memories
        || !saved->memory->policy.use_memories || saved->memory->store.empty()
        || saved->memory->store == kSessionMemoryOff || saved->memory->store != memory_store)
        return result;

    // Use the snapshot we checked. A lookup by id here walks the directory
    // again for each miss, and could read a different session after a save.
    const ExecutionJournal journal{ExecutionJournal::root_in(store_.sessions_dir())};
    const auto observe = [&](std::string_view text, std::size_t number) {
        if (text.starts_with(kUserPrefix))
            observe_preferences(result, text.substr(kUserPrefix.size()), number);
    };
    const auto index = SessionStore::search_index_path(store_.sessions_dir(), *id);
    if (auto entries = read_index(index, source_signature(file, journal, *id))) {
        for (const auto& entry : *entries) observe(entry.text, entry.number);
    } else {
        const auto history = with_recorded_history(std::move(*saved), journal);
        for (const auto& entry : render_transcript_entries(history)) observe(entry_body(entry), entry.number);
    }
    return result;
}

} // namespace core::session
