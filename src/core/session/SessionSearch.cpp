#include "SessionSearch.hpp"

#include "ExecutionJournal.hpp"
#include "SessionDigest.hpp"
#include "SessionEmbeddings.hpp"
#include "SessionHistory.hpp"
#include "SessionId.hpp"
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
#include <span>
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
constexpr std::size_t kFramedHits = 2;
constexpr std::size_t kMinContextBytes = 100;
constexpr std::size_t kEllipsisBytes = std::string_view("…").size();
constexpr double kMinCosine = 0.5;
constexpr std::size_t kMaxTitleBytes = 80;
/// A listing shows the opening prompt and the latest ones: where a
/// conversation started and where it ended up.
constexpr std::size_t kListedPrompts = 5;
constexpr std::size_t kListedPromptBytes = 200;
/// Shorter prompts ("go ahead", "commit it") say nothing about the subject.
constexpr std::size_t kMinListedPromptBytes = 20;

struct IndexedEntry {
    std::size_t number = 0;
    std::string text;
    /// Bm25Query::terms_of(text), kept so a search does not analyze the whole
    /// history again.
    std::string terms;
};

struct SessionRange {
    std::string signature;
    std::size_t begin;
    std::size_t end;
};

struct RankedSession {
    std::size_t session;
    double aggregate = 0;
    std::vector<std::pair<double, std::size_t>> entries;
};

/// The scores arrive in transcript order, newest session first. Keep
/// that order for ties, including when several entries have the same score.
[[nodiscard]] std::vector<RankedSession> rank_sessions(
    std::span<const double> scores, std::span<const SessionRange> ranges) {
    std::vector<RankedSession> ranked;
    for (std::size_t s = 0; s < ranges.size(); ++s) {
        const auto& range = ranges[s];
        RankedSession match{.session = s};
        for (auto d = range.begin; d < range.end; ++d) {
            if (scores[d] > 0) match.entries.emplace_back(scores[d], d - range.begin);
        }
        if (match.entries.empty()) continue;
        std::ranges::sort(match.entries, [](const auto& a, const auto& b) {
            return a.first == b.first ? a.second < b.second : a.first > b.first;
        });
        for (std::size_t i = 0; i < std::min(kRankingEntries, match.entries.size()); ++i) {
            match.aggregate += match.entries[i].first;
        }
        ranked.push_back(std::move(match));
    }
    std::ranges::stable_sort(ranked, std::greater{}, &RankedSession::aggregate);
    return ranked;
}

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
[[nodiscard]] std::optional<std::vector<TranscriptEntry>> transcript_entries(
    const SessionStore& store, const ExecutionJournal& journal, std::string_view id) {
    auto saved = store.read_by_id(id);
    if (!saved) return std::nullopt;
    return render_transcript_entries(with_recorded_history(std::move(*saved), journal));
}

[[nodiscard]] std::optional<std::vector<IndexedEntry>> build_entries(
    const SessionStore& store, const ExecutionJournal& journal, std::string_view id) {
    const auto transcript = transcript_entries(store, journal, id);
    if (!transcript) return std::nullopt;
    std::vector<IndexedEntry> entries;
    for (const auto& entry : *transcript) {
        std::string body(transcript_entry_body(entry.text));
        if (body.empty()) continue;
        auto terms = core::utils::Bm25Query::terms_of(body);
        entries.push_back({.number = entry.number, .text = std::move(body), .terms = std::move(terms)});
    }
    return entries;
}

/// True for a byte that continues a UTF-8 sequence, so a cut there would
/// split a character.
[[nodiscard]] bool utf8_continuation(char byte) noexcept {
    return (static_cast<unsigned char>(byte) & 0xC0U) == 0x80U;
}

/// Whitespace collapsed and cut at a character boundary within @p max_bytes.
[[nodiscard]] std::string shortened(std::string_view text, std::size_t max_bytes) {
    auto out = core::utils::str::collapse_ascii_whitespace_copy(text);
    if (out.size() > max_bytes) {
        std::size_t cut = max_bytes;
        while (cut > 0 && utf8_continuation(out[cut])) --cut;
        out.resize(cut);
        out += "…";
    }
    return out;
}

[[nodiscard]] bool already_shown(std::span<const SessionSearchHit> hits,
                                 std::string_view session, std::size_t number) {
    return std::ranges::any_of(hits, [&](const auto& hit) {
        return hit.session_id == session && (hit.message == number
            || std::ranges::contains(hit.exchange, number, &ExchangeSnippet::message));
    });
}

/// Take context from the same version of the transcript as the matches.
/// A tool call can match without being an answer.
void attach_exchanges(const core::utils::Bm25Query& query,
                      std::span<const IndexedEntry> entries,
                      std::span<SessionSearchHit> hits, std::size_t begin) {
    for (auto i = begin; i < std::min(kFramedHits, hits.size()); ++i) {
        auto& hit = hits[i];
        if (hit.message == 0) continue;  // A summary spans exchanges.
        const IndexedEntry* prompt = nullptr;
        const IndexedEntry* reply = nullptr;
        const IndexedEntry* next = nullptr;
        for (const auto& entry : entries) {
            if (entry.text.starts_with(kUserEntryPrefix)) {
                if (entry.number > hit.message) {
                    next = &entry;
                    break;
                }
                prompt = &entry;
                reply = nullptr;
            } else if (entry.text.starts_with(kAssistantEntryPrefix)) {
                reply = &entry;
            }
        }
        const auto add = [&](const IndexedEntry* entry, std::string_view part, std::size_t bytes) {
            if (entry && !already_shown(hits, hit.session_id, entry->number)) {
                hit.exchange.push_back({entry->number, part, query.snippet(entry->text, bytes)});
            }
        };
        add(reply, "last_reply", kLeadingSnippetBytes);
        add(prompt, "prompt", kSnippetBytes);
        add(next, "next_prompt", kSnippetBytes);
    }
}

/// Keep every ranked snippet. Only spend space left by short snippets and
/// unfilled slots, in rank order, with the reply first.
void fit_exchanges(std::span<SessionSearchHit> hits, std::size_t& remaining) {
    for (auto& hit : hits.first(std::min(hits.size(), kFramedHits))) {
        std::size_t keep = 0;
        for (auto& part : hit.exchange) {
            if (remaining < kMinContextBytes) break;
            if (part.snippet.size() > remaining) {
                part.snippet = shortened(part.snippet, remaining - kEllipsisBytes);
            }
            remaining -= part.snippet.size();
            ++keep;
        }
        hit.exchange.resize(keep);
        std::ranges::sort(hit.exchange, {}, &ExchangeSnippet::message);
    }
}

[[nodiscard]] std::string title_of(const SessionInfo& info) {
    auto title = shortened(info.name.empty() ? info.preview : info.name, kMaxTitleBytes);
    return title.empty() ? std::string("(untitled)") : title;
}

[[nodiscard]] bool in_project(const SessionInfo& info, std::string_view project_dir) {
    return project_dir.empty()
        || (!info.working_dir.empty() && SessionStore::working_dirs_match(info.working_dir, project_dir));
}

enum class IndexRead { Current, Ranked };

/// A current lookup may use a snapshot that grew during replay, but must
/// not cache it as the old version. A ranked lookup needs the exact version
/// that supplied the scores, even if the index disappeared in the meantime.
[[nodiscard]] std::vector<IndexedEntry> transcript_of(const SessionStore& store,
                                                      const ExecutionJournal& journal,
                                                      const SessionInfo& info,
                                                      std::string_view signature,
                                                      IndexRead mode = IndexRead::Current) {
    const auto index_path = SessionStore::search_index_path(store.sessions_dir(), info.session_id);
    if (!index_path.empty()) {
        if (auto cached = read_index(index_path, signature)) return std::move(*cached);
    }
    const auto current = [&] { return source_signature(info.path, journal, info.session_id) == signature; };
    if (mode == IndexRead::Ranked && !current()) return {};
    auto entries = build_entries(store, journal, info.session_id);
    if (!entries) return {};
    if (!current()) {
        if (mode == IndexRead::Ranked) return {};
    } else if (mode == IndexRead::Current && !index_path.empty()) {
        write_index(index_path, signature, *entries);
    }
    return std::move(*entries);
}

/// A query keeps term counts, not every transcript. The single-session
/// case keeps its entries. A project search reopens one index at a time,
/// checking that each still represents the version used for ranking.
class SearchCorpus {
public:
    SearchCorpus(const SessionStore& store, const SessionSearchRequest& request,
                 const core::utils::Bm25Query& query)
        : store_(store), journal_(ExecutionJournal::root_in(store.sessions_dir())) {
        const auto id = core::utils::str::to_lower_ascii_copy(request.session_id);
        for (auto& info : store_.list()) {
            if (id.empty() ? in_project(info, request.project_dir) : info.session_id == id) {
                sessions_.push_back(std::move(info));
            }
        }
        core::utils::Bm25Query::Corpus corpus(query);
        for (const auto& info : sessions_) {
            auto signature = source_signature(info.path, journal_, info.session_id);
            auto entries = transcript_of(store_, journal_, info, signature);
            const auto begin = corpus.size();
            for (const auto& entry : entries) corpus.add_terms(entry.terms);
            ranges_.push_back({std::move(signature), begin, corpus.size()});
            if (sessions_.size() == 1) entries_ = std::move(entries);
        }
        scores_ = corpus.scores();
    }

    [[nodiscard]] const SessionInfo& session(std::size_t s) const { return sessions_[s]; }
    [[nodiscard]] std::span<const double> lexical_scores() const { return scores_; }
    [[nodiscard]] std::span<const SessionRange> ranges() const { return ranges_; }

    /// Valid until the next lookup.
    [[nodiscard]] std::span<const IndexedEntry> entries_for(std::size_t s) {
        if (sessions_.size() == 1) return entries_;
        const auto& info = sessions_[s];
        const auto& range = ranges_[s];
        entries_ = transcript_of(store_, journal_, info, range.signature, IndexRead::Ranked);
        if (entries_.size() != range.end - range.begin) return {};
        return entries_;
    }

private:
    const SessionStore& store_;
    ExecutionJournal journal_;
    std::vector<SessionInfo> sessions_;
    std::vector<SessionRange> ranges_;
    std::vector<double> scores_;
    std::vector<IndexedEntry> entries_;
};

[[nodiscard]] std::vector<double> semantic_scores(SearchCorpus& corpus,
                                                  const SessionEmbeddings& model,
                                                  std::string_view query) {
    const auto embedding = model.embed(core::utils::Bm25Query::terms_of(query));
    if (embedding.empty()) return {};
    const auto lexical = corpus.lexical_scores();
    std::vector<double> scores(lexical.size());
    std::vector<float> scratch(model.dimensions());
    for (std::size_t s = 0; s < corpus.ranges().size(); ++s) {
        const auto entries = corpus.entries_for(s);
        for (std::size_t i = 0; i < entries.size(); ++i) {
            const auto d = corpus.ranges()[s].begin + i;
            const auto& entry = entries[i];
            if (lexical[d] > 0 || !entry.number || entry.text.starts_with(kToolsEntryPrefix)) continue;
            // Drop the rendered role label in the analyzed text.
            const auto space = entry.terms.find(' ');
            if (space == std::string::npos) continue;
            const auto score = model.similarity(embedding, std::string_view(entry.terms).substr(space + 1), scratch);
            if (score >= kMinCosine) scores[d] = score;
        }
    }
    return scores;
}

} // namespace

SessionSearch::SessionSearch(SessionStore store) : store_(std::move(store)) {}

std::vector<SessionSearchHit> SessionSearch::search(const SessionSearchRequest& request) const {
    const core::utils::Bm25Query query(request.query);
    if (query.empty() || request.limit == 0) return {};

    SearchCorpus corpus(store_, request, query);
    // Within one named conversation every match is eligible.
    const std::size_t per_session = request.session_id.empty() ? kHitsPerSession : request.limit;
    std::vector<SessionSearchHit> hits;
    const auto leading = std::min(request.limit, kLeadingHits);
    const auto extra = std::min(request.limit - leading,
        (std::numeric_limits<std::size_t>::max() - leading * kLeadingSnippetBytes) / kSnippetBytes);
    auto budget = leading * kLeadingSnippetBytes + extra * kSnippetBytes;
    const auto collect = [&](std::span<const double> relevance, bool semantic) {
        const auto first = hits.size();
        for (const auto& match : rank_sessions(relevance, corpus.ranges())) {
            if (hits.size() == request.limit || budget < kMinContextBytes) break;
            const auto s = match.session;
            const auto& info = corpus.session(s);
            const auto shown = static_cast<std::size_t>(
                std::ranges::count(hits, info.session_id, &SessionSearchHit::session_id));
            if (shown >= per_session) continue;
            auto slots = per_session - shown;
            const auto entries = corpus.entries_for(s);
            if (entries.empty()) continue;
            const auto begin = hits.size();
            for (const auto& [score, index] : match.entries) {
                if (!slots || hits.size() == request.limit) break;
                const auto& entry = entries[index];
                if (semantic && already_shown(hits, info.session_id, entry.number)) continue;
                if (budget < kMinContextBytes) break;
                const auto cap = hits.size() < kLeadingHits ? kLeadingSnippetBytes : kSnippetBytes;
                // Allow for a leading and trailing ellipsis on a clipped snippet.
                const auto room = std::min(budget, cap);
                const auto bytes = entry.text.size() > room ? room - 2 * kEllipsisBytes : room;
                auto snippet = query.snippet(entry.text, bytes);
                budget -= snippet.size();
                hits.push_back({
                    .session_id = info.session_id,
                    .title = title_of(info),
                    .last_active_at = info.last_active_at,
                    .message = entry.number,
                    .snippet = std::move(snippet),
                    .current = info.session_id == request.current_session_id,
                    .semantic = semantic,
                });
                --slots;
            }
            attach_exchanges(query, entries, hits, begin);
        }
        fit_exchanges(std::span(hits).subspan(first), budget);
    };
    collect(corpus.lexical_scores(), false);

    // Vector similarity can fill unused slots, but must never displace a
    // lexical hit or its evidence. Skip the entire second pass on full pages.
    if (request.embeddings && hits.size() < request.limit && budget >= kMinContextBytes) {
        const auto scores = semantic_scores(corpus, *request.embeddings, request.query);
        if (!scores.empty()) collect(scores, true);
    }
    return hits;
}

std::expected<SessionScan, std::string> SessionSearch::scan(
    std::string_view session_id, std::string_view literal, std::size_t from, std::size_t limit) const {
    if (!is_session_id(session_id)) return std::unexpected("An 8-hex session_id is required.");
    if (literal.empty() || literal.size() > kSnippetBytes) {
        return std::unexpected(std::format("Use a literal query of 1 to {} bytes.", kSnippetBytes));
    }
    if (!from || !limit) return std::unexpected("Use positive from and max_results.");
    const ExecutionJournal journal{ExecutionJournal::root_in(store_.sessions_dir())};
    const auto entries = transcript_entries(store_, journal, core::utils::str::to_lower_ascii_copy(session_id));
    if (!entries) return std::unexpected("Saved conversation unavailable.");
    SessionScan result;
    if (!entries->empty()) result.total_messages = entries->back().number;
    if (from > 1 && from > result.total_messages) {
        return std::unexpected(std::format("from={} is past the last message ({}).", from, result.total_messages));
    }
    for (const auto& entry : *entries) {
        if (entry.number < from) continue;
        // Match before shortening. Neither the message number nor the role
        // label is part of what was said. Keep tool hints, as in search.
        auto text = transcript_entry_body(entry.text);
        if (const auto label = text.find(": "); label != std::string_view::npos) {
            text.remove_prefix(label + 2);
        }
        const auto at = text.find(literal);
        if (at == std::string_view::npos) continue;
        if (result.matches.size() == limit) {
            result.next_from = entry.number;
            break;
        }
        constexpr std::size_t kContext = 100;
        auto begin = at - std::min(at, kContext);
        auto end = std::min(text.size(), at + literal.size() + kContext);
        while (begin && utf8_continuation(text[begin])) --begin;
        while (end < text.size() && utf8_continuation(text[end])) ++end;
        result.matches.push_back({entry.number, std::format("{}{}{}", begin ? "…" : "",
            text.substr(begin, end - begin), end < text.size() ? "…" : "")});
    }
    return result;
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
            if (!entry.text.starts_with(kUserEntryPrefix)) continue;
            ++listing.prompts;
            const auto text = std::string_view(entry.text).substr(kUserEntryPrefix.size());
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
        if (text.starts_with(kUserEntryPrefix))
            observe_preferences(result, text.substr(kUserEntryPrefix.size()), number);
    };
    const auto index = SessionStore::search_index_path(store_.sessions_dir(), *id);
    if (auto entries = read_index(index, source_signature(file, journal, *id))) {
        for (const auto& entry : *entries) observe(entry.text, entry.number);
    } else {
        const auto history = with_recorded_history(std::move(*saved), journal);
        for (const auto& entry : render_transcript_entries(history))
            observe(transcript_entry_body(entry.text), entry.number);
    }
    return result;
}

} // namespace core::session
