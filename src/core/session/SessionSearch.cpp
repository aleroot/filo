#include "SessionSearch.hpp"

#include "ExecutionJournal.hpp"
#include "SessionDigest.hpp"
#include "SessionHistory.hpp"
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
#include <optional>
#include <system_error>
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

struct IndexedEntry {
    std::size_t number = 0;
    std::string text;
    /// Bm25Query::terms_of(text), kept so a search does not analyze the whole
    /// history again.
    std::string terms;
};

/// What the index of one conversation was built from: its file and both
/// journal files, by size and modification time. Any append changes it.
[[nodiscard]] std::string source_signature(const fs::path& session_file,
                                           const ExecutionJournal& journal,
                                           std::string_view id) {
    std::string signature;
    for (const auto& path : {session_file, journal.legacy_path_for(id), journal.path_for(id)}) {
        std::error_code ec;
        const auto size = fs::file_size(path, ec);
        if (ec) {
            signature += "-;";
            continue;
        }
        const auto modified = fs::last_write_time(path, ec);
        signature += std::format("{}@{};", size, ec ? 0 : modified.time_since_epoch().count());
    }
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
    const auto bytes = core::utils::read_file(path);
    if (!bytes) return std::nullopt;
    std::string_view rest = *bytes;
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

[[nodiscard]] std::string title_of(const SessionInfo& info) {
    auto title = core::utils::str::collapse_ascii_whitespace_copy(
        info.name.empty() ? info.preview : info.name);
    if (title.size() > kMaxTitleBytes) {
        std::size_t cut = kMaxTitleBytes;
        while (cut > 0 && (static_cast<unsigned char>(title[cut]) & 0xC0U) == 0x80U) --cut;
        title.resize(cut);
        title += "…";
    }
    return title.empty() ? std::string("(untitled)") : title;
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
        const bool wanted = !wanted_id.empty()
            ? info.session_id == wanted_id
            : request.project_dir.empty()
                || (!info.working_dir.empty()
                    && SessionStore::working_dirs_match(info.working_dir, request.project_dir));
        if (wanted) sessions.push_back(std::move(info));
    }

    // Every entry of every searched conversation is one BM25 document, so IDF
    // reflects how common a term is across this project's whole history.
    std::vector<std::vector<IndexedEntry>> transcripts;
    transcripts.reserve(sessions.size());
    for (const auto& info : sessions) {
        const auto index_path = SessionStore::search_index_path(store_.sessions_dir(), info.session_id);
        const auto signature = source_signature(info.path, journal, info.session_id);
        auto entries = index_path.empty() ? std::nullopt : read_index(index_path, signature);
        if (!entries) {
            entries = build_entries(store_, journal, info.session_id);
            if (entries && !index_path.empty()) write_index(index_path, signature, *entries);
        }
        transcripts.push_back(entries ? std::move(*entries) : std::vector<IndexedEntry>{});
    }

    std::vector<std::string_view> documents;
    std::vector<std::pair<std::size_t, std::size_t>> owners;  // (session, entry)
    for (std::size_t s = 0; s < transcripts.size(); ++s) {
        for (std::size_t e = 0; e < transcripts[s].size(); ++e) {
            documents.emplace_back(transcripts[s][e].terms);
            owners.emplace_back(s, e);
        }
    }
    const auto scores = query.score_terms(documents);

    // Per conversation: its matching entries, best first.
    std::vector<std::vector<std::pair<double, std::size_t>>> matches(sessions.size());
    for (std::size_t d = 0; d < scores.size(); ++d) {
        if (scores[d] > 0.0) matches[owners[d].first].emplace_back(scores[d], owners[d].second);
    }
    std::vector<std::pair<double, std::size_t>> ranked;  // (aggregate, session)
    for (std::size_t s = 0; s < matches.size(); ++s) {
        auto& found = matches[s];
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
        const auto& info = sessions[s];
        for (std::size_t i = 0; i < std::min(per_session, matches[s].size()); ++i) {
            if (hits.size() == request.limit) return hits;
            const auto& entry = transcripts[s][matches[s][i].second];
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

} // namespace core::session
