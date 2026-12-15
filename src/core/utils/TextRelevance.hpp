#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace core::utils {

/**
 * Okapi BM25 for one query against a set of documents, with the analyzer that
 * Filo's lexical recall shares (semantic memories, saved conversations).
 *
 * Analyzer: NFC (an accented letter matches whichever composed form it was
 * typed in), case folding (an identifier matches prose that names it), then
 * UAX #29 word boundaries (so `load_for_prompt` stays one term while
 * punctuation and spaces are dropped). There is deliberately no stopword list
 * and no minimum term length: a hand written English list would silently drop
 * Italian words and code identifiers, and BM25's IDF already scores a term
 * that appears in every document near zero. Elasticsearch's standard analyzer
 * ships with its stop filter disabled for the same reason.
 *
 * Ranking is lexical and deterministic: no model call, no I/O.
 */
class Bm25Query {
public:
    class Corpus;

    explicit Bm25Query(std::string_view query);

    /// True when the query has no term, so every score would be zero.
    [[nodiscard]] bool empty() const noexcept { return terms_.empty(); }

    /// One score per document, in order; 0 means no query term occurs in it.
    /// IDF and the average length are taken over @p documents, so a score is
    /// only comparable with scores from the same call.
    [[nodiscard]] std::vector<double> score(std::span<const std::string_view> documents) const;

    /// The analyzer's terms of @p text, separated by single spaces. A caller
    /// that searches the same documents many times analyzes them once with
    /// this and scores them with score_terms: analysis (normalisation, case
    /// folding, word segmentation) is nearly all the cost of scoring.
    [[nodiscard]] static std::string terms_of(std::string_view text);

    /// score() for documents already analyzed by terms_of.
    [[nodiscard]] std::vector<double> score_terms(std::span<const std::string_view> analyzed) const;

    /// The part of @p text, at most about @p max_bytes long and cut on UTF-8
    /// boundaries, that holds the most distinct query terms; whitespace is
    /// collapsed and a cut is marked with "…". The opening of @p text when no
    /// term occurs.
    [[nodiscard]] std::string snippet(std::string_view text, std::size_t max_bytes) const;

private:
    struct Hash {
        using is_transparent = void;
        [[nodiscard]] std::size_t operator()(std::string_view value) const noexcept {
            return std::hash<std::string_view>{}(value);
        }
    };
    std::unordered_set<std::string, Hash, std::equal_to<>> terms_;
};

/// Collect BM25 statistics one document at a time. Input text can be
/// discarded immediately. A single flat list stores only matching terms.
class Bm25Query::Corpus {
public:
    explicit Corpus(const Bm25Query& query);
    void add_terms(std::string_view analyzed);
    [[nodiscard]] std::size_t size() const noexcept { return documents_.size(); }
    [[nodiscard]] std::vector<double> scores() const;

private:
    struct Document {
        std::size_t length;
        std::size_t counts_end;
    };
    std::unordered_map<std::string, std::size_t, Hash, std::equal_to<>> ids_;
    std::vector<std::size_t> document_frequency_;
    std::vector<std::pair<std::size_t, std::size_t>> counts_;
    std::vector<Document> documents_;
    std::size_t total_length_ = 0;
};

} // namespace core::utils
