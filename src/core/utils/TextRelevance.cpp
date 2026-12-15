#include "TextRelevance.hpp"

#include "uni_algo/case.h"
#include "uni_algo/norm.h"
#include "uni_algo/ranges_word.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <utility>

namespace core::utils {
namespace {

/**
 * BM25's two shape parameters, at the values Lucene and Elasticsearch ship as
 * their defaults (Robertson and Spark-Jones; Xapian uses k1 = 1, b = 0.5).
 *
 * b is the one that matters: Filo's documents run from a one-line preference
 * to a 6 KB investigation, and without length normalisation the long ones win
 * simply by containing more words. Measured on 323 recorded turns, b = 0.75
 * cut the correlation between a memory's length and how often it is recalled
 * (Spearman +0.118, against +0.178 for a plain IDF sum) at no cost in recall,
 * so the standard value is kept rather than a tuned one.
 */
constexpr double kBm25K1 = 1.2;
constexpr double kBm25B = 0.75;

[[nodiscard]] std::string fold(std::string_view text) {
    return una::cases::to_casefold_utf8(una::norm::to_nfc_utf8(text));
}

[[nodiscard]] bool continuation_byte(char c) noexcept {
    return (static_cast<unsigned char>(c) & 0xC0U) == 0x80U;
}

[[nodiscard]] bool ascii_space(char c) noexcept {
    return c == ' ' || c == '\n' || c == '\t' || c == '\r' || c == '\f' || c == '\v';
}

} // namespace

Bm25Query::Bm25Query(std::string_view query) {
    const std::string folded = fold(query);
    for (const std::string_view word : folded | una::views::word_only::utf8) {
        terms_.emplace(word);
    }
}

std::string Bm25Query::terms_of(std::string_view text) {
    const std::string folded = fold(text);
    std::string terms;
    terms.reserve(folded.size());
    for (const std::string_view word : folded | una::views::word_only::utf8) {
        if (!terms.empty()) terms += ' ';
        terms += word;
    }
    return terms;
}

std::vector<double> Bm25Query::score(std::span<const std::string_view> documents) const {
    if (terms_.empty()) return std::vector<double>(documents.size(), 0.0);
    Corpus corpus(*this);
    for (const auto document : documents) corpus.add_terms(terms_of(document));
    return corpus.scores();
}

std::vector<double> Bm25Query::score_terms(std::span<const std::string_view> analyzed) const {
    if (terms_.empty()) return std::vector<double>(analyzed.size(), 0.0);
    Corpus corpus(*this);
    for (const auto document : analyzed) corpus.add_terms(document);
    return corpus.scores();
}

Bm25Query::Corpus::Corpus(const Bm25Query& query) : document_frequency_(query.terms_.size()) {
    for (const auto& term : query.terms_) ids_.emplace(term, ids_.size());
}

void Bm25Query::Corpus::add_terms(std::string_view rest) {
    const auto begin = counts_.size();
    std::size_t length = 0;
    while (!rest.empty()) {
        const auto space = rest.find(' ');
        const auto word = rest.substr(0, space);
        rest = space == std::string_view::npos ? std::string_view{} : rest.substr(space + 1);
        if (word.empty()) continue;
        ++length;
        const auto term = ids_.find(word);
        if (term == ids_.end()) continue;
        const auto id = term->second;
        auto at = begin;
        while (at < counts_.size() && counts_[at].first != id) ++at;
        if (at == counts_.size()) {
            counts_.emplace_back(id, 1);
            ++document_frequency_[id];
        } else {
            ++counts_[at].second;
        }
    }
    total_length_ += length;
    documents_.push_back({length, counts_.size()});
}

std::vector<double> Bm25Query::Corpus::scores() const {
    std::vector<double> scores(size(), 0.0);
    const double population = static_cast<double>(size());
    const double average_length = total_length_ > 0
        ? static_cast<double>(total_length_) / population
        : 1.0;
    std::size_t at = 0;
    for (std::size_t i = 0; i < size(); ++i) {
        const double length_penalty = 1.0 - kBm25B
            + kBm25B * (static_cast<double>(documents_[i].length) / average_length);
        while (at < documents_[i].counts_end) {
            const auto [term, frequency] = counts_[at++];
            const double df = static_cast<double>(document_frequency_[term]);
            const double idf = std::log(1.0 + (population - df + 0.5) / (df + 0.5));
            const double f = static_cast<double>(frequency);
            scores[i] += idf * (f * (kBm25K1 + 1.0)) / (f + kBm25K1 * length_penalty);
        }
    }
    return scores;
}

std::string Bm25Query::snippet(std::string_view text, std::size_t max_bytes) const {
    struct Match {
        std::size_t offset;
        std::string term;
    };
    std::vector<Match> matches;
    if (!terms_.empty()) {
        for (const std::string_view word : text | una::views::word_only::utf8) {
            auto folded = fold(word);
            if (terms_.contains(folded)) {
                matches.push_back({static_cast<std::size_t>(word.data() - text.data()),
                                   std::move(folded)});
            }
        }
    }

    // The window holding the most distinct terms; it opens a little before its
    // first match so the term is read in context.
    const std::size_t lead = max_bytes / 4;
    std::size_t begin = 0;
    std::size_t best = 0;
    for (std::size_t i = 0; i < matches.size(); ++i) {
        const std::size_t start = matches[i].offset > lead ? matches[i].offset - lead : 0;
        std::unordered_set<std::string_view> distinct;
        for (std::size_t j = i; j < matches.size() && matches[j].offset < start + max_bytes; ++j) {
            distinct.insert(matches[j].term);
        }
        if (distinct.size() > best) {
            best = distinct.size();
            begin = start;
        }
    }
    std::size_t end = std::min(text.size(), begin + max_bytes);
    if (end - begin < max_bytes && begin > 0) {
        begin = end > max_bytes ? end - max_bytes : 0;  // Fill the window near the end.
    }
    while (begin > 0 && begin < end && continuation_byte(text[begin])) ++begin;
    while (end < text.size() && continuation_byte(text[end])) --end;

    std::string out;
    out.reserve(end - begin + 8);
    if (begin > 0) out += "…";
    bool space = false;
    for (std::size_t i = begin; i < end; ++i) {
        if (ascii_space(text[i])) {
            space = true;
            continue;
        }
        if (space && !out.empty() && out != "…") out += ' ';
        space = false;
        out += text[i];
    }
    if (end < text.size()) out += "…";
    return out;
}

} // namespace core::utils
