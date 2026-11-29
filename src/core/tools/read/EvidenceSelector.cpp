#include "EvidenceSelector.hpp"
#include "../../utils/StringUtils.hpp"
#include "../../utils/AsciiUtils.hpp"
#include <algorithm>
#include <functional>
#include <cstdint>
#include <cmath>
#include <array>
#include <format>

namespace core::tools::read {
namespace {
// Question words that name no code. Anything left is weighted by rarity, so
// a word common in the source costs little even when it is not listed here.
constexpr std::array<std::string_view, 24> kStopWords{
    "the", "what", "does", "how", "and", "are", "this", "that", "which", "when",
    "where", "why", "with", "from", "for", "into", "its", "list", "every", "exactly",
    "file", "code", "there", "these"};
std::vector<std::string> keywords(std::string_view question) {
    std::vector<std::string> terms;
    std::string word;
    auto flush = [&] {
        if (word.size() >= 3 && terms.size() < 16 && std::ranges::find(terms, word) == terms.end()
            && !std::ranges::contains(kStopWords, std::string_view(word))) terms.push_back(word);
        word.clear();
    };
    for (const unsigned char c : question) {
        if (core::utils::ascii::is_alnum(c) || c == '_')
            word += core::utils::ascii::to_lower(static_cast<char>(c));
        else flush();
    }
    flush();
    return terms;
}
} // namespace
Evidence select_evidence(std::span<const Resource> sources, std::string_view question, std::size_t budget) {
    Evidence evidence;
    if (sources.empty()) return evidence;
    const auto terms = keywords(question);
    const auto share = budget / sources.size();
    for (std::size_t i = 0; i < sources.size(); ++i) {
        const auto& source = sources[i];
        const auto entries = lines(source.text);
        std::vector<std::size_t> selected;
        std::vector<bool> included(entries.size(), false);
        std::string header = std::format("Source {} ({}, path={}):\n", i + 1, source.kind, bounded_prefix(source.uri, 1024));
        std::size_t used = header.size() + 64;
        auto add = [&](std::size_t line) {
            if (line >= entries.size() || included[line]) return;
            const auto bytes = entries[line].size() + 24; // room for line number and delimiter
            if (used + bytes > share) return;
            used += bytes;
            selected.push_back(line + 1);
            included[line] = true;
        };
        // A small head gives context. Then hits are ranked by the rarity of the
        // question terms they contain (inverse line frequency): a term on most
        // lines says little, one on three lines says where to look. Each hit
        // brings a window of surrounding lines, because the answer is usually
        // the code around a matching name, not the matching line alone.
        for (std::size_t line = 0; line < std::min<std::size_t>(8, entries.size()); ++line) add(line);
        std::vector<std::uint32_t> masks(entries.size(), 0);  // terms.size() <= 16
        std::vector<std::size_t> frequency(terms.size(), 0);
        // Lowercase each line once rather than once per term: this scan covers
        // up to 2 MiB of source against up to 16 terms.
        std::string lowered;
        for (std::size_t line = 8; !terms.empty() && line < entries.size(); ++line) {
            lowered.assign(entries[line]);
            std::ranges::transform(lowered, lowered.begin(), [](unsigned char c) {
                return core::utils::ascii::to_lower(static_cast<char>(c));
            });
            for (std::size_t t = 0; t < terms.size(); ++t) {
                if (lowered.find(terms[t]) == std::string::npos) continue;
                masks[line] |= 1u << t;
                ++frequency[t];
            }
        }
        std::vector<double> weight(terms.size());
        for (std::size_t t = 0; t < terms.size(); ++t)
            weight[t] = std::log((static_cast<double>(entries.size()) + 1.0) / (static_cast<double>(frequency[t]) + 1.0));
        struct Candidate { std::size_t line; double score; };
        std::vector<Candidate> hits;
        for (std::size_t line = 8; line < entries.size(); ++line) {
            if (!masks[line]) continue;
            double score = 0;
            for (std::size_t t = 0; t < terms.size(); ++t)
                if (masks[line] & (1u << t)) score += weight[t];
            hits.push_back({line, score});
        }
        std::ranges::stable_sort(hits, std::ranges::greater{}, &Candidate::score);
        // Hits may take most of the share; the remainder keeps file order.
        constexpr std::size_t kBefore = 4, kAfter = 8;
        const auto hit_budget = share - share / 5;
        for (const auto& hit : hits) {
            if (used >= hit_budget) break;
            add(hit.line);
            for (std::size_t d = 1; d <= kAfter; ++d) add(hit.line + d);
            for (std::size_t d = 1; d <= kBefore && d <= hit.line; ++d) add(hit.line - d);
        }
        // Small sources fit in full. Larger ones fill unused capacity in order.
        for (std::size_t line = 8; line < entries.size() && used + 24 < share; ++line) add(line);
        std::ranges::sort(selected);
        evidence.text += header;
        for (auto line : selected) evidence.text += std::format("{}: {}\n", line, entries[line - 1]);
        evidence.text += "[End source; gaps are omitted and have not been analyzed]\n";
        evidence.partial |= source.truncated || selected.size() != entries.size();
        evidence.supplied_lines.push_back(std::move(selected));
    }
    return evidence;
}
} // namespace core::tools::read
