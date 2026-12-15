#include "ToolSearch.hpp"

#include "ToolSchema.hpp"
#include "../utils/StringUtils.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <numeric>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include <simdjson.h>

namespace core::tools {

namespace {

// BM25's usual constants.
constexpr double kTermSaturation = 1.2;
constexpr double kLengthNormalization = 0.75;
// Words that say nothing about what a tool does.
const std::unordered_set<std::string_view> kStopWords{
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "into", "is", "it",
    "its", "of", "on", "or", "that", "the", "this", "to", "with"};

[[nodiscard]] bool is_word_char(char ch) noexcept {
    return std::isalnum(static_cast<unsigned char>(ch)) != 0;
}

/// A word as the index compares it: lowercase, a plain plural folded to its
/// singular ("issues" and "issue" match). Empty for a stop word.
[[nodiscard]] std::string normalized_word(std::string word) {
    std::ranges::transform(word, word.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    if (kStopWords.contains(word)) return {};
    if (word.size() > 3 && word.back() == 's' && !word.ends_with("ss")) word.pop_back();
    return word;
}

/// The words of @p text: runs of letters and digits, also split where a
/// lowercase letter meets an uppercase one (`listIssues`), stop words left out.
void append_words(std::string_view text, std::vector<std::string>& words) {
    std::string word;
    const auto flush = [&] {
        if (auto normalized = normalized_word(std::move(word)); !normalized.empty()) {
            words.push_back(std::move(normalized));
        }
        word.clear();
    };
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char ch = text[i];
        if (!is_word_char(ch)) {
            flush();
            continue;
        }
        if (!word.empty() && std::isupper(static_cast<unsigned char>(ch))
            && std::islower(static_cast<unsigned char>(word.back()))) {
            flush();
        }
        word.push_back(ch);
    }
    flush();
}

/// The descriptions and property names of a JSON Schema, recursively.
void append_schema_words(simdjson::dom::element schema, std::vector<std::string>& words) {
    simdjson::dom::object object;
    if (schema.get(object) != simdjson::SUCCESS) return;
    if (std::string_view description; object["description"].get(description) == simdjson::SUCCESS) {
        append_words(description, words);
    }
    if (simdjson::dom::object properties; object["properties"].get(properties) == simdjson::SUCCESS) {
        for (const auto field : properties) {
            append_words(field.key, words);
            append_schema_words(field.value, words);
        }
    }
    if (simdjson::dom::element items; object["items"].get(items) == simdjson::SUCCESS) {
        append_schema_words(items, words);
    }
    for (const char* variants : {"anyOf", "oneOf"}) {
        if (simdjson::dom::array list; object[variants].get(list) == simdjson::SUCCESS) {
            for (const auto variant : list) append_schema_words(variant, words);
        }
    }
}

/// What a tool is found by: its name, its description, its parameters.
[[nodiscard]] std::vector<std::string> indexed_words(const ToolDefinition& definition) {
    std::vector<std::string> words;
    append_words(definition.name, words);
    append_words(definition.title, words);
    append_words(definition.description, words);
    simdjson::dom::parser parser;
    const simdjson::padded_string input_schema(schema::canonical_input_schema(definition));
    if (simdjson::dom::element root; parser.parse(input_schema).get(root) == simdjson::SUCCESS) {
        append_schema_words(root, words);
    }
    return words;
}

} // namespace

std::vector<const core::llm::Tool*> search_tools(std::span<const core::llm::Tool> candidates,
                                                 std::string_view query,
                                                 std::size_t limit) {
    std::vector<std::string> query_words;
    append_words(query, query_words);
    std::ranges::sort(query_words);
    query_words.erase(std::ranges::unique(query_words).begin(), query_words.end());
    if (candidates.empty() || limit == 0) return {};

    // Term frequencies per tool, and how many tools mention each term.
    std::vector<std::unordered_map<std::string, std::size_t>> frequencies(candidates.size());
    std::vector<std::size_t> lengths(candidates.size());
    std::unordered_map<std::string, std::size_t> document_frequency;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const auto words = indexed_words(candidates[i].function);
        lengths[i] = words.size();
        for (const auto& word : words) ++frequencies[i][word];
        for (const auto& [word, _] : frequencies[i]) ++document_frequency[word];
    }
    const double count = static_cast<double>(candidates.size());
    const double average_length = std::max(
        1.0, static_cast<double>(std::accumulate(lengths.begin(), lengths.end(), std::size_t{0})) / count);

    std::vector<std::pair<double, std::size_t>> ranked;
    const auto exact_name = core::utils::str::trim_ascii_view(query);
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        double score = 0;
        for (const auto& word : query_words) {
            const auto found = frequencies[i].find(word);
            if (found == frequencies[i].end()) continue;
            const double df = static_cast<double>(document_frequency[word]);
            const double idf = std::log((count - df + 0.5) / (df + 0.5) + 1.0);
            const double tf = static_cast<double>(found->second);
            score += idf * tf * (kTermSaturation + 1)
                / (tf + kTermSaturation
                       * (1 - kLengthNormalization
                          + kLengthNormalization * static_cast<double>(lengths[i]) / average_length));
        }
        // The exact name is the strongest match there is.
        if (!exact_name.empty() && candidates[i].function.name == exact_name) score += 1'000'000;
        if (score > 0) ranked.emplace_back(score, i);
    }
    // Best first; ties keep the candidates' order.
    std::ranges::stable_sort(ranked, [](const auto& left, const auto& right) {
        return left.first > right.first;
    });
    std::vector<const core::llm::Tool*> matches;
    for (const auto& [_, index] : ranked) {
        if (matches.size() == limit) break;
        matches.push_back(&candidates[index]);
    }
    return matches;
}

ToolSearchRequest ToolSearchRequest::parse(std::string_view arguments) {
    ToolSearchRequest request;
    simdjson::dom::parser parser;
    const simdjson::padded_string padded(arguments);
    simdjson::dom::object object;
    if (parser.parse(padded).get(object) != simdjson::SUCCESS) return request;
    if (std::string_view query; object["query"].get(query) == simdjson::SUCCESS) request.query = query;
    // A number, integral or not, as JSON Schema `number` allows; no search
    // returns more tools than a catalog holds.
    constexpr double kMaxLimit = 1'000;
    if (double limit = 0; object["limit"].get(limit) == simdjson::SUCCESS && limit >= 1) {
        request.limit = static_cast<std::size_t>(std::min(limit, kMaxLimit));
    }
    return request;
}

} // namespace core::tools
