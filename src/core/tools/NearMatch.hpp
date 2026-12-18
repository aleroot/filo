#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace core::tools::detail {

/// The lines of a file closest to a text an edit did not find.
struct FuzzyMatch {
    double similarity;
    std::size_t start_line; // 1-based
    std::size_t end_line;
    std::string text;
};

/// The window of as many lines as @p search_text that is most similar to it
/// (difflib's ratio), when that similarity reaches @p threshold. Used only to
/// explain a miss: an edit never applies a near match.
[[nodiscard]] std::optional<FuzzyMatch> find_fuzzy_match(
    std::string_view content,
    std::string_view search_text,
    double threshold = 0.85);

/// "Closest match (N% similarity) at lines a–b:\n<text>\n", the hint an edit
/// gives a model whose text it did not find.
[[nodiscard]] std::string describe_closest_match(const FuzzyMatch& match);

} // namespace core::tools::detail
