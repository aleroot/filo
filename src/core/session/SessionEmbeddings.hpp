#pragma once

#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace core::session {

/// Immutable local word vectors in word2vec text format: a "<words> <dim>"
/// header, then one word and its space-separated coordinates per line. The
/// file must be a regular file of at most 256 MiB, 500,000 words, 2,048
/// dimensions and 32 Mi coordinates. Both inputs to similarity use the same
/// normalized words as the session search index.
class SessionEmbeddings {
public:
    [[nodiscard]] static std::expected<SessionEmbeddings, std::string> load(
        const std::filesystem::path& path);

    [[nodiscard]] std::size_t dimensions() const noexcept { return dimensions_; }

    /// Unit vector of the mean of the known words, empty without a direction.
    [[nodiscard]] std::vector<float> embed(std::string_view terms) const;

    /// Cosine of the unit vector @p query against the mean vector of @p terms.
    /// @p query must be a unit vector of dimensions() floats (as embed()
    /// returns). @p scratch holds dimensions() floats, reused across calls so
    /// a scan of many entries allocates nothing per entry.
    [[nodiscard]] double similarity(std::span<const float> query, std::string_view terms,
                                    std::span<float> scratch) const;

private:
    /// Normalized mean of the known words into @p out; false (and zeroed)
    /// when no word has a vector.
    bool embed_into(std::string_view terms, std::span<float> out) const;

    struct Hash {
        using is_transparent = void;
        [[nodiscard]] std::size_t operator()(std::string_view value) const noexcept {
            return std::hash<std::string_view>{}(value);
        }
    };
    std::size_t dimensions_ = 0;
    std::unordered_map<std::string, std::size_t, Hash, std::equal_to<>> offsets_;
    std::vector<float> values_;
};

} // namespace core::session
