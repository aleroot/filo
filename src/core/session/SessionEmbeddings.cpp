#include "SessionEmbeddings.hpp"

#include "../utils/InterprocessFile.hpp"
#include "../utils/StringUtils.hpp"
#include "../utils/TextRelevance.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <numeric>

namespace core::session {
namespace {

bool normalize(std::span<float> vector) {
    double sum = 0;
    for (float v : vector) sum += static_cast<double>(v) * v;
    if (!std::isfinite(sum) || sum == 0) return false;
    const auto length = std::sqrt(sum);
    for (auto& v : vector) v = static_cast<float>(v / length);
    return true;
}

std::string_view take(std::string_view& text, char delimiter) {
    const auto pos = text.find(delimiter);
    const auto token = text.substr(0, pos);
    text.remove_prefix(pos == text.npos ? text.size() : pos + 1);
    return token;
}

bool number(std::string_view& line, auto& value) {
    while (line.starts_with(' ')) line.remove_prefix(1);
    const auto token = take(line, ' ');
    if (token.empty()) return false;
    const auto end = token.data() + token.size();
    const auto parsed = std::from_chars(token.data(), end, value);
    return parsed.ec == std::errc{} && parsed.ptr == end;
}

} // namespace

std::expected<SessionEmbeddings, std::string> SessionEmbeddings::load(
    const std::filesystem::path& path) {
    using core::utils::str::trim_ascii_view;
    constexpr std::size_t kMaxFile = 256 * 1024 * 1024;
    constexpr std::size_t kMaxValues = 32 * 1024 * 1024;
    auto file = core::utils::read_regular_file(path, kMaxFile);
    if (!file || !file->permissions) return std::unexpected("Cannot read local word vectors.");
    std::string_view text = file->bytes;
    auto header = trim_ascii_view(take(text, '\n'));
    std::size_t rows = 0;
    SessionEmbeddings model;
    auto& dimensions = model.dimensions_;
    if (!number(header, rows) || !number(header, dimensions) || !header.empty()
        || !rows || !dimensions || rows > 500'000 || dimensions > 2048
        || rows > kMaxValues / dimensions || rows * dimensions > text.size() / 2) {
        return std::unexpected("Invalid or oversized word2vec header.");
    }
    model.values_.resize(rows * dimensions);
    for (std::size_t i = 0; i < rows; ++i) {
        auto line = trim_ascii_view(take(text, '\n'));
        const auto word = take(line, ' ');
        if (word.size() > 1024) return std::unexpected("Oversized word in vector file.");
        const auto term = core::utils::Bm25Query::terms_of(word);
        auto row = std::span(model.values_).subspan(i * dimensions, dimensions);
        for (auto& value : row) {
            if (!number(line, value)) return std::unexpected("Invalid word vector.");
        }
        if (!line.empty() || !normalize(row)) return std::unexpected("Invalid word vector.");
        // Punctuation and compounds that split into multiple index terms
        // cannot be looked up as individual words.
        if (!term.empty() && !term.contains(' ')) model.offsets_.try_emplace(term, i * dimensions);
    }
    if (!trim_ascii_view(text).empty() || model.offsets_.empty()) {
        return std::unexpected("Unexpected or empty word vector vocabulary.");
    }
    return model;
}

bool SessionEmbeddings::embed_into(std::string_view terms, std::span<float> out) const {
    std::ranges::fill(out, 0.0f);
    while (!terms.empty()) {
        const auto word = take(terms, ' ');
        const auto it = offsets_.find(word);
        if (it == offsets_.end()) continue;
        for (std::size_t i = 0; i < out.size(); ++i) out[i] += values_[it->second + i];
    }
    if (normalize(out)) return true;
    std::ranges::fill(out, 0.0f);
    return false;
}

std::vector<float> SessionEmbeddings::embed(std::string_view terms) const {
    std::vector<float> mean(dimensions_);
    if (!embed_into(terms, mean)) mean.clear();
    return mean;
}

double SessionEmbeddings::similarity(std::span<const float> query, std::string_view terms,
                                     std::span<float> scratch) const {
    if (query.empty() || query.size() != dimensions_ || scratch.size() != dimensions_) return 0;
    embed_into(terms, scratch);
    return std::inner_product(scratch.begin(), scratch.end(), query.begin(), 0.0);
}

} // namespace core::session
