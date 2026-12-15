#include <catch2/catch_test_macros.hpp>

#include "core/utils/Xxh64.hpp"

#include <string>

using core::utils::xxh64;

// Expected values come from the reference implementation (xxhash.h 0.8.3).
TEST_CASE("XXH64 matches the reference implementation", "[utils][xxh64]") {
    CHECK(xxh64("") == 0xef46db3751d8e999ULL);
    CHECK(xxh64("a") == 0xd24ec4f1a98c6e5bULL);
    CHECK(xxh64("abc") == 0x44bc2cf5ad770999ULL);
    CHECK(xxh64("The quick brown fox jumps over the lazy dog") == 0x0b242d361fda71bcULL);
    CHECK(xxh64("", 7) == 0x95f0626f6f0a4409ULL);
    CHECK(xxh64("abc", 7) == 0x9e755206156676d7ULL);
    CHECK(xxh64("The quick brown fox jumps over the lazy dog", 7) == 0x73229526fb86a735ULL);

    // 100 bytes: three 32-byte stripes, then the 8-byte and 4-byte tails.
    std::string pattern;
    for (int i = 0; i < 100; ++i) pattern.push_back(static_cast<char>(i * 31 + 7));
    CHECK(xxh64(pattern) == 0xefa0ad2d3e70c151ULL);
    CHECK(xxh64(pattern, 0x9E3779B97F4A7C15ULL) == 0xbc7ab33be7528c18ULL);
}

TEST_CASE("XXH64 sees a change anywhere in a long input", "[utils][xxh64]") {
    std::string data(4096 + 13, 'x');
    const auto original = xxh64(data);
    for (const std::size_t at : {std::size_t{0}, std::size_t{31}, std::size_t{2048}, data.size() - 1}) {
        auto changed = data;
        changed[at] = 'y';
        CHECK(xxh64(changed) != original);
    }
    CHECK(xxh64(std::string_view(data).substr(0, data.size() - 1)) != original);
}
