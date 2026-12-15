#include "Xxh64.hpp"

#include <bit>
#include <cstring>

namespace core::utils {
namespace {

constexpr std::uint64_t kPrime1 = 0x9E3779B185EBCA87ULL;
constexpr std::uint64_t kPrime2 = 0xC2B2AE3D27D4EB4FULL;
constexpr std::uint64_t kPrime3 = 0x165667B19E3779F9ULL;
constexpr std::uint64_t kPrime4 = 0x85EBCA77C2B2AE63ULL;
constexpr std::uint64_t kPrime5 = 0x27D4EB2F165667C5ULL;

[[nodiscard]] std::uint64_t read64(const unsigned char* bytes) noexcept {
    std::uint64_t value;
    std::memcpy(&value, bytes, sizeof(value));
    if constexpr (std::endian::native == std::endian::big) value = std::byteswap(value);
    return value;
}

[[nodiscard]] std::uint32_t read32(const unsigned char* bytes) noexcept {
    std::uint32_t value;
    std::memcpy(&value, bytes, sizeof(value));
    if constexpr (std::endian::native == std::endian::big) value = std::byteswap(value);
    return value;
}

[[nodiscard]] std::uint64_t round(std::uint64_t accumulator, std::uint64_t input) noexcept {
    accumulator += input * kPrime2;
    return std::rotl(accumulator, 31) * kPrime1;
}

[[nodiscard]] std::uint64_t merge_round(std::uint64_t hash, std::uint64_t lane) noexcept {
    hash ^= round(0, lane);
    return hash * kPrime1 + kPrime4;
}

} // namespace

std::uint64_t xxh64(std::string_view data, std::uint64_t seed) noexcept {
    const auto* at = reinterpret_cast<const unsigned char*>(data.data());
    const auto* const end = at + data.size();
    std::uint64_t hash;

    if (data.size() >= 32) {
        std::uint64_t lane1 = seed + kPrime1 + kPrime2;
        std::uint64_t lane2 = seed + kPrime2;
        std::uint64_t lane3 = seed;
        std::uint64_t lane4 = seed - kPrime1;
        do {
            lane1 = round(lane1, read64(at));
            lane2 = round(lane2, read64(at + 8));
            lane3 = round(lane3, read64(at + 16));
            lane4 = round(lane4, read64(at + 24));
            at += 32;
        } while (end - at >= 32);
        hash = std::rotl(lane1, 1) + std::rotl(lane2, 7) + std::rotl(lane3, 12) + std::rotl(lane4, 18);
        hash = merge_round(hash, lane1);
        hash = merge_round(hash, lane2);
        hash = merge_round(hash, lane3);
        hash = merge_round(hash, lane4);
    } else {
        hash = seed + kPrime5;
    }

    hash += static_cast<std::uint64_t>(data.size());
    for (; end - at >= 8; at += 8) {
        hash ^= round(0, read64(at));
        hash = std::rotl(hash, 27) * kPrime1 + kPrime4;
    }
    if (end - at >= 4) {
        hash ^= static_cast<std::uint64_t>(read32(at)) * kPrime1;
        hash = std::rotl(hash, 23) * kPrime2 + kPrime3;
        at += 4;
    }
    for (; at < end; ++at) {
        hash ^= static_cast<std::uint64_t>(*at) * kPrime5;
        hash = std::rotl(hash, 11) * kPrime1;
    }

    hash ^= hash >> 33;
    hash *= kPrime2;
    hash ^= hash >> 29;
    hash *= kPrime3;
    hash ^= hash >> 32;
    return hash;
}

} // namespace core::utils
