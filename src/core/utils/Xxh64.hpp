#pragma once

#include <cstdint>
#include <string_view>

namespace core::utils {

/// XXH64, the 64-bit xxHash of Yann Collet (BSD-2-Clause algorithm,
/// implemented here from its specification). A non-cryptographic hash for
/// noticing that bytes changed: it reads several gigabytes a second, where
/// SHA-256 or a byte-wise FNV spends tens of milliseconds on a conversation
/// that carries images. Never use it where an adversary chooses the input.
[[nodiscard]] std::uint64_t xxh64(std::string_view data, std::uint64_t seed = 0) noexcept;

} // namespace core::utils
