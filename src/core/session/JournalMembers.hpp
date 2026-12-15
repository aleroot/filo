#pragma once

// ---------------------------------------------------------------------------
// One execution journal record as one gzip member (RFC 1952), so a journal is
// a plain multi-member gzip file: `gzip -dc journal.jsonl.gz` prints its JSON
// lines. Each member carries its own total length in a header extra field
// (subfield 'F','j'; the same idea as BGZF's 'B','C'), so the members of a
// file can be walked by reading headers alone, and its CRC-32 lets a damaged
// one be told from an intact one.
//
// Member layout, little endian:
//   1F 8B 08 04 | MTIME 0 | XFL 0 | OS FF | XLEN 8 | 'F' 'j' | 04 00 | LENGTH
//   raw deflate data | CRC-32 of the record | record size mod 2^32
// LENGTH is the size of the whole member, header and trailer included.
// ---------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::session::journal_members {

inline constexpr std::size_t kHeaderBytes = 20;
inline constexpr std::size_t kTrailerBytes = 8;
inline constexpr std::size_t kMinMemberBytes = kHeaderBytes + kTrailerBytes;
/// The largest record written or read back; far above any real one.
inline constexpr std::size_t kMaxRecordBytes = std::size_t{1} << 30;

/// The member holding @p record. Fails for a record over kMaxRecordBytes.
[[nodiscard]] std::expected<std::string, std::string> encode(std::string_view record);

/// What the bytes at a position are, judged from its first kHeaderBytes.
enum class Header {
    Complete,  ///< A whole, well-formed header: `length` is the member's size.
    Partial,   ///< Fewer than kHeaderBytes, all of them a member's header start.
    Foreign,   ///< Not the start of a member.
};
struct Probe {
    Header kind = Header::Foreign;
    std::uint64_t length = 0;
};
/// @p bytes start where a member may start; only the first kHeaderBytes count.
[[nodiscard]] Probe probe(std::string_view bytes) noexcept;

/// The record in @p member, which must be exactly one member: its header,
/// deflate data, CRC-32 and size are all checked. Never throws for bad input.
[[nodiscard]] std::optional<std::string> decode(std::string_view member);

/// Where the next intact member starts in @p bytes at or after @p from, or
/// npos. Used to step over damage.
[[nodiscard]] std::size_t find_intact(std::string_view bytes, std::size_t from);

/// Consume through the next intact member, skipping damage. Leave an
/// incomplete candidate in bytes only if it can fit in the unread file tail.
/// At EOF pass zero for unread, so a torn member cannot hide later records.
[[nodiscard]] std::optional<std::string> next_record(std::string_view& bytes,
                                                      std::uint64_t unread,
                                                      std::size_t& skipped);

/// Every intact record in @p bytes, in order. Damaged or foreign bytes are
/// stepped over and their size added to @p skipped_bytes, when given.
[[nodiscard]] std::vector<std::string> decode_all(std::string_view bytes,
                                                  std::size_t* skipped_bytes = nullptr);

} // namespace core::session::journal_members
