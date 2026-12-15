#include "JournalMembers.hpp"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <format>
#include <limits>

namespace core::session::journal_members {
namespace {

/// The header bytes every member shares; the 4-byte LENGTH follows.
constexpr std::array<unsigned char, 16> kFixedHeader = {
    0x1f, 0x8b,              // gzip magic
    0x08,                    // CM: deflate
    0x04,                    // FLG: FEXTRA only
    0x00, 0x00, 0x00, 0x00,  // MTIME: none, so equal records encode equally
    0x00,                    // XFL
    0xff,                    // OS: unknown
    0x08, 0x00,              // XLEN: one 8-byte subfield
    'F',  'j',               // subfield ID: Filo journal
    0x04, 0x00,              // subfield LEN: the 4-byte member length
};
static_assert(kFixedHeader.size() + 4 == kHeaderBytes);

constexpr int kLevel = 6;
constexpr int kRawDeflateWindowBits = -15;
constexpr int kMemoryLevel = 8;
/// The first output buffer a decode gives inflate; it doubles from there.
constexpr std::size_t kInitialOutputBytes = 64 * 1024;

void put_u32(std::string& out, std::uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8) out.push_back(static_cast<char>((value >> shift) & 0xff));
}

std::uint32_t get_u32(std::string_view bytes, std::size_t at) noexcept {
    std::uint32_t value = 0;
    for (std::size_t i = 0; i < 4; ++i)
        value |= static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[at + i])) << (8 * i);
    return value;
}

std::uint32_t crc_of(std::string_view bytes) noexcept {
    return static_cast<std::uint32_t>(
        ::crc32(::crc32(0L, Z_NULL, 0), reinterpret_cast<const Bytef*>(bytes.data()),
                static_cast<uInt>(bytes.size())));
}

} // namespace

std::expected<std::string, std::string> encode(std::string_view record) {
    if (record.size() > kMaxRecordBytes)
        return std::unexpected(std::format("A journal record of {} bytes is over the {} byte limit.",
                                           record.size(), kMaxRecordBytes));
    z_stream stream{};
    if (::deflateInit2(&stream, kLevel, Z_DEFLATED, kRawDeflateWindowBits, kMemoryLevel,
                       Z_DEFAULT_STRATEGY) != Z_OK)
        return std::unexpected("zlib could not start compressing a journal record.");
    const auto bound = ::deflateBound(&stream, static_cast<uLong>(record.size()));
    std::string member(kFixedHeader.begin(), kFixedHeader.end());
    member.resize(kHeaderBytes + bound);
    stream.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(record.data()));
    stream.avail_in = static_cast<uInt>(record.size());
    stream.next_out = reinterpret_cast<Bytef*>(member.data() + kHeaderBytes);
    stream.avail_out = static_cast<uInt>(bound);
    const int status = ::deflate(&stream, Z_FINISH);
    const auto produced = static_cast<std::size_t>(stream.total_out);
    ::deflateEnd(&stream);
    // deflateBound is an upper bound for a single Z_FINISH call.
    if (status != Z_STREAM_END) return std::unexpected("zlib could not compress a journal record.");
    member.resize(kHeaderBytes + produced);
    put_u32(member, crc_of(record));
    put_u32(member, static_cast<std::uint32_t>(record.size()));
    if (member.size() > std::numeric_limits<std::uint32_t>::max())
        return std::unexpected("A compressed journal record does not fit its length field.");
    const auto length = static_cast<std::uint32_t>(member.size());
    for (std::size_t i = 0; i < 4; ++i)
        member[kFixedHeader.size() + i] = static_cast<char>((length >> (8 * i)) & 0xff);
    return member;
}

Probe probe(std::string_view bytes) noexcept {
    const auto fixed = std::min(bytes.size(), kFixedHeader.size());
    for (std::size_t i = 0; i < fixed; ++i)
        if (static_cast<unsigned char>(bytes[i]) != kFixedHeader[i]) return {};
    if (bytes.size() < kHeaderBytes) return {.kind = Header::Partial};
    const auto length = get_u32(bytes, kFixedHeader.size());
    if (length < kMinMemberBytes) return {};
    return {.kind = Header::Complete, .length = length};
}

std::optional<std::string> decode(std::string_view member) {
    const auto header = probe(member);
    if (header.kind != Header::Complete || header.length != member.size()) return std::nullopt;
    const auto crc = get_u32(member, member.size() - kTrailerBytes);
    const auto size = get_u32(member, member.size() - 4);
    // ISIZE is the size mod 2^32, and records never exceed kMaxRecordBytes.
    if (size > kMaxRecordBytes) return std::nullopt;
    const auto deflated = member.substr(kHeaderBytes, member.size() - kMinMemberBytes);
    z_stream stream{};
    if (::inflateInit2(&stream, kRawDeflateWindowBits) != Z_OK) return std::nullopt;
    stream.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(deflated.data()));
    stream.avail_in = static_cast<uInt>(deflated.size());
    // The output grows as inflate fills it, never past ISIZE plus one byte
    // (which, filled, proves the record longer than it claims): a damaged
    // member cannot make the reader allocate what its trailer claims.
    std::string record(std::min<std::size_t>(size, kInitialOutputBytes), '\0');
    std::size_t produced = 0;
    int status = Z_OK;
    for (;;) {
        if (produced == record.size()) {
            if (record.size() > size) break;  // More than ISIZE.
            record.resize(record.size() == size ? size + 1 : std::min<std::size_t>(size, record.size() * 2));
        }
        stream.next_out = reinterpret_cast<Bytef*>(record.data() + produced);
        stream.avail_out = static_cast<uInt>(record.size() - produced);
        status = ::inflate(&stream, Z_NO_FLUSH);
        produced = record.size() - stream.avail_out;
        if (status == Z_STREAM_END) break;
        // Z_BUF_ERROR with output room left means the input ran out first.
        if (status != Z_OK && !(status == Z_BUF_ERROR && stream.avail_out == 0)) break;
        if (stream.avail_out != 0 && stream.avail_in == 0) break;
    }
    const bool whole = status == Z_STREAM_END && stream.avail_in == 0 && produced == size;
    ::inflateEnd(&stream);
    if (!whole) return std::nullopt;
    record.resize(produced);
    if (crc_of(record) != crc) return std::nullopt;
    return record;
}

std::size_t find_intact(std::string_view bytes, std::size_t from) {
    const std::string_view signature(reinterpret_cast<const char*>(kFixedHeader.data()), kFixedHeader.size());
    for (auto at = bytes.find(signature, from); at != std::string_view::npos; at = bytes.find(signature, at + 1)) {
        const auto header = probe(bytes.substr(at));
        if (header.kind == Header::Complete && header.length <= bytes.size() - at
            && decode(bytes.substr(at, header.length)))
            return at;
    }
    return std::string_view::npos;
}

std::optional<std::string> next_record(std::string_view& bytes, std::uint64_t unread,
                                       std::size_t& skipped) {
    while (!bytes.empty()) {
        const auto header = probe(bytes);
        if (header.kind == Header::Partial && unread != 0) break;
        if (header.kind == Header::Complete) {
            if (header.length <= bytes.size()) {
                if (auto record = decode(bytes.substr(0, header.length))) {
                    bytes.remove_prefix(header.length);
                    return record;
                }
            } else if (header.length - bytes.size() <= unread) {
                break;
            }
        }
        // A bad length can overlap a good member. Look for its first byte
        // even at the end of a chunk, where the full signature may not fit.
        const auto next = bytes.find(static_cast<char>(kFixedHeader.front()), 1);
        const auto drop = std::min(next, bytes.size());
        skipped += drop;
        bytes.remove_prefix(drop);
    }
    return std::nullopt;
}

std::vector<std::string> decode_all(std::string_view bytes, std::size_t* skipped_bytes) {
    std::vector<std::string> records;
    std::size_t skipped = 0;
    while (auto record = next_record(bytes, 0, skipped)) {
        records.push_back(std::move(*record));
    }
    if (skipped_bytes) *skipped_bytes = skipped;
    return records;
}

} // namespace core::session::journal_members
