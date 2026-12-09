#include "BundleFile.hpp"

#include "../utils/FileStamp.hpp"
#include "../utils/Gzip.hpp"
#include "../utils/InterprocessFile.hpp"

#include <zlib.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <format>
#include <limits>
#include <ranges>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace core::persistence {
namespace fs = std::filesystem;

namespace {

/// Every bundle opens with this, then its format version.
constexpr std::string_view kFamily = "FILO BUNDLE ";
constexpr std::string_view kVersion = "1";
/// The header ends at its first blank line, within this many bytes.
constexpr std::size_t kMaxHeaderBytes = 4096;
/// Each frame: its payload's size and CRC-32, both little-endian.
constexpr std::size_t kFrameBytes = 8;
constexpr core::utils::gzip::CompressOptions kCompression{.level = 1};

std::string_view encoding_name(BundleFile::Encoding encoding) noexcept {
    return encoding == BundleFile::Encoding::Gzip ? "gzip" : "identity";
}

std::optional<BundleFile::Encoding> parse_encoding(std::string_view name) noexcept {
    if (name == "gzip") return BundleFile::Encoding::Gzip;
    if (name == "identity") return BundleFile::Encoding::Identity;
    return std::nullopt;
}

std::string_view trimmed(std::string_view text) noexcept {
    while (!text.empty() && text.front() == ' ') text.remove_prefix(1);
    while (!text.empty() && (text.back() == ' ' || text.back() == '\r')) text.remove_suffix(1);
    return text;
}

std::string header(std::string_view kind, std::string_view note, BundleFile::Encoding encoding) {
    std::string single_line(note);
    std::ranges::replace(single_line, '\n', ' ');
    return std::format("{}{}\nkind: {}\nencoding: {}\nnote: {}\n\n", kFamily, kVersion, kind,
                       encoding_name(encoding), single_line);
}

struct Header {
    std::size_t bytes = 0;
    BundleFile::Encoding encoding = BundleFile::Encoding::Gzip;
};

std::expected<Header, std::string> parse_header(std::string_view file, std::string_view kind) {
    if (!file.starts_with(kFamily)) return std::unexpected("not a Filo bundle");
    const auto end = file.substr(0, kMaxHeaderBytes).find("\n\n");
    if (end == std::string_view::npos) return std::unexpected("damaged Filo bundle header");
    Header parsed{.bytes = end + 2};
    std::string_view lines = file.substr(kFamily.size(), end + 1 - kFamily.size());
    const auto version = lines.substr(0, lines.find('\n'));
    if (version != kVersion)
        return std::unexpected(std::format("Filo bundle version {} needs a newer Filo", version));
    lines.remove_prefix(version.size() + 1);
    std::optional<std::string_view> found_kind;
    bool encoded = false;
    while (!lines.empty()) {
        const auto line = lines.substr(0, lines.find('\n'));
        lines.remove_prefix(std::min(lines.size(), line.size() + 1));
        const auto colon = line.find(':');
        if (colon == std::string_view::npos) continue;
        const auto key = trimmed(line.substr(0, colon));
        const auto value = trimmed(line.substr(colon + 1));
        if (key == "kind") {
            found_kind = value;
        } else if (key == "encoding") {
            // One transform is all this version writes; a chain is a later one's.
            const auto encoding = value.find(',') == std::string_view::npos ? parse_encoding(value) : std::nullopt;
            if (!encoding) return std::unexpected(std::format("Filo bundle encoding '{}' needs a newer Filo", value));
            parsed.encoding = *encoding;
            encoded = true;
        }
    }
    if (!encoded) return std::unexpected("Filo bundle header names no encoding");
    if (found_kind != kind)
        return std::unexpected(std::format("Filo bundle holds '{}', not '{}'", found_kind.value_or(""), kind));
    return parsed;
}

std::uint32_t crc_of(std::string_view bytes) noexcept {
    return static_cast<std::uint32_t>(::crc32_z(0, reinterpret_cast<const Bytef*>(bytes.data()), bytes.size()));
}

void put_u32(std::string& out, std::uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8) out.push_back(static_cast<char>((value >> shift) & 0xff));
}

std::uint32_t get_u32(std::string_view in) noexcept {
    std::uint32_t value = 0;
    for (int i = 3; i >= 0; --i) value = (value << 8) | static_cast<unsigned char>(in[static_cast<std::size_t>(i)]);
    return value;
}

/// The frame storing @p payload; nullopt when it cannot be encoded.
std::optional<std::string> frame(std::string_view payload, BundleFile::Encoding encoding) {
    std::string stored;
    try {
        stored = encoding == BundleFile::Encoding::Gzip ? core::utils::gzip::compress(payload, kCompression)
                                                        : std::string(payload);
    } catch (const std::exception&) {
        return std::nullopt;
    }
    if (stored.size() > std::numeric_limits<std::uint32_t>::max()) return std::nullopt;
    std::string out;
    out.reserve(kFrameBytes + stored.size());
    put_u32(out, static_cast<std::uint32_t>(stored.size()));
    put_u32(out, crc_of(stored));
    out += stored;
    return out;
}

/// The intact frame at @p offset of @p file, by its stored payload; nullopt
/// when it is torn or damaged.
std::optional<std::string_view> frame_at(std::string_view file, std::size_t offset) noexcept {
    if (file.size() - offset < kFrameBytes) return std::nullopt;
    const auto size = get_u32(file.substr(offset));
    if (file.size() - offset - kFrameBytes < size) return std::nullopt;
    const auto stored = file.substr(offset + kFrameBytes, size);
    if (crc_of(stored) != get_u32(file.substr(offset + 4))) return std::nullopt;
    return stored;
}

std::optional<std::string> decode(std::string_view stored, BundleFile::Encoding encoding, std::size_t max_bytes) {
    if (encoding == BundleFile::Encoding::Identity) return std::string(stored);
    auto decoded = core::utils::gzip::decompress(stored, max_bytes);
    if (!decoded) return std::nullopt;
    return std::move(*decoded);
}

std::string errno_text() { return std::strerror(errno); }

} // namespace

BundleFile::BundleFile(fs::path path, Format format, std::uint64_t min_record_bytes)
    : path_(std::move(path)),
      kind_(format.kind),
      note_(format.note),
      encoding_(format.encoding),
      min_record_bytes_(min_record_bytes) {}

bool BundleFile::is_bundle(std::string_view prefix) noexcept { return prefix.starts_with(kFamily); }

std::expected<std::optional<BundleFile::Contents>, std::string> BundleFile::read(
    const fs::path& path, std::string_view kind, std::size_t max_bytes) {
    const core::utils::UniqueFd fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
    if (!fd) {
        if (errno == ENOENT) return std::optional<Contents>{};
        return std::unexpected(std::format("Cannot open {}: {}", path.string(), errno_text()));
    }
    struct stat status {};
    if (::fstat(fd.get(), &status) != 0) return std::unexpected(std::format("Cannot stat {}: {}", path.string(), errno_text()));
    if (!S_ISREG(status.st_mode)) return std::unexpected(path.string() + " is not a regular file");
    if (static_cast<std::uint64_t>(status.st_size) > max_bytes)
        return std::unexpected(std::format("{} is larger than {} bytes", path.string(), max_bytes));

    // Only the bytes there when it was opened: a record appended meanwhile is
    // read next time, and one being appended reads as torn.
    std::string file(static_cast<std::size_t>(status.st_size), '\0');
    std::size_t got = 0;
    while (got < file.size()) {
        const auto count = ::pread(fd.get(), file.data() + got, file.size() - got, static_cast<off_t>(got));
        if (count < 0 && errno == EINTR) continue;
        if (count < 0) return std::unexpected(std::format("Cannot read {}: {}", path.string(), errno_text()));
        if (count == 0) break;
        got += static_cast<std::size_t>(count);
    }
    file.resize(got);

    const auto parsed = parse_header(file, kind);
    if (!parsed) return std::unexpected(std::format("{}: {}", path.string(), parsed.error()));
    Contents contents;
    auto& position = contents.position;
    position.identity = core::utils::FileStamp::from(status).identity;
    position.encoding = parsed->encoding;

    // A frame whose CRC matches holds the bytes its writer wrote, so one that
    // does not decode within what is left of the budget (shared: small frames
    // may expand a lot) refuses the read: a writer must never rewrite the
    // file from part of it. Only a damaged frame ends the records.
    std::size_t budget = max_bytes;
    const auto undecodable = [&] {
        return std::unexpected(std::format("{} does not decode within {} bytes", path.string(), max_bytes));
    };
    std::size_t offset = parsed->bytes;
    const auto snapshot = frame_at(file, offset);
    if (!snapshot) return std::unexpected(path.string() + ": damaged Filo bundle snapshot");
    auto decoded = decode(*snapshot, parsed->encoding, budget);
    if (!decoded) return undecodable();
    budget -= decoded->size();
    contents.snapshot = std::move(*decoded);
    offset += kFrameBytes + snapshot->size();
    position.snapshot_end = offset;
    position.snapshot_bytes = snapshot->size();

    while (const auto record = frame_at(file, offset)) {
        auto text = decode(*record, parsed->encoding, budget);
        if (!text) return undecodable();
        budget -= text->size();
        contents.records.push_back(std::move(*text));
        offset += kFrameBytes + record->size();
    }
    // A torn or damaged frame ends what is read; nothing may follow it.
    if (offset == file.size()) position.end = offset;
    return contents;
}

std::expected<void, std::string> BundleFile::replace(std::string_view snapshot,
                                                     std::optional<fs::perms> permissions) {
    fd_.reset();
    unsynced_ = false;
    position_.reset();
    auto bytes = header(kind_, note_, encoding_);
    const auto stored = frame(snapshot, encoding_);
    if (!stored) return std::unexpected("Cannot encode " + path_.string());
    bytes += *stored;
    std::string error;
    if (!core::utils::atomic_write_file(path_, bytes, &error, permissions)) return std::unexpected(error);
    struct stat status {};
    if (::lstat(path_.c_str(), &status) != 0) return {};  // Written; the next amend replaces it again.
    position_ = Position{.identity = core::utils::FileStamp::from(status).identity,
                         .encoding = encoding_,
                         .snapshot_end = bytes.size(),
                         .snapshot_bytes = stored->size() - kFrameBytes,
                         .end = bytes.size()};
    return {};
}

void BundleFile::adopt(Position position) {
    fd_.reset();
    unsynced_ = false;
    position_ = std::move(position);
}

bool BundleFile::amend(std::string_view record, Durability durability) {
    if (!position_ || !position_->end || position_->encoding != encoding_) return false;
    auto& position = *position_;
    const auto end = *position.end;
    const auto stored = frame(record, encoding_);
    if (!stored) return false;
    if (end - position.snapshot_end + stored->size() > std::max(position.snapshot_bytes, min_record_bytes_))
        return false;

    if (!fd_) fd_.reset(::open(path_.c_str(), O_WRONLY | O_APPEND | O_CLOEXEC | O_NOFOLLOW));
    if (!fd_) return false;
    const int fd = fd_.get();
    // Only the file as it was left, still at its path, is extended.
    struct stat held {}, named {};
    const auto same = [&](const struct stat& status) {
        return core::utils::FileStamp::from(status).identity == position.identity;
    };
    if (::fstat(fd, &held) != 0 || !S_ISREG(held.st_mode) || !same(held) ||
        static_cast<std::uint64_t>(held.st_size) != end || ::lstat(path_.c_str(), &named) != 0 || !same(named)) {
        fd_.reset();
        return false;
    }
    const auto undo = [&] {
        (void)::ftruncate(fd, static_cast<off_t>(end));
        return false;
    };
    for (std::string_view rest = *stored; !rest.empty();) {
        const auto written = ::write(fd, rest.data(), rest.size());
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) return undo();
        rest.remove_prefix(static_cast<std::size_t>(written));
    }
    unsynced_ = true;
    if (durability == Durability::Immediate && !sync()) return undo();
    if (::fstat(fd, &held) != 0) {
        fd_.reset();  // Written, but where it was left is unknown: the next amend replaces.
        position_.reset();
        return true;
    }
    position.identity = core::utils::FileStamp::from(held).identity;
    position.end = end + stored->size();
    return true;
}

bool BundleFile::sync() {
    if (!unsynced_) return true;
    if (!fd_ || ::fsync(fd_.get()) != 0) return false;
    unsynced_ = false;
    return true;
}

} // namespace core::persistence
