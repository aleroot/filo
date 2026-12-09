#pragma once

#include "../utils/UniqueFd.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::persistence {

/// One file holding a snapshot and the records that amend it, so a change
/// costs the bytes of the change instead of a rewrite of the file, and what
/// belongs together is stored together.
///
/// On disk, a short text header, then frames:
///
///     FILO BUNDLE 1\n
///     kind: session\n
///     encoding: gzip\n
///     note: <one line for whoever opens the file by hand>\n
///     \n
///     [u32 size][u32 CRC-32][payload]   the snapshot
///     [u32 size][u32 CRC-32][payload]   each record, appended in order
///
/// Sizes and CRCs are little endian and cover the stored payload, so a frame
/// torn by a crash is recognised without decoding it: it ends the file, and
/// nothing after it is read. `encoding` names the transforms applied to every
/// payload, in order (comma-separated). A reader refuses a transform it does
/// not know, which is what lets a later format add one — encryption, say —
/// without an older Filo ever misreading the file; header fields it does not
/// know are informational and ignored.
///
/// The header is not JSON on purpose: a bundle must be read with Filo, which
/// applies the records; decompressing the snapshot alone would silently show
/// a stale state.
///
/// `replace` writes the file whole (atomically, durably); `amend` appends one
/// record. Writers must be serialized by the caller (an InterprocessFileLock,
/// as every user holds). One instance is not thread-safe.
class BundleFile {
public:
    enum class Durability : bool {
        Deferred,   ///< On disk with the next sync, or when the system flushes.
        Immediate,  ///< On disk before amend() returns.
    };

    /// Transforms applied to every payload.
    enum class Encoding : std::uint8_t {
        Identity,  ///< Stored as given.
        Gzip,      ///< RFC 1952, level 1: fast enough for every save.
    };

    struct Format {
        std::string_view kind;  ///< What the bundle holds; a read expecting another kind fails.
        std::string_view note;  ///< One line telling a person how to read the file.
        Encoding encoding = Encoding::Gzip;
    };

    /// Where a reader left the file. A writer that `adopt`s it can append to
    /// the file as long as nobody replaced or extended it since.
    struct Position {
        /// FileStamp identity of the file as left: it moves with any write,
        /// so a file replaced, extended or rewritten in place since is never
        /// extended.
        std::uint64_t identity = 0;
        Encoding encoding = Encoding::Gzip;
        std::uint64_t snapshot_end = 0;    ///< Offset just past the snapshot frame.
        std::uint64_t snapshot_bytes = 0;  ///< Stored size of the snapshot.
        /// End of the last intact record; nullopt when the file ends in a
        /// torn or undecodable frame, so it cannot be extended.
        std::optional<std::uint64_t> end;
    };

    struct Contents {
        std::string snapshot;              ///< Decoded.
        std::vector<std::string> records;  ///< Decoded, in order.
        Position position;
    };

    /// Records may add up to the size of the snapshot, and at least to
    /// `min_record_bytes`, before amend() refuses and the caller replaces the
    /// file. Every byte is then written at most about three times however
    /// long the history grows.
    static constexpr std::uint64_t kDefaultMinRecordBytes = 64 * 1024;
    static constexpr std::string_view kExtension = ".filo";

    BundleFile(std::filesystem::path path, Format format,
               std::uint64_t min_record_bytes = kDefaultMinRecordBytes);

    /// Whether @p prefix, the first bytes of a file, opens a bundle.
    [[nodiscard]] static bool is_bundle(std::string_view prefix) noexcept;

    /// The snapshot and the records that amend it, decoded; nullopt when there
    /// is no file. Records end at the first torn or damaged frame. Fails for a
    /// file that is not a bundle of @p kind, that needs a transform this build
    /// does not know, whose snapshot is damaged, that is larger than
    /// @p max_bytes stored, or whose intact frames do not decode within
    /// @p max_bytes all together.
    [[nodiscard]] static std::expected<std::optional<Contents>, std::string> read(
        const std::filesystem::path& path, std::string_view kind, std::size_t max_bytes);

    /// Writes @p snapshot as the whole file, with @p permissions when given
    /// (as atomic_write_file): every record amending the old one is dropped.
    [[nodiscard]] std::expected<void, std::string> replace(
        std::string_view snapshot, std::optional<std::filesystem::perms> permissions = std::nullopt);

    /// Appends to the file as `read` left it.
    void adopt(Position position);

    /// Appends @p record. False, leaving the file as it was, when the caller
    /// must `replace` instead: nothing was replaced or adopted, the file was
    /// replaced or extended since, it is stored in another encoding, the
    /// records have outgrown the snapshot, or the write failed.
    [[nodiscard]] bool amend(std::string_view record, Durability durability = Durability::Immediate);

    /// Makes every deferred record durable.
    [[nodiscard]] bool sync();

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

    /// Where the last successful `replace` or `amend` left the file, as
    /// `read` would report it. Only meaningful right after one succeeded.
    [[nodiscard]] const std::optional<Position>& position() const noexcept { return position_; }

private:
    std::filesystem::path path_;
    std::string kind_;
    std::string note_;
    Encoding encoding_;
    std::uint64_t min_record_bytes_;
    std::optional<Position> position_;
    /// Held open between records: closing the last writable descriptor of a
    /// file makes macOS write its dirty pages at once, which would undo
    /// Durability::Deferred.
    core::utils::UniqueFd fd_;
    bool unsynced_ = false;
};

} // namespace core::persistence
