#include "ExecutionJournal.hpp"
#include "JournalMembers.hpp"
#include "../llm/Models.hpp"
#include "../utils/Base64.hpp"
#include "../utils/Crypto.hpp"
#include "../utils/InterprocessFile.hpp"
#include "../utils/JsonWriter.hpp"
#include "../utils/UniqueFd.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <expected>
#include <fcntl.h>
#include <format>
#include <limits>
#include <mutex>
#include <optional>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace core::session {

/// The journal file this instance last appended to, still open.
struct ExecutionJournal::Open {
    std::mutex mutex;
    std::filesystem::path path;
    core::utils::UniqueFd fd;
    bool directory_synced = false;
    /// The file's size after this instance's last append: everything before
    /// it is intact records, so the next append need not look again.
    off_t verified_end = -1;
    void close() noexcept {
        fd.reset();
        path.clear();
        directory_synced = false;
        verified_end = -1;
    }
};

namespace {

namespace members = journal_members;

constexpr std::string_view kCompressedExtension = ".jsonl.gz";
constexpr std::string_view kLegacyExtension = ".jsonl";

bool valid_id(std::string_view id) {
    return !id.empty() && id.size() <= 128 && std::ranges::all_of(id, [](unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
            || (c >= '0' && c <= '9') || c == '-' || c == '_';
    });
}

/// Up to @p count bytes of @p fd from @p at; fewer at the end of the file.
std::optional<std::string> read_at(int fd, off_t at, std::size_t count) {
    std::string bytes(count, '\0');
    std::size_t got = 0;
    while (got < count) {
        const auto n = ::pread(fd, bytes.data() + got, count - got, at + static_cast<off_t>(got));
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) return std::nullopt;
        if (n == 0) break;
        got += static_cast<std::size_t>(n);
    }
    bytes.resize(got);
    return bytes;
}

/// Where the next record goes in a compressed journal of @p size bytes whose
/// records before @p from are known intact: after the last intact record,
/// with a torn write at the end cut off. Only bytes no intact record follows
/// are ever cut, and only when they are a record's start, records that fail
/// their check, or zeros: damage an intact record follows stays (readers step
/// over it), and bytes that are not records at all are kept and written after.
std::expected<off_t, std::string> append_position(int fd, off_t from, off_t size) {
    const auto unreadable = [] { return std::unexpected(std::string("Cannot read the execution journal.")); };
    off_t at = from;
    for (;;) {
        std::vector<std::pair<off_t, off_t>> walked;  // Start and size of each record read.
        bool foreign = false;
        while (at < size) {
            const auto head = read_at(fd, at, members::kHeaderBytes);
            if (!head) return unreadable();
            const auto header = members::probe(*head);
            if (header.kind != members::Header::Complete || header.length > static_cast<std::uint64_t>(size - at)) {
                foreign = header.kind == members::Header::Foreign;
                break;
            }
            walked.emplace_back(at, static_cast<off_t>(header.length));
            at += static_cast<off_t>(header.length);
        }
        // A crash can also leave whole-sized records whose bytes never
        // reached the disk: walk back over those that fail their check. The
        // first check normally passes, on the last record.
        off_t cut = at;
        while (!walked.empty() && walked.back().first + walked.back().second == cut) {
            const auto [start, length] = walked.back();
            const auto bytes = read_at(fd, start, static_cast<std::size_t>(length));
            if (!bytes) return unreadable();
            if (bytes->size() == static_cast<std::size_t>(length) && members::decode(*bytes)) break;
            cut = start;
            walked.pop_back();
        }
        if (cut == size) return size;
        const auto tail = read_at(fd, cut, static_cast<std::size_t>(size - cut));
        if (!tail || tail->size() != static_cast<std::size_t>(size - cut)) return unreadable();
        // A damaged length can make a record seem to run over the ones after
        // it: an intact record anywhere in the tail means it is not torn.
        if (const auto next = members::find_intact(*tail, 0); next != std::string_view::npos) {
            at = cut + static_cast<off_t>(next);
            continue;
        }
        // What follows the records that failed their check, if anything, is
        // a record's start or, if the walk stopped at bytes that are not one,
        // must be zeros: what a crash leaves where a write never landed.
        const auto after = std::string_view(*tail).substr(static_cast<std::size_t>(at - cut));
        const bool torn = !foreign || std::ranges::all_of(after, [](char c) { return c == '\0'; });
        return torn ? cut : size;
    }
}

} // namespace

ExecutionJournal::ExecutionJournal(std::filesystem::path root)
    : root_(std::move(root)), open_(std::make_shared<Open>()) {}
std::filesystem::path ExecutionJournal::default_root() {
    return root_in(SessionStore::default_sessions_dir());
}
std::filesystem::path ExecutionJournal::root_in(const std::filesystem::path& sessions_dir) {
    return sessions_dir / "journals";
}
std::filesystem::path ExecutionJournal::path_for(std::string_view id) const {
    if (!valid_id(id)) return {};
    return root_ / (std::string(id) + std::string(kCompressedExtension));
}
std::filesystem::path ExecutionJournal::legacy_path_for(std::string_view id) const {
    if (!valid_id(id)) return {};
    return root_ / (std::string(id) + std::string(kLegacyExtension));
}

std::optional<std::string> ExecutionJournal::session_of(const std::filesystem::path& file) {
    const auto name = file.filename().string();
    for (const auto extension : {kCompressedExtension, kLegacyExtension}) {
        if (!name.ends_with(extension)) continue;
        auto id = name.substr(0, name.size() - extension.size());
        if (valid_id(id)) return id;
        return std::nullopt;
    }
    return std::nullopt;
}

bool ExecutionJournal::remove(std::string_view id, std::string* error) const {
    // No journal can exist under an ID that cannot name one, so there is
    // nothing to remove; failing here would block deleting the session itself.
    if (!valid_id(id)) return true;
    for (const auto& target : {path_for(id), legacy_path_for(id)}) {
        {
            std::lock_guard guard(open_->mutex);
            if (open_->path == target) open_->close();
        }
        std::error_code ec;
        if (!std::filesystem::exists(target, ec)) {
            if (!ec) continue;
            if (error) *error = ec.message();
            return false;
        }
        const auto lock_path = core::utils::lock_path_for(target);
        auto lock = core::utils::InterprocessFileLock::acquire(lock_path, error);
        if (!lock) return false;
        std::filesystem::remove(target, ec);
        if (ec) {
            if (error) *error = ec.message();
            return false;
        }
        std::filesystem::remove(lock_path, ec);  // Still held, like the session's.
    }
    return true;
}

bool ExecutionJournal::has_records(std::string_view id) const {
    if (!valid_id(id)) return false;
    for (const auto& target : {path_for(id), legacy_path_for(id)}) {
        std::error_code ec;
        const auto size = std::filesystem::file_size(target, ec);
        if (!ec && size > 0) return true;
    }
    return false;
}

void ExecutionJournal::for_each_record(std::string_view id,
                                       const std::function<void(std::string_view)>& visit) const {
    if (!valid_id(id)) return;
    // Read up to the size at open. Concurrent appends belong to the next
    // replay. Only a record crossing the chunk boundary needs carrying over.
    for (const bool compressed : {false, true}) {
        auto file = core::utils::RegularFileReader::open(
            compressed ? path_for(id) : legacy_path_for(id), std::numeric_limits<std::size_t>::max());
        if (!file) continue;
        auto unread = file->stamp().size;
        std::string pending;
        std::size_t skipped = 0;
        while (unread != 0) {
            const auto chunk = file->next();
            if (!chunk || chunk->empty()) break;
            unread -= chunk->size();
            const auto carried = pending.size();
            pending.append(chunk->data(), chunk->size());
            std::string_view rest = pending;
            if (compressed) {
                while (auto record = members::next_record(rest, unread, skipped)) {
                    if (record->ends_with('\n')) record->pop_back();
                    visit(*record);
                }
            } else {
                // A final line without a newline was torn.
                // The carried prefix has already been scanned for a newline.
                for (auto end = rest.find('\n', carried); end != rest.npos; end = rest.find('\n')) {
                    if (end != 0) visit(rest.substr(0, end));
                    rest.remove_prefix(end + 1);
                }
            }
            pending.erase(0, pending.size() - rest.size());
        }
    }
}

std::vector<std::string> ExecutionJournal::records(std::string_view id) const {
    std::vector<std::string> result;
    for_each_record(id, [&](std::string_view record) { result.emplace_back(record); });
    return result;
}

std::string ExecutionJournal::message_payload(const core::llm::Message& message) {
    constexpr std::string_view kMarker = ";base64,";
    const auto inline_bytes = [&](const core::llm::ContentPart& part) {
        return part.url.starts_with("data:") && part.url.find(kMarker) != std::string::npos;
    };
    if (std::ranges::none_of(message.content_parts, inline_bytes))
        return SessionStore::message_json(message);
    auto recorded = message;
    for (auto& part : recorded.content_parts) {
        if (!inline_bytes(part)) continue;
        const auto payload = std::string_view(part.url).substr(part.url.find(kMarker) + kMarker.size());
        const auto bytes = core::utils::Base64::decode(payload);
        if (!bytes) continue;  // Not what it claims to be: kept as it is.
        part.url = std::format("omitted:sha256={};bytes={}", core::utils::crypto::sha256_hex(*bytes), bytes->size());
    }
    return SessionStore::message_json(recorded);
}

void ExecutionJournal::add_member(std::string& payload, std::string_view member) {
    if (payload.size() < 2 || payload.back() != '}') return;
    payload.insert(payload.size() - 1, std::string(payload.size() > 2 ? "," : "") + std::string(member));
}

void ExecutionJournal::write_token_usage(core::utils::JsonWriter& event,
                                         const core::llm::TokenUsage& usage) {
    event.kv_num("prompt_tokens", usage.prompt_tokens).comma();
    event.kv_num("completion_tokens", usage.completion_tokens).comma();
    event.kv_num("cached_prompt_tokens", usage.cached_prompt_tokens).comma();
    event.kv_num("cache_creation_prompt_tokens", usage.cache_creation_prompt_tokens).comma();
    event.kv_num("reasoning_tokens", usage.reasoning_tokens);
}

bool ExecutionJournal::append(std::string_view id, std::string_view actor,
                              std::string_view parent, std::string_view event,
                              std::string_view payload, std::string* error) const {
    const auto fail = [&](std::string message) {
        if (error) *error = std::move(message);
        return false;
    };
    const auto target = path_for(id);
    if (target.empty()) return fail("Invalid execution journal session ID.");
    std::lock_guard guard(open_->mutex);
    std::error_code ec;
    std::filesystem::create_directories(root_, ec);
    if (ec) return fail(ec.message());
    auto lock = core::utils::InterprocessFileLock::acquire(
        core::utils::lock_path_for(target), error);
    if (!lock) return false;
    struct stat status{};
    if (open_->path == target) {
        // Another writer may have removed or replaced the file since: only a
        // descriptor that is still the file at the path is written through.
        struct stat named{};
        if (::fstat(open_->fd.get(), &status) != 0 || ::lstat(target.c_str(), &named) != 0 ||
            named.st_dev != status.st_dev || named.st_ino != status.st_ino)
            open_->close();
    }
    if (open_->path != target) {
        open_->close();
        const int fd = ::open(target.c_str(), O_CREAT | O_RDWR | O_APPEND | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd < 0) return fail(std::strerror(errno));
        open_->fd.reset(fd);
        open_->path = target;
        if (::fchmod(fd, 0600) != 0) {
            open_->close();
            return fail(std::strerror(errno));
        }
    }
    const int fd = open_->fd.get();
    if (::fstat(fd, &status) != 0 || !S_ISREG(status.st_mode) || status.st_nlink != 1) {
        open_->close();
        return fail("Execution journal must be a regular file with one link.");
    }

    // Recover a torn final record under the same lock as the append. Records
    // up to this instance's own last append need no second look.
    off_t end = status.st_size;
    if (open_->verified_end != status.st_size) {
        const bool known = open_->verified_end >= 0 && open_->verified_end <= status.st_size;
        const auto position = append_position(fd, known ? open_->verified_end : 0, status.st_size);
        if (!position) return fail(position.error());
        end = *position;
    }
    open_->verified_end = -1;
    if (end != status.st_size && ::ftruncate(fd, end) != 0)
        return fail(std::strerror(errno));
    open_->verified_end = end;
    core::utils::JsonWriter writer;
    {
        auto object = writer.object();
        writer.kv_num("version", kVersion).comma();
        writer.kv_num("offset", end).comma();
        writer.kv_str("session_id", id).comma();
        writer.kv_str("recorded_at", SessionStore::now_iso8601()).comma();
        writer.kv_num("recorded_at_ms", std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count()).comma();
        writer.kv_str("actor", actor).comma();
        writer.kv_str("parent_tool_call_id", parent).comma();
        writer.kv_str("event", event).comma();
        writer.kv_raw("data", payload);
    }
    std::string line = std::move(writer).take();
    line += '\n';
    auto member = members::encode(line);
    if (!member) return fail(member.error());
    std::size_t written = 0;
    while (written < member->size()) {
        const auto count = ::write(fd, member->data() + written, member->size() - written);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) {
            const int saved_errno = errno;
            if (::ftruncate(fd, end) != 0) open_->verified_end = -1;
            return fail(std::strerror(saved_errno));
        }
        written += static_cast<std::size_t>(count);
    }
    open_->verified_end = end + static_cast<off_t>(member->size());
    // Commit completed turns, not each event within the turn. A power loss
    // can still lose the tail of an in-progress turn.
    if (event == "turn_end") {
        if (::fsync(fd) != 0) return fail(std::strerror(errno));
        if (!open_->directory_synced) {
            const core::utils::UniqueFd directory(::open(root_.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY));
            open_->directory_synced = directory && ::fsync(directory.get()) == 0;
        }
    }
    return true;
}
} // namespace core::session
