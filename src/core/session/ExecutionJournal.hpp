#pragma once

#include "SessionStore.hpp"
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::llm {
struct TokenUsage;
}
namespace core::utils {
class JsonWriter;
}

namespace core::session {

/// Append-only observable execution history, independent of resume snapshots.
/// One JSON object per record; each append is serialized across processes. It
/// is synced at turn_end; power loss can lose the tail of an in-progress turn.
/// An interrupted final append is discarded on the next write, never earlier events.
///
/// Records are written to `<id>.jsonl.gz`, one gzip member each (see
/// JournalMembers.hpp), so `gzip -dc` prints them as JSON lines. Compressed
/// one by one, a record still reaches the file the moment it is made, as a
/// plain line did; measured on real journals it is 34% of the plain size.
/// Journals written before were plain JSON lines in `<id>.jsonl`: they are
/// never written again, but read, measured and deleted with their session.
/// The two names are separate files on purpose: an older Filo recovers a
/// torn tail by cutting after the last newline, which would cut into
/// compressed data.
///
/// The journal last appended to stays open between appends. Closing the last
/// writable descriptor of a file makes macOS write its dirty pages out at
/// once, so an open-append-close cycle rewrote a whole page per record
/// (measured: 5.5x the journal's own size); held open, the page cache merges
/// consecutive records into one write. Copies share the open journal.
class ExecutionJournal final {
public:
    /// 2: `offset` is the record's member offset in the compressed file.
    static constexpr int kVersion = 2;
    explicit ExecutionJournal(std::filesystem::path root = default_root());
    [[nodiscard]] static std::filesystem::path default_root();
    /// Where the journals of the sessions saved in @p sessions_dir live.
    [[nodiscard]] static std::filesystem::path root_in(const std::filesystem::path& sessions_dir);
    /// The journal records are appended to, `<id>.jsonl.gz`; empty for an ID
    /// that cannot name a file.
    [[nodiscard]] std::filesystem::path path_for(std::string_view session_id) const;
    /// The plain JSON lines journal of earlier versions, `<id>.jsonl`.
    [[nodiscard]] std::filesystem::path legacy_path_for(std::string_view session_id) const;
    /// The session a journal file of either name belongs to.
    [[nodiscard]] static std::optional<std::string> session_of(const std::filesystem::path& file);

    /// Deletes both journal files of @p session_id and their locks.
    bool remove(std::string_view session_id, std::string* error = nullptr) const;

    /// Whether session @p session_id's journal already holds any record.
    [[nodiscard]] bool has_records(std::string_view session_id) const;

    /// Every record of @p session_id as a JSON line without its newline, in
    /// order: the plain journal's first, then the compressed one's. A torn or
    /// damaged record is left out, never the ones around it.
    /// The view is valid only during the callback.
    void for_each_record(std::string_view session_id,
                         const std::function<void(std::string_view)>& visit) const;

    /// Collect all records for callers that need to keep them.
    [[nodiscard]] std::vector<std::string> records(std::string_view session_id) const;

    /// @p message as the journal records it: SessionStore::message_json, but
    /// an inline image (`data:` URL) is recorded by reference, as
    /// `omitted:sha256=<hex of its bytes>;bytes=<size>`. The session file
    /// keeps the bytes; copying them here made images 22% of all journals.
    [[nodiscard]] static std::string message_payload(const core::llm::Message& message);

    /// Adds @p member (`"key":value`) to the JSON object @p payload.
    static void add_member(std::string& payload, std::string_view member);

    /// Writes the token counts of one request into the open object @p event,
    /// as every journal event spells them.
    static void write_token_usage(core::utils::JsonWriter& event,
                                  const core::llm::TokenUsage& usage);

    /// payload is a JSON object produced by Filo's serializers, not model text.
    bool append(std::string_view session_id, std::string_view actor,
                std::string_view parent_tool_call_id, std::string_view event,
                std::string_view payload, std::string* error = nullptr) const;
private:
    struct Open;
    std::filesystem::path root_;
    std::shared_ptr<Open> open_;
};

} // namespace core::session
