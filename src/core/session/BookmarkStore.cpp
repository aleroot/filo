#include "BookmarkStore.hpp"

#include "SessionStore.hpp"
#include "ThreadCatalog.hpp"

#include "core/utils/Crypto.hpp"
#include "core/utils/InterprocessFile.hpp"
#include "core/utils/JsonValue.hpp"
#include "core/utils/StringUtils.hpp"

#include <algorithm>
#include <format>
#include <map>
#include <tuple>
#include <utility>

namespace core::session {
namespace {

using core::utils::JsonValue;

constexpr std::string_view kFileName = "bookmarks.json";
constexpr long long kVersion = 1;
/// Far above any real list; a file this large is not ours.
constexpr std::size_t kMaxFileBytes = 16 * 1024 * 1024;
constexpr std::size_t kFingerprintHexDigits = 16;
constexpr std::size_t kMaxPromptChars = 200;

[[nodiscard]] std::string string_member(const JsonValue& object, std::string_view key) {
    const auto* value = object.find(key);
    return value ? std::string(value->as_string()) : std::string{};
}

[[nodiscard]] JsonValue to_json(const Bookmark& bookmark) {
    auto object = JsonValue::object();
    object.set("session", bookmark.session_id);
    if (!bookmark.label.empty()) object.set("label", bookmark.label);
    if (!bookmark.title.empty()) object.set("title", bookmark.title);
    if (!bookmark.working_dir.empty()) object.set("working_dir", bookmark.working_dir);
    object.set("created_at", bookmark.created_at);
    if (bookmark.reply) {
        auto reply = JsonValue::object();
        reply.set("turn", JsonValue::integer(static_cast<long long>(bookmark.reply->turn)));
        reply.set("fingerprint", bookmark.reply->fingerprint);
        reply.set("excerpt", bookmark.reply->excerpt);
        if (!bookmark.reply->prompt.empty()) reply.set("prompt", bookmark.reply->prompt);
        object.set("reply", std::move(reply));
    }
    return object;
}

[[nodiscard]] std::optional<Bookmark> from_json(const JsonValue& object) {
    if (!object.is_object()) return std::nullopt;
    Bookmark bookmark{
        .session_id = string_member(object, "session"),
        .label = string_member(object, "label"),
        .title = string_member(object, "title"),
        .working_dir = string_member(object, "working_dir"),
        .created_at = string_member(object, "created_at"),
        .reply = std::nullopt,
    };
    if (bookmark.session_id.empty()) return std::nullopt;
    if (const auto* reply = object.find("reply"); reply && reply->is_object()) {
        const auto* turn = reply->find("turn");
        const auto turn_value = turn ? turn->as_integer() : std::nullopt;
        BookmarkedReply marked{
            .turn = turn_value && *turn_value > 0 ? static_cast<std::size_t>(*turn_value) : 0,
            .fingerprint = string_member(*reply, "fingerprint"),
            .excerpt = string_member(*reply, "excerpt"),
            .prompt = string_member(*reply, "prompt"),
        };
        if (marked.fingerprint.empty()) return std::nullopt;
        bookmark.reply = std::move(marked);
    }
    return bookmark;
}

/// The file as read: the bookmarks this build understands, and the entries
/// it does not (a newer build's), which a rewrite keeps as they are.
struct Document {
    std::vector<Bookmark> bookmarks;
    std::vector<JsonValue> unreadable;

    /// The conversations any entry names, read or not: an entry this build
    /// cannot read still keeps its conversation.
    [[nodiscard]] std::unordered_set<std::string> sessions() const {
        std::unordered_set<std::string> named;
        for (const auto& bookmark : bookmarks) named.insert(bookmark.session_id);
        for (const auto& entry : unreadable) {
            if (auto session = string_member(entry, "session"); !session.empty()) named.insert(std::move(session));
        }
        return named;
    }
};

[[nodiscard]] std::expected<Document, std::string> read_document(const std::filesystem::path& file) {
    auto contents = core::utils::read_regular_file(file, kMaxFileBytes);
    if (!contents) return std::unexpected(std::format("Cannot read {}: {}", file.string(), contents.error()));
    if (!contents->permissions) return Document{};  // none made yet
    std::string error;
    auto root = JsonValue::parse(contents->bytes, &error);
    if (!root || !root->is_object()) {
        return std::unexpected(std::format("{} is not valid JSON{}", file.string(),
                                           error.empty() ? "" : ": " + error));
    }
    auto* items = root->find("bookmarks");
    if (!items || !items->is_array()) {
        return std::unexpected(std::format("{} has no \"bookmarks\" list", file.string()));
    }
    Document document;
    document.bookmarks.reserve(items->items().size());
    for (auto& item : items->items()) {
        if (auto bookmark = from_json(item)) document.bookmarks.push_back(std::move(*bookmark));
        else document.unreadable.push_back(std::move(item));
    }
    return document;
}

[[nodiscard]] std::expected<void, std::string> write_document(const std::filesystem::path& file,
                                                              const Document& document) {
    auto items = JsonValue::array();
    for (const auto& bookmark : document.bookmarks) items.items().push_back(to_json(bookmark));
    for (const auto& entry : document.unreadable) items.items().push_back(entry);
    auto root = JsonValue::object();
    root.set("version", JsonValue::integer(kVersion));
    root.set("bookmarks", std::move(items));
    const auto text = root.dump() + "\n";
    // Written, it could not be read back: every later change would fail.
    if (text.size() > kMaxFileBytes) {
        return std::unexpected(std::format("Too many bookmarks: {} would exceed {} MiB.", file.string(),
                                           kMaxFileBytes / (1024 * 1024)));
    }
    std::string error;
    if (!core::utils::atomic_write_file(file, text, &error)) {
        return std::unexpected(std::format("Cannot write {}: {}", file.string(), error));
    }
    return {};
}

/// Holds the lock every change takes, creating the directory it lives in.
[[nodiscard]] std::expected<core::utils::InterprocessFileLock, std::string> lock_bookmarks(
    const std::filesystem::path& file) {
    std::error_code ec;
    std::filesystem::create_directories(file.parent_path(), ec);
    if (ec) return std::unexpected(std::format("Cannot create {}: {}", file.parent_path().string(), ec.message()));
    std::string lock_error;
    auto lock = core::utils::InterprocessFileLock::acquire(core::utils::lock_path_for(file), &lock_error);
    if (!lock) return std::unexpected(std::format("Cannot lock {}: {}", file.string(), lock_error));
    return std::move(*lock);
}

/// Reads, lets @p change edit the bookmarks, and writes them back when
/// @p change says it changed them, as one cross-process transaction.
template <typename Change>
auto transact(const std::filesystem::path& file, Change change)
    -> std::expected<decltype(change(std::declval<Document&>()).first), std::string> {
    auto lock = lock_bookmarks(file);
    if (!lock) return std::unexpected(lock.error());
    auto document = read_document(file);
    if (!document) return std::unexpected(document.error());
    auto [result, changed] = change(*document);
    if (changed) {
        if (auto written = write_document(file, *document); !written) {
            return std::unexpected(written.error());
        }
    }
    return result;
}

/// @p bookmark as it is stored: it names a conversation, has a creation
/// time, and the prompt it quotes is bounded.
[[nodiscard]] std::expected<Bookmark, std::string> prepare(Bookmark bookmark) {
    if (bookmark.session_id.empty()) return std::unexpected("A bookmark needs a conversation.");
    if (bookmark.created_at.empty()) bookmark.created_at = SessionStore::now_iso8601();
    if (bookmark.reply && bookmark.reply->prompt.size() > kMaxPromptChars) {
        bookmark.reply->prompt = collapse_preview(bookmark.reply->prompt, kMaxPromptChars);
    }
    return bookmark;
}

} // namespace

std::string reply_fingerprint(std::string_view reply_text) {
    return core::utils::crypto::sha256_hex(core::utils::str::trim_ascii_view(reply_text))
        .substr(0, kFingerprintHexDigits);
}

std::string bookmark_excerpt(std::string_view text, std::size_t max_chars) {
    return collapse_preview(text, max_chars);
}

std::string bookmark_display_title(const Bookmark& bookmark) {
    if (!bookmark.label.empty()) return bookmark.label;
    if (bookmark.reply && !bookmark.reply->excerpt.empty()) return bookmark.reply->excerpt;
    if (!bookmark.title.empty()) return bookmark.title;
    return bookmark.session_id;
}

bool bookmark_in_project(const Bookmark& bookmark, const std::filesystem::path& project) {
    return !project.empty() && !bookmark.working_dir.empty()
        && SessionStore::canonicalize_working_dir(bookmark.working_dir) == project;
}

void order_bookmarks(std::vector<Bookmark>& bookmarks, std::string_view project) {
    // A conversation's bookmarks stay together, placed by the newest of them.
    struct Rank {
        bool elsewhere = true;
        std::string newest;
    };
    const auto canonical_project = SessionStore::canonicalize_working_dir(project);
    std::map<std::string, Rank, std::less<>> ranks;
    for (const auto& bookmark : bookmarks) {
        auto& rank = ranks[bookmark.session_id];
        rank.elsewhere = rank.elsewhere && !bookmark_in_project(bookmark, canonical_project);
        rank.newest = std::max(rank.newest, bookmark.created_at);
    }
    const auto key = [&](const Bookmark& bookmark, const Bookmark& other) {
        const auto& rank = ranks.find(bookmark.session_id)->second;
        // The other conversation's newest: later conversations come first.
        return std::tuple(rank.elsewhere, std::string_view(ranks.find(other.session_id)->second.newest),
                          std::string_view(bookmark.session_id), bookmark.reply.has_value(),
                          bookmark.reply.transform([](const BookmarkedReply& reply) { return reply.turn; }).value_or(0));
    };
    std::ranges::stable_sort(bookmarks, [&](const Bookmark& a, const Bookmark& b) {
        return key(a, b) < key(b, a);
    });
}

BookmarkStore::BookmarkStore(std::filesystem::path file) : file_(std::move(file)) {}

BookmarkStore BookmarkStore::in(const std::filesystem::path& sessions_dir) {
    return BookmarkStore(sessions_dir / kFileName);
}

std::expected<std::vector<Bookmark>, std::string> BookmarkStore::list() const {
    return read_document(file_).transform([](Document document) { return std::move(document.bookmarks); });
}

std::expected<bool, std::string> BookmarkStore::put(Bookmark bookmark) const {
    return prepare(std::move(bookmark)).and_then([&](Bookmark ready) {
        return transact(file_, [&](Document& document) {
            const auto existing = std::ranges::find_if(document.bookmarks, [&](const Bookmark& item) {
                return item.marks_same(ready);
            });
            if (existing == document.bookmarks.end()) {
                document.bookmarks.push_back(std::move(ready));
                return std::pair{true, true};
            }
            // Read under the lock: a label given meanwhile elsewhere is kept.
            ready.created_at = existing->created_at;
            if (ready.label.empty()) ready.label = existing->label;
            const bool changed = *existing != ready;
            *existing = std::move(ready);
            return std::pair{false, changed};
        });
    });
}

std::expected<bool, std::string> BookmarkStore::remove(const Bookmark& target) const {
    return transact(file_, [&](Document& document) {
        const bool removed = std::erase_if(document.bookmarks, [&](const Bookmark& item) {
            return item.marks_same(target);
        }) > 0;
        return std::pair{removed, removed};
    });
}

std::expected<bool, std::string> BookmarkStore::toggle(Bookmark bookmark) const {
    return prepare(std::move(bookmark)).and_then([&](Bookmark ready) {
        return transact(file_, [&](Document& document) {
            const bool removed = std::erase_if(document.bookmarks, [&](const Bookmark& item) {
                return item.marks_same(ready);
            }) > 0;
            if (!removed) document.bookmarks.push_back(std::move(ready));
            return std::pair{!removed, true};
        });
    });
}

std::expected<bool, std::string> BookmarkStore::relabel(const Bookmark& target, std::string label) const {
    return transact(file_, [&](Document& document) {
        const auto existing = std::ranges::find_if(document.bookmarks, [&](const Bookmark& item) {
            return item.marks_same(target);
        });
        if (existing == document.bookmarks.end()) return std::pair{false, false};
        const bool changed = existing->label != label;
        existing->label = std::move(label);
        return std::pair{true, changed};
    });
}

std::expected<std::size_t, std::string> BookmarkStore::forget_session(std::string_view session_id) const {
    return transact(file_, [&](Document& document) {
        const std::size_t removed = std::erase_if(document.bookmarks, [&](const Bookmark& item) {
            return item.session_id == session_id;
        }) + std::erase_if(document.unreadable, [&](const JsonValue& entry) {
            return string_member(entry, "session") == session_id;
        });
        return std::pair{removed, removed > 0};
    });
}

std::expected<std::unordered_set<std::string>, std::string> BookmarkStore::bookmarked_sessions() const {
    return read_document(file_).transform(&Document::sessions);
}

std::expected<bool, std::string> BookmarkStore::unless_bookmarked(std::string_view session_id,
                                                                  const std::function<bool()>& erase) const {
    const auto lock = lock_bookmarks(file_);
    if (!lock) return std::unexpected(lock.error());
    // Still held while @p erase runs.
    return read_document(file_).transform([&](const Document& document) {
        return !document.sessions().contains(std::string(session_id)) && erase();
    });
}

} // namespace core::session
