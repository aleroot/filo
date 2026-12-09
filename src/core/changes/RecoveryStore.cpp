#include "RecoveryStore.hpp"

#include "../persistence/AmendedFile.hpp"
#include "../utils/Crypto.hpp"
#include "../utils/InterprocessFile.hpp"
#include "../utils/PathUtils.hpp"
#include "../utils/Uuid.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <format>
#include <limits>
#include <ranges>
#include <stdexcept>
#include <utility>

namespace core::changes {
namespace fs = std::filesystem;
using core::utils::path::normalized;

namespace {

constexpr std::string_view kObjects = "objects";
constexpr std::string_view kManifest = "manifest.filo";
/// Where older builds kept it, amended by `manifest.json.log`.
constexpr std::string_view kLegacyManifest = "manifest.json";
constexpr manifest_json::Limits kLimits{.files = RecoveryStore::kMaxFiles};
/// Paths and hashes repeat: compressed, a manifest is about a fifth the size.
constexpr core::persistence::BundleFile::Format kManifestFormat{
    .kind = "revert-checkpoint",
    .note = "A Filo revert checkpoint: the manifest of one turn, then its changes, compressed. /revert reads it.",
};
constexpr std::size_t kMaxManifestBytes = 8 * RecoveryStore::kMaxFileBytes;

/// The manifest an older build wrote in @p directory and the changes
/// amending it, each plain JSON or gzip, decompressed.
std::expected<std::optional<core::persistence::AmendedFile::Contents>, std::string> read_legacy(
    const fs::path& directory) {
    return core::persistence::AmendedFile::read_documents(
        directory / kLegacyManifest, RecoveryStore::kMaxFileBytes, kMaxManifestBytes);
}

/// The object stores of the other sessions under the recovery root that
/// holds @p session, whose objects this session's may link.
std::vector<fs::path> peer_stores(const fs::path& session) {
    std::vector<fs::path> stores;
    const auto root = session.parent_path();
    if (root.filename() != "recovery") return stores;
    std::error_code ec;
    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->path() != session && fs::is_directory(it->path() / kObjects, ec))
            stores.push_back(it->path() / kObjects);
    }
    return stores;
}

} // namespace

RecoveryStore::RecoveryStore(fs::path directory)
    : directory_(normalized(directory)),
      objects_(directory_.parent_path() / kObjects, [session = directory_.parent_path()] { return peer_stores(session); }),
      manifest_file_(directory_ / kManifest, kManifestFormat),
      private_roots_{directory_, objects_.directory()} {
    const auto root = directory_.parent_path().parent_path();
    if (root == root_in(root.parent_path())) {
        private_roots_.push_back(root);
        private_roots_.push_back(root.parent_path() / "journals");
    }
}

std::expected<std::vector<fs::path>, std::string> RecoveryStore::turn_directories(const fs::path& session_root) {
    std::vector<fs::path> turns;
    std::error_code ec;
    for (fs::directory_iterator it(session_root, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->path().filename() != kObjects && it->is_directory(ec) && !it->is_symlink(ec))
            turns.push_back(normalized(it->path()));
    }
    if (ec) return std::unexpected(ec.message());
    std::ranges::sort(turns);
    return turns;
}

bool RecoveryStore::shares_objects() const {
    std::error_code ec;
    return !fs::is_directory(directory_ / kObjects, ec);
}

bool RecoveryStore::is_internal(const fs::path& path) const {
    // Callers pass normalized paths, as every root here is.
    return std::ranges::any_of(private_roots_, [&](const auto& root) {
        return core::utils::path::normalized_within(path, root);
    });
}

fs::path RecoveryStore::session_root(const fs::path& journal, std::string_view id) {
    return journal.empty() ? fs::path{} : session_root_in(journal.parent_path().parent_path(), id);
}

fs::path RecoveryStore::session_root_in(const fs::path& sessions_directory, std::string_view id) {
    if (sessions_directory.empty() || id.empty() || !std::ranges::all_of(id, [](unsigned char c) {
        return std::isalnum(c) || c == '-' || c == '_';
    })) return {};
    return root_in(sessions_directory) / id;
}

fs::path RecoveryStore::root_in(const fs::path& sessions_directory) {
    return sessions_directory / "recovery";
}

fs::path RecoveryStore::new_directory(const fs::path& root) {
    return root / std::format("{}-{}", std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count(), core::utils::random_uuid_v4());
}

std::expected<RecoverySnapshot, std::string> RecoveryStore::read(const fs::path& path) {
    auto file = core::utils::read_regular_file(path, kMaxFileBytes);
    if (!file) return std::unexpected(file.error());
    RecoverySnapshot snapshot;
    if (file->permissions) {
        snapshot.image = {core::utils::crypto::sha256_hex(file->bytes),
                          static_cast<unsigned>(*file->permissions)};
        snapshot.bytes = std::move(file->bytes);
        snapshot.stamp = file->stamp;
    }
    return snapshot;
}

bool RecoveryStore::has_manifest(const fs::path& directory) {
    std::error_code ec;
    return fs::is_regular_file(directory / kManifest, ec) || has_legacy_manifest(directory);
}

bool RecoveryStore::has_legacy_manifest(const fs::path& directory) {
    std::error_code ec;
    return fs::is_regular_file(directory / kLegacyManifest, ec);
}

std::vector<fs::path> RecoveryStore::manifest_files(const fs::path& directory) {
    return {directory / kManifest, directory / kLegacyManifest,
            core::persistence::AmendedFile::log_path(directory / kLegacyManifest)};
}

std::expected<bool, std::string> RecoveryStore::migrate(const fs::path& directory) {
    const auto legacy = directory / kLegacyManifest;
    std::error_code ec;
    if (fs::is_regular_file(directory / kManifest, ec)) {
        // Written after it: what is left is stale.
        core::persistence::AmendedFile::remove(legacy);
        return false;
    }
    auto documents = read_legacy(directory);
    if (!documents) return std::unexpected(documents.error());
    const auto modified = core::persistence::AmendedFile::last_written(legacy);
    if (!*documents || !modified) return false;

    // The same documents in the same order: every change still applies to
    // the manifest it was recorded against, whatever their size.
    const auto bundle = directory / kManifest;
    core::persistence::BundleFile file(bundle, kManifestFormat, std::numeric_limits<std::uint64_t>::max());
    if (auto written = file.replace((*documents)->snapshot); !written)
        return std::unexpected(written.error());
    for (const auto& change : (*documents)->records) {
        if (!file.amend(change)) {
            fs::remove(bundle, ec);
            return std::unexpected("Cannot write " + bundle.string());
        }
    }
    fs::last_write_time(bundle, *modified, ec);  // Retention dates the turn by it.
    const auto read_back = core::persistence::BundleFile::read(bundle, kManifestFormat.kind, kMaxManifestBytes);
    if (ec || !read_back || !*read_back || (*read_back)->snapshot != (*documents)->snapshot
        || (*read_back)->records != (*documents)->records) {
        fs::remove(bundle, ec);
        return std::unexpected("The bundle written for " + legacy.string() + " does not read back as it.");
    }
    core::persistence::AmendedFile::remove(legacy);
    return true;
}

std::expected<RecoverySnapshot, std::string> RecoveryStore::identify(const fs::path& path) {
    return ObjectStore::identify(path, kMaxFileBytes);
}

std::expected<RecoverySnapshot, std::string> RecoveryStore::store_original(
    const fs::path& path, std::size_t max_bytes) const {
    return objects_.store(path, std::min(max_bytes, kMaxFileBytes));
}

void RecoveryStore::sync_objects() const {
    objects_.sync();
}

ObjectStore RecoveryStore::readable_objects() const {
    return ObjectStore(shares_objects() ? objects_.directory() : directory_ / kObjects);
}

std::expected<std::string, std::string> RecoveryStore::original(const RecoveryImage& image) const {
    return readable_objects().read(image.hash, kMaxFileBytes);
}

bool RecoveryStore::has_object(const RecoveryImage& image) const {
    return readable_objects().contains(image.hash);
}

void RecoveryStore::mark_ambiguous() const {
    fs::create_directories(directory_);
    fs::permissions(directory_, fs::perms::owner_all);
    std::string error;
    if (!core::utils::atomic_write_file(directory_ / "ambiguous", "ambiguous\n", &error))
        throw std::runtime_error(error);
}

void RecoveryStore::save(const RecoveryManifest& manifest, Sync sync) const {
    using Durability = core::persistence::BundleFile::Durability;
    if (fs::create_directories(directory_)) fs::permissions(directory_, fs::perms::owner_all);
    // A manifest names every file a workspace inventory found, so rewriting it
    // for each tool call wrote megabytes a call: only the change is recorded.
    if (committed_ && committed_->workspace == manifest.workspace) {
        auto change = manifest_json::encode_change(*committed_, manifest);
        if (!change && (sync == Sync::Later || manifest_file_.sync())) return;
        // A first inventory belongs in the manifest itself: compressed, it
        // could fit the record budget of a tiny one and be replayed on
        // every load instead.
        const bool new_inventory = committed_->roots.empty() && !manifest.roots.empty();
        if (change && !new_inventory &&
            manifest_file_.amend(*change, sync == Sync::Now ? Durability::Immediate : Durability::Deferred)) {
            committed_ = manifest;
            return;
        }
    }
    committed_.reset();
    const auto written = manifest_file_.replace(manifest_json::encode(manifest));
    if (!written) throw std::runtime_error("Cannot persist recovery manifest: " + written.error());
    // The bundle supersedes what an older build wrote.
    core::persistence::AmendedFile::remove(directory_ / kLegacyManifest);
    committed_ = manifest;
}

std::expected<RecoveryManifest, std::string> RecoveryStore::load(const fs::path& workspace) const {
    std::string snapshot;
    std::vector<std::string> changes;
    auto bundle = core::persistence::BundleFile::read(directory_ / kManifest, kManifestFormat.kind, kMaxManifestBytes);
    if (bundle && *bundle) {
        snapshot = std::move((*bundle)->snapshot);
        changes = std::move((*bundle)->records);
    } else if (bundle) {  // None yet: an older build may have written one.
        if (auto legacy = read_legacy(directory_); legacy && *legacy) {
            snapshot = std::move((*legacy)->snapshot);
            changes = std::move((*legacy)->records);
        }
    }
    if (snapshot.empty()) return std::unexpected("Recovery manifest is missing or unreadable.");
    auto result = manifest_json::decode(snapshot, workspace, kLimits);
    if (!result) return result;
    for (const auto& change : changes) {
        if (auto applied = manifest_json::apply_change(change, *result, kLimits); !applied)
            return std::unexpected(applied.error());
    }
    std::error_code marker_error;
    result->ambiguous_ownership |= fs::exists(directory_ / "ambiguous", marker_error) || bool(marker_error);
    return result;
}

void RecoveryStore::acknowledge() const {
    std::error_code ec;
    if (fs::exists(directory_ / "attached", ec)) return;
    std::string error;
    if (!core::utils::atomic_write_file(directory_ / "attached", "", &error))
        throw std::runtime_error(error);
}

void RecoveryStore::retain(const fs::path& workspace) const {
    // A listing that failed proves nothing unreferenced: nothing is swept.
    auto directories = turn_directories(directory_.parent_path());
    if (!directories) return;
    std::vector<std::pair<fs::path, RecoveryManifest>> turns;
    bool all_known = true;
    for (auto& directory : *directories) {
        auto manifest = RecoveryStore(directory).load(workspace);
        // Unreadable, another workspace's, or still recording objects it does
        // not list yet: any of them may need what no manifest names.
        if (!manifest || (directory != directory_ && manifest->phase == RecoveryPhase::Recording)) all_known = false;
        if (!manifest) continue;
        turns.emplace_back(std::move(directory), std::move(*manifest));
    }
    // Newest first; this turn and running ones are kept whatever their age.
    std::ranges::reverse(turns);
    std::size_t completed = 0;
    std::error_code ec;
    std::erase_if(turns, [&](const auto& turn) {
        const auto& [directory, manifest] = turn;
        if (directory == directory_ || manifest.phase == RecoveryPhase::Recording) return false;
        if (++completed < kRetainedTurns) return false;
        fs::remove_all(directory, ec);
        return true;
    });
    if (!all_known) return;
    std::set<std::string_view> referenced;
    for (const auto& entry : turns | std::views::values
                               | std::views::transform(&RecoveryManifest::entries) | std::views::join
                               | std::views::values) {
        referenced.insert(entry.before.hash);
        referenced.insert(entry.after.hash);
    }
    objects_.sweep(referenced);
}

} // namespace core::changes
