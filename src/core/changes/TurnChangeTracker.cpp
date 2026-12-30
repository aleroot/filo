#include "TurnChangeTracker.hpp"
#include "TurnRecovery.hpp"
#include "WorkspaceInventory.hpp"

#include "../tools/ToolDiffUtils.hpp"
#include "../utils/FileStamp.hpp"
#include "../utils/PathUtils.hpp"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <fstream>
#include <iterator>
#include <numeric>
#include <ranges>
#include <set>
#include <sstream>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace core::changes {
namespace {

namespace fs = std::filesystem;
using core::tools::detail::kFnvOffsetBasis;
using core::tools::detail::kMaxToolDiffInputBytes;

/// What one retained line hash costs, so both the allowance and the check that
/// spends it agree on the price.
constexpr std::size_t kBytesPerLineHash = sizeof(std::uint64_t);
// Every file an inventory lists can have its original captured.
static_assert(TurnChangeTracker::kMaxWorkspaceFiles == TurnRecovery::kMaxWorkspaceFiles);

/// Additions and deletions of one change, when they could be established.
using Counts = std::optional<std::pair<std::size_t, std::size_t>>;

std::uint64_t fnv1a(std::string_view bytes,
                    std::uint64_t seed = kFnvOffsetBasis) {
    std::uint64_t hash = seed;
    for (const unsigned char byte : bytes) {
        hash ^= byte;
        hash *= 1099511628211ull;
    }
    return hash;
}

std::string canonical_string(const fs::path& path) {
    std::string key = core::utils::path::normalized(path).generic_string();
    while (key.size() > 1 && key.ends_with('/')) {
        key.pop_back();
    }
    return key;
}

/// Lines in `text`, counted the way a unified diff counts them: a final line
/// without a terminator is still a line.
std::size_t count_lines(std::string_view text) {
    std::size_t lines = static_cast<std::size_t>(std::ranges::count(text, '\n'));
    if (!text.empty() && text.back() != '\n') {
        ++lines;
    }
    return lines;
}

} // namespace

struct TurnChangeTracker::BackgroundState {
    std::mutex mutex;
    std::condition_variable finished;
    std::size_t active = 0;
};

TurnChangeTracker::BackgroundWork::BackgroundWork(std::shared_ptr<BackgroundState> state)
    : state_(std::move(state)) {
    std::lock_guard lock(state_->mutex);
    ++state_->active;
}

TurnChangeTracker::BackgroundWork::~BackgroundWork() {
    {
        std::lock_guard lock(state_->mutex);
        --state_->active;
    }
    state_->finished.notify_all();
}

std::unique_ptr<TurnChangeTracker::BackgroundWork> TurnChangeTracker::reserve_background_work() {
    return std::unique_ptr<BackgroundWork>(new BackgroundWork(background_));
}

TurnChangeTracker::TurnChangeTracker(fs::path display_root, std::shared_ptr<MutationObservations> observations)
    : TurnChangeTracker(std::move(display_root), Limits{}, std::move(observations)) {}

TurnChangeTracker::TurnChangeTracker(fs::path display_root, Limits limits,
                                   std::shared_ptr<MutationObservations> observations)
    : background_(std::make_shared<BackgroundState>()),
      observations_(observations ? std::move(observations) : std::make_shared<MutationObservations>()),
      display_root_(canonical_string(display_root)),
      limits_(limits), workspace_roots_{display_root_} {
}

void TurnChangeTracker::set_workspace_roots(std::vector<fs::path> roots) {
    std::lock_guard lock(mutex_);
    workspace_roots_ = std::move(roots);
}
void TurnChangeTracker::set_observation_filter(ObservationFilter filter) {
    std::lock_guard lock(mutex_);
    observation_filter_ = std::move(filter);
}

void TurnChangeTracker::widen_scope(std::vector<fs::path> roots, ObservationFilter filter) {
    std::lock_guard lock(mutex_);
    // No filter observes everything: widening to it, or from it, leaves none.
    if (!filter) {
        observation_filter_ = {};
    } else if (observation_filter_) {
        observation_filter_ = [narrow = std::move(observation_filter_),
                               wide = std::move(filter)](const fs::path& path, bool canonical) {
            return narrow(path, canonical) || wide(path, canonical);
        };
    }
    std::erase_if(roots, [&](const fs::path& root) {
        return root.empty() || std::ranges::contains(workspace_roots_, root);
    });
    if (roots.empty()) return;
    workspace_roots_.insert(workspace_roots_.end(), roots.begin(), roots.end());
    if (unbounded_observed_) {
        observation_windows_.push_back(observations_->observe(observation_owner_, roots, true));
    }
    // Before the first inventory there is no baseline to extend: that
    // inventory walks every root, these included.
    if (!workspace_observed_) return;
    auto inventory = workspace_inventory(roots, limits_.max_workspace_files,
        [&](const auto& path) { return observable_unlocked(path, true); });
    partial_enumeration_ |= inventory.partial();
    inventory_complete_ = inventory_complete_ && inventory.complete;
    if (recovery_) {
        recovery_->before_workspace(inventory.paths, workspace_roots_, inventory_complete_);
    }
    for (const auto& path : inventory.paths) {
        const Key key = path.generic_string();  // Canonical already.
        if (files_.contains(key)) continue;
        Snapshot current = found_unlocked(path, Claim::Inventory);
        track_unlocked(key, current);
        store_current_unlocked(key, std::move(current));
    }
}

void TurnChangeTracker::set_recovery(std::shared_ptr<TurnRecovery> recovery) {
    std::lock_guard lock(mutex_);
    if (!observation_windows_.empty())
        throw std::logic_error("Recovery must be configured before observing mutations.");
    observation_owner_ = std::make_shared<MutationObservations::Owner>([recovery] {
        if (recovery) recovery->mark_ambiguous();
    });
    recovery_ = std::move(recovery);
}
void TurnChangeTracker::note_process_group(int group) {
    std::lock_guard lock(mutex_);
    if (recovery_) recovery_->process_group(group);
}
void TurnChangeTracker::finish_recovery() {
    std::lock_guard lock(mutex_);
    observations_->close(observation_owner_);
    observation_windows_.clear();
    unbounded_observed_ = false;
    if (recovery_) recovery_->finish();
}

TurnChangeTracker::Stat TurnChangeTracker::stat_of(const fs::path& path) {
    const auto stamp = core::utils::FileStamp::of(path);
    return {.exists = stamp.exists(), .regular = stamp.regular(), .size = stamp.size,
            .stamp = stamp.identity, .mode = stamp.mode & 0777};
}

std::size_t TurnChangeTracker::usable_share(std::size_t limit, Claim claim) noexcept {
    return claim == Claim::Inventory ? limit / 2 : limit;
}

std::size_t TurnChangeTracker::remaining_bytes_unlocked(Claim claim) const {
    // A single file may overshoot the bound: the check reserves one copy while
    // a path seen for the first time is retained twice, as baseline and as
    // current. Saturating keeps that from wrapping into an endless budget.
    const auto limit = usable_share(limits_.max_tracked_bytes, claim);
    return limit - std::min(limit, tracked_bytes_);
}

std::size_t TurnChangeTracker::remaining_hash_bytes_unlocked(Claim claim) const {
    const auto limit = usable_share(limits_.max_hashed_bytes, claim);
    return limit - std::min(limit, hashed_bytes_);
}

TurnChangeTracker::Snapshot TurnChangeTracker::read_unlocked(const fs::path& path,
                                                            const Reclaimable& reclaimable,
                                                            Claim claim) {
    const auto stat = stat_of(path);
    if (!stat.exists) {
        return {};
    }

    Snapshot snapshot{.state = Snapshot::State::Opaque, .stamp = stat.stamp, .mode = stat.mode};
    if (!stat.regular || stat.stamp == 0) {
        // Not a regular file, or its size and mtime could not be read: nothing
        // to diff, and no cheap way to notice a change either.
        return snapshot;
    }

    std::ifstream in(path, std::ios::binary);
    return content_unlocked(in, stat.size, std::move(snapshot), reclaimable, claim);
}

TurnChangeTracker::Snapshot TurnChangeTracker::content_unlocked(std::istream& in,
                                                               std::uint64_t size,
                                                               Snapshot snapshot,
                                                               const Reclaimable& reclaimable,
                                                               Claim claim) {
    const bool oversized = size > kMaxToolDiffInputBytes;
    if (oversized || size > remaining_bytes_unlocked(claim) + reclaimable.text) {
        // The bytes are not kept, so this change cannot be diffed: one file is
        // beyond any diff Filo shows, or the turn has retained all it may. One
        // bounded look still says how many lines the file held and whether it
        // was text at all, so the summary can report the size of a change it
        // cannot show, and name a binary file as binary rather than as a
        // casualty of the budget.
        const auto scan = scan_without_retaining(in);
        snapshot.fingerprint = snapshot.stamp;
        if (scan && !scan->text) {
            // A binary file is not read to the end, so its head cannot identify
            // it: size and mtime stay the only cheap witness of a change.
            snapshot.opaque_as = FileChangeContent::Binary;
            return snapshot;
        }
        snapshot.opaque_as = oversized ? FileChangeContent::TooLarge
                                       : FileChangeContent::BudgetSpent;
        if (scan) {
            snapshot.lines = scan->lines;
            // The bytes were read to count them, so they can also identify the
            // file: a rewrite that changes nothing is then not a change, which
            // a size-and-mtime stamp would call one.
            snapshot.fingerprint = scan->fingerprint;
            // Line hashes are retained memory like text, and charged to an
            // allowance of their own: they are what this file is counted from
            // once its bytes are gone, so a turn that has spent its text budget
            // is exactly the turn that still needs them.
            if (scan->line_hashes.size() * kBytesPerLineHash
                <= remaining_hash_bytes_unlocked(claim) + reclaimable.hashes) {
                snapshot.line_hashes = std::move(scan->line_hashes);
            }
        }
        // The file is still listed and still detected as changed: its content
        // label says what detail it lacks, so the file list stays complete.
        return snapshot;
    }

    if (!in) {
        return snapshot;
    }
    std::string bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    if (!core::tools::detail::is_text_like_for_diff(bytes)) {
        snapshot.fingerprint = fnv1a(bytes);
        return snapshot;
    }
    const auto lines = count_lines(bytes);
    return {.state = Snapshot::State::Text,
            .text = std::move(bytes),
            .lines = lines,
            .stamp = snapshot.stamp, .mode = snapshot.mode};
}

TurnChangeTracker::Snapshot TurnChangeTracker::found_unlocked(const fs::path& path, Claim claim) {
    if (recovery_ && recovery_->captured(path)) {
        if (const auto stat = stat_of(path); stat.regular && stat.stamp != 0) {
            return {.state = Snapshot::State::Stored, .stamp = stat.stamp, .mode = stat.mode};
        }
    }
    return read_unlocked(path, {}, claim);
}

void TurnChangeTracker::load_baseline_unlocked(Snapshot& baseline, const Key& key) {
    if (baseline.state != Snapshot::State::Stored) {
        return;
    }
    Snapshot found{.state = Snapshot::State::Opaque, .opaque_as = FileChangeContent::BudgetSpent,
                   .fingerprint = baseline.stamp,
                   .stamp = baseline.stamp, .mode = baseline.mode};
    const auto image = recovery_->captured(key);
    if (auto bytes = image ? recovery_->original(*image)
                           : std::expected<std::string, std::string>(std::unexpect, "not captured")) {
        const auto size = bytes->size();
        std::istringstream in(std::move(*bytes));
        found = content_unlocked(in, size, std::move(found), {});
    } else {
        // The capture is unreadable: the change is still listed, without detail.
        partial_enumeration_ = true;
    }
    charge_unlocked(found);
    baseline = std::move(found);
}

std::optional<TurnChangeTracker::Scan> TurnChangeTracker::scan_without_retaining(
    std::istream& in) {
    if (!in) {
        return std::nullopt;
    }
    Scan scan;
    std::array<char, 64 * 1024> buffer{};
    std::uint64_t seen = 0;
    std::uint64_t hash = kFnvOffsetBasis;
    bool trailing_text = false;  // A last line without a terminator.
    bool first_chunk = true;
    bool hashing = true;  // Until the file shows more lines than one keeps.
    core::tools::detail::LineHasher hasher;
    while (in) {
        in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const auto count = static_cast<std::size_t>(in.gcount());
        if (count == 0) {
            break;
        }
        seen += count;
        if (seen > kMaxCountedFileBytes) {
            return std::nullopt;
        }
        const std::string_view chunk(buffer.data(), count);
        // Text or binary is decided by the head of the file, exactly where the
        // retained path decides it; reading on only counts lines and identifies
        // the content they came from.
        if (first_chunk && !core::tools::detail::is_text_like_for_diff(chunk)) {
            scan.text = false;
            return scan;
        }
        first_chunk = false;
        scan.lines += static_cast<std::size_t>(std::ranges::count(chunk, '\n'));
        hash = fnv1a(chunk, hash);
        trailing_text = chunk.back() != '\n';
        if (hashing) {
            hasher.feed(chunk);
            if (hasher.hashes.size() >= kMaxHashedLines) {
                // More lines than one summary hashes. Hashes of only the first
                // lines would count only part of a change, so they are given up
                // whole.
                hashing = false;
                hasher.hashes.clear();
            }
        }
    }
    scan.lines += trailing_text ? 1 : 0;
    scan.fingerprint = hash;
    if (hashing) {
        hasher.finish();
        scan.line_hashes = std::move(hasher.hashes);
    }
    return scan;
}

TurnChangeTracker::Reclaimable TurnChangeTracker::reclaimable_for_unlocked(
    const Key& key) const {
    const auto known = files_.find(key);
    return known == files_.end()
        ? Reclaimable{}
        : Reclaimable{.text = known->second.current.text.size(), .hashes = hash_bytes(known->second.current)};
}

std::size_t TurnChangeTracker::hash_bytes(const Snapshot& snapshot) noexcept {
    return snapshot.line_hashes ? snapshot.line_hashes->size() * kBytesPerLineHash : 0;
}

void TurnChangeTracker::charge_unlocked(const Snapshot& snapshot) noexcept {
    tracked_bytes_ += snapshot.text.size();
    hashed_bytes_ += hash_bytes(snapshot);
}

void TurnChangeTracker::release_unlocked(const Snapshot& snapshot) noexcept {
    tracked_bytes_ -= snapshot.text.size();
    hashed_bytes_ -= hash_bytes(snapshot);
}

void TurnChangeTracker::track_unlocked(const Key& key, Snapshot baseline) {
    charge_unlocked(baseline);
    files_.try_emplace(key, Tracked{.baseline = std::move(baseline)});
}

void TurnChangeTracker::forget_unlocked(const Key& key) noexcept {
    if (const auto known = files_.find(key); known != files_.end()) {
        release_unlocked(known->second.baseline);
        release_unlocked(known->second.current);
        files_.erase(known);
    }
}

void TurnChangeTracker::store_current_unlocked(const Key& key, Snapshot snapshot) {
    auto& file = files_.at(key);  // Every observed path has its baseline first.
    if (snapshot.state != Snapshot::State::Stored) {
        load_baseline_unlocked(file.baseline, key);  // The file is no longer as the turn found it.
    }
    release_unlocked(file.current);  // Superseded content is released.
    charge_unlocked(snapshot);
    file.current = std::move(snapshot);
}

TurnChangeTracker::Key TurnChangeTracker::key_for(const fs::path& path) const {
    return canonical_string(path);
}

TurnChangeTracker::Expansion TurnChangeTracker::expand_unlocked(const Key& root) const {
    Expansion expansion;
    std::error_code ec;
    if (fs::is_directory(root, ec)) {
        auto it = fs::recursive_directory_iterator(
            root, fs::directory_options::skip_permission_denied, ec);
        for (; !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
            if (it->is_directory(ec) && it->path().filename() == ".git") {
                it.disable_recursion_pending();
            } else if (it->is_regular_file(ec)) {
                if (expansion.keys.size() >= limits_.max_files_per_directory) {
                    // More files exist than one summary enumerates. Stop, and
                    // let the caller report the summary as partial rather than
                    // presenting a short list as a complete one.
                    expansion.complete = false;
                    break;
                }
                expansion.keys.push_back(it->path().lexically_normal().generic_string());
            }
        }
    } else {
        expansion.keys.push_back(root);
    }

    // Files seen earlier under a directory that is now gone or changed.
    const std::string prefix = root + '/';
    for (auto it = files_.lower_bound(prefix);
         it != files_.end() && it->first.starts_with(prefix);
         ++it) {
        expansion.keys.push_back(it->first);
    }
    std::ranges::sort(expansion.keys);
    expansion.keys.erase(
        std::ranges::unique(expansion.keys).begin(), expansion.keys.end());
    return expansion;
}

void TurnChangeTracker::reconcile_known_unlocked() {
    // Nothing is inserted or erased below, so iterating in place is safe.
    for (const auto& [key, file] : files_) {
        // Metadata only: a path whose stamp did not move is not read.
        if (stat_of(key).stamp == file.current.stamp) {
            continue;
        }
        store_current_unlocked(
            key, read_unlocked(key, reclaimable_for_unlocked(key)));
    }
}

void TurnChangeTracker::observe(const MutationScope& scope, Observation when) {
    std::lock_guard lock(mutex_);
    if (when == Observation::Before) {
        if (scope.unbounded && !unbounded_observed_) {
            observation_windows_.push_back(observations_->observe(observation_owner_, workspace_roots_, true));
            unbounded_observed_ = true;
        }
        if (!scope.paths.empty())
            observation_windows_.push_back(observations_->observe(observation_owner_, scope.paths));
    }
    if (scope.unbounded) {
        // The tool could have written anywhere. Everything the turn already
        // knows is brought up to date; what it created from nothing cannot be
        // discovered, so the summary is flagged — and names the tool — rather
        // than trusted as whole.
        unscoped_mutations_ = true;
        note_unscoped_tool_unlocked(scope.tool);
        observe_workspace_unlocked(when);
        reconcile_known_unlocked();
    }
    for (const auto& path : scope.paths) {
        const Key root = key_for(path);
        auto expansion = expand_unlocked(root);
        // Expansion follows a symlinked file to list it: resolve every key.
        std::erase_if(expansion.keys, [&](const auto& path) { return !observable_unlocked(path, false); });
        partial_enumeration_ |= !expansion.complete;
        if (recovery_) {
            std::vector<fs::path> paths(expansion.keys.begin(), expansion.keys.end());
            if (when == Observation::Before) recovery_->before(paths);
            else {
                std::vector<fs::path> created;
                if (expansion.complete) for (const auto& path : paths)
                    if (!files_.contains(path.generic_string())) created.push_back(path);
                recovery_->after(paths, created);
            }
        }
        for (const auto& key : expansion.keys) {
            if (when == Observation::Before && unchanged_unlocked(key)) {
                // Before a write, a path the turn has not seen change is still
                // its own pre-image. It is found again for the tool that names
                // it: recovery has just captured it, so its bytes are read back
                // only if the write changes it, and a file an inventory could
                // not afford to hold gets the allowance kept for named files.
                forget_unlocked(key);
                Snapshot found = found_unlocked(key, Claim::Named);
                track_unlocked(key, found);
                store_current_unlocked(key, std::move(found));
                continue;
            }
            Snapshot snapshot = read_unlocked(key, reclaimable_for_unlocked(key));
            if (!files_.contains(key)) {
                // A path met for the first time after the mutation was not seen
                // before it, so what it held then is unknown: an empty baseline
                // reports it as the change it is, and lets a move pair it with
                // the origin it came from. Before the mutation, what is on disk
                // is the pre-image.
                track_unlocked(key, when == Observation::After ? Snapshot{} : snapshot);
            }
            store_current_unlocked(key, std::move(snapshot));
        }
    }
    for (const auto& [source, destination] : scope.moves) {
        record_move_unlocked(key_for(source), key_for(destination));
    }
}

bool TurnChangeTracker::unchanged_unlocked(const Key& key) const {
    const auto known = files_.find(key);
    if (known == files_.end()) return true;  // Not seen yet, so not seen to change.
    const auto& [baseline, current] = known->second;
    return baseline.same_content_as(current) && stat_of(key).stamp == current.stamp;
}

void TurnChangeTracker::observe_workspace_unlocked(Observation when) {
    // A post-hook notification without a preceding capture cannot establish
    // what existed before the hook. Preserve the explicit coverage caveat.
    if (when == Observation::After && !workspace_observed_) {
        checkpoint_current_unlocked();
        return;
    }
    auto inventory = workspace_inventory(workspace_roots_, limits_.max_workspace_files,
        [&](const auto& path) { return observable_unlocked(path, true); });
    partial_enumeration_ |= inventory.partial();
    if (when == Observation::Before) {
        workspace_observed_ = true;
        inventory_complete_ = inventory.complete;
        if (recovery_) {
            recovery_->before_workspace(inventory.paths, workspace_roots_, inventory.complete);
        }
    }
    std::vector<fs::path> created;
    for (const auto& path : inventory.paths) {
        const Key key = path.generic_string();  // Canonical already.
        if (files_.contains(key)) continue;
        if (when == Observation::After && !inventory_complete_) continue;
        Snapshot current = when == Observation::Before ? found_unlocked(path, Claim::Inventory)
                                                        : read_unlocked(path, {});
        track_unlocked(key, when == Observation::Before ? current : Snapshot{});
        store_current_unlocked(key, std::move(current));
        if (when == Observation::After) created.push_back(path);
    }
    if (when == Observation::After) checkpoint_current_unlocked(created);
}

bool TurnChangeTracker::observable_unlocked(const fs::path& path, bool canonical) const {
    return (!recovery_ || recovery_->can_observe(path)) && (!observation_filter_ || observation_filter_(path, canonical));
}

void TurnChangeTracker::checkpoint_current_unlocked(std::span<const fs::path> created) {
    if (!recovery_) return;
    std::vector<fs::path> paths;
    paths.reserve(files_.size());
    for (const auto& key : files_ | std::views::keys) paths.emplace_back(key);
    recovery_->after(paths, created);
}

void TurnChangeTracker::note_unscoped_mutation(std::string tool) {
    observe(MutationScope{.unbounded = true, .tool = std::move(tool)}, Observation::After);
}

void TurnChangeTracker::settle() {
    {
        std::unique_lock lock(background_->mutex);
        if (!background_->finished.wait_for(lock, std::chrono::seconds(30),
                [this] { return background_->active == 0; }))
            throw std::runtime_error("This turn still has active background work.");
    }
    std::lock_guard lock(mutex_);
    if (!unscoped_mutations_) {
        return;
    }
    reconcile_known_unlocked();
    observe_workspace_unlocked(Observation::After);
}

void TurnChangeTracker::note_unscoped_tool_unlocked(std::string_view tool) {
    if (tool.empty() || unscoped_tools_.size() == kMaxUnscopedToolNames) {
        return;
    }
    if (std::ranges::find(unscoped_tools_, tool) == unscoped_tools_.end()) {
        unscoped_tools_.emplace_back(tool);
    }
}

void TurnChangeTracker::record_move_unlocked(const Key& source, const Key& destination) {
    const auto link = [this](const Key& from, const Key& to) {
        const auto from_now = files_.find(from);
        const auto to_now = files_.find(to);
        if (from_now == files_.end() || to_now == files_.end()
            || from_now->second.current.state != Snapshot::State::Missing
            || to_now->second.current.state == Snapshot::State::Missing) {
            return;  // The move did not happen (yet).
        }
        Key origin = from;
        if (const auto chained = origin_.find(from); chained != origin_.end()) {
            origin = chained->second;
            origin_.erase(chained);
        }
        origin_[to] = std::move(origin);
    };

    link(source, destination);
    const std::string prefix = source + '/';
    for (auto it = files_.lower_bound(prefix);
         it != files_.end() && it->first.starts_with(prefix);
         ++it) {
        link(it->first, destination + it->first.substr(source.size()));
    }
}

std::string TurnChangeTracker::display_path(const Key& key) const {
    const fs::path relative = fs::path(key).lexically_relative(display_root_);
    const std::string text = relative.generic_string();
    if (text.empty() || text == "." || text.starts_with("..")) {
        return key;
    }
    return text;
}

FileChangeContent TurnChangeTracker::no_diff_reason(const Snapshot& before,
                                                    const Snapshot& after) {
    const auto reason = [](const Snapshot& snapshot) {
        return snapshot.state == Snapshot::State::Opaque ? snapshot.opaque_as
                                                         : FileChangeContent::Text;
    };
    const auto left = reason(before);
    const auto right = reason(after);
    if (left == FileChangeContent::Text && right == FileChangeContent::Text) {
        return FileChangeContent::Text;
    }
    // Naming a file binary tells the reader more than naming the budget that
    // ran out, so the more specific reason wins.
    for (const auto candidate : {FileChangeContent::Binary, FileChangeContent::TooLarge}) {
        if (left == candidate || right == candidate) {
            return candidate;
        }
    }
    return FileChangeContent::BudgetSpent;
}

Counts TurnChangeTracker::counted_without_diff(const Snapshot& before,
                                              const Snapshot& after,
                                              core::tools::detail::WorkBudget& budget) {
    // The hashes one side can be counted from: the ones a read kept when it
    // could not keep the bytes, or the ones its retained text still yields.
    // Borrowed where they already exist, so counting a file the turn could not
    // afford does not copy what it dropped.
    const auto hashes_of = [](const Snapshot& snapshot,
                              std::vector<std::uint64_t>& owned)
        -> std::optional<std::span<const std::uint64_t>> {
        switch (snapshot.state) {
            case Snapshot::State::Text:
                owned = core::tools::detail::hash_text_lines(snapshot.text);
                return std::span<const std::uint64_t>{owned};
            case Snapshot::State::Opaque:
                if (snapshot.line_hashes) {
                    return std::span<const std::uint64_t>{*snapshot.line_hashes};
                }
                return std::nullopt;
            case Snapshot::State::Missing:
            case Snapshot::State::Stored:
                return std::nullopt;
        }
        return std::nullopt;
    };
    std::vector<std::uint64_t> before_owned;
    std::vector<std::uint64_t> after_owned;
    const auto lhs = hashes_of(before, before_owned);
    const auto rhs = hashes_of(after, after_owned);
    if (!lhs || !rhs) {
        return std::nullopt;
    }
    return core::tools::detail::count_line_edits(*lhs, *rhs, budget);
}

FileChange TurnChangeTracker::describe(FileChangeKind kind,
                                       const Key& from,
                                       const Key& to,
                                       ReportBudget& budget) const {
    const Snapshot& before = files_.at(from).baseline;
    const Snapshot& after = files_.at(to).current;

    FileChange change{.kind = kind, .path = display_path(to)};
    if (kind == FileChangeKind::Renamed) {
        change.previous_path = display_path(from);
    }

    // A change with no diff still has an exact size when a file simply appeared
    // or disappeared: its lines were counted even though its bytes were not
    // kept. A modification has no such shortcut, so it takes whatever the
    // caller could establish, and reports no counts rather than guess.
    const auto undiffed = [&](FileChangeContent reason, Counts counts) {
        change.content = reason;
        if (kind == FileChangeKind::Added) {
            change.added = after.lines.value_or(0);
        } else if (kind == FileChangeKind::Deleted) {
            change.deleted = before.lines.value_or(0);
        } else if (counts) {
            change.added = counts->first;
            change.deleted = counts->second;
        }
        return change;
    };
    // What the per-line hashes both sides kept can still be searched for: the
    // numbers a change no diff was built for. One file gets one search's worth
    // of the report's allowance, so a change beyond the bound of a single
    // search costs that bound and no more, and the files after it are left an
    // allowance to be counted from.
    const auto hashed_counts = [&] {
        const auto allowance = std::min(core::tools::detail::kMaxMyersWorkUnits,
                                        budget.count_work.remaining());
        core::tools::detail::WorkBudget search(allowance);
        auto counts = counted_without_diff(before, after, search);
        budget.count_work.charge(allowance - search.remaining());
        return counts;
    };

    const auto opaque = [](const Snapshot& snapshot) {
        return snapshot.state == Snapshot::State::Opaque;
    };
    if (opaque(before) || opaque(after)) {
        return undiffed(no_diff_reason(before, after), hashed_counts());
    }
    if (before.text == after.text) {
        return change;  // A pure rename.
    }
    if (budget.diff_bytes == 0) {
        return undiffed(FileChangeContent::BudgetSpent, hashed_counts());
    }
    auto outcome = core::tools::detail::build_unified_diff_detailed(
        change.path, before.text, after.text);
    if (!outcome.has_diff()) {
        // Beyond what one diff may align or emit. Where the alignment finished
        // and only the text was unaffordable, its numbers came back anyway.
        // Where it did not, the hashes both sides kept are aligned on the
        // report's own allowance, which may still have room for it.
        return undiffed(FileChangeContent::TooLarge,
                        outcome.counts ? outcome.counts : hashed_counts());
    }
    if (outcome.diff->size() > budget.diff_bytes) {
        // This one file would spend the whole turn's remaining detail budget.
        // The search that built it already proved the numbers, so they survive
        // the text being dropped.
        return undiffed(FileChangeContent::BudgetSpent, outcome.counts);
    }
    budget.diff_bytes -= outcome.diff->size();
    // A diff that fit the turn's budget was measured to build it, so its
    // numbers came back with it.
    change.added = outcome.counts->first;
    change.deleted = outcome.counts->second;
    change.diff = std::move(*outcome.diff);
    return change;
}

TurnChanges TurnChangeTracker::changes() const {
    std::lock_guard lock(mutex_);
    TurnChanges result;
    // Only what bounded the file list makes it partial. A recovery checkpoint
    // that could not capture every original limits revert, which refuses
    // those files by name; it does not hide a change from this list.
    if (recovery_) result.recovery_path = recovery_->directory().string();
    result.partial_enumeration = partial_enumeration_;
    result.unscoped_mutations = unscoped_mutations_;
    result.ambiguous_ownership = observation_owner_->ambiguous();
    result.workspace_observed = workspace_observed_;
    result.unscoped_tools = unscoped_tools_;
    ReportBudget budget{.diff_bytes = limits_.max_diff_bytes,
                        .count_work = core::tools::detail::WorkBudget(limits_.max_count_work)};
    std::set<Key> reported;

    const auto missing = [](const Snapshot& snapshot) {
        return snapshot.state == Snapshot::State::Missing;
    };
    for (const auto& [destination, origin] : origin_) {
        if (destination == origin
            || !missing(files_.at(origin).current) || missing(files_.at(destination).current)
            || missing(files_.at(origin).baseline) || !missing(files_.at(destination).baseline)) {
            continue;
        }
        result.files.push_back(
            describe(FileChangeKind::Renamed, origin, destination, budget));
        reported.insert(origin);
        reported.insert(destination);
    }

    for (const auto& [key, file] : files_) {
        const Snapshot& before = file.baseline;
        const Snapshot& after = file.current;
        if (reported.contains(key) || before.same_content_as(after)) {
            continue;
        }
        const auto kind = missing(before) ? FileChangeKind::Added
            : missing(after)              ? FileChangeKind::Deleted
                                          : FileChangeKind::Modified;
        result.files.push_back(describe(kind, key, key, budget));
    }

    // Detail given up at report time is carried by each file's content label.
    std::ranges::sort(result.files, {}, &FileChange::path);
    return result;
}

} // namespace core::changes
