#include "MarkdownBlockCache.hpp"

#include "CellRaster.hpp"
#include "ElementLayout.hpp"

#include <algorithm>
#include <cstdint>
#include <list>
#include <memory>
#include <unordered_map>
#include <utility>

#include <ftxui/dom/node.hpp>
#include <ftxui/dom/requirement.hpp>
#include <ftxui/dom/selection.hpp>
#include <ftxui/screen/box.hpp>
#include <ftxui/screen/screen.hpp>

namespace tui {
namespace {

/// Cells the cached rasters may hold per thread (~2.4 MB at 20 bytes a cell):
/// a long streamed answer (40 KB is ~95k cells at 180 columns).
constexpr std::size_t kMaxCachedCells = 120'000;
constexpr std::size_t kMaxCachedBlocks = 1'024;

/// The width blocks were last laid out at: admission estimates a new block's
/// cells with it, since a block is only laid out after it is cached.
constexpr int kDefaultLayoutWidth = 80;
thread_local int g_last_width = kDefaultLayoutWidth;

/// One finished block: its cells at the last width asked, and how to build
/// its element again. The element tree is several times the size of its cells
/// and is only needed for a new width or a selection, so it is not kept.
struct BlockEntry {
    markdown_reuse::Rebuild rebuild;
    /// The element the block was first built as, until it is first drawn.
    ftxui::Element inner;
    /// The boxes of the block's links, relative to its top-left cell, as of
    /// the last width it was drawn at. `inner` reports into it.
    std::shared_ptr<markdown_reuse::Hitboxes> link_boxes;
    std::shared_ptr<const markdown_reuse::BlockLinks> links;
    int width = -1;
    ftxui::Requirement requirement;
    std::optional<CellRaster> raster;
    /// The cache's cell count while the entry is cached; null once evicted.
    std::size_t* cell_total = nullptr;
    /// What the cache counts for this entry: an estimate until it is drawn.
    std::size_t accounted = 0;

    [[nodiscard]] std::size_t cells() const {
        return raster ? raster->cell_count() : 0;
    }

    /// Lays the block out at @p w and draws it once. True when it was redrawn.
    bool ensure(int w) {
        if (w == width) return false;
        if (!inner) link_boxes->clear();
        auto element = inner ? std::move(inner) : rebuild(link_boxes.get());
        inner.reset();
        const int height = layout_element(element, w, 0, 0);
        requirement = element->requirement();
        auto canvas = CellRaster::make_canvas(w, height);
        element->Render(canvas);
        raster.emplace();
        raster->capture(canvas);
        width = w;
        g_last_width = w;
        if (cell_total != nullptr) {
            *cell_total = *cell_total - accounted + cells();
        }
        accounted = cells();
        return true;
    }
};

struct CacheState {
    struct Item {
        std::string key;
        std::string owner;
        std::shared_ptr<BlockEntry> entry;
        /// The scope (epoch) that last used this block.
        std::uint64_t used = 0;
    };
    std::list<Item> lru;  // front: most recently used
    std::unordered_map<std::string_view, std::list<Item>::iterator> index;
    /// Cached blocks per owner, so forgetting an owner with none is free.
    std::unordered_map<std::string, std::size_t> owners;
    std::size_t cells = 0;
    std::size_t hits = 0;
    /// Advances with every outermost scope: one card build.
    std::uint64_t epoch = 0;

    [[nodiscard]] bool over_budget(std::size_t extra_cells = 0,
                                   std::size_t extra_blocks = 0) const {
        return cells + extra_cells > kMaxCachedCells
            || lru.size() + extra_blocks > kMaxCachedBlocks;
    }

    void erase(std::list<Item>::iterator item) {
        cells -= item->entry->accounted;
        item->entry->cell_total = nullptr;
        if (const auto owner = owners.find(item->owner);
            owner != owners.end() && --owner->second == 0) {
            owners.erase(owner);
        }
        index.erase(item->key);
        lru.erase(item);
    }

    /// Evicts least recently used blocks first, but not the current build's:
    /// a card visits its blocks in the same order every frame, and evicting
    /// those least recently used ones would make every lookup miss (the
    /// cyclic-access trap of LRU) while churning rasters.
    void evict_over_budget() {
        while (!lru.empty() && over_budget() && lru.back().used != epoch) {
            erase(std::prev(lru.end()));
        }
        // Still over: the current card alone does not fit (its blocks were
        // admitted on an estimate). Drop its most recently used blocks, the
        // later ones; the earlier blocks keep hitting on every frame and the
        // dropped ones are refused admission next time.
        while (!lru.empty() && over_budget()) {
            erase(lru.begin());
        }
    }
};

thread_local CacheState g_cache;
thread_local int g_scope_depth = 0;
thread_local std::string g_scope_owner;
thread_local std::size_t g_call_ordinal = 0;
thread_local int g_block_depth = 0;

[[nodiscard]] bool same_layout(const ftxui::Requirement& a, const ftxui::Requirement& b) {
    return a.min_x == b.min_x && a.min_y == b.min_y
        && a.flex_grow_x == b.flex_grow_x && a.flex_grow_y == b.flex_grow_y
        && a.flex_shrink_x == b.flex_shrink_x && a.flex_shrink_y == b.flex_shrink_y;
}

/// Places a cached block in a tree. It reports the requirement the block had
/// at the width it is given and draws the cells kept for that width; only a
/// selection lays the real element out, so FTXUI can collect its text.
class CachedBlockNode final : public ftxui::Node {
public:
    CachedBlockNode(std::shared_ptr<BlockEntry> entry, markdown_reuse::Hitboxes* hitboxes)
        : entry_(std::move(entry)), hitboxes_(hitboxes) {}

    void ComputeRequirement() override {
        if (entry_->width >= 0) {
            requirement_ = entry_->requirement;
            return;
        }
        if (!entry_->inner) {
            entry_->link_boxes->clear();
            entry_->inner = entry_->rebuild(entry_->link_boxes.get());
        }
        entry_->inner->ComputeRequirement();
        requirement_ = entry_->inner->requirement();
    }

    void SetBox(ftxui::Box box) override {
        Node::SetBox(box);
        const int width = std::max(box.x_max - box.x_min + 1, 1);
        entry_->ensure(width);
        if (!same_layout(requirement_, entry_->requirement)) {
            // The width changed what the block needs (a paragraph wraps
            // differently); the parent must lay out again.
            needs_iteration_ = true;
        }
        selected_inner_.reset();
        // Where the links are now, as their reflect() would report it.
        if (hitboxes_ != nullptr) {
            for (const auto& [key, local] : *entry_->link_boxes) {
                auto placed = local;
                placed.Shift(box.x_min, box.y_min);
                (*hitboxes_)[key] = placed;
            }
        }
    }

    void Check(Status* status) override {
        if (needs_iteration_) {
            status->need_iteration = true;
            needs_iteration_ = false;
        }
    }

    void Select(ftxui::Selection& selection) override {
        if (ftxui::Box::Intersection(selection.GetBox(), box_).IsEmpty()) {
            return;
        }
        // Selection needs the real text nodes, laid out where this block is.
        selected_inner_ = entry_->rebuild(hitboxes_);
        layout_element(selected_inner_, std::max(box_.x_max - box_.x_min + 1, 1),
                       box_.x_min, box_.y_min);
        selected_inner_->Select(selection);
    }

    std::string GetSelectedContent(ftxui::Selection& selection) override {
        return selected_inner_ ? selected_inner_->GetSelectedContent(selection)
                               : std::string{};
    }

    void Render(ftxui::Screen& screen) override {
        // Clipped like reflect() clips: only what the screen shows is hit.
        if (hitboxes_ != nullptr) {
            for (const auto& [key, local] : *entry_->link_boxes) {
                auto& box = (*hitboxes_)[key];
                box = ftxui::Box::Intersection(screen.stencil, box);
            }
        }
        if (selected_inner_) {
            selected_inner_->Render(screen);
            return;
        }
        if (entry_->raster) {
            entry_->raster->layer_onto(screen, box_.x_min, box_.y_min,
                                       ftxui::Box::Intersection(box_, screen.stencil));
        }
    }

private:
    std::shared_ptr<BlockEntry> entry_;
    markdown_reuse::Hitboxes* hitboxes_ = nullptr;
    bool needs_iteration_ = false;
    ftxui::Element selected_inner_;
};

} // namespace

MarkdownReuseScope::MarkdownReuseScope(std::string_view owner) {
    if (g_scope_depth++ == 0) {
        g_scope_owner.assign(owner);
        g_call_ordinal = 0;
        ++g_cache.epoch;
    }
}

MarkdownReuseScope::~MarkdownReuseScope() {
    if (--g_scope_depth == 0) {
        g_scope_owner.clear();
        g_cache.evict_over_budget();
    }
}

namespace markdown_reuse {

std::optional<Call> begin_call() {
    if (g_scope_depth == 0 || g_block_depth > 0 || g_scope_owner.empty()) {
        return std::nullopt;
    }
    return Call{.owner = g_scope_owner, .ordinal = g_call_ordinal++};
}

BlockBuild::BlockBuild() {
    ++g_block_depth;
}

BlockBuild::~BlockBuild() {
    --g_block_depth;
}

std::optional<Found> find(const std::string& key, Hitboxes* hitboxes) {
    const auto found = g_cache.index.find(key);
    if (found == g_cache.index.end()) {
        return std::nullopt;
    }
    g_cache.lru.splice(g_cache.lru.begin(), g_cache.lru, found->second);
    found->second->used = g_cache.epoch;
    ++g_cache.hits;
    const auto& entry = found->second->entry;
    return Found{.element = std::make_shared<CachedBlockNode>(entry, hitboxes),
                 .links = entry->links};
}

Remembered remember(std::string key, BuiltBlock block, Hitboxes* hitboxes) {
    const std::size_t source_lines = block.source_lines;
    const std::size_t source_bytes = block.source_bytes;
    // A rough size, as the block is only laid out later: a row per source
    // line, plus wrapping.
    const auto width = static_cast<std::size_t>(std::max(g_last_width, 1));
    const std::size_t estimated_cells =
        (source_lines + source_bytes / width + 1) * width;
    g_cache.evict_over_budget();
    while (!g_cache.lru.empty() && g_cache.over_budget(estimated_cells, 1)
           && g_cache.lru.back().used != g_cache.epoch) {
        g_cache.erase(std::prev(g_cache.lru.end()));
    }
    if (g_cache.over_budget(estimated_cells, 1)) {
        // Full of blocks this build still uses: an answer longer than the
        // budget caches its first blocks and rebuilds the rest, rather than
        // evicting blocks it is about to need again.
        return {.element = std::move(block.element), .cached = false};
    }
    auto entry = std::make_shared<BlockEntry>();
    entry->inner = std::move(block.element);
    entry->rebuild = std::move(block.rebuild);
    entry->link_boxes = std::move(block.hitboxes);
    entry->links = std::make_shared<const BlockLinks>(std::move(block.links));
    entry->cell_total = &g_cache.cells;
    entry->accounted = estimated_cells;
    if (const auto stale = g_cache.index.find(key); stale != g_cache.index.end()) {
        g_cache.erase(stale->second);
    }
    g_cache.cells += estimated_cells;
    ++g_cache.owners[g_scope_owner];
    g_cache.lru.push_front(CacheState::Item{
        .key = std::move(key), .owner = g_scope_owner, .entry = entry, .used = g_cache.epoch});
    g_cache.index.emplace(g_cache.lru.front().key, g_cache.lru.begin());
    g_cache.evict_over_budget();
    return {.element = std::make_shared<CachedBlockNode>(std::move(entry), hitboxes),
            .cached = true};
}

void forget(std::string_view owner) {
    if (g_cache.owners.find(std::string(owner)) == g_cache.owners.end()) {
        return;
    }
    for (auto item = g_cache.lru.begin(); item != g_cache.lru.end();) {
        const auto next = std::next(item);
        if (item->owner == owner) {
            g_cache.erase(item);
        }
        item = next;
    }
}

void clear() {
    for (auto& item : g_cache.lru) {
        item.entry->cell_total = nullptr;
    }
    g_cache.index.clear();
    g_cache.lru.clear();
    g_cache.owners.clear();
    g_cache.cells = 0;
    g_cache.hits = 0;
    g_last_width = kDefaultLayoutWidth;
}

Stats stats() {
    return {.blocks = g_cache.lru.size(),
            .cells = g_cache.cells,
            .hits = g_cache.hits,
            .cell_budget = kMaxCachedCells};
}

} // namespace markdown_reuse
} // namespace tui
