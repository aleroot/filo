#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/box.hpp>

namespace tui {

/// Lets the markdown rendered inside it reuse blocks drawn for the same owner
/// in an earlier frame.
///
/// A streamed answer is rendered again on every frame, yet only its last block
/// changes: rebuilding, laying out and drawing all the others made each frame
/// cost O(answer), so one long answer cost O(answer²) to stream. Inside a
/// scope, render_markdown keeps each finished block drawn at the width it was
/// last given and replays those cells, with the boxes of the links they draw;
/// only new or changed blocks are built. A list is kept item by item, since a
/// long list is one block. The last block of a document (or the last item of
/// a list ending it) is never cached: while a model streams it is the one
/// still growing, and caching each of its versions would only churn.
///
/// The owner (a transcript message id) keeps two messages from sharing a
/// block's element: a selection lays a cached block out in place, which is
/// only safe while one tree holds it. Outside any scope nothing is cached.
/// Scopes are per thread and may nest; the outermost owner wins.
class MarkdownReuseScope final {
public:
    explicit MarkdownReuseScope(std::string_view owner);
    ~MarkdownReuseScope();

    MarkdownReuseScope(const MarkdownReuseScope&) = delete;
    MarkdownReuseScope& operator=(const MarkdownReuseScope&) = delete;
};

namespace markdown_reuse {

/// Where links report the boxes they were drawn in, keyed by
/// markdown_link_key().
using Hitboxes = std::unordered_map<std::string, ftxui::Box>;

/// The links a cached block draws, so a replay numbers the links after it
/// as building the block would have.
struct BlockLinks {
    std::vector<std::string> hrefs;
    /// Pieces drawn: a link that wraps is drawn in several.
    std::size_t parts = 0;
};

/// Identifies one render_markdown call inside a scope.
struct Call {
    std::string owner;
    std::size_t ordinal = 0;
};

/// The current call, or nothing when no scope is open or a block is being
/// built (markdown nested in a block is rebuilt with that block).
[[nodiscard]] std::optional<Call> begin_call();

/// Marks the building of one block, during which begin_call() reports no
/// scope.
class BlockBuild final {
public:
    BlockBuild();
    ~BlockBuild();
    BlockBuild(const BlockBuild&) = delete;
    BlockBuild& operator=(const BlockBuild&) = delete;
};

/// A cached block placed in a tree, and the links it draws.
struct Found {
    ftxui::Element element;
    std::shared_ptr<const BlockLinks> links;
};

/// The cached form of the block named by @p key, or nothing. Laid out, it
/// reports its links' boxes into @p hitboxes (when not null).
[[nodiscard]] std::optional<Found> find(const std::string& key, Hitboxes* hitboxes);

/// Builds a block again, recording its links' boxes into the map it is given
/// (which may be null).
using Rebuild = std::function<ftxui::Element(Hitboxes*)>;

/// A block just built, with what the cache needs to keep it.
struct BuiltBlock {
    ftxui::Element element;
    /// Where @p element's links report their boxes.
    std::shared_ptr<Hitboxes> hitboxes;
    BlockLinks links;
    /// Builds the same element again: the cache keeps only the block's
    /// cells, and needs the element for a new width or a selection.
    Rebuild rebuild;
    /// Size the block before it is laid out.
    std::size_t source_lines = 0;
    std::size_t source_bytes = 0;
};

struct Remembered {
    ftxui::Element element;
    /// False when the block did not fit the cache's budget: @p element is
    /// then the block as built, whose links report into BuiltBlock::hitboxes.
    bool cached = false;
};

/// Caches @p block under @p key and returns the element to place in the tree.
/// The cache keeps the block's link boxes relative to the block and, once it
/// is placed, reports them into @p hitboxes (when not null).
/// A block that would not fit the cache's budget (the blocks the current
/// build uses are never evicted for it) is returned as built, uncached.
[[nodiscard]] Remembered remember(std::string key, BuiltBlock block, Hitboxes* hitboxes);

/// Drops the blocks cached for @p owner: once a message stops streaming its
/// card is drawn from the transcript's own raster and the blocks would only
/// hold memory.
void forget(std::string_view owner);

/// Drops every cached block and the width new blocks are estimated at (tests,
/// and a theme switch is already in the key).
void clear();

/// Cached blocks and the cells their rasters hold, for tests and budgets.
struct Stats {
    std::size_t blocks = 0;
    std::size_t cells = 0;
    std::size_t hits = 0;
    std::size_t cell_budget = 0;
};
[[nodiscard]] Stats stats();

} // namespace markdown_reuse
} // namespace tui
