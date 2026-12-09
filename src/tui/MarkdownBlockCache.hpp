#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

#include <ftxui/dom/elements.hpp>

namespace tui {

/// Lets the markdown rendered inside it reuse blocks drawn for the same owner
/// in an earlier frame.
///
/// A streamed answer is rendered again on every frame, yet only its last block
/// changes: rebuilding, laying out and drawing all the others made each frame
/// cost O(answer), so one long answer cost O(answer²) to stream. Inside a
/// scope, render_markdown keeps each finished block drawn at the width it was
/// last given and replays those cells; only new or changed blocks are built.
/// The last block of a document is never cached: while a model streams it is
/// the one still growing, and caching each of its versions would only churn.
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

/// The cached form of the block named by @p key, or nothing.
[[nodiscard]] std::optional<ftxui::Element> find(const std::string& key);

/// Caches @p built under @p key and returns the element to place in the tree.
/// @p rebuild builds the same element again: the cache keeps only the block's
/// cells, and needs the element for a new width or a selection.
/// A block that would not fit the cache's budget (the blocks the current
/// build uses are never evicted for it) is returned as built, uncached.
/// @p source_lines and @p source_bytes size the block before it is laid out.
[[nodiscard]] ftxui::Element remember(std::string key,
                                      std::size_t source_lines,
                                      std::size_t source_bytes,
                                      ftxui::Element built,
                                      std::function<ftxui::Element()> rebuild);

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
