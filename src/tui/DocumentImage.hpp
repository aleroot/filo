#pragma once

#include <ftxui/dom/elements.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tui {

/// A picture the document reader shows: decoded once when the file is read,
/// reduced to at most kMaxSide pixels a side (no pane is wider than that in
/// half-cells), and drawn with half blocks so any colour terminal shows it.
struct DocumentImage {
    static constexpr int kMaxSide = 1024;

    /// The file's own size, for the caption.
    int source_width = 0;
    int source_height = 0;
    /// "PNG" or "BMP".
    std::string kind;
    /// The file itself, for a terminal that draws pictures (TerminalImages);
    /// empty when larger than kMaxTerminalImageBytes.
    std::string file_bytes;

    /// Kept pixels: premultiplied RGBA, row by row.
    int width = 0;
    int height = 0;
    std::vector<std::uint8_t> rgba;

    /// The last size drawn, scaled, since a frame is drawn far more often
    /// than the pane changes size. Only the UI thread draws.
    struct Scaled {
        int width = 0;
        int height = 0;
        std::vector<std::uint8_t> rgba;
    };
    mutable Scaled scaled;
};

/// Files larger than this are not decoded.
inline constexpr std::size_t kMaxDocumentImageBytes = 64 * 1024 * 1024;
/// Files larger than this are not kept to hand to the terminal whole.
inline constexpr std::size_t kMaxTerminalImageBytes = 16 * 1024 * 1024;

/// Whether @p header (the file's first bytes) starts like a picture the
/// reader decodes.
[[nodiscard]] bool looks_like_document_image(std::string_view header);

/// @p bytes decoded, or nothing when they are not a picture the reader
/// decodes (PNG; uncompressed 24- or 32-bit BMP) or one too large to hold.
[[nodiscard]] std::optional<DocumentImage> decode_document_image(std::string_view bytes);

/// @p image fitted into the space it is given, keeping its proportions, never
/// enlarged, centred across. Transparent parts show a checkerboard.
[[nodiscard]] ftxui::Element render_document_image(std::shared_ptr<const DocumentImage> image);

} // namespace tui
