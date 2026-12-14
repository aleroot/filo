#include "DocumentImage.hpp"

#include "TerminalImages.hpp"

#include <ftxui/dom/node.hpp>
#include <ftxui/screen/color.hpp>
#include <ftxui/screen/screen.hpp>

#include <zlib.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <utility>

namespace tui {
namespace {

using ftxui::Color;

/// Pixels decoded at most (256 MiB of RGBA): larger pictures are refused.
constexpr std::uint64_t kMaxDecodedPixels = 64ULL * 1024 * 1024;

constexpr std::string_view kPngSignature = "\x89PNG\r\n\x1a\n";

[[nodiscard]] std::string_view image_kind(std::string_view header) {
    if (header.starts_with(kPngSignature)) return "PNG";
    if (header.starts_with("BM")) return "BMP";
    return {};
}

/// Pixels as decoded: straight (not premultiplied) RGBA, row by row.
struct Decoded {
    int width = 0;
    int height = 0;
    std::vector<std::uint8_t> rgba;
};

[[nodiscard]] std::uint32_t read_be32(std::string_view bytes, std::size_t at) {
    const auto* p = reinterpret_cast<const unsigned char*>(bytes.data() + at);
    return std::uint32_t{p[0]} << 24 | std::uint32_t{p[1]} << 16 | std::uint32_t{p[2]} << 8 | p[3];
}

[[nodiscard]] unsigned read_be16(std::string_view bytes, std::size_t at) {
    const auto* p = reinterpret_cast<const unsigned char*>(bytes.data() + at);
    return unsigned{p[0]} << 8 | p[1];
}

[[nodiscard]] std::uint32_t read_le32(std::string_view bytes, std::size_t at) {
    const auto* p = reinterpret_cast<const unsigned char*>(bytes.data() + at);
    return std::uint32_t{p[3]} << 24 | std::uint32_t{p[2]} << 16 | std::uint32_t{p[1]} << 8 | p[0];
}

[[nodiscard]] unsigned read_le16(std::string_view bytes, std::size_t at) {
    const auto* p = reinterpret_cast<const unsigned char*>(bytes.data() + at);
    return unsigned{p[1]} << 8 | p[0];
}

/// Inflates the zlib stream @p input into exactly @p output.size() bytes.
/// False when it is corrupt or holds fewer bytes; anything past is ignored.
[[nodiscard]] bool inflate_exact(std::string_view input, std::vector<std::uint8_t>& output) {
    z_stream stream{};
    if (inflateInit(&stream) != Z_OK) return false;
    stream.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(input.data()));
    stream.avail_in = static_cast<uInt>(input.size());
    stream.next_out = output.data();
    stream.avail_out = static_cast<uInt>(output.size());
    const int status = inflate(&stream, Z_FINISH);
    const bool filled = stream.avail_out == 0
        && (status == Z_STREAM_END || status == Z_OK || status == Z_BUF_ERROR);
    inflateEnd(&stream);
    return filled;
}

[[nodiscard]] std::uint8_t paeth(int left, int up, int up_left) {
    const int estimate = left + up - up_left;
    const int to_left = std::abs(estimate - left);
    const int to_up = std::abs(estimate - up);
    const int to_up_left = std::abs(estimate - up_left);
    if (to_left <= to_up && to_left <= to_up_left) return static_cast<std::uint8_t>(left);
    return static_cast<std::uint8_t>(to_up <= to_up_left ? up : up_left);
}

/// Undoes PNG filter @p filter on @p row, given the row above (@p previous,
/// null for a pass's first row). False for an unknown filter.
[[nodiscard]] bool unfilter(std::uint8_t filter, std::uint8_t* row, const std::uint8_t* previous,
                            std::size_t length, std::size_t pixel_bytes) {
    const auto up = [&](std::size_t i) -> int { return previous != nullptr ? previous[i] : 0; };
    const auto left = [&](std::size_t i) -> int { return i >= pixel_bytes ? row[i - pixel_bytes] : 0; };
    const auto up_left = [&](std::size_t i) -> int {
        return previous != nullptr && i >= pixel_bytes ? previous[i - pixel_bytes] : 0;
    };
    switch (filter) {
        case 0: return true;
        case 1: for (std::size_t i = 0; i < length; ++i) row[i] = static_cast<std::uint8_t>(row[i] + left(i)); return true;
        case 2: for (std::size_t i = 0; i < length; ++i) row[i] = static_cast<std::uint8_t>(row[i] + up(i)); return true;
        case 3:
            for (std::size_t i = 0; i < length; ++i) {
                row[i] = static_cast<std::uint8_t>(row[i] + (left(i) + up(i)) / 2);
            }
            return true;
        case 4:
            for (std::size_t i = 0; i < length; ++i) {
                row[i] = static_cast<std::uint8_t>(row[i] + paeth(left(i), up(i), up_left(i)));
            }
            return true;
        default: return false;
    }
}

/// Sample @p index of @p row at @p depth bits, as stored.
[[nodiscard]] unsigned png_sample(const std::uint8_t* row, std::size_t index, int depth) {
    if (depth == 8) return row[index];
    if (depth == 16) return unsigned{row[2 * index]} << 8 | row[2 * index + 1];
    const std::size_t bit = index * static_cast<std::size_t>(depth);
    const int shift = 8 - depth - static_cast<int>(bit % 8);
    return (row[bit / 8] >> shift) & ((1U << depth) - 1);
}

/// A stored sample of @p depth bits as 8 bits.
[[nodiscard]] std::uint8_t png_to_8(unsigned value, int depth) {
    if (depth == 16) return static_cast<std::uint8_t>(value >> 8);
    if (depth == 8) return static_cast<std::uint8_t>(value);
    return static_cast<std::uint8_t>(value * 255 / ((1U << depth) - 1));
}

/// PNG (ISO/IEC 15948): every colour type and bit depth, interlaced or not.
/// Ancillary chunks other than tRNS (gamma, colour profiles) are ignored, and
/// so are CRCs: a damaged picture shows damaged rather than not at all.
[[nodiscard]] std::optional<Decoded> decode_png(std::string_view bytes) {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    int depth = 0;
    int color = 0;
    int interlace = 0;
    std::string_view palette;
    std::string_view transparency;
    std::string compressed;
    bool header = false;
    for (std::size_t at = kPngSignature.size();;) {
        if (bytes.size() - at < 12) return std::nullopt;  // No IEND.
        const std::uint32_t length = read_be32(bytes, at);
        if (length > bytes.size() - at - 12) return std::nullopt;
        const auto type = bytes.substr(at + 4, 4);
        const auto data = bytes.substr(at + 8, length);
        at += 12 + std::size_t{length};
        if (!header) {
            if (type != "IHDR" || length != 13) return std::nullopt;
            width = read_be32(data, 0);
            height = read_be32(data, 4);
            depth = static_cast<unsigned char>(data[8]);
            color = static_cast<unsigned char>(data[9]);
            interlace = static_cast<unsigned char>(data[12]);
            if (data[10] != 0 || data[11] != 0 || interlace > 1) return std::nullopt;
            header = true;
        } else if (type == "PLTE") {
            palette = data;
        } else if (type == "tRNS") {
            transparency = data;
        } else if (type == "IDAT") {
            compressed.append(data);
        } else if (type == "IEND") {
            break;
        }
    }

    int channels = 0;
    switch (color) {
        case 0: channels = 1; if (depth != 1 && depth != 2 && depth != 4 && depth != 8 && depth != 16) return std::nullopt; break;
        case 3: channels = 1; if (depth != 1 && depth != 2 && depth != 4 && depth != 8) return std::nullopt; break;
        case 2: channels = 3; if (depth != 8 && depth != 16) return std::nullopt; break;
        case 4: channels = 2; if (depth != 8 && depth != 16) return std::nullopt; break;
        case 6: channels = 4; if (depth != 8 && depth != 16) return std::nullopt; break;
        default: return std::nullopt;
    }
    if (color == 3 && (palette.empty() || palette.size() % 3 != 0 || palette.size() > 256 * 3)) {
        return std::nullopt;
    }
    if (width == 0 || height == 0 || width > 0x7fffffffU || height > 0x7fffffffU
        || std::uint64_t{width} * height > kMaxDecodedPixels) {
        return std::nullopt;
    }

    // Adam7 passes as {x0, y0, dx, dy}; a plain picture is one pass.
    constexpr std::array<std::array<std::uint32_t, 4>, 7> kAdam7{{
        {0, 0, 8, 8}, {4, 0, 8, 8}, {0, 4, 4, 8}, {2, 0, 4, 4},
        {0, 2, 2, 4}, {1, 0, 2, 2}, {0, 1, 1, 2},
    }};
    constexpr std::array<std::array<std::uint32_t, 4>, 1> kWhole{{{0, 0, 1, 1}}};
    const std::span<const std::array<std::uint32_t, 4>> passes =
        interlace == 1 ? std::span<const std::array<std::uint32_t, 4>>(kAdam7)
                       : std::span<const std::array<std::uint32_t, 4>>(kWhole);
    const auto bits = static_cast<std::uint64_t>(channels) * depth;
    const auto pass_size = [&](const std::array<std::uint32_t, 4>& pass) {
        const std::uint64_t columns = width > pass[0] ? (width - pass[0] + pass[2] - 1) / pass[2] : 0;
        const std::uint64_t rows = height > pass[1] ? (height - pass[1] + pass[3] - 1) / pass[3] : 0;
        return std::array<std::uint64_t, 3>{columns, rows, (columns * bits + 7) / 8};
    };
    std::uint64_t total = 0;
    for (const auto& pass : passes) {
        const auto [columns, rows, stride] = pass_size(pass);
        if (columns != 0) total += rows * (1 + stride);
    }
    // Deflate expands at most 1032:1, so a header claiming more pixels than
    // the data could hold is refused before anything is allocated for them.
    if (total > (std::uint64_t{compressed.size()} + 1) * 1032) return std::nullopt;
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(total));
    if (!inflate_exact(compressed, raw)) return std::nullopt;

    Decoded image{.width = static_cast<int>(width),
                  .height = static_cast<int>(height),
                  .rgba = std::vector<std::uint8_t>(std::size_t{width} * height * 4)};
    const auto pixel_bytes = static_cast<std::size_t>(std::max<std::uint64_t>(1, bits / 8));
    const std::size_t palette_entries = palette.size() / 3;
    const auto clear_key = [&](std::size_t sample) { return read_be16(transparency, 2 * sample); };
    std::size_t position = 0;
    for (const auto& pass : passes) {
        const auto [columns, rows, stride] = pass_size(pass);
        if (columns == 0) continue;
        const std::uint8_t* previous = nullptr;
        for (std::uint64_t r = 0; r < rows; ++r) {
            std::uint8_t* row = raw.data() + position + 1;
            if (!unfilter(raw[position], row, previous, stride, pixel_bytes)) return std::nullopt;
            const std::size_t y = pass[1] + r * pass[3];
            for (std::uint64_t c = 0; c < columns; ++c) {
                auto* out = image.rgba.data() + (y * width + pass[0] + c * pass[2]) * 4;
                const auto at = static_cast<std::size_t>(c) * channels;
                const auto sample = [&](int k) { return png_sample(row, at + k, depth); };
                switch (color) {
                    case 0: {
                        const unsigned gray = sample(0);
                        out[0] = out[1] = out[2] = png_to_8(gray, depth);
                        out[3] = transparency.size() >= 2 && gray == clear_key(0) ? 0 : 255;
                        break;
                    }
                    case 2: {
                        const unsigned r8 = sample(0), g8 = sample(1), b8 = sample(2);
                        out[0] = png_to_8(r8, depth);
                        out[1] = png_to_8(g8, depth);
                        out[2] = png_to_8(b8, depth);
                        out[3] = transparency.size() >= 6 && r8 == clear_key(0)
                                && g8 == clear_key(1) && b8 == clear_key(2) ? 0 : 255;
                        break;
                    }
                    case 3: {
                        const unsigned index = sample(0);
                        if (index < palette_entries) {
                            for (int k = 0; k < 3; ++k) {
                                out[k] = static_cast<std::uint8_t>(palette[index * 3 + k]);
                            }
                        }  // An index past the palette stays black.
                        out[3] = index < transparency.size()
                            ? static_cast<std::uint8_t>(transparency[index]) : 255;
                        break;
                    }
                    case 4:
                        out[0] = out[1] = out[2] = png_to_8(sample(0), depth);
                        out[3] = png_to_8(sample(1), depth);
                        break;
                    default:
                        for (int k = 0; k < 4; ++k) out[k] = png_to_8(sample(k), depth);
                        break;
                }
            }
            previous = row;
            position += 1 + static_cast<std::size_t>(stride);
        }
    }
    return image;
}

/// BMP with an uncompressed 24- or 32-bit bitmap, the kind tools write; the
/// fourth byte of a 32-bit pixel is ignored, as most readers do.
[[nodiscard]] std::optional<Decoded> decode_bmp(std::string_view bytes) {
    if (bytes.size() < 54) return std::nullopt;
    const std::uint32_t offset = read_le32(bytes, 10);
    const auto width = static_cast<std::int32_t>(read_le32(bytes, 18));
    const auto stored_height = static_cast<std::int32_t>(read_le32(bytes, 22));
    const unsigned bits = read_le16(bytes, 28);
    if (read_le32(bytes, 14) < 40 || read_le32(bytes, 30) != 0 || (bits != 24 && bits != 32)
        || width <= 0 || stored_height == 0 || stored_height == INT32_MIN) {
        return std::nullopt;
    }
    // A negative height means the rows are stored top down.
    const bool top_down = stored_height < 0;
    const auto height = static_cast<std::uint64_t>(top_down ? -stored_height : stored_height);
    if (static_cast<std::uint64_t>(width) * height > kMaxDecodedPixels) return std::nullopt;
    const std::uint64_t stride = (static_cast<std::uint64_t>(width) * (bits / 8) + 3) / 4 * 4;
    if (offset > bytes.size() || stride * height > bytes.size() - offset) return std::nullopt;

    Decoded image{.width = width,
                  .height = static_cast<int>(height),
                  .rgba = std::vector<std::uint8_t>(static_cast<std::size_t>(width) * height * 4)};
    const auto* data = reinterpret_cast<const std::uint8_t*>(bytes.data() + offset);
    for (std::uint64_t y = 0; y < height; ++y) {
        const auto* in = data + (top_down ? y : height - 1 - y) * stride;
        auto* out = image.rgba.data() + y * static_cast<std::uint64_t>(width) * 4;
        for (std::int32_t x = 0; x < width; ++x, in += bits / 8, out += 4) {
            out[0] = in[2];
            out[1] = in[1];
            out[2] = in[0];
            out[3] = 255;
        }
    }
    return image;
}

/// @p source (premultiplied RGBA, @p width × @p height) averaged into
/// @p to_width × @p to_height: every kept pixel is the mean of the ones it
/// covers, so a reduced picture keeps its detail as tone instead of aliasing.
[[nodiscard]] std::vector<std::uint8_t> resample(const std::vector<std::uint8_t>& source,
                                                 int width, int height,
                                                 int to_width, int to_height) {
    std::vector<std::uint8_t> out(static_cast<std::size_t>(to_width) * to_height * 4);
    for (int ty = 0; ty < to_height; ++ty) {
        const int y0 = static_cast<int>(static_cast<long long>(ty) * height / to_height);
        const int y1 = std::max(y0 + 1,
            static_cast<int>(static_cast<long long>(ty + 1) * height / to_height));
        for (int tx = 0; tx < to_width; ++tx) {
            const int x0 = static_cast<int>(static_cast<long long>(tx) * width / to_width);
            const int x1 = std::max(x0 + 1,
                static_cast<int>(static_cast<long long>(tx + 1) * width / to_width));
            unsigned long long sum[4] = {};
            for (int y = y0; y < y1; ++y) {
                const auto* row = source.data() + (static_cast<std::size_t>(y) * width + x0) * 4;
                for (int x = x0; x < x1; ++x, row += 4) {
                    for (int c = 0; c < 4; ++c) sum[c] += row[c];
                }
            }
            const auto count = static_cast<unsigned long long>(y1 - y0) * (x1 - x0);
            auto* dst = out.data() + (static_cast<std::size_t>(ty) * to_width + tx) * 4;
            for (int c = 0; c < 4; ++c) {
                dst[c] = static_cast<std::uint8_t>((sum[c] + count / 2) / count);
            }
        }
    }
    return out;
}

class DocumentImageNode final : public ftxui::Node {
public:
    explicit DocumentImageNode(std::shared_ptr<const DocumentImage> image)
        : image_(std::move(image)) {}

    void ComputeRequirement() override {
        requirement_ = ftxui::Requirement{};
        requirement_.flex_grow_x = 1;
        requirement_.flex_grow_y = 1;
        requirement_.flex_shrink_x = 1;
        requirement_.flex_shrink_y = 1;
    }

    void Render(ftxui::Screen& screen) override {
        draw_picture(screen, box_, image_, [&] { draw_blocks(screen); });
    }

private:
    void draw_blocks(ftxui::Screen& screen) {
        const auto& image = *image_;
        const int columns = box_.x_max - box_.x_min + 1;
        const int rows = box_.y_max - box_.y_min + 1;
        if (columns <= 0 || rows <= 0 || image.width <= 0 || image.height <= 0) return;

        // A cell is about twice as tall as it is wide, so each half of one
        // is a square pixel.
        const double scale = std::min({static_cast<double>(columns) / image.width,
                                       2.0 * rows / image.height, 1.0});
        const int width = std::clamp(static_cast<int>(std::lround(image.width * scale)), 1, columns);
        const int height =
            std::clamp(static_cast<int>(std::lround(image.height * scale)), 1, 2 * rows);
        auto& scaled = image.scaled;
        if (scaled.width != width || scaled.height != height || scaled.rgba.empty()) {
            scaled = {.width = width,
                      .height = height,
                      .rgba = width == image.width && height == image.height
                          ? image.rgba
                          : resample(image.rgba, image.width, image.height, width, height)};
        }

        const int left = box_.x_min + (columns - width) / 2;
        for (int y = 0; y < height; y += 2) {
            const int cell_y = box_.y_min + y / 2;
            for (int x = 0; x < width; ++x) {
                const int cell_x = left + x;
                if (!screen.stencil.Contain(cell_x, cell_y)) continue;
                auto& cell = screen.PixelAt(cell_x, cell_y);
                cell.character = "▀";
                cell.foreground_color = color_at(scaled, x, y);
                cell.background_color =
                    y + 1 < height ? color_at(scaled, x, y + 1) : Color(Color::Default);
            }
        }
    }

    /// The pixel over a checkerboard, which shows through where it is clear.
    [[nodiscard]] static Color color_at(const DocumentImage::Scaled& scaled, int x, int y) {
        const auto* p = scaled.rgba.data() + (static_cast<std::size_t>(y) * scaled.width + x) * 4;
        const unsigned check = ((x / 4 + y / 4) & 1) != 0 ? 0x66 : 0x99;
        const unsigned clear = 255U - p[3];
        const auto over = [&](std::uint8_t c) {
            return static_cast<std::uint8_t>(std::min(255U, c + (check * clear + 127) / 255));
        };
        return Color::RGB(over(p[0]), over(p[1]), over(p[2]));
    }

    std::shared_ptr<const DocumentImage> image_;
};

} // namespace

bool looks_like_document_image(std::string_view header) {
    return !image_kind(header).empty();
}

std::optional<DocumentImage> decode_document_image(std::string_view bytes) {
    const auto kind = image_kind(bytes);
    if (kind.empty() || bytes.size() > kMaxDocumentImageBytes) return std::nullopt;
    auto decoded = kind == "PNG" ? decode_png(bytes) : decode_bmp(bytes);
    if (!decoded) return std::nullopt;
    const int width = decoded->width;
    const int height = decoded->height;
    auto& rgba = decoded->rgba;
    for (std::size_t i = 0; i < rgba.size(); i += 4) {
        const unsigned alpha = rgba[i + 3];
        if (alpha == 255) continue;
        for (std::size_t c = 0; c < 3; ++c) {
            rgba[i + c] = static_cast<std::uint8_t>((rgba[i + c] * alpha + 127) / 255);
        }
    }

    DocumentImage image{.source_width = width, .source_height = height, .kind = std::string(kind)};
    if (bytes.size() <= kMaxTerminalImageBytes) image.file_bytes = std::string(bytes);
    const int longest = std::max(width, height);
    if (longest > DocumentImage::kMaxSide) {
        image.width = std::max(1, static_cast<int>(
            static_cast<long long>(width) * DocumentImage::kMaxSide / longest));
        image.height = std::max(1, static_cast<int>(
            static_cast<long long>(height) * DocumentImage::kMaxSide / longest));
        image.rgba = resample(rgba, width, height, image.width, image.height);
    } else {
        image.width = width;
        image.height = height;
        image.rgba = std::move(rgba);
    }
    return image;
}

ftxui::Element render_document_image(std::shared_ptr<const DocumentImage> image) {
    return std::make_shared<DocumentImageNode>(std::move(image));
}

} // namespace tui
