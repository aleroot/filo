#include "VideoFile.hpp"
#include "ReadTypes.hpp"
#include "../../llm/Models.hpp"
#include "../../net/NetworkTraffic.hpp"  // format_bytes: unit-agnostic size text.
#include "../../utils/AsciiUtils.hpp"
#include "../../utils/JsonUtils.hpp"
#include "../../utils/JsonWriter.hpp"

#include <array>
#include <cmath>
#include <format>
#include <fstream>
#include <system_error>
#include <utility>

namespace core::tools::read {
namespace {

using core::net::format_bytes;

// The containers kimi-code reads as videos (core/src/llm/protocol/kit/media.ts).
constexpr std::array<std::pair<std::string_view, std::string_view>, 10> kVideoTypes = {{
    {".mp4", "video/mp4"},
    {".m4v", "video/mp4"},
    {".mov", "video/quicktime"},
    {".webm", "video/webm"},
    {".mkv", "video/x-matroska"},
    {".avi", "video/x-msvideo"},
    {".mpg", "video/mpeg"},
    {".mpeg", "video/mpeg"},
    {".flv", "video/x-flv"},
    {".3gp", "video/3gpp"},
}};

[[nodiscard]] std::string_view video_mime(const std::filesystem::path& path) {
    const auto extension = path.extension().string();
    for (const auto& [candidate, mime] : kVideoTypes) {
        if (core::utils::ascii::iequals(extension, candidate)) return mime;
    }
    return {};
}

} // namespace

bool has_video_extension(const std::filesystem::path& path) {
    return !video_mime(path).empty();
}

std::optional<std::string> read_video_file(std::string_view requested,
                                           const std::filesystem::path& resolved) {
    const auto mime = video_mime(resolved);
    std::error_code ec;
    const auto size = std::filesystem::file_size(resolved, ec);
    if (mime.empty() || ec) return std::nullopt;
    if (size == 0) {
        return format_read_error(requested, resolved.string(), "the video file is empty.");
    }
    if (size > core::llm::kMaxLocalVideoBytes) {
        return format_read_error(requested, resolved.string(), std::format(
            "the video is {}, past the {} a model accepts. Cut a shorter or smaller clip "
            "(e.g. ffmpeg -ss <start> -t <seconds> -i <in> <out>.mp4), then read it.",
            format_bytes(size), format_bytes(core::llm::kMaxLocalVideoBytes)));
    }
    std::ifstream input(resolved, std::ios::binary);
    if (!input) return std::nullopt;
    const auto timing = core::llm::mp4_timing(input);
    const auto seconds = timing ? std::optional<double>(timing->seconds) : std::nullopt;

    const auto length = seconds
        ? std::format(", {}s", static_cast<long long>(std::lround(*seconds)))
        : std::string();
    core::utils::JsonWriter writer;
    {
        auto object = writer.object();
        writer.kv_str("kind", "video").comma()
            .kv_str("path", resolved.string()).comma()
            .kv_str("mime_type", mime).comma()
            .kv_num("bytes", size).comma();
        if (seconds) writer.kv_num("duration_seconds", static_cast<long long>(std::lround(*seconds))).comma();
        writer.kv_str("content", std::format(
            "[Video {}: {}, {}{}. The video is attached to this result as video input; "
            "if you cannot see it, the active model does not accept video.]",
            requested, mime, format_bytes(size), length));
    }
    return std::move(writer).take();
}

std::optional<DescribedVideo> load_described_video(std::string& result) {
    namespace json = core::utils::json;
    if (json::string_field(result, "kind") != "video") return std::nullopt;
    DescribedVideo described{
        .path = json::string_field(result, "path"),
        .mime_type = json::string_field(result, "mime_type"),
    };
    const auto size = json::first_int64_field(result, {"bytes"});
    if (described.path.empty() || !core::llm::is_video_mime(described.mime_type) || !size) {
        return std::nullopt;
    }
    std::error_code ec;
    if (std::filesystem::file_size(described.path, ec) == static_cast<std::uintmax_t>(*size) && !ec) {
        return described;
    }
    result = format_read_error(described.path, described.path,
        "the file changed while it was being read and no longer holds the video described. Read it again.");
    return std::nullopt;
}

} // namespace core::tools::read
