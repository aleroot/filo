#include "MediaFile.hpp"
#include "ReadTypes.hpp"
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

using core::llm::ContentPartType;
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

/// What differs between reading a video and reading a recording.
struct MediaKind {
    ContentPartType type;
    std::string_view kind;      ///< `kind` of the result.
    std::string_view label;     ///< How the result's text starts.
    std::string_view noun;      ///< What the model is told it was given.
    std::string_view sense;     ///< How a model takes it in.
    std::string_view cut_to;    ///< Extension of the clip the size error suggests.
    std::uintmax_t max_bytes;
};

constexpr MediaKind kVideo{ContentPartType::Video, "video", "Video", "video", "see", "mp4",
                           core::llm::kMaxLocalVideoBytes};
constexpr MediaKind kAudio{ContentPartType::Audio, "audio", "Audio", "recording", "hear", "mp3",
                           core::llm::kMaxLocalAudioBytes};

struct MediaType {
    const MediaKind* kind = nullptr;
    std::string_view mime;
};

[[nodiscard]] std::optional<MediaType> media_type(const std::filesystem::path& path) {
    const auto extension = path.extension().string();
    for (const auto& [candidate, mime] : kVideoTypes) {
        if (core::utils::ascii::iequals(extension, candidate)) return MediaType{&kVideo, mime};
    }
    if (const auto mime = core::llm::audio_mime_for_path(path); !mime.empty()) {
        return MediaType{&kAudio, mime};
    }
    return std::nullopt;
}

/// Seconds the file lasts, from a WAV header or an ISO base media `moov`.
[[nodiscard]] std::optional<double> media_seconds(std::ifstream& input) {
    if (const auto seconds = core::llm::wav_duration_seconds(input)) return seconds;
    input.clear();
    input.seekg(0);
    const auto timing = core::llm::mp4_timing(input);
    return timing ? std::optional<double>(timing->seconds) : std::nullopt;
}

} // namespace

bool has_media_extension(const std::filesystem::path& path) {
    return media_type(path).has_value();
}

std::optional<std::string> read_media_file(std::string_view requested,
                                           const std::filesystem::path& resolved) {
    const auto type = media_type(resolved);
    std::error_code ec;
    const auto size = std::filesystem::file_size(resolved, ec);
    if (!type || ec) return std::nullopt;
    const MediaKind& kind = *type->kind;
    if (size == 0) {
        return format_read_error(requested, resolved.string(),
                                 std::format("the {} file is empty.", kind.kind));
    }
    if (size > kind.max_bytes) {
        return format_read_error(requested, resolved.string(), std::format(
            "the {} is {}, past the {} a model accepts. Cut a shorter or smaller clip "
            "(e.g. ffmpeg -ss <start> -t <seconds> -i <in> <out>.{}), then read it.",
            kind.noun, format_bytes(size), format_bytes(kind.max_bytes), kind.cut_to));
    }
    std::ifstream input(resolved, std::ios::binary);
    if (!input) return std::nullopt;
    const auto seconds = media_seconds(input);

    const auto length = seconds
        ? std::format(", {}s", static_cast<long long>(std::lround(*seconds)))
        : std::string();
    core::utils::JsonWriter writer;
    {
        auto object = writer.object();
        writer.kv_str("kind", kind.kind).comma()
            .kv_str("path", resolved.string()).comma()
            .kv_str("mime_type", type->mime).comma()
            .kv_num("bytes", size).comma();
        if (seconds) writer.kv_num("duration_seconds", static_cast<long long>(std::lround(*seconds))).comma();
        writer.kv_str("content", std::format(
            "[{} {}: {}, {}{}. The {} is attached to this result as {} input; "
            "if you cannot {} it, the active model does not accept {}.]",
            kind.label, requested, type->mime, format_bytes(size), length,
            kind.noun, kind.kind, kind.sense, kind.kind));
    }
    return std::move(writer).take();
}

core::llm::ContentPart DescribedMedia::to_part() && {
    return core::llm::ContentPart{
        .type = type,
        .path = std::move(path),
        .mime_type = std::move(mime_type),
    };
}

std::optional<DescribedMedia> load_described_media(std::string& result) {
    namespace json = core::utils::json;
    const auto kind = json::string_field(result, "kind");
    const MediaKind* media = kind == kVideo.kind ? &kVideo : kind == kAudio.kind ? &kAudio : nullptr;
    if (media == nullptr) return std::nullopt;
    DescribedMedia described{
        .type = media->type,
        .path = json::string_field(result, "path"),
        .mime_type = json::string_field(result, "mime_type"),
    };
    const bool typed = media->type == ContentPartType::Video
        ? core::llm::is_video_mime(described.mime_type)
        : core::llm::is_audio_mime(described.mime_type);
    const auto size = json::first_int64_field(result, {"bytes"});
    if (described.path.empty() || !typed || !size) return std::nullopt;
    std::error_code ec;
    if (std::filesystem::file_size(described.path, ec) == static_cast<std::uintmax_t>(*size) && !ec) {
        return described;
    }
    result = format_read_error(described.path, described.path, std::format(
        "the file changed while it was being read and no longer holds the {} described. Read it again.",
        media->noun));
    return std::nullopt;
}

} // namespace core::tools::read
