#pragma once

#include "../../llm/Models.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace core::tools::read {

/// Whether @p path names a video (MP4, MOV, WebM, ...) or a recording (WAV,
/// MP3, M4A, FLAC, ...) by its extension: a file `read` attaches as media.
[[nodiscard]] bool has_media_extension(const std::filesystem::path& path);

/// `read` result for the video or recording at @p resolved, or nullopt when
/// it is neither or cannot be opened (the text path then reports why). The
/// result names the file in `kind`/`path`/`mime_type`/`bytes`; the agent
/// attaches it to the tool result as media input, which a model that does
/// not take that kind reads as a note. A file past the largest any provider
/// accepts is an error result. @p requested is the path as the caller wrote it.
[[nodiscard]] std::optional<std::string> read_media_file(std::string_view requested,
                                                         const std::filesystem::path& resolved);

/// The media a `read_media_file` result describes.
struct DescribedMedia {
    core::llm::ContentPartType type = core::llm::ContentPartType::Video;
    std::string path;
    std::string mime_type;

    /// The part attached to the tool result.
    [[nodiscard]] core::llm::ContentPart to_part() &&;
};

/// The media @p result describes, when it is a `read_media_file` result and
/// the file still has the size it reported. A file that changed rewrites
/// @p result as an error, so the model is never told of media it is not
/// sent.
[[nodiscard]] std::optional<DescribedMedia> load_described_media(std::string& result);

} // namespace core::tools::read
