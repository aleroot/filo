#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace core::tools::read {

/// Whether @p path names a video by its extension (MP4, MOV, WebM, ...).
[[nodiscard]] bool has_video_extension(const std::filesystem::path& path);

/// `read` result for the video at @p resolved, or nullopt when it cannot be
/// opened (the text path then reports why). The result names the file in
/// `kind`/`path`/`mime_type`/`bytes`; the agent attaches it to the tool
/// result as a video input, which a model without video input reads as a
/// note. A file past the largest video any provider accepts is an error
/// result. @p requested is the path as the caller wrote it.
[[nodiscard]] std::optional<std::string> read_video_file(std::string_view requested,
                                                         const std::filesystem::path& resolved);

/// The video a `read_video_file` result describes.
struct DescribedVideo {
    std::string path;
    std::string mime_type;
};

/// The video @p result describes, when it is a `read_video_file` result and
/// the file still has the size it reported. A file that changed rewrites
/// @p result as an error, so the model is never told of a video it is not
/// sent.
[[nodiscard]] std::optional<DescribedVideo> load_described_video(std::string& result);

} // namespace core::tools::read
