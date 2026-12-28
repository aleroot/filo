#include "AudioInput.hpp"

#include "MediaWindow.hpp"
#include "../utils/AsciiUtils.hpp"

#include <array>
#include <format>
#include <ranges>

namespace core::llm {
namespace {

using core::utils::ascii::iequals;

struct FormatSpec {
    AudioFormat format;
    std::string_view name;
    /// The canonical spelling first; the others are what files and servers
    /// also call it.
    std::array<std::string_view, 4> mimes;
    std::array<std::string_view, 3> extensions;
};

constexpr std::array kFormats{
    FormatSpec{AudioFormat::Wav, "wav", {"audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave"}, {".wav"}},
    FormatSpec{AudioFormat::Mp3, "mp3", {"audio/mpeg", "audio/mp3", "audio/mpeg3", "audio/x-mpeg-3"}, {".mp3"}},
    FormatSpec{AudioFormat::M4a, "m4a", {"audio/mp4", "audio/m4a", "audio/x-m4a"}, {".m4a"}},
    FormatSpec{AudioFormat::Ogg, "ogg", {"audio/ogg", "audio/opus"}, {".ogg", ".oga", ".opus"}},
    FormatSpec{AudioFormat::Webm, "webm", {"audio/webm"}, {}},
    FormatSpec{AudioFormat::Flac, "flac", {"audio/flac", "audio/x-flac"}, {".flac"}},
    FormatSpec{AudioFormat::Aac, "aac", {"audio/aac", "audio/x-aac", "audio/aacp"}, {".aac"}},
    FormatSpec{AudioFormat::Aiff, "aiff", {"audio/aiff", "audio/x-aiff"}, {".aiff", ".aif"}},
};

static_assert([] {
    for (std::size_t i = 0; i < kFormats.size(); ++i) {
        if (static_cast<std::size_t>(kFormats[i].format) != i) return false;
    }
    return true;
}(), "kFormats is indexed by AudioFormat");

[[nodiscard]] const FormatSpec& spec(AudioFormat format) noexcept {
    return kFormats[static_cast<std::size_t>(format)];
}

/// "a, b, or c".
[[nodiscard]] std::string list_names(const std::vector<AudioFormat>& formats) {
    std::string text;
    for (std::size_t i = 0; i < formats.size(); ++i) {
        if (i > 0) text += formats.size() > 2 ? ", " : " ";
        if (i > 0 && i + 1 == formats.size()) text += "or ";
        text += audio_format_name(formats[i]);
    }
    return text;
}

} // namespace

std::optional<AudioFormat> audio_format_from_mime(std::string_view mime) noexcept {
    // Parameters (`audio/ogg; codecs=opus`) do not change the container.
    mime = mime.substr(0, mime.find(';'));
    while (!mime.empty() && mime.back() == ' ') mime.remove_suffix(1);
    for (const auto& format : kFormats) {
        for (const auto spelling : format.mimes) {
            if (!spelling.empty() && iequals(spelling, mime)) return format.format;
        }
    }
    return std::nullopt;
}

std::optional<AudioFormat> audio_format_from_path(const std::filesystem::path& path) {
    const std::string extension = path.extension().string();
    for (const auto& format : kFormats) {
        for (const auto candidate : format.extensions) {
            if (!candidate.empty() && iequals(candidate, extension)) return format.format;
        }
    }
    return std::nullopt;
}

std::string_view audio_format_mime(AudioFormat format) noexcept {
    return spec(format).mimes.front();
}

std::string_view audio_format_name(AudioFormat format) noexcept {
    return spec(format).name;
}

std::vector<AudioFormat> AudioFormats::members() const {
    std::vector<AudioFormat> formats;
    for (const auto& format : kFormats) {
        if (contains(format.format)) formats.push_back(format.format);
    }
    return formats;
}

std::string_view canonical_audio_mime(std::string_view mime) noexcept {
    const auto format = audio_format_from_mime(mime);
    return format ? audio_format_mime(*format) : std::string_view{};
}

std::string_view audio_mime_for_path(const std::filesystem::path& path) {
    const auto format = audio_format_from_path(path);
    return format ? audio_format_mime(*format) : std::string_view{};
}

std::string audio_request_limit_note(std::uintmax_t limit) {
    constexpr std::uintmax_t kMiB = 1024 * 1024;
    const std::string size = limit % kMiB == 0
        ? std::format("{} MiB", limit / kMiB)
        : std::format("{:.1f} MiB", static_cast<double>(limit) / kMiB);
    return std::format(
        "audio content omitted because the recordings in this conversation exceed the {} "
        "audio limit of one request; start a new conversation with fewer or shorter clips",
        size);
}

std::string unsupported_audio_format_note(const AudioInputPolicy& policy) {
    if (!policy.carries_audio()) return omitted_tool_media_note(ContentPartType::Audio);
    if (!policy.unsupported_format_note.empty()) return std::string(policy.unsupported_format_note);
    return "audio content omitted because its format is not supported; use "
        + list_names(policy.formats.members());
}

std::optional<AudioFormat> audio_part_format(const ContentPart& part) {
    if (!part.mime_type.empty()) return audio_format_from_mime(part.mime_type);
    if (part.url.starts_with("data:")) {
        const std::string_view url = part.url;
        const auto end = url.find_first_of(";,");
        if (end != std::string_view::npos) return audio_format_from_mime(url.substr(5, end - 5));
    }
    return audio_format_from_path(part.path);
}

std::string audio_part_mime(const ContentPart& part) {
    const auto format = audio_part_format(part);
    return format ? std::string(audio_format_mime(*format)) : std::string{};
}

AudioRefusals plan_audio_refusals(const std::vector<Message>& messages,
                                  const AudioInputPolicy& policy) {
    AudioRefusals refusals;
    std::vector<const ContentPart*> accepted;
    std::vector<MediaItem> items;
    std::size_t step = 0;
    for (const auto& message : messages) {
        if (message.role == "assistant") ++step;
        for (const auto& part : message.content_parts) {
            if (part.type != ContentPartType::Audio) continue;
            const auto bytes = audio_part_decoded_bytes(part);
            if (!bytes) continue;
            const auto format = audio_part_format(part);
            if (!format || !policy.formats.contains(*format)) {
                refusals.emplace(&part, unsupported_audio_format_note(policy));
            } else if (*bytes > policy.max_part_bytes) {
                refusals.emplace(&part, kAudioTooLargePlaceholder);
            } else {
                accepted.push_back(&part);
                items.push_back({.step = step, .bytes = *bytes});
            }
        }
    }
    if (policy.max_request_bytes == 0) return refusals;
    const auto kept = first_media_kept(items, {.bytes = policy.max_request_bytes});
    for (const ContentPart* const part : accepted | std::views::take(kept)) {
        refusals.emplace(part, audio_request_limit_note(policy.max_request_bytes));
    }
    return refusals;
}

} // namespace core::llm
