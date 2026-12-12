#pragma once

#include <string>
#include <vector>
#include <algorithm>
#include <format>
#include <optional>
#include <ranges>
#include <unordered_map>
#include <sstream>
#include <iomanip>
#include <iterator>
#include <charconv>
#include <cmath>
#include <istream>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <fstream>
#include "../changes/FileChange.hpp"
#include "../tools/Tool.hpp"
#include "../tools/StrictToolSchema.hpp"
#include "CatalogToolMode.hpp"
#include "../tools/ToolSchema.hpp"
#include "../context/PromptPlan.hpp"
#include "../utils/Base64.hpp"
#include "../utils/JsonUtils.hpp"
#include "../utils/MimeUtils.hpp"
#include "PromptCacheProfile.hpp"
#include "ResponseFormat.hpp"
#include "ReasoningCapabilities.hpp"
#include "Advisor.hpp"
#include "DisplaySection.hpp"

namespace core::llm {

inline constexpr std::uintmax_t kMaxLocalVideoBytes = 100ULL * 1024ULL * 1024ULL;
inline constexpr std::uintmax_t kMaxInlineVideoBytes = 20ULL * 1024ULL * 1024ULL;
/// codex-rs MAX_PROMPT_AUDIO_INPUT_BYTES: the largest recording one audio
/// part may carry.
inline constexpr std::uintmax_t kMaxLocalAudioBytes = 50ULL * 1024ULL * 1024ULL;
/// Responses API: decoded audio one request may carry across every
/// recording, earlier turns included.
inline constexpr std::uintmax_t kMaxRequestAudioBytes = 64ULL * 1024ULL * 1024ULL;

// ---------------------------------------------------------------------------
// TokenUsage — populated by each provider after every LLM call.
// ---------------------------------------------------------------------------
struct TokenUsage {
    int32_t prompt_tokens     = 0;
    int32_t completion_tokens = 0;
    int32_t total_tokens      = 0;  // may be computed as prompt + completion
    int32_t cached_prompt_tokens = 0;
    int32_t cache_creation_prompt_tokens = 0;
    int32_t reasoning_tokens = 0;

    [[nodiscard]] TokenUsage operator+(const TokenUsage& o) const noexcept {
        return {
            .prompt_tokens = prompt_tokens + o.prompt_tokens,
            .completion_tokens = completion_tokens + o.completion_tokens,
            .total_tokens = total_tokens + o.total_tokens,
            .cached_prompt_tokens = cached_prompt_tokens + o.cached_prompt_tokens,
            .cache_creation_prompt_tokens =
                cache_creation_prompt_tokens + o.cache_creation_prompt_tokens,
            .reasoning_tokens = reasoning_tokens + o.reasoning_tokens,
        };
    }
    TokenUsage& operator+=(const TokenUsage& o) noexcept {
        prompt_tokens     += o.prompt_tokens;
        completion_tokens += o.completion_tokens;
        total_tokens      += o.total_tokens;
        cached_prompt_tokens += o.cached_prompt_tokens;
        cache_creation_prompt_tokens += o.cache_creation_prompt_tokens;
        reasoning_tokens += o.reasoning_tokens;
        return *this;
    }
    [[nodiscard]] bool has_data() const noexcept { return prompt_tokens > 0 || completion_tokens > 0; }
};

struct ToolCall {
    int index = -1; // Critical for OpenAI SSE streaming multiple tool calls
    std::string id = {};
    std::string type = "function";
    struct Function {
        std::string name = {};
        std::string arguments = {}; // JSON string
    } function;
};

enum class ContentPartType {
    Text,
    Image,
    Video,
    Audio,
};

/// `data:<mime>;base64,<payload>`: the one spelling of inline media.
[[nodiscard]] inline std::string make_data_url(std::string_view mime_type,
                                               std::string_view base64_payload) {
    return std::format("data:{};base64,{}", mime_type, base64_payload);
}

/// One piece of a message. Media in conversation history is resent with
/// every later request, so it must not depend on what its file holds then:
/// a part that entered history keeps its own bytes, inline in `url` (images)
/// or as an immutable copy at `snapshot` (videos, too large to inline).
struct ContentPart {
    ContentPartType type = ContentPartType::Text;
    std::string text = {};
    /// The file the user or tool named: what the part is called, and the
    /// source of its bytes only while nothing pinned them.
    std::string path = {};
    std::string url = {};
    std::string media_id = {};
    std::string mime_type = {};
    std::string detail = "auto";
    /// An immutable copy of `path` taken when the part entered history.
    std::string snapshot = {};

    /// The local file this part's bytes are read from.
    [[nodiscard]] const std::string& media_file() const noexcept {
        return snapshot.empty() ? path : snapshot;
    }

    [[nodiscard]] static ContentPart make_text(std::string value) {
        return ContentPart{
            .type = ContentPartType::Text,
            .text = std::move(value),
        };
    }

    [[nodiscard]] static ContentPart make_image(std::string value,
                                                std::string mime = {},
                                                std::string level = "auto") {
        return ContentPart{
            .type = ContentPartType::Image,
            .path = std::move(value),
            .mime_type = std::move(mime),
            .detail = std::move(level),
        };
    }

    /// An image that carries @p bytes inline, whatever @p value holds later.
    [[nodiscard]] static ContentPart make_pinned_image(std::string value,
                                                       std::string mime,
                                                       std::string_view bytes) {
        auto part = make_image(std::move(value), std::move(mime));
        part.url = make_data_url(part.mime_type, core::utils::Base64::encode(bytes));
        return part;
    }

    [[nodiscard]] static ContentPart make_video(std::string value,
                                                std::string mime = {}) {
        return ContentPart{
            .type = ContentPartType::Video,
            .path = std::move(value),
            .mime_type = std::move(mime),
        };
    }

    /// A recording; its bytes are pinned by a snapshot copy, as a video's.
    [[nodiscard]] static ContentPart make_audio(std::string value,
                                                std::string mime = {}) {
        return ContentPart{
            .type = ContentPartType::Audio,
            .path = std::move(value),
            .mime_type = std::move(mime),
        };
    }

    [[nodiscard]] static ContentPart make_image_url(std::string value,
                                                    std::string id = {},
                                                    std::string level = "auto") {
        return ContentPart{
            .type = ContentPartType::Image,
            .url = std::move(value),
            .media_id = std::move(id),
            .detail = std::move(level),
        };
    }

    [[nodiscard]] static ContentPart make_video_url(std::string value,
                                                    std::string id = {}) {
        return ContentPart{
            .type = ContentPartType::Video,
            .url = std::move(value),
            .media_id = std::move(id),
        };
    }

    [[nodiscard]] static ContentPart make_audio_url(std::string value,
                                                    std::string id = {}) {
        return ContentPart{
            .type = ContentPartType::Audio,
            .url = std::move(value),
            .media_id = std::move(id),
        };
    }
};

[[nodiscard]] inline std::string_view media_kind(ContentPartType type) noexcept {
    switch (type) {
        case ContentPartType::Image:
            return "image";
        case ContentPartType::Video:
            return "video";
        case ContentPartType::Audio:
            return "audio";
        case ContentPartType::Text:
            break;
    }
    return "text";
}

[[nodiscard]] inline bool is_media_part(ContentPartType type) noexcept {
    return type == ContentPartType::Image || type == ContentPartType::Video
        || type == ContentPartType::Audio;
}

[[nodiscard]] inline bool is_video_mime(std::string_view mime_type) noexcept {
    return mime_type.starts_with("video/");
}

/// The media type the Responses API names for an audio MIME spelling
/// (codex-rs canonical_audio_mime), or empty for a format it does not take.
[[nodiscard]] inline std::string_view canonical_audio_mime(std::string_view mime) noexcept {
    std::string lower(mime);
    std::ranges::transform(lower, lower.begin(), [](unsigned char ch) {
        return core::utils::ascii::to_lower(static_cast<char>(ch));
    });
    if (lower == "audio/wav" || lower == "audio/x-wav" || lower == "audio/wave"
        || lower == "audio/vnd.wave") {
        return "audio/wav";
    }
    if (lower == "audio/mpeg" || lower == "audio/mp3") return "audio/mpeg";
    if (lower == "audio/mp4" || lower == "audio/m4a" || lower == "audio/x-m4a") return "audio/mp4";
    if (lower == "audio/webm") return "audio/webm";
    if (lower == "audio/ogg") return "audio/ogg";
    return {};
}

[[nodiscard]] inline bool is_audio_mime(std::string_view mime_type) noexcept {
    return !canonical_audio_mime(mime_type).empty();
}

/// The audio media type a file name says, or empty when it names no
/// recording Filo attaches. `.webm` stays a video.
[[nodiscard]] inline std::string_view audio_mime_for_path(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    std::ranges::transform(ext, ext.begin(), [](unsigned char ch) {
        return core::utils::ascii::to_lower(static_cast<char>(ch));
    });
    if (ext == ".wav") return "audio/wav";
    if (ext == ".mp3") return "audio/mpeg";
    if (ext == ".m4a") return "audio/mp4";
    if (ext == ".ogg") return "audio/ogg";
    return {};
}

[[nodiscard]] inline bool is_data_url_for_media(ContentPartType type,
                                                std::string_view url) noexcept {
    if (type == ContentPartType::Image) {
        return url.starts_with("data:image/");
    }
    if (type == ContentPartType::Video) {
        return url.starts_with("data:video/");
    }
    if (type == ContentPartType::Audio) {
        return url.starts_with("data:audio/");
    }
    return false;
}

[[nodiscard]] inline bool is_media_reference_url(ContentPartType type,
                                                 std::string_view url) noexcept {
    if (url.empty() || type == ContentPartType::Text) {
        return false;
    }
    return is_data_url_for_media(type, url)
        || url.starts_with("ms://")
        || url.starts_with("http://")
        || url.starts_with("https://");
}

[[nodiscard]] inline std::string_view media_reference(const ContentPart& part) noexcept {
    if (!part.path.empty()) {
        return part.path;
    }
    if (!part.url.empty()) {
        return part.url;
    }
    return {};
}

[[nodiscard]] inline std::string describe_image_attachment(std::string_view path) {
    return "[Attached image: " + std::string(path) + "]";
}

[[nodiscard]] inline std::string describe_video_attachment(std::string_view path) {
    return "[Attached video: " + std::string(path) + "]";
}

[[nodiscard]] inline std::string describe_audio_attachment(std::string_view path) {
    return "[Attached audio: " + std::string(path) + "]";
}

[[nodiscard]] inline std::string describe_media_attachment(ContentPartType type,
                                                           std::string_view path) {
    if (type == ContentPartType::Video) {
        return describe_video_attachment(path);
    }
    if (type == ContentPartType::Audio) {
        return describe_audio_attachment(path);
    }
    return describe_image_attachment(path);
}

[[nodiscard]] inline std::string unavailable_image_attachment_text(std::string_view path) {
    return "[Attached image unavailable: " + std::string(path) + "]";
}

[[nodiscard]] inline std::string unavailable_video_attachment_text(std::string_view path) {
    return "[Attached video unavailable: " + std::string(path) + "]";
}

[[nodiscard]] inline std::string unavailable_audio_attachment_text(std::string_view path) {
    return "[Attached audio unavailable: " + std::string(path) + "]";
}

[[nodiscard]] inline std::string unavailable_media_attachment_text(ContentPartType type,
                                                                   std::string_view path) {
    if (type == ContentPartType::Video) {
        return unavailable_video_attachment_text(path);
    }
    if (type == ContentPartType::Audio) {
        return unavailable_audio_attachment_text(path);
    }
    return unavailable_image_attachment_text(path);
}

struct EncodedMediaPart {
    ContentPartType type = ContentPartType::Image;
    std::string path = {};
    std::string url = {};
    std::string media_id = {};
    std::string mime_type = {};
    std::string base64_data = {};
    std::string detail = "auto";

    [[nodiscard]] std::string data_url() const {
        if (!url.empty()) {
            return url;
        }
        return make_data_url(mime_type, base64_data);
    }

    // Remote or provider references only. A data URL also keeps `url` so
    // OpenAI-style serializers can pass it through, but its bytes live in
    // `base64_data` and it is not a URL reference.
    [[nodiscard]] bool is_url_reference() const noexcept {
        return !url.empty() && base64_data.empty();
    }
};

using EncodedImagePart = EncodedMediaPart;

struct InlineDataUrl {
    std::string mime_type;
    std::string base64_data;
    std::size_t decoded_size = 0;
};

// `data:<mime>;base64,<payload>` carries the bytes inline. Anthropic, Gemini,
// and Ollama cannot accept that string as a URL source: their image blocks
// want a media type plus raw base64. Returns nullopt for anything else,
// including a non-base64 data URL.
[[nodiscard]] inline std::optional<InlineDataUrl> decode_inline_data_url(
    ContentPartType type,
    std::string_view url) {
    if (!is_data_url_for_media(type, url)) {
        return std::nullopt;
    }
    const auto comma = url.find(',');
    if (comma == std::string_view::npos || comma <= 5) {
        return std::nullopt;
    }
    const auto header = url.substr(5, comma - 5);
    const auto semi = header.find(';');
    if (semi == std::string_view::npos || semi == 0) {
        return std::nullopt;
    }
    const auto mime = header.substr(0, semi);
    if ((type == ContentPartType::Image && !mime.starts_with("image/"))
        || (type == ContentPartType::Video && !is_video_mime(mime))
        || (type == ContentPartType::Audio && !mime.starts_with("audio/"))) {
        return std::nullopt;
    }
    bool base64_param = false;
    for (std::size_t pos = semi; pos < header.size();) {
        const auto next = header.find(';', pos + 1);
        const auto end = next == std::string_view::npos ? header.size() : next;
        if (header.substr(pos + 1, end - (pos + 1)) == "base64") {
            base64_param = true;
        }
        if (next == std::string_view::npos) break;
        pos = next;
    }
    if (!base64_param) {
        return std::nullopt;
    }

    std::string payload;
    payload.reserve(url.size() - comma - 1);
    for (const char ch : url.substr(comma + 1)) {
        if (ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') continue;
        payload.push_back(ch);
    }
    if (payload.empty() || payload.size() % 4 == 1) {
        return std::nullopt;
    }
    while (payload.size() % 4 != 0) {
        payload.push_back('=');
    }
    const auto decoded = core::utils::Base64::decode(payload);
    if (!decoded.has_value()) {
        return std::nullopt;
    }
    return InlineDataUrl{
        .mime_type = std::string(mime),
        .base64_data = std::move(payload),
        .decoded_size = decoded->size(),
    };
}

[[nodiscard]] inline std::optional<EncodedMediaPart> encode_media_part(
    const ContentPart& part,
    std::uintmax_t max_inline_video_bytes = kMaxInlineVideoBytes) {
    if (!is_media_part(part.type)) {
        return std::nullopt;
    }

    if (!part.url.empty()) {
        if (const auto inline_url = decode_inline_data_url(part.type, part.url)) {
            // Oversized videos stay URL references: OpenAI can still pass the
            // data URL through, and inline-only providers refuse them the same
            // way they refuse an oversized local file.
            const bool inline_allowed = part.type != ContentPartType::Video
                || inline_url->decoded_size <= max_inline_video_bytes;
            return EncodedMediaPart{
                .type = part.type,
                .path = part.path,
                .url = part.url,
                .media_id = part.media_id,
                .mime_type = inline_allowed ? inline_url->mime_type : part.mime_type,
                .base64_data = inline_allowed ? inline_url->base64_data : std::string{},
                .detail = part.detail.empty() ? "auto" : part.detail,
            };
        }
        if (!(is_data_url_for_media(part.type, part.url) && !part.path.empty())) {
            if (!is_media_reference_url(part.type, part.url)
                || (is_data_url_for_media(part.type, part.url) && part.url.ends_with(','))) {
                // A data URL without bytes carries no media: every API
                // rejects an empty source.
                return std::nullopt;
            }
            return EncodedMediaPart{
                .type = part.type,
                .path = part.path,
                .url = part.url,
                .media_id = part.media_id,
                .mime_type = part.mime_type,
                .detail = part.detail.empty() ? "auto" : part.detail,
            };
        }
    }

    if (part.media_file().empty()) {
        return std::nullopt;
    }

    const std::filesystem::path path = part.media_file();
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        return std::nullopt;
    }

    std::ifstream input(path, std::ios::binary);
    if (!input) {
        return std::nullopt;
    }

    input.seekg(0, std::ios::end);
    // An empty file is no image or video (a render being rewritten, a
    // truncated download): an empty source fails the whole request.
    const std::streamoff size = input.tellg();
    if (size <= 0) {
        return std::nullopt;
    }
    if (part.type == ContentPartType::Video
        && static_cast<std::uintmax_t>(size) > max_inline_video_bytes) {
        return std::nullopt;
    }
    if (part.type == ContentPartType::Audio
        && static_cast<std::uintmax_t>(size) > kMaxLocalAudioBytes) {
        return std::nullopt;
    }
    input.seekg(0, std::ios::beg);

    std::string bytes(static_cast<std::size_t>(size), '\0');
    input.read(bytes.data(), static_cast<std::streamsize>(size));
    if (!input) {
        return std::nullopt;
    }

    // The type comes from the name the part was given: a snapshot is named
    // by its contents only.
    std::string mime_type = part.mime_type.empty()
        ? (part.type == ContentPartType::Audio
               ? std::string(audio_mime_for_path(part.path))
               : core::utils::mime::guess_type(part.path, false))
        : part.mime_type;
    if (part.type == ContentPartType::Image && !mime_type.starts_with("image/")) {
        return std::nullopt;
    }
    if (part.type == ContentPartType::Video && !is_video_mime(mime_type)) {
        return std::nullopt;
    }
    if (part.type == ContentPartType::Audio) {
        if (!is_audio_mime(mime_type)) return std::nullopt;
        mime_type = std::string(canonical_audio_mime(mime_type));
    }

    const bool recovered_from_bad_data_url = is_data_url_for_media(part.type, part.url);
    return EncodedMediaPart{
        .type = part.type,
        .path = part.path,
        .url = recovered_from_bad_data_url ? std::string{} : part.url,
        .media_id = part.media_id,
        .mime_type = std::move(mime_type),
        .base64_data = core::utils::Base64::encode(bytes),
        .detail = part.detail.empty() ? "auto" : part.detail,
    };
}

/// codex-rs utils/audio placeholders: what the model reads in place of a
/// recording the Responses API would refuse.
inline constexpr std::string_view kAudioTooLargePlaceholder =
    "audio content omitted because it exceeded the supported size limit; use a smaller audio file";
inline constexpr std::string_view kAudioRequestLimitPlaceholder =
    "audio content omitted because the recordings in this conversation exceed the 64 MiB "
    "audio limit of one request; start a new conversation with fewer or shorter clips";
inline constexpr std::string_view kUnsupportedAudioFormatPlaceholder =
    "audio content omitted because its format is not supported; use wav, mp3, m4a, or ogg";

/// The media type an audio part is sent as: its own, the one its data URL
/// names, or the one its file name says. Empty when none is a recording
/// format the Responses API accepts.
[[nodiscard]] inline std::string audio_part_mime(const ContentPart& part) {
    std::string_view mime = part.mime_type;
    if (mime.empty() && part.url.starts_with("data:")) {
        const std::string_view url = part.url;
        const auto end = url.find_first_of(";,");
        if (end != std::string_view::npos) mime = url.substr(5, end - 5);
    }
    if (mime.empty()) mime = audio_mime_for_path(part.path);
    return std::string(canonical_audio_mime(mime));
}

/// Decoded bytes an audio part carries: its data URL's payload, else its
/// local file. nullopt when neither holds any.
[[nodiscard]] inline std::optional<std::uintmax_t> audio_part_decoded_bytes(
    const ContentPart& part) noexcept {
    if (part.url.starts_with("data:")) {
        const auto comma = part.url.find(',');
        if (comma == std::string::npos || comma + 1 >= part.url.size()) return std::nullopt;
        const std::string_view payload = std::string_view(part.url).substr(comma + 1);
        const auto padding = payload.size() - payload.find_last_not_of('=') - 1;
        const std::size_t decoded = payload.size() / 4 * 3;
        const std::size_t pad = std::min<std::size_t>(padding, 2);
        if (decoded <= pad) return std::nullopt;
        return decoded - pad;
    }
    if (part.media_file().empty()) return std::nullopt;
    std::error_code ec;
    const auto size = std::filesystem::file_size(part.media_file(), ec);
    if (ec || size == 0) return std::nullopt;
    return size;
}

/// Seconds of sound a RIFF/WAVE file holds, read from its `fmt ` byte rate
/// and its `data` chunk size. nullopt for anything else.
[[nodiscard]] inline std::optional<double> wav_duration_seconds(std::istream& input) {
    const auto u32 = [](const unsigned char* p) {
        return static_cast<std::uint32_t>(p[0]) | static_cast<std::uint32_t>(p[1]) << 8
            | static_cast<std::uint32_t>(p[2]) << 16 | static_cast<std::uint32_t>(p[3]) << 24;
    };
    unsigned char riff[12];
    if (!input.read(reinterpret_cast<char*>(riff), sizeof(riff))
        || std::string_view(reinterpret_cast<const char*>(riff), 4) != "RIFF"
        || std::string_view(reinterpret_cast<const char*>(riff) + 8, 4) != "WAVE") {
        return std::nullopt;
    }
    std::uint32_t byte_rate = 0;
    for (int chunks = 0; chunks < 64; ++chunks) {
        unsigned char header[8];
        if (!input.read(reinterpret_cast<char*>(header), sizeof(header))) return std::nullopt;
        const std::string_view id(reinterpret_cast<const char*>(header), 4);
        const std::uint32_t size = u32(header + 4);
        if (id == "fmt ") {
            unsigned char fmt[16];
            if (size < sizeof(fmt) || !input.read(reinterpret_cast<char*>(fmt), sizeof(fmt))) {
                return std::nullopt;
            }
            byte_rate = u32(fmt + 8);
            input.seekg(static_cast<std::streamoff>(size - sizeof(fmt) + (size & 1)), std::ios::cur);
        } else if (id == "data") {
            if (byte_rate == 0) return std::nullopt;
            return static_cast<double>(size) / byte_rate;
        } else {
            input.seekg(static_cast<std::streamoff>(size + (size & 1)), std::ios::cur);
        }
        if (!input) return std::nullopt;
    }
    return std::nullopt;
}

/// Responses API audio understanding: about 600 context tokens a minute.
inline constexpr std::size_t kAudioTokensPerSecond = 10;
/// A recording whose length is unknown reserves the 20 minutes one
/// recording may last (codex-rs MAX_AUDIO_SECONDS).
inline constexpr std::size_t kMaxAudioSeconds = 20 * 60;

/// Context tokens an audio part takes: its WAV duration when the header
/// says it, else the full allowance of one recording.
[[nodiscard]] inline std::size_t estimated_audio_tokens(const ContentPart& part) noexcept {
    constexpr std::size_t kReserved = kMaxAudioSeconds * kAudioTokensPerSecond;
    try {
        std::optional<double> seconds;
        if (part.url.starts_with("data:")) {
            const auto comma = part.url.find(',');
            if (comma != std::string::npos) {
                // The header lies in the first bytes; 4 KiB of base64 holds it.
                std::string head = part.url.substr(comma + 1, 4096);
                head.resize(head.size() / 4 * 4);
                if (auto bytes = core::utils::Base64::decode(head)) {
                    std::istringstream stream(std::move(*bytes));
                    seconds = wav_duration_seconds(stream);
                }
            }
        } else if (!part.media_file().empty()) {
            std::ifstream input(part.media_file(), std::ios::binary);
            if (input) seconds = wav_duration_seconds(input);
        }
        if (!seconds || *seconds <= 0) return kReserved;
        return std::min(kReserved,
                        static_cast<std::size_t>(std::ceil(*seconds)) * kAudioTokensPerSecond);
    } catch (...) {
        return kReserved;
    }
}

[[nodiscard]] inline std::optional<EncodedImagePart> encode_image_part(
    const ContentPart& part) {
    if (part.type != ContentPartType::Image) {
        return std::nullopt;
    }
    return encode_media_part(part);
}

[[nodiscard]] inline bool message_has_image_input(const std::vector<ContentPart>& parts) noexcept {
    for (const auto& part : parts) {
        if (part.type == ContentPartType::Image) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline bool message_has_video_input(const std::vector<ContentPart>& parts) noexcept {
    for (const auto& part : parts) {
        if (part.type == ContentPartType::Video) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline bool message_has_audio_input(const std::vector<ContentPart>& parts) noexcept {
    for (const auto& part : parts) {
        if (part.type == ContentPartType::Audio) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline bool message_has_media_input(const std::vector<ContentPart>& parts) noexcept {
    for (const auto& part : parts) {
        if (is_media_part(part.type)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline std::string render_content_parts_as_text(
    const std::vector<ContentPart>& parts) {
    std::string text;
    for (const auto& part : parts) {
        if (part.type == ContentPartType::Text) {
            text += part.text;
            continue;
        }

        text += describe_media_attachment(
            part.type,
            media_reference(part).empty()
                ? std::string_view{part.type == ContentPartType::Video   ? "<video>"
                                   : part.type == ContentPartType::Audio ? "<audio>"
                                                                         : "<image>"}
                : media_reference(part));
    }
    return text;
}

[[nodiscard]] inline std::string collapse_text_parts(const std::vector<ContentPart>& parts) {
    std::string text;
    for (const auto& part : parts) {
        if (part.type == ContentPartType::Text) {
            text += part.text;
        }
    }
    return text;
}

// ---------------------------------------------------------------------------
// StreamChunk — represents a single chunk from an LLM streaming response.
// ---------------------------------------------------------------------------
/// ContinuationItem kind of a provider's own opaque checkpoint of a
/// conversation (see ChatRequest::native_compaction). It rides on the last
/// user message a compaction retains; the producing model and endpoint replay
/// it in place of the history it condenses, every other one ignores it and
/// reads Filo's portable text summary instead.
inline constexpr std::string_view kCheckpointContinuationKind = "checkpoint";

/// ContinuationItem kind of a durable reasoning-effort change. The provider
/// owns the wire shape (codex-rs `configuration_update`); the conversation
/// only remembers that the selection changed, and the provider replays it
/// where the change happened.
inline constexpr std::string_view kReasoningEffortContinuationKind =
    "reasoning_effort";

/// ContinuationItem kinds of the standing guidance a provider gives a model
/// that works against a time budget (Filo's `persistent` effort): the mode's
/// instructions, and the budget of the current turn. Like an effort change,
/// they ride on the message where they took effect.
inline constexpr std::string_view kPersistentModeContinuationKind = "persistent_mode";
inline constexpr std::string_view kPersistentBudgetContinuationKind = "persistent_turn_budget";

/// ContinuationItem kind of a provider's own form of the message it rides
/// on. The producing model and endpoint send the item in that message's
/// place; every other one reads the message itself.
inline constexpr std::string_view kNativeMessageContinuationKind = "native_message";

struct ContinuationItem {
    std::string provider = {}; ///< Wire-protocol owner (for example "openai" or "anthropic").
    std::string kind = {};     ///< Kind of the provider item (for example "checkpoint"); informational and forward-compatible.
    std::string payload = {};  ///< Complete provider JSON item, replayed without interpretation.
    std::string origin_model = {}; ///< Canonical producer model; empty in legacy sessions.
    std::string origin_service = {}; ///< Configured provider and endpoint; never a credential.
    /// Retires the latest item of the same kind: recorded only when one
    /// precedes it. Never stored; a recorded item is matched by payload.
    bool retraction = false;

    /// Whether a request for @p model on @p service carries this item.
    /// Items recorded before provenance existed go where @p legacy allows.
    [[nodiscard]] bool replays_on(std::string_view model, std::string_view service,
                                  bool legacy) const noexcept {
        if (origin_model.empty() || origin_service.empty()) return legacy;
        return origin_model == model && origin_service == service;
    }
};

[[nodiscard]] inline bool has_valid_continuation_payload(
    const ContinuationItem& item) {
    if (item.payload.empty()) return false;
    simdjson::dom::parser parser;
    simdjson::padded_string padded(item.payload);
    simdjson::dom::object object;
    return parser.parse(padded).get(object) == simdjson::SUCCESS;
}

struct AuthenticationRecoveryRequest {
    std::string provider_id;
    std::string reason;
    // True only when the provider rejected the request before producing model
    // output or tool calls, making a post-login replay safe.
    bool retry_safe = false;
};

/// Why a provider left a turn open instead of finishing it. Only a caller
/// that continues turns (ChatRequest::continue_open_turns) receives anything
/// but None: the transport turns a partial answer back into an error for
/// every other caller.
enum class OpenTurn : std::uint8_t {
    None,
    /// The response completed with end_turn=false: the model stopped to
    /// report progress before finishing its turn.
    Unfinished,
    /// The server interrupted the generation; the answer is partial.
    Interrupted,
    /// A content filter blocked the response; the answer is partial.
    ContentFiltered,
};

struct StreamChunk {
    std::string content = {};           // Text content from the model
    std::string reasoning_content = {}; // Provider-specific thinking/reasoning content
    std::string stop_reason = {};       // Provider terminal reason, populated on final chunks when available
    std::vector<ToolCall> tools = {};   // Tool calls (if any)
    bool is_final = false;         // True if this is the last chunk
    bool is_error = false;         // True if this chunk represents an API/HTTP error
    bool incomplete_tool_call = false; // True if the stream ended mid-tool_use block
    // Why the provider left the turn open, if it did. The agent continues
    // the turn from what arrived instead of ending it.
    OpenTurn open_turn = OpenTurn::None;
    // What the provider asks the model when that turn goes on. Empty: the
    // conversation is sent again as it stands, and the model resumes.
    std::string open_turn_guidance = {};
    // The provider's own form of that guidance (kNativeMessageContinuationKind),
    // when it does not send it as a user message.
    std::optional<ContinuationItem> open_turn_guidance_item = {};
    std::vector<ContinuationItem> continuation_items = {}; // Opaque signed/encrypted reasoning state
    std::optional<AuthenticationRecoveryRequest> authentication_recovery = {};
    // A provider-side advisor consultation the provider reported. The core
    // never learns which provider ran it, only what it produced.
    std::optional<AdvisorEvent> advisor_event = {};
    // Wire-protocol family that produced reasoning_content (for example
    // "kimi" or "dashscope"). This prevents reasoning text from one provider
    // being replayed through another provider after a live model switch.
    std::string reasoning_protocol = {};
    // True when the transport is discarding the in-progress generation because
    // RetryController is restarting the request. Not a terminal event: Agent
    // clears accumulators and the TUI retracts the live card.
    bool reset_attempt = false;
    // True when the transport lost the stream after the answer had already
    // started, so the answer on screen is a prefix of what the model was
    // writing. The turn can be continued from that prefix; the agent owns the
    // conversation and asks the model to resume.
    bool transport_cut = false;

    // Factory methods for common cases
    [[nodiscard]] static StreamChunk make_final(
        std::string stop_reason = {},
        bool incomplete_tool_call = false,
        OpenTurn open_turn = OpenTurn::None,
        std::string open_turn_guidance = {},
        std::optional<ContinuationItem> open_turn_guidance_item = {}) {
        return StreamChunk{
            .content = {},
            .reasoning_content = {},
            .stop_reason = std::move(stop_reason),
            .tools = {},
            .is_final = true,
            .is_error = false,
            .incomplete_tool_call = incomplete_tool_call,
            .open_turn = open_turn,
            .open_turn_guidance = std::move(open_turn_guidance),
            .open_turn_guidance_item = std::move(open_turn_guidance_item),
        };
    }
    [[nodiscard]] static StreamChunk make_error(std::string message) {
        return StreamChunk{
            .content = std::move(message),
            .reasoning_content = {},
            .stop_reason = {},
            .tools = {},
            .is_final = true,
            .is_error = true,
        };
    }
    [[nodiscard]] static StreamChunk make_attempt_reset(std::string status = {}) {
        StreamChunk chunk;
        chunk.content = std::move(status);
        chunk.reset_attempt = true;
        return chunk;
    }
    [[nodiscard]] static StreamChunk make_authentication_error(
        std::string message,
        AuthenticationRecoveryRequest recovery) {
        StreamChunk chunk = make_error(std::move(message));
        chunk.authentication_recovery = std::move(recovery);
        return chunk;
    }
    [[nodiscard]] static StreamChunk make_content(std::string text) {
        return StreamChunk{
            .content = std::move(text),
            .reasoning_content = {},
            .stop_reason = {},
            .tools = {},
            .is_final = false,
            .is_error = false,
        };
    }
    [[nodiscard]] static StreamChunk make_tools(std::vector<ToolCall> tool_calls) {
        return StreamChunk{
            .content = {},
            .reasoning_content = {},
            .stop_reason = {},
            .tools = std::move(tool_calls),
            .is_final = false,
            .is_error = false,
        };
    }
    [[nodiscard]] static StreamChunk make_reasoning(std::string text) {
        return StreamChunk{
            .content = {},
            .reasoning_content = std::move(text),
            .stop_reason = {},
            .tools = {},
            .is_final = false,
            .is_error = false,
        };
    }
    /// One advisor consultation the provider reported.
    [[nodiscard]] static StreamChunk make_advisor_event(AdvisorEvent event) {
        StreamChunk chunk;
        chunk.advisor_event = std::move(event);
        return chunk;
    }
};

struct Tool {
    std::string type = "function";
    core::tools::ToolDefinition function;
};

/// A change to the tools a conversation declares, recorded on the message
/// after which it took effect. A protocol that accepts tool declarations in
/// the conversation (Kimi `system` messages with `tools` / `unload_tools`)
/// replays them there, so the request's top-level tool list never changes
/// and the provider's prompt cache survives a tool-set change. Every other
/// protocol ignores them and sends the current tools (see ToolDeclarations.hpp).
struct ToolDeclarationChange {
    /// The conversation's first declaration: @c declared is the whole tool
    /// set, sent as the request's top-level tools.
    bool baseline = false;
    /// Unloaded before @c declared is applied. A redefined tool appears in
    /// both lists: a provider refuses to redeclare a tool still declared.
    std::vector<std::string> removed = {};
    std::vector<Tool> declared = {};

    [[nodiscard]] bool empty() const noexcept {
        return !baseline && removed.empty() && declared.empty();
    }
};

struct Message {
    std::string role = {};
    std::string content = {};
    std::string name = {};                 // Optional, for tool role
    std::string tool_call_id = {};         // Optional, for tool role
    std::vector<ToolCall> tool_calls = {}; // Optional, for assistant role
    std::string reasoning_content = {};    // Optional provider-specific reasoning text
    std::string reasoning_elapsed = {};    // Display-only phase duration (e.g. "7s"); persisted for resume, never sent upstream
    std::vector<ContentPart> content_parts = {}; // Optional, for multimodal user input
    std::string input_text = {};            // Original editable prompt before mention/media expansion
    bool synthetic = false;                // Internal context record, not a visible user prompt
    std::vector<ContinuationItem> continuation_items = {}; // Opaque provider continuation state
    // Empty for legacy/session-authored messages. New streamed reasoning is
    // tagged with the producing wire protocol so serializers can replay only
    // state they own while the UI remains provider-neutral.
    std::string reasoning_protocol = {};
    // Display-only: net file changes of the agent turn this message ends.
    // Persisted for resume, never sent upstream.
    core::changes::TurnChanges turn_changes = {};
    // Display-only: how the transcript lays this message out (e.g. one section
    // per review comment). Persisted for resume, never sent upstream.
    std::vector<DisplaySection> display_sections = {};
    // Context record: the tools the conversation declared after this message.
    // Persisted; sent only by protocols that declare tools in the conversation.
    ToolDeclarationChange tool_declarations = {};
};

struct ChatRequest {
    std::string model;
    std::vector<Message> messages;
    bool stream = true;
    std::optional<float> temperature;
    std::optional<int> max_tokens;
    std::vector<Tool> tools = {};
    ResponseFormat response_format;  ///< For JSON mode / structured outputs
    std::string previous_response_id = {}; ///< Responses API incremental continuation id
    std::string prompt_cache_key = {};     ///< Responses API prompt cache key
    std::string service_tier = {};         ///< Responses API service_tier (e.g. "priority")
    std::string effort = {};               ///< Optional effort hint ("low"/"medium"/"high"/"max")
    std::string session_id = {};            ///< Internal session scope for accounting/routing decisions
    std::string transport_turn_id = {};     ///< Short-lived provider transport scope for one agent turn
    /// The delegated worker this request belongs to (codex-rs
    /// `x-openai-subagent`). Empty for a conversation's own requests. The
    /// provider's wire decides how to name it, if at all.
    std::string subagent_label = {};
    /// The thread that spawned this conversation (codex-rs
    /// `x-codex-parent-thread-id`). Empty for a conversation the user
    /// started.
    std::string parent_thread_id = {};
    /// The turn that spawned this conversation (codex-rs `parent_turn_id`).
    /// Empty for a conversation the user started.
    std::string parent_turn_id = {};
    /// The first turn of the tree this conversation belongs to (codex-rs
    /// `root_turn_id`). A delegated worker keeps the root of the tree it
    /// belongs to, so the whole tree is attributed to one turn.
    std::string root_turn_id = {};
    /// The conversation this request belongs to. A delegated worker owns its
    /// own conversation: it never continues the thread of the conversation
    /// that spawned it, and it keeps its own prompt cache (codex-rs gives
    /// every subagent session its own thread id). Empty: the provider uses
    /// the request's session id.
    std::string conversation_scope = {};
    /// Conversation whose requests may continue a server-side thread. Only an
    /// agent's own step loop sets it; every other request (keep-warm replays,
    /// side queries, compaction) leaves it empty and is sent unthreaded, so it
    /// can never consume the conversation's thread.
    std::string continuation_scope = {};
    /// The caller continues a turn the provider leaves open (end_turn=false,
    /// or an interrupted response). Only an agent's own step loop sets it;
    /// every other request (compaction, side queries, reviews) would take a
    /// partial answer for a finished one, so an interrupted response reaches
    /// it as an error.
    bool continue_open_turns = false;
    /// Ask for the provider's own checkpoint of `messages` instead of a reply
    /// (only when ProviderCapabilities::supports_native_compaction). The
    /// answer carries one ContinuationItem of kind kCheckpointContinuationKind.
    bool native_compaction = false;
    /// Which retention the request's prompt prefix is worth (see
    /// PromptCacheTtlPolicy). Only an agent's own top-level step loop marks
    /// its requests Conversation; a keep-warm replay copies the mark.
    PromptCacheScope prompt_cache_scope = PromptCacheScope::Auxiliary;
    /// False when nothing will read this request's prompt prefix again (the
    /// summary of a conversation whose cache has expired): wires that mark
    /// cache breakpoints then send none, since a cache write costs more than
    /// plain input on Anthropic and is pure overhead for a prefix used once.
    bool cache_prefix = true;
    bool stream_include_usage = false;      ///< Per-request stream usage request (OpenAI-compatible APIs)
    std::unordered_map<std::string, std::string> auth_properties = {}; ///< Provider auth metadata projected into the request lifecycle
    core::context::PromptPlan prompt_plan = {}; ///< Structured stable-to-dynamic system prompt.
    /// Reasoning controls the provider's live catalog reported for `model`.
    /// Model discovery is provider-scoped and never writes to the global
    /// registry, so the transport copies this onto the request (the way it
    /// copies `max_tokens`) to let a serializer honor a model the registry has
    /// never seen. Empty when the provider reported no capability catalog.
    std::optional<ModelReasoningProfile> catalog_reasoning = {};
    /// Serving endpoint's context limit, when its live catalog supplied one.
    std::optional<int> catalog_context_window = {};
    /// Wire the serving endpoint declares for this model, when its live catalog
    /// names one. Empty means the provider's default wire. Copied onto the
    /// request for the same reason as `catalog_context_window`: discovery is
    /// provider-scoped and never reaches the global registry.
    std::optional<std::string> catalog_wire_protocol = {};
    /// Set by apply_tool_declarations: `tools` is the conversation's baseline
    /// and each Message::tool_declarations change is sent in place, as a
    /// `system` message with `unload_tools` / `tools`.
    bool tool_declarations_replayed = false;
    /// Output verbosity the serving endpoint's live catalog prescribes for
    /// `model`, sent as `text.verbosity`. Copied for the same reason.
    std::optional<std::string> catalog_verbosity = {};
    /// `service_tier` ids the live catalog accepts for `model`; nullopt when it
    /// does not say. Copied for the same reason.
    std::optional<std::vector<std::string>> catalog_service_tiers = {};
    /// The live catalog's tier for a request that configures none.
    std::string catalog_default_service_tier = {};
    /// The live catalog says this model accepts durable reasoning-effort
    /// updates (codex-rs `supports_reasoning_effort_updates`). Copied for the
    /// same reason as the other catalog fields: discovery is provider-scoped
    /// and never reaches the global registry.
    bool catalog_supports_reasoning_effort_updates = false;
    /// Live catalog's `tool_mode`, when the row names one. Unset: the curated
    /// card decides. A row that names `direct` turns the code harness off.
    std::optional<CatalogToolMode> catalog_tool_mode = {};
    /// The live catalog's replacement for the guidance a model hears after a
    /// content filter blocked its answer. Unset: the wire's own text.
    std::optional<std::string> catalog_content_filter_guidance = {};
    /// A provider-side advisor: the provider runs a second model inside this
    /// turn, on its own credential. Only the provider's wire knows how to
    /// declare one, so the request carries the specification and the
    /// provider's adapter renders it.
    std::optional<AdvisorSpec> advisor = {};
};

[[nodiscard]] inline bool message_has_image_input(const Message& msg) noexcept {
    return message_has_image_input(msg.content_parts);
}

[[nodiscard]] inline bool message_has_video_input(const Message& msg) noexcept {
    return message_has_video_input(msg.content_parts);
}

[[nodiscard]] inline bool message_has_audio_input(const Message& msg) noexcept {
    return message_has_audio_input(msg.content_parts);
}

[[nodiscard]] inline bool message_has_media_input(const Message& msg) noexcept {
    return message_has_media_input(msg.content_parts);
}

[[nodiscard]] inline bool request_has_image_input(const ChatRequest& req) noexcept {
    for (const auto& msg : req.messages) {
        if (message_has_image_input(msg)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline bool request_has_video_input(const ChatRequest& req) noexcept {
    for (const auto& msg : req.messages) {
        if (message_has_video_input(msg)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline bool request_has_audio_input(const ChatRequest& req) noexcept {
    for (const auto& msg : req.messages) {
        if (message_has_audio_input(msg)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline bool request_has_media_input(const ChatRequest& req) noexcept {
    for (const auto& msg : req.messages) {
        if (message_has_media_input(msg)) {
            return true;
        }
    }
    return false;
}

/// Text bytes one message contributes to a serialized request, before JSON
/// syntax and escaping. Media read from disk at serialization time is not
/// counted.
[[nodiscard]] inline std::size_t estimated_message_bytes(const Message& msg) noexcept {
    std::size_t bytes = msg.role.size() + msg.content.size() + msg.name.size()
        + msg.tool_call_id.size() + msg.reasoning_content.size();
    for (const auto& call : msg.tool_calls) {
        bytes += call.id.size() + call.function.name.size() + call.function.arguments.size();
    }
    for (const auto& part : msg.content_parts) bytes += part.text.size() + part.url.size();
    for (const auto& item : msg.continuation_items) bytes += item.payload.size();
    return bytes;
}

/// Capacity a serializer should reserve for @p req: its system prompt, tools
/// and (unless @p include_messages is false) messages, plus headroom for
/// JSON syntax and escaping. A body holding the whole conversation that grows
/// by doubling instead copies itself at every step, and each outgrown block
/// stays resident in the allocator's cache. Overestimating costs nothing
/// resident: pages never written are never touched.
[[nodiscard]] inline std::size_t estimated_request_bytes(const ChatRequest& req,
                                                         bool include_messages = true) noexcept {
    std::size_t bytes = 0;
    for (const auto& layer : req.prompt_plan.layers()) bytes += layer.content.size();
    // Tool schemas are rendered at serialization time; a typical one is ~1 KiB.
    bytes += req.tools.size() * 1024;
    if (include_messages) {
        for (const auto& msg : req.messages) bytes += estimated_message_bytes(msg) + 128;
    }
    return bytes + bytes / 8 + 8192;
}

[[nodiscard]] inline bool latest_user_message_has_image_input(const ChatRequest& req) noexcept {
    for (auto it = req.messages.rbegin(); it != req.messages.rend(); ++it) {
        if (it->role == "user") {
            return message_has_image_input(*it);
        }
    }
    return false;
}

[[nodiscard]] inline bool latest_user_message_has_video_input(const ChatRequest& req) noexcept {
    for (auto it = req.messages.rbegin(); it != req.messages.rend(); ++it) {
        if (it->role == "user") {
            return message_has_video_input(*it);
        }
    }
    return false;
}

[[nodiscard]] inline bool latest_user_message_has_media_input(const ChatRequest& req) noexcept {
    for (auto it = req.messages.rbegin(); it != req.messages.rend(); ++it) {
        if (it->role == "user") {
            return message_has_media_input(*it);
        }
    }
    return false;
}

[[nodiscard]] inline std::string message_text_for_display(const Message& msg) {
    if (!msg.content.empty()) {
        return msg.content;
    }
    return render_content_parts_as_text(msg.content_parts);
}

inline void degrade_message_to_text_only(Message& msg) {
    if (msg.content.empty()) {
        msg.content = render_content_parts_as_text(msg.content_parts);
    }
    msg.content_parts.clear();
}

struct MediaDegradationOptions {
    bool images = true;
    bool videos = true;
    bool audio = true;
};

[[nodiscard]] inline bool degrades_media_part(const ContentPart& part,
                                   const MediaDegradationOptions options) noexcept {
    return (options.images && part.type == ContentPartType::Image)
        || (options.videos && part.type == ContentPartType::Video)
        || (options.audio && part.type == ContentPartType::Audio);
}

[[nodiscard]] inline bool message_has_degradable_media_input(
    const Message& msg,
    const MediaDegradationOptions options) noexcept {
    return std::ranges::any_of(msg.content_parts,
                               [&](const ContentPart& part) { return degrades_media_part(part, options); });
}

/// codex-rs mcp_tool_call.rs sanitize_mcp_tool_result_for_model: what a model
/// reads in place of media a tool returned that it cannot take.
[[nodiscard]] inline std::string omitted_tool_media_note(ContentPartType type) {
    return std::format("<{} content omitted because you do not support {} input>",
                       media_kind(type), media_kind(type));
}

/// A tool result keeps the media this model takes and its text; each part
/// it cannot take leaves a note saying so, after the result's text.
inline void degrade_tool_result_media(Message& msg, const MediaDegradationOptions options) {
    for (const auto& part : msg.content_parts) {
        if (!degrades_media_part(part, options)) continue;
        if (!msg.content.empty()) msg.content += '\n';
        msg.content += omitted_tool_media_note(part.type);
    }
    std::erase_if(msg.content_parts, [&](const ContentPart& part) { return degrades_media_part(part, options); });
}

inline void degrade_historical_media_inputs(
    ChatRequest& req,
    MediaDegradationOptions options = {}) {
    bool kept_latest_user = false;
    for (auto it = req.messages.rbegin(); it != req.messages.rend(); ++it) {
        if (it->role == "user" && !kept_latest_user) {
            kept_latest_user = true;
            continue;
        }

        if (!message_has_degradable_media_input(*it, options)) continue;
        if (it->role == "tool") {
            degrade_tool_result_media(*it, options);
        } else {
            degrade_message_to_text_only(*it);
        }
    }
}

inline void degrade_historical_image_inputs(ChatRequest& req) {
    degrade_historical_media_inputs(req, {.images = true, .videos = false, .audio = false});
}

inline void degrade_historical_video_inputs(ChatRequest& req) {
    degrade_historical_media_inputs(req, {.images = false, .videos = true, .audio = false});
}

/// Where a wire format can carry media a tool returned (an image `read`
/// opened). Filo stores it on the `tool` message itself.
enum class ToolResultMediaPlacement {
    /// The tool-result block itself accepts media (Anthropic Messages).
    native,
    /// Tool messages are text-only, but a user message may follow them: the
    /// media moves into one synthetic user message after the run of results.
    follow_up_user,
    /// Neither: a user message may not follow a tool message (Mistral). The
    /// tool result keeps its text description only.
    omit,
};

/// Tool-result images one request carries, newest first. Every read image
/// stays in history, so without a bound a long session outgrows the request
/// limits (Anthropic: 32 MB body, 2000 px per side above 20 images; Gemini:
/// 20 MB inline) and every later turn fails. The bytes are raw file bytes:
/// base64 adds a third, which still leaves room for the conversation.
inline constexpr std::size_t kMaxToolResultImages = 20;
inline constexpr std::uintmax_t kMaxToolResultImageBytes = 10 * 1024 * 1024;

/// Detaches the oldest tool-result media once the newest exceed the budget
/// above; each detached result says how to view the file again. An image is
/// evicted only by newer ones, so once out it stays out and the rewritten
/// prefix is stable across later requests.
inline void bound_tool_result_media(ChatRequest& req) {
    std::size_t kept = 0;
    std::uintmax_t bytes = 0;
    bool full = false;
    for (auto& message : std::views::reverse(req.messages)) {
        if (message.role != "tool") continue;
        auto media = std::ranges::stable_partition(message.content_parts, [](const ContentPart& part) {
            return !is_media_part(part.type);
        });
        if (media.empty()) continue;
        for (const auto& part : media) {
            // Pinned bytes are what is sent, whatever the file holds now. A
            // file that vanished costs nothing: the serializer sends a note.
            std::error_code ec;
            std::uintmax_t size = 0;
            if (const auto comma = part.url.find(',');
                is_data_url_for_media(part.type, part.url) && comma != std::string::npos) {
                size = (part.url.size() - comma - 1) / 4 * 3;
            } else {
                size = part.media_file().empty()
                    ? part.url.size()
                    : std::filesystem::file_size(part.media_file(), ec);
            }
            const auto cost = ec ? 0 : size;
            full = full || kept == kMaxToolResultImages || bytes + cost > kMaxToolResultImageBytes;
            if (full) break;
            ++kept;
            bytes += cost;
        }
        if (!full) continue;
        for (const auto& part : media) {
            message.content += std::format(
                "\n[The {} of this result was detached: newer tool images fill the request. "
                "Read {} again to view it.]",
                media_kind(part.type), media_reference(part));
        }
        message.content_parts.erase(media.begin(), media.end());
    }
}

/// Rewrites media on `tool` messages for a wire format that cannot carry it
/// there. Deterministic in the history, so every request of a conversation
/// rewrites the same prefix the same way and prompt caches still match.
inline void place_tool_result_media(ChatRequest& req, ToolResultMediaPlacement placement) {
    if (placement == ToolResultMediaPlacement::native) return;
    const auto tool_media = [](const Message& msg) {
        return msg.role == "tool" && std::ranges::any_of(msg.content_parts, [](const ContentPart& part) {
            return is_media_part(part.type);
        });
    };
    if (std::ranges::none_of(req.messages, tool_media)) return;

    std::vector<Message> messages;
    messages.reserve(req.messages.size() + 4);
    for (std::size_t i = 0; i < req.messages.size(); ++i) {
        if (req.messages[i].role != "tool") {
            messages.push_back(std::move(req.messages[i]));
            continue;
        }
        Message follow_up{.role = "user", .synthetic = true};
        for (; i < req.messages.size() && req.messages[i].role == "tool"; ++i) {
            auto& result = req.messages[i];
            if (tool_media(result)) {
                for (auto& part : result.content_parts) {
                    if (placement != ToolResultMediaPlacement::follow_up_user || !is_media_part(part.type)) continue;
                    follow_up.content_parts.push_back(ContentPart::make_text(std::format(
                        "[The {} returned by tool call {} ({}): {}]",
                        media_kind(part.type), result.tool_call_id, result.name, media_reference(part))));
                    follow_up.content_parts.push_back(std::move(part));
                }
                degrade_message_to_text_only(result);
            }
            messages.push_back(std::move(result));
        }
        --i;
        if (!follow_up.content_parts.empty()) messages.push_back(std::move(follow_up));
    }
    req.messages = std::move(messages);
}

/// The single entry point a provider calls: bounds the tool-result media of
/// a request, then places it where `placement` says the wire format can
/// carry it. A format that omits it skips the bound, whose notes would
/// promise a view the model never had.
inline void fit_tool_result_media(ChatRequest& req, ToolResultMediaPlacement placement) {
    if (placement != ToolResultMediaPlacement::omit) bound_tool_result_media(req);
    place_tool_result_media(req, placement);
}

[[nodiscard]] inline std::size_t count_image_inputs(const ChatRequest& req) noexcept {
    std::size_t count = 0;
    for (const auto& message : req.messages) {
        for (const auto& part : message.content_parts) {
            if (part.type == ContentPartType::Image) {
                ++count;
            }
        }
    }
    return count;
}

/// Replaces the `count` oldest image parts with a text placeholder so a
/// request fits a provider's per-request image limit.
inline void evict_oldest_image_inputs(ChatRequest& req, std::size_t count) {
    for (auto& message : req.messages) {
        for (auto& part : message.content_parts) {
            if (count == 0) {
                return;
            }
            if (part.type != ContentPartType::Image) {
                continue;
            }
            part = ContentPart::make_text(
                "[Attached image omitted from this request to stay within the provider image limit]");
            --count;
        }
    }
}

struct Serializer {
    enum class ReasoningContentPolicy {
        Omit,
        NonEmptyOwned,
        EveryAssistant,
    };

    // How owned assistant reasoning is represented in the messages array.
    // SiblingField is the OpenAI-compatible `reasoning_content` key; ThinkingBlocks
    // is the typed content-array shape (`thinking` + `text`).
    enum class ReasoningContentLayout {
        SiblingField,
        ThinkingBlocks,
    };

    enum class EmptyAssistantContentPolicy {
        Null,
        EmptyStringWhenReasoning,
        EmptyString,
    };

    enum class SystemPromptLayout {
        Leading,
        DynamicTail,
    };

    struct PromptCacheAnchors {
        bool first_system_message = false;
        bool latest_message = false;
        bool last_tool = false;
    };

    struct Options {
        // Vendor extension: providers disagree on whether historical assistant
        // reasoning is forbidden, replayed only when present, or structurally
        // required even when empty. Disabled by default. `reasoning_protocol`
        // identifies the wire family that owns non-empty replay state.
        ReasoningContentPolicy reasoning_content_policy =
            ReasoningContentPolicy::Omit;
        ReasoningContentLayout reasoning_layout =
            ReasoningContentLayout::SiblingField;
        std::string reasoning_protocol;
        // OpenAI-compatible endpoints disagree on the representation of an
        // assistant turn that has no visible text. Some require an empty
        // string for every assistant turn, including tool-call-only turns.
        EmptyAssistantContentPolicy empty_assistant_content_policy =
            EmptyAssistantContentPolicy::Null;
        // OpenAI-compatible providers do not all agree on completion-budget
        // spelling.
        std::string max_tokens_field = "max_tokens";
        // Some providers need provider-specific schema normalization.
        std::function<std::string(std::string_view, bool)> transform_tool_schema;
        std::function<std::optional<std::string>(const Tool&)> serialize_tool_override;
        // When set, tool schemas are projected into the provider's
        // constrained-decoding subset and flagged strict, so the sampler cannot
        // emit an out-of-shape argument. A tool whose contract does not survive
        // the projection is sent permissively instead of weakened.
        std::optional<core::tools::schema::StrictDialect> strict_tools;
        // Provider-neutral cache anchors. Protocol adapters opt in and own the
        // wire contract; the shared serializer only applies the requested JSON
        // annotation to the selected content/tool objects.
        PromptCacheAnchors prompt_cache;
        // A trailing system message is not universally accepted. Protocols
        // must opt in after verifying their endpoint's message-order contract.
        SystemPromptLayout system_prompt_layout = SystemPromptLayout::Leading;
    };

    /// One tool in the Chat Completions `tools` shape, without a cache anchor.
    static std::string serialize_tool(const Tool& tool, const Options& options) {
        if (options.serialize_tool_override) {
            if (auto serialized = options.serialize_tool_override(tool); serialized.has_value()) {
                return std::move(*serialized);
            }
        }
        const auto& def = tool.function;
        std::string serialized_tool = R"({"type":")" + tool.type + R"(","function":{"name":")" + core::utils::escape_json_string(def.name) + R"(","description":")" + core::utils::escape_json_string(def.description) + R"(","parameters":)";
        const std::string canonical_schema =
            core::tools::schema::canonical_input_schema(def);
        const auto strict_schema = options.strict_tools.has_value()
            ? core::tools::schema::strict_input_schema(
                  canonical_schema, *options.strict_tools)
            : std::nullopt;
        const std::string_view schema = strict_schema.has_value()
            ? std::string_view(*strict_schema)
            : std::string_view(canonical_schema);
        serialized_tool += options.transform_tool_schema
            ? options.transform_tool_schema(schema, false)
            : std::string(schema);
        if (strict_schema.has_value()) {
            serialized_tool += R"(,"strict":true)";
        }
        serialized_tool += "}}";
        return serialized_tool;
    }

    /// The `system` messages that replay one recorded declaration change:
    /// unloads first, in a message of their own (an endpoint refuses both in
    /// one message, and a redefined tool must be unloaded before it is
    /// declared again).
    static void append_tool_declaration_messages(std::string& payload,
                                                 const ToolDeclarationChange& change,
                                                 const Options& options) {
        if (change.baseline) return;
        if (!change.removed.empty()) {
            payload += R"(,{"role":"system","unload_tools":[)";
            for (std::size_t i = 0; i < change.removed.size(); ++i) {
                if (i > 0) payload += ',';
                payload += '"';
                payload += core::utils::escape_json_string(change.removed[i]);
                payload += '"';
            }
            payload += "]}";
        }
        if (!change.declared.empty()) {
            payload += R"(,{"role":"system","tools":[)";
            for (std::size_t i = 0; i < change.declared.size(); ++i) {
                if (i > 0) payload += ',';
                payload += serialize_tool(change.declared[i], options);
            }
            payload += "]}";
        }
    }

    static std::string serialize(const ChatRequest& req) {
        return serialize(req, Options{});
    }

    static std::string serialize(const ChatRequest& req, const Options& options) {
        std::string payload;
        payload.reserve(estimated_request_bytes(req));
        payload += R"({"model":")";
        payload += core::utils::escape_json_string(req.model);
        payload += R"(","stream":)";
        payload += req.stream ? "true" : "false";
        
        // C++26 optimization: Use std::to_chars when available (faster than std::to_string).
        if (req.temperature.has_value()) {
            payload += R"(,"temperature":)";
            // Note: C++26 adds floating-point to_chars; use snprintf as high-performance fallback
            char tmp[32];
            int n = std::snprintf(tmp, sizeof(tmp), "%.6g", req.temperature.value());
            if (n > 0 && n < static_cast<int>(sizeof(tmp))) {
                payload.append(tmp, n);
            }
        }
        if (req.max_tokens.has_value()) {
            payload += R"(,")";
            payload += core::utils::escape_json_string(options.max_tokens_field);
            payload += R"(":)";
            char tmp[32];
            auto [ptr, _] = std::to_chars(tmp, tmp + sizeof(tmp), req.max_tokens.value());
            payload.append(tmp, ptr);
        }
        
        // Response format (JSON mode / structured outputs)
        if (req.response_format.is_structured()) {
            payload += R"(,"response_format":{"type":")";
            payload += req.response_format.to_string();
            payload += '"';
            if (req.response_format.type == ResponseFormat::Type::JsonSchema && !req.response_format.schema.empty()) {
                payload += R"(,"schema":)" + req.response_format.schema;
            }
            payload += "}";
        }

        if (!req.tools.empty()) {
            payload += R"(,"tools":[)";
            for (size_t i = 0; i < req.tools.size(); ++i) {
                std::string serialized_tool = serialize_tool(req.tools[i], options);
                if (options.prompt_cache.last_tool && i + 1 == req.tools.size()
                    && serialized_tool.ends_with('}')) {
                    serialized_tool.pop_back();
                    serialized_tool += R"(,"cache_control":{"type":"ephemeral"}})";
                }
                payload += serialized_tool;
                if (i < req.tools.size() - 1) payload += ",";
            }
            payload += "]";
        }

        payload += R"(,"messages":[)";
        // When the request carries a structured prompt plan, the plan owns the
        // system prompt (mirroring AnthropicProtocol::append_system_field).
        // Keep all layers in one leading message unless the protocol supports
        // moving Dynamic layers behind the conversation for prefix caching.
        // System-role messages are legacy carriers of the same content.
        const bool plan_owns_system = !req.prompt_plan.empty();
        const bool split_system = options.system_prompt_layout
            == SystemPromptLayout::DynamicTail;
        const std::string plan_system = plan_owns_system
            ? (split_system
                   ? req.prompt_plan.render_through(
                         core::context::PromptStability::Session)
                   : req.prompt_plan.render())
            : std::string{};
        const std::string plan_dynamic = plan_owns_system && split_system
            ? req.prompt_plan.render_from(
                  core::context::PromptStability::Dynamic)
            : std::string{};
        const auto append_system_message = [&](std::string_view content,
                                              bool cache_message) {
            payload += R"({"role":"system")";
            if (cache_message) {
                payload += R"(,"content":[{"type":"text","text":")";
                payload += core::utils::escape_json_string(content);
                payload += R"(","cache_control":{"type":"ephemeral"}}])";
            } else {
                payload += R"(,"content":")";
                payload += core::utils::escape_json_string(content);
                payload += '"';
            }
            payload += '}';
        };
        const auto first_system = std::ranges::find_if(
            req.messages, [](const Message& message) {
                return message.role == "system";
            });
        const std::size_t first_system_index = first_system == req.messages.end()
            ? req.messages.size()
            : static_cast<std::size_t>(std::distance(req.messages.begin(), first_system));
        bool wrote_message = false;
        if (!plan_system.empty()) {
            append_system_message(
                plan_system, options.prompt_cache.first_system_message);
            wrote_message = true;
        }
        for (size_t i = 0; i < req.messages.size(); ++i) {
            if (plan_owns_system && req.messages[i].role == "system") continue;
            if (wrote_message) payload += ',';
            wrote_message = true;
            const bool cache_message =
                (options.prompt_cache.first_system_message
                 && !plan_owns_system
                 && i == first_system_index)
                || (options.prompt_cache.latest_message
                    && i + 1 == req.messages.size());
            payload += R"({"role":")";
            payload += core::utils::escape_json_string(req.messages[i].role);
            payload += "\"";

            if (!req.messages[i].name.empty()) {
                payload += R"(,"name":")" + core::utils::escape_json_string(req.messages[i].name) + "\"";
            }
            if (!req.messages[i].tool_call_id.empty()) {
                payload += R"(,"tool_call_id":")" + core::utils::escape_json_string(req.messages[i].tool_call_id) + "\"";
            }

            // Vendor extension: only replay reasoning owned by this wire
            // protocol. Legacy messages have no provenance and retain the old
            // behavior for backward-compatible session resumes. When a
            // provider requires a structurally present field (Kimi preserved
            // thinking), foreign reasoning is replaced with an empty value.
            const bool reasoning_owned =
                req.messages[i].reasoning_protocol.empty()
                || (!options.reasoning_protocol.empty()
                    && req.messages[i].reasoning_protocol
                        == options.reasoning_protocol);
            const bool emit_thinking_blocks =
                options.reasoning_layout == ReasoningContentLayout::ThinkingBlocks
                && req.messages[i].role == "assistant"
                && reasoning_owned
                && !req.messages[i].reasoning_content.empty();

            if (emit_thinking_blocks) {
                payload += R"(,"content":[{"type":"thinking","thinking":[{"type":"text","text":")";
                payload += core::utils::escape_json_string(
                    req.messages[i].reasoning_content);
                payload += "\"}]";
                payload += '}';
                if (!req.messages[i].content.empty()) {
                    payload += R"(,{"type":"text","text":")";
                    payload += core::utils::escape_json_string(req.messages[i].content);
                    payload += "\"}";
                }
                payload += ']';
            } else if (!req.messages[i].content_parts.empty()) {
                std::vector<std::string> serialized_parts;
                serialized_parts.reserve(req.messages[i].content_parts.size() + 1);
                bool has_text_part = false;
                for (const auto& part : req.messages[i].content_parts) {
                    if (part.type == ContentPartType::Text && !part.text.empty()) {
                        has_text_part = true;
                        break;
                    }
                }
                if (!has_text_part && !req.messages[i].content.empty()
                    && req.messages[i].content
                        != render_content_parts_as_text(req.messages[i].content_parts)) {
                    serialized_parts.push_back(
                        R"({"type":"text","text":")"
                        + core::utils::escape_json_string(req.messages[i].content)
                        + R"("})");
                }
                for (const auto& part : req.messages[i].content_parts) {
                    if (part.type == ContentPartType::Text) {
                        if (part.text.empty()) continue;
                        serialized_parts.push_back(
                            R"({"type":"text","text":")"
                            + core::utils::escape_json_string(part.text)
                            + R"("})");
                        continue;
                    }

                    // Chat Completions has no `audio_url` part: a recording
                    // is sent as the note that it could not be.
                    if (const auto encoded = part.type == ContentPartType::Audio
                            ? std::nullopt
                            : encode_media_part(part);
                        encoded.has_value()) {
                        std::string serialized_part;
                        const std::string_view kind = media_kind(encoded->type);
                        serialized_part += R"({"type":")";
                        serialized_part += kind;
                        serialized_part += R"(_url",")";
                        serialized_part += kind;
                        serialized_part += R"(_url":{"url":")";
                        serialized_part += core::utils::escape_json_string(encoded->data_url());
                        serialized_part += R"(")";
                        if (!encoded->media_id.empty()) {
                            serialized_part += R"(,"id":")";
                            serialized_part += core::utils::escape_json_string(encoded->media_id);
                            serialized_part += R"(")";
                        }
                        if (encoded->type == ContentPartType::Image) {
                            serialized_part += R"(,"detail":")";
                            serialized_part += core::utils::escape_json_string(encoded->detail);
                            serialized_part += R"(")";
                        }
                        serialized_part += "}}";
                        serialized_parts.push_back(std::move(serialized_part));
                    } else {
                        serialized_parts.push_back(
                            R"({"type":"text","text":")"
                            + core::utils::escape_json_string(
                                unavailable_media_attachment_text(
                                    part.type, media_reference(part)))
                            + R"("})");
                    }
                }
                if (serialized_parts.empty()) {
                    serialized_parts.push_back(
                        R"({"type":"text","text":")"
                        + core::utils::escape_json_string(req.messages[i].content)
                        + R"("})");
                }
                if (cache_message && serialized_parts.back().ends_with('}')) {
                    serialized_parts.back().pop_back();
                    serialized_parts.back() +=
                        R"(,"cache_control":{"type":"ephemeral"}})";
                }
                payload += R"(,"content":[)";
                for (std::size_t part_index = 0;
                     part_index < serialized_parts.size(); ++part_index) {
                    if (part_index != 0) payload += ',';
                    payload += serialized_parts[part_index];
                }
                payload += "]";
            } else if (!req.messages[i].content.empty()) {
                if (cache_message) {
                    payload += R"(,"content":[{"type":"text","text":")"
                        + core::utils::escape_json_string(req.messages[i].content)
                        + R"(","cache_control":{"type":"ephemeral"}}])";
                } else {
                    payload += R"(,"content":")"
                        + core::utils::escape_json_string(req.messages[i].content)
                        + "\"";
                }
            } else if (req.messages[i].role == "assistant"
                       && (options.empty_assistant_content_policy
                               == EmptyAssistantContentPolicy::EmptyString
                           || (options.empty_assistant_content_policy
                                   == EmptyAssistantContentPolicy::EmptyStringWhenReasoning
                               && !req.messages[i].reasoning_content.empty()))) {
                payload += R"(,"content":"")";
            } else {
                // `content` is nullable for an assistant tool call, but the
                // field itself is still required by OpenAI-compatible APIs.
                payload += R"(,"content":null)";
            }

            if (!req.messages[i].tool_calls.empty()) {
                payload += R"(,"tool_calls":[)";
                for (size_t j = 0; j < req.messages[i].tool_calls.size(); ++j) {
                    const auto& tc = req.messages[i].tool_calls[j];
                    payload += R"({"id":")" + core::utils::escape_json_string(tc.id) + R"(","type":")" + core::utils::escape_json_string(tc.type) + R"(","function":{"name":")" + core::utils::escape_json_string(tc.function.name) + R"(","arguments":")" + core::utils::escape_json_string(tc.function.arguments) + R"("}})";
                    if (j < req.messages[i].tool_calls.size() - 1) payload += ",";
                }
                payload += "]";
            }

            const bool emit_non_empty_reasoning =
                options.reasoning_layout == ReasoningContentLayout::SiblingField
                && options.reasoning_content_policy
                    == ReasoningContentPolicy::NonEmptyOwned
                && reasoning_owned
                && !req.messages[i].reasoning_content.empty();
            const bool emit_required_assistant_reasoning =
                options.reasoning_layout == ReasoningContentLayout::SiblingField
                && options.reasoning_content_policy
                    == ReasoningContentPolicy::EveryAssistant
                && req.messages[i].role == "assistant";
            if (emit_non_empty_reasoning || emit_required_assistant_reasoning) {
                const std::string_view reasoning = reasoning_owned
                    ? std::string_view{req.messages[i].reasoning_content}
                    : std::string_view{};
                payload += ",\"reasoning_content\":\""
                    + core::utils::escape_json_string(reasoning) + "\"";
            }

            payload += "}";
            if (req.tool_declarations_replayed) {
                append_tool_declaration_messages(
                    payload, req.messages[i].tool_declarations, options);
            }
        }
        // The dynamic tail goes last so its churn never moves the bytes the
        // prefix cache matches on. It carries no cache anchor: it changes on
        // most turns, so caching through it would only waste cache storage.
        if (!plan_dynamic.empty()) {
            if (wrote_message) payload += ',';
            append_system_message(plan_dynamic, false);
        }
        payload += "]}";
        return payload;
    }
};

} // namespace core::llm
