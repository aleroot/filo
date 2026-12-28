#include "Models.hpp"

#include "MediaWindow.hpp"
#include "../utils/AsciiUtils.hpp"
#include "../utils/Base64.hpp"
#include "../utils/MimeUtils.hpp"

#include <simdjson.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <fstream>
#include <ranges>
#include <sstream>

namespace core::llm {

std::string make_data_url(std::string_view mime_type,
                          std::string_view base64_payload) {
    return std::format("data:{};base64,{}", mime_type, base64_payload);
}

ContentPart ContentPart::make_pinned_image(std::string value,
                                           std::string mime,
                                           std::string_view bytes) {
    auto part = make_image(std::move(value), std::move(mime));
    part.url = make_data_url(part.mime_type, core::utils::Base64::encode(bytes));
    return part;
}

std::optional<InlineDataUrl> decode_inline_data_url(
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

    // Runs for every inline image of every request: the payload is copied
    // once, character by character only when it holds whitespace, and is
    // checked without being decoded.
    const std::string_view raw = url.substr(comma + 1);
    std::string payload;
    if (raw.find_first_of(" \n\r\t") == std::string_view::npos) {
        payload.assign(raw);
    } else {
        payload.reserve(raw.size());
        for (const char ch : raw) {
            if (ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') continue;
            payload.push_back(ch);
        }
    }
    if (payload.empty() || payload.size() % 4 == 1) {
        return std::nullopt;
    }
    while (payload.size() % 4 != 0) {
        payload.push_back('=');
    }
    const auto decoded_size = core::utils::Base64::decoded_size(payload);
    if (!decoded_size.has_value()) {
        return std::nullopt;
    }
    return InlineDataUrl{
        .mime_type = std::string(mime),
        .base64_data = std::move(payload),
        .decoded_size = *decoded_size,
    };
}

std::optional<EncodedMediaPart> encode_media_part(
    const ContentPart& part,
    std::uintmax_t max_inline_video_bytes) {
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
        .url = recovered_from_bad_data_url ? core::utils::SharedString{} : part.url,
        .media_id = part.media_id,
        .mime_type = std::move(mime_type),
        .base64_data = core::utils::Base64::encode(bytes),
        .detail = part.detail.empty() ? "auto" : part.detail,
    };
}

std::optional<std::uintmax_t> audio_part_decoded_bytes(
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

std::optional<double> wav_duration_seconds(std::istream& input) {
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

std::optional<Mp4Timing> mp4_timing(std::istream& input) {
    const auto be = [](const unsigned char* p, int bytes) {
        std::uint64_t value = 0;
        for (int i = 0; i < bytes; ++i) value = value << 8 | p[i];
        return value;
    };
    struct Box {
        std::string type;
        std::uint64_t payload;
        std::uint64_t end;
    };
    // The box at @p at, inside an enclosing box that ends at @p limit;
    // nullopt when its header does not read or its size cannot be.
    const auto box_at = [&](std::uint64_t at, std::uint64_t limit) -> std::optional<Box> {
        unsigned char header[16];
        input.clear();
        input.seekg(static_cast<std::streamoff>(at));
        if (at + 8 > limit || !input.read(reinterpret_cast<char*>(header), 8)) return std::nullopt;
        std::uint64_t size = be(header, 4);
        std::uint64_t payload = at + 8;
        if (size == 1) {
            if (at + 16 > limit || !input.read(reinterpret_cast<char*>(header + 8), 8)) return std::nullopt;
            size = be(header + 8, 8);
            payload = at + 16;
        } else if (size == 0) {
            size = limit - at;
        }
        if (size < payload - at || size > limit - at) return std::nullopt;
        return Box{std::string(reinterpret_cast<const char*>(header) + 4, 4), payload, at + size};
    };
    // The children of @p parent (or of the file) named @p type, in order.
    const auto children = [&](std::uint64_t from, std::uint64_t to, std::string_view type) {
        std::vector<Box> found;
        for (std::uint64_t at = from; at < to;) {
            const auto box = box_at(at, to);
            if (!box) break;
            if (box->type == type) found.push_back(*box);
            at = box->end;
        }
        return found;
    };
    const auto child = [&](const Box& parent, std::string_view type) -> std::optional<Box> {
        auto found = children(parent.payload, parent.end, type);
        if (found.empty()) return std::nullopt;
        return found.front();
    };
    // `bytes` bytes of @p box's payload from @p offset, or empty.
    const auto read_payload = [&](const Box& box, std::uint64_t offset, std::size_t bytes) {
        std::string data(bytes, '\0');
        input.clear();
        input.seekg(static_cast<std::streamoff>(box.payload + offset));
        if (box.payload + offset + bytes > box.end || !input.read(data.data(), static_cast<std::streamsize>(bytes))) {
            data.clear();
        }
        return data;
    };
    // Timescale and duration of an mvhd or mdhd box (same layout up to them).
    const auto header_seconds = [&](const Box& box) -> std::optional<double> {
        const auto version = read_payload(box, 0, 1);
        if (version.empty()) return std::nullopt;
        const bool wide = version[0] == 1;
        const auto fields = read_payload(box, wide ? 20 : 12, wide ? 12 : 8);
        if (fields.empty()) return std::nullopt;
        const auto* p = reinterpret_cast<const unsigned char*>(fields.data());
        const std::uint64_t timescale = be(p, 4);
        const std::uint64_t duration = be(p + 4, wide ? 8 : 4);
        // All ones: the duration is not known.
        if (timescale == 0 || duration == 0 || duration == (wide ? UINT64_MAX : UINT32_MAX)) return std::nullopt;
        return static_cast<double>(duration) / static_cast<double>(timescale);
    };

    input.clear();
    input.seekg(0, std::ios::end);
    const auto length = input.tellg();
    if (length < 8) return std::nullopt;
    const auto file_end = static_cast<std::uint64_t>(length);
    // A file that does not open with one of these boxes is not ISO BMFF.
    const auto first = box_at(0, file_end);
    constexpr std::array<std::string_view, 6> kOpeners = {"ftyp", "moov", "wide", "free", "mdat", "skip"};
    if (!first || std::ranges::find(kOpeners, first->type) == kOpeners.end()) return std::nullopt;
    const auto moov = children(0, file_end, "moov");
    if (moov.empty()) return std::nullopt;
    const auto mvhd = child(moov.front(), "mvhd");
    const auto seconds = mvhd ? header_seconds(*mvhd) : std::nullopt;
    if (!seconds) return std::nullopt;

    Mp4Timing timing{.seconds = *seconds};
    for (const auto& trak : children(moov.front().payload, moov.front().end, "trak")) {
        const auto mdia = child(trak, "mdia");
        const auto hdlr = mdia ? child(*mdia, "hdlr") : std::nullopt;
        if (!hdlr || read_payload(*hdlr, 8, 4) != "vide") continue;
        const auto mdhd = child(*mdia, "mdhd");
        const auto minf = child(*mdia, "minf");
        const auto stbl = minf ? child(*minf, "stbl") : std::nullopt;
        const auto stts = stbl ? child(*stbl, "stts") : std::nullopt;
        const auto track_seconds = mdhd ? header_seconds(*mdhd) : std::nullopt;
        if (!stts || !track_seconds) break;
        const auto count = read_payload(*stts, 4, 4);
        if (count.empty()) break;
        const auto entries = be(reinterpret_cast<const unsigned char*>(count.data()), 4);
        if (entries > (stts->end - stts->payload) / 8) break;
        const auto table = read_payload(*stts, 8, static_cast<std::size_t>(entries * 8));
        std::uint64_t frames = 0;
        for (std::size_t i = 0; i + 8 <= table.size(); i += 8) {
            frames += be(reinterpret_cast<const unsigned char*>(table.data()) + i, 4);
        }
        if (frames > 0) timing.frames_per_second = static_cast<double>(frames) / *track_seconds;
        break;
    }
    return timing;
}

std::size_t estimated_audio_tokens(const ContentPart& part) noexcept {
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

std::string render_content_parts_as_text(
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

bool has_valid_continuation_payload(
    const ContinuationItem& item) {
    if (item.payload.empty()) return false;
    simdjson::dom::parser parser;
    simdjson::padded_string padded(item.payload);
    simdjson::dom::object object;
    return parser.parse(padded).get(object) == simdjson::SUCCESS;
}

std::string omitted_tool_media_note(ContentPartType type) {
    return std::format("<{} content omitted because you do not support {} input>",
                       media_kind(type), media_kind(type));
}

void degrade_tool_result_media(Message& msg, const MediaDegradationOptions options) {
    for (const auto& part : msg.content_parts) {
        if (!degrades_media_part(part, options)) continue;
        if (!msg.content.empty()) msg.content += '\n';
        msg.content += omitted_tool_media_note(part.type);
    }
    std::erase_if(msg.content_parts, [&](const ContentPart& part) { return degrades_media_part(part, options); });
}

void omit_audio_inputs(ChatRequest& req) {
    constexpr MediaDegradationOptions kAudioOnly{.images = false, .videos = false, .audio = true};
    for (auto& message : req.messages) {
        if (!message_has_degradable_media_input(message, kAudioOnly)) continue;
        if (message.role == "tool") {
            degrade_tool_result_media(message, kAudioOnly);
            continue;
        }
        // Serializers send a message's text parts instead of its `content`
        // once it has any, so the content becomes a part before the note does.
        if (!message.content.empty()
            && std::ranges::none_of(message.content_parts, [](const ContentPart& part) {
                   return part.type == ContentPartType::Text;
               })) {
            message.content_parts.insert(message.content_parts.begin(),
                                         ContentPart::make_text(message.content));
        }
        for (auto& part : message.content_parts) {
            if (part.type == ContentPartType::Audio) {
                part = ContentPart::make_text(omitted_tool_media_note(ContentPartType::Audio));
            }
        }
    }
}

void degrade_historical_media_inputs(
    ChatRequest& req,
    MediaDegradationOptions options) {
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

namespace {

/// Bytes a request spends on @p part. Pinned bytes are what is sent, whatever
/// the file holds now. A file that vanished costs nothing: the serializer
/// sends a note.
[[nodiscard]] std::uintmax_t media_part_bytes(const ContentPart& part) {
    if (const auto comma = part.url.find(',');
        is_data_url_for_media(part.type, part.url) && comma != std::string::npos) {
        return (part.url.size() - comma - 1) / 4 * 3;
    }
    if (part.media_file().empty()) return part.url.size();
    std::error_code ec;
    const auto size = std::filesystem::file_size(part.media_file(), ec);
    return ec ? 0 : size;
}

} // namespace

void bound_tool_result_media(ChatRequest& req) {
    std::vector<Message*> results;
    std::vector<MediaItem> items;
    std::size_t step = 0;
    for (auto& message : req.messages) {
        if (message.role == "assistant") ++step;
        if (message.role != "tool") continue;
        MediaItem item{.step = step, .count = 0};
        for (const auto& part : message.content_parts) {
            if (!is_media_part(part.type)) continue;
            ++item.count;
            item.bytes += media_part_bytes(part);
        }
        if (item.count == 0) continue;
        results.push_back(&message);
        items.push_back(item);
    }
    const auto kept = first_media_kept(
        items, {.count = kMaxToolResultImages, .bytes = kMaxToolResultImageBytes});
    for (Message* const message : results | std::views::take(kept)) {
        for (const auto& part : message->content_parts) {
            if (!is_media_part(part.type)) continue;
            message->content += std::format(
                "\n[The {} of this result was detached: newer tool images fill the request. "
                "Read {} again to view it.]",
                media_kind(part.type), media_reference(part));
        }
        std::erase_if(message->content_parts,
                      [](const ContentPart& part) { return is_media_part(part.type); });
    }
}

void place_tool_result_media(ChatRequest& req, ToolResultMediaPlacement placement) {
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

void bound_image_inputs(ChatRequest& req, std::size_t limit) {
    std::vector<ContentPart*> images;
    std::vector<MediaItem> items;
    std::size_t step = 0;
    for (auto& message : req.messages) {
        if (message.role == "assistant") ++step;
        for (auto& part : message.content_parts) {
            if (part.type != ContentPartType::Image) continue;
            images.push_back(&part);
            items.push_back({.step = step});
        }
    }
    for (ContentPart* const image : images | std::views::take(first_media_kept(items, {.count = limit}))) {
        *image = ContentPart::make_text(
            "[Attached image omitted from this request to stay within the provider image limit]");
    }
}

} // namespace core::llm
