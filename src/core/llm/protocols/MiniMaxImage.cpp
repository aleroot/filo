#include "MiniMaxImage.hpp"

#include "core/llm/MediaWindow.hpp"
#include "core/llm/MiniMaxModelTraits.hpp"
#include "core/utils/Base64.hpp"
#include "core/utils/ImageHeader.hpp"
#include "core/utils/MimeUtils.hpp"
#include "core/utils/StringUtils.hpp"

#include <algorithm>
#include <filesystem>
#include <format>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <vector>

namespace core::llm::protocols {
namespace {

/// Base64 characters covering the 12 bytes the longest signature needs.
constexpr std::size_t kSignatureBase64Chars = 16;

/// Why an image is not sent inline.
enum class Withheld { No, Unsupported, MessageFull, RequestFull };

/// A local or inline image of the request.
struct Attachment {
    std::size_t message = 0;
    std::size_t part = 0;
    std::string path;
    std::string mime;
    std::size_t base64_bytes = 0;
    Withheld withheld = Withheld::Unsupported;
};

[[nodiscard]] std::string reason(Withheld withheld, std::size_t per_message) {
    switch (withheld) {
    case Withheld::Unsupported:
        return std::format("MiniMax accepts only JPEG, PNG, GIF or WebP images up to {} MiB",
                           kMiniMaxImageMaxBytes / (1024 * 1024));
    case Withheld::MessageFull:
        return std::format("MiniMax accepts at most {} images per message", per_message);
    case Withheld::RequestFull:
        return std::format("newer images fill this request, which holds at most {} images and {} MiB",
                           kMiniMaxImagesPerRequest, kMiniMaxRequestBodyLimit / (1024 * 1024));
    case Withheld::No: break;
    }
    return {};
}

/// Byte count of padded base64, without decoding it.
[[nodiscard]] std::size_t decoded_size(std::string_view base64) noexcept {
    const std::size_t padding = base64.ends_with("==") ? 2 : base64.ends_with('=') ? 1 : 0;
    return base64.size() / 4 * 3 - padding;
}

/// Labels the image with the MIME its bytes declare. Remote URLs are fetched
/// by MiniMax itself, so they yield no attachment.
[[nodiscard]] std::optional<Attachment> inspect(ContentPart& part) {
    const auto encoded = encode_image_part(part);
    if (encoded && encoded->is_url_reference()) return std::nullopt;
    Attachment attachment{.path = part.path, .mime = part.mime_type};
    if (!encoded) return attachment;
    attachment.mime = encoded->mime_type;
    const auto signature = core::utils::Base64::decode(
        std::string_view(encoded->base64_data).substr(0, kSignatureBase64Chars));
    const auto mime = signature ? minimax_image_mime(*signature) : std::string_view{};
    if (mime.empty() || decoded_size(encoded->base64_data) > kMiniMaxImageMaxBytes) return attachment;
    if (encoded->mime_type != mime) {
        part.url = make_data_url(mime, encoded->base64_data);
        part.mime_type = mime;
    }
    attachment.mime = mime;
    attachment.base64_bytes = encoded->base64_data.size();
    attachment.withheld = Withheld::No;
    return attachment;
}

[[nodiscard]] std::string withheld_text(const Attachment& attachment, std::size_t per_message) {
    std::string text = "[Image omitted: " + reason(attachment.withheld, per_message);
    if (!attachment.path.empty()) text += ". Original file: " + attachment.path;
    return text + ']';
}

/// MiniMax Code's attachment reminder: the model learns which file each
/// image is, and can hand that path to a tool. Empty without local files.
[[nodiscard]] std::string attachment_reminder(std::span<const Attachment> attachments, std::size_t per_message) {
    using core::utils::str::escape_xml;
    std::string entries;
    for (const auto& attachment : attachments) {
        if (attachment.path.empty()) continue;
        const bool sent = attachment.withheld == Withheld::No;
        entries += std::format(R"(<attachment name="{}" mime="{}" path="{}" kind="image" inline="{}">)",
                               escape_xml(std::filesystem::path(attachment.path).filename().string()),
                               escape_xml(attachment.mime.empty() ? "application/octet-stream" : attachment.mime),
                               escape_xml(attachment.path), sent);
        entries += '\n';
        entries += sent ? "This media attachment is also provided inline to the model."
                        : "This image was not sent inline: " + reason(attachment.withheld, per_message)
                              + ". Use the exact local path with an appropriate file/tool workflow when its contents are needed.";
        entries += "\n</attachment>\n";
    }
    if (entries.empty()) return {};
    return "<system-reminder>\nThe user provided local attachments for this turn. "
           "Use the exact file paths below and do not guess filenames.\n" + entries + "</system-reminder>";
}

[[nodiscard]] bool allowed_video_mime(std::string_view mime) noexcept {
    return mime == "video/mp4" || mime == "video/quicktime"
        || mime == "video/x-msvideo" || mime == "video/avi"
        || mime == "video/msvideo" || mime == "video/x-matroska";
}

/// Empty when the video can be sent. `inline_bytes` is its base64 size, or 0
/// for a remote URL MiniMax fetches itself.
[[nodiscard]] std::optional<std::string> video_omission(const ContentPart& part,
                                                       std::size_t& inline_bytes) {
    inline_bytes = 0;
    constexpr std::string_view kNote =
        "[Video omitted: MiniMax accepts MP4, MOV, AVI or MKV up to 50 MiB inline]";
    if (!part.url.empty() && !part.url.starts_with("data:")) return std::nullopt;
    if (!part.url.empty()) {
        const auto inline_url = decode_inline_data_url(ContentPartType::Video, part.url);
        if (!inline_url || !allowed_video_mime(inline_url->mime_type)
            || inline_url->decoded_size > kMiniMaxVideoMaxBytes) {
            return std::string(kNote);
        }
        inline_bytes = inline_url->base64_data.size();
        return std::nullopt;
    }
    if (part.media_file().empty()) return std::string(kNote);
    std::error_code error;
    const auto size = std::filesystem::file_size(part.media_file(), error);
    const auto mime = part.mime_type.empty()
        ? core::utils::mime::guess_type(part.path, false) : part.mime_type;
    if (error || size > kMiniMaxVideoMaxBytes || !allowed_video_mime(mime)) {
        return std::string(kNote);
    }
    inline_bytes = (size + 2) / 3 * 4;
    return std::nullopt;
}

/// Replaces videos MiniMax would reject and returns the base64 bytes of each
/// one still sent, in conversation order.
[[nodiscard]] std::vector<std::size_t> withhold_videos(ChatRequest& request) {
    std::vector<std::size_t> sent;
    std::size_t kept = 0;
    for (auto& message : request.messages) {
        for (auto& part : message.content_parts) {
            if (part.type != ContentPartType::Video) continue;
            std::size_t bytes = 0;
            if (auto note = video_omission(part, bytes)) {
                part = ContentPart::make_text(std::move(*note));
                continue;
            }
            if (kept + bytes > kMiniMaxRequestBodyLimit) {
                part = ContentPart::make_text(
                    "[Video omitted: the request body limit leaves no room for it]");
                continue;
            }
            kept += bytes;
            sent.push_back(bytes);
        }
    }
    return sent;
}

} // namespace

// The image signatures of the WHATWG MIME Sniffing Standard, section 6.1.
std::string_view minimax_image_mime(std::string_view bytes) noexcept {
    const auto header = core::utils::image::sniff(bytes);
    return header ? core::utils::image::vision_mime_type(header->format) : std::string_view{};
}

void prepare_minimax_images(ChatRequest& request) {
    const auto videos = withhold_videos(request);
    auto video = videos.begin();
    const std::size_t per_message = minimax_attachments_per_message(request.model);
    // Oldest first: within a message the first images are the ones kept.
    std::vector<Attachment> attachments;
    std::vector<std::optional<std::size_t>> sent; ///< Attachment of each item; none for a video.
    std::vector<MediaItem> items;
    std::size_t step = 0;
    for (std::size_t m = 0; m < request.messages.size(); ++m) {
        if (request.messages[m].role == "assistant") ++step;
        auto& parts = request.messages[m].content_parts;
        std::size_t inlined = 0;
        for (std::size_t p = 0; p < parts.size(); ++p) {
            if (parts[p].type == ContentPartType::Video) {
                sent.push_back(std::nullopt);
                items.push_back({.step = step, .count = 0, .bytes = *video++, .fixed = true});
            }
            if (parts[p].type != ContentPartType::Image) continue;
            auto attachment = inspect(parts[p]);
            if (!attachment) continue;
            attachment->message = m;
            attachment->part = p;
            if (attachment->withheld == Withheld::No && ++inlined > per_message) {
                attachment->withheld = Withheld::MessageFull;
            }
            if (attachment->withheld == Withheld::No) {
                sent.push_back(attachments.size());
                items.push_back({.step = step, .bytes = attachment->base64_bytes});
            }
            attachments.push_back(std::move(*attachment));
        }
    }

    // History images give way to the ones just attached.
    const auto kept = first_media_kept(items, {.count = kMiniMaxImagesPerRequest,
                                               .bytes = kMiniMaxRequestBodyLimit});
    for (const auto& withheld : sent | std::views::take(kept)) {
        if (withheld) attachments[*withheld].withheld = Withheld::RequestFull;
    }

    for (const auto& attachment : attachments) {
        if (attachment.withheld == Withheld::No) continue;
        request.messages[attachment.message].content_parts[attachment.part] =
            ContentPart::make_text(withheld_text(attachment, per_message));
    }

    // Reminders go in last: inserting them shifts the part indices above.
    for (std::size_t m = 0; m < request.messages.size(); ++m) {
        auto& message = request.messages[m];
        if (message.role != "user") continue;
        const auto reminder = attachment_reminder(std::ranges::equal_range(attachments, m, {}, &Attachment::message), per_message);
        if (!reminder.empty()) message.content_parts.insert(message.content_parts.begin(), ContentPart::make_text(reminder));
    }
}

} // namespace core::llm::protocols
