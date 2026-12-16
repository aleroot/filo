#pragma once

/**
 * @file MediaRejection.hpp
 * @brief What to do with media after an HTTP 400 (Qwen Code media-rejection.ts).
 *
 * A 400 on a request that carries media can be one offending file (oversized
 * image, unsupported MIME type) or the route refusing media altogether
 * (QwenLM/qwen-code#10693, #20115, #20170). When the provider's message
 * implicates a strict subset of the request's media, only those parts are
 * replaced; otherwise every part is. Either way the placeholder carries the
 * provider's own reason, redacted and bounded, instead of claiming the model
 * cannot see that kind of media.
 */

#include "Models.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace core::llm {

/// One media part of a request: messages[message].content_parts[part].
struct MediaPartRef {
    std::size_t message = 0;
    std::size_t part = 0;
    friend bool operator==(const MediaPartRef&, const MediaPartRef&) = default;
};

/// The provider's 400 message, safe to show the model: whitespace collapsed,
/// a leading "400 " dropped, @p secrets and echoed credentials redacted, and
/// at most 400 characters. "HTTP 400" when nothing is left.
[[nodiscard]] std::string format_media_rejection_reason(
    std::string_view error_message, std::span<const std::string> secrets = {});

/// The media parts @p error_message implicates by MIME type, allow-list,
/// file name, reported size or pixel limit, when they are a strict, non-empty
/// subset of the request's media of the kinds @p kinds selects. std::nullopt
/// means every part should go.
[[nodiscard]] std::optional<std::vector<MediaPartRef>> select_rejected_media_parts(
    const ChatRequest& request, std::string_view error_message,
    MediaDegradationOptions kinds = {});

/// Replaces @p parts (or, when empty, every media part of the kinds @p kinds
/// selects, in any message the model did not write) with Qwen Code's
/// placeholder naming @p reason. Returns how many parts were replaced.
std::size_t omit_rejected_media(ChatRequest& request, std::span<const MediaPartRef> parts,
                                std::string_view reason, MediaDegradationOptions kinds = {});

} // namespace core::llm
