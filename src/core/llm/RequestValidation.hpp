#pragma once

#include "Models.hpp"
#include "ModelRegistry.hpp"

#include <string>
#include <vector>

namespace core::llm {

/**
 * What in @p request the model @p card describes cannot take: max_tokens
 * past its limit, a temperature out of range, and features or media its
 * card says it lacks. A capability counts as missing only on a card that
 * lists them exhaustively. Local videos are checked against the size the
 * endpoint can carry (@p can_upload_video: files over
 * @p max_inline_video_bytes go up as uploads).
 *
 * @return One message per problem; empty when the request fits.
 */
[[nodiscard]] std::vector<std::string> validate_request_against(
    const ChatRequest& request, const ModelInfo& card, bool can_upload_video,
    std::uintmax_t max_inline_video_bytes = kMaxInlineVideoBytes);

} // namespace core::llm
