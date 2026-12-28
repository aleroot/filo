#pragma once

#include "AudioFormat.hpp"
#include "Models.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace core::llm {

/// codex-rs utils/audio placeholders: what the model reads in place of a
/// recording the Responses API would refuse.
inline constexpr std::string_view kAudioTooLargePlaceholder =
    "audio content omitted because it exceeded the supported size limit; use a smaller audio file";
inline constexpr std::string_view kUnsupportedAudioFormatPlaceholder =
    "audio content omitted because its format is not supported; use wav, mp3, m4a, or ogg";

/// The note for recordings past a request's audio budget of @p limit bytes.
[[nodiscard]] std::string audio_request_limit_note(std::uintmax_t limit);

/// The note for a format @p policy does not accept.
[[nodiscard]] std::string unsupported_audio_format_note(const AudioInputPolicy& policy);

/// The format an audio part is sent in: its own media type, the one its data
/// URL names, or the one its file name says.
[[nodiscard]] std::optional<AudioFormat> audio_part_format(const ContentPart& part);

/// The canonical media type of audio_part_format, or empty.
[[nodiscard]] std::string audio_part_mime(const ContentPart& part);

/// Audio parts a request cannot carry, with what the model reads instead.
using AudioRefusals = std::unordered_map<const ContentPart*, std::string>;

/**
 * The recordings in @p messages that @p policy refuses: a format it does not
 * take, a recording past its size, or one past the request's budget. The
 * oldest recordings give way to the ones being asked about, several at a time
 * to keep the prompt cache (MediaWindow.hpp).
 * Parts with no bytes to send are left to the serializer, which says the
 * file is unavailable.
 */
[[nodiscard]] AudioRefusals plan_audio_refusals(const std::vector<Message>& messages,
                                                const AudioInputPolicy& policy);

} // namespace core::llm
