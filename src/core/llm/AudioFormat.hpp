#pragma once

#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <string_view>
#include <vector>

namespace core::llm {

/// A recording format some provider accepts. Each has one canonical media
/// type, which is the one sent (see audio_format_mime).
enum class AudioFormat : std::uint8_t {
    Wav,
    Mp3,
    M4a,
    Ogg,
    Webm,
    Flac,
    Aac,
    Aiff,
};

/// The format a media type names, under any of its common spellings
/// (`audio/x-wav`, `audio/mp3`, `audio/x-m4a`, ...).
[[nodiscard]] std::optional<AudioFormat> audio_format_from_mime(std::string_view mime) noexcept;

/// The format a file name says. `.webm` is not one: it stays a video.
[[nodiscard]] std::optional<AudioFormat> audio_format_from_path(const std::filesystem::path& path);

/// `audio/wav`, `audio/mpeg`, `audio/mp4`, ...
[[nodiscard]] std::string_view audio_format_mime(AudioFormat format) noexcept;

/// `wav`, `mp3`, `m4a`, ...: the name formats are listed by, and the value of
/// a Chat Completions `input_audio.format`.
[[nodiscard]] std::string_view audio_format_name(AudioFormat format) noexcept;

/// A set of formats.
class AudioFormats {
public:
    constexpr AudioFormats() noexcept = default;
    constexpr AudioFormats(std::initializer_list<AudioFormat> formats) noexcept {
        for (const auto format : formats) bits_ |= bit(format);
    }

    [[nodiscard]] constexpr bool contains(AudioFormat format) const noexcept {
        return (bits_ & bit(format)) != 0;
    }
    [[nodiscard]] constexpr bool empty() const noexcept { return bits_ == 0; }

    /// The members, in declaration order of AudioFormat.
    [[nodiscard]] std::vector<AudioFormat> members() const;

private:
    [[nodiscard]] static constexpr std::uint16_t bit(AudioFormat format) noexcept {
        return static_cast<std::uint16_t>(1U << static_cast<unsigned>(format));
    }
    std::uint16_t bits_ = 0;
};

/**
 * What one wire format accepts as audio input. A protocol states it
 * (ApiProtocol::audio_input) and its serializer applies it with
 * plan_audio_refusals, so every wire refuses a recording the same way: in
 * text the model reads, never as a request the endpoint rejects (history is
 * resent every turn, so a rejected recording would fail every later turn).
 */
struct AudioInputPolicy {
    /// Empty: this wire carries no audio.
    AudioFormats formats{};
    /// Decoded bytes one recording may hold.
    std::uintmax_t max_part_bytes = 0;
    /// Decoded bytes all recordings of one request may hold, earlier turns
    /// included; 0 when only the per-recording limit applies.
    std::uintmax_t max_request_bytes = 0;
    /// What the model reads for a format outside `formats`; empty for the
    /// generated note that lists them.
    std::string_view unsupported_format_note{};

    [[nodiscard]] bool carries_audio() const noexcept { return !formats.empty(); }
};

} // namespace core::llm
