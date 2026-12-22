#pragma once

/**
 * @file FastMode.hpp
 * @brief Fast mode: the same model served faster at a premium price.
 *
 * Providers name it differently on the wire (Anthropic `speed: "fast"`,
 * OpenAI/Codex/xAI/Gemini `service_tier: "priority"`), and each decides which
 * models have it. The agent only asks for a Speed; each protocol says whether
 * it can honor it (ApiProtocolBase::fast_mode_support), writes it, reports
 * the speed the response was actually served at, and classifies a refusal so
 * the transport can send the request again at standard speed.
 *
 * FastModeGate remembers refusals for the life of the process, so a request
 * after a fast-mode rate limit does not ask again until its cooldown ends,
 * and one the provider will not serve fast at all stops asking until the user
 * turns fast mode on again.
 */

#include <chrono>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

namespace core::llm {

enum class Speed : std::uint8_t {
    Standard,
    Fast,
};

/// Whether a model can be served fast where a request is going, and why not.
struct FastModeSupport {
    bool available = false;
    /// Why not, in words the user can act on. Empty when available.
    std::string reason = {};

    [[nodiscard]] static FastModeSupport yes() { return {.available = true}; }
    [[nodiscard]] static FastModeSupport no(std::string reason) {
        return {.available = false, .reason = std::move(reason)};
    }
};

/// How a provider refused a fast request.
struct FastModeRejection {
    enum class Kind : std::uint8_t {
        /// Fast capacity is spent for now (a fast-mode rate limit): standard
        /// speed until the cooldown ends, then fast again.
        Cooldown,
        /// The provider will not serve this model fast for this account.
        Unavailable,
    };
    Kind kind = Kind::Unavailable;
    std::chrono::seconds cooldown{0};
    std::string reason = {};
};

/// What happened to the speed a request asked for, on its final chunk.
struct SpeedOutcome {
    /// The speed the response was served at, as the provider reported it, or
    /// as it was sent when the provider reports nothing.
    Speed served = Speed::Standard;
    /// Why a fast request ran at standard speed. Empty when it ran fast, or
    /// when fast was not asked for.
    std::string note = {};
    /// What the note is about, without the parts that change from one
    /// request to the next (a cooldown's countdown): equal causes compare
    /// equal, so the user is told once.
    std::string cause = {};
};

/// Parses `on`/`off` (and `true`/`false`, `fast`/`standard`, `1`/`0`).
[[nodiscard]] std::optional<Speed> parse_speed(std::string_view value) noexcept;
[[nodiscard]] std::string_view speed_setting_value(Speed speed) noexcept;

/// What a provider's response names as its service tier, read as a speed:
/// `priority` and `fast` are fast, any other tier standard, nothing unknown.
[[nodiscard]] std::optional<Speed> speed_of_service_tier(std::string_view tier) noexcept;

/// True when an HTTP error body mentions one of @p terms (ASCII
/// case-insensitive): how a provider that has no dedicated error code says a
/// request field was refused.
[[nodiscard]] bool body_mentions(std::string_view body,
                                 std::initializer_list<std::string_view> terms) noexcept;

/// Remembers, per endpoint and model, refusals of fast requests.
class FastModeGate {
public:
    using Clock = std::chrono::steady_clock;

    struct State {
        enum class Kind : std::uint8_t { Open, Cooling, Closed };
        Kind kind = Kind::Open;
        Clock::time_point until = {};
        std::string reason = {};

        [[nodiscard]] bool open() const noexcept { return kind == Kind::Open; }
    };

    /// The gate every exchange shares.
    [[nodiscard]] static FastModeGate& instance();

    [[nodiscard]] static std::string key(std::string_view base_url, std::string_view model);

    [[nodiscard]] State state(const std::string& key, Clock::time_point now = Clock::now()) const;
    void record(const std::string& key, const FastModeRejection& rejection,
                Clock::time_point now = Clock::now());
    /// Forgets every refusal: the user asked for fast mode again.
    void reopen();

private:
    mutable std::mutex mutex_;
    std::map<std::string, State, std::less<>> states_;
};

/// Why a fast request was sent at standard speed, for a gate state that is
/// not open.
[[nodiscard]] std::string gate_note(const FastModeGate::State& state,
                                    FastModeGate::Clock::time_point now = FastModeGate::Clock::now());

/// What to tell the user when a response's speed differs from the last one's
/// while fast mode is asked for: that it ran at standard speed and why, or
/// that it is fast again. Nothing when it did not change, or when fast mode
/// was not asked for.
[[nodiscard]] std::optional<std::string> speed_change_notice(
    std::optional<Speed> requested,
    const std::optional<SpeedOutcome>& previous,
    const SpeedOutcome& current);

} // namespace core::llm
