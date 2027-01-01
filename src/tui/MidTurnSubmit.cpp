#include "MidTurnSubmit.hpp"

#include "core/utils/AsciiUtils.hpp"
#include "core/utils/StringUtils.hpp"

#include <array>

namespace tui {

MidTurnSubmitMode parse_mid_turn_submit_mode(std::string_view setting) noexcept {
    const std::string_view trimmed = core::utils::str::trim_ascii_view(setting);
    if (core::utils::ascii::iequals(trimmed, kMidTurnSubmitQueue)) {
        return MidTurnSubmitMode::Queue;
    }
    return MidTurnSubmitMode::Steer;
}

std::string_view mid_turn_submit_token(MidTurnSubmitMode mode) noexcept {
    switch (mode) {
        case MidTurnSubmitMode::Queue:
            return kMidTurnSubmitQueue;
        case MidTurnSubmitMode::Steer:
            return kMidTurnSubmitSteer;
    }
    return kMidTurnSubmitSteer;
}

MidTurnSubmitMode resolve_mid_turn_submit(MidTurnSubmitMode default_mode,
                                          SubmitGesture gesture) noexcept {
    if (gesture == SubmitGesture::Default) {
        return default_mode;
    }
    return default_mode == MidTurnSubmitMode::Steer
        ? MidTurnSubmitMode::Queue
        : MidTurnSubmitMode::Steer;
}

std::span<const MidTurnSubmitOption> mid_turn_submit_options() noexcept {
    static constexpr std::array<MidTurnSubmitOption, 2> kOptions{{
        {kMidTurnSubmitSteer, "Steer (Default)"},
        {kMidTurnSubmitQueue, "Queue"},
    }};
    return kOptions;
}

} // namespace tui
