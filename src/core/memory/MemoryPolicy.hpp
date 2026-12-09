#pragma once

namespace core::memory {

struct MemoryThreadPolicy {
    bool use_memories = true;
    bool generate_memories = true;
    bool curate_skills = true;

    /// Every switch off: what `/memory pause` sets.
    [[nodiscard]] constexpr bool paused() const noexcept {
        return !use_memories && !generate_memories && !curate_skills;
    }
};

} // namespace core::memory
