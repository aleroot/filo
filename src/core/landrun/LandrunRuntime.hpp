#pragma once

#include <cstddef>
#include <filesystem>

namespace core::landrun {

/**
 * Removes `filo-sandbox-<pid>-XXXXXX` directories under `temp_root` that the
 * current user owns and whose process is gone. Returns how many it removed.
 */
std::size_t remove_stale_landrun_runtimes(const std::filesystem::path& temp_root);

/**
 * Owns the process-private scratch/home tree used by sandboxed children.
 * Creating one first sweeps runtimes orphaned by earlier runs that crashed.
 */
class LandrunRuntime {
public:
    LandrunRuntime();
    ~LandrunRuntime();

    LandrunRuntime(const LandrunRuntime&) = delete;
    LandrunRuntime& operator=(const LandrunRuntime&) = delete;

    [[nodiscard]] const std::filesystem::path& root() const noexcept { return root_; }

private:
    /// An flock on the root, released by the kernel however the process ends.
    struct Lock {
        int fd = -1;
        Lock() = default;
        ~Lock();
        Lock(const Lock&) = delete;
        Lock& operator=(const Lock&) = delete;
    };

    std::filesystem::path root_;
    Lock lock_;
};

} // namespace core::landrun
