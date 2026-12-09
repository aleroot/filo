#pragma once

#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace core::memory {

/// Where this Filo process keeps semantic memory.
///
/// Chosen once at startup from `--memory` or FILO_MEMORY (the flag wins):
/// `off` (or `none`) runs with no memory at all, `default` uses the standard
/// store, and anything else names a store file. The choice lasts for the
/// process and never changes the settings saved inside a store.
class MemoryLocation {
public:
    /// The standard store (MemoryStore::default_path()).
    MemoryLocation() = default;

    /// No store: nothing is recalled, saved, or read from disk.
    [[nodiscard]] static MemoryLocation off(std::string origin = {});
    /// The store kept in @p path, which should be absolute.
    [[nodiscard]] static MemoryLocation file(std::filesystem::path path, std::string origin = {});

    /// Parses one `--memory` / FILO_MEMORY value. A path may start with `~/`;
    /// a relative one resolves against @p base. An existing directory, or a
    /// path ending in a separator, means `memory.json` inside it. @p source
    /// names the setting ("--memory"), so messages can say how memory was
    /// chosen; a file literally named `off` is written `./off`.
    [[nodiscard]] static std::expected<MemoryLocation, std::string> parse(
        std::string_view value, std::string_view source, const std::filesystem::path& base);

    [[nodiscard]] bool is_off() const noexcept { return kind_ == Kind::Off; }
    [[nodiscard]] bool is_default() const noexcept { return kind_ == Kind::Default; }

    /// The store file, or nullopt when memory is off. The default store is
    /// resolved on each call, like MemoryStore::default_path().
    [[nodiscard]] std::optional<std::filesystem::path> store_path() const;

    /// How the location was chosen as the user wrote it ("--memory=off",
    /// "FILO_MEMORY=~/blank.json"); empty when nobody chose it.
    [[nodiscard]] const std::string& origin() const noexcept { return origin_; }

private:
    enum class Kind { Default, Off, File };

    Kind kind_ = Kind::Default;
    std::filesystem::path path_;
    std::string origin_;
};

/// What an off store answers every change with, and what /memory shows:
/// "Memory is off for this run (--memory=off). …".
[[nodiscard]] std::string memory_off_notice(const MemoryLocation& location);

/// The environment variable that chooses the store when `--memory` is absent.
inline constexpr std::string_view kMemoryEnvironmentVariable = "FILO_MEMORY";

/// The location for this process: @p cli_value (`--memory`) when given, else
/// @p env_value (FILO_MEMORY) when set and not empty, else the default.
[[nodiscard]] std::expected<MemoryLocation, std::string> resolve_memory_location(
    const std::optional<std::string>& cli_value, const char* env_value,
    const std::filesystem::path& base);

/// The location every MemoryStore built without a path uses. main() sets it
/// once, before any store is opened; until then it is the default.
[[nodiscard]] MemoryLocation process_memory_location();
void set_process_memory_location(MemoryLocation location);

} // namespace core::memory
