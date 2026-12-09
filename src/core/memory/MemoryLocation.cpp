#include "MemoryLocation.hpp"

#include "MemoryStore.hpp"
#include "../utils/PathUtils.hpp"
#include "../utils/StringUtils.hpp"

#include <format>
#include <mutex>
#include <system_error>
#include <utility>

namespace core::memory {

namespace fs = std::filesystem;

namespace {

/// The file name a directory given as a location holds its store in, the same
/// name the default store uses.
constexpr std::string_view kStoreFileName = "memory.json";

struct ProcessLocation {
    std::mutex mutex;
    MemoryLocation location;
};

ProcessLocation& process_location() {
    static ProcessLocation instance;
    return instance;
}

} // namespace

MemoryLocation MemoryLocation::off(std::string origin) {
    MemoryLocation location;
    location.kind_ = Kind::Off;
    location.origin_ = std::move(origin);
    return location;
}

MemoryLocation MemoryLocation::file(fs::path path, std::string origin) {
    MemoryLocation location;
    location.kind_ = Kind::File;
    location.path_ = std::move(path);
    location.origin_ = std::move(origin);
    return location;
}

std::expected<MemoryLocation, std::string> MemoryLocation::parse(
    std::string_view value, std::string_view source, const fs::path& base) {
    const std::string text = core::utils::str::trim_ascii_copy(value);
    if (text.empty()) {
        return std::unexpected(std::format(
            "{} needs a value: off, default, or the path of a memory file.", source));
    }
    std::string origin = std::format("{}={}", source, text);
    const std::string keyword = core::utils::str::to_lower_ascii_copy(text);
    if (keyword == "off" || keyword == "none") return off(std::move(origin));
    if (keyword == "default") return MemoryLocation{};

    fs::path path = core::utils::path::expand_user_path(text);
    if (path.is_relative()) path = base / path;
    path = path.lexically_normal();
    std::error_code ec;
    if (!path.has_filename() || fs::is_directory(path, ec)) path /= kStoreFileName;
    if (fs::exists(path, ec) && !fs::is_regular_file(path, ec)) {
        return std::unexpected(std::format(
            "{}: '{}' is not a memory file.", source, path.string()));
    }
    return file(std::move(path), std::move(origin));
}

std::optional<fs::path> MemoryLocation::store_path() const {
    switch (kind_) {
    case Kind::Default: return MemoryStore::default_path();
    case Kind::Off:     return std::nullopt;
    case Kind::File:    return path_;
    }
    return std::nullopt;
}

std::string memory_off_notice(const MemoryLocation& location) {
    const std::string why = location.origin().empty()
        ? std::string{} : std::format(" ({})", location.origin());
    return std::format("Memory is off for this run{}. Start Filo without it to use memory.", why);
}

std::expected<MemoryLocation, std::string> resolve_memory_location(
    const std::optional<std::string>& cli_value, const char* env_value,
    const fs::path& base) {
    if (cli_value) return MemoryLocation::parse(*cli_value, "--memory", base);
    if (env_value != nullptr && env_value[0] != '\0') {
        return MemoryLocation::parse(env_value, kMemoryEnvironmentVariable, base);
    }
    return MemoryLocation{};
}

MemoryLocation process_memory_location() {
    auto& process = process_location();
    std::lock_guard lock(process.mutex);
    return process.location;
}

void set_process_memory_location(MemoryLocation location) {
    auto& process = process_location();
    std::lock_guard lock(process.mutex);
    process.location = std::move(location);
}

} // namespace core::memory
