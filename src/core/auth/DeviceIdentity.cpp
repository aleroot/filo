#include "DeviceIdentity.hpp"

#include "core/utils/Crypto.hpp"
#include "core/utils/InterprocessFile.hpp"

#include <cctype>
#include <format>
#include <fstream>
#include <stdexcept>

namespace core::auth {

namespace {
namespace fs = std::filesystem;

std::string read_line(const fs::path& path) {
    std::ifstream file(path);
    std::string value;
    if (!std::getline(file, value)) return {};
    return value;
}

bool valid_device_id(std::string_view id) {
    if (id.size() != 64) return false;
    for (const char c : id) {
        if (!std::isxdigit(static_cast<unsigned char>(c))) return false;
    }
    return true;
}

void write_private(const fs::path& path, std::string_view value) {
    if (fs::is_symlink(fs::symlink_status(path))) {
        throw std::runtime_error("symlink in device identity: " + path.string());
    }
    std::string error;
    if (!core::utils::atomic_write_file(path, value, &error, core::utils::kPrivateFilePermissions)) {
        throw std::runtime_error(error);
    }
}

std::string fresh_device_id() {
    std::string id;
    for (const auto byte : core::utils::crypto::random_bytes(32)) {
        id += std::format("{:02x}", byte);
    }
    return id;
}

} // namespace

PersistentDeviceId::PersistentDeviceId(fs::path directory, std::string filename)
    : path_(std::move(directory) / std::move(filename)) {}

std::string PersistentDeviceId::get() {
    if (auto id = read_line(path_); valid_device_id(id)) return id;
    std::string error;
    const auto lock_path = core::utils::lock_path_for(path_);
    if (fs::is_symlink(fs::symlink_status(lock_path))) {
        throw std::runtime_error("symlink in device identity lock: " + lock_path.string());
    }
    const auto lock = core::utils::InterprocessFileLock::acquire(lock_path, &error);
    if (!lock) throw std::runtime_error(error);
    if (auto id = read_line(path_); valid_device_id(id)) return id;
    const auto id = fresh_device_id();
    write_private(path_, id);
    return id;
}

} // namespace core::auth
