#include "ControlPlaneCache.hpp"

#include "core/utils/InterprocessFile.hpp"
#include "core/utils/JsonValue.hpp"

#include <stdexcept>

namespace core::llm::claude {

using core::utils::JsonValue;

namespace {

CachedDocument read_cached(const JsonValue* value) {
    if (!value || !value->is_object()) return {};
    const auto* status = value->find("status");
    const auto* etag = value->find("etag");
    const auto* body = value->find("body");
    if (!status || !status->as_integer() || !etag || !etag->is_string()
        || !body || !body->is_string()) {
        return {};
    }
    return {.present = true,
            .status = *status->as_integer(),
            .etag = std::string(etag->as_string()),
            .body = std::string(body->as_string())};
}

} // namespace

ControlPlaneCache load_cache(const std::filesystem::path& path) {
    std::string error;
    const auto root = JsonValue::load(path, &error);
    if (!root || !root->is_object()) return {};
    return {.settings = read_cached(root->find("settings")),
            .policy = read_cached(root->find("policy"))};
}

namespace {
JsonValue write_cached(const CachedDocument& document) {
    if (!document.present) return JsonValue::object();
    auto value = JsonValue::object();
    value.set("status", JsonValue::integer(document.status));
    value.set("etag", document.etag);
    value.set("body", document.body);
    return value;
}

} // namespace

void save_cache(const std::filesystem::path& path,
                const ControlPlaneCache& original,
                const ControlPlaneCache& updates) {
    std::string error;
    const auto lock_path = core::utils::lock_path_for(path);
    const auto lock = core::utils::InterprocessFileLock::acquire(lock_path, &error);
    if (!lock) throw std::runtime_error(error);

    // Reconcile each document independently under the write lock. A process
    // that started with an older snapshot must not overwrite another process's
    // completed update; independent settings/policy updates still merge.
    const auto latest = load_cache(path);
    const auto reconcile = [](const CachedDocument& before,
                              const CachedDocument& desired,
                              const CachedDocument& current) {
        return current != before && current != desired ? current : desired;
    };
    const ControlPlaneCache cache{
        .settings = reconcile(original.settings, updates.settings, latest.settings),
        .policy = reconcile(original.policy, updates.policy, latest.policy),
    };

    auto root = JsonValue::object();
    root.set("settings", write_cached(cache.settings));
    root.set("policy", write_cached(cache.policy));
    if (!core::utils::atomic_write_file(path, root.dump(), &error,
                                        core::utils::kPrivateFilePermissions)) {
        throw std::runtime_error(error);
    }
}

} // namespace core::llm::claude
