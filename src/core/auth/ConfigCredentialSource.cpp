#include "ConfigCredentialSource.hpp"
#include "OAuthErrors.hpp"
#include "core/config/ConfigSource.hpp"
#include "core/logging/Logger.hpp"

#include <stdexcept>

namespace core::auth {

ConfigCredentialSource::ConfigCredentialSource(
    std::shared_ptr<const core::config::ConfigSource> source, std::string credential_id, Factory factory)
    : source_(std::move(source)), credential_id_(std::move(credential_id)), factory_(std::move(factory)) {
    billing_ = current_source().billing_kind();
}

ICredentialSource& ConfigCredentialSource::current_source() {
    const auto directory = source_->credential_directory(credential_id_);
    if (!current_ || directory != current_directory_) {
        auto next = factory_(directory);
        if (!next) throw std::runtime_error("credential strategy did not create a source");
        current_ = std::move(next);
        current_directory_ = directory;
    }
    return *current_;
}

bool ConfigCredentialSource::adopt_live_login(const ReauthenticationRequired& rejection) {
    const auto rejected_at = current_directory_;
    if (!source_->adopt_live_login(credential_id_, rejection.rejected_refresh_fingerprint())) {
        core::logging::warn("Login '{}' in {} needs a new sign-in: {}",
                            credential_id_, rejected_at.string(), rejection.what());
        return false;
    }
    const auto live_at = source_->credential_directory(credential_id_);
    if (live_at == rejected_at) {
        core::logging::info("Login '{}' in {} was signed in or refreshed since its rejection; retrying with it.",
                            credential_id_, rejected_at.string());
    } else {
        core::logging::info("Login '{}' in {} was rejected; using the live login in {}.",
                            credential_id_, rejected_at.string(), live_at.string());
    }
    return true;
}

AuthInfo ConfigCredentialSource::get_auth() {
    std::lock_guard lock(mutex_);
    try {
        return current_source().get_auth();
    } catch (const ReauthenticationRequired& rejection) {
        if (!adopt_live_login(rejection)) throw;
    }
    return current_source().get_auth();
}

CredentialAvailability ConfigCredentialSource::availability() {
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock()) return CredentialAvailability::Unknown;
    return current_->availability();
}

std::optional<AuthInfo> ConfigCredentialSource::stored_auth() {
    std::lock_guard lock(mutex_);
    return current_source().stored_auth();
}

bool ConfigCredentialSource::refresh_on_auth_failure() {
    std::lock_guard lock(mutex_);
    try {
        return current_source().refresh_on_auth_failure();
    } catch (const ReauthenticationRequired& rejection) {
        // The retry's get_auth reads the adopted login.
        if (!adopt_live_login(rejection)) throw;
        return true;
    }
}

} // namespace core::auth
