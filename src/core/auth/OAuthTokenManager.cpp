#include "OAuthTokenManager.hpp"
#include "OAuthErrors.hpp"
#include <stdexcept>

namespace core::auth {
namespace {

void inherit_refresh_context(OAuthToken& refreshed, const OAuthToken& stored) {
    if (refreshed.refresh_token.empty()) refreshed.refresh_token = stored.refresh_token;
    if (refreshed.device_id.empty()) refreshed.device_id = stored.device_id;
    if (refreshed.account_id.empty()) refreshed.account_id = stored.account_id;
    if (refreshed.organization_id.empty()) refreshed.organization_id = stored.organization_id;
    if (refreshed.project_id.empty()) refreshed.project_id = stored.project_id;
    if (refreshed.scopes.empty()) refreshed.scopes = stored.scopes;
    if (refreshed.issuer.empty()) refreshed.issuer = stored.issuer;
    if (refreshed.client_id.empty()) refreshed.client_id = stored.client_id;
    if (refreshed.user_id.empty()) refreshed.user_id = stored.user_id;
    if (refreshed.email.empty()) refreshed.email = stored.email;
    if (refreshed.principal_type.empty()) refreshed.principal_type = stored.principal_type;
    if (refreshed.principal_id.empty()) refreshed.principal_id = stored.principal_id;
    if (refreshed.team_id.empty()) refreshed.team_id = stored.team_id;
    if (refreshed.workspace_id.empty()) refreshed.workspace_id = stored.workspace_id;
}

} // namespace

OAuthTokenManager::OAuthTokenManager(std::string provider_id,
                                     std::shared_ptr<IOAuthFlow>  flow,
                                     std::shared_ptr<ITokenStore> store,
                                     bool allow_interactive_login)
    : provider_id_(std::move(provider_id))
    , flow_(std::move(flow))
    , store_(std::move(store))
    , allow_interactive_login_(allow_interactive_login) {}

OAuthToken OAuthTokenManager::get_valid_token() {
    std::unique_lock lock(mutex_);

    // An environment credential is the one of record when it is set (the way
    // Claude Code automation runs), so it answers before anything on disk and
    // is never persisted. A 401 may replace it with an in-memory refresh.
    if (auto ambient = flow_->environment_token()) {
        if (ambient_refreshed_) {
            if (ambient_refreshed_->is_valid()) return *ambient_refreshed_;
            if (ambient_refreshed_->has_refresh_token()) {
                ambient_refreshed_ = refresh(*ambient_refreshed_);
                return *ambient_refreshed_;
            }
        }
        return *ambient;
    }
    ambient_refreshed_.reset();

    // Serialize disk reload + refresh-token rotation across Filo processes.
    auto refresh_lock = store_->acquire_refresh_lock(provider_id_);

    // 1. Disk (another process may have refreshed or removed it while we waited).
    auto stored = store_->load(provider_id_);
    if (stored) {
        if (stored->is_valid()) {
            return *stored;
        }
        // 2. Expired but refresh token available
        if (stored->has_refresh_token()) {
            OAuthToken refreshed = refresh(*stored);
            store_->save(provider_id_, refreshed);
            return refreshed;
        }
    }

    // 3. Full login (opens browser)
    if (!allow_interactive_login_) {
        throw ReauthenticationRequired(
            provider_id_,
            "The saved OAuth session can no longer be used.");
    }
    OAuthToken token = flow_->login();
    store_->save(provider_id_, token);
    return token;
}

bool OAuthTokenManager::has_stored_token() {
    std::unique_lock lock(mutex_);
    if (flow_->environment_token()) return true;
    try {
        const auto stored = store_->load(provider_id_);
        return stored.has_value()
            && (stored->is_valid() || stored->has_refresh_token());
    } catch (const std::exception&) {
        // A store that cannot be read is not evidence of a missing login.
        return true;
    }
}

std::optional<OAuthToken> OAuthTokenManager::stored_token() {
    std::unique_lock lock(mutex_);
    if (auto ambient = flow_->environment_token()) return ambient;
    return store_->load(provider_id_);
}

void OAuthTokenManager::save_token(const OAuthToken& token) {
    std::unique_lock lock(mutex_);
    auto store_lock = store_->acquire_refresh_lock(provider_id_);
    store_->save(provider_id_, token);
}

OAuthToken OAuthTokenManager::adopt(OAuthToken token) {
    std::unique_lock lock(mutex_);
    auto store_lock = store_->acquire_refresh_lock(provider_id_);
    if (!token.is_valid()) {
        if (!token.has_refresh_token()) {
            throw std::runtime_error(
                "its access token has expired (or carries no expiry) and no refresh "
                "token came with it");
        }
        token = refresh(token);
    }
    store_->save(provider_id_, token);
    return token;
}

void OAuthTokenManager::force_refresh() {
    std::unique_lock lock(mutex_);

    if (auto ambient = flow_->environment_token()) {
        const auto current = ambient_refreshed_.value_or(*ambient);
        if (current.has_refresh_token()) {
            ambient_refreshed_ = refresh(current);
            return;
        }
        throw ReauthenticationRequired(
            provider_id_,
            "No refresh token is available for the environment OAuth credential.");
    }
    ambient_refreshed_.reset();

    auto refresh_lock = store_->acquire_refresh_lock(provider_id_);

    auto stored = store_->load(provider_id_);
    if (stored && stored->has_refresh_token()) {
        OAuthToken refreshed = refresh(*stored);
        store_->save(provider_id_, refreshed);
        return;
    }

    throw ReauthenticationRequired(
        provider_id_,
        "No refresh token is available for the saved OAuth session.");
}

OAuthToken OAuthTokenManager::refresh(const OAuthToken& current) {
    try {
        OAuthToken refreshed = flow_->refresh(current.refresh_token);
        inherit_refresh_context(refreshed, current);
        return refreshed;
    } catch (const OAuthRefreshRejected& error) {
        throw ReauthenticationRequired(
            provider_id_, error.what(), refresh_token_fingerprint(current.refresh_token));
    }
}

void OAuthTokenManager::login() {
    std::unique_lock lock(mutex_);
    OAuthToken token = flow_->login();
    auto store_lock = store_->acquire_refresh_lock(provider_id_);
    store_->save(provider_id_, token);
}

void OAuthTokenManager::logout() {
    std::unique_lock lock(mutex_);
    auto store_lock = store_->acquire_refresh_lock(provider_id_);
    store_->clear(provider_id_);
}

} // namespace core::auth
