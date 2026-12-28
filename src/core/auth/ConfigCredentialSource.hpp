#pragma once

#include "ICredentialSource.hpp"

#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>

namespace core::config { class ConfigSource; }

namespace core::auth {

class ReauthenticationRequired;

/// Decorates an existing credential strategy with configuration-source
/// selection. FileTokenStore and provider-specific OAuth flows remain unaware
/// of layering; each uses one real directory and its normal refresh lock.
/// A refresh the provider rejects is retried once on a live copy of the same
/// login held by another store, before the user is asked to sign in again.
class ConfigCredentialSource final : public ICredentialSource {
public:
    using Factory = std::function<std::shared_ptr<ICredentialSource>(const std::filesystem::path&)>;
    ConfigCredentialSource(std::shared_ptr<const core::config::ConfigSource> source,
                           std::string credential_id, Factory factory);

    AuthInfo get_auth() override;
    CredentialAvailability availability() override;
    std::optional<AuthInfo> stored_auth() override;
    bool refresh_on_auth_failure() override;
    BillingKind billing_kind() const noexcept override { return billing_; }

private:
    ICredentialSource& current_source(); // caller holds mutex_
    /// After a rejected refresh: switches to another store's live login of
    /// the same account if there is one (see ConfigSource::adopt_live_login).
    bool adopt_live_login(const ReauthenticationRequired& rejection); // caller holds mutex_
    std::shared_ptr<const core::config::ConfigSource> source_;
    std::string credential_id_;
    Factory factory_;
    std::filesystem::path current_directory_;
    std::shared_ptr<ICredentialSource> current_;
    BillingKind billing_;
    std::mutex mutex_;
};

} // namespace core::auth
