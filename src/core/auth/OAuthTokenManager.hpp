#pragma once

#include "OAuthToken.hpp"
#include "ITokenStore.hpp"
#include "IOAuthFlow.hpp"
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

namespace core::auth {

/**
 * @brief Thread-safe orchestrator that produces valid OAuth tokens.
 *
 * Resolution order on get_valid_token():
 *   1. Stored token (disk read, valid → return)
 *   2. Stored token expired + has refresh_token → flow.refresh()
 *   3. No usable token → flow.login()  (opens browser, blocks)
 *
 * Disk remains the source of truth so logout and refreshes performed by other
 * Filo instances are observed immediately. The mutex serialises the entire
 * resolution so concurrent callers never trigger a double-login.
 */
class OAuthTokenManager {
public:
    OAuthTokenManager(std::string provider_id,
                      std::shared_ptr<IOAuthFlow>  flow,
                      std::shared_ptr<ITokenStore> store,
                      bool allow_interactive_login = true);

    OAuthToken get_valid_token();

    /**
     * @brief Whether a saved session exists on disk, without refreshing it.
     *
     * Expired-but-refreshable tokens count as present: the refresh is a
     * background detail of get_valid_token(), not a missing credential.
     * Used by presentation code that must not trigger an interactive login.
     */
    [[nodiscard]] bool has_stored_token();

    /// The token of record as stored, possibly expired. Never refreshes or logs in.
    [[nodiscard]] std::optional<OAuthToken> stored_token();

    void save_token(const OAuthToken& token);

    /**
     * @brief Store a token obtained outside this manager's flow, such as one
     *        imported from another client.
     *
     * A token that is no longer valid is renewed through the flow first, so an
     * unusable credential never replaces the stored one; nothing is written when
     * that renewal fails or no refresh token came with it.
     *
     * @return The token as stored.
     */
    OAuthToken adopt(OAuthToken token);
    void force_refresh();
    void login();
    void logout();
    [[nodiscard]] std::string_view provider_id() const noexcept { return provider_id_; }

private:
    [[nodiscard]] OAuthToken refresh(const OAuthToken& current);

    std::string                  provider_id_;
    std::shared_ptr<IOAuthFlow>  flow_;
    std::shared_ptr<ITokenStore> store_;
    std::optional<OAuthToken>    ambient_refreshed_;
    std::mutex                   mutex_;
    bool                         allow_interactive_login_ = true;
};

} // namespace core::auth
