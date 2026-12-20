#pragma once

#include "OAuthToken.hpp"
#include <optional>
#include <string>

namespace core::auth {

/**
 * @brief Abstract OAuth2 flow. Implementations open a browser, handle device
 *        code flows, or use any other mechanism to obtain tokens.
 *
 * login() is blocking and may throw std::runtime_error on failure or timeout.
 * refresh() is blocking and may throw std::runtime_error on HTTP error.
 */
class IOAuthFlow {
public:
    virtual ~IOAuthFlow() = default;
    virtual OAuthToken login() = 0;
    virtual OAuthToken refresh(std::string_view refresh_token) = 0;

    /**
     * @brief A credential the environment provides without any interaction.
     *
     * Automation exports a token (Claude's CLAUDE_CODE_OAUTH_TOKEN, for
     * example) instead of keeping a login on disk. The token manager consults
     * this before the store, so such a run works without ever logging in, and
     * nothing read here is persisted. Flows without an ambient credential
     * return nullopt.
     */
    [[nodiscard]] virtual std::optional<OAuthToken> environment_token() const {
        return std::nullopt;
    }
};

} // namespace core::auth
