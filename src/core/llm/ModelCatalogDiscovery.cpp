#include "ModelCatalogDiscovery.hpp"

#include "LLMProvider.hpp"
#include "ModelRegistry.hpp"
#include "OpenAIEndpointUtils.hpp"
#include "transport/ProviderEgress.hpp"
#include "core/logging/Logger.hpp"
#include "core/utils/StringUtils.hpp"
#include "core/utils/UriUtils.hpp"

#include <cpr/cpr.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <format>
#include <random>
#include <unordered_map>

namespace core::llm {

void request_model_catalog_discovery(
    const std::shared_ptr<LLMProvider>& provider,
    const ModelCatalogDiscoveryOptions& options) {
    if (auto discoverable =
            std::dynamic_pointer_cast<ModelCatalogDiscoverable>(provider)) {
        discoverable->discover_models(options);
    }
}

namespace {

constexpr auto kCatalogSuccessRefreshTtl = std::chrono::minutes{15};
constexpr auto kCatalogRetryBaseDelay = std::chrono::seconds{30};
constexpr auto kCatalogRetryMaxDelay = std::chrono::minutes{30};

[[nodiscard]] bool is_remote_without_auth(std::string_view base_url,
                                          const core::auth::AuthInfo& auth) {
    return !core::utils::uri::is_loopback_http_url(base_url)
        && auth.headers.empty()
        && auth.query_params.empty();
}

/// A client that reads its account before its catalog (the Antigravity hub)
/// does so here too when discovery is the first call it makes.
void prepare_account_before_catalog(
    const ModelCatalogDiscoveryOptions& options,
    std::string_view base_url,
    const std::shared_ptr<core::auth::ICredentialSource>& cred_source,
    protocols::ApiProtocolBase& protocol,
    std::stop_token stop_token) {
    if (options.account_provider.empty() || !cred_source || !protocol.account_pending()) return;
    try {
        const core::auth::AuthInfo auth = cred_source->get_auth();
        // Without credentials the reads would fail and still count as made.
        if (is_remote_without_auth(base_url, auth)) return;
        const std::atomic_bool never_cancelled{false};
        transport::ProviderEgress egress(options.account_provider, base_url, std::string{},
                                         never_cancelled);
        if (egress.refusal()) return;
        protocol.prepare_account(base_url, auth,
                                 [&stop_token] { return stop_token.stop_requested(); },
                                 [&egress](const protocols::ProtocolRequest& request) {
                                     return egress.perform(request);
                                 });
    } catch (...) { /* Best-effort: the request path prepares the account again. */ }
}

[[nodiscard]] std::string build_url(std::string_view base_url,
                                    std::string_view path) {
    std::string base = core::utils::str::trim_trailing_slashes(base_url);
    if (path.empty()) return base;
    if (path.front() == '/') {
        base += path;
    } else {
        base += '/';
        base += path;
    }
    return base;
}

[[nodiscard]] bool should_skip_provider(config::ApiType api_type,
                                        std::string_view base_url,
                                        const protocols::ApiProtocolBase& protocol) {
    return api_type == config::ApiType::Unknown
        || api_type == config::ApiType::LlamaCppLocal
        || !protocol.supports_model_catalog()
        || (api_type == config::ApiType::OpenAI
            && openai_endpoint::is_azure_openai_base_url(base_url));
}

[[nodiscard]] bool catalog_endpoint_is_unsupported(long status_code) noexcept {
    return status_code == 404
        || status_code == 405
        || status_code == 501;
}

[[nodiscard]] int parse_retry_after_seconds(const cpr::Header& headers) {
    for (const auto& [key, value] : headers) {
        if (!core::utils::ascii::iequals(key, "retry-after")) continue;
        try {
            const int seconds = std::stoi(value);
            return std::max(0, seconds);
        } catch (...) {
            return 0;
        }
    }
    return 0;
}

[[nodiscard]] std::chrono::steady_clock::duration retry_delay_for(
    int consecutive_failures,
    int retry_after_seconds) {
    if (retry_after_seconds > 0) {
        return std::chrono::seconds{retry_after_seconds};
    }

    const int exponent = std::clamp(consecutive_failures - 1, 0, 10);
    auto capped = kCatalogRetryBaseDelay * (1 << exponent);
    if (capped > kCatalogRetryMaxDelay) {
        capped = kCatalogRetryMaxDelay;
    }

    const auto max_ms = std::chrono::duration_cast<std::chrono::milliseconds>(capped).count();
    thread_local std::mt19937 rng(std::random_device{}());
    std::uniform_int_distribution<long long> jitter_ms(1000, std::max<long long>(1000, max_ms));
    return std::chrono::milliseconds{jitter_ms(rng)};
}

} // namespace

bool ProviderModelCatalogSnapshot::refresh_due(
    std::chrono::steady_clock::time_point now) const noexcept {
    return !refresh_in_progress
        && state != ModelCatalogDiscoveryState::PermanentSkip
        && now >= next_retry_at;
}

std::string_view model_catalog_key(std::string_view service_id,
                                   std::string_view provider_name) noexcept {
    return service_id.empty() ? provider_name : service_id;
}

ModelCatalogAvailability& ModelCatalogAvailability::instance() {
    static ModelCatalogAvailability availability;
    return availability;
}

bool ModelCatalogAvailability::try_mark_refreshing(
    std::string_view provider_name,
    bool force_refresh) {
    if (provider_name.empty()) return false;

    std::unique_lock lock(mutex_);
    auto& snapshot = providers_[std::string(provider_name)];
    const auto now = std::chrono::steady_clock::now();
    const bool bypass_success_ttl =
        force_refresh
        && snapshot.state == ModelCatalogDiscoveryState::Succeeded;
    if (snapshot.refresh_in_progress
        || snapshot.state == ModelCatalogDiscoveryState::PermanentSkip
        || (!bypass_success_ttl && !snapshot.refresh_due(now))) {
        return false;
    }

    snapshot.state = ModelCatalogDiscoveryState::Refreshing;
    snapshot.refresh_in_progress = true;
    snapshot.last_attempt = now;
    return true;
}

void ModelCatalogAvailability::record_result(
    std::string_view provider_name,
    const ModelCatalogDiscoveryResult& result,
    std::vector<ModelInfo> models) {
    if (provider_name.empty()) return;

    std::string key(provider_name);
    std::unique_lock lock(mutex_);
    const auto existing = providers_.find(key);
    const auto now = std::chrono::steady_clock::now();
    const int previous_failures =
        existing != providers_.end() ? existing->second.consecutive_failures : 0;

    ProviderModelCatalogSnapshot snapshot;
    snapshot.refresh_in_progress = false;
    snapshot.checked = true;
    snapshot.attempted = result.attempted;
    snapshot.fetched = result.fetched;
    snapshot.error = result.error;
    snapshot.last_attempt =
        existing != providers_.end() ? existing->second.last_attempt : now;

    if (result.permanent_skip) {
        snapshot.state = ModelCatalogDiscoveryState::PermanentSkip;
        snapshot.consecutive_failures = 0;
        snapshot.next_retry_at = std::chrono::steady_clock::time_point::max();
    } else if (result.ok() && result.attempted) {
        snapshot.state = ModelCatalogDiscoveryState::Succeeded;
        snapshot.consecutive_failures = 0;
        snapshot.next_retry_at = now + kCatalogSuccessRefreshTtl;
    } else {
        snapshot.state = ModelCatalogDiscoveryState::TransientFailure;
        snapshot.consecutive_failures = previous_failures + 1;
        snapshot.next_retry_at = now + retry_delay_for(
            snapshot.consecutive_failures,
            result.retry_after_seconds);
    }

    if (((snapshot.state == ModelCatalogDiscoveryState::TransientFailure)
            || result.permanent_skip)
        && models.empty()
        && existing != providers_.end()) {
        snapshot.models = existing->second.models;
    } else {
        snapshot.models = std::move(models);
    }

    providers_[std::move(key)] = std::move(snapshot);
    lock.unlock();
    snapshot_cv_.notify_all();
}

ProviderModelCatalogSnapshot ModelCatalogAvailability::snapshot(
    std::string_view provider_name) const {
    std::shared_lock lock(mutex_);
    if (auto it = providers_.find(std::string(provider_name)); it != providers_.end()) {
        return it->second;
    }
    return {};
}

ProviderModelCatalogSnapshot ModelCatalogAvailability::wait_for_snapshot(
    std::string_view provider_name,
    std::chrono::milliseconds timeout,
    std::stop_token stop) const {
    const std::string key(provider_name);
    std::unique_lock lock(mutex_);
    snapshot_cv_.wait_for(lock, stop, timeout, [&] {
        const auto it = providers_.find(key);
        return it != providers_.end()
            && it->second.checked
            && !it->second.refresh_in_progress;
    });
    if (const auto it = providers_.find(key); it != providers_.end()) {
        return it->second;
    }
    return {};
}

ProviderModelCatalogSnapshot request_model_catalog_snapshot(
    const std::shared_ptr<LLMProvider>& provider,
    std::string_view provider_name,
    const ModelCatalogDiscoveryOptions& options,
    std::chrono::milliseconds wait_timeout) {
    std::string catalog_id(provider_name);
    if (provider) {
        if (const auto metadata = provider->metadata();
            metadata && !metadata->service_id.empty()) {
            catalog_id = metadata->service_id;
        }
    }

    auto& availability = ModelCatalogAvailability::instance();
    auto snapshot = availability.snapshot(catalog_id);

    if (snapshot.refresh_due()) {
        request_model_catalog_discovery(provider, options);
        snapshot = availability.snapshot(catalog_id);
    }

    if (snapshot.awaiting_first_catalog()
        && wait_timeout > std::chrono::milliseconds::zero()) {
        snapshot = availability.wait_for_snapshot(
            catalog_id,
            wait_timeout);
    }
    return snapshot;
}

std::optional<bool> ModelCatalogAvailability::contains_model(
    std::string_view provider_name,
    std::string_view model_id) const {
    std::shared_lock lock(mutex_);
    const auto it = providers_.find(std::string(provider_name));
    if (it == providers_.end()) return std::nullopt;

    const auto& snapshot = it->second;
    const bool authoritative = snapshot.state == ModelCatalogDiscoveryState::Succeeded;
    const bool has_stale_catalog = !snapshot.models.empty();
    if (!authoritative && !has_stale_catalog) return std::nullopt;

    return std::ranges::any_of(snapshot.models, [&](const ModelInfo& model) {
        return model.canonical_id == model_id;
    });
}

std::unordered_map<std::string, ProviderModelCatalogSnapshot>
ModelCatalogAvailability::snapshots() const {
    std::shared_lock lock(mutex_);
    return providers_;
}

ModelCatalogDiscoveryResult discover_and_register_models(
    std::string_view provider_name,
    config::ApiType api_type,
    std::string_view base_url,
    const std::shared_ptr<core::auth::ICredentialSource>& cred_source,
    const protocols::ApiProtocolBase& protocol,
    const ModelCatalogDiscoveryOptions& options) {
    ModelCatalogDiscoveryResult discovery;

    const std::string provider_key(provider_name);
    if (should_skip_provider(api_type, base_url, protocol)) {
        discovery.permanent_skip = true;
        return discovery;
    }

    core::auth::AuthInfo auth;
    if (cred_source) {
        auth = cred_source->get_auth();
    }
    const bool oauth_session = auth.properties.contains("oauth");
    const bool subscription_session = oauth_session
        && provider_name.starts_with("grok");
    auto catalog_provider = protocol.model_catalog(provider_name);
    if (!catalog_provider) {
        catalog_provider = make_model_catalog_provider(
            api_type, provider_name, subscription_session);
    }
    if (!catalog_provider) {
        discovery.permanent_skip = true;
        return discovery;
    }
    if (api_type != config::ApiType::Ollama
        && is_remote_without_auth(base_url, auth)) {
        discovery.error = "missing credentials for remote model discovery";
        return discovery;
    }

    discovery.attempted = true;

    const cpr::Header headers = protocol.build_model_catalog_headers(auth);

    std::vector<ModelInfo> available_models;
    std::string page_token;
    const int max_pages = std::max(1, options.max_pages);
    for (int page = 0; page < max_pages; ++page) {
        const std::string path = catalog_provider->model_list_path(page_token);
        const std::string url = core::utils::uri::append_query_params(build_url(base_url, path), auth.query_params);

        const ModelCatalogRequest page_request =
            catalog_provider->catalog_request(page_token, auth);
        const cpr::Timeout timeout{std::max(1, options.timeout_ms)};
        transport::ConnectionLease connections(url);
        cpr::Session session;
        connections.attach(session);
        session.SetUrl(cpr::Url{url});
        session.SetHeader(headers);
        session.SetTimeout(timeout);
        const bool post = page_request.method == "POST";
        if (post) session.SetBody(cpr::Body{page_request.body});
        auto response = post ? session.Post() : session.Get();

        if (response.error) {
            discovery.error = response.error.message;
            break;
        }
        if (response.status_code < 200 || response.status_code >= 300) {
            discovery.retry_after_seconds = parse_retry_after_seconds(response.header);
            discovery.permanent_skip =
                catalog_endpoint_is_unsupported(response.status_code);
            discovery.error = std::format(
                "model discovery for provider '{}' failed with HTTP {}",
                provider_name,
                response.status_code);
            break;
        }

        ModelCatalogResult parsed = catalog_provider->parse_models_response(response.text);
        if (!parsed.ok()) {
            discovery.error = parsed.error;
            break;
        }

        discovery.fetched += static_cast<int>(parsed.models.size());
        for (auto& model : parsed.models) {
            model.provider = provider_key;
            available_models.push_back(std::move(model));
        }

        if (parsed.next_page_token.empty() || parsed.next_page_token == page_token) {
            break;
        }
        page_token = std::move(parsed.next_page_token);
    }

    ModelCatalogAvailability::instance().record_result(
        provider_key,
        discovery,
        std::move(available_models));

    if (!discovery.ok()) {
        core::logging::debug(
            "Model discovery skipped for provider '{}': {}",
            provider_name,
            discovery.error);
    } else if (discovery.fetched > 0) {
        core::logging::debug(
            "Model discovery for provider '{}': fetched {}",
            provider_name,
            discovery.fetched);
    }

    return discovery;
}

void discover_and_register_models_in_background(
    std::string provider_name,
    config::ApiType api_type,
    std::string base_url,
    std::shared_ptr<core::auth::ICredentialSource> cred_source,
    std::unique_ptr<protocols::ApiProtocolBase> protocol,
    ModelCatalogDiscoveryOptions options) {
    ModelCatalogDiscoveryService::instance().request_refresh(
        std::move(provider_name),
        api_type,
        std::move(base_url),
        std::move(cred_source),
        std::move(protocol),
        options);
}

ModelCatalogDiscoveryService& ModelCatalogDiscoveryService::instance() {
    // The worker can still publish and log a result while its jthread is
    // joining at shutdown. Construct these dependencies first so they outlive it.
    (void)ModelCatalogAvailability::instance();
    (void)core::logging::Logger::get_instance();
    static ModelCatalogDiscoveryService service;
    return service;
}

ModelCatalogDiscoveryService::ModelCatalogDiscoveryService()
    : worker_([this](std::stop_token stop_token) { run(stop_token); }) {}

void ModelCatalogDiscoveryService::request_refresh(
    std::string provider_name,
    config::ApiType api_type,
    std::string base_url,
    std::shared_ptr<core::auth::ICredentialSource> cred_source,
    std::unique_ptr<protocols::ApiProtocolBase> protocol,
    ModelCatalogDiscoveryOptions options) {
    if (provider_name.empty() || !protocol) {
        return;
    }

    if (!ModelCatalogAvailability::instance().try_mark_refreshing(
            provider_name,
            options.force_refresh)) {
        return;
    }

    {
        std::lock_guard lock(mutex_);
        queue_.push_back(Task{
            .provider_name = std::move(provider_name),
            .api_type = api_type,
            .base_url = std::move(base_url),
            .cred_source = std::move(cred_source),
            .protocol = std::move(protocol),
            .options = options,
        });
    }
    cv_.notify_one();
}

void ModelCatalogDiscoveryService::run(std::stop_token stop_token) {
    while (!stop_token.stop_requested()) {
        Task task;
        {
            std::unique_lock lock(mutex_);
            cv_.wait(lock, stop_token, [this] {
                return !queue_.empty();
            });
            if (stop_token.stop_requested()) {
                break;
            }
            if (queue_.empty()) {
                continue;
            }

            task = std::move(queue_.front());
            queue_.pop_front();
        }

        try {
            if (stop_token.stop_requested()) {
                ModelCatalogAvailability::instance().record_result(
                    task.provider_name,
                    {},
                    {});
                continue;
            }

            prepare_account_before_catalog(task.options, task.base_url, task.cred_source,
                                           *task.protocol, stop_token);
            const auto result = discover_and_register_models(
                task.provider_name,
                task.api_type,
                task.base_url,
                task.cred_source,
                *task.protocol,
                task.options);

            if (!result.attempted) {
                ModelCatalogAvailability::instance().record_result(
                    task.provider_name,
                    result,
                    {});
            }
        } catch (const std::exception& ex) {
            ModelCatalogDiscoveryResult result;
            result.attempted = true;
            result.error = ex.what();
            ModelCatalogAvailability::instance().record_result(task.provider_name, result, {});
            core::logging::debug(
                "Model discovery failed for provider '{}': {}",
                task.provider_name,
                ex.what());
        } catch (...) {
            ModelCatalogDiscoveryResult result;
            result.attempted = true;
            result.error = "unknown model discovery failure";
            ModelCatalogAvailability::instance().record_result(task.provider_name, result, {});
            core::logging::debug(
                "Model discovery failed for provider '{}': unknown error",
                task.provider_name);
        }
    }
}

} // namespace core::llm
