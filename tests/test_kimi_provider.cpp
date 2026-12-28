#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "core/llm/protocols/OpenAIProtocol.hpp"
#include "core/llm/protocols/KimiProtocol.hpp"
#include "core/llm/HttpLLMProvider.hpp"
#include "core/llm/ProviderFactory.hpp"
#include "core/llm/Models.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/config/ConfigManager.hpp"
#include "core/auth/ApiKeyCredentialSource.hpp"
#include "core/auth/KimiClientIdentity.hpp"
#include "core/auth/KimiOAuthFlow.hpp"
#include "core/auth/KimiSessionStore.hpp"
#include "core/auth/OAuthTokenManager.hpp"
#include "core/utils/DetachedWorkTracker.hpp"
#include "core/utils/InterprocessFile.hpp"
#include "core/llm/KimiModelTraits.hpp"
#include "core/llm/KimiUsageClient.hpp"
#include <simdjson.h>
#include "core/tools/Tool.hpp"

using namespace core::llm;
using namespace core::llm::protocols;

namespace fs = std::filesystem;

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

namespace {

struct ScopedEnvVar {
    std::string name;
    std::string old_value;
    bool had_value = false;

    ScopedEnvVar(std::string env_name, const std::string& value)
        : name(std::move(env_name)) {
        if (const char* existing = std::getenv(name.c_str())) {
            had_value = true;
            old_value = existing;
        }
        setenv(name.c_str(), value.c_str(), 1);
    }

    ~ScopedEnvVar() {
        if (had_value) {
            setenv(name.c_str(), old_value.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

struct ScopedEnvClear {
    std::string name;
    std::string old_value;
    bool had_value = false;

    explicit ScopedEnvClear(std::string env_name)
        : name(std::move(env_name)) {
        if (const char* existing = std::getenv(name.c_str())) {
            had_value = true;
            old_value = existing;
        }
        unsetenv(name.c_str());
    }

    ~ScopedEnvClear() {
        if (had_value) {
            setenv(name.c_str(), old_value.c_str(), 1);
        }
    }
};

fs::path make_temp_dir(const std::string& label) {
    const auto path = fs::temp_directory_path()
        / (label + "_" + core::auth::KimiOAuthFlow::generateDeviceId());
    fs::create_directories(path);
    return path;
}

struct ScopedKimiProcessEnv {
    ScopedEnvClear region{"KIMI_CODE_REGION"};
    ScopedEnvClear oauth{"KIMI_CODE_OAUTH_HOST"};
    ScopedEnvClear oauth_alias{"KIMI_OAUTH_HOST"};
    ScopedEnvClear base{"KIMI_CODE_BASE_URL"};
    ScopedEnvClear lang{"LANG"};
    ScopedEnvClear lc_all{"LC_ALL"};
    fs::path dir;
    ScopedEnvVar xdg;

    ScopedKimiProcessEnv()
        : dir(make_temp_dir("filo_kimi_env")),
          xdg("XDG_CONFIG_HOME", dir.string()) {}

    ~ScopedKimiProcessEnv() { fs::remove_all(dir); }
};

fs::path make_temp_video_file(std::string_view filename = "filo-kimi-video.mp4") {
    const auto path = fs::temp_directory_path() / filename;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << "fake-video";
    return path;
}

/// A minimal ISO BMFF file lasting @p seconds: ftyp, an mdat (64-bit sized
/// when @p wide), then moov holding an mvhd (version 1 when @p wide) and a
/// video track of @p fps frames a second (none when 0).
std::string mp4_bytes(double seconds, bool wide = false, std::uint32_t fps = 0) {
    using namespace std::string_literals;
    const auto be = [](std::uint64_t value, int bytes) {
        std::string out;
        for (int i = bytes - 1; i >= 0; --i) out += static_cast<char>((value >> (8 * i)) & 0xff);
        return out;
    };
    const auto box = [&](std::string_view type, const std::string& payload) {
        return be(8 + payload.size(), 4) + std::string(type) + payload;
    };
    constexpr std::uint32_t kTimescale = 600;
    const auto duration = static_cast<std::uint64_t>(seconds * kTimescale);
    // mvhd and mdhd share their layout up to the duration.
    const auto header = [&](std::size_t trailing) {
        return (wide ? "\x01\0\0\0"s : "\0\0\0\0"s) + std::string(wide ? 16 : 8, '\0')
            + be(kTimescale, 4) + be(duration, wide ? 8 : 4) + std::string(trailing, '\0');
    };
    std::string moov = box("mvhd", header(80));
    if (fps > 0) {
        const auto frames = static_cast<std::uint64_t>(seconds * fps);
        const std::string stts = "\0\0\0\0"s + be(1, 4) + be(frames, 4) + be(kTimescale / fps, 4);
        const std::string hdlr = std::string(8, '\0') + "vide" + std::string(12, '\0') + "VideoHandler\0"s;
        moov += box("trak", box("mdia", box("mdhd", header(4)) + box("hdlr", hdlr)
                                            + box("minf", box("stbl", box("stts", stts)))));
    }
    const std::string mdat = wide ? be(1, 4) + "mdat" + be(16 + 4, 8) + "data" : box("mdat", "data");
    return box("ftyp", "isom\0\0\0\0isom"s) + mdat + box("moov", moov);
}

fs::path write_mp4(const fs::path& path, double seconds, std::uint32_t fps = 0) {
    std::ofstream(path, std::ios::binary | std::ios::trunc) << mp4_bytes(seconds, false, fps);
    return path;
}

} // namespace

static ChatRequest make_simple_request(std::string model = "moonshot-v1-8k",
                                       std::string user_text = "Hello") {
    ChatRequest req;
    req.model = std::move(model);
    req.stream = true;
    req.messages.push_back(Message{.role = "user", .content = std::move(user_text)});
    return req;
}

// ─────────────────────────────────────────────────────────────────────────────
// KimiSerializer — basic structure
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("KimiSerializer - model is serialized correctly", "[kimi][serializer]") {
    auto payload = Serializer::serialize(make_simple_request("moonshot-v1-8k"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("model":"moonshot-v1-8k")"));
}

TEST_CASE("KimiSerializer - 32k model is serialized correctly", "[kimi][serializer]") {
    auto payload = Serializer::serialize(make_simple_request("moonshot-v1-32k"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("model":"moonshot-v1-32k")"));
}

TEST_CASE("KimiSerializer - 128k model is serialized correctly", "[kimi][serializer]") {
    auto payload = Serializer::serialize(make_simple_request("moonshot-v1-128k"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("model":"moonshot-v1-128k")"));
}

TEST_CASE("KimiSerializer - k2-5 model is serialized correctly", "[kimi][serializer]") {
    auto payload = Serializer::serialize(make_simple_request("kimi-k2-5"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("model":"kimi-k2-5")"));
}

TEST_CASE("KimiSerializer - k2-5-thinking model is serialized correctly", "[kimi][serializer]") {
    auto payload = Serializer::serialize(make_simple_request("kimi-k2-5-thinking"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("model":"kimi-k2-5-thinking")"));
}

TEST_CASE("KimiSerializer - k2.7 code model is serialized correctly", "[kimi][serializer]") {
    auto payload = Serializer::serialize(make_simple_request("kimi-k2.7-code"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("model":"kimi-k2.7-code")"));
}

TEST_CASE("KimiSerializer - K3 public and subscription model IDs are preserved", "[kimi][serializer]") {
    for (const auto& [model, default_effort] :
         std::array<std::pair<std::string_view, std::string_view>, 5>{{
             {"kimi-k3", "max"},
             {"k3", "high"},
             {"k3-256k", "high"},
             {"k3.1-pro", "high"},
             {"k3.1-pro-highspeed", "high"},
         }}) {
        const auto payload =
            KimiProtocol{}.serialize(make_simple_request(std::string(model)));
        REQUIRE_THAT(
            payload,
            Catch::Matchers::ContainsSubstring(
                R"("model":")" + std::string(model) + "\""));
        if (model == "kimi-k3") {
            REQUIRE_THAT(
                payload,
                Catch::Matchers::ContainsSubstring(
                    R"("reasoning_effort":")"
                    + std::string(default_effort)
                    + "\""));
            REQUIRE_THAT(
                payload,
                !Catch::Matchers::ContainsSubstring(R"("thinking")"));
        } else {
            REQUIRE_THAT(
                payload,
                !Catch::Matchers::ContainsSubstring("reasoning_effort"));
            REQUIRE_THAT(
                payload,
                Catch::Matchers::ContainsSubstring(
                    R"("thinking":{"type":"enabled","effort":")"
                    + std::string(default_effort)
                    + R"(","keep":"all"})"));
        }
    }
}

TEST_CASE("KimiProtocol - K3 maps supported reasoning effort levels",
          "[kimi][serializer][effort]") {
    for (const auto& [requested, expected] :
         std::array<std::pair<std::string_view, std::string_view>, 7>{{
             {"low", "low"},
             {"medium", "high"},
             {"high", "high"},
             {"xhigh", "max"},
             {"max", "max"},
             {"auto", "high"},
             {"off", "high"},
         }}) {
        CAPTURE(requested);
        for (const auto model : {"k3", "k3-256k", "k3.1-pro"}) {
            auto req = make_simple_request(model);
            req.effort = requested;
            const auto payload = KimiProtocol{}.serialize(req);
            REQUIRE_THAT(
                payload,
                !Catch::Matchers::ContainsSubstring("reasoning_effort"));
            REQUIRE_THAT(
                payload,
                Catch::Matchers::ContainsSubstring(
                    R"("thinking":{"type":"enabled","effort":")"
                    + std::string(expected)
                    + R"(","keep":"all"})"));
        }
    }
}

TEST_CASE("KimiSerializer - stream true is included", "[kimi][serializer]") {
    auto req = make_simple_request();
    req.stream = true;
    REQUIRE_THAT(Serializer::serialize(req), Catch::Matchers::ContainsSubstring(R"("stream":true)"));
}

TEST_CASE("KimiSerializer - stream false is included", "[kimi][serializer]") {
    auto req = make_simple_request();
    req.stream = false;
    REQUIRE_THAT(Serializer::serialize(req), Catch::Matchers::ContainsSubstring(R"("stream":false)"));
}

TEST_CASE("KimiSerializer - stream_options included for streaming", "[kimi][serializer]") {
    // Kimi uses OpenAIProtocol with stream_usage=true to include stream_options
    OpenAIProtocol protocol(/*stream_usage=*/true);
    auto req = make_simple_request();
    req.stream = true;
    auto payload = protocol.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("stream_options")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("include_usage":true)"));
}

TEST_CASE("KimiProtocol - stream_options included for streaming by default", "[kimi][serializer]") {
    KimiProtocol protocol;
    auto req = make_simple_request();
    req.stream = true;
    auto payload = protocol.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("stream_options")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("include_usage":true)"));
}

TEST_CASE("KimiProtocol - effort enables Kimi thinking for kimi-for-coding",
          "[kimi][serializer][effort]") {
    KimiProtocol protocol;
    auto req = make_simple_request("kimi-for-coding");
    req.effort = "medium";

    const auto payload = protocol.serialize(req);

    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("reasoning_effort"));
    REQUIRE_THAT(
        payload,
        Catch::Matchers::ContainsSubstring(
            R"("thinking":{"type":"enabled","keep":"all"})"));
}

TEST_CASE("KimiProtocol - effort enables Kimi thinking for K2 models",
          "[kimi][serializer][effort]") {
    KimiProtocol protocol;
    auto req = make_simple_request("kimi-k2.6");
    req.effort = "low";

    const auto payload = protocol.serialize(req);

    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("reasoning_effort"));
    REQUIRE_THAT(
        payload,
        Catch::Matchers::ContainsSubstring(
            R"("thinking":{"type":"enabled","keep":"all"})"));
}

TEST_CASE("KimiProtocol - K2 max effort enables thinking without legacy effort",
          "[kimi][serializer][effort]") {
    KimiProtocol protocol;
    auto req = make_simple_request("kimi-for-coding");
    req.effort = "max";

    const auto payload = protocol.serialize(req);

    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("reasoning_effort"));
    REQUIRE_THAT(
        payload,
        Catch::Matchers::ContainsSubstring(
            R"("thinking":{"type":"enabled","keep":"all"})"));
}

TEST_CASE("KimiProtocol - Kimi Code K2.7 enables thinking on auto effort",
          "[kimi][serializer][effort]") {
    KimiProtocol protocol;
    auto req = make_simple_request("kimi-for-coding");
    req.effort = "auto";

    const auto payload = protocol.serialize(req);

    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("reasoning_effort"));
    REQUIRE_THAT(
        payload,
        Catch::Matchers::ContainsSubstring(
            R"("thinking":{"type":"enabled","keep":"all"})"));
}

TEST_CASE("KimiProtocol - K2.7 Code enables thinking on auto effort",
          "[kimi][serializer][effort]") {
    KimiProtocol protocol;
    auto req = make_simple_request("kimi-k2.7-code");
    req.effort = "auto";

    const auto payload = protocol.serialize(req);

    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("reasoning_effort"));
    REQUIRE_THAT(
        payload,
        Catch::Matchers::ContainsSubstring(
            R"("thinking":{"type":"enabled","keep":"all"})"));
}

TEST_CASE("KimiProtocol - K2.7 Code remains thinking when effort is off",
          "[kimi][serializer][effort]") {
    KimiProtocol protocol;
    auto req = make_simple_request("kimi-k2.7-code");
    req.effort = "off";

    const auto payload = protocol.serialize(req);

    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("reasoning_effort"));
    REQUIRE_THAT(
        payload,
        Catch::Matchers::ContainsSubstring(
            R"("thinking":{"type":"enabled","keep":"all"})"));
}

TEST_CASE("KimiProtocol - effort is omitted on legacy Moonshot models",
          "[kimi][serializer][effort]") {
    KimiProtocol protocol;
    auto req = make_simple_request("moonshot-v1-128k");
    req.effort = "high";

    const auto payload = protocol.serialize(req);

    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("reasoning_effort"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("thinking")"));
}

TEST_CASE("KimiProtocol - off effort cannot disable Kimi Code K2.7",
          "[kimi][serializer][effort]") {
    KimiProtocol protocol;
    auto req = make_simple_request("kimi-for-coding");
    req.effort = "off";

    const auto payload = protocol.serialize(req);

    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("reasoning_effort"));
    REQUIRE_THAT(
        payload,
        Catch::Matchers::ContainsSubstring(
            R"("thinking":{"type":"enabled","keep":"all"})"));
}

TEST_CASE("KimiProtocol - off effort disables switchable K2.6 thinking",
          "[kimi][serializer][effort]") {
    auto req = make_simple_request("kimi-k2.6");
    req.effort = "off";

    const auto payload = KimiProtocol{}.serialize(req);

    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("reasoning_effort"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("thinking":{"type":"disabled"})"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("keep":"all")"));
}

TEST_CASE("KimiProtocol - K3 preserves the selected model when effort is off",
          "[kimi][serializer][effort]") {
    auto req = make_simple_request("k3");
    req.effort = "off";

    const auto payload = KimiProtocol{}.serialize(req);

    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("reasoning_effort"));
    REQUIRE_THAT(
        payload,
        Catch::Matchers::ContainsSubstring(
            R"("thinking":{"type":"enabled","effort":"high","keep":"all"})"));
}

TEST_CASE("KimiProtocol - session id becomes stable prompt cache key",
          "[kimi][serializer][cache]") {
    auto req = make_simple_request("k3");
    req.session_id = "session-123";

    const auto payload = KimiProtocol{}.serialize(req);

    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("prompt_cache_key":"session-123")"));
}

TEST_CASE("KimiProtocol - explicit prompt cache key wins over session id",
          "[kimi][serializer][cache]") {
    auto req = make_simple_request("k3");
    req.session_id = "session-123";
    req.prompt_cache_key = "gateway-key";

    const auto payload = KimiProtocol{}.serialize(req);

    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("prompt_cache_key":"gateway-key")"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("session-123"));
}

TEST_CASE("KimiProtocol - prompt cache profile documents Moonshot's cache",
          "[kimi][prompt-cache]") {
    const auto standard = KimiProtocol{}.prompt_cache_profile("k3");
    CHECK(standard.ttl == std::chrono::minutes{5});
    CHECK(standard.basis == core::llm::PromptCacheBasis::Documented);
    CHECK(standard.replay_renews);
    CHECK(standard.read_cost_percent == 10);
    CHECK(standard.write_cost_percent == 100);

    const auto extended = KimiProtocol{core::llm::PromptCacheTtl::Extended}
                              .prompt_cache_profile("k3.1-pro");
    CHECK(extended.ttl == std::chrono::minutes{5});
    CHECK(extended.basis == core::llm::PromptCacheBasis::Documented);
    CHECK(extended.replay_renews);
    CHECK(extended.read_cost_percent == 10);
    CHECK(extended.write_cost_percent == 100);
    CHECK(extended == standard);

    // Models without published cache prices never justify automatic replays.
    const auto unpriced = KimiProtocol{}.prompt_cache_profile("kimi-for-coding");
    CHECK(unpriced.ttl == std::chrono::minutes{5});
    CHECK(unpriced.read_cost_percent == 0);
    CHECK(unpriced.write_cost_percent == 0);

    CHECK(standard.keyed_by_effort);
    // K2.8 takes an effort too; the K2.7 models have a single level.
    CHECK(unpriced.keyed_by_effort);
    CHECK_FALSE(KimiProtocol{}.prompt_cache_profile("kimi-for-coding-highspeed").keyed_by_effort);
}

TEST_CASE("parse_kimi_cache_lifetimes reads the estimated_cache_duration document",
          "[kimi][prompt-cache]") {
    // As served to a Kimi Code subscription on 2026-12-22.
    const auto table = parse_kimi_cache_lifetimes(
        R"({"config":{"config":{"k3.1-pro":{"cache_duration":1800,"min_tokens_to_hint":200000},)"
        R"("kimi-for-coding":{"cache_duration":3600,"min_tokens_to_hint":200000},)"
        R"("bad":{"cache_duration":-1},"absurd":{"cache_duration":1e300},"none":{}},)"
        R"("version":1},"name":"estimated_cache_duration"})");
    REQUIRE(table);
    CHECK(*table == KimiCacheLifetimeTable{{"k3.1-pro", std::chrono::minutes{30}},
                                           {"kimi-for-coding", std::chrono::hours{1}}});

    for (const std::string_view body : {
             std::string_view{""}, std::string_view{"not json"}, std::string_view{"[]"},
             std::string_view{R"({"error":{"message":"not found"}})"},
             std::string_view{R"({"name":"recommended_effort","config":{"k3":{}}})"},
             std::string_view{
                 R"({"name":"estimated_cache_duration","config":{"version":2,"config":{"k3":{"cache_duration":60}}}})"},
             std::string_view{
                 R"({"name":"estimated_cache_duration","config":{"version":1,"config":{}}})"}}) {
        CAPTURE(body);
        CHECK_FALSE(parse_kimi_cache_lifetimes(body));
    }
}

TEST_CASE("KimiProtocol - a Kimi Code endpoint's cache lifetime replaces the documented one",
          "[kimi][prompt-cache]") {
    std::atomic<int> reads{0};
    auto lifetimes = std::make_shared<KimiCacheLifetimes>(
        [&](std::string_view, const cpr::Header&) -> std::optional<KimiCacheLifetimeTable> {
            ++reads;
            return KimiCacheLifetimeTable{{"k3.1-pro", std::chrono::minutes{30}}};
        });
    auto usage = make_kimi_usage_source(
        [](std::string_view, const cpr::Header&) { return std::nullopt; });
    KimiProtocol provider_protocol(PromptCacheTtl::Standard, usage, lifetimes);
    const cpr::Header headers{{"Authorization", "Bearer test-token"}};
    CHECK(provider_protocol.prompt_cache_profile("k3.1-pro").ttl == std::chrono::minutes{5});

    // The public API publishes no such document.
    (void)provider_protocol.refresh_rate_limit("https://api.moonshot.ai/v1", headers, {});
    CHECK(reads == 0);

    // A request runs on a clone; what it reads serves the provider.
    const auto request_protocol = provider_protocol.clone();
    (void)request_protocol->refresh_rate_limit("https://api.kimi.ai/coding/v1", headers, {});
    (void)request_protocol->refresh_rate_limit("https://api.kimi.ai/coding/v1", headers, {});
    REQUIRE(core::utils::DetachedWorkTracker::instance().wait_for_idle(std::chrono::seconds{5}));
    CHECK(reads == 1);

    const auto profile = provider_protocol.prompt_cache_profile("k3.1-pro");
    CHECK(profile.ttl == std::chrono::minutes{30});
    CHECK(profile.basis == core::llm::PromptCacheBasis::Estimated);
    CHECK(profile.replay_renews);
    CHECK(profile.read_cost_percent == 10);
    // A model the endpoint does not list keeps the documented lifetime.
    CHECK(provider_protocol.prompt_cache_profile("k3").ttl == std::chrono::minutes{5});
}

TEST_CASE("KimiProtocol - pins the extended prompt cache TTL on the wire",
          "[kimi][serializer][cache]") {
    auto req = make_simple_request("k3");

    SECTION("the standard TTL follows the documented 5-minute default") {
        const auto payload = KimiProtocol{}.serialize(req);
        REQUIRE_THAT(
            payload, !Catch::Matchers::ContainsSubstring("prompt_cache_options"));
    }
    SECTION("the extended TTL is requested explicitly") {
        const KimiProtocol protocol{core::llm::PromptCacheTtl::Extended};
        const auto payload = protocol.serialize(req);
        CHECK(protocol.clone()->serialize(req) == payload);
        REQUIRE_THAT(
            payload,
            Catch::Matchers::ContainsSubstring(
                R"("prompt_cache_options":{"mode":"implicit","ttl":"1h"})"));
    }
}

TEST_CASE("ProviderFactory keeps Kimi expiry tracking conservative with an extended TTL",
          "[kimi][factory][cache]") {
    core::config::ProviderConfig config;
    config.model = "k3";
    config.prompt_cache_ttl = "1h";
    auto provider = core::llm::ProviderFactory::create_provider("kimi", config);
    REQUIRE(provider != nullptr);
    // The wire requests 1h, but the effective TTL of an existing prefix may
    // still be 5m. The expiry guard must use that conservative lifetime.
    CHECK(provider->prompt_cache_profile("k3").ttl == std::chrono::minutes{5});
}

TEST_CASE("KimiSerializer - user message content appears in payload", "[kimi][serializer]") {
    auto payload = Serializer::serialize(make_simple_request("moonshot-v1-8k", "Tell me a joke"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("Tell me a joke"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("role":"user")"));
}

TEST_CASE("KimiSerializer - empty messages produce valid JSON", "[kimi][serializer]") {
    ChatRequest req;
    req.model = "moonshot-v1-8k";
    req.stream = true;
    auto payload = Serializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("messages":[])"));
}

TEST_CASE("HttpLLMProvider validates video file size before Kimi upload",
          "[kimi][video][validation]") {
    const auto dir = make_temp_dir("filo_kimi_video_validation");
    const auto video = dir / "too-large.mp4";
    std::ofstream(video, std::ios::binary | std::ios::trunc).close();
    fs::resize_file(video, kMaxLocalVideoBytes + 1);

    ChatRequest req;
    req.model = "kimi-k2.6";
    req.messages.push_back(Message{
        .role = "user",
        .content_parts = {
            ContentPart::make_video(video.string(), "video/mp4"),
        },
    });

    HttpLLMProvider provider(
        "https://api.moonshot.cn/v1",
        core::auth::ApiKeyCredentialSource::as_bearer("test-key"),
        "kimi-k2.6",
        std::make_unique<KimiProtocol>());

    const auto errors = provider.validate_request(req);
    REQUIRE_FALSE(errors.empty());
    CHECK_THAT(errors.front(), Catch::Matchers::ContainsSubstring("exceeds the 100 MB limit"));
}

TEST_CASE("HttpLLMProvider rejects large inline videos when provider has no upload path",
          "[kimi][video][validation]") {
    const std::string model_id = "test-inline-video-model-"
        + core::auth::KimiOAuthFlow::generateDeviceId();

    ModelInfo model;
    model.canonical_id = model_id;
    model.display_name = "Test Inline Video Model";
    model.provider = "test";
    model.context_window = 128000;
    model.max_output_tokens = 4096;
    model.capabilities =
        static_cast<uint32_t>(ModelCapability::TextInput)
        | static_cast<uint32_t>(ModelCapability::TextOutput)
        | static_cast<uint32_t>(ModelCapability::Streaming)
        | static_cast<uint32_t>(ModelCapability::VideoInput);
    model.tier = ModelTier::Balanced;
    ModelRegistry::instance().register_model(std::move(model));

    const auto dir = make_temp_dir("filo_inline_video_validation");
    const auto video = dir / "too-large-for-inline.mp4";
    std::ofstream(video, std::ios::binary | std::ios::trunc).close();
    fs::resize_file(video, kMaxInlineVideoBytes + 1);

    ChatRequest req;
    req.model = model_id;
    req.messages.push_back(Message{
        .role = "user",
        .content_parts = {
            ContentPart::make_video(video.string(), "video/mp4"),
        },
    });

    HttpLLMProvider provider(
        "https://example.invalid/v1",
        core::auth::ApiKeyCredentialSource::as_bearer("test-key"),
        model_id,
        std::make_unique<OpenAIProtocol>());

    const auto errors = provider.validate_request(req);
    REQUIRE_FALSE(errors.empty());
    CHECK_THAT(errors.front(), Catch::Matchers::ContainsSubstring(
        "can only inline videos up to 20 MB"));
}

TEST_CASE("HttpLLMProvider lets a video that can no longer be read through as a note",
          "[kimi][video][validation][regression]") {
    // History is resent every turn: refusing the request for a video that
    // was emptied or deleted since it was attached refused every later turn.
    const auto dir = make_temp_dir("filo_unreadable_video_validation");
    const auto empty = dir / "emptied.mp4";
    std::ofstream(empty, std::ios::binary | std::ios::trunc).close();

    ChatRequest req;
    req.model = "kimi-k2.6";
    req.messages.push_back(Message{
        .role = "user",
        .content_parts = {
            ContentPart::make_video(empty.string(), "video/mp4"),
            ContentPart::make_video((dir / "deleted.mp4").string(), "video/mp4"),
        },
    });

    HttpLLMProvider provider(
        "https://api.moonshot.cn/v1",
        core::auth::ApiKeyCredentialSource::as_bearer("test-key"),
        "kimi-k2.6",
        std::make_unique<KimiProtocol>());

    CHECK(provider.validate_request(req).empty());
    const auto payload = KimiProtocol{}.serialize(req);
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring("[Attached video unavailable: " + empty.string()));
    CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("data:video/mp4;base64,\""));
}

// ─────────────────────────────────────────────────────────────────────────────
// KimiSerializer — optional parameters
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("KimiSerializer - temperature omitted when not set", "[kimi][serializer]") {
    auto req = make_simple_request();
    // req.temperature not set
    REQUIRE_THAT(Serializer::serialize(req), !Catch::Matchers::ContainsSubstring("temperature"));
}

TEST_CASE("KimiSerializer - temperature included when set", "[kimi][serializer]") {
    auto req = make_simple_request();
    req.temperature = 0.7f;
    REQUIRE_THAT(Serializer::serialize(req), Catch::Matchers::ContainsSubstring(R"("temperature")"));
}

TEST_CASE("KimiSerializer - max_tokens omitted when not set", "[kimi][serializer]") {
    REQUIRE_THAT(Serializer::serialize(make_simple_request()), !Catch::Matchers::ContainsSubstring("max_tokens"));
}

TEST_CASE("KimiSerializer - max_tokens included when set", "[kimi][serializer]") {
    auto req = make_simple_request();
    req.max_tokens = 4096;
    REQUIRE_THAT(Serializer::serialize(req), Catch::Matchers::ContainsSubstring(R"("max_tokens":4096)"));
}

TEST_CASE("KimiProtocol - max_tokens is sent as max_completion_tokens",
          "[kimi][serializer]") {
    KimiProtocol protocol;
    auto req = make_simple_request("kimi-for-coding");
    req.max_tokens = 4096;

    const auto payload = protocol.serialize(req);

    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("max_completion_tokens":4096)"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("max_tokens":4096)"));
}

// ─────────────────────────────────────────────────────────────────────────────
// KimiSerializer — multi-turn conversation roles
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("KimiSerializer - system message serialized with correct role", "[kimi][serializer]") {
    ChatRequest req;
    req.model = "moonshot-v1-8k";
    req.stream = true;
    req.messages = {
        Message{.role = "system", .content = "You are Kimi, made by Moonshot AI."},
        Message{.role = "user",   .content = "Hello"}
    };
    auto payload = Serializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("role":"system")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("You are Kimi, made by Moonshot AI."));
}

TEST_CASE("KimiSerializer - assistant message serialized with correct role", "[kimi][serializer]") {
    ChatRequest req;
    req.model = "moonshot-v1-8k";
    req.stream = true;
    req.messages = {
        Message{.role = "user",      .content = "Hi"},
        Message{.role = "assistant", .content = "Hello there!"},
        Message{.role = "user",      .content = "Bye"}
    };
    auto payload = Serializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("role":"assistant")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("Hello there!"));
}

TEST_CASE("KimiSerializer - tool response message with tool_call_id", "[kimi][serializer]") {
    ChatRequest req;
    req.model = "moonshot-v1-8k";
    req.stream = true;
    Message tool_resp;
    tool_resp.role = "tool";
    tool_resp.content = R"({"exit_code": 0, "output": "hello"})";
    tool_resp.tool_call_id = "call_abc123";
    tool_resp.name = "run_terminal_command";
    req.messages.push_back(tool_resp);

    auto payload = Serializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("tool_call_id":"call_abc123")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("name":"run_terminal_command")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("role":"tool")"));
}

TEST_CASE("KimiSerializer - assistant message with tool_calls uses null content", "[kimi][serializer]") {
    ChatRequest req;
    req.model = "moonshot-v1-8k";
    req.stream = true;
    Message assistant_msg;
    assistant_msg.role = "assistant";
    // No text content — assistant is making a tool call
    ToolCall tc;
    tc.id = "call_xyz";
    tc.type = "function";
    tc.function.name = "read";
    tc.function.arguments = R"({"path": "/etc/hosts"})";
    assistant_msg.tool_calls = {tc};
    req.messages.push_back(assistant_msg);

    KimiProtocol protocol;
    auto payload = protocol.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("tool_calls")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("id":"call_xyz")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("name":"read")"));
    // Empty content with tool_calls should emit null, not an empty string
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("content":"")"));
    // No reasoning_content when empty — sending "" causes Kimi 400 on non-thinking models
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("reasoning_content"));
}

TEST_CASE("KimiSerializer - a Responses custom tool call is replayed as a function call",
          "[kimi][serializer][regression]") {
    // Switching from Codex (freeform `exec` call kept as type "custom") to
    // Kimi made every request fail with 400 "tokenization failed".
    ChatRequest req;
    req.model = "k3.1-pro";
    req.stream = true;
    Message assistant_msg;
    assistant_msg.role = "assistant";
    ToolCall tc;
    tc.id = "call_exec";
    tc.type = "custom";
    tc.function.name = "exec";
    tc.function.arguments = R"({"source":"await tools.read"})";
    assistant_msg.tool_calls = {tc};
    req.messages.push_back(assistant_msg);

    const auto payload = KimiProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"({"id":"call_exec","type":"function","function":{"name":"exec")"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("type":"custom")"));
}

TEST_CASE("KimiSerializer - assistant tool_calls message with reasoning_content includes it", "[kimi][serializer]") {
    // For kimi-k2-5-thinking: the model returns reasoning_content alongside tool_calls.
    // It must be echoed back in the next request so Kimi can correlate the reasoning.
    ChatRequest req;
    req.model = "kimi-k2-5-thinking";
    req.stream = true;
    Message assistant_msg;
    assistant_msg.role = "assistant";
    assistant_msg.reasoning_content = "I should read the file first.";
    ToolCall tc;
    tc.id = "call_think";
    tc.type = "function";
    tc.function.name = "read";
    tc.function.arguments = R"({"path": "/etc/hosts"})";
    assistant_msg.tool_calls = {tc};
    req.messages.push_back(assistant_msg);

    KimiProtocol protocol;
    auto payload = protocol.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("reasoning_content":"I should read the file first.")"));
}

TEST_CASE("KimiProtocol - preserved thinking emits empty reasoning on every assistant message",
          "[kimi][serializer][thinking][preserved]") {
    for (const std::string model : {"kimi-k3", "k3", "k3-256k"}) {
        CAPTURE(model);
        ChatRequest req;
        req.model = model;
        req.messages.push_back(Message{.role = "user", .content = "Start."});
        req.messages.push_back(Message{.role = "assistant", .content = "Done."});
        req.messages.push_back(Message{.role = "user", .content = "Continue."});

        const auto payload = KimiProtocol{}.serialize(req);
        REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
            R"("role":"assistant","content":"Done.","reasoning_content":"")"));
        REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
            R"("role":"user","content":"Start."})"));
        REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
            R"("role":"user","content":"Continue."})"));
    }
}

TEST_CASE("KimiProtocol - K2 backfills empty reasoning only when preservation is enabled",
          "[kimi][serializer][thinking][preserved]") {
    ChatRequest req;
    req.model = "kimi-k2.6";
    req.messages.push_back(Message{.role = "assistant", .content = "Done."});

    req.effort = "high";
    const auto preserved = KimiProtocol{}.serialize(req);
    REQUIRE_THAT(preserved, Catch::Matchers::ContainsSubstring(
        R"("reasoning_content":"")"));
    REQUIRE_THAT(preserved, Catch::Matchers::ContainsSubstring(
        R"("thinking":{"type":"enabled","keep":"all"})"));

    req.effort = "off";
    const auto disabled = KimiProtocol{}.serialize(req);
    REQUIRE_THAT(disabled, !Catch::Matchers::ContainsSubstring("reasoning_content"));
    REQUIRE_THAT(disabled, Catch::Matchers::ContainsSubstring(
        R"("thinking":{"type":"disabled"})"));
}

TEST_CASE("KimiProtocol - foreign reasoning is not replayed as Kimi reasoning",
          "[kimi][serializer][thinking][provenance]") {
    ChatRequest req;
    req.model = "kimi-k3";
    req.messages.push_back(Message{
        .role = "assistant",
        .content = "Prior answer.",
        .reasoning_content = "reasoning from another provider",
        .reasoning_protocol = "dashscope",
    });

    const auto payload = KimiProtocol{}.serialize(req);
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(
        "reasoning from another provider"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("reasoning_content":"")"));
}

TEST_CASE("KimiProtocol - Kimi-owned reasoning remains unchanged",
          "[kimi][serializer][thinking][provenance]") {
    ChatRequest req;
    req.model = "kimi-k3";
    req.messages.push_back(Message{
        .role = "assistant",
        .reasoning_content = "Kimi reasoning",
        .reasoning_protocol = "kimi",
    });

    const auto payload = KimiProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("reasoning_content":"Kimi reasoning")"));
}

// ─────────────────────────────────────────────────────────────────────────────
// KimiSerializer — tool definitions
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("KimiSerializer - single tool definition serialized", "[kimi][serializer][tools]") {
    auto req = make_simple_request();
    core::tools::ToolParameter param{
        .name = "command",
        .type = "string",
        .description = "The shell command to execute",
        .required = true
    };
    core::tools::ToolDefinition def{
        .name = "run_terminal_command",
        .description = "Execute a shell command on the local machine",
        .parameters = {param}
    };
    Tool tool;
    tool.type = "function";
    tool.function = def;
    req.tools.push_back(tool);

    auto payload = Serializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("tools")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("run_terminal_command")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("command")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("required":["command"])"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"function")"));
}

TEST_CASE("KimiSerializer - optional parameters excluded from required array", "[kimi][serializer][tools]") {
    auto req = make_simple_request();
    core::tools::ToolDefinition def;
    def.name = "grep_search";
    def.description = "Search for a pattern";
    def.parameters = {
        {.name = "pattern",  .type = "string", .description = "Regex", .required = true},
        {.name = "path", .type = "string", .description = "Root", .required = false}
    };
    Tool tool;
    tool.type = "function";
    tool.function = def;
    req.tools.push_back(tool);

    auto payload = Serializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("required":["pattern"])"));
    // Optional param is in properties but NOT in required
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("path"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("required":["pattern","path"])"));
}

TEST_CASE("KimiSerializer - multiple tools serialized without trailing comma", "[kimi][serializer][tools]") {
    auto req = make_simple_request();
    for (const auto& name : {"read", "write_file"}) {
        core::tools::ToolDefinition def;
        def.name = name;
        def.description = "A file tool";
        def.parameters.push_back({.name = "path", .type = "string", .description = "Path", .required = true});
        Tool tool;
        tool.type = "function";
        tool.function = def;
        req.tools.push_back(tool);
    }

    auto payload = Serializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("read")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("write_file")"));
    // No trailing comma before closing bracket (rudimentary check)
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(",]"));
}

TEST_CASE("KimiProtocol - tool input_schema is normalized for Kimi",
          "[kimi][serializer][tools]") {
    KimiProtocol protocol;
    auto req = make_simple_request("kimi-for-coding");
    core::tools::ToolDefinition def;
    def.name = "complex_tool";
    def.description = "Complex schema";
    def.input_schema = R"({"type":"object","properties":{"mode":{"enum":["a","b"]}},"required":["mode"]})";

    Tool tool;
    tool.type = "function";
    tool.function = def;
    req.tools.push_back(tool);

    const auto payload = protocol.serialize(req);

    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("mode":{"enum":["a","b"],"type":"string"})"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("required":["mode"])"));
}

TEST_CASE("KimiProtocol - tool input_schema normalization matches Kimi CLI fallbacks",
          "[kimi][serializer][tools]") {
    KimiProtocol protocol;
    auto req = make_simple_request("kimi-for-coding");
    core::tools::ToolDefinition def;
    def.name = "schema_fallbacks";
    def.description = "Schema fallbacks";
    def.input_schema =
        R"({"type":"object","properties":{"payload":{},"values":{"items":{}},"config":{"additionalProperties":{}},"choice":{"anyOf":[{"enum":["a"]},{"const":1}]}}})";

    Tool tool;
    tool.type = "function";
    tool.function = def;
    req.tools.push_back(tool);

    const auto payload = protocol.serialize(req);

    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("payload":{"type":"string"})"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("values":{"items":{"type":"string"},"type":"array"})"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("config":{"additionalProperties":{"type":"string"},"type":"object"})"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("choice":{"anyOf":[{"enum":["a"],"type":"string"},{"const":1,"type":"integer"}]})"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(
        R"("choice":{"anyOf":[{"enum":["a"],"type":"string"},{"const":1,"type":"integer"}],"type")"));
}

TEST_CASE("KimiProtocol - root input_schema is treated as a container",
          "[kimi][serializer][tools]") {
    KimiProtocol protocol;
    auto req = make_simple_request("kimi-for-coding");
    core::tools::ToolDefinition def;
    def.name = "untyped_root";
    def.description = "Untyped root";
    def.input_schema = R"({})";

    Tool tool;
    tool.type = "function";
    tool.function = def;
    req.tools.push_back(tool);

    const auto payload = protocol.serialize(req);

    // MFJS: "tools.function.parameters.type is required and must be object".
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("parameters":{"type":"object"})"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("parameters":{"type":"string"})"));
}

TEST_CASE("KimiProtocol - parameter schema roots are normalized as properties",
          "[kimi][serializer][tools]") {
    KimiProtocol protocol;
    auto req = make_simple_request("kimi-for-coding");
    core::tools::ToolDefinition def;
    def.name = "parameter_schema";
    def.description = "Parameter schema";
    def.parameters.push_back({
        .name = "mode",
        .type = "string",
        .description = "Mode",
        .required = true,
        .schema = R"({"enum":["smart","full"]})",
    });

    Tool tool;
    tool.type = "function";
    tool.function = def;
    req.tools.push_back(tool);

    const auto payload = protocol.serialize(req);

    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("mode":{"enum":["smart","full"],"type":"string"})"));
}

TEST_CASE("KimiProtocol - tool input_schema local refs are preserved",
          "[kimi][serializer][tools]") {
    KimiProtocol protocol;
    auto req = make_simple_request("kimi-for-coding");
    core::tools::ToolDefinition def;
    def.name = "choose_mode";
    def.description = "Choose a mode";
    def.input_schema =
        R"({"type":"object","properties":{"mode":{"$ref":"#/definitions/Mode"}},"definitions":{"Mode":{"enum":["fast","safe"]}}})";

    Tool tool;
    tool.type = "function";
    tool.function = def;
    req.tools.push_back(tool);

    const auto payload = protocol.serialize(req);

    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("mode":{"$ref":"#/definitions/Mode"})"));
    // MFJS rejects an untyped definition ("At path '$defs.A': type is not
    // defined"), so the target is typed while the $ref stays as written.
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("definitions":{"Mode":{"enum":["fast","safe"],"type":"string"}})"));
}

TEST_CASE("KimiProtocol - builtin tools use Kimi builtin_function format",
          "[kimi][serializer][tools]") {
    KimiProtocol protocol;
    auto req = make_simple_request("kimi-for-coding");
    core::tools::ToolDefinition def;
    def.name = "$web_search";

    Tool tool;
    tool.type = "function";
    tool.function = def;
    req.tools.push_back(tool);

    const auto payload = protocol.serialize(req);

    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"builtin_function")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("name":"$web_search")"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("parameters")"));
}

// ─────────────────────────────────────────────────────────────────────────────
// KimiSerializer — JSON escaping
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("KimiSerializer - newline in content is JSON-escaped", "[kimi][serializer][escaping]") {
    auto req = make_simple_request("moonshot-v1-8k", "line1\nline2");
    auto payload = Serializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"(\n)"));
    // Raw newline must NOT appear inside a JSON string value
    // (the payload as a whole may have newlines for formatting but content values must not)
}

TEST_CASE("KimiSerializer - tab in content is JSON-escaped", "[kimi][serializer][escaping]") {
    auto req = make_simple_request("moonshot-v1-8k", "col1\tcol2");
    auto payload = Serializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"(\t)"));
}

TEST_CASE("KimiSerializer - double-quote in content is JSON-escaped", "[kimi][serializer][escaping]") {
    auto req = make_simple_request("moonshot-v1-8k", R"(He said "hello")");
    auto payload = Serializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"(\")"));
}

TEST_CASE("KimiSerializer - backslash in content is JSON-escaped", "[kimi][serializer][escaping]") {
    auto req = make_simple_request("moonshot-v1-8k", R"(C:\Users\foo)");
    auto payload = Serializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"(\\)"));
}

TEST_CASE("KimiProtocol - user video content becomes video_url parts",
          "[kimi][serializer][video]") {
    const auto video = make_temp_video_file();

    ChatRequest req;
    req.model = "kimi-for-coding";
    req.stream = true;
    req.messages.push_back(Message{
        .role = "user",
        .content = describe_video_attachment(video.string()),
        .content_parts = {
            ContentPart::make_text("Analyze this screen recording."),
            ContentPart::make_video(video.string(), "video/mp4"),
        },
    });

    KimiProtocol protocol;
    const auto payload = protocol.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"video_url")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("video_url":{"url":"data:video/mp4;base64,)"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"text","text":"Analyze this screen recording.")"));
}

// ─────────────────────────────────────────────────────────────────────────────
// KimiSerializer — all known Kimi model names round-trip
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("KimiSerializer - all known Kimi model names are preserved verbatim", "[kimi][serializer]") {
    const std::vector<std::string> models = {
        // Moonshot v1 series
        "moonshot-v1-8k",
        "moonshot-v1-32k",
        "moonshot-v1-128k",
        // K2.x series
        "kimi-k2.6",
        "kimi-k2-5",
        "kimi-k2-5-thinking",
        // Official Kimi Code model ID
        "kimi-for-coding",
        // Legacy models (if any)
        "moonshot-v1-8k-vision",
        "moonshot-v1-32k-vision",
    };
    for (const auto& model : models) {
        INFO("Testing model: " << model);
        auto payload = Serializer::serialize(make_simple_request(model));
        REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("model":")" + model + "\""));
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// parse_kimi_sse_chunk — text content extraction
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("parse_kimi_sse_chunk - extracts text content from delta", "[kimi][parser]") {
    std::string json = R"({
        "id": "chatcmpl-123",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello"}, "finish_reason": null}]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    REQUIRE(content == "Hello");
    REQUIRE(tools.empty());
}

TEST_CASE("parse_kimi_sse_chunk - handles empty delta with only role", "[kimi][parser]") {
    // First chunk from Kimi typically carries only role, no content
    std::string json = R"({
        "id": "chatcmpl-123",
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_kimi_sse_chunk - finish reason stop produces no content", "[kimi][parser]") {
    std::string json = R"({
        "id": "chatcmpl-123",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_kimi_sse_chunk - finish reason tool_calls produces no content", "[kimi][parser]") {
    std::string json = R"({
        "id": "chatcmpl-abc",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_kimi_sse_chunk - multi-word content returned intact", "[kimi][parser]") {
    std::string json = R"({
        "id": "chatcmpl-123",
        "choices": [{"index": 0, "delta": {"content": " world"}, "finish_reason": null}]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    REQUIRE(content == " world");
    REQUIRE(tools.empty());
}

TEST_CASE("KimiProtocol parse_event - extracts reasoning_content from delta", "[kimi][parser]") {
    // Kimi K2.5 models send reasoning_content for thinking tokens
    KimiProtocol protocol;
    std::string event = R"(data: {"id": "chatcmpl-123", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"reasoning_content": "Let me think"}, "finish_reason": null}]})";
    auto result = protocol.parse_event(event);
    REQUIRE(result.chunks.size() == 1);
    REQUIRE(result.chunks[0].reasoning_content == "Let me think");
    REQUIRE(result.chunks[0].content.empty());
    REQUIRE(result.chunks[0].tools.empty());
}

TEST_CASE("KimiProtocol parse_event - extracts vLLM reasoning field", "[kimi][parser]") {
    KimiProtocol protocol;
    std::string event = R"(data: {"id": "chatcmpl-123", "choices": [{"index": 0, "delta": {"reasoning": "plan"}, "finish_reason": null}]})";
    auto result = protocol.parse_event(event);
    REQUIRE(result.chunks.size() == 1);
    REQUIRE(result.chunks[0].reasoning_content == "plan");
}

TEST_CASE("KimiProtocol parse_event - extracts both content and reasoning_content", "[kimi][parser]") {
    // If both are present, both should be extracted (reasoning for history, content for display)
    KimiProtocol protocol;
    std::string event = R"(data: {"id": "chatcmpl-123", "choices": [{"index": 0, "delta": {"content": "Hello", "reasoning_content": "Thinking..."}, "finish_reason": null}]})";
    auto result = protocol.parse_event(event);
    REQUIRE(result.chunks.size() == 1);
    REQUIRE(result.chunks[0].content == "Hello");
    REQUIRE(result.chunks[0].reasoning_content == "Thinking...");
    REQUIRE(result.chunks[0].reasoning_protocol == "kimi");
}

TEST_CASE("KimiProtocol parse_event - accepts data prefix without a space", "[kimi][parser]") {
    KimiProtocol protocol;
    std::string event = R"(data:{"id":"chatcmpl-123","choices":[{"index":0,"delta":{"content":"NoSpace"},"finish_reason":null}]})";
    auto result = protocol.parse_event(event);
    REQUIRE(result.chunks.size() == 1);
    REQUIRE(result.chunks[0].content == "NoSpace");
}

TEST_CASE("KimiProtocol parse_event - accepts event envelope with CRLF", "[kimi][parser]") {
    KimiProtocol protocol;
    std::string event =
        "event: response.output_text.delta\r\n"
        "data: {\"id\":\"chatcmpl-123\",\"choices\":[{\"index\":0,"
        "\"delta\":{\"content\":\"CRLF\"},\"finish_reason\":null}]}\r\n";
    auto result = protocol.parse_event(event);
    REQUIRE(result.chunks.size() == 1);
    REQUIRE(result.chunks[0].content == "CRLF");
}

TEST_CASE("KimiProtocol parse_event - joins multiline data payloads", "[kimi][parser]") {
    KimiProtocol protocol;
    std::string event =
        "data: {\"id\":\"chatcmpl-123\",\"choices\":[{\"delta\":{\"content\":\"Hello\"}\n"
        "data: ,\"index\":0,\"finish_reason\":null}]}\n";
    auto result = protocol.parse_event(event);
    REQUIRE(result.chunks.size() == 1);
    REQUIRE(result.chunks[0].content == "Hello");
}

TEST_CASE("KimiProtocol parse_event - extracts top-level usage chunk", "[kimi][parser][usage]") {
    KimiProtocol protocol;
    std::string event = R"(data: {"id":"chatcmpl-usage","choices":[],"usage":{"prompt_tokens":42,"completion_tokens":10,"total_tokens":52}})";
    auto result = protocol.parse_event(event);
    REQUIRE(result.prompt_tokens == 42);
    REQUIRE(result.completion_tokens == 10);
    REQUIRE(result.chunks.empty());
}

TEST_CASE("KimiProtocol parse_event - extracts choice-level usage chunk", "[kimi][parser][usage]") {
    // Kimi may return usage inside choices[0].usage instead of top-level usage.
    KimiProtocol protocol;
    std::string event = R"(data: {"id":"chatcmpl-usage","choices":[{"index":0,"delta":{},"finish_reason":"stop","usage":{"prompt_tokens":8,"completion_tokens":11,"total_tokens":19}}]})";
    auto result = protocol.parse_event(event);
    REQUIRE(result.prompt_tokens == 8);
    REQUIRE(result.completion_tokens == 11);
    REQUIRE(result.chunks.empty());
}

TEST_CASE("KimiProtocol parse_event - reports why the reply stopped", "[kimi][parser]") {
    KimiProtocol protocol;
    for (const auto& [reason, expected] :
         std::array<std::pair<std::string_view, std::string_view>, 4>{{
             {"length", "max_tokens"},
             {"tool_calls", "tool_use"},
             {"content_filter", "refusal"},
             {"stop", "stop"},
         }}) {
        CAPTURE(reason);
        const std::string event = R"(data: {"choices":[{"index":0,"delta":{},"finish_reason":")"
            + std::string(reason) + R"("}]})";
        CHECK(protocol.parse_event(event).stop_reason == expected);
        // The usage-only chunk in between must not lose it: the turn is
        // closed by `[DONE]`.
        CHECK(protocol.parse_event(
            R"(data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}})")
                  .stop_reason.empty());
        const auto done = protocol.parse_event("data: [DONE]");
        CHECK(done.done);
        CHECK(done.stop_reason == expected);
        CHECK(protocol.parse_event("data: [DONE]").stop_reason.empty());
    }
    CHECK(protocol.parse_event(
        R"(data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]})")
              .stop_reason.empty());
}

TEST_CASE("KimiProtocol parse_event - extracts the cache read/write breakdown",
          "[kimi][parser][usage]") {
    // Moonshot reports the cache split in `prompt_tokens_details`; the
    // separately billed cache write is spelled `cache_write_tokens`.
    KimiProtocol protocol;
    std::string event = R"(data: {"id":"chatcmpl-usage","choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":900,"cache_write_tokens":80},"completion_tokens_details":{"reasoning_tokens":5}}})";
    auto result = protocol.parse_event(event);
    REQUIRE(result.prompt_tokens == 1000);
    REQUIRE(result.completion_tokens == 20);
    REQUIRE(result.cached_prompt_tokens == 900);
    REQUIRE(result.cache_creation_prompt_tokens == 80);
    REQUIRE(result.reasoning_tokens == 5);
}

TEST_CASE("KimiProtocol::build_url avoids duplicate slash for trailing-slash base URL",
          "[kimi][protocol][url]") {
    KimiProtocol protocol;
    const std::string url = protocol.build_url("https://api.kimi.com/coding/v1/", "kimi-for-coding");
    REQUIRE(url == "https://api.kimi.com/coding/v1/chat/completions");
}

// ─────────────────────────────────────────────────────────────────────────────
// parse_kimi_sse_chunk — tool call extraction
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("parse_kimi_sse_chunk - first tool call chunk with id and name", "[kimi][parser][tools]") {
    std::string json = R"({
        "id": "chatcmpl-abc",
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_xyz789",
                    "type": "function",
                    "function": {"name": "run_terminal_command", "arguments": ""}
                }]
            },
            "finish_reason": null
        }]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    REQUIRE(content.empty());
    REQUIRE(tools.size() == 1);
    REQUIRE(tools[0].id == "call_xyz789");
    REQUIRE(tools[0].type == "function");
    REQUIRE(tools[0].function.name == "run_terminal_command");
    REQUIRE(tools[0].function.arguments.empty());
    REQUIRE(tools[0].index == 0);
}

TEST_CASE("parse_kimi_sse_chunk - argument streaming chunk (no id/name)", "[kimi][parser][tools]") {
    // Subsequent chunks carry only partial arguments for an ongoing tool call
    std::string json = R"({
        "id": "chatcmpl-abc",
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "function": {"arguments": "{\"command\": \"ls -la\"}"}
                }]
            },
            "finish_reason": null
        }]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    REQUIRE(content.empty());
    REQUIRE(tools.size() == 1);
    REQUIRE(tools[0].index == 0);
    REQUIRE(tools[0].function.arguments == R"({"command": "ls -la"})");
    // id and name are absent in streaming argument chunks — they stay empty
    REQUIRE(tools[0].id.empty());
    REQUIRE(tools[0].function.name.empty());
}

TEST_CASE("parse_kimi_sse_chunk - multiple tool calls in single chunk", "[kimi][parser][tools]") {
    std::string json = R"({
        "id": "chatcmpl-multi",
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [
                    {"index": 0, "id": "call_aaa", "type": "function", "function": {"name": "read", "arguments": ""}},
                    {"index": 1, "id": "call_bbb", "type": "function", "function": {"name": "grep_search", "arguments": ""}}
                ]
            },
            "finish_reason": null
        }]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    REQUIRE(content.empty());
    REQUIRE(tools.size() == 2);
    REQUIRE(tools[0].index == 0);
    REQUIRE(tools[0].id == "call_aaa");
    REQUIRE(tools[0].function.name == "read");
    REQUIRE(tools[1].index == 1);
    REQUIRE(tools[1].id == "call_bbb");
    REQUIRE(tools[1].function.name == "grep_search");
}

TEST_CASE("parse_kimi_sse_chunk - tool call index matches correctly", "[kimi][parser][tools]") {
    std::string json = R"({
        "id": "chatcmpl-idx",
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{"index": 2, "id": "call_ccc", "type": "function",
                                "function": {"name": "write_file", "arguments": "{}"}}]
            },
            "finish_reason": null
        }]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    REQUIRE(tools.size() == 1);
    REQUIRE(tools[0].index == 2);
}

// ─────────────────────────────────────────────────────────────────────────────
// parse_kimi_sse_chunk — error handling / edge cases
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("parse_kimi_sse_chunk - empty string returns empty results", "[kimi][parser][errors]") {
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk("");
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_kimi_sse_chunk - malformed JSON returns empty results", "[kimi][parser][errors]") {
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk("{not valid json!!!}");
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_kimi_sse_chunk - truncated JSON returns empty results", "[kimi][parser][errors]") {
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(R"({"id": "chatcmpl-123", "choices": [)");
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_kimi_sse_chunk - empty choices array returns empty results", "[kimi][parser][errors]") {
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(R"({"id": "x", "choices": []})");
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_kimi_sse_chunk - missing choices key returns empty results", "[kimi][parser][errors]") {
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(R"({"id": "x", "object": "chat.completion.chunk"})");
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_kimi_sse_chunk - choice without delta returns empty results", "[kimi][parser][errors]") {
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(R"({"id": "x", "choices": [{"index": 0, "finish_reason": "stop"}]})");
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_kimi_sse_chunk - null content value returns empty string", "[kimi][parser][errors]") {
    // Kimi may send content: null in some chunk types
    std::string json = R"({
        "id": "chatcmpl-123",
        "choices": [{"index": 0, "delta": {"content": null}, "finish_reason": null}]
    })";
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(json);
    // null is not a string — parser should handle gracefully and return empty
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("parse_kimi_sse_chunk - pure whitespace JSON returns empty results", "[kimi][parser][errors]") {
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk("   ");
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("KimiProtocol on_response - extracts request/token rate-limit headers", "[kimi][rate_limit]") {
    KimiProtocol protocol;
    cpr::Header headers;
    headers["x-ratelimit-limit-requests"] = "200";
    headers["x-ratelimit-remaining-requests"] = "123";
    headers["x-ratelimit-limit-tokens"] = "500000";
    headers["x-ratelimit-remaining-tokens"] = "420000";

    protocol.on_response(HttpResponse{200, "{}", headers});
    const auto info = protocol.last_rate_limit();
    REQUIRE(info.requests_limit == 200);
    REQUIRE(info.requests_remaining == 123);
    REQUIRE(info.tokens_limit == 500000);
    REQUIRE(info.tokens_remaining == 420000);
}

TEST_CASE("KimiProtocol on_response - extracts unified utilization and retry-after", "[kimi][rate_limit]") {
    KimiProtocol protocol;
    cpr::Header headers;
    headers["x-ratelimit-unified-5h-utilization"] = "0.82";
    headers["x-ratelimit-unified-7d-utilization"] = "0.34";
    headers["retry-after"] = "12";

    protocol.on_response(HttpResponse{429, "{}", headers});
    const auto info = protocol.last_rate_limit();
    auto find_window = [&](std::string_view label) -> float {
        for (const auto& w : info.usage_windows) {
            if (w.label == label) return w.utilization;
        }
        return 0.0f;
    };
    REQUIRE(find_window("5h") == Catch::Approx(0.82f).epsilon(0.001f));
    REQUIRE(find_window("7d") == Catch::Approx(0.34f).epsilon(0.001f));
    REQUIRE(info.retry_after == 12);
    REQUIRE(info.is_rate_limited);
}

TEST_CASE("KimiProtocol on_response - keeps zero-utilization unified windows", "[kimi][rate_limit]") {
    KimiProtocol protocol;
    cpr::Header headers;
    headers["x-ratelimit-unified-5h-utilization"] = "0";
    headers["x-ratelimit-unified-7d-utilization"] = "0.00";

    protocol.on_response(HttpResponse{200, "{}", headers});
    const auto info = protocol.last_rate_limit();

    auto find_window = [&](std::string_view label) -> std::optional<float> {
        for (const auto& w : info.usage_windows) {
            if (w.label == label) return w.utilization;
        }
        return std::nullopt;
    };

    const auto five_hour = find_window("5h");
    const auto seven_day = find_window("7d");
    REQUIRE(five_hour.has_value());
    REQUIRE(seven_day.has_value());
    REQUIRE(*five_hour == Catch::Approx(0.0f));
    REQUIRE(*seven_day == Catch::Approx(0.0f));
}

TEST_CASE("KimiProtocol on_response - parses case-insensitive headers and defaults missing remaining", "[kimi][rate_limit]") {
    KimiProtocol protocol;
    cpr::Header headers;
    headers["X-MSH-RATELIMIT-LIMIT-REQUESTS"] = "80";
    headers["X-MSH-RATELIMIT-LIMIT-TOKENS"] = "120000";
    // Remaining headers intentionally omitted by the server in this test case.

    protocol.on_response(HttpResponse{200, "{}", headers});
    const auto info = protocol.last_rate_limit();
    REQUIRE(info.requests_limit == 80);
    REQUIRE(info.requests_remaining == 80);
    REQUIRE(info.tokens_limit == 120000);
    REQUIRE(info.tokens_remaining == 120000);
}

TEST_CASE("KimiProtocol enrich_rate_limit - folds the /usages reading into header state",
          "[kimi][rate_limit][enrich]") {
    int reads = 0;
    std::string seen_base;
    auto usage = make_kimi_usage_source([&](std::string_view base, const cpr::Header&) {
        ++reads;
        seen_base = std::string(base);
        return parse_kimi_usages(
            R"({"usages":{"limit_5h":{"used_ratio":0.4,"reset_time":"2026-12-10T09:47:17Z"}}})");
    });
    KimiProtocol protocol(PromptCacheTtl::Standard, usage);
    cpr::Header headers;
    headers["x-ratelimit-unified-5h-utilization"] = "0.25";
    protocol.on_response(HttpResponse{200, "{}", headers});
    REQUIRE(protocol.last_rate_limit().usage_windows.size() == 1);

    protocol.enrich_rate_limit("https://api.kimi.ai/coding/v1",
                               cpr::Header{{"Authorization", "Bearer test-token"}},
                               HttpResponse{200, "{}", {}});
    const auto info = protocol.last_rate_limit();
    CHECK(reads == 1);
    CHECK(seen_base == "https://api.kimi.ai/coding/v1");
    REQUIRE(info.usage_windows.size() == 1);
    CHECK(info.usage_windows[0].label == "5h");
    CHECK(info.usage_windows[0].utilization == Catch::Approx(0.4f));

    // The public API has no /usages endpoint; nothing is read there.
    KimiProtocol public_api(PromptCacheTtl::Standard, usage);
    public_api.enrich_rate_limit("https://api.moonshot.ai/v1",
                                 cpr::Header{{"Authorization", "Bearer test-token"}},
                                 HttpResponse{200, "{}", {}});
    CHECK(reads == 1);
    CHECK(public_api.last_rate_limit().usage_windows.empty());
}

TEST_CASE("KimiProtocol reads /usages before any request, on Kimi Code only",
          "[kimi][rate_limit][refresh]") {
    int reads = 0;
    auto usage = make_kimi_usage_source([&](std::string_view, const cpr::Header&) {
        ++reads;
        return parse_kimi_usages(
            R"({"usages":{"limit_5h":{"used_ratio":0.4,"reset_time":"2026-12-10T09:47:17Z"}}})");
    });
    KimiProtocol protocol(PromptCacheTtl::Standard, usage,
                          std::make_shared<KimiCacheLifetimes>(
                              [](std::string_view, const cpr::Header&) { return std::nullopt; }));
    const cpr::Header headers{{"Authorization", "Bearer test-token"}};

    CHECK(protocol.refresh_rate_limit("https://api.kimi.ai/coding/v1", headers, {})
          == QuotaReading::Read);
    REQUIRE(protocol.last_rate_limit().usage_windows.size() == 1);
    CHECK(protocol.last_rate_limit().usage_windows[0].utilization == Catch::Approx(0.4f));

    KimiProtocol public_api(PromptCacheTtl::Standard, usage);
    CHECK(public_api.refresh_rate_limit("https://api.moonshot.ai/v1", headers, {})
          == QuotaReading::Unavailable);
    CHECK(reads == 1);
}

// ─────────────────────────────────────────────────────────────────────────────
// HttpLLMProvider with OpenAIProtocol (Kimi uses OpenAI-compatible API)
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("KimiProvider - constructs with default model", "[kimi][provider]") {
    auto creds = core::auth::ApiKeyCredentialSource::as_bearer("kimi-test-key-abc");
    REQUIRE_NOTHROW(HttpLLMProvider(
        "https://api.moonshot.cn/v1",
        creds,
        "moonshot-v1-8k",
        std::make_unique<KimiProtocol>()));
}

TEST_CASE("KimiProvider - constructs with explicit model", "[kimi][provider]") {
    auto creds = core::auth::ApiKeyCredentialSource::as_bearer("kimi-test-key-abc");
    REQUIRE_NOTHROW(HttpLLMProvider(
        "https://api.moonshot.cn/v1",
        creds,
        "moonshot-v1-32k",
        std::make_unique<KimiProtocol>()));
}

TEST_CASE("KimiProvider - constructs with k2-5 model", "[kimi][provider]") {
    auto creds = core::auth::ApiKeyCredentialSource::as_bearer("kimi-test-key-abc");
    REQUIRE_NOTHROW(HttpLLMProvider(
        "https://api.moonshot.cn/v1",
        creds,
        "kimi-k2-5",
        std::make_unique<KimiProtocol>()));
}

TEST_CASE("KimiProvider - constructs with empty API key", "[kimi][provider]") {
    // Empty key is allowed at construction; the error surfaces when a request is sent.
    auto creds = core::auth::ApiKeyCredentialSource::as_bearer("");
    REQUIRE_NOTHROW(HttpLLMProvider(
        "https://api.moonshot.cn/v1",
        creds,
        "moonshot-v1-8k",
        std::make_unique<KimiProtocol>()));
}

TEST_CASE("KimiProvider - satisfies LLMProvider interface", "[kimi][provider]") {
    auto creds = core::auth::ApiKeyCredentialSource::as_bearer("kimi-test-key-abc");
    HttpLLMProvider provider(
        "https://api.moonshot.cn/v1",
        creds,
        "moonshot-v1-8k",
        std::make_unique<KimiProtocol>());
    // Verify static polymorphism: HttpLLMProvider IS-A LLMProvider
    LLMProvider& base = provider;
    (void)base;
    SUCCEED("HttpLLMProvider is substitutable for LLMProvider");
}

TEST_CASE("KimiProvider - can be stored as shared_ptr<LLMProvider>", "[kimi][provider]") {
    auto creds = core::auth::ApiKeyCredentialSource::as_bearer("kimi-test-key-abc");
    std::shared_ptr<LLMProvider> prov =
        std::make_shared<HttpLLMProvider>(
            "https://api.moonshot.cn/v1",
            creds,
            "moonshot-v1-8k",
            std::make_unique<KimiProtocol>());
    REQUIRE(prov != nullptr);
}

TEST_CASE("KimiProvider - reports correct capabilities", "[kimi][provider]") {
    auto creds = core::auth::ApiKeyCredentialSource::as_bearer("kimi-test-key-abc");
    HttpLLMProvider provider(
        "https://api.moonshot.cn/v1",
        creds,
        "moonshot-v1-8k",
        std::make_unique<KimiProtocol>());
    auto caps = provider.capabilities();
    REQUIRE(caps.supports_tool_calls == true);
    REQUIRE(caps.is_local == false);
}

TEST_CASE("KimiProtocol - thinking models use a long idle timeout", "[kimi][timeout]") {
    KimiProtocol protocol;
    CHECK(protocol.stream_timeouts().response_start == std::chrono::seconds(180));
    CHECK(protocol.stream_timeouts().inactivity == std::chrono::seconds(600));
}

TEST_CASE("KimiProtocol - quota exhausted 429 is not retryable", "[kimi][retry]") {
    KimiProtocol protocol;
    cpr::Header headers;
    const HttpResponse limited{
        .status_code = 429,
        .body = R"({"error":{"message":"Rate limit reached","type":"rate_limit_error"}})",
        .headers = headers,
    };
    CHECK(protocol.is_retryable(limited));

    const HttpResponse quota{
        .status_code = 429,
        .body = R"({"error":{"message":"You exceeded your current token quota, please check your account balance","type":"exceeded_current_quota_error"}})",
        .headers = headers,
    };
    CHECK_FALSE(protocol.is_retryable(quota));
    REQUIRE_THAT(protocol.format_error_message(quota),
                 Catch::Matchers::ContainsSubstring("quota exhausted"));
}

TEST_CASE("KimiProtocol - retryable statuses match kimi-code", "[kimi][retry]") {
    const KimiProtocol protocol;
    cpr::Header headers;

    // kimi-code's isRetryableGenerateError: 408 (request timeout), 409
    // (lock/conflict timeout), 429 (rate limit), 5xx and 529 (overloaded).
    for (const int status : {408, 409, 429, 500, 502, 503, 504, 529}) {
        CAPTURE(status);
        const HttpResponse response{
            .status_code = status, .body = "{}", .headers = headers};
        CHECK(protocol.is_retryable(response));
    }

    // Deterministic client errors fail fast instead of burning the retry budget.
    for (const int status : {400, 401, 403, 404, 422}) {
        CAPTURE(status);
        const HttpResponse response{
            .status_code = status, .body = "{}", .headers = headers};
        CHECK_FALSE(protocol.is_retryable(response));
    }
}

TEST_CASE("KimiProtocol - completion budget fills the room the prompt leaves",
          "[kimi][budget]") {
    KimiProtocol protocol;
    // The estimator charges 4096 tokens of framing, 8 per message and
    // (ascii+2)/3 per run of text, so a bare "Hello" prompt costs this much.
    constexpr int kHelloPrompt = 4'096 + 8 + 2;

    SECTION("a registry-sized cap is clamped to the window minus the prompt") {
        auto req = make_simple_request("kimi-for-coding");
        req.max_tokens = 262'144;
        protocol.prepare_request(req);
        REQUIRE(req.max_tokens.has_value());
        CHECK(*req.max_tokens == 262'144 - kHelloPrompt);
    }

    SECTION("an unset budget fills the room, as kimi-code does when unset") {
        auto req = make_simple_request("kimi-for-coding");
        protocol.prepare_request(req);
        REQUIRE(req.max_tokens.has_value());
        CHECK(*req.max_tokens == 262'144 - kHelloPrompt);
    }

    SECTION("an explicit ceiling below the room is preserved") {
        auto req = make_simple_request("kimi-for-coding");
        req.max_tokens = 1'000;
        protocol.prepare_request(req);
        CHECK(*req.max_tokens == 1'000);
    }

    SECTION("a longer prompt leaves less room") {
        auto req = make_simple_request("kimi-for-coding", std::string(3'000, 'x'));
        req.max_tokens = 262'144;
        protocol.prepare_request(req);
        CHECK(*req.max_tokens == 262'144 - (4'096 + 8 + 1'000));
    }

    SECTION("the live catalog window outranks the trait table") {
        auto req = make_simple_request("kimi-for-coding");
        req.catalog_context_window = 131'072;
        req.max_tokens = 262'144;
        protocol.prepare_request(req);
        CHECK(*req.max_tokens == 131'072 - kHelloPrompt);
    }

    SECTION("a prompt that fills the window still leaves a legal minimum") {
        auto req = make_simple_request("kimi-for-coding", std::string(30'000, 'x'));
        req.catalog_context_window = 4'096;
        req.max_tokens = 262'144;
        protocol.prepare_request(req);
        CHECK(*req.max_tokens == 1);
    }

    SECTION("a model with no known window keeps whatever it was given") {
        auto req = make_simple_request("ghost-model");
        req.max_tokens = 1'234;
        protocol.prepare_request(req);
        CHECK(*req.max_tokens == 1'234);
    }
}

TEST_CASE("KimiProtocol - names a wire it cannot speak instead of misrouting",
          "[kimi][wire]") {
    KimiProtocol protocol;

    // The managed catalog can serve a model on the Messages or Responses wire.
    for (const char* declared : {"anthropic", "openai_responses"}) {
        CAPTURE(declared);
        auto req = make_simple_request("kimi-for-coding");
        req.catalog_wire_protocol = std::string(declared);
        CHECK_THROWS_AS(protocol.prepare_request(req), std::invalid_argument);
    }

    // An empty declaration means "the provider default", not a foreign wire.
    auto req = make_simple_request("kimi-for-coding");
    req.catalog_wire_protocol = std::string{};
    CHECK_NOTHROW(protocol.prepare_request(req));
}

TEST_CASE("Kimi traits - K3 series ids are matched exactly, never by prefix",
          "[kimi][traits]") {
    for (const auto model : {"kimi-k3", "kimi-k3.1-pro", "kimi-k3.1-pro-highspeed"}) {
        CAPTURE(model);
        CHECK(is_kimi_k3_model(model));
        // Public K3 configures reasoning with top-level reasoning_effort.
        CHECK(is_kimi_public_k3_model(model));
        CHECK(kimi_model_context_window(model) == 1'048'576);
    }
    // A prefix rule would sweep this unrelated id into the K3 effort ladder.
    CHECK_FALSE(is_kimi_k3_model("kimi-k3-turbo"));
    CHECK_FALSE(is_kimi_public_k3_model("kimi-k3-turbo"));

    for (const auto model : {"k3", "k3-256k", "k3.1-pro", "k3.1-pro-highspeed",
                             "k3.2-flash", "kimi-for-coding", "kimi-for-coding-highspeed"}) {
        CAPTURE(model);
        CHECK(is_kimi_code_model(model));
    }
    // The managed K3.1 ids are K3-series reasoning models, but they speak the
    // managed `thinking` dialect, not the public `reasoning_effort` one.
    for (const auto model : {"k3.1-pro", "k3.1-pro-highspeed", "k3.2-flash"}) {
        CAPTURE(model);
        CHECK(is_kimi_k3_model(model));
        CHECK_FALSE(is_kimi_public_k3_model(model));
        CHECK(kimi_model_context_window(model) == 1'048'576);
    }
    // The whole K2 series is a 262,144-token window.
    for (const auto model : {"kimi-k2.7-code", "kimi-k2.7-code-highspeed",
                             "kimi-k2.6", "kimi-for-coding"}) {
        CAPTURE(model);
        CHECK(kimi_model_context_window(model) == 262'144);
    }
}

TEST_CASE("Kimi region resolver defaults to the international deployment",
          "[kimi][region]") {
    const ScopedKimiProcessEnv env;
    const ScopedEnvClear lang("LANG");
    const ScopedEnvClear lc("LC_ALL");
    const auto resolved = core::llm::resolve_kimi_region(
        {}, core::llm::KimiRegionResolveMode::Session);
    CHECK(resolved.region == core::llm::KimiRegion::Global);
    CHECK(resolved.oauth_host == "https://auth.kimi.ai");
    CHECK(resolved.coding_base_url == "https://api.kimi.ai/coding/v1");
}

TEST_CASE("Kimi region resolver honors KIMI_CODE_REGION", "[kimi][region]") {
    const ScopedKimiProcessEnv env;
    {
        const ScopedEnvVar region("KIMI_CODE_REGION", "global");
        const auto resolved = core::llm::resolve_kimi_region(
            {}, core::llm::KimiRegionResolveMode::Session);
        CHECK(resolved.region == core::llm::KimiRegion::Global);
        CHECK(resolved.oauth_host == "https://auth.kimi.ai");
        CHECK(resolved.coding_base_url == "https://api.kimi.ai/coding/v1");
    }
    {
        const ScopedEnvVar region("KIMI_CODE_REGION", "mainland-cn");
        const auto resolved = core::llm::resolve_kimi_region(
            {}, core::llm::KimiRegionResolveMode::Session);
        CHECK(resolved.region == core::llm::KimiRegion::MainlandCn);
        CHECK(resolved.coding_base_url == "https://api.kimi.com/coding/v1");
    }
}

TEST_CASE("KimiOAuthFlow - device id uses UUID format", "[kimi][oauth]") {
    const std::string id = core::auth::KimiOAuthFlow::generateDeviceId();
    REQUIRE(id.size() == 36);
    REQUIRE(id[8] == '-');
    REQUIRE(id[13] == '-');
    REQUIRE(id[14] == '4');
    REQUIRE(id[18] == '-');
    REQUIRE(id[23] == '-');
    REQUIRE((id[19] == '8' || id[19] == '9' || id[19] == 'a' || id[19] == 'b'));
}

TEST_CASE("KimiOAuthFlow - common headers match managed Kimi Code platform",
          "[kimi][oauth][headers]") {
    const fs::path sandbox = make_temp_dir("filo_kimi_headers");
    const ScopedEnvVar xdg("XDG_CONFIG_HOME", sandbox.string());

    core::auth::KimiSessionStore session;
    const auto headers = core::auth::KimiOAuthFlow::getCommonHeaders(session.device_id());

    REQUIRE(headers.at("X-Msh-Platform") == "kimi_code_cli");
    REQUIRE(headers.at("X-Msh-Version") == "2.11.0");
    REQUIRE_FALSE(headers.at("X-Msh-Device-Name").empty());
    REQUIRE_FALSE(headers.at("X-Msh-Device-Model").empty());
    REQUIRE_FALSE(headers.at("X-Msh-Os-Version").empty());
    REQUIRE(headers.contains("X-Msh-Device-Id"));
    REQUIRE(headers.at("X-Msh-Device-Id").size() == 36);
    REQUIRE(fs::exists(sandbox / "filo" / "kimi_device_id"));

    fs::remove_all(sandbox);
}

TEST_CASE("KimiOAuthFlow - common headers preserve legacy 32-hex device id",
          "[kimi][oauth][headers]") {
    const fs::path sandbox = make_temp_dir("filo_kimi_legacy_headers");
    const ScopedEnvVar xdg("XDG_CONFIG_HOME", sandbox.string());
    const fs::path config_dir = sandbox / "filo";
    fs::create_directories(config_dir);

    const std::string legacy_id = "0123456789abcdef0123456789abcdef";
    {
        std::ofstream file(config_dir / "kimi_device_id");
        file << legacy_id;
    }

    core::auth::KimiSessionStore session;
    const auto headers = core::auth::KimiOAuthFlow::getCommonHeaders(session.device_id());

    REQUIRE(headers.at("X-Msh-Device-Id") == legacy_id);

    fs::remove_all(sandbox);
}

TEST_CASE("KimiProtocol - headers identify Kimi CLI and preserve OAuth device id",
          "[kimi][oauth][headers]") {
    KimiProtocol protocol;
    core::auth::AuthInfo auth;
    auth.headers["Authorization"] = "Bearer token";
    auth.properties["device_id"] = "device-from-jwt";

    const auto headers = protocol.build_headers(auth);

    REQUIRE(headers.at("User-Agent") == "kimi-code-cli/2.11.0");
    REQUIRE(headers.at("X-Msh-Platform") == "kimi_code_cli");
    REQUIRE(headers.at("X-Msh-Device-Id") == "device-from-jwt");
    REQUIRE(headers.at("Authorization") == "Bearer token");
}

TEST_CASE("Kimi session persistence retains default paths and legacy identity", "[kimi][oauth][KimiSessionStore]") {
    const ScopedKimiProcessEnv env;
    core::auth::KimiSessionStore session;
    CHECK(session.persisted_oauth_host().empty());
    CHECK_FALSE(fs::exists(env.dir / "filo"));
    const auto id = session.device_id();
    CHECK(id.size() == 36);
    CHECK(session.device_id() == id);
    CHECK(core::auth::KimiSessionStore().device_id() == id);
    CHECK(fs::exists(env.dir / "filo/kimi_device_id"));
    CHECK((fs::status(env.dir / "filo/kimi_device_id").permissions()
        & (fs::perms::group_all | fs::perms::others_all)) == fs::perms::none);
    SECTION("HOME supplies the default when XDG is absent") {
        const ScopedEnvClear xdg("XDG_CONFIG_HOME");
        const ScopedEnvVar home("HOME", env.dir.string());
        core::auth::KimiSessionStore home_session;
        CHECK(home_session.device_id().size() == 36);
        CHECK(fs::exists(env.dir / ".config/filo/kimi_device_id"));
        CHECK_FALSE(fs::exists(env.dir / ".config/filo/oauth_kimi.json"));
    }
    SECTION("legacy device identity is retained verbatim") {
        const auto path = env.dir / "filo/kimi_device_id";
        std::ofstream(path) << "0123456789abcdef0123456789abcdef";
        CHECK(session.device_id() == "0123456789abcdef0123456789abcdef");
    }
    SECTION("invalid identity is replaced once and survives reopen") {
        std::ofstream(env.dir / "filo/kimi_device_id") << "invalid";
        const auto replacement = session.device_id();
        CHECK(replacement != id);
        CHECK(replacement.size() == 36);
        CHECK(core::auth::KimiSessionStore().device_id() == replacement);
    }
}

TEST_CASE("Kimi OAuth headers cannot acquire a device identity from another session", "[kimi][oauth][headers]") {
    const ScopedKimiProcessEnv env;
    core::auth::AuthInfo auth;
    auth.headers["Authorization"] = "Bearer legacy-token";
    auth.properties["oauth"] = "1";
    const KimiProtocol protocol;
    const auto headers = protocol.build_headers(auth);
    CHECK(headers.at("Authorization") == "Bearer legacy-token");
    CHECK_FALSE(headers.contains("X-Msh-Device-Id"));
    CHECK_FALSE(fs::exists(env.dir / "filo"));
}

TEST_CASE("Kimi session store composes token persistence without mutating credential probes", "[kimi][oauth][KimiSessionStore]") {
    const ScopedKimiProcessEnv env;
    const auto directory = env.dir / "selected";
    auto store = std::make_shared<core::auth::KimiSessionStore>(directory.string());
    CHECK_FALSE(store->load("kimi"));
    CHECK_FALSE(fs::exists(directory));
    class LoginFlow final : public core::auth::IOAuthFlow {
    public:
        core::auth::OAuthToken login() override {
            core::auth::OAuthToken token;
            token.access_token = "fake-kimi-access";
            token.refresh_token = "fake-kimi-refresh";
            token.expires_at = 4102444800LL;
            token.device_id = "token-device";
            token.issuer = "https://auth.kimi.com";
            return token;
        }
        core::auth::OAuthToken refresh(std::string_view) override {
            throw std::runtime_error("unexpected refresh");
        }
    };
    core::auth::OAuthTokenManager manager("kimi", std::make_shared<LoginFlow>(), store);
    manager.login();
    REQUIRE(core::auth::FileTokenStore(directory.string()).load("kimi"));
    CHECK(core::auth::FileTokenStore(directory.string()).load("kimi")->access_token == "fake-kimi-access");
    CHECK(store->persisted_oauth_host() == "https://auth.kimi.com");
    CHECK(store->load_identity().device_id == "token-device");
    CHECK(store->load_identity().oauth_host == "https://auth.kimi.com");
    CHECK_FALSE(fs::exists(directory / "kimi_device_id"));
    CHECK(manager.has_stored_token());
    CHECK_FALSE(fs::exists(directory / "kimi_device_id"));
    CHECK_FALSE(fs::exists(env.dir / "filo"));
    SECTION("legacy tokens read companion metadata without rewriting the token") {
        std::ofstream(directory / "kimi_device_id") << "0123456789abcdef0123456789abcdef";
        std::ofstream(directory / "kimi_oauth_host") << "  https://auth.kimi.ai/// \n";
        auto token = *store->load("kimi");
        token.device_id.clear();
        token.issuer.clear();
        core::auth::FileTokenStore(directory.string()).save("kimi", token);
        CHECK(store->load("kimi")->device_id == "0123456789abcdef0123456789abcdef");
        CHECK(store->load("kimi")->issuer == "https://auth.kimi.ai");
        CHECK(core::auth::FileTokenStore(directory.string()).load("kimi")->device_id.empty());
    }
    SECTION("the persisted host retains its existing precedence over token metadata") {
        std::ofstream(directory / "kimi_oauth_host") << "https://auth.kimi.ai";
        CHECK(store->load_identity().oauth_host == "https://auth.kimi.ai");
        CHECK(store->load_identity().device_id == "token-device");
        CHECK(store->load("kimi")->issuer == "https://auth.kimi.com");
    }
    SECTION("tokens retain their session host when an older transfer omits the companion") {
        fs::remove(directory / "kimi_oauth_host");
        CHECK(store->load_identity().oauth_host == "https://auth.kimi.com");
        CHECK_FALSE(fs::exists(directory / "kimi_oauth_host"));
    }
    SECTION("saving refreshed tokens leaves an unchanged host companion untouched") {
        const auto host_path = directory / "managed-host";
        const std::string contents = "  https://auth.kimi.com/// \n";
        std::ofstream(host_path) << contents;
        fs::remove(directory / "kimi_oauth_host");
        fs::create_symlink(host_path, directory / "kimi_oauth_host");
        auto refreshed = *store->load("kimi");
        refreshed.access_token = "refreshed-access";
        CHECK_NOTHROW(manager.save_token(refreshed));
        CHECK(core::auth::FileTokenStore(directory.string()).load("kimi")->access_token == "refreshed-access");
        CHECK(core::utils::read_file(host_path) == contents);
    }
    SECTION("missing companion metadata stays read-only during availability checks") {
        auto token = *store->load("kimi");
        token.device_id.clear();
        core::auth::FileTokenStore(directory.string()).save("kimi", token);
        CHECK(manager.has_stored_token());
        CHECK_FALSE(fs::exists(directory / "kimi_device_id"));
        CHECK_FALSE(fs::exists(directory / "kimi_device_id.lock"));
        auto lock = core::utils::InterprocessFileLock::acquire(directory / "kimi_device_id.lock");
        REQUIRE(lock);
        auto probe = std::async(std::launch::async, [&] { return manager.has_stored_token(); });
        CHECK(probe.wait_for(std::chrono::milliseconds(100)) == std::future_status::ready);
        lock.reset();
        CHECK(probe.get());
    }
    SECTION("logout removes tokens but retains pre-login identity and last host") {
        const auto id = store->device_id();
        manager.logout();
        CHECK_FALSE(core::auth::FileTokenStore(directory.string()).load("kimi"));
        CHECK(core::auth::KimiSessionStore(directory.string()).device_id() == id);
        CHECK(store->persisted_oauth_host() == "https://auth.kimi.com");
    }
}

TEST_CASE("ProviderFactory - kimi oauth disables synthetic cost estimation", "[kimi][factory][oauth]") {
    const ScopedKimiProcessEnv env;
    core::config::ProviderConfig cfg;
    cfg.model = "kimi-for-coding";
    cfg.auth_type = "oauth_kimi";

    auto provider = core::llm::ProviderFactory::create_provider("kimi", cfg);
    REQUIRE(provider != nullptr);
    REQUIRE_FALSE(provider->should_estimate_cost());
}

TEST_CASE("ProviderFactory - kimi api-key mode keeps cost estimation enabled", "[kimi][factory][oauth]") {
    core::config::ProviderConfig cfg;
    cfg.model = "kimi-for-coding";
    cfg.auth_type = "api_key";
    cfg.api_key = "test-key";

    auto provider = core::llm::ProviderFactory::create_provider("kimi", cfg);
    REQUIRE(provider != nullptr);
    REQUIRE(provider->should_estimate_cost());
}

TEST_CASE("ProviderFactory - Kimi OAuth K3 uses subscription endpoint", "[kimi][factory][oauth][k3]") {
    const ScopedKimiProcessEnv env;
    core::config::ProviderConfig cfg;
    cfg.model = "k3";
    cfg.auth_type = "oauth_kimi";

    const auto provider = core::llm::ProviderFactory::create_provider("kimi", cfg);
    REQUIRE(provider != nullptr);
    const auto metadata = provider->metadata();
    REQUIRE(metadata.has_value());
    CHECK(metadata->base_url == "https://api.kimi.ai/coding/v1");
    CHECK(metadata->default_model == "k3");
    CHECK(metadata->service_id == "kimi:code");
    CHECK(provider->max_context_size() == 1'048'576);
}

TEST_CASE("ProviderFactory - K3 256K uses subscription endpoint",
          "[kimi][factory][k3]") {
    const ScopedKimiProcessEnv env;
    core::config::ProviderConfig cfg;
    cfg.model = "k3-256k";
    cfg.auth_type = "api_key";
    cfg.api_key = "test-key";

    const auto provider =
        core::llm::ProviderFactory::create_provider("kimi", cfg);
    REQUIRE(provider != nullptr);
    const auto metadata = provider->metadata();
    REQUIRE(metadata.has_value());
    CHECK(metadata->base_url == "https://api.kimi.ai/coding/v1");
    CHECK(metadata->default_model == "k3-256k");
    CHECK(metadata->service_id == "kimi:code");
    CHECK(provider->max_context_size() == 262'144);
}

TEST_CASE("ProviderFactory - Kimi OAuth mainland region uses api.kimi.com",
          "[kimi][factory][oauth][region]") {
    const ScopedKimiProcessEnv env;
    const ScopedEnvVar region("KIMI_CODE_REGION", "mainland-cn");
    core::config::ProviderConfig cfg;
    cfg.model = "k3";
    cfg.auth_type = "oauth_kimi";

    const auto provider = core::llm::ProviderFactory::create_provider("kimi", cfg);
    REQUIRE(provider != nullptr);
    const auto metadata = provider->metadata();
    REQUIRE(metadata.has_value());
    CHECK(metadata->base_url == "https://api.kimi.com/coding/v1");
    CHECK(metadata->service_id == "kimi:code");
}

TEST_CASE("ProviderFactory - Kimi OAuth global region uses api.kimi.ai",
          "[kimi][factory][oauth][region]") {
    const ScopedKimiProcessEnv env;
    const ScopedEnvVar region("KIMI_CODE_REGION", "global");
    core::config::ProviderConfig cfg;
    cfg.model = "k3";
    cfg.auth_type = "oauth_kimi";

    const auto provider = core::llm::ProviderFactory::create_provider("kimi", cfg);
    REQUIRE(provider != nullptr);
    const auto metadata = provider->metadata();
    REQUIRE(metadata.has_value());
    CHECK(metadata->base_url == "https://api.kimi.ai/coding/v1");
    CHECK(metadata->service_id == "kimi:code");
}

TEST_CASE("ProviderFactory - Kimi Code preset follows global region",
          "[kimi][factory][oauth][region]") {
    const ScopedKimiProcessEnv env;
    const ScopedEnvVar region("KIMI_CODE_REGION", "global");
    core::config::ProviderConfig cfg;
    cfg.model = "k3";
    cfg.auth_type = "oauth_kimi";
    cfg.base_url = "https://api.kimi.com/coding/v1";

    const auto provider =
        core::llm::ProviderFactory::create_provider("kimi-code", cfg);
    REQUIRE(provider != nullptr);
    const auto metadata = provider->metadata();
    REQUIRE(metadata.has_value());
    CHECK(metadata->base_url == "https://api.kimi.ai/coding/v1");
}

TEST_CASE("ProviderFactory - persisted oauth host selects global coding endpoint",
          "[kimi][factory][oauth][region]") {
    const ScopedKimiProcessEnv env;
    const fs::path directory = fs::path(std::getenv("XDG_CONFIG_HOME")) / "filo";
    fs::create_directories(directory);
    std::ofstream(directory / "kimi_oauth_host") << "https://auth.kimi.ai";
    core::config::ProviderConfig cfg;
    cfg.model = "k3";
    cfg.auth_type = "oauth_kimi";

    const auto provider = core::llm::ProviderFactory::create_provider("kimi", cfg);
    REQUIRE(provider != nullptr);
    const auto metadata = provider->metadata();
    REQUIRE(metadata.has_value());
    CHECK(metadata->base_url == "https://api.kimi.ai/coding/v1");
}

TEST_CASE("ProviderFactory - public Kimi K3 uses current Moonshot API endpoint", "[kimi][factory][k3]") {
    core::config::ProviderConfig cfg;
    cfg.model = "kimi-k3";
    cfg.api_key = "test-key";

    const auto provider = core::llm::ProviderFactory::create_provider("kimi", cfg);
    REQUIRE(provider != nullptr);
    const auto metadata = provider->metadata();
    REQUIRE(metadata.has_value());
    CHECK(metadata->base_url == "https://api.moonshot.ai/v1");
    CHECK(metadata->default_model == "kimi-k3");
    CHECK(metadata->service_id == "kimi:public-api");
}

// ─────────────────────────────────────────────────────────────────────────────
// KimiSerializer — payload is valid JSON structure (structural checks)
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("KimiSerializer - payload starts with { and ends with }", "[kimi][serializer][structure]") {
    auto payload = Serializer::serialize(make_simple_request());
    REQUIRE(!payload.empty());
    REQUIRE(payload.front() == '{');
    REQUIRE(payload.back() == '}');
}

TEST_CASE("KimiSerializer - messages array is always present", "[kimi][serializer][structure]") {
    ChatRequest req;
    req.model = "moonshot-v1-8k";
    req.stream = true;
    auto payload = Serializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("messages":[])"));
}

TEST_CASE("KimiSerializer - tools array absent when no tools provided", "[kimi][serializer][structure]") {
    auto payload = Serializer::serialize(make_simple_request());
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("tools")"));
}

TEST_CASE("KimiSerializer - no trailing commas in JSON arrays", "[kimi][serializer][structure]") {
    // A trailing comma before ] is invalid JSON — verify it's not present
    auto payload = Serializer::serialize(make_simple_request());
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(",]"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(",}"));
}

TEST_CASE("KimiSerializer - no trailing commas with multiple messages", "[kimi][serializer][structure]") {
    ChatRequest req;
    req.model = "moonshot-v1-8k";
    req.stream = true;
    req.messages = {
        Message{.role = "user", .content = "first"},
        Message{.role = "assistant", .content = "second"},
        Message{.role = "user", .content = "third"}
    };
    auto payload = Serializer::serialize(req);
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(",]"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(",}"));
}

// ─────────────────────────────────────────────────────────────────────────────
// Kimi Code /usages quota model (kimi-code #3787)
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("Kimi /usages - quota model windows as a Pro plan reports them",
          "[kimi][rate_limit][usages]") {
    // Shape observed live on api.kimi.ai/coding/v1 for a Pro plan: the legacy
    // `limits` row (coarse integer percent) sits beside the `usages` ratios.
    const auto info = parse_kimi_usages(R"({
        "limits":[{"window":{"duration":300,"timeUnit":"TIME_UNIT_MINUTE"},
                   "detail":{"limit":"100","remaining":"100","resetTime":"2026-12-10T09:47:18.755602Z"}}],
        "usages":{
            "limit_5h":{"used_ratio":0.0029,"reset_time":"2026-12-10T09:47:17Z"},
            "limit_month_total":{"used_ratio":0.0071,"reset_time":"2027-01-11T00:00:00Z"},
            "limit_month_code":{"used_ratio":0.0002,"reset_time":"2027-01-11T00:00:00Z"}}})");
    REQUIRE(info.has_value());
    REQUIRE(info->usage_windows.size() == 2);
    CHECK(info->usage_windows[0].label == "5h");
    CHECK(info->usage_windows[0].utilization == Catch::Approx(0.0029f));
    CHECK(info->usage_windows[0].resets_at == 1796896037);
    CHECK(info->usage_windows[1].label == "30d");
    CHECK(info->usage_windows[1].utilization == Catch::Approx(0.0071f));
    CHECK(info->usage_windows[1].resets_at == 1799625600);
    CHECK_FALSE(info->is_rate_limited);
    CHECK_FALSE(info->subscription.supplemental_credits.has_value());
}

TEST_CASE("Kimi /usages - weekly window, string ratios, exhaustion and Extra Usage",
          "[kimi][rate_limit][usages]") {
    const auto info = parse_kimi_usages(R"({
        "usages":{"limit_5h":{"used_ratio":"1"},"limit_7d":{"used_ratio":0.2,"reset_time":""},
                  "limit_month_total":"half"},
        "boosterWallet":{"balance":{"type":"BOOSTER","amount":"1000000000","amountLeft":420000000},
                         "monthlyChargeLimit":{"priceInCents":"2000","currency":"USD"}}})");
    REQUIRE(info.has_value());
    REQUIRE(info->usage_windows.size() == 2);
    CHECK(info->usage_windows[0].label == "5h");
    CHECK(info->usage_windows[0].utilization == Catch::Approx(1.0f));
    CHECK(info->usage_windows[1].label == "7d");
    CHECK(info->usage_windows[1].resets_at == 0);
    CHECK(info->is_rate_limited);
    REQUIRE(info->subscription.supplemental_credits.has_value());
    CHECK(info->subscription.supplemental_credits->available);
    CHECK(info->subscription.supplemental_credits->balance == "$4.20 of $10.00 left");

    // No window at all is unknown, not zero usage.
    CHECK_FALSE(parse_kimi_usages(R"({"limits":[]})").has_value());
    CHECK_FALSE(parse_kimi_usages(R"({"usages":{}})").has_value());
    CHECK_FALSE(parse_kimi_usages("not json").has_value());
}

TEST_CASE("Kimi /me - plan label", "[kimi][rate_limit][usages]") {
    CHECK(parse_kimi_plan_label(R"({"user_level":25,"user_level_name":"Pro"})") == "Kimi Pro");
    CHECK(parse_kimi_plan_label(R"({"user_level":0,"user_level_name":""})").empty());
    CHECK(parse_kimi_plan_label("").empty());
}

// ─────────────────────────────────────────────────────────────────────────────
// Thinking effort from the live catalog
// ─────────────────────────────────────────────────────────────────────────────

namespace {
ModelReasoningProfile kimi_catalog_profile(std::vector<std::string> efforts,
                                           std::optional<std::string> fallback) {
    ModelReasoningProfile profile;
    profile.effort = ReasoningCapabilities{ReasoningCapability::Effort}
        | ReasoningCapability::Required | ReasoningCapability::MaxEffort;
    profile.manual_thinking = true;
    profile.complete = true;
    profile.supported_efforts = std::move(efforts);
    profile.catalog_default_effort = std::move(fallback);
    return profile;
}
} // namespace

TEST_CASE("KimiProtocol - catalog default and listed efforts reach the wire",
          "[kimi][serializer][effort]") {
    const std::string thinking = R"("thinking":{"type":"enabled","effort":")";
    SECTION("kimi-for-coding (K2.8) takes an effort once its catalog lists levels") {
        for (const auto& [requested, expected] :
             std::array<std::pair<std::string_view, std::string_view>, 5>{{
                 {"", "max"}, {"low", "low"}, {"medium", "high"}, {"xhigh", "max"}, {"off", "max"},
             }}) {
            CAPTURE(requested);
            auto req = make_simple_request("kimi-for-coding");
            req.effort = requested;
            req.catalog_reasoning = kimi_catalog_profile({"low", "high", "max"}, "max");
            REQUIRE_THAT(KimiProtocol{}.serialize(req),
                         Catch::Matchers::ContainsSubstring(
                             thinking + std::string(expected) + R"(","keep":"all"})"));
        }
    }
    SECTION("without a catalog it stays a type-only switch") {
        auto req = make_simple_request("kimi-for-coding");
        req.effort = "low";
        REQUIRE_THAT(KimiProtocol{}.serialize(req),
                     Catch::Matchers::ContainsSubstring(R"("thinking":{"type":"enabled","keep":"all"})"));
    }
    SECTION("a model whose catalog lists no level gets none") {
        auto req = make_simple_request("kimi-for-coding-highspeed");
        req.effort = "max";
        auto profile = kimi_catalog_profile({}, std::nullopt);
        req.catalog_reasoning = profile;
        REQUIRE_THAT(KimiProtocol{}.serialize(req),
                     Catch::Matchers::ContainsSubstring(R"("thinking":{"type":"enabled","keep":"all"})"));
    }
    SECTION("k3.1-pro defaults to the catalog's level") {
        auto req = make_simple_request("k3.1-pro");
        req.catalog_reasoning = kimi_catalog_profile({"low", "high", "max"}, "low");
        REQUIRE_THAT(KimiProtocol{}.serialize(req),
                     Catch::Matchers::ContainsSubstring(thinking + R"(low","keep":"all"})"));
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Moonshot flavored JSON Schema (MFJS)
// ─────────────────────────────────────────────────────────────────────────────

namespace {
std::string kimi_tool_parameters(std::string input_schema) {
    auto req = make_simple_request("k3.1-pro");
    Tool tool;
    tool.type = "function";
    tool.function.name = "probe";
    tool.function.description = "probe";
    tool.function.input_schema = std::move(input_schema);
    req.tools.push_back(tool);
    const std::string payload = KimiProtocol{}.serialize(req);
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(payload).get(doc) == simdjson::SUCCESS);
    simdjson::dom::element parameters;
    REQUIRE(doc["tools"].at(0)["function"]["parameters"].get(parameters) == simdjson::SUCCESS);
    return simdjson::minify(parameters);
}
} // namespace

TEST_CASE("KimiProtocol - tool schemas satisfy Moonshot's MFJS validator",
          "[kimi][serializer][tools][mfjs]") {
    // Each input below was rejected live with HTTP 400 "not a valid moonshot
    // flavored json schema" before normalization.
    SECTION("draft-07 tuple items become prefixItems") {
        const auto schema = kimi_tool_parameters(
            R"({"type":"object","properties":{"a":{"type":"array","items":[{"type":"string"},{"enum":[1,2]}],"additionalItems":false}}})");
        CHECK_THAT(schema, Catch::Matchers::ContainsSubstring(
            R"("prefixItems":[{"type":"string"},{"enum":[1,2],"type":"integer"}])"));
        CHECK_THAT(schema, Catch::Matchers::ContainsSubstring(R"("maxItems":2)"));
        CHECK_THAT(schema, !Catch::Matchers::ContainsSubstring(R"("items")"));
        CHECK_THAT(schema, !Catch::Matchers::ContainsSubstring("additionalItems"));
    }
    SECTION("an open tuple keeps its rest schema as items") {
        const auto schema = kimi_tool_parameters(
            R"({"type":"object","properties":{"a":{"type":"array","items":[{"type":"string"}],"additionalItems":{"enum":["x"]}}}})");
        CHECK_THAT(schema, Catch::Matchers::ContainsSubstring(R"("items":{"enum":["x"],"type":"string"})"));
    }
    SECTION("boolean items") {
        CHECK_THAT(kimi_tool_parameters(
                       R"({"type":"object","properties":{"a":{"type":"array","items":true}}})"),
                   !Catch::Matchers::ContainsSubstring(R"("items")"));
        const auto closed = kimi_tool_parameters(
            R"({"type":"object","properties":{"a":{"type":"array","prefixItems":[{"type":"string"}],"items":false,"maxItems":5}}})");
        CHECK_THAT(closed, Catch::Matchers::ContainsSubstring(R"("maxItems":1)"));
        CHECK_THAT(closed, !Catch::Matchers::ContainsSubstring(R"("items")"));
        // A tighter maxItems than the tuple length survives.
        CHECK_THAT(kimi_tool_parameters(
                       R"({"type":"object","properties":{"a":{"type":"array","items":[{"type":"string"},{"type":"string"},{"type":"string"}],"additionalItems":false,"maxItems":2}}})"),
                   Catch::Matchers::ContainsSubstring(R"("maxItems":2)"));
    }
    SECTION("untyped $defs, definitions and additionalProperties get a type") {
        const auto schema = kimi_tool_parameters(
            R"({"type":"object","properties":{"a":{"$ref":"#/$defs/A"},"b":{"$ref":"#/definitions/B"}},)"
            R"("additionalProperties":{"enum":["x"]},"$defs":{"A":{"enum":["x","y"]}},"definitions":{"B":{"const":3}}})");
        CHECK_THAT(schema, Catch::Matchers::ContainsSubstring(R"("A":{"enum":["x","y"],"type":"string"})"));
        CHECK_THAT(schema, Catch::Matchers::ContainsSubstring(R"("B":{"const":3,"type":"integer"})"));
        CHECK_THAT(schema, Catch::Matchers::ContainsSubstring(R"("additionalProperties":{"enum":["x"],"type":"string"})"));
        // A $ref is typed by its target, so it is left alone.
        CHECK_THAT(schema, Catch::Matchers::ContainsSubstring(R"("a":{"$ref":"#/$defs/A"})"));
    }
    SECTION("a root union keeps an object root type") {
        // MCP tools often declare top-level anyOf/oneOf (kimi-code #6273).
        const auto any_of = kimi_tool_parameters(
            R"({"anyOf":[{"type":"object","properties":{"a":{"type":"string"}}},{"type":"object","properties":{"b":{"type":"string"}}}]})");
        CHECK_THAT(any_of, Catch::Matchers::EndsWith(R"(],"type":"object"})"));
        const auto one_of = kimi_tool_parameters(
            R"({"oneOf":[{"type":"object","properties":{"a":{"type":"string"}}}]})");
        CHECK_THAT(one_of, Catch::Matchers::EndsWith(R"(],"type":"object"})"));
    }
    SECTION("a nullable root type array narrows to object") {
        const auto schema = kimi_tool_parameters(
            R"({"type":["object","null"],"properties":{"a":{"type":"string"}}})");
        CHECK(schema == R"({"properties":{"a":{"type":"string"}},"type":"object"})");
    }
    SECTION("boolean property schemas") {
        // Rust schemars emits `true` for any-value fields (kimi-code #6858).
        CHECK(kimi_tool_parameters(
                  R"({"type":"object","properties":{"a":true,"b":false,"c":{"type":"string"}}})")
              == R"({"properties":{"a":{},"b":{"not":{}},"c":{"type":"string"}},"type":"object"})");
        CHECK(kimi_tool_parameters(R"({"type":"object","properties":{"b":false,"a":true}})")
              == R"({"properties":{"b":{"not":{}},"a":{}},"type":"object"})");
    }
}

TEST_CASE("KimiProtocol - quota 429 names the exhausted plan and the trace id",
          "[kimi][errors]") {
    const KimiProtocol protocol;
    const HttpResponse quota{
        429,
        R"({"error":{"type":"exceeded_current_quota_error","message":"You have reached your usage limit."}})",
        cpr::Header{{"x-trace-id", "abc123"}}};
    const auto message = protocol.format_error_message(quota);
    CHECK_THAT(message, Catch::Matchers::ContainsSubstring("Plan quota exhausted"));
    CHECK_THAT(message, Catch::Matchers::ContainsSubstring("You have reached your usage limit."));
    CHECK_THAT(message, Catch::Matchers::ContainsSubstring("(trace id abc123)"));
    CHECK_FALSE(protocol.is_retryable(quota));

    const HttpResponse busy{429, R"({"error":{"type":"rate_limit_reached_error","message":"slow down"}})", {}};
    CHECK_THAT(protocol.format_error_message(busy), Catch::Matchers::ContainsSubstring("Rate limit exceeded"));
    CHECK(protocol.is_retryable(busy));

    // A used-up plan can also arrive as a 403 (kimi-code #6838).
    const HttpResponse plan_403{
        403, R"({"error":{"message":"You’ve reached your Kimi (Pro) usage limit for this period."}})", {}};
    CHECK_THAT(protocol.format_error_message(plan_403),
               Catch::Matchers::ContainsSubstring("Error 403: Plan quota exhausted"));
    CHECK_FALSE(protocol.is_retryable(plan_403));
    const HttpResponse denied{403, R"({"error":{"message":"model not allowed"}})", {}};
    CHECK_THAT(protocol.format_error_message(denied),
               Catch::Matchers::ContainsSubstring("Permission denied"));
}

TEST_CASE("KimiProtocol - retry budget matches kimi-code", "[kimi][retry]") {
    const auto policy = KimiProtocol{}.stream_retry_policy();
    CHECK(policy.max_retries == 9);
    CHECK(policy.initial_backoff == std::chrono::milliseconds(500));
    CHECK(policy.maximum_backoff == std::chrono::seconds(32));
    CHECK(policy.jitter_ratio == Catch::Approx(0.25));
}

TEST_CASE("mp4_timing reads the length and the video frame rate wherever moov lies",
          "[kimi][video][media]") {
    {
        std::istringstream mp4(mp4_bytes(12.5, false, 30));
        const auto timing = mp4_timing(mp4);
        REQUIRE(timing.has_value());
        CHECK(timing->seconds == Catch::Approx(12.5));
        CHECK(timing->frames_per_second == Catch::Approx(30).epsilon(0.01));
    }
    {
        // A 64-bit sized mdat ahead of moov, version 1 headers, no video track.
        std::istringstream mp4(mp4_bytes(631, /*wide=*/true));
        const auto timing = mp4_timing(mp4);
        REQUIRE(timing.has_value());
        CHECK(timing->seconds == Catch::Approx(631));
        CHECK(timing->frames_per_second == 0);
    }
    {
        std::istringstream text("hello, this is not a video at all");
        CHECK_FALSE(mp4_timing(text).has_value());
    }
    {
        auto bytes = mp4_bytes(30);
        bytes.resize(bytes.size() - 60);  // moov cut short
        std::istringstream truncated(bytes);
        CHECK_FALSE(mp4_timing(truncated).has_value());
    }
}

TEST_CASE("KimiProtocol omits the oldest videos past 1000 sampled frames per request",
          "[kimi][video][regression]") {
    // Live: Kimi samples up to 8 frames a second and refuses "too many input
    // media parts after video frame sampling: 1040 exceeds the limit 1000";
    // images count one each.
    const auto dir = make_temp_dir("filo_kimi_video_budget");
    const auto oldest = write_mp4(dir / "oldest.mp4", 300, 1);   // 300 frames
    const auto middle = write_mp4(dir / "middle.mp4", 60, 30);   // 480 frames
    const auto newest = write_mp4(dir / "newest.mp4", 50, 30);   // 400 frames
    const auto unknown = dir / "unknown-length.mp4";
    std::ofstream(unknown, std::ios::binary) << "fake-video";

    const auto request = [&](std::size_t images) {
        ChatRequest req;
        req.model = "k3.1-pro";
        for (const auto& path : {oldest, middle, unknown, newest}) {
            req.messages.push_back(Message{
                .role = "user",
                .content_parts = {ContentPart::make_video(path.string(), "video/mp4")},
            });
        }
        Message pictures{.role = "user"};
        for (std::size_t i = 0; i < images; ++i) {
            pictures.content_parts.push_back(ContentPart::make_image_url("data:image/png;base64,iVBORw0KGgo="));
        }
        req.messages.push_back(std::move(pictures));
        return req;
    };
    int uploads = 0;
    const auto requester = [&uploads](const core::llm::protocols::ProtocolRequest&) {
        ++uploads;
        return core::llm::protocols::ProtocolResponse{
            .status_code = 200, .body = std::format(R"({{"id":"file_{}"}})", uploads)};
    };
    KimiProtocol protocol;

    auto req = request(0);
    protocol.prepare_media_uploads(req, "https://kimi.invalid/coding/v1", {}, requester);
    const auto& omitted = req.messages[0].content_parts[0];
    CHECK(omitted.type == ContentPartType::Text);
    CHECK_THAT(omitted.text, Catch::Matchers::ContainsSubstring("limit of 1000 sampled frames"));
    CHECK_THAT(omitted.text, Catch::Matchers::ContainsSubstring(oldest.string()));
    CHECK(req.messages[1].content_parts[0].type == ContentPartType::Video);
    // A length that cannot be read counts as none, so it is sent.
    CHECK(req.messages[2].content_parts[0].type == ContentPartType::Video);
    CHECK(req.messages[3].content_parts[0].type == ContentPartType::Video);

    // 880 frames and 121 images: the middle video goes too.
    req = request(121);
    protocol.prepare_media_uploads(req, "https://kimi.invalid/coding/v1", {}, requester);
    CHECK(req.messages[0].content_parts[0].type == ContentPartType::Text);
    CHECK(req.messages[1].content_parts[0].type == ContentPartType::Text);
    CHECK(req.messages[3].content_parts[0].type == ContentPartType::Video);
    CHECK(req.messages[4].content_parts.size() == 121);

    // Between turns the oldest go until half the frames are free: the newest
    // alone stays, so the next short clip only appends.
    req = request(0);
    req.messages.insert(req.messages.begin() + 3, Message{.role = "assistant", .content = "Seen."});
    protocol.prepare_media_uploads(req, "https://kimi.invalid/coding/v1", {}, requester);
    CHECK(req.messages[0].content_parts[0].type == ContentPartType::Text);
    CHECK(req.messages[1].content_parts[0].type == ContentPartType::Text);
    CHECK(req.messages[4].content_parts[0].type == ContentPartType::Video);
    fs::remove_all(dir);
}
