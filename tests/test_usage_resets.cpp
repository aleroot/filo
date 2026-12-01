#include "core/llm/ClaudeUsageResets.hpp"
#include "core/llm/CodexUsageClient.hpp"
#include "core/llm/UsageResets.hpp"
#include "core/llm/ZaiUsageResets.hpp"
#include "core/utils/TimeUtils.hpp"
#include "tui/UsageDetailsPanel.hpp"
#include "tui/UsageResetController.hpp"

#include <catch2/catch_test_macros.hpp>
#include <ftxui/dom/node.hpp>
#include <ftxui/screen/screen.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using core::llm::IUsageResets;
using core::llm::UsageResetCredentials;
using core::llm::UsageResetOffer;
using core::llm::UsageResetOutcome;
using core::llm::UsageResetRequest;
using core::llm::UsageResetResponse;
using core::llm::UsageResetResult;

namespace {

/// Records every request and answers from a queue.
struct FakeTransport {
    std::vector<UsageResetRequest> requests;
    std::vector<UsageResetResponse> answers;

    core::llm::UsageResetTransport bind() {
        return [this](const UsageResetRequest& request) {
            requests.push_back(request);
            if (answers.empty()) return UsageResetResponse{.status = 500};
            auto answer = answers.front();
            answers.erase(answers.begin());
            return answer;
        };
    }
};

core::llm::UsageResetCredentialSource credentials(cpr::Header headers,
                                                  std::unordered_map<std::string, std::string> properties = {}) {
    return [headers, properties] {
        return std::optional<UsageResetCredentials>(UsageResetCredentials{headers, properties});
    };
}

std::string header(const cpr::Header& headers, const std::string& name) {
    const auto it = headers.find(name);
    return it == headers.end() ? std::string{} : it->second;
}

constexpr std::string_view kCodexDetails = R"json({
    "credits": [
        {"id": "credit-late", "reset_type": "codex_rate_limits", "status": "available",
         "granted_at": "2026-06-18T00:00:00Z", "expires_at": "2026-08-17T00:00:00Z"},
        {"id": "credit-used", "reset_type": "codex_rate_limits", "status": "redeemed",
         "granted_at": "2026-06-10T00:00:00Z", "expires_at": "2026-06-20T00:00:00Z"},
        {"id": "credit-1", "reset_type": "codex_rate_limits", "status": "available",
         "granted_at": "2026-06-17T00:00:00Z", "expires_at": "2026-07-17T00:00:00Z",
         "title": "Full reset (Weekly + 5 hr)"},
        {"id": "credit-forever", "reset_type": "codex_rate_limits", "status": "available",
         "granted_at": "2026-06-18T00:00:00Z", "expires_at": null}
    ],
    "available_count": 3
})json";

constexpr std::string_view kClaudeUsage = R"json({
    "five_hour": {"utilization": 12, "resets_at": "2026-09-23T20:00:00+00:00"},
    "cedar_ember": {
        "eligible": true, "ineligible_reason": null, "at_limit": false, "exhausted": [],
        "grants": [{
            "id": "opus55-launch-promax-20260921",
            "label": "Claude Opus 5.5 launch: one usage-limit reset for Pro and Max",
            "resets_total": 1, "resets_left": 1,
            "starts_at": "2026-09-22T16:00:00+00:00", "ends_at": "2026-10-22T16:00:00+00:00",
            "clears": ["five_hour", "seven_day", "seven_day_overage_included"],
            "paused": false, "usable_now": true, "use_requires_limit": false,
            "percent_used": {"five_hour": 0}, "blocking": []
        }],
        "next_grant_id": "opus55-launch-promax-20260921",
        "weekly_resets_at": "2026-09-29T20:00:00+00:00",
        "cooldown_until": null
    }
})json";

} // namespace

TEST_CASE("Codex reset credits are read from the usage summary", "[usage_resets][codex]") {
    using namespace core::llm::codex;
    CHECK_FALSE(parse_reset_credits(R"({"plan_type":"plus"})").has_value());
    CHECK_FALSE(parse_reset_credits(R"({"rate_limit_reset_credits":null})").has_value());
    CHECK_FALSE(parse_reset_credits("not json").has_value());

    const auto all = parse_reset_credits(R"({"rate_limit_reset_credits":{"available_count":3}})");
    REQUIRE(all.has_value());
    CHECK(all->available == 3);
    CHECK(all->usable_now == 3);
    CHECK(all->note.empty());

    const auto none_applicable = parse_reset_credits(
        R"({"rate_limit_reset_credits":{"available_count":1,"applicable_available_count":0}})");
    REQUIRE(none_applicable.has_value());
    CHECK(none_applicable->available == 1);
    CHECK(none_applicable->usable_now == 0);
    CHECK_FALSE(none_applicable->note.empty());
}

TEST_CASE("Codex reset credit details pick the available credit that expires first",
          "[usage_resets][codex]") {
    UsageResetOffer offer{.available = 3, .usable_now = 3};
    core::llm::codex::apply_reset_credit_details(offer, kCodexDetails);
    CHECK(offer.claim_id == "credit-1");
    CHECK(offer.label == "Full reset (Weekly + 5 hr)");
    CHECK(offer.next_expires_at
          == core::utils::time::parse_timestamp_or_duration("2026-07-17T00:00:00Z"));

    UsageResetOffer untouched{.available = 1};
    core::llm::codex::apply_reset_credit_details(untouched, R"({"credits":[]})");
    CHECK(untouched.claim_id.empty());
}

TEST_CASE("Codex consume answers map to outcomes", "[usage_resets][codex]") {
    using core::llm::codex::parse_reset_consume;
    CHECK(parse_reset_consume(200, R"({"code":"reset","windows_reset":2})").result
          == UsageResetResult::Reset);
    CHECK(parse_reset_consume(200, R"({"code":"already_redeemed"})").result
          == UsageResetResult::Reset);
    CHECK(parse_reset_consume(200, R"({"code":"nothing_to_reset"})").result
          == UsageResetResult::NothingToReset);
    CHECK(parse_reset_consume(200, R"({"code":"no_credit"})").result == UsageResetResult::NoCredit);
    CHECK(parse_reset_consume(200, R"({"code":"surprise"})").result == UsageResetResult::Refused);
    CHECK(parse_reset_consume(200, "<html>").result == UsageResetResult::Failed);
    CHECK(parse_reset_consume(403, R"({"detail":{"code":"rate_limit_reset_ineligible"}})").result
          == UsageResetResult::Ineligible);
    CHECK(parse_reset_consume(400, "").result == UsageResetResult::Refused);
    CHECK(parse_reset_consume(502, "").result == UsageResetResult::Failed);
    const auto limited = parse_reset_consume(429, "");
    CHECK(limited.result == UsageResetResult::Failed);
    CHECK_FALSE(limited.detail.empty());

    CHECK(core::llm::codex::reset_consume_body("redeem-123", "")
          == R"({"redeem_request_id":"redeem-123"})");
    CHECK(core::llm::codex::reset_consume_body("redeem-456", "credit-123")
          == R"({"redeem_request_id":"redeem-456","credit_id":"credit-123"})");
}

TEST_CASE("Codex reset credits talk only to the ChatGPT backend", "[usage_resets][codex]") {
    FakeTransport transport;
    const cpr::Header auth{{"Authorization", "Bearer chatgpt-token"},
                           {"chatgpt-account-id", "acct-1"},
                           {"x-codex-turn-metadata", "must not leak"}};
    CHECK(core::llm::codex::make_usage_resets("https://api.openai.com/v1", credentials(auth),
                                              transport.bind())
          == nullptr);

    auto resets = core::llm::codex::make_usage_resets(
        "https://chatgpt.com/backend-api/codex", credentials(auth), transport.bind());
    REQUIRE(resets);

    transport.answers = {
        {.status = 200, .body = R"({"rate_limit_reset_credits":{"available_count":3}})"},
        {.status = 200, .body = std::string(kCodexDetails)},
    };
    const auto offers = resets->read();
    REQUIRE(offers.size() == 1);
    const auto* offer = &offers.front();
    CHECK(offer->claim_id == "credit-1");
    REQUIRE(transport.requests.size() == 2);
    CHECK(transport.requests[0].url == "https://chatgpt.com/backend-api/wham/usage");
    CHECK(transport.requests[1].url
          == "https://chatgpt.com/backend-api/wham/rate-limit-reset-credits");
    CHECK(header(transport.requests[0].headers, "Authorization") == "Bearer chatgpt-token");
    CHECK(header(transport.requests[0].headers, "chatgpt-account-id") == "acct-1");
    CHECK(header(transport.requests[0].headers, "originator") == "codex_cli_rs");
    CHECK(header(transport.requests[0].headers, "x-codex-turn-metadata").empty());

    transport.answers = {{.status = 200, .body = R"({"code":"reset","windows_reset":2})"}};
    const auto outcome = resets->redeem(*offer, "req-1");
    CHECK(outcome.result == UsageResetResult::Reset);
    REQUIRE(transport.requests.size() == 3);
    CHECK(transport.requests[2].method == "POST");
    CHECK(transport.requests[2].url
          == "https://chatgpt.com/backend-api/wham/rate-limit-reset-credits/consume");
    CHECK(transport.requests[2].body == R"({"redeem_request_id":"req-1","credit_id":"credit-1"})");

    // A failed summary read is no offer, and the details are never asked for.
    transport.requests.clear();
    transport.answers = {{.status = 401}};
    CHECK(resets->read().empty());
    CHECK(transport.requests.size() == 1);
}

TEST_CASE("Claude reset grants are read from the cedar_ember block", "[usage_resets][claude]") {
    using core::llm::claude::parse_reset_grants;
    CHECK_FALSE(parse_reset_grants(R"({"five_hour":{"utilization":1}})").has_value());

    const auto offer = parse_reset_grants(kClaudeUsage);
    REQUIRE(offer.has_value());
    CHECK(offer->available == 1);
    CHECK(offer->usable_now == 1);
    CHECK(offer->claim_id == "opus55-launch-promax-20260921");
    CHECK(offer->label == "Claude Opus 5.5 launch: one usage-limit reset for Pro and Max");
    CHECK(offer->clears == "5h, 7d, 7d incl. extra usage");
    CHECK(offer->next_expires_at
          == core::utils::time::parse_timestamp_or_duration("2026-10-22T16:00:00+00:00"));

    const auto at_limit_only = parse_reset_grants(R"({"cedar_ember":{"eligible":true,
        "grants":[{"id":"g1","resets_left":2,"usable_now":false,"use_requires_limit":true}],
        "next_grant_id":"g1"}})");
    REQUIRE(at_limit_only.has_value());
    CHECK(at_limit_only->available == 2);
    CHECK(at_limit_only->usable_now == 0);
    CHECK(at_limit_only->note == "usable once you hit a limit");

    const auto ineligible = parse_reset_grants(R"({"cedar_ember":{"eligible":false,
        "ineligible_reason":"surface","grants":[]}})");
    REQUIRE(ineligible.has_value());
    CHECK(ineligible->available == 0);

    const auto cooling = parse_reset_grants(R"({"cedar_ember":{"eligible":true,
        "cooldown_until":"2099-01-01T00:00:00+00:00",
        "grants":[{"id":"g1","resets_left":1,"usable_now":true}],"next_grant_id":"g1"}})");
    REQUIRE(cooling.has_value());
    CHECK(cooling->usable_now == 0);
    CHECK(cooling->note == "cooling down");

    const auto cooled = parse_reset_grants(R"({"cedar_ember":{"eligible":true,
        "cooldown_until":"2020-01-01T00:00:00+00:00",
        "grants":[{"id":"g1","resets_left":1,"usable_now":true}],"next_grant_id":"g1"}})");
    REQUIRE(cooled.has_value());
    CHECK(cooled->usable_now == 1);

    // A claim spends next_grant_id only: another grant's usability does not count.
    const auto paused_next = parse_reset_grants(R"({"cedar_ember":{"eligible":true,
        "grants":[{"id":"g2","resets_left":1,"usable_now":true},
                  {"id":"g1","resets_left":1,"usable_now":true,"paused":true}],
        "next_grant_id":"g1"}})");
    REQUIRE(paused_next.has_value());
    CHECK(paused_next->available == 2);
    CHECK(paused_next->usable_now == 0);
    CHECK(paused_next->claim_id == "g1");
    CHECK(paused_next->note == "paused");

    // A next_grant_id with no resets left is never swapped for another grant.
    const auto gone_next = parse_reset_grants(R"({"cedar_ember":{"eligible":true,
        "grants":[{"id":"g2","resets_left":1,"usable_now":true}],"next_grant_id":"g1"}})");
    REQUIRE(gone_next.has_value());
    CHECK(gone_next->available == 1);
    CHECK(gone_next->usable_now == 0);
    CHECK(gone_next->claim_id.empty());
}

TEST_CASE("Claude reset claims map to outcomes", "[usage_resets][claude]") {
    using core::llm::claude::parse_reset_claim;
    CHECK(parse_reset_claim(200, R"({"result":"reset","resets_left":0})").result
          == UsageResetResult::Reset);
    CHECK(parse_reset_claim(200, R"({"result":"already_used"})").result == UsageResetResult::Reset);
    CHECK(parse_reset_claim(200, R"({"result":"not_limited"})").result
          == UsageResetResult::NothingToReset);
    const auto cooldown = parse_reset_claim(
        200, R"({"result":"cooldown","cooldown_until":"2026-09-23T20:00:00+00:00"})");
    CHECK(cooldown.result == UsageResetResult::Cooldown);
    CHECK(cooldown.retry_at > 0);
    CHECK(parse_reset_claim(200, R"({"result":"ineligible","reason":"tenure"})").detail == "tenure");
    CHECK(parse_reset_claim(200, R"({"result":"unavailable","reason":"not_next_grant"})").result
          == UsageResetResult::Refused);
    CHECK(parse_reset_claim(401, "").result == UsageResetResult::Refused);
    CHECK(parse_reset_claim(503, "").result == UsageResetResult::Failed);
    CHECK(parse_reset_claim(429, "").result == UsageResetResult::Failed);

    CHECK(core::llm::claude::reset_claim_body("g1", "req-1")
          == R"({"program":"cedar_ember","grant_id":"g1","request_id":"req-1"})");
}

TEST_CASE("Claude reset grants need a subscription sign-in on the first-party API",
          "[usage_resets][claude]") {
    FakeTransport transport;
    const cpr::Header oauth{{"Authorization", "Bearer sk-ant-oat-token"}};
    CHECK(core::llm::claude::make_usage_resets("https://proxy.example.com", credentials(oauth),
                                               transport.bind())
          == nullptr);

    // An API key has no grants: nothing is sent.
    auto keyed = core::llm::claude::make_usage_resets(
        "https://api.anthropic.com", credentials({{"x-api-key", "sk-ant-api"}}), transport.bind());
    REQUIRE(keyed);
    CHECK(keyed->read().empty());
    CHECK(transport.requests.empty());

    auto resets = core::llm::claude::make_usage_resets(
        "https://api.anthropic.com/", credentials(oauth, {{"organization_id", "org-uuid-1"}}),
        transport.bind());
    REQUIRE(resets);
    transport.answers = {{.status = 200, .body = std::string(kClaudeUsage)}};
    const auto offers = resets->read();
    REQUIRE(offers.size() == 1);
    const auto* offer = &offers.front();
    REQUIRE(transport.requests.size() == 1);
    CHECK(transport.requests[0].url == "https://api.anthropic.com/api/oauth/usage?cedar_ember=1");
    CHECK(header(transport.requests[0].headers, "User-Agent").starts_with("claude-cli/"));
    CHECK(header(transport.requests[0].headers, "anthropic-beta") == "oauth-2025-04-20");

    transport.answers = {{.status = 200, .body = R"({"result":"reset"})"}};
    CHECK(resets->redeem(*offer, "req-1").result == UsageResetResult::Reset);
    REQUIRE(transport.requests.size() == 2);
    CHECK(transport.requests[1].method == "POST");
    CHECK(transport.requests[1].url
          == "https://api.anthropic.com/api/organizations/org-uuid-1/reset_rate_limits");
    CHECK(transport.requests[1].body.find(R"("grant_id":"opus55-launch-promax-20260921")")
          != std::string::npos);

    // Ids the server would refuse are never sent.
    UsageResetOffer malformed = *offer;
    malformed.claim_id = "Not/A Grant";
    CHECK(resets->redeem(malformed, "req-2").result == UsageResetResult::Failed);
    CHECK(transport.requests.size() == 2);

    // A sign-in that names no organization asks the profile, as Claude Code does.
    auto orphan = core::llm::claude::make_usage_resets(
        "https://api.anthropic.com", credentials(oauth), transport.bind());
    transport.answers = {
        {.status = 200, .body = R"({"account":{"uuid":"acct"},"organization":{"uuid":"org-from-profile"}})"},
        {.status = 200, .body = R"({"result":"reset"})"},
    };
    CHECK(orphan->redeem(*offer, "req-3").result == UsageResetResult::Reset);
    REQUIRE(transport.requests.size() == 4);
    CHECK(transport.requests[2].url == "https://api.anthropic.com/api/oauth/profile");
    CHECK(transport.requests[3].url
          == "https://api.anthropic.com/api/organizations/org-from-profile/reset_rate_limits");

    // Without a profile answer nothing is claimed.
    transport.answers = {{.status = 500}};
    CHECK(orphan->redeem(*offer, "req-4").result == UsageResetResult::Failed);
    CHECK(transport.requests.size() == 5);
}

namespace {

class FakeResets final : public IUsageResets {
public:
    std::vector<UsageResetOffer> read() override {
        reads.fetch_add(1);
        std::lock_guard lock(mutex);
        return offers;
    }
    UsageResetOutcome redeem(const UsageResetOffer& claimed, std::string_view request_id) override {
        std::lock_guard lock(mutex);
        request_ids.emplace_back(request_id);
        claim_ids.push_back(claimed.claim_id);
        return next;
    }
    std::vector<UsageResetOffer> offers;
    UsageResetOutcome next;
    std::atomic<int> reads{0};
    std::mutex mutex;
    std::vector<std::string> request_ids;
    std::vector<std::string> claim_ids;
};

/// The controller's workers call wake once per finished request.
struct Waker {
    std::mutex mutex;
    std::condition_variable changed;
    int wakes = 0;
    void wake() {
        std::lock_guard lock(mutex);
        ++wakes;
        changed.notify_all();
    }
    bool wait_for(int count) {
        std::unique_lock lock(mutex);
        return changed.wait_for(lock, std::chrono::seconds(5), [&] { return wakes >= count; });
    }
};

} // namespace

TEST_CASE("The reset controller confirms before spending and reuses the key of a failed claim",
          "[usage_resets][controller]") {
    using Phase = tui::UsageResetView::Phase;
    auto resets = std::make_shared<FakeResets>();
    resets->offers = {UsageResetOffer{.available = 1, .usable_now = 1, .claim_id = "g1"}};
    Waker waker;
    tui::UsageResetController controller({.wake_ui = [&] { waker.wake(); }});

    controller.open(resets, "claude");
    REQUIRE(waker.wait_for(1));
    CHECK(controller.view().phase == Phase::Ready);
    CHECK(resets->reads == 1);

    // A second look within a minute does not read again.
    controller.open(resets, "claude");
    CHECK(resets->reads == 1);

    CHECK_FALSE(controller.handle_event(ftxui::Event::Character('y')));
    CHECK(controller.handle_event(ftxui::Event::Character('r')));
    CHECK(controller.view().phase == Phase::Confirming);
    CHECK(controller.handle_event(ftxui::Event::Escape));
    CHECK(controller.view().phase == Phase::Ready);
    CHECK(resets->request_ids.empty());

    // A claim that got no answer keeps its key for the retry.
    resets->next = UsageResetOutcome{.detail = "timeout"};
    CHECK(controller.handle_event(ftxui::Event::Character('r')));
    CHECK(controller.handle_event(ftxui::Event::Character('y')));
    REQUIRE(waker.wait_for(4)); // Redeeming, finished, then the re-read.
    CHECK(controller.view().phase == Phase::Ready);
    REQUIRE(controller.view().outcome.has_value());
    CHECK(controller.view().outcome->result == UsageResetResult::Failed);
    CHECK(controller.view().retry_pending);
    CHECK(resets->reads == 2);

    // The unanswered claim survives an account switch and a re-read that
    // offers another reset: the retry resends the same one, same key.
    resets->offers.front().claim_id = "g2";
    controller.open(nullptr, "openai");
    CHECK_FALSE(controller.view().retry_pending);
    controller.open(resets, "claude");
    REQUIRE(waker.wait_for(5));
    CHECK(controller.view().retry_pending);

    resets->next = UsageResetOutcome{.result = UsageResetResult::Reset};
    CHECK(controller.handle_event(ftxui::Event::Character('r')));
    CHECK(controller.handle_event(ftxui::Event::Return));
    REQUIRE(waker.wait_for(8)); // Redeeming, finished, then the re-read.
    REQUIRE(resets->request_ids.size() == 2);
    CHECK(resets->request_ids[0] == resets->request_ids[1]);
    CHECK(resets->claim_ids == std::vector<std::string>{"g1", "g1"});
    CHECK_FALSE(controller.view().retry_pending);
    const auto view = controller.view();
    REQUIRE(view.outcome.has_value());
    CHECK(view.outcome->result == UsageResetResult::Reset);
    CHECK(resets->reads == 4);

    // Closing the popover clears the answer it showed.
    controller.close();
    CHECK_FALSE(controller.view().outcome.has_value());

    // A provider without resets hides the section.
    controller.open(nullptr, "openai");
    CHECK(controller.view().phase == Phase::Hidden);
}

TEST_CASE("Reset outcomes read as one sentence for the user", "[usage_resets][panel]") {
    using tui::describe_reset_outcome;
    CHECK(describe_reset_outcome({.result = UsageResetResult::NothingToReset})
          == "Nothing needed resetting, so no reset was spent.");
    CHECK(describe_reset_outcome({.result = UsageResetResult::Ineligible, .detail = "tenure"})
          == "This account cannot use a reset now (tenure).");
    CHECK(describe_reset_outcome({.result = UsageResetResult::Refused,
                                  .detail = "HTTP 401; sign in again"})
          == "The provider refused the reset (HTTP 401; sign in again).");
    CHECK(describe_reset_outcome({.detail = "timeout"}).starts_with("No answer from the provider"));
    CHECK(describe_reset_outcome({.result = UsageResetResult::Cooldown, .retry_at = 1})
              .starts_with("Resets are cooling down; try again at"));
}

TEST_CASE("The usage popover lists banked resets and how to use one", "[usage_resets][panel]") {
    tui::UsageResetView view{
        .phase = tui::UsageResetView::Phase::Ready,
        .offers = {UsageResetOffer{.available = 2, .usable_now = 2,
                                   .label = "Launch reset", .clears = "5h, 7d"}},
    };
    const auto render = [](const tui::UsageResetView* resets) {
        core::llm::protocols::RateLimitInfo info;
        info.usage_windows.push_back({"5h", 0.4f});
        auto element = tui::render_usage_details_panel(info, "Claude", "claude-opus-5", "", true,
                                                       {}, 0.0, 80, 0.0, resets);
        auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(140),
                                            ftxui::Dimension::Fit(element));
        ftxui::Render(screen, element);
        return screen.ToString();
    };
    const auto ready = render(&view);
    CHECK(ready.find("2 available") != std::string::npos);
    CHECK(ready.find("Launch reset · refills 5h, 7d") != std::string::npos);
    CHECK(ready.find("to use one now") != std::string::npos);

    view.phase = tui::UsageResetView::Phase::Confirming;
    const auto confirming = render(&view);
    CHECK(confirming.find("cannot be undone") != std::string::npos);
    CHECK(confirming.find("most-used limit is at 40%") != std::string::npos);

    view.phase = tui::UsageResetView::Phase::Ready;
    view.outcome = UsageResetOutcome{.result = UsageResetResult::Reset};
    CHECK(render(&view).find("Usage limits reset.") != std::string::npos);
    view.outcome.reset();

    view.retry_pending = true;
    view.retry_label = "Launch reset";
    CHECK(render(&view).find("to retry the last claim (Launch reset)") != std::string::npos);
    view.retry_pending = false;

    view.offers.clear();
    view.phase = tui::UsageResetView::Phase::Ready;
    CHECK(render(&view).find("Usage-Limit Resets") == std::string::npos);
    CHECK(render(nullptr).find("Usage-Limit Resets") == std::string::npos);
}

namespace {

/// A list answer with cards in China Standard Time, as Z.ai sends them.
constexpr std::string_view kZaiCards = R"json({
    "code": 200, "msg": "Operation successful", "success": true,
    "data": {
        "fiveHourResets": [
            {"recordId": 12, "available": true, "expireTime": "2099-03-01 10:00:00"},
            {"recordId": 11, "available": true, "expireTime": "2099-02-01 08:00:00"},
            {"recordId": 13, "available": false, "expireTime": "2099-01-01 00:00:00"},
            {"recordId": 14, "available": true, "expireTime": "2020-01-01 00:00:00"},
            {"recordId": "0x15", "available": true, "expireTime": "2099-01-01 00:00:00"},
            {"recordId": 9007199254740993, "available": true, "expireTime": "2099-01-01 00:00:00"}
        ],
        "weekResets": [
            {"recordId": "22", "available": true, "expireTime": "2099-04-01 00:00:00"},
            {"recordId": 1000000000000000, "available": true, "expireTime": "2099-05-01 00:00:00"}
        ]
    }
})json";

} // namespace

TEST_CASE("Z.ai reset cards: one offer per kind, earliest live card first",
          "[usage_resets][zai]") {
    using core::llm::zai::parse_reset_cards;
    const auto offers = parse_reset_cards(kZaiCards);
    REQUIRE(offers.size() == 2);

    CHECK(offers[0].kind == "FIVE_HOUR");
    CHECK(offers[0].available == 2); // Unavailable, expired and malformed cards drop out.
    CHECK(offers[0].usable_now == 2);
    CHECK(offers[0].claim_id == "11");
    CHECK(offers[0].next_expires_at
          == core::utils::time::parse_timestamp_or_duration("2099-02-01T00:00:00Z"));
    CHECK(offers[0].clears == "5h");

    CHECK(offers[1].kind == "WEEK");
    CHECK(offers[1].available == 2);
    CHECK(offers[1].claim_id == "22");
    CHECK(offers[1].clears == "5h, 7d");

    CHECK(parse_reset_cards(R"({"code":200,"success":true,"data":{"fiveHourResets":[],"weekResets":[]}})")
              .empty());
    CHECK(parse_reset_cards(R"({"code":401,"success":false,"msg":"Invalid key"})").empty());
    CHECK(parse_reset_cards("not json").empty());
}

TEST_CASE("Z.ai card use answers map to outcomes", "[usage_resets][zai]") {
    using core::llm::zai::parse_reset_card_use;
    CHECK(parse_reset_card_use(200, R"({"code":200,"success":true})").result
          == UsageResetResult::Reset);
    const auto refused = parse_reset_card_use(200, R"({"code":500,"success":false,"msg":"Card expired"})");
    CHECK(refused.result == UsageResetResult::Refused);
    CHECK(refused.detail == "Card expired");
    CHECK(parse_reset_card_use(200, "<html>").result == UsageResetResult::Failed);
    CHECK(parse_reset_card_use(200, "{}").result == UsageResetResult::Failed);
    CHECK(parse_reset_card_use(401, "").result == UsageResetResult::Refused);
    CHECK(parse_reset_card_use(502, "").result == UsageResetResult::Failed);

    CHECK(core::llm::zai::reset_card_use_body("WEEK", "22", "req-1")
          == R"({"targetType":"PERSONAL","resetType":"WEEK","recordId":22,"requestId":"req-1"})");
}

TEST_CASE("Z.ai reset cards go only to Z.ai's hosts, with the plan key alone",
          "[usage_resets][zai]") {
    FakeTransport transport;
    const cpr::Header auth{{"Authorization", "Bearer zai-plan-key"},
                           {"x-api-key", "zai-plan-key"},
                           {"anthropic-version", "2023-06-01"}};
    CHECK(core::llm::zai::make_usage_resets("https://api.z.ai.evil.example/api/anthropic",
                                            credentials(auth), transport.bind())
          == nullptr);
    CHECK(core::llm::zai::make_usage_resets("https://example.com/api/anthropic",
                                            credentials(auth), transport.bind())
          == nullptr);
    CHECK(core::llm::zai::make_usage_resets("https://open.bigmodel.cn/api/anthropic",
                                            credentials(auth), transport.bind())
          != nullptr);

    auto resets = core::llm::zai::make_usage_resets("https://api.z.ai/api/anthropic",
                                                    credentials(auth), transport.bind());
    REQUIRE(resets);
    transport.answers = {{.status = 200, .body = std::string(kZaiCards)}};
    const auto offers = resets->read();
    REQUIRE(offers.size() == 2);
    CHECK(offers[1].claim_id == "22");
    REQUIRE(transport.requests.size() == 1);
    CHECK(transport.requests[0].url
          == "https://api.z.ai/api/biz/customer-package-reset/list?targetType=PERSONAL");
    CHECK(header(transport.requests[0].headers, "Authorization") == "Bearer zai-plan-key");
    CHECK(header(transport.requests[0].headers, "x-api-key").empty());

    transport.answers = {{.status = 200, .body = R"({"code":200,"success":true})"}};
    CHECK(resets->redeem(offers[1], "req-1").result == UsageResetResult::Reset);
    REQUIRE(transport.requests.size() == 2);
    CHECK(transport.requests[1].method == "POST");
    CHECK(transport.requests[1].url == "https://api.z.ai/api/biz/customer-package-reset/use");
    CHECK(transport.requests[1].body
          == R"({"targetType":"PERSONAL","resetType":"WEEK","recordId":22,"requestId":"req-1"})");

    // A card the server could not have named is never sent.
    auto forged = offers[0];
    forged.claim_id = "11,\"x\":1";
    CHECK(resets->redeem(forged, "req-2").result == UsageResetResult::Failed);
    CHECK(transport.requests.size() == 2);
}

TEST_CASE("Several kinds of reset are spent with their own number key",
          "[usage_resets][controller][panel]") {
    using Phase = tui::UsageResetView::Phase;
    auto resets = std::make_shared<FakeResets>();
    resets->offers = {
        UsageResetOffer{.kind = "FIVE_HOUR", .available = 2, .usable_now = 2,
                        .label = "5-hour reset card", .claim_id = "11", .clears = "5h"},
        UsageResetOffer{.kind = "WEEK", .available = 1, .usable_now = 1,
                        .label = "Weekly reset card", .claim_id = "22", .clears = "5h, 7d"},
    };
    resets->next = UsageResetOutcome{.result = UsageResetResult::Reset};
    Waker waker;
    tui::UsageResetController controller({.wake_ui = [&] { waker.wake(); }});
    controller.open(resets, "zai-coding");
    REQUIRE(waker.wait_for(1));

    const auto render = [](const tui::UsageResetView& view) {
        auto rows = tui::render_usage_resets_section(view, {});
        auto element = ftxui::vbox(std::move(rows));
        auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(120),
                                            ftxui::Dimension::Fit(element));
        ftxui::Render(screen, element);
        // Styled segments are separated by escape sequences; compare the text.
        std::string plain;
        const std::string styled = screen.ToString();
        for (std::size_t i = 0; i < styled.size(); ++i) {
            if (styled[i] == '\x1b') {
                while (i < styled.size() && styled[i] != 'm') ++i;
            } else {
                plain += styled[i];
            }
        }
        return plain;
    };
    const auto ready = render(controller.view());
    CHECK(ready.find("Press 1 to use one now") != std::string::npos);
    CHECK(ready.find("Press 2 to use one now") != std::string::npos);
    CHECK(ready.find("Weekly reset card · refills 5h, 7d") != std::string::npos);

    // With several kinds, `r` names none of them.
    CHECK_FALSE(controller.handle_event(ftxui::Event::Character('r')));
    CHECK(controller.handle_event(ftxui::Event::Character('2')));
    CHECK(controller.view().phase == Phase::Confirming);
    CHECK(controller.view().selected == 1);
    CHECK(controller.handle_event(ftxui::Event::Character('y')));
    REQUIRE(waker.wait_for(4)); // Redeeming, finished, then the re-read.
    REQUIRE(resets->claim_ids.size() == 1);
    CHECK(resets->claim_ids.front() == "22");
}
