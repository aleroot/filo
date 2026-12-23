#include "core/llm/ClaudeUsageResets.hpp"
#include "core/llm/CodexUsageClient.hpp"
#include "core/llm/KimiUsageResets.hpp"
#include "core/llm/UsageResets.hpp"
#include "core/llm/ZaiUsageResets.hpp"
#include "core/utils/TimeUtils.hpp"
#include "tui/UsageDetailsPanel.hpp"
#include "tui/UsageResetController.hpp"

#include <catch2/catch_test_macros.hpp>
#include <ftxui/component/event.hpp>
#include <ftxui/component/mouse.hpp>
#include <ftxui/dom/elements.hpp>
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
    CHECK_FALSE(all->applicable.has_value());

    const auto none_applicable = parse_reset_credits(
        R"({"rate_limit_reset_credits":{"available_count":1,"applicable_available_count":0}})");
    REQUIRE(none_applicable.has_value());
    CHECK(none_applicable->available == 1);
    CHECK(none_applicable->applicable == 0);
}

TEST_CASE("Codex lists every available credit, the first to expire first",
          "[usage_resets][codex]") {
    using core::llm::codex::reset_credit_offers;
    const auto offers = reset_credit_offers({.available = 3}, kCodexDetails);
    REQUIRE(offers.size() == 3); // The redeemed credit drops out.
    CHECK(offers[0].claim_id == "credit-1");
    CHECK(offers[0].label == "Full reset (Weekly + 5 hr)");
    CHECK(offers[0].expires_at
          == core::utils::time::parse_timestamp_or_duration("2026-07-17T00:00:00Z"));
    CHECK(offers[1].claim_id == "credit-late");
    CHECK(offers[2].claim_id == "credit-forever"); // No expiry waits.
    for (const auto& offer : offers) {
        CHECK(offer.count == 1);
        CHECK(offer.claimable);
        CHECK(offer.note.empty());
    }

    // Without details, one offer stands for every credit; the backend picks.
    const auto counted = reset_credit_offers({.available = 2}, R"({"credits":[]})");
    REQUIRE(counted.size() == 1);
    CHECK(counted[0].count == 2);
    CHECK(counted[0].claim_id.empty());
    CHECK(counted[0].claimable);
    CHECK(reset_credit_offers({.available = 0}, "").empty());

    // A credit the plan does not cover is listed, not offered.
    const auto unsupported = reset_credit_offers({.available = 1}, R"({"credits":[
        {"id":"c1","status":"available","is_supported_by_plan":false}]})");
    REQUIRE(unsupported.size() == 1);
    CHECK_FALSE(unsupported[0].claimable);
    CHECK_FALSE(unsupported[0].note.empty());
}

TEST_CASE("Codex offers its credits even when none counts as applicable",
          "[usage_resets][codex][regression]") {
    // A live Plus account answers {available_count: 1, applicable_available_count: 0}
    // whenever no limit is reached. Codex still offers "Redeem reset" and lets
    // the consume answer decide; Filo showed "0 usable now" and no way to use it.
    const auto offers = core::llm::codex::reset_credit_offers(
        {.available = 1, .applicable = 0}, kCodexDetails);
    REQUIRE_FALSE(offers.empty());
    CHECK(offers[0].claimable);
    CHECK(offers[0].note.find("no limit that needs a reset") != std::string::npos);
    CHECK(tui::usage_reset_totals(offers).claimable == tui::usage_reset_totals(offers).held);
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
    REQUIRE(offers.size() == 3);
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
    CHECK(parse_reset_grants(R"({"five_hour":{"utilization":1}})").empty());

    const auto offers = parse_reset_grants(kClaudeUsage);
    REQUIRE(offers.size() == 1);
    CHECK(offers[0].count == 1);
    CHECK(offers[0].claimable);
    CHECK(offers[0].claim_id == "opus55-launch-promax-20260921");
    CHECK(offers[0].label == "Claude Opus 5.5 launch: one usage-limit reset for Pro and Max");
    CHECK(offers[0].clears == "5h, 7d, 7d incl. extra usage");
    CHECK(offers[0].expires_at
          == core::utils::time::parse_timestamp_or_duration("2026-10-22T16:00:00+00:00"));

    const auto at_limit_only = parse_reset_grants(R"({"cedar_ember":{"eligible":true,
        "grants":[{"id":"g1","resets_left":2,"usable_now":false,"use_requires_limit":true}],
        "next_grant_id":"g1"}})");
    REQUIRE(at_limit_only.size() == 1);
    CHECK(at_limit_only[0].count == 2);
    CHECK_FALSE(at_limit_only[0].claimable);
    CHECK(at_limit_only[0].note == "usable once you hit a limit");

    CHECK(parse_reset_grants(R"({"cedar_ember":{"eligible":false,
        "ineligible_reason":"surface","grants":[]}})").empty());

    const auto cooling = parse_reset_grants(R"({"cedar_ember":{"eligible":true,
        "cooldown_until":"2099-01-01T00:00:00+00:00",
        "grants":[{"id":"g1","resets_left":1,"usable_now":true}],"next_grant_id":"g1"}})");
    REQUIRE(cooling.size() == 1);
    CHECK_FALSE(cooling[0].claimable);
    CHECK(cooling[0].note == "cooling down");

    const auto cooled = parse_reset_grants(R"({"cedar_ember":{"eligible":true,
        "cooldown_until":"2020-01-01T00:00:00+00:00",
        "grants":[{"id":"g1","resets_left":1,"usable_now":true}],"next_grant_id":"g1"}})");
    REQUIRE(cooled.size() == 1);
    CHECK(cooled[0].claimable);

    // Every grant is listed, next_grant_id first; only it can be claimed.
    const auto queued = parse_reset_grants(R"({"cedar_ember":{"eligible":true,
        "grants":[{"id":"g2","resets_left":1,"usable_now":true},
                  {"id":"g1","resets_left":1,"usable_now":true}],
        "next_grant_id":"g1"}})");
    REQUIRE(queued.size() == 2);
    CHECK(queued[0].claim_id == "g1");
    CHECK(queued[0].claimable);
    CHECK(queued[1].claim_id == "g2");
    CHECK_FALSE(queued[1].claimable);
    CHECK(queued[1].note == "Claude spends another grant first");

    const auto paused_next = parse_reset_grants(R"({"cedar_ember":{"eligible":true,
        "grants":[{"id":"g2","resets_left":1,"usable_now":true},
                  {"id":"g1","resets_left":1,"usable_now":true,"paused":true}],
        "next_grant_id":"g1"}})");
    REQUIRE(paused_next.size() == 2);
    CHECK(paused_next[0].claim_id == "g1");
    CHECK(paused_next[0].note == "paused");
    CHECK(tui::usage_reset_totals(paused_next).held == 2);
    CHECK(tui::usage_reset_totals(paused_next).claimable == 0);

    // A next_grant_id with no resets left is never swapped for another grant.
    const auto gone_next = parse_reset_grants(R"({"cedar_ember":{"eligible":true,
        "grants":[{"id":"g2","resets_left":1,"usable_now":true}],"next_grant_id":"g1"}})");
    REQUIRE(gone_next.size() == 1);
    CHECK_FALSE(gone_next[0].claimable);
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
    resets->offers = {UsageResetOffer{.claim_id = "g1"}};
    Waker waker;
    tui::UsageResetController controller({.wake_ui = [&] { waker.wake(); }});

    controller.open(resets, "claude");
    REQUIRE(waker.wait_for(1));
    CHECK(controller.view().phase == Phase::Ready);
    CHECK_FALSE(controller.view().expanded);
    CHECK(resets->reads == 1);

    // A second look within a minute does not read again.
    controller.open(resets, "claude");
    CHECK(resets->reads == 1);

    // `r` discloses the list; Enter on a reset opens the dialog on "Cancel".
    CHECK_FALSE(controller.handle_event(ftxui::Event::Character('y')));
    CHECK(controller.handle_event(ftxui::Event::Character('r')));
    CHECK(controller.view().expanded);
    CHECK(controller.handle_event(ftxui::Event::Return));
    CHECK(controller.view().phase == Phase::Confirming);
    CHECK(controller.view().pending.claim_id == "g1");
    CHECK_FALSE(controller.view().confirm_focused);
    // The dialog takes every event: `q` does not reach the popover.
    CHECK(controller.handle_event(ftxui::Event::Character('q')));
    CHECK(controller.view().phase == Phase::Confirming);
    CHECK(controller.handle_event(ftxui::Event::Escape));
    CHECK(controller.view().phase == Phase::Ready);
    // Enter, Enter cancels: the focus starts on "Cancel".
    CHECK(controller.handle_event(ftxui::Event::Return));
    CHECK(controller.handle_event(ftxui::Event::Return));
    CHECK(controller.view().phase == Phase::Ready);
    CHECK(resets->request_ids.empty());

    // A claim that got no answer keeps its key for the retry.
    resets->next = UsageResetOutcome{.detail = "timeout"};
    CHECK(controller.handle_event(ftxui::Event::Return));
    CHECK(controller.handle_event(ftxui::Event::ArrowRight));
    CHECK(controller.view().confirm_focused);
    CHECK(controller.handle_event(ftxui::Event::Return));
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
    CHECK(controller.handle_event(ftxui::Event::Return)); // Retry, even with the list closed.
    CHECK(controller.view().phase == Phase::Confirming);
    CHECK(controller.view().pending.claim_id == "g1");
    CHECK(controller.handle_event(ftxui::Event::Character('y')));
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

namespace {

/// The text of @p element drawn @p width cells wide, styles stripped.
std::string render_plain(ftxui::Element element, int width = 140) {
    // Fit is capped at the terminal's height, which a test run may not have.
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(width), ftxui::Dimension::Fixed(80));
    ftxui::Render(screen, element);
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
}

bool contains(const std::string& haystack, std::string_view needle) {
    return haystack.find(needle) != std::string::npos;
}

} // namespace

TEST_CASE("The usage popover discloses each reset, with a button and a confirmation dialog",
          "[usage_resets][panel]") {
    using Phase = tui::UsageResetView::Phase;
    const UsageResetOffer launch{.claim_id = "g1", .label = "Launch reset", .count = 2,
                                 .clears = "5h, 7d"};
    tui::UsageResetView view{.phase = Phase::Ready, .offers = {launch}};
    const auto render = [](const tui::UsageResetView* resets) {
        core::llm::protocols::RateLimitInfo info;
        info.usage_windows.push_back({"5h", 0.4f});
        return render_plain(tui::render_usage_details_panel(
            info, "Claude", "claude-opus-5", "", true, {}, 0.0, 80, 0.0, resets));
    };

    // Collapsed: a heading that counts them.
    const auto collapsed = render(&view);
    CHECK(contains(collapsed, "▸ Usage-Limit Resets: 2 available"));
    CHECK(contains(collapsed, "r show"));
    CHECK_FALSE(contains(collapsed, "Launch reset"));

    // Disclosed: every reset on its own row, each with its button.
    view.expanded = true;
    view.offers.push_back({.claim_id = "g2", .label = "Later reset", .claimable = false,
                           .note = "Claude spends another grant first"});
    const auto listed = render(&view);
    CHECK(contains(listed, "▾ Usage-Limit Resets: 3 available · 2 usable now"));
    CHECK(contains(listed, "❯ Launch reset ×2 · refills 5h, 7d"));
    CHECK(contains(listed, "[ Use ]"));
    CHECK(contains(listed, "Later reset · not usable now: Claude spends another grant first"));
    CHECK(contains(listed, "↑↓ choose"));
    view.offers.pop_back();

    // The dialog names the reset and how used the limits are, on "Cancel".
    view.phase = Phase::Confirming;
    view.pending = launch;
    view.pending.note = "OpenAI reports no limit that needs a reset right now.";
    const auto confirming = render(&view);
    CHECK(contains(confirming, "Use this reset?"));
    CHECK(contains(confirming, "Refills 5h, 7d"));
    CHECK(contains(confirming, "most-used limit is at 40%"));
    CHECK(contains(confirming, "no limit that needs a reset"));
    CHECK(contains(confirming, "cannot be given back"));
    CHECK(contains(confirming, "[ Use reset ]"));
    CHECK(contains(confirming, "[ Cancel ]"));
    CHECK_FALSE(contains(confirming, "[ Use ]")); // The list makes room for the dialog.

    view.phase = Phase::Redeeming;
    CHECK(contains(render(&view), "Using the reset…"));

    // A re-read that empties the list leaves an open dialog on screen.
    view.phase = Phase::Confirming;
    view.offers.clear();
    CHECK(contains(render(&view), "[ Use reset ]"));
    view.offers = {launch};

    view.phase = Phase::Ready;
    view.outcome = UsageResetOutcome{.result = UsageResetResult::Reset};
    CHECK(contains(render(&view), "Usage limits reset."));
    view.outcome.reset();

    view.retry_pending = true;
    view.retry_label = "Launch reset";
    const auto retry = render(&view);
    CHECK(contains(retry, "The last claim (Launch reset) got no answer"));
    CHECK(contains(retry, "[ Retry ]"));
    CHECK_FALSE(contains(retry, "[ Use ]")); // Only the retry is offered.
    view.retry_pending = false;

    view.offers.clear();
    CHECK_FALSE(contains(render(&view), "Usage-Limit Resets"));
    CHECK_FALSE(contains(render(nullptr), "Usage-Limit Resets"));
}

TEST_CASE("Resets are claimed with the mouse: disclose, Use, then the dialog's buttons",
          "[usage_resets][controller][panel]") {
    using Phase = tui::UsageResetView::Phase;
    auto resets = std::make_shared<FakeResets>();
    resets->offers = {
        UsageResetOffer{.kind = "FIVE_HOUR", .claim_id = "11", .label = "5-hour reset card",
                        .clears = "5h"},
        UsageResetOffer{.kind = "FIVE_HOUR", .claim_id = "12", .label = "5-hour reset card",
                        .clears = "5h"},
        UsageResetOffer{.kind = "WEEK", .claim_id = "22", .label = "Weekly reset card",
                        .clears = "5h, 7d"},
    };
    resets->next = UsageResetOutcome{.result = UsageResetResult::Reset};
    Waker waker;
    tui::UsageResetController controller({.wake_ui = [&] { waker.wake(); }});
    controller.open(resets, "zai-coding");
    REQUIRE(waker.wait_for(1));

    // Draws the section the way the popover does, filling the hitboxes.
    const auto draw = [&] {
        return render_plain(ftxui::vbox(tui::render_usage_resets_section(
                                controller.view(), {}, &controller.hitboxes())),
                            120);
    };
    const auto click = [&](const ftxui::Box& box) {
        REQUIRE(box.x_min <= box.x_max);
        return controller.handle_event(ftxui::Event::Mouse(
            "", ftxui::Mouse{.button = ftxui::Mouse::Left, .motion = ftxui::Mouse::Pressed,
                             .x = box.x_min, .y = box.y_min}));
    };

    CHECK(contains(draw(), "3 available"));
    CHECK(controller.hitboxes().use[2].x_min > controller.hitboxes().use[2].x_max); // Hidden.
    CHECK(click(controller.hitboxes().heading));
    CHECK(controller.view().expanded);

    const auto listed = draw();
    CHECK(contains(listed, "Weekly reset card · refills 5h, 7d"));
    // A click elsewhere is not the section's.
    CHECK_FALSE(controller.handle_event(ftxui::Event::Mouse(
        "", ftxui::Mouse{.button = ftxui::Mouse::Left, .motion = ftxui::Mouse::Pressed,
                         .x = 0, .y = 500})));

    // The third reset's own button opens the dialog for that reset.
    CHECK(click(controller.hitboxes().use[2]));
    CHECK(controller.view().phase == Phase::Confirming);
    CHECK(controller.view().selected == 2);
    CHECK(controller.view().pending.claim_id == "22");

    static_cast<void>(draw());
    CHECK(click(controller.hitboxes().cancel));
    CHECK(controller.view().phase == Phase::Ready);
    CHECK(resets->claim_ids.empty());

    // Arrow keys pick another; its button spends that one.
    CHECK(controller.handle_event(ftxui::Event::ArrowUp));
    CHECK(controller.view().selected == 1);
    static_cast<void>(draw());
    CHECK(click(controller.hitboxes().use[1]));
    static_cast<void>(draw());
    CHECK(click(controller.hitboxes().confirm));
    REQUIRE(waker.wait_for(4)); // Redeeming, finished, then the re-read.
    REQUIRE(resets->claim_ids.size() == 1);
    CHECK(resets->claim_ids.front() == "12");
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

TEST_CASE("Z.ai reset cards: one offer per live card, 5-hour first, earliest first",
          "[usage_resets][zai]") {
    using core::llm::zai::parse_reset_cards;
    const auto offers = parse_reset_cards(kZaiCards);
    // Unavailable, expired and malformed cards drop out.
    REQUIRE(offers.size() == 4);

    CHECK(offers[0].kind == "FIVE_HOUR");
    CHECK(offers[0].claim_id == "11");
    CHECK(offers[0].expires_at
          == core::utils::time::parse_timestamp_or_duration("2099-02-01T00:00:00Z"));
    CHECK(offers[0].clears == "5h");
    CHECK(offers[0].label == "5-hour reset card");
    CHECK(offers[1].kind == "FIVE_HOUR");
    CHECK(offers[1].claim_id == "12");

    CHECK(offers[2].kind == "WEEK");
    CHECK(offers[2].claim_id == "22");
    CHECK(offers[2].clears == "5h, 7d");
    CHECK(offers[3].claim_id == "1000000000000000");
    for (const auto& offer : offers) {
        CHECK(offer.count == 1);
        CHECK(offer.claimable);
    }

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
    REQUIRE(offers.size() == 4);
    CHECK(offers[2].claim_id == "22");
    REQUIRE(transport.requests.size() == 1);
    CHECK(transport.requests[0].url
          == "https://api.z.ai/api/biz/customer-package-reset/list?targetType=PERSONAL");
    CHECK(header(transport.requests[0].headers, "Authorization") == "Bearer zai-plan-key");
    CHECK(header(transport.requests[0].headers, "x-api-key").empty());

    transport.answers = {{.status = 200, .body = R"({"code":200,"success":true})"}};
    CHECK(resets->redeem(offers[2], "req-1").result == UsageResetResult::Reset);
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

namespace {

constexpr std::string_view kKimiCards = R"json({
    "available_cards": [
        {"id": "card-late", "card_name": "50% reset card", "status": "available",
         "expired_at": "2099-03-01T00:00:00Z"},
        {"id": "card-early", "card_name": "100% reset card", "status": "available",
         "expired_at": "2099-02-01T00:00:00Z"},
        {"id": "card-gone", "card_name": "Old card", "status": "available",
         "expired_at": "2020-01-01T00:00:00Z"},
        {"id": "card/../x", "card_name": "Forged", "status": "available",
         "expired_at": "2099-01-01T00:00:00Z"},
        {"id": "card-used", "card_name": "Spent", "status": "used",
         "expired_at": "2099-01-01T00:00:00Z"}
    ],
    "history_cards": [
        {"id": "card-h", "card_name": "Spent", "status": "used", "expired_at": "2099-01-01T00:00:00Z"}
    ]
})json";

} // namespace

TEST_CASE("Kimi reset cards: one offer per live card, the first to expire first",
          "[usage_resets][kimi]") {
    using core::llm::kimi::parse_reset_cards;
    const auto offers = parse_reset_cards(kKimiCards);
    // Expired, used and ids unfit for a URL path drop out.
    REQUIRE(offers.size() == 2);
    CHECK(offers[0].claim_id == "card-early");
    CHECK(offers[0].label == "100% reset card");
    CHECK(offers[0].expires_at
          == core::utils::time::parse_timestamp_or_duration("2099-02-01T00:00:00Z"));
    CHECK(offers[0].clears == "5h, a share of the monthly quota");
    CHECK(offers[1].claim_id == "card-late");
    for (const auto& offer : offers) {
        CHECK(offer.count == 1);
        CHECK(offer.claimable);
    }
    CHECK(parse_reset_cards(R"({"available_cards":[],"history_cards":[]})").empty());
    CHECK(parse_reset_cards("not json").empty());
}

TEST_CASE("Kimi eligibility and use answers map to outcomes", "[usage_resets][kimi]") {
    using namespace core::llm::kimi;
    CHECK_FALSE(parse_card_eligibility(200, R"({"usable":true,"reason":"none"})").has_value());
    CHECK(parse_card_eligibility(200, R"({"usable":false,"reason":"not_paid_member"})")->result
          == UsageResetResult::Ineligible);
    CHECK(parse_card_eligibility(200, R"({"usable":false,"reason":"no_quota_used"})")->result
          == UsageResetResult::NothingToReset);
    CHECK(parse_card_eligibility(200, R"({"usable":false,"reason":"card_used"})")->result
          == UsageResetResult::Refused);
    CHECK(parse_card_eligibility(200, R"({"usable":false,"reason":"processing"})")->result
          == UsageResetResult::Failed);
    CHECK(parse_card_eligibility(200, "<html>")->result == UsageResetResult::Failed);
    const auto business = parse_card_eligibility(
        400, R"({"error":{"code":"REASON_QUOTA_RESET_NOT_PAID_MEMBER","message":"Upgrade first"}})");
    CHECK(business->result == UsageResetResult::Ineligible);
    CHECK(business->detail == "Upgrade first");
    CHECK(parse_card_eligibility(502, "")->result == UsageResetResult::Failed);

    CHECK(parse_card_clears(R"({"usable":true,"reset_code_5h":true,"reset_code_7d":true})")
          == "5h, 7d, a share of the monthly quota");
    CHECK(parse_card_clears(R"({"usable":true})").empty());

    CHECK(parse_card_use(200, R"({"card":{"id":"c"},"quota_refreshed":false})").result
          == UsageResetResult::Reset);
    CHECK(parse_card_use(200, R"({"card":{"id":"c"},"quota_refreshed":true})").result
          == UsageResetResult::NothingToReset);
    // A 200 without the card leaves the claim open.
    CHECK(parse_card_use(200, "{}").result == UsageResetResult::Failed);
    const auto expired =
        parse_card_use(409, R"({"code":"REASON_QUOTA_RESET_CARD_EXPIRED","message":"Card expired"})");
    CHECK(expired.result == UsageResetResult::Refused);
    CHECK(expired.detail == "Card expired");
    CHECK(parse_card_use(503, "").result == UsageResetResult::Failed);
}

TEST_CASE("Kimi reset cards go only to Kimi Code, checked before every spend",
          "[usage_resets][kimi]") {
    FakeTransport transport;
    const cpr::Header auth{{"Authorization", "Bearer kimi-oauth"},
                           {"X-Msh-Platform", "kimi_code_cli"},
                           {"Content-Type", "application/json"}};
    using core::llm::kimi::make_usage_resets;
    CHECK(make_usage_resets("https://api.moonshot.ai/v1", credentials(auth), transport.bind())
          == nullptr);
    CHECK(make_usage_resets("https://api.kimi.ai.evil.example/coding/v1", credentials(auth),
                            transport.bind())
          == nullptr);
    CHECK(make_usage_resets("https://api.kimi.ai/coding/v1", credentials({{"x-api-key", "k"}}),
                            transport.bind())
              ->read()
              .empty());
    CHECK(transport.requests.empty()); // No bearer token, no request.

    auto resets = make_usage_resets("https://api.kimi.com/coding/v1/", credentials(auth),
                                    transport.bind());
    REQUIRE(resets);
    transport.answers = {
        {.status = 200, .body = std::string(kKimiCards)},
        {.status = 200, .body = R"({"usable":true,"reason":"none","reset_code_5h":true})"}};
    const auto offers = resets->read();
    REQUIRE(offers.size() == 2);
    CHECK(offers[0].clears == "5h, a share of the monthly quota");
    REQUIRE(transport.requests.size() == 2);
    CHECK(transport.requests[0].url == "https://api.kimi.com/coding/v1/quota-reset-cards");
    CHECK(transport.requests[1].url
          == "https://api.kimi.com/coding/v1/quota-reset-cards/card-early/eligibility");
    CHECK(header(transport.requests[0].headers, "Authorization") == "Bearer kimi-oauth");
    CHECK(header(transport.requests[0].headers, "X-Msh-Platform") == "kimi_code_cli");
    CHECK(header(transport.requests[0].headers, "Content-Type").empty());

    // Spending checks the card first, then posts `use` with no body.
    transport.answers = {{.status = 200, .body = R"({"usable":true})"},
                         {.status = 200, .body = R"({"card":{"id":"card-early","status":"used"}})"}};
    CHECK(resets->redeem(offers[0], "req-1").result == UsageResetResult::Reset);
    REQUIRE(transport.requests.size() == 4);
    CHECK(transport.requests[3].method == "POST");
    CHECK(transport.requests[3].url
          == "https://api.kimi.com/coding/v1/quota-reset-cards/card-early/use");
    CHECK(transport.requests[3].body.empty());

    // A card an earlier attempt spent is not spent again.
    transport.answers = {{.status = 200, .body = R"({"usable":false,"reason":"card_used"})"}};
    CHECK(resets->redeem(offers[0], "req-1").result == UsageResetResult::Refused);
    CHECK(transport.requests.size() == 5);

    // A plan that cannot use cards lists them, but offers none.
    transport.answers = {
        {.status = 200, .body = std::string(kKimiCards)},
        {.status = 200, .body = R"({"usable":false,"reason":"not_paid_member"})"}};
    const auto locked = resets->read();
    REQUIRE(locked.size() == 2);
    for (const auto& offer : locked) {
        CHECK_FALSE(offer.claimable);
        CHECK(offer.note == "the current plan cannot use reset cards");
    }

    // A card the server could not have named is never sent.
    auto forged = offers[0];
    forged.claim_id = "../usages";
    const auto before = transport.requests.size();
    CHECK(resets->redeem(forged, "req-2").result == UsageResetResult::Failed);
    CHECK(transport.requests.size() == before);
}
