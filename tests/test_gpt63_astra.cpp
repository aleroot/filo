#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/auth/CodexClientIdentity.hpp"
#include "core/llm/CodexRateCard.hpp"
#include "core/llm/HttpLLMProvider.hpp"
#include "core/llm/ModelCatalogProvider.hpp"
#include "core/llm/ModelRegistry.hpp"
#include "core/llm/Models.hpp"
#include "core/llm/ReasoningEffortResolution.hpp"
#include "core/llm/protocols/CodexPersistentMode.hpp"
#include "core/llm/protocols/OpenAIResponsesProtocol.hpp"

#include <cpr/cpr.h>

#include <chrono>
#include <regex>

using namespace core::llm;
using namespace core::llm::protocols;
using Catch::Matchers::ContainsSubstring;

namespace {

[[nodiscard]] HttpLLMProvider codex_provider() {
    // No provider name: no catalog discovery, so the curated card and the
    // bundled GPT-6.3 row stand in for the live catalog.
    return HttpLLMProvider("https://chatgpt.com/backend-api/codex", nullptr, "gpt-6.3-astra",
                           std::make_unique<CodexResponsesProtocol>(),
                           core::config::ApiType::OpenAI, "", {}, {}, {}, {}, {}, "");
}

[[nodiscard]] const ContinuationItem* find_kind(const std::vector<ContinuationItem>& items,
                                                std::string_view kind) {
    for (const auto& item : items) {
        if (item.kind == kind) return &item;
    }
    return nullptr;
}

} // namespace

TEST_CASE("GPT-6.3 Astra has a curated card matching codex-rs and the API page",
          "[gpt63][registry]") {
    const auto info = ModelRegistry::instance().lookup("gpt-6.3-astra");
    REQUIRE(info != nullptr);
    CHECK(info->context_window == 272'000);
    CHECK(info->max_context_window == 872'000);
    CHECK(info->max_output_tokens == 128'000);
    CHECK(info->knowledge_cutoff == "2026-05-18");
    CHECK(info->reasoning.catalog_default_effort == "low");
    CHECK(info->supports(ModelCapability::AudioInput));
    CHECK(info->supports(ModelCapability::Vision));
    CHECK(info->reasoning.effort.supports(ReasoningCapability::PersistentEffort));
    CHECK(info->reasoning.effort.supports(ReasoningCapability::UltraEffort));
    CHECK(info->reasoning.supported_efforts
          == std::vector<std::string>{"low", "medium", "high", "xhigh", "max", "ultra",
                                      "persistent"});
    CHECK(info->pricing.input_per_mtok == 8.0);
    CHECK(info->pricing.output_per_mtok == 40.0);
    CHECK(info->pricing.cached_input_per_mtok == 0.40);
    CHECK(info->pricing.prompt_caching_write_per_mtok == 10.0);
    REQUIRE(info->pricing.long_context.has_value());
    CHECK(info->pricing.long_context->threshold == 272'000);
    CHECK(info->pricing.long_context->input == 16.0);
    CHECK(info->pricing.long_context->output == 60.0);

    const auto alias = ModelRegistry::instance().lookup("gpt-6.3");
    REQUIRE(alias != nullptr);
    CHECK(alias->canonical_id == "gpt-6.3-astra");
    // codex-rs models.json gpt-6.3-astra experimental_supported_tools.
    CHECK(info->experimental_supported_tools == std::vector<std::string>{
        "request_user_input_async", "send_message_to_user_async", "clock",
        "literature_search_query", "multi_agent_v2_in_code_mode"});

    // The 6.2 cards do not offer the mode.
    const auto sol = ModelRegistry::instance().lookup("gpt-6.2-sol");
    REQUIRE(sol != nullptr);
    CHECK_FALSE(sol->reasoning.effort.supports(ReasoningCapability::PersistentEffort));
    CHECK_FALSE(sol->supports(ModelCapability::AudioInput));
}

TEST_CASE("GPT-6.3 Astra is priced and identified for the ChatGPT backend",
          "[gpt63][pricing]") {
    // codex-rs gates gpt-6.3-astra on minimal_client_version 0.177.0.
    CHECK(core::auth::codex_cli::kClientVersion == "0.177.4");

    const auto credits = codex_standard_credit_rates("gpt-6.3-astra");
    REQUIRE(credits.has_value());
    CHECK(credits->input == 200.0);
    CHECK(credits->cached_input == 10.0);
    CHECK(credits->output == 1000.0);
    CHECK(codex_included_usage_multiplier("gpt-6.3-astra", "priority") == 2.0);
}

TEST_CASE("The persistent effort is a selection, not a reasoning level",
          "[gpt63][effort][persistent]") {
    CHECK(parse_effort_selection("Persistent") == "persistent");
    CHECK(parse_effort_selection(" persistent ") == "persistent");
    CHECK_THAT(selectable_effort_levels(), ContainsSubstring("persistent"));

    const auto offered = resolve_reasoning_effort(
        "persistent", ReasoningCapability::Effort | ReasoningCapability::PersistentEffort);
    CHECK(offered.effective == "persistent");
    CHECK(offered.kind == ReasoningEffortResolutionKind::Exact);

    const auto elsewhere = resolve_reasoning_effort(
        "persistent", ReasoningCapabilities{ReasoningCapability::Effort});
    CHECK(elsewhere.kind == ReasoningEffortResolutionKind::UnsupportedProviderDefault);
}

TEST_CASE("A conversation started from another never inherits persistent mode",
          "[gpt63][effort][persistent]") {
    // codex-rs #67983: the model's default, else medium.
    CHECK_FALSE(effort_instead_of_persistent("high", "low").has_value());
    CHECK_FALSE(effort_instead_of_persistent("", "low").has_value());
    CHECK(effort_instead_of_persistent("persistent", "low") == "low");
    CHECK(effort_instead_of_persistent("Persistent", "") == "medium");
    CHECK(effort_instead_of_persistent("persistent", "persistent") == "medium");

    auto provider = codex_provider();
    // Inherited levels, and auto, pass through.
    CHECK(spawned_conversation_effort(provider, "gpt-6.3-astra", "xhigh") == "xhigh");
    CHECK(spawned_conversation_effort(provider, "gpt-6.3-astra", "").empty());
    // Persistent, named or configured, becomes the catalog default.
    CHECK(spawned_conversation_effort(provider, "gpt-6.3-astra", "persistent") == "low");
    provider.set_configured_effort("persistent");
    CHECK(spawned_conversation_effort(provider, "gpt-6.3-astra", "") == "low");
    CHECK(spawned_conversation_effort(provider, "gpt-6.3-astra", "high") == "high");
}

TEST_CASE("Codex sends persistent as effort disabled with codex-rs developer guidance",
          "[gpt63][codex][persistent]") {
    auto provider = codex_provider();
    ChatRequest req;
    req.model = "gpt-6.3-astra";
    req.effort = "persistent";
    req.transport_turn_id = "conversation:1";

    const auto before = std::chrono::system_clock::now();
    const auto items = provider.conversation_control_items(req);

    // codex-rs ModelInfo::resolve_reasoning_effort: Persistent -> "disabled".
    const auto* update = find_kind(items, kReasoningEffortContinuationKind);
    REQUIRE(update != nullptr);
    CHECK(update->payload == R"({"type":"configuration_update","reasoning":{"effort":"disabled"}})");

    const auto* mode = find_kind(items, kPersistentModeContinuationKind);
    REQUIRE(mode != nullptr);
    CHECK_FALSE(mode->retraction);
    CHECK_THAT(mode->payload,
               ContainsSubstring(R"({"type":"message","role":"developer","content":[{"type":"input_text","text":"<persistent_mode>\n## Overview)"));
    CHECK_THAT(mode->payload, ContainsSubstring(R"(\n</persistent_mode>"}]})"));
    // Filo has no `update_up_next`: that paragraph is left out.
    CHECK_FALSE(mode->payload.contains("update_up_next"));
    CHECK_THAT(mode->payload, ContainsSubstring("functions.send_message_to_user_async"));

    const auto* budget = find_kind(items, kPersistentBudgetContinuationKind);
    REQUIRE(budget != nullptr);
    CHECK_THAT(budget->payload,
               ContainsSubstring(R"(<developer_instructions># Instructions\n\nBe extremely persistent.)"));
    std::smatch match;
    const std::regex deadline(R"(The task deadline is (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) UTC\.)");
    REQUIRE(std::regex_search(budget->payload, match, deadline));
    // 24 hours from the turn's first request; the format sorts by time.
    const auto after = std::chrono::system_clock::now();
    const auto found = match[1].str() + " UTC";
    CHECK(found >= codex_persistent::format_deadline(before + std::chrono::hours(24)));
    CHECK(found <= codex_persistent::format_deadline(after + std::chrono::hours(24)));

    // The same turn asks again: the same items, so nothing new is recorded.
    const auto again = provider.conversation_control_items(req);
    REQUIRE(find_kind(again, kPersistentBudgetContinuationKind) != nullptr);
    CHECK(find_kind(again, kPersistentBudgetContinuationKind)->payload == budget->payload);

    // A delegated worker gets the mode, never a budget of its own.
    ChatRequest worker = req;
    worker.subagent_label = "general";
    const auto worker_items = provider.conversation_control_items(worker);
    CHECK(find_kind(worker_items, kPersistentModeContinuationKind) != nullptr);
    CHECK(find_kind(worker_items, kPersistentBudgetContinuationKind) == nullptr);
}

TEST_CASE("Codex retires persistent guidance only for a model that offers it",
          "[gpt63][codex][persistent]") {
    auto provider = codex_provider();
    ChatRequest req;
    req.model = "gpt-6.3-astra";
    req.effort = "high";
    req.transport_turn_id = "conversation:2";
    const auto items = provider.conversation_control_items(req);
    const auto* mode = find_kind(items, kPersistentModeContinuationKind);
    REQUIRE(mode != nullptr);
    CHECK(mode->retraction);
    CHECK_THAT(mode->payload,
               ContainsSubstring("The previously provided persistent-mode instructions no longer apply."));
    const auto* budget = find_kind(items, kPersistentBudgetContinuationKind);
    REQUIRE(budget != nullptr);
    CHECK(budget->retraction);
    CHECK_THAT(budget->payload,
               ContainsSubstring("The previous reasoning budget and deadline no longer apply."));

    // GPT-6.2 never had the mode: only its effort update.
    req.model = "gpt-6.2-sol";
    const auto sol = provider.conversation_control_items(req);
    REQUIRE(sol.size() == 1);
    CHECK(sol[0].kind == kReasoningEffortContinuationKind);

    // Persistent on a model without it runs that model's default effort.
    req.effort = "persistent";
    const auto fallback = provider.conversation_control_items(req);
    REQUIRE(fallback.size() == 1);
    CHECK(fallback[0].payload == R"({"type":"configuration_update","reasoning":{"effort":"low"}})");
}

TEST_CASE("Codex request body carries disabled effort and the persistent items",
          "[gpt63][codex][persistent]") {
    CodexResponsesProtocol protocol;
    ChatRequest req;
    req.model = "gpt-6.3-astra";
    req.effort = "persistent";
    req.transport_turn_id = "conversation:3";
    const auto items = protocol.conversation_control_items(req);
    Message user{.role = "user", .content = "Make the renderer faster."};
    user.continuation_items = items;
    req.messages = {user};
    protocol.prepare_request(req);
    const auto body = protocol.serialize(req);
    CHECK_THAT(body, ContainsSubstring(R"("effort":"disabled")"));
    CHECK_THAT(body, ContainsSubstring(R"(<persistent_mode>)"));
    CHECK_THAT(body, ContainsSubstring(R"(The task deadline is )"));
    // The developer items follow the user message they ride on.
    CHECK(body.find("Make the renderer faster.") < body.find("<persistent_mode>"));
    CHECK_FALSE(body.contains("experimental"));
}

TEST_CASE("The public API runs persistent with a deadline and the hosted clock",
          "[gpt63][openai][persistent]") {
    OfficialOpenAIResponsesProtocol protocol(true);
    ChatRequest req;
    req.model = "gpt-6.3-astra";
    req.effort = "persistent";
    req.messages = {Message{.role = "user", .content = "Schedule the season."}};
    const auto body = protocol.serialize(req);
    CHECK_THAT(body, ContainsSubstring(R"("reasoning":{"experimental":{"persistent":{"deadline":"24h"}})"));
    CHECK_FALSE(body.contains(R"("effort")"));
    CHECK_THAT(body, ContainsSubstring(R"({"type":"clock"})"));

    // Any other effort is a plain level, without the clock.
    req.effort = "high";
    const auto plain = protocol.serialize(req);
    CHECK_THAT(plain, ContainsSubstring(R"("effort":"high")"));
    CHECK_FALSE(plain.contains(R"({"type":"clock"})"));
    CHECK_FALSE(plain.contains("experimental"));
}

TEST_CASE("Persistent-reasoning timing items are kept and replayed in order",
          "[gpt63][openai][persistent]") {
    OfficialOpenAIResponsesProtocol protocol(true);
    const auto parsed = protocol.parse_event(
        R"({"type":"response.output_item.done","item":{"type":"reasoning_deadline","id":"rd_1","deadline":"2026-12-08T14:00:00Z","reason":"activated"}})");
    REQUIRE(parsed.chunks.size() == 1);
    REQUIRE(parsed.chunks[0].continuation_items.size() == 1);
    const auto timing = parsed.chunks[0].continuation_items[0];
    CHECK(timing.kind == "server_item");
    CHECK_THAT(timing.payload, ContainsSubstring(R"("type":"reasoning_deadline")"));

    Message assistant{.role = "assistant", .content = "Done."};
    assistant.continuation_items = {
        timing,
        ContinuationItem{.provider = "openai",
                         .kind = "assistant_content",
                         .payload = R"({"type":"message","role":"assistant","content":[{"type":"output_text","text":"Done."}]})"},
    };
    ChatRequest req;
    req.model = "gpt-6.3-astra";
    req.effort = "persistent";
    req.messages = {Message{.role = "user", .content = "Go."}, assistant,
                    Message{.role = "user", .content = "Next."}};
    const auto body = protocol.serialize(req);
    const auto at_timing = body.find(R"("type":"reasoning_deadline")");
    REQUIRE(at_timing != std::string::npos);
    CHECK(at_timing < body.find("Done."));
    CHECK(body.find("Go.") < at_timing);
}

TEST_CASE("The Codex catalog's persistent mode reaches the model card",
          "[gpt63][model-catalog][persistent]") {
    CodexModelCatalogProvider provider;
    const auto result = provider.parse_models_response(R"({"models":[{
        "slug":"gpt-6.3-astra","display_name":"GPT-6.3-Astra","visibility":"list",
        "input_modalities":["text","image","audio"],
        "default_reasoning_level":"low",
        "supported_reasoning_levels":[{"effort":"low"},{"effort":"max"},{"effort":"ultra"},{"effort":"persistent"}],
        "model_messages":{
            "persistent_instructions":"Keep going.",
            "persistent_turn_budget":{"instructions":"Use the budget.","deadline_template":"Due {{ deadline }}.","budget_seconds":3600,"refresh_interval_seconds":600}
        }
    },{
        "slug":"gpt-6.2-sol","visibility":"list",
        "supported_reasoning_levels":[{"effort":"low"}]
    }]})");
    REQUIRE(result.ok());
    REQUIRE(result.models.size() == 2);
    const auto& astra = result.models[0];
    CHECK(astra.supports(ModelCapability::AudioInput));
    CHECK(astra.reasoning.effort.supports(ReasoningCapability::PersistentEffort));
    REQUIRE(astra.reasoning.persistent.has_value());
    CHECK(astra.reasoning.persistent->instructions == "Keep going.");
    REQUIRE(astra.reasoning.persistent->turn_budget.has_value());
    CHECK(astra.reasoning.persistent->turn_budget->budget_seconds == 3600);
    CHECK(astra.reasoning.persistent->turn_budget->refresh_interval_seconds == 600);
    CHECK_FALSE(result.models[1].reasoning.persistent.has_value());

    // The catalog's texts replace the bundled ones on the wire.
    CodexResponsesProtocol protocol;
    ChatRequest req;
    req.model = "gpt-6.3-astra";
    req.effort = "persistent";
    req.transport_turn_id = "conversation:4";
    req.catalog_reasoning = astra.reasoning;
    const auto items = protocol.conversation_control_items(req);
    const auto* mode = find_kind(items, kPersistentModeContinuationKind);
    REQUIRE(mode != nullptr);
    CHECK_THAT(mode->payload, ContainsSubstring(R"(<persistent_mode>\nKeep going.\n</persistent_mode>)"));
    const auto* budget = find_kind(items, kPersistentBudgetContinuationKind);
    REQUIRE(budget != nullptr);
    CHECK_THAT(budget->payload,
               ContainsSubstring(R"(<developer_instructions>Use the budget.</developer_instructions>\n\nDue )"));
}

TEST_CASE("A persistent turn budget renews after its refresh interval",
          "[gpt63][codex][persistent]") {
    PersistentEffortProfile::TurnBudget budget{
        .instructions = "Use the budget.",
        .deadline_template = "The task deadline is {{ deadline }}.",
        .budget_seconds = 86'400,
        .refresh_interval_seconds = 43'200,
    };
    const auto deadline = std::chrono::sys_days{std::chrono::year{2026} / 12 / 12}
        + std::chrono::hours(14);
    CHECK(codex_persistent::format_deadline(deadline) == "2026-12-12 14:00:00 UTC");
    CHECK(codex_persistent::turn_budget_item(budget, deadline)
          == R"({"type":"message","role":"developer","content":[{"type":"input_text","text":"<developer_instructions>Use the budget.</developer_instructions>\n\nThe task deadline is 2026-12-12 14:00:00 UTC."}]})");
    CHECK(codex_persistent::turn_budget_renewal_item(budget, deadline)
          == R"({"type":"message","role":"developer","content":[{"type":"input_text","text":"<developer_instructions>The task deadline is 2026-12-12 14:00:00 UTC. This replaces the previous task deadline.</developer_instructions>"}]})");
}

TEST_CASE("The Codex backend asks the server to omit stream fields Filo never reads",
          "[gpt63][codex][headers]") {
    CodexResponsesProtocol protocol;
    ChatRequest req;
    req.model = "gpt-6.3-astra";
    req.session_id = "session";
    req.messages = {Message{.role = "user", .content = "Go on."}};

    cpr::Header http;
    protocol.prepare_headers(http, req, "https://chatgpt.com/backend-api/codex");
    CHECK(http["x-codex-exclude"] == "tools,usage.attribution");
    CHECK(http["x-codex-exclude-stream-fields"]
          == "delta.sequence_number,reasoning.added.encrypted_content");

    // The WebSocket handshake carries the same exclusions.
    cpr::Header ws;
    protocol.prepare_websocket_headers(ws, req, "https://chatgpt.com/backend-api/codex");
    CHECK(ws["x-codex-exclude"] == "tools,usage.attribution");
    CHECK(ws["x-codex-exclude-stream-fields"]
          == "delta.sequence_number,reasoning.added.encrypted_content");

    // An explicit exclusion already on the request wins, for either header.
    cpr::Header preset;
    preset["x-codex-exclude"] = "tools";
    preset["x-codex-exclude-stream-fields"] = "delta.sequence_number";
    protocol.prepare_headers(preset, req, "https://chatgpt.com/backend-api/codex");
    CHECK(preset["x-codex-exclude"] == "tools");
    CHECK(preset["x-codex-exclude-stream-fields"] == "delta.sequence_number");

    // These are Codex-backend headers: the public API wire does not send them.
    OfficialOpenAIResponsesProtocol public_api(true);
    cpr::Header public_headers;
    public_api.prepare_headers(public_headers, req, "https://api.openai.com/v1");
    CHECK(public_headers.find("x-codex-exclude") == public_headers.end());
    CHECK(public_headers.find("x-codex-exclude-stream-fields") == public_headers.end());
}
