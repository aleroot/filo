#include "ToolBatchRunner.hpp"

#include "HookPayloads.hpp"
#include "ToolCallPlanner.hpp"
#include "ToolCallScheduler.hpp"
#include "ToolOutputHistory.hpp"
#include "ToolRecovery.hpp"
#include "../changes/TurnChangeTracker.hpp"
#include "../budget/BudgetTracker.hpp"
#include "../config/ConfigManager.hpp"
#include "../hooks/HookManager.hpp"
#include "../llm/MediaSnapshots.hpp"
#include "../llm/ToolDeclarations.hpp"
#include "../logging/Logger.hpp"
#include "../session/SessionStats.hpp"
#include "../session/SessionStore.hpp"
#include "../tools/ToolNames.hpp"
#include "../tools/ToolResultMedia.hpp"
#include "../tools/read/ImageFile.hpp"
#include "../tools/read/MediaFile.hpp"
#include "../utils/JsonText.hpp"

#include <algorithm>
#include <atomic>
#include <iterator>
#include <mutex>
#include <ranges>

namespace core::agent {

namespace {

using core::tools::is_tool_error;

[[nodiscard]] core::llm::Message tool_message(const core::llm::ToolCall& call, std::string content) {
    return core::llm::Message{
        .role = "tool",
        .content = std::move(content),
        .name = call.function.name,
        .tool_call_id = call.id,
    };
}

// Marks a result whose call the user interrupted (Ctrl+C) while it ran, so
// the model knows why it is partial and does not simply run it again. The
// tool's own fields are kept: a killed shell command still reports its output.
[[nodiscard]] std::string annotate_user_interrupt(std::string result) {
    constexpr std::string_view kField =
        R"("interrupted_by_user":"The user interrupted this tool call while it was running; )"
        R"(any output is partial. Do not run it again unless the user asks.")";
    const auto first = result.find_first_not_of(" \t\r\n");
    if (first != std::string::npos && result[first] == '{') {
        const auto next = result.find_first_not_of(" \t\r\n", first + 1);
        const bool empty_object = next != std::string::npos && result[next] == '}';
        result.insert(first + 1, empty_object ? std::string(kField) : std::string(kField) + ",");
        return result;
    }
    return "{" + std::string(kField) + R"(,"output":")"
        + core::utils::escape_json_string(result) + "\"}";
}

// The image a built-in `read` opened, as an input attached to its result.
// Only the built-in tool may name a local file to send: its result is the
// one this process wrote, never a remote server's.
//
// The bytes are pinned into the part: every later request resends the whole
// history, and the file is often a scratch render the agent rewrites next
// (or truncates, then fails to rewrite). A part that only named the path
// would show the model a different image, or an empty one that fails every
// request from then on.
[[nodiscard]] std::vector<core::llm::ContentPart> read_image_inputs(
    std::string_view tool_name, std::string& result) {
    if (!core::tools::names::is_read_tool(tool_name)) return {};
    std::vector<core::llm::ContentPart> parts;
    for (auto& image : core::tools::read::load_described_images(result)) {
        parts.push_back(core::llm::ContentPart::make_pinned_image(
            std::move(image.path), std::move(image.mime_type), image.bytes));
    }
    return parts;
}

// The video or recording a built-in `read` opened, pinned for the reason
// the image is: a snapshot in the session's media store, so every later
// request sends the clip the model was given, whatever the file becomes.
[[nodiscard]] std::vector<core::llm::ContentPart> read_media_inputs(
    std::string_view tool_name, std::string& result, std::string_view session_id) {
    if (!core::tools::names::is_read_tool(tool_name)) return {};
    auto media = core::tools::read::load_described_media(result);
    if (!media) return {};
    auto part = std::move(*media).to_part();
    if (auto directory = core::session::SessionStore::media_dir(
            core::session::SessionStore::default_sessions_dir(), session_id);
        !directory.empty()) {
        core::llm::MediaSnapshots(std::move(directory)).pin(part);
    }
    return {std::move(part)};
}

// The media a tool result attaches to its message: the image, video or
// recording a built-in `read` opened, and the pictures and recordings any tool returns
// inline (an MCP server's image and audio blocks). Which of them a model may
// see is decided when the request is sent.
[[nodiscard]] std::vector<core::llm::ContentPart> tool_result_media(
    std::string_view tool_name, std::string& result, std::string_view session_id) {
    auto parts = read_image_inputs(tool_name, result);
    std::ranges::move(read_media_inputs(tool_name, result, session_id), std::back_inserter(parts));
    std::ranges::move(core::tools::take_result_media(result, tool_name), std::back_inserter(parts));
    return parts;
}

} // namespace

Agent::ToolBatchRunner::ToolBatchRunner(std::shared_ptr<Agent> agent, Batch batch)
    : agent_(std::move(agent)), batch_(std::move(batch)) {}

void Agent::ToolBatchRunner::run() noexcept {
    try {
        const auto judged = judge();
        if (judged == Judged::Stopped) {
            answer_stopped_batch();
            return;
        }
        if (judged == Judged::Replaced || !reconcile_history()) {
            finish();
            return;
        }
        prepare_auto_turn();
        auto results = execute();
        const bool stop_requested = agent_->is_stop_requested();
        if (!agent_->is_turn_current(batch_.turn_state)) {
            finish();
            return;
        }
        const auto tally = record(std::move(results.messages));
        if (!tally) {
            finish();
            return;
        }
        go_on(*tally, results.repeating, stop_requested);
    } catch (const std::exception& e) {
        core::logging::error("Agent tool loop crashed: {}", e.what());
        batch_.text_callback(std::string("\n[Internal tool execution error: ") + e.what() + "]");
        finish();
    } catch (...) {
        core::logging::error("Agent tool loop crashed: unknown exception");
        batch_.text_callback("\n[Internal tool execution error: unknown exception]");
        finish();
    }
}

Agent::ToolBatchRunner::Judged Agent::ToolBatchRunner::judge() {
    auto& agent = *agent_;
    auto& turn = *batch_.turn_state;
    const auto& callbacks = batch_.turn_callbacks;
    std::string mode;
    {
        std::lock_guard lock(agent.conversation_mutex_);
        mode = std::string(to_string(agent.current_mode_));
    }
    const bool read_only = is_read_only_mode(agent_mode_from_string(mode));

    const ToolGates gates{
        .contract = [&agent](const std::string& name) {
            return agent.tool_dispatcher_.definition(name);
        },
        .announce = [&agent, &callbacks](const core::llm::ToolCall& call) {
            agent.journal_tool_event(
                "tool_start", core::llm::Message{.role = "assistant", .tool_calls = {call}});
            if (callbacks.on_tool_start) callbacks.on_tool_start(call);
        },
        .memory_disabled = turn.memory_disabled_for_turn,
        // `exec` is not a tool of its own: every call its script makes is
        // gated against this step's offered tools.
        .offered = [&agent, &callbacks](const std::string& name) {
            return agent.tool_dispatcher_.is_script_harness(name) || callbacks.allows_tool(name);
        },
        // A conversation that changes mode can still declare the tools the
        // new mode withholds (core/llm/ToolDeclarations.hpp).
        .withheld_by_mode = [read_only](const std::string& name) {
            return read_only && is_withheld_when_read_only(name);
        },
        .left_to_execution_model = [this, &turn](const std::string& name) {
            return turn.plan_handoff && turn.plan_handoff->refuses(name)
                && core::llm::find_tool(batch_.request->tools, core::tools::names::kExitPlanMode);
        },
        .approve = [this, &agent, &turn, &mode](const core::llm::ToolCall& call) {
            return agent.approve_tool_call(call, mode, batch_.session_context, turn.change_tracker);
        },
        .recovery_hint = [&agent, &turn](const core::llm::ToolCall& call,
                                         const core::tools::ToolDefinition& definition,
                                         const core::tools::schema::ArgumentIssue& issue) {
            return agent.note_argument_validation_failure(
                call.function.name, definition, issue, call.function.arguments, turn);
        },
    };

    // A replaced conversation no longer holds the calls; a stopped turn does,
    // and every call it holds is answered, run or not.
    const auto standing = [&] {
        if (!agent.is_turn_current(batch_.turn_state)) return Judged::Replaced;
        return agent.is_stop_requested() ? Judged::Stopped : Judged::Ready;
    };
    verdicts_.reserve(batch_.calls.size());
    bool paused = false;
    for (auto& call : batch_.calls) {
        if (const auto now = standing(); now != Judged::Ready) return now;
        const auto& verdict = verdicts_.emplace_back(judge_tool_call(call, gates, paused));
        if (!verdict.approved()) {
            batch_.tool_callback(call.function.name, denial_trace(verdict, mode));
        }
        paused = paused || verdict.pauses_turn();
    }
    return standing();
}

void Agent::ToolBatchRunner::answer_stopped_batch() {
    const auto announced = verdicts_.size();
    stop_unrun_calls(verdicts_, batch_.calls);
    if (!reconcile_history()) {
        finish();
        return;
    }
    std::vector<core::llm::Message> results;
    results.reserve(batch_.calls.size());
    for (std::size_t i = 0; i < batch_.calls.size(); ++i) {
        const auto& call = batch_.calls[i];
        auto& result = results.emplace_back(tool_message(call, denial_result(verdicts_[i])));
        // Calls the transcript already shows settle there; the rest it never saw.
        if (i < announced && batch_.turn_callbacks.on_tool_finish) {
            batch_.turn_callbacks.on_tool_finish(call, result);
        }
    }
    static_cast<void>(record(std::move(results)));
    finish();
}

bool Agent::ToolBatchRunner::reconcile_history() {
    // The assistant message was persisted before its calls were judged. Keep
    // rejected bytes in this live run for diagnostics, but store a replay-safe
    // transcript; the paired tool result tells the model what was wrong.
    bool reconciled = false;
    if (!agent_->apply_to_history_if_turn_current(
            batch_.turn_state,
            [&](std::vector<core::llm::Message>& history) {
                reconciled = reconcile_tool_calls(history, batch_.calls, verdicts_);
            })) {
        return false;
    }
    if (!reconciled) {
        core::logging::error(
            "Could not reconcile the assistant tool call with the live turn; refusing to continue with an unsafe transcript.");
        agent_->turn_failed_.store(true, std::memory_order_release);
    }
    return reconciled;
}

void Agent::ToolBatchRunner::prepare_auto_turn() {
    auto& turn = *batch_.turn_state;
    if (!turn.auto_turn) return;
    const auto& calls = batch_.calls;
    std::vector<AutoToolIntent> intents;
    intents.reserve(calls.size());
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const auto& verdict = verdicts_[i];
        intents.push_back(AutoToolIntent{
            .name = calls[i].function.name,
            .arguments = calls[i].function.arguments,
            .approved = verdict.approved(),
            .read_only_subagent = verdict.read_only_task,
            .destructive_hint =
                verdict.definition.has_value() && verdict.definition->annotations.destructive_hint,
        });
    }
    const auto writer = agent_->auto_turn_coordinator_.prepare_tool_batch(
        *turn.auto_turn,
        batch_.session_context.workspace_view().primary(),
        intents,
        [agent = agent_] { return agent->is_stop_requested(); });
    const auto& status_log = batch_.turn_callbacks.on_status_log;
    if (!status_log) return;
    switch (writer) {
    case WorkspaceWriterState::Acquired:
        status_log("\n[AUTO · exclusive repository writer lease acquired]\n");
        break;
    case WorkspaceWriterState::Unavailable:
        // The batch still runs — the lease is a coordination aid, not an
        // authorization check — but the user must never be told exclusion
        // was held when it was not.
        status_log(
            "\n[AUTO · warning: mutating step is running without an exclusive repository lease]\n");
        break;
    case WorkspaceWriterState::NotRequired:
        break;
    }
}

Agent::ToolBatchRunner::Results Agent::ToolBatchRunner::execute() {
    auto& agent = *agent_;
    auto& turn = *batch_.turn_state;
    const auto& calls = batch_.calls;

    const auto& callbacks = batch_.turn_callbacks;
    ToolCallScope scope{
        .session_context = batch_.session_context,
        .effort = batch_.request->effort,
        .turn_id = turn.transport_turn_id,
        .change_tracker = turn.change_tracker,
        .wake = turn.wake,
        .advisor = turn.advisor,
        .advisor_consultations = &turn.advisor_consultations,
        .plan_handoff = turn.plan_handoff.get(),
        .on_subagent_event = callbacks.on_subagent_event,
        .on_async_question = callbacks.on_async_question,
        .request = batch_.request,
        .show_user = batch_.text_callback,
    };
    // A worker forks the conversation and an advisor reads it, both as it
    // stood before this batch.
    const bool delegates = std::ranges::any_of(calls, [](const core::llm::ToolCall& call) {
        return call.function.name == SubagentOrchestrator::kTaskToolName
            || call.function.name == core::tools::names::kAdvisor;
    });
    // The user's latest prompt, which a long result is condensed for.
    std::string task;
    {
        std::lock_guard lock(agent.conversation_mutex_);
        scope.provider = turn.provider;
        scope.provider_name = turn.provider_name.empty() ? batch_.provider_name : turn.provider_name;
        scope.model = turn.model;
        scope.parent_mode = std::string(to_string(agent.current_mode_));
        if (delegates) {
            scope.parent_history =
                std::make_shared<const std::vector<core::llm::Message>>(agent.conversation_.messages());
            scope.parent_summary = agent.conversation_.summary();
        }
        for (const auto& message : agent.conversation_.messages() | std::views::reverse) {
            if (message.role == "user" && !message.synthetic) {
                task = message.content;
                break;
            }
        }
    }

    auto& deduplicator = turn.deduplicator;
    deduplicator.begin_step();
    std::atomic<bool> repeating{false};
    std::vector<ScheduledToolTask<core::llm::Message>> tasks;
    tasks.reserve(calls.size());
    // The task that runs each call the deduplicator saw first.
    std::vector<std::size_t> task_of_original;
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const auto& call = calls[i];
        const auto& verdict = verdicts_[i];
        if (!verdict.approved()) {
            tasks.push_back({
                .accesses = no_tool_access(),
                .run = [&call, result = denial_result(verdict)] { return tool_message(call, result); },
            });
            continue;
        }

        const auto dedup = deduplicator.register_call(call);
        if (dedup.duplicate_in_step) {
            const std::size_t original_task = dedup.original_index < task_of_original.size()
                ? task_of_original[dedup.original_index]
                : i;
            tasks.push_back({
                .accesses = no_tool_access(),
                .after = {original_task},
                .run = [&call, &deduplicator, original = dedup.original_index] {
                    return tool_message(
                        call,
                        deduplicator.duplicate_result(original).value_or(
                            R"({"error":"Tool call deduplicated before the original result was available."})"));
                },
            });
            continue;
        }

        if (dedup.original_index >= task_of_original.size()) {
            task_of_original.resize(dedup.original_index + 1);
        }
        task_of_original[dedup.original_index] = tasks.size();
        auto planned = plan_tool_call(call, batch_.session_context);
        if (verdict.read_only_task) planned.accesses = read_all_tool_access();
        tasks.push_back({
            .accesses = std::move(planned.accesses),
            .run = [this, &call, &verdict, &scope, &task, &deduplicator, &repeating,
                    index = dedup.original_index] {
                // A call queued behind a conflicting one may come up after the
                // user stopped the turn or replaced the conversation: it never
                // starts, and no hook runs for it.
                if (agent_->is_stop_requested() || !agent_->is_turn_current(batch_.turn_state)) {
                    auto skipped = tool_message(
                        call, R"({"error":"Tool call skipped: the turn stopped before it started."})");
                    deduplicator.complete_original(index, skipped.content);
                    return skipped;
                }
                auto message = run_approved(call, verdict, scope, task);
                auto settled = deduplicator.finalize_for_model(index, std::move(message.content));
                if (settled.stop_turn) repeating.store(true, std::memory_order_release);
                message.content = std::move(settled.result);
                deduplicator.complete_original(index, message.content);
                agent_->run_post_tool_hooks(
                    call, message, scope.session_context, batch_.turn_state->change_tracker);
                return message;
            },
        });
    }

    ToolCallScheduler<core::llm::Message> scheduler;
    auto messages = scheduler.run(
        std::move(tasks),
        [this, &calls](std::size_t index, const core::llm::Message& result) {
            // Settled as each result arrives, so a fast tool does not keep its
            // spinner behind a slower sibling; history still takes the batch
            // in call order once it is complete.
            const auto& on_finish = batch_.turn_callbacks.on_tool_finish;
            if (!on_finish || index >= calls.size()
                || !agent_->is_turn_current(batch_.turn_state)) {
                return;
            }
            on_finish(calls[index], result);
        });
    deduplicator.end_step();
    if (core::hooks::dispatch(
            core::hooks::HookEvent::PostToolBatch,
            build_tool_batch_hook_payload(calls, messages),
            batch_.session_context, {}, turn.change_tracker) > 0
        && turn.change_tracker) {
        turn.change_tracker->note_unscoped_mutation("a post-batch hook");
    }
    return {.messages = std::move(messages), .repeating = repeating.load(std::memory_order_acquire)};
}

core::llm::Message Agent::ToolBatchRunner::run_approved(const core::llm::ToolCall& call,
                                                        const ToolCallVerdict& verdict,
                                                        const ToolCallScope& scope,
                                                        std::string_view task) {
    auto& agent = *agent_;
    auto& turn = *batch_.turn_state;

    // Registered before the call is shown running and until it ends, so
    // interrupt_running_tools() reaches every call the user sees running,
    // and none that is still queued or already finished.
    struct Registration {
        Agent& agent;
        std::shared_ptr<RunningToolCall> call;
        Registration(Agent& owner, std::shared_ptr<RunningToolCall> running)
            : agent(owner), call(std::move(running)) {
            std::lock_guard lock(agent.running_tools_mutex_);
            agent.running_tools_.push_back(call);
        }
        Registration(const Registration&) = delete;
        Registration& operator=(const Registration&) = delete;
        ~Registration() {
            std::lock_guard lock(agent.running_tools_mutex_);
            std::erase(agent.running_tools_, call);
        }
    };
    const auto running = std::make_shared<RunningToolCall>();
    auto call_scope = scope;
    // A call ends early on a turn stop (Esc, /stop) or on an interrupt of
    // just the running tools.
    call_scope.cancelled = [agent = agent_, running] {
        return agent->is_stop_requested() || running->interrupted.load(std::memory_order_acquire);
    };
    call_scope.nested = nested_gates(call.id, scope.parent_mode);
    ToolDispatcher::Result dispatched;
    {
        const Registration registration(agent, running);
        if (batch_.turn_callbacks.on_tool_running) batch_.turn_callbacks.on_tool_running(call);
        batch_.tool_callback(call.function.name, call.function.arguments);
        dispatched = agent.tool_dispatcher_.dispatch(call, call_scope);
    }
    auto& result = dispatched.output;
    const bool interrupted = running->interrupted.load(std::memory_order_acquire);
    if (interrupted) {
        result = annotate_user_interrupt(std::move(result));
    }

    // Taken from the raw result: condensing may rewrite the envelope that
    // names the image.
    auto media = tool_result_media(call.function.name, result, agent.session_id());
    agent.journal_tool_event(
        "tool_result", core::llm::Message{.role = "tool", .content = result, .tool_call_id = call.id});
    agent.note_tool_result(call, verdict.definition, result, turn);
    const bool failed = recovery::result_indicates_error(result);
    if (verdict.definition) {
        agent.apply_tool_recovery_outcome(
            call, *verdict.definition, turn, !failed, result);
    }
    auto message = condense(call, std::move(result), task, dispatched.completed_script);
    if (interrupted || failed) message.tool_preview = {};
    std::ranges::move(media, std::back_inserter(message.content_parts));
    std::ranges::move(dispatched.images, std::back_inserter(message.content_parts));
    return message;
}

NestedCallGates Agent::ToolBatchRunner::nested_gates(std::string parent_call_id, std::string mode) {
    return NestedCallGates{
        .approve = [this, mode = std::move(mode)](const core::llm::ToolCall& nested, bool preapproved) {
            return agent_->approve_tool_call(nested, mode, batch_.session_context,
                                             batch_.turn_state->change_tracker, preapproved);
        },
        .on_start = [this, parent = parent_call_id](const core::llm::ToolCall& nested) {
            agent_->journal_tool_event(
                "tool_start", core::llm::Message{.role = "assistant", .tool_calls = {nested}}, parent);
            if (batch_.turn_callbacks.on_tool_start) batch_.turn_callbacks.on_tool_start(nested);
        },
        .on_running = [this](const core::llm::ToolCall& nested) {
            if (batch_.turn_callbacks.on_tool_running) batch_.turn_callbacks.on_tool_running(nested);
            batch_.tool_callback(nested.function.name, nested.function.arguments);
        },
        .on_result = [this](const core::llm::ToolCall& nested,
                            const std::optional<core::tools::ToolDefinition>& contract,
                            const core::llm::Message& message) {
            agent_->note_tool_result(nested, contract, message.content, *batch_.turn_state);
            agent_->run_post_tool_hooks(nested, message, batch_.session_context,
                                        batch_.turn_state->change_tracker);
        },
        .on_finish = [this, parent = std::move(parent_call_id)](const core::llm::ToolCall& nested,
                                                                const core::llm::Message& message) {
            agent_->journal_tool_event("tool_result", message, parent);
            if (batch_.turn_callbacks.on_tool_finish) batch_.turn_callbacks.on_tool_finish(nested, message);
        },
    };
}

core::llm::Message Agent::ToolBatchRunner::condense(const core::llm::ToolCall& call,
                                                    std::string result,
                                                    std::string_view task,
                                                    bool completed_script) {
    const auto& config = core::config::ConfigManager::get_instance().get_config();
    const auto& session_id = batch_.session_context.session_id;
    const auto limits = tool_output_history::limits_for_tool(
        call.function.name,
        static_cast<std::size_t>(std::max(0, config.tool_output_token_limit)));
    auto condensed = tool_output_history::prepare_for_history(
        call.function.name,
        result,
        limits,
        config.context_compression,
        tool_output_history::Context{
            .tool_arguments = call.function.arguments,
            .session_id = session_id,
            .task = task,
        });
    auto message = tool_message(call, std::move(condensed.content));
    if (!condensed.needs_recovery) return message;

    auto stored = agent_->tool_result_store_.store(session_id, call.id, result);
    if (!stored) {
        core::logging::warn("[Agent] Could not offload {} result; preserving original: {}",
                            call.function.name,
                            stored.error());
        return tool_message(call, std::move(result));
    }
    if (condensed.plain_text) {
        ToolResultStore::attach_plain_reference(message, *stored);
        if (!completed_script) message.tool_preview = {};
    } else {
        ToolResultStore::attach_reference(message, *stored);
    }
    return message;
}

std::optional<ToolBatchTally> Agent::ToolBatchRunner::record(
    std::vector<core::llm::Message> results) {
    auto& agent = *agent_;
    const auto& calls = batch_.calls;
    const auto& costs = batch_.cost_attribution;
    const auto& session_id = batch_.session_context.session_id;
    const auto& actor = batch_.turn_callbacks.ledger_actor;
    const std::string ledger_actor = actor.empty() ? std::string("agent") : actor;
    const auto tally = tally_tool_batch(calls, verdicts_, results);

    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& call = calls[i];
        const bool ok = !is_tool_error(results[i].content);
        const int32_t argument_tokens =
            core::session::SessionStats::estimate_payload_tokens(call.function.arguments);
        const int32_t result_tokens =
            core::session::SessionStats::estimate_payload_tokens(results[i].content);
        const auto [prompt_share, cost_share] =
            i < costs.size() ? costs[i] : std::pair<int32_t, int64_t>{};
        agent.session_stats_registry_->record_tool_call(
            session_id, call.function.name, ok, argument_tokens, result_tokens,
            prompt_share, cost_share);
        agent.budget_tracker_->record_event({
            .kind = core::budget::TokenLedgerEventKind::Estimate,
            .source = core::budget::TokenLedgerSource::ToolPayload,
            .session_id = session_id,
            .actor = ledger_actor,
            .tool_name = call.function.name,
            .note = ok ? std::string{} : std::string("tool_error"),
            .usage = core::llm::TokenUsage{
                .prompt_tokens = argument_tokens,
                .completion_tokens = result_tokens,
                .total_tokens = argument_tokens + result_tokens,
            },
            .should_estimate_cost = false,
            .billable = false,
            .cost_micro_usd = 0,
        });
        if (!agent.apply_to_history_if_turn_current(
                batch_.turn_state,
                [&](std::vector<core::llm::Message>& history) {
                    if (session_id != agent.session_context_.session_id) results[i].tool_preview = {};
                    history.push_back(std::move(results[i]));
                })) {
            return std::nullopt;
        }
    }
    return tally;
}

void Agent::ToolBatchRunner::go_on(const ToolBatchTally& tally, bool repeating, bool stop_requested) {
    auto& agent = *agent_;
    auto& turn = *batch_.turn_state;
    auto& callbacks = batch_.turn_callbacks;

    // A failed memory write gets one correction attempt per turn.
    if (tally.failed_memory_writes > 0) {
        ++turn.memory_write_failure_rounds;
    } else if (tally.memory_write_succeeded) {
        turn.memory_write_failure_rounds = 0;
    }
    if (turn.memory_write_failure_rounds >= 2) turn.memory_disabled_for_turn = true;

    if (agent.loop_breaker_.trips(tally)) {
        finish();
        return;
    }

    const auto next = after_tool_batch({
        .stop_requested = stop_requested || agent.is_stop_requested(),
        .final_handoff = callbacks.reserve_final_step && !callbacks.allow_tool_calls
            && turn.max_steps > 0 && turn.steps_taken >= turn.max_steps,
        .handoff_asked_again = turn.final_handoff_without_tools,
        .paused = std::ranges::any_of(verdicts_, &ToolCallVerdict::pauses_turn),
        .rejected_disabled_memory = tally.rejected_disabled_memory,
        .repeating = repeating,
        .tools_allowed = callbacks.allow_tool_calls,
        .final_answer_asked = turn.final_response_after_repeat_stop_requested,
    });
    switch (next) {
    case AfterToolBatch::End:
        finish();
        return;
    case AfterToolBatch::AskForHandoffWithoutTools:
        // The rejected call is paired in history, so the turn can go on.
        turn.final_handoff_without_tools = true;
        break;
    case AfterToolBatch::AskForFinalAnswer:
        turn.final_response_after_repeat_stop_requested = true;
        callbacks.allow_tool_calls = false;
        break;
    case AfterToolBatch::Continue:
        // A transparent rotation is safe here: the step's results are in
        // history, and the next request can go on from the handoff summary.
        if (callbacks.allow_efficiency_rotation) {
            agent.run_efficiency_rotation_if_needed(callbacks.min_context_utilization_for_rotation);
        }
        agent.take_next_step(batch_.text_callback, batch_.tool_callback, batch_.done_callback,
                             callbacks, batch_.turn_state);
        return;
    }
    agent.step(batch_.text_callback, batch_.tool_callback, batch_.done_callback,
               callbacks, batch_.turn_state);
}

void Agent::ToolBatchRunner::finish() {
    batch_.done_callback();
}

} // namespace core::agent
