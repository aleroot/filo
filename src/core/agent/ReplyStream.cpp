#include "ReplyStream.hpp"

#include "HookPayloads.hpp"
#include "ToolBatchRunner.hpp"
#include "UnfinishedReply.hpp"
#include "../budget/BudgetTracker.hpp"
#include "../context/ContextWindowTracker.hpp"
#include "../hooks/HookManager.hpp"
#include "../llm/ModelRegistry.hpp"
#include "../llm/ToolCallAssembly.hpp"
#include "../llm/ToolTranscript.hpp"
#include "../llm/transport/StreamResilience.hpp"
#include "../logging/Logger.hpp"
#include "../session/ExecutionJournal.hpp"
#include "../session/SessionStats.hpp"
#include "../tools/ToolNames.hpp"
#include "../utils/DetachedWorkTracker.hpp"
#include "../utils/JsonUtils.hpp"
#include "../utils/JsonWriter.hpp"
#include "../utils/StringUtils.hpp"
#include "../utils/Uuid.hpp"

#include <format>
#include <thread>

namespace core::agent {

namespace {

void write_failure(core::utils::JsonWriter& event, const core::llm::transport::FailureInfo& info) {
    auto object = event.key("network").object();
    event.kv_str("transport", info.transport).comma();
    event.kv_str("cause", info.cause).comma();
    event.kv_str("action", info.action).comma();
    if (info.status) event.kv_num("http_status", info.status).comma();
    if (info.code) {
        event.kv_str("code_domain", info.code_domain).comma();
        event.kv_num("code", info.code).comma();
    }
    if (info.reused) event.kv_bool("connection_reused", *info.reused).comma();
    if (info.first_response) event.kv_num("first_response_ms", info.first_response->count()).comma();
    if (info.idle) event.kv_num("idle_ms", info.idle->count()).comma();
    event.kv_bool("output_emitted", info.output).comma();
    event.kv_num("elapsed_ms", info.elapsed.count());
}

/// Keeps the first @p bytes of @p text, backed off to a whole UTF-8 character,
/// without the blanks they end in.
void keep_prefix(std::string& text, std::size_t bytes) {
    std::size_t end = std::min(bytes, text.size());
    while (end > 0 && end < text.size() && (static_cast<unsigned char>(text[end]) & 0xC0) == 0x80) --end;
    text.resize(core::utils::str::trim_right_view(std::string_view(text).substr(0, end), " \t\r\n").size());
}

} // namespace

Agent::ReplyStream::ReplyStream(std::shared_ptr<Agent> agent, Step step)
    : agent_(std::move(agent)),
      step_(std::move(step)),
      subject_(notice_subject(step_.provider_name)) {}

void Agent::ReplyStream::on_chunk(const core::llm::StreamChunk& chunk) {
    if (loop_tripped_) return;
    if (chunk.reset_attempt) {
        loop_guard_.reset();
    } else if (!chunk.is_error && !chunk.transport_cut) {
        if (auto trip = loop_guard_.feed(chunk)) {
            cut_loop(std::move(*trip));
            return;
        }
    }
    take(chunk);
}

void Agent::ReplyStream::end_response_early() {
    // A step that already took the user's message is answering it: the next
    // response must not be the one that is cut. The reply cannot end while
    // the provider is asked, so the wish can only reach this step's response.
    std::lock_guard lock(ended_mutex_);
    if (ended_.load(std::memory_order_acquire)) return;
    step_.provider->end_response_early();
}

bool Agent::ReplyStream::end_reply() {
    std::lock_guard lock(ended_mutex_);
    return !ended_.exchange(true, std::memory_order_acq_rel);
}

void Agent::ReplyStream::stream_returned() {
    std::function<void()> continuation;
    {
        std::lock_guard lock(continuation_mutex_);
        stream_returned_ = true;
        continuation = std::move(pending_continuation_);
    }
    if (continuation) continuation();
}

void Agent::ReplyStream::cut_loop(core::llm::ReplyLoopTrip trip) {
    loop_tripped_ = true;
    core::logging::warn("[Agent] {} loop detected; cutting the reply",
                        trip.reasoning ? "Reasoning" : "Text");
    step_.provider->cancel();
    keep_prefix(trip.reasoning ? reasoning_ : text_, trip.loop_start);
    if (reasoning_.empty()) reasoning_protocol_.clear();
    // Calls and signed reasoning from the cut reply cannot be kept.
    calls_.clear();
    continuation_.clear();
    loop_ = std::move(trip);
    take(core::llm::StreamChunk::make_final("reply_loop"));
}

void Agent::ReplyStream::take(const core::llm::StreamChunk& chunk) {
    if (ended_.load(std::memory_order_acquire)) return;
    if (!agent_->is_turn_current(step_.turn_state)) {
        if (end_reply()) done();
        return;
    }
    // Checked before final chunks too: some transports abort the stream by
    // emitting only a final marker after cancellation.
    if (agent_->is_stop_requested()) {
        stop_turn();
        return;
    }
    if (chunk.reset_attempt) {
        reset_attempt(chunk);
        return;
    }
    if (recover_context_overflow(chunk)) return;
    accumulate(chunk);
    if (!chunk.is_final) return;
    // Some cancellation and retry paths race a final marker with an error
    // marker.
    if (!end_reply()) return;
    if (chunk.speed) observe_speed(*chunk.speed);
    finish(chunk);
}

void Agent::ReplyStream::observe_speed(const core::llm::SpeedOutcome& outcome) {
    std::optional<std::string> notice;
    {
        std::lock_guard lock(agent_->conversation_mutex_);
        notice = core::llm::speed_change_notice(agent_->speed_, agent_->last_speed_, outcome);
        agent_->last_speed_ = outcome;
    }
    if (notice) show_status(*notice);
}

void Agent::ReplyStream::stop_turn() {
    if (!end_reply()) return;
    if (!text_.empty() || !reasoning_.empty() || !continuation_.empty()) {
        static_cast<void>(append_to_history(core::llm::Message{
            .role = "assistant",
            .content = text_,
            .reasoning_content = reasoning_,
            .continuation_items = continuation_,
            .reasoning_protocol = reasoning_protocol_,
        }));
    }
    step_.text_callback("\n\n[Generation stopped by user]\n");
    done();
}

void Agent::ReplyStream::reset_attempt(const core::llm::StreamChunk& chunk) {
    auto& agent = *agent_;
    {
        std::lock_guard lock(agent.conversation_mutex_);
        if (agent.execution_journal_) {
            auto payload = core::session::ExecutionJournal::message_payload(core::llm::Message{
                .role = "assistant", .content = text_, .tool_calls = calls_,
                .reasoning_content = reasoning_});
            // Why the attempt restarts (the HTTP status, a cut stream, a
            // timeout): without it a retry is invisible afterwards.
            if (!chunk.content.empty()) {
                core::session::ExecutionJournal::add_member(
                    payload,
                    std::format(R"("reason":"{}")", core::utils::escape_json_string(chunk.content)));
            }
            if (chunk.failure_info) {
                core::utils::JsonWriter field;
                write_failure(field, *chunk.failure_info);
                core::session::ExecutionJournal::add_member(payload, field.view());
            }
            agent.journal_unlocked("attempt_reset", payload);
        }
    }
    text_.clear();
    reasoning_.clear();
    reasoning_protocol_.clear();
    calls_.clear();
    continuation_.clear();
    if (step_.turn_callbacks.on_attempt_reset) step_.turn_callbacks.on_attempt_reset();
    if (!chunk.content.empty()) show_status(std::format("\n{}\n", chunk.content));
}

bool Agent::ReplyStream::recover_context_overflow(const core::llm::StreamChunk& chunk) {
    // Compacting is what fixes an oversized request, so the turn compacts
    // once and sends again instead of ending on the error, as MiniMax Code
    // does. Nothing of the refused attempt is kept unless the turn ends on it.
    if (!chunk.is_final || !chunk.is_error || !chunk.context_overflow || !text_.empty()
        || !reasoning_.empty() || !calls_.empty()
        || !step_.turn_state->recoveries.take_context_overflow()) {
        return false;
    }
    (void)end_reply();
    agent_->session_stats_registry_->record_api_call(step_.session_context.session_id, false);
    show_status(context_overflow_status(subject_));
    // The turn ends on the refusal, as it would have without the recovery,
    // when the history cannot be compacted.
    auto end_on_refusal = [agent = agent_, step = step_, error = chunk.content] {
        step.text_callback(error);
        agent->turn_failed_.store(true, std::memory_order_release);
        static_cast<void>(agent->apply_to_history_if_turn_current(
            step.turn_state,
            [&](std::vector<core::llm::Message>& history) {
                history.push_back(core::llm::Message{.role = "assistant", .content = error});
            }));
        step.done_callback();
    };
    later([agent = agent_, step = step_, end_on_refusal] {
        // The conversation may have moved on while this waited.
        if (!agent->is_turn_current(step.turn_state) || agent->is_stop_requested()) {
            step.done_callback();
            return;
        }
        if (!agent->compact_then_step(CompactionTrigger::Now, step.text_callback,
                                      step.tool_callback, step.done_callback,
                                      step.turn_callbacks, step.turn_state, end_on_refusal)) {
            end_on_refusal();
        }
    });
    return true;
}

void Agent::ReplyStream::accumulate(const core::llm::StreamChunk& chunk) {
    const auto& callbacks = step_.turn_callbacks;
    // A transport notice is not the answer: the turn continues from what
    // arrived, so the notice never becomes part of it. When the turn cannot
    // continue, finish() shows it.
    if (!chunk.content.empty() && !chunk.transport_cut) {
        text_ += chunk.content;
        step_.text_callback(chunk.content);
    }

    // Reasoning is kept apart from the visible answer. Its protocol decides
    // whether it may be replayed upstream.
    if (!chunk.reasoning_content.empty()) {
        core::logging::debug("[Agent] Accumulating reasoning_content: '{}'",
                             chunk.reasoning_content.substr(0, 50));
        reasoning_ += chunk.reasoning_content;
        if (reasoning_protocol_.empty()) {
            reasoning_protocol_ = chunk.reasoning_protocol;
        } else if (!chunk.reasoning_protocol.empty()
                   && reasoning_protocol_ != chunk.reasoning_protocol) {
            // One response must come from one wire protocol. A custom
            // transport that breaks that keeps its reasoning for display but
            // never replays it.
            reasoning_protocol_ = "mixed";
        }
        if (callbacks.on_reasoning) callbacks.on_reasoning(chunk.reasoning_content);
    }
    continuation_.insert(continuation_.end(),
                         chunk.continuation_items.begin(),
                         chunk.continuation_items.end());

    // A provider-side advisor reported what it did; the UI decides how to
    // show it.
    if (chunk.advisor_event) {
        // A refusal is the provider declining to run the advisor at all. The
        // conversation keeps going without one.
        if (chunk.advisor_event->state == core::llm::AdvisorCallState::Refused) {
            agent_->advisor_.provider_refused();
        }
        if (callbacks.on_advisor_event) callbacks.on_advisor_event(*chunk.advisor_event);
    }

    // OpenAI-style delta streaming sends tool calls in fragments.
    for (const auto& fragment : chunk.tools) {
        core::llm::merge_tool_call_fragment(calls_, fragment);
    }
}

void Agent::ReplyStream::finish(const core::llm::StreamChunk& chunk) {
    auto& agent = *agent_;
    auto& turn = *step_.turn_state;
    // is_error is true for HTTP 4XX/5XX and connection errors.
    agent.session_stats_registry_->record_api_call(step_.session_context.session_id, !chunk.is_error);
    if (chunk.is_error && !chunk.transport_cut) mark_failed();
    if (chunk.authentication_recovery && step_.turn_callbacks.on_authentication_required) {
        step_.turn_callbacks.on_authentication_required(*chunk.authentication_recovery);
    }
    record_usage(chunk);

    const bool stop_requested = agent.is_stop_requested();
    // Tool-call fragments may omit their id or name while streaming. Missing
    // ids are assigned now, and calls still without a name are dropped before
    // they can enter replay history: a later provider switch would turn them
    // into an invalid wire-level tool-use block.
    if (!chunk.is_error && !stop_requested) {
        const auto normalization = core::llm::normalize_completed_tool_calls(
            calls_, [] { return "call_" + core::utils::random_uuid_v4(); });
        if (normalization.discarded_calls > 0) {
            core::logging::warn(
                "Discarded {} completed tool call(s) without a replayable id and name from provider '{}'",
                normalization.discarded_calls,
                step_.provider_name);
        }
    }

    const ReplyEnd end{
        .failed = chunk.is_error,
        .transport_cut = chunk.transport_cut,
        .stop_requested = stop_requested,
        .calls_streamed = !calls_.empty(),
        .text = text_,
        .stop_reason = chunk.stop_reason,
        .incomplete_tool_call = chunk.incomplete_tool_call,
        .server_tool_pending = chunk.server_tool_pending,
        .open_turn = chunk.open_turn,
        .open_turn_guidance = chunk.open_turn_guidance,
        .loop = loop_ ? &*loop_ : nullptr,
    };
    auto reply = reply_message(end);
    if (resume_advisor(chunk, reply)) return;

    // The response ended early so the turn could read what the user sent: the
    // turn did what was asked of it, so nothing is recovered or reported.
    if (chunk.open_turn == core::llm::OpenTurn::Interrupted && !stop_requested
        && calls_.empty() && agent.steering_pending()) {
        resume({}, {}, std::nullopt, reply);
        return;
    }

    if (const auto recovery = turn.recoveries.plan(end)) {
        const auto notice = recovery_notice(*recovery, end, subject_);
        // A discarded reply was never the answer: what was shown of it is
        // taken back, as for a restarted attempt.
        if (end.discarded()) reset_attempt({});
        if (recovery->resumes) {
            resume(notice,
                   recovery->prompt,
                   recovery->kind == ReplyRecoveryKind::OpenTurn
                       ? chunk.open_turn_guidance_item
                       : std::optional<core::llm::ContinuationItem>{},
                   reply);
            return;
        }
        reply.content += notice;
        step_.text_callback(notice);
        if (recovery->kind == ReplyRecoveryKind::ReplyLoop) {
            mark_failed();
            static_cast<void>(append_to_history(std::move(reply)));
            done();
            return;
        }
        // A turn left open past its limit ends as any reply does.
    }

    if (chunk.is_error && chunk.transport_cut) {
        // The cut could not be continued from here — a tool call was in
        // flight, or the turn ran out of recoveries. The answer is what
        // arrived, and the notice says so.
        reply.content += chunk.content;
        step_.text_callback(chunk.content);
        mark_failed();
    }
    if (!chunk.is_error && reply.tool_calls.empty()) {
        if (reply.content.empty()) {
            reply.content = empty_reply_notice(end, subject_);
            step_.text_callback(reply.content);
        } else if (const auto notice = truncation_notice(end, subject_); !notice.empty()) {
            reply.content += notice;
            step_.text_callback(notice);
        }
    }

    core::logging::debug(
        "[Agent] Persisting assistant message: content_len={}, reasoning_len={}, tool_calls_count={}",
        reply.content.size(), reply.reasoning_content.size(), reply.tool_calls.size());
    const bool persist = !agent.is_stop_requested() || !reply.content.empty()
        || !reply.tool_calls.empty();
    if (persist && !append_to_history(reply)) {
        done();
        return;
    }
    // A stopped or failed reply runs no tools and ends the turn.
    if (agent.is_stop_requested() || chunk.is_error) {
        done();
        return;
    }
    if (calls_.empty()) {
        complete(reply);
        return;
    }
    run_tool_batch();
}

void Agent::ReplyStream::record_usage(const core::llm::StreamChunk& chunk) {
    auto& agent = *agent_;
    auto& turn = *step_.turn_state;
    const auto& provider = step_.provider;
    const auto& session_id = step_.session_context.session_id;
    const auto& request = *step_.request;

    const auto usage = provider->get_last_usage();
    std::string model = provider->get_last_model();
    const bool should_estimate_cost = provider->should_estimate_cost();
    if (model.empty()) model = turn.model;
    // A response served fast is priced at fast rates.
    const auto speed = chunk.speed ? chunk.speed->served : core::llm::Speed::Standard;
    const int64_t cost_micro_usd =
        core::budget::estimate_cost_micro_usd(usage, model, should_estimate_cost, speed);
    const auto& actor = step_.turn_callbacks.ledger_actor;
    const std::string ledger_actor = actor.empty() ? std::string("agent") : actor;
    if (usage.has_data()) {
        agent.budget_tracker_->record_event({
            .kind = core::budget::TokenLedgerEventKind::Actual,
            .source = ledger_actor.starts_with("subagent:")
                ? core::budget::TokenLedgerSource::Subagent
                : core::budget::TokenLedgerSource::ModelCall,
            .session_id = session_id,
            .actor = ledger_actor,
            .model = model,
            .usage = usage,
            .should_estimate_cost = should_estimate_cost,
            .billable = should_estimate_cost,
            .speed = speed,
        });
    }
    {
        std::lock_guard lock(agent.conversation_mutex_);
        if (agent.execution_journal_) {
            core::utils::JsonWriter event;
            {
                auto object = event.object();
                event.kv_str("provider", step_.provider_name).comma();
                event.kv_str("model", model).comma();
                if (!request.effort.empty()) event.kv_str("effort", request.effort).comma();
                if (speed == core::llm::Speed::Fast) event.kv_str("speed", "fast").comma();
                core::session::ExecutionJournal::write_token_usage(event, usage);
                event.comma();
                event.kv_bool("failed", chunk.is_error).comma();
                if (chunk.failure_info) {
                    write_failure(event, *chunk.failure_info);
                    event.comma();
                }
                if (chunk.transport_cut) event.kv_bool("transport_cut", true).comma();
                event.kv_str("stop_reason", chunk.stop_reason).comma();
                // Why the provider left the turn open, when it did.
                if (const auto open = open_turn_name(chunk.open_turn); !open.empty()) {
                    event.kv_str("open_turn", open).comma();
                }
                event.kv_bool("incomplete_tool_call", chunk.incomplete_tool_call).comma();
                event.kv_bool("cost_estimated", should_estimate_cost).comma();
                event.kv_num("cost_micro_usd", cost_micro_usd);
            }
            agent.journal_unlocked("usage", event.view());
        }
    }
    agent.session_stats_registry_->record_turn(session_id, model, usage, should_estimate_cost, speed);

    if (!calls_.empty()) {
        const std::size_t count = calls_.size();
        const int64_t completion_cost_micro =
            core::session::SessionStats::estimate_completion_cost_micro_usd(
                model, usage.completion_tokens, should_estimate_cost, speed);
        cost_attribution_.assign(count, {});
        for (std::size_t i = 0; i < count; ++i) {
            cost_attribution_[i] = {
                core::session::SessionStats::split_integer_share<int32_t>(
                    usage.completion_tokens, count, i),
                core::session::SessionStats::split_integer_share<int64_t>(
                    completion_cost_micro, count, i),
            };
        }
    }

    {
        std::lock_guard lock(agent.conversation_mutex_);
        if (!chunk.is_error && usage.prompt_tokens > 0) {
            auto measurement = step_.measurement;
            measurement.prompt_tokens = static_cast<std::size_t>(usage.prompt_tokens);
            agent.conversation_.annotate([&](Conversation::Messages& messages) {
                agent.context_gauge_.record(provider->context_key(turn.model), measurement, messages);
            });
        }
        // Calibrated by the usage just recorded: an estimate can still be
        // far from what the provider counts.
        const auto context_window = agent.context_gauge_.measure(
            agent.conversation_.messages(), {.provider = provider, .model = turn.model});
        agent.efficiency_controller_.record_turn({
            .prompt_tokens = usage.prompt_tokens,
            .completion_tokens = usage.completion_tokens,
            .estimated_history_tokens = context_window.estimated_context_tokens,
            .max_context_tokens = context_window.max_context_tokens,
            .provider_is_local = provider->capabilities().is_local,
            // A cache hit proves it for models the registry lacks.
            .provider_supports_prompt_caching = usage.cached_prompt_tokens > 0
                || (!model.empty() && core::llm::ModelRegistry::instance().supports(
                    model, core::llm::ModelCapability::PromptCaching)),
        });
    }
    if (!chunk.is_error) {
        agent.record_prompt_cache_exchange(PromptCacheTracker::Exchange{
            .provider = provider,
            .provider_name = step_.provider_name,
            .model = turn.model,
            .started_at = step_.started_at,
            .request = step_.request,
            .usage = usage,
            .history_size = step_.history_size,
        });
        // Until the next request the turn waits on its tools, a subagent or
        // the user, while this cache ages.
        if (request.prompt_cache_scope == core::llm::PromptCacheScope::Conversation
            && !agent.is_stop_requested()) {
            agent.turn_cache_keeper().wait_began(step_.turn_callbacks.on_status_log);
        }
    }
}

core::llm::Message Agent::ReplyStream::reply_message(const ReplyEnd& end) const {
    // A stopped or failed reply cannot commit provisional tool calls or
    // opaque continuation state: replaying either would make the next turn
    // depend on a response that never completed.
    const bool uncommitted = end.stop_requested || end.failed;
    core::llm::Message reply;
    reply.role = "assistant";
    // The provider threw the response away: what was shown of it is not part
    // of the conversation, and the request goes again as it stood.
    if (end.discarded()) return reply;
    reply.content = text_;
    if (end.keeps_calls()) reply.tool_calls = calls_;
    reply.reasoning_content = reasoning_;
    reply.reasoning_protocol = reasoning_protocol_;
    if (!uncommitted) reply.continuation_items = continuation_;
    return reply;
}

bool Agent::ReplyStream::resume_advisor(const core::llm::StreamChunk& chunk,
                                        const core::llm::Message& reply) {
    auto& turn = *step_.turn_state;
    const auto advisor_support = turn.provider ? turn.provider->advisor_support() : nullptr;
    if (chunk.is_error || !chunk.server_tool_pending || !step_.request->advisor.has_value()
        || !advisor_support || !advisor_support->can_pause_turn()
        || !turn.recoveries.take_advisor_resume()) {
        return false;
    }
    // The reply keeps the pending call, and its (possibly empty) text stays
    // empty so the turn replays verbatim. No user message is added.
    if (!append_to_history(reply)) {
        done();
        return true;
    }
    later([agent = agent_, step = step_] {
        agent->step(step.text_callback, step.tool_callback, step.done_callback,
                    step.turn_callbacks, step.turn_state);
    });
    return true;
}

void Agent::ReplyStream::resume(const std::string& status,
                                std::string_view prompt,
                                const std::optional<core::llm::ContinuationItem>& native_prompt,
                                const core::llm::Message& reply) {
    if (!status.empty()) show_status(status);
    if (!agent_->apply_to_history_if_turn_current(
            step_.turn_state,
            [&](std::vector<core::llm::Message>& history) {
                if (!reply.content.empty() || !reply.reasoning_content.empty()
                    || !reply.continuation_items.empty()) {
                    history.push_back(reply);
                }
                if (prompt.empty()) return;
                core::llm::Message ask{
                    .role = "user",
                    .content = std::string(prompt),
                    .synthetic = true,
                };
                // The provider's own form of the prompt, which only the
                // model that asked for it reads.
                if (native_prompt) ask.continuation_items.push_back(*native_prompt);
                history.push_back(std::move(ask));
            })) {
        done();
        return;
    }
    take_next_step_later();
}

void Agent::ReplyStream::complete(const core::llm::Message& reply) {
    auto& agent = *agent_;
    auto& turn = *step_.turn_state;
    const auto& callbacks = step_.turn_callbacks;

    // A message the user sent during the turn is answered before the turn is
    // judged complete.
    if (agent.steering_pending()) {
        take_next_step_later();
        return;
    }
    // The reply said what it would do next and ended there. Asked to go on
    // (oh-my-pi's unexpected-stop retry) while it has tools.
    if (!step_.request->tools.empty() && announces_next_action(reply.content)) {
        if (const auto attempt = turn.recoveries.take_unexpected_stop()) {
            continue_with(unexpected_stop_status(*attempt, subject_),
                          std::string(kUnexpectedStopRetryPrompt));
            return;
        }
    }

    const bool mutation_observed =
        turn.auto_turn && agent.auto_turn_coordinator_.mutation_observed(*turn.auto_turn);
    const auto context = agent.session_context_snapshot();
    const auto run_completion_hooks = [&] {
        return core::hooks::evaluate_completion(
            build_stop_hook_payload(reply, agent.get_mode(), mutation_observed),
            context, turn.completion_hooks, {}, turn.change_tracker);
    };
    if (turn.auto_turn && agent.auto_turn_coordinator_.decision(*turn.auto_turn).boost
        && callbacks.on_status_log) {
        callbacks.on_status_log("\n[BOOST · checking evidence and independent verification]\n");
    }
    const auto completion = turn.auto_turn
        ? agent.auto_turn_coordinator_.evaluate_completion(
              *turn.auto_turn,
              reply.content,
              context.workspace_view().primary(),
              run_completion_hooks,
              [agent = agent_, callbacks](std::string_view recipe_id,
                                          const std::filesystem::path& root)
                  -> std::expected<core::verification::Receipt, std::string> {
                  if (!callbacks.allows_tool(core::tools::names::kRunVerification)) {
                      return std::unexpected("Verification is excluded by this turn's tool allowlist.");
                  }
                  return agent->run_verification_recipe(recipe_id, root);
              })
        : run_completion_hooks();
    if (!completion.status.empty()
        && completion.action == core::session::TurnCompletionAction::Complete
        && callbacks.on_status_log) {
        callbacks.on_status_log(std::format("\n[{}]\n", completion.status));
    }
    if (completion.action == core::session::TurnCompletionAction::Continue) {
        turn.prompt_plan.reset();
        continue_with(completion.status, completion.message);
        return;
    }
    if (completion.action == core::session::TurnCompletionAction::Fail) {
        fail_with(completion.message);
        done();
        return;
    }
    // Done, unless a message arrived while completion was judged.
    if (agent.steering_pending_or_close()) {
        take_next_step_later();
        return;
    }
    if (callbacks.on_final_response) callbacks.on_final_response(reply.content);
    if (callbacks.allow_efficiency_rotation) {
        agent.run_efficiency_rotation_if_needed(callbacks.min_context_utilization_for_rotation);
    }
    if (callbacks.allow_background_memory_review) {
        agent.run_memory_background_review(step_.provider->get_last_rate_limit_info(),
                                           callbacks.on_status_log);
    }
    if (callbacks.allow_background_memory_maintenance) {
        // The user reads the answer: an idle moment to recheck memories.
        agent.run_memory_maintenance_async(
            false, [report = callbacks.on_memory_maintenance](std::string message) {
                if (report) report("\n[" + message + "]\n");
            });
    }
    agent.check_auto_compact(callbacks.on_status_log ? callbacks.on_status_log
                                                     : step_.text_callback);
    done();
}

void Agent::ReplyStream::continue_with(std::string_view status, std::string message) {
    show_status(std::format("\n[{}]\n", status));
    if (!append_to_history(core::llm::Message{
            .role = "user",
            .content = std::move(message),
            .synthetic = true,
        })) {
        done();
        return;
    }
    take_next_step_later();
}

void Agent::ReplyStream::fail_with(const std::string& message) {
    const std::string warning = std::format("\n\n[{}]", message);
    mark_failed();
    step_.text_callback(warning);
    static_cast<void>(append_to_history(core::llm::Message{
        .role = "assistant",
        .content = warning,
        .synthetic = true,
    }));
}

void Agent::ReplyStream::run_tool_batch() {
    // Counted because the thread is detached: a tool that never returns must
    // not be able to hang the turn that started it, and a caller about to
    // destroy shared state can wait for it within a bound.
    std::thread(core::utils::DetachedWorkTracker::track(
        [runner = ToolBatchRunner(agent_, ToolBatchRunner::Batch{
             .calls = std::move(calls_),
             .cost_attribution = std::move(cost_attribution_),
             .text_callback = step_.text_callback,
             .tool_callback = step_.tool_callback,
             .done_callback = step_.done_callback,
             .turn_callbacks = step_.turn_callbacks,
             .turn_state = step_.turn_state,
             .session_context = step_.session_context,
             .provider_name = step_.provider_name,
             .request = step_.request,
         })]() mutable { runner.run(); })).detach();
}

void Agent::ReplyStream::show_status(const std::string& status) const {
    if (step_.turn_callbacks.on_status_log) {
        step_.turn_callbacks.on_status_log(status);
    } else {
        step_.text_callback(status);
    }
}

bool Agent::ReplyStream::append_to_history(core::llm::Message message) {
    return agent_->apply_to_history_if_turn_current(
        step_.turn_state,
        [&](std::vector<core::llm::Message>& history) { history.push_back(std::move(message)); });
}

void Agent::ReplyStream::mark_failed() {
    agent_->turn_failed_.store(true, std::memory_order_release);
}

void Agent::ReplyStream::later(std::function<void()> continuation) {
    {
        std::lock_guard lock(continuation_mutex_);
        if (!stream_returned_) {
            pending_continuation_ = std::move(continuation);
            return;
        }
    }
    continuation();
}

void Agent::ReplyStream::take_next_step_later() {
    later([agent = agent_, step = step_] {
        agent->take_next_step(step.text_callback, step.tool_callback, step.done_callback,
                              step.turn_callbacks, step.turn_state);
    });
}

void Agent::ReplyStream::done() const {
    step_.done_callback();
}

} // namespace core::agent
