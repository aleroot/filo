#pragma once

/**
 * @file GeminiProtocol.hpp
 * @brief Google Gemini streaming API wire protocol.
 *
 * The Gemini API differs from the OpenAI format in several key ways:
 *   - System prompt → `systemInstruction.parts[{text}]` (top-level).
 *   - Messages array is called `contents`; roles are `"user"` / `"model"`.
 *   - Tool definitions use `functionDeclarations`; schema types are uppercase.
 *   - The model name is embedded in the URL path (not in the request body).
 *   - Tool calls arrive **complete** per event (arguments are not streamed).
 *   - Auth is via a `?key=` query param (API key) or `Authorization: Bearer`
 *     (OAuth).
 *   - The stream sometimes ends without a `[DONE]` sentinel; `HttpLLMProvider`
 *     always emits a final `make_final()` chunk when the HTTP response ends.
 */

#include "ApiProtocol.hpp"
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::llm::protocols {

struct GeminiUsageMetadata {
    int32_t prompt_tokens = 0;
    /// `candidatesTokenCount` plus `thoughtsTokenCount`: thinking is billed as output
    /// but Gemini counts it apart from the candidates.
    int32_t completion_tokens = 0;
    /// `thoughtsTokenCount`: the part of completion_tokens spent thinking.
    int32_t reasoning_tokens = 0;
    /// `cachedContentTokenCount`: the part of prompt_tokens served from an implicit or explicit context cache.
    int32_t cached_prompt_tokens = 0;
};

/**
 * @brief Resolve Gemini convenience aliases to concrete model IDs.
 *
 * This mirrors the official Gemini CLI aliases where practical, but defaults
 * to stable production models unless preview selection is requested
 * explicitly or enabled via environment.
 */
[[nodiscard]] std::string
normalize_requested_gemini_model(std::string_view raw_model);

/**
 * @brief Serialise a ChatRequest into the Gemini request body format.
 *
 * Exposed as a free function so it can be unit-tested independently.
 * The `default_model` parameter is unused when the model name is already
 * embedded in the URL; it is accepted for API symmetry.
 */
/**
 * @brief Optional wire additions for Cloud Code Assist variants that mirror a
 *        first-party client (Antigravity). Plain Gemini passes none.
 */
struct GeminiRequestExtras {
    /// Recordings the wire carries as `inlineData`; none by default, so
    /// each is sent as the note saying why it is not.
    AudioInputPolicy audio;
    /// Role stamped on `systemInstruction` (empty = omit the field).
    std::string system_instruction_role;
    /// Tag the first `functionCall` of every model turn with the bypass
    /// signature when it has no recorded one (Gemini 3+ rejects unsigned
    /// first calls).
    bool skip_thought_signature_on_first_call = false;
    /// Tag *every* replayed `functionCall` part without a recorded signature
    /// with the bypass signature. The Antigravity hub carries one
    /// `thoughtSignature` per part, so a turn that issued several calls has
    /// all of them signed.
    bool skip_thought_signature_on_all_calls = false;
    /// Replay a model turn's thinking as a leading `{"text":…,"thought":true}`
    /// part when the turn kept a signature, which goes on the first part after
    /// it. The hub does this for Anthropic models, whose thinking blocks must
    /// come back signed; Gemini gets only the signatures.
    bool replay_signed_thoughts = false;
    /// Role of the content carrying a `functionResponse`: the hub sends
    /// `model` for Gemini and `user` for Anthropic models.
    std::string tool_result_role = "model";
    /// Emit the request's fields in the hub's order: `contents`,
    /// `systemInstruction`, `tools`, `labels`, `generationConfig`, `sessionId`.
    bool hub_field_order = false;
    /// Request-level `sessionId` (empty = omit).
    std::string session_id;
    /// Raw JSON object emitted as request-level `labels` (empty = omit).
    std::string labels_json;
    /// Fixed `maxOutputTokens` ceiling: clamps a caller value, and is used
    /// verbatim when the caller sent none.
    std::optional<int> max_output_tokens_cap;
    /// Ask the backend to stream thought summaries (`thinkingConfig.
    /// includeThoughts`). Without it Gemini 3+ still thinks, but the thoughts
    /// are never returned, so the UI shows no reasoning.
    bool include_thoughts = false;
    /// `thinkingConfig.thinkingLevel`: "LOW" / "MEDIUM" / "HIGH", or a
    /// number sent unquoted (the hub sends 100 for `xhigh`). Empty = omit,
    /// i.e. let the backend apply the model default.
    std::string thinking_level;
};

/// Value of `thoughtSignature` that makes Cloud Code Assist skip validation.
/// Only a fallback: it drops the model's own prior reasoning from the replay.
inline constexpr std::string_view kSkipThoughtSignatureValidator =
    "skip_thought_signature_validator";

/// ContinuationItem kind carrying the `thoughtSignature` Gemini attached to
/// one `functionCall`; payload `{"call_id":…,"signature":…}`. Replayed on
/// that call so the model gets its own reasoning back (verified 2026-12-04:
/// the prompt grows by the thought tokens, which the bypass value drops).
inline constexpr std::string_view kThoughtSignatureContinuationKind =
    "thought_signature";

[[nodiscard]] std::string
serialize_gemini_request(const ChatRequest& req, const std::string& default_model,
                         const GeminiRequestExtras* extras = nullptr);

/// The recordings `generateContent` takes as inline data: WAV, MP3, AIFF,
/// AAC, OGG and FLAC, within 16 MB of base64 so the whole request stays
/// under the 20 MB inline limit.
[[nodiscard]] AudioInputPolicy gemini_audio_input() noexcept;

/// GeminiChunkParts::finish_reason of a prompt the API blocked: such a
/// response has a `promptFeedback.blockReason` and no candidate.
inline constexpr std::string_view kGeminiPromptBlocked = "PROMPT_BLOCKED";

/// The implicit prompt cache of a Gemini @p model (ai.google.dev
/// gemini-api/docs/caching, 2026-12-22): `thinkingLevel` leads the cached
/// prefix, so another effort reads none of it. Retention is best effort, and
/// keep-alive requests promise nothing, so the lifetime stays the default
/// estimate; Gemini 4 guarantees that much from 2027-01-12.
[[nodiscard]] PromptCacheProfile gemini_prompt_cache_profile(std::string_view model) noexcept;

/// Content, thought-summary and tool-call parts of one Gemini response object.
struct GeminiChunkParts {
    /// `parts[].text` of ordinary (non-thought) parts.
    std::string content;
    /// `parts[].text` of parts flagged `"thought": true` — the model's
    /// thinking summary, which must never be mixed into the answer.
    std::string reasoning;
    std::vector<ToolCall> tools;
    /// One kThoughtSignatureContinuationKind item per signed `functionCall`.
    std::vector<ContinuationItem> signatures;
    /// `finishReason` as sent (`STOP`, `MAX_TOKENS`, …), or
    /// kGeminiPromptBlocked when `promptFeedback` refused the prompt.
    std::string finish_reason;
    /// `finishMessage`, or the prompt's `blockReason`.
    std::string finish_message;
};

/**
 * @brief Parse a single Gemini SSE data-line JSON chunk.
 *
 * Gemini streaming format:
 *   `data: {"candidates":[{"content":{"role":"model","parts":[{"text":"..."}]}}]}\n\n`
 *
 * Tool calls arrive complete (not streamed), with a synthetic auto-generated id
 * of the form `"call_gemini_N"`.  Pure function — exposed for unit testing.
 * Also accepts an already-extracted response object (Cloud Code Assist wraps
 * the same shape under `response`); callers pass `simdjson::minify(...)` then.
 *
 * @param json_sv  The JSON after stripping the leading `"data: "` prefix.
 * @return Parsed parts.  All empty on malformed or no-op input.
 */
[[nodiscard]] GeminiChunkParts parse_gemini_sse_chunk(std::string_view json_sv);

/**
 * @brief Extract token usage metadata from a Gemini response object.
 *
 * Accepts the bare Gemini/Vertex-style response JSON containing an optional
 * `usageMetadata` object and returns the prompt/completion counts when present.
 */
[[nodiscard]] GeminiUsageMetadata
extract_gemini_usage_metadata(std::string_view json_sv);

/**
 * @brief How a streamed Gemini reply ended, held until the body closes.
 *
 * Gemini has no terminal event: `finishReason` comes on a late chunk, can be
 * followed by others (Antigravity's safety metadata) and was sent on every
 * chunk by older models. So the last one counts, and only once the stream is
 * over. A reply that never named one was cut off.
 */
class GeminiReplyEnd {
public:
    void observe(GeminiChunkParts& parts);
    /// The end of the reply as the agent reads it: the output limit as
    /// `max_tokens`, and an open turn for the endings the Antigravity hub
    /// answers with a new attempt (2.42.0): a malformed call and a content
    /// filter, with what it tells the model, and an unspecified stop. Not
    /// `done` when no finish reason arrived.
    [[nodiscard]] ParseResult close();
    void reset();

private:
    std::string reason_;
    std::string message_;
};

/// Adds one Gemini response object's text, thinking, calls, signatures and
/// usage to @p result, and notes its finish reason in @p end.
void read_gemini_response(std::string_view response_json, GeminiReplyEnd& end,
                          ParseResult& result);

/**
 * @brief Google Gemini streaming API protocol.
 *
 * **Request**: `POST {base_url}/v1beta/models/{model}:streamGenerateContent?alt=sse`
 * (plus `&key=…` if using API key auth).
 *
 * **Response**: `data: {json}\n\n` SSE events.  Each event carries a
 * `candidates[0].content.parts` array with text or `functionCall` parts.
 * Unlike OpenAI, function call arguments are delivered complete in a single event.
 *
 * The only cross-event state is the finish reason (see GeminiReplyEnd).
 */
class GeminiProtocol : public ApiProtocolBase {
public:
    GeminiProtocol() = default;

    void                        prepare_request(ChatRequest& request) override;
    [[nodiscard]] std::string  serialize(const ChatRequest& req) const override;
    [[nodiscard]] cpr::Header  build_headers(const core::auth::AuthInfo& auth) const override;
    [[nodiscard]] std::string  build_url(std::string_view base_url,
                                          std::string_view model) const override;

    [[nodiscard]] std::string_view event_delimiter() const noexcept override { return "\n\n"; }
    [[nodiscard]] ParseResult      parse_event(std::string_view raw_event) override;
    [[nodiscard]] ParseResult      close_stream() override { return reply_end_.close(); }
    [[nodiscard]] bool requires_terminal_event() const noexcept override { return true; }
    void reset_attempt_state() override { reply_end_.reset(); }
    [[nodiscard]] std::string_view name()  const noexcept override { return "gemini"; }
    [[nodiscard]] std::string model_id(std::string_view model) const override;
    /// gemini_audio_input().
    [[nodiscard]] AudioInputPolicy audio_input() const noexcept override;
    [[nodiscard]] PromptCacheProfile prompt_cache_profile(
        std::string_view model) const noexcept override {
        return gemini_prompt_cache_profile(model);
    }

    [[nodiscard]] std::unique_ptr<ApiProtocolBase> clone() const override {
        return std::make_unique<GeminiProtocol>(*this);
    }

private:
    GeminiReplyEnd reply_end_;
};

} // namespace core::llm::protocols
