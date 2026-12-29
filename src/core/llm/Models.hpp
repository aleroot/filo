#pragma once

#include "../changes/FileChange.hpp"
#include "../context/PromptPlan.hpp"
#include "../tools/StrictToolSchema.hpp"
#include "../tools/ToolDefinition.hpp"
#include "Advisor.hpp"
#include "AudioFormat.hpp"
#include "CatalogSku.hpp"
#include "CatalogToolMode.hpp"
#include "DisplaySection.hpp"
#include "FastMode.hpp"
#include "PromptCacheProfile.hpp"
#include "ReasoningCapabilities.hpp"
#include "ResponseFormat.hpp"
#include "../utils/SharedString.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace core::llm {

namespace transport { struct FailureInfo; }

inline constexpr std::uintmax_t kMaxLocalVideoBytes = 100ULL * 1024ULL * 1024ULL;
inline constexpr std::uintmax_t kMaxInlineVideoBytes = 20ULL * 1024ULL * 1024ULL;
/// codex-rs MAX_PROMPT_AUDIO_INPUT_BYTES: the largest recording one audio
/// part may carry.
inline constexpr std::uintmax_t kMaxLocalAudioBytes = 50ULL * 1024ULL * 1024ULL;
/// Responses API: decoded audio one request may carry across every
/// recording, earlier turns included.
inline constexpr std::uintmax_t kMaxRequestAudioBytes = 64ULL * 1024ULL * 1024ULL;

// ---------------------------------------------------------------------------
// TokenUsage — populated by each provider after every LLM call.
// ---------------------------------------------------------------------------
struct TokenUsage {
    int32_t prompt_tokens     = 0;
    int32_t completion_tokens = 0;
    int32_t total_tokens      = 0;  // may be computed as prompt + completion
    int32_t cached_prompt_tokens = 0;
    int32_t cache_creation_prompt_tokens = 0;
    int32_t reasoning_tokens = 0;

    [[nodiscard]] TokenUsage operator+(const TokenUsage& o) const noexcept {
        return {
            .prompt_tokens = prompt_tokens + o.prompt_tokens,
            .completion_tokens = completion_tokens + o.completion_tokens,
            .total_tokens = total_tokens + o.total_tokens,
            .cached_prompt_tokens = cached_prompt_tokens + o.cached_prompt_tokens,
            .cache_creation_prompt_tokens =
                cache_creation_prompt_tokens + o.cache_creation_prompt_tokens,
            .reasoning_tokens = reasoning_tokens + o.reasoning_tokens,
        };
    }
    TokenUsage& operator+=(const TokenUsage& o) noexcept {
        prompt_tokens     += o.prompt_tokens;
        completion_tokens += o.completion_tokens;
        total_tokens      += o.total_tokens;
        cached_prompt_tokens += o.cached_prompt_tokens;
        cache_creation_prompt_tokens += o.cache_creation_prompt_tokens;
        reasoning_tokens += o.reasoning_tokens;
        return *this;
    }
    [[nodiscard]] bool has_data() const noexcept { return prompt_tokens > 0 || completion_tokens > 0; }
};

struct ToolCall {
    int index = -1; // Critical for OpenAI SSE streaming multiple tool calls
    std::string id = {};
    std::string type = "function";
    struct Function {
        std::string name = {};
        std::string arguments = {}; // JSON string
    } function;
};

enum class ContentPartType {
    Text,
    Image,
    Video,
    Audio,
};

/// `data:<mime>;base64,<payload>`: the one spelling of inline media.
[[nodiscard]] std::string make_data_url(std::string_view mime_type,
                                        std::string_view base64_payload);

/// One piece of a message. Media in conversation history is resent with
/// every later request, so it must not depend on what its file holds then:
/// a part that entered history keeps its own bytes, inline in `url` (images)
/// or as an immutable copy at `snapshot` (videos, too large to inline).
struct ContentPart {
    ContentPartType type = ContentPartType::Text;
    std::string text = {};
    /// The file the user or tool named: what the part is called, and the
    /// source of its bytes only while nothing pinned them.
    std::string path = {};
    /// Shared by copies: an inline data URL can hold megabytes, and every
    /// request and save snapshots the conversation it sits in.
    core::utils::SharedString url = {};
    std::string media_id = {};
    std::string mime_type = {};
    std::string detail = "auto";
    /// An immutable copy of `path` taken when the part entered history.
    std::string snapshot = {};

    /// The local file this part's bytes are read from.
    [[nodiscard]] const std::string& media_file() const noexcept {
        return snapshot.empty() ? path : snapshot;
    }

    [[nodiscard]] static ContentPart make_text(std::string value) {
        return ContentPart{
            .type = ContentPartType::Text,
            .text = std::move(value),
        };
    }

    [[nodiscard]] static ContentPart make_image(std::string value,
                                                std::string mime = {},
                                                std::string level = "auto") {
        return ContentPart{
            .type = ContentPartType::Image,
            .path = std::move(value),
            .mime_type = std::move(mime),
            .detail = std::move(level),
        };
    }

    /// An image that carries @p bytes inline, whatever @p value holds later.
    [[nodiscard]] static ContentPart make_pinned_image(std::string value,
                                                       std::string mime,
                                                       std::string_view bytes);

    [[nodiscard]] static ContentPart make_video(std::string value,
                                                std::string mime = {}) {
        return ContentPart{
            .type = ContentPartType::Video,
            .path = std::move(value),
            .mime_type = std::move(mime),
        };
    }

    /// A recording; its bytes are pinned by a snapshot copy, as a video's.
    [[nodiscard]] static ContentPart make_audio(std::string value,
                                                std::string mime = {}) {
        return ContentPart{
            .type = ContentPartType::Audio,
            .path = std::move(value),
            .mime_type = std::move(mime),
        };
    }

    [[nodiscard]] static ContentPart make_image_url(std::string value,
                                                    std::string id = {},
                                                    std::string level = "auto") {
        return ContentPart{
            .type = ContentPartType::Image,
            .url = std::move(value),
            .media_id = std::move(id),
            .detail = std::move(level),
        };
    }

    [[nodiscard]] static ContentPart make_video_url(std::string value,
                                                    std::string id = {}) {
        return ContentPart{
            .type = ContentPartType::Video,
            .url = std::move(value),
            .media_id = std::move(id),
        };
    }

    [[nodiscard]] static ContentPart make_audio_url(std::string value,
                                                    std::string id = {}) {
        return ContentPart{
            .type = ContentPartType::Audio,
            .url = std::move(value),
            .media_id = std::move(id),
        };
    }
};

[[nodiscard]] inline std::string_view media_kind(ContentPartType type) noexcept {
    switch (type) {
        case ContentPartType::Image:
            return "image";
        case ContentPartType::Video:
            return "video";
        case ContentPartType::Audio:
            return "audio";
        case ContentPartType::Text:
            break;
    }
    return "text";
}

[[nodiscard]] inline bool is_media_part(ContentPartType type) noexcept {
    return type == ContentPartType::Image || type == ContentPartType::Video
        || type == ContentPartType::Audio;
}

[[nodiscard]] inline bool is_video_mime(std::string_view mime_type) noexcept {
    return mime_type.starts_with("video/");
}

/// The canonical media type of a recording format any provider takes
/// (AudioInput.hpp), or empty. Which formats a wire sends is its
/// AudioInputPolicy's call.
[[nodiscard]] std::string_view canonical_audio_mime(std::string_view mime) noexcept;

[[nodiscard]] inline bool is_audio_mime(std::string_view mime_type) noexcept {
    return !canonical_audio_mime(mime_type).empty();
}

/// The canonical audio media type a file name says, or empty when it names
/// no recording format. `.webm` stays a video.
[[nodiscard]] std::string_view audio_mime_for_path(const std::filesystem::path& path);

[[nodiscard]] inline bool is_data_url_for_media(ContentPartType type,
                                                std::string_view url) noexcept {
    if (type == ContentPartType::Image) {
        return url.starts_with("data:image/");
    }
    if (type == ContentPartType::Video) {
        return url.starts_with("data:video/");
    }
    if (type == ContentPartType::Audio) {
        return url.starts_with("data:audio/");
    }
    return false;
}

[[nodiscard]] inline bool is_media_reference_url(ContentPartType type,
                                                 std::string_view url) noexcept {
    if (url.empty() || type == ContentPartType::Text) {
        return false;
    }
    return is_data_url_for_media(type, url)
        || url.starts_with("ms://")
        || url.starts_with("http://")
        || url.starts_with("https://");
}

[[nodiscard]] inline std::string_view media_reference(const ContentPart& part) noexcept {
    if (!part.path.empty()) {
        return part.path;
    }
    if (!part.url.empty()) {
        return part.url;
    }
    return {};
}

[[nodiscard]] inline std::string describe_image_attachment(std::string_view path) {
    return "[Attached image: " + std::string(path) + "]";
}

[[nodiscard]] inline std::string describe_video_attachment(std::string_view path) {
    return "[Attached video: " + std::string(path) + "]";
}

[[nodiscard]] inline std::string describe_audio_attachment(std::string_view path) {
    return "[Attached audio: " + std::string(path) + "]";
}

[[nodiscard]] inline std::string describe_media_attachment(ContentPartType type,
                                                           std::string_view path) {
    if (type == ContentPartType::Video) {
        return describe_video_attachment(path);
    }
    if (type == ContentPartType::Audio) {
        return describe_audio_attachment(path);
    }
    return describe_image_attachment(path);
}

[[nodiscard]] inline std::string unavailable_image_attachment_text(std::string_view path) {
    return "[Attached image unavailable: " + std::string(path) + "]";
}

[[nodiscard]] inline std::string unavailable_video_attachment_text(std::string_view path) {
    return "[Attached video unavailable: " + std::string(path) + "]";
}

[[nodiscard]] inline std::string unavailable_audio_attachment_text(std::string_view path) {
    return "[Attached audio unavailable: " + std::string(path) + "]";
}

[[nodiscard]] inline std::string unavailable_media_attachment_text(ContentPartType type,
                                                                   std::string_view path) {
    if (type == ContentPartType::Video) {
        return unavailable_video_attachment_text(path);
    }
    if (type == ContentPartType::Audio) {
        return unavailable_audio_attachment_text(path);
    }
    return unavailable_image_attachment_text(path);
}

struct EncodedMediaPart {
    ContentPartType type = ContentPartType::Image;
    std::string path = {};
    core::utils::SharedString url = {};
    std::string media_id = {};
    std::string mime_type = {};
    std::string base64_data = {};
    std::string detail = "auto";

    [[nodiscard]] std::string data_url() const {
        if (!url.empty()) {
            return url;
        }
        return make_data_url(mime_type, base64_data);
    }

    // Remote or provider references only. A data URL also keeps `url` so
    // OpenAI-style serializers can pass it through, but its bytes live in
    // `base64_data` and it is not a URL reference.
    [[nodiscard]] bool is_url_reference() const noexcept {
        return !url.empty() && base64_data.empty();
    }
};

using EncodedImagePart = EncodedMediaPart;

struct InlineDataUrl {
    std::string mime_type;
    std::string base64_data;
    std::size_t decoded_size = 0;
};

// `data:<mime>;base64,<payload>` carries the bytes inline. Anthropic, Gemini,
// and Ollama cannot accept that string as a URL source: their image blocks
// want a media type plus raw base64. Returns nullopt for anything else,
// including a non-base64 data URL.
[[nodiscard]] std::optional<InlineDataUrl> decode_inline_data_url(
    ContentPartType type,
    std::string_view url);

[[nodiscard]] std::optional<EncodedMediaPart> encode_media_part(
    const ContentPart& part,
    std::uintmax_t max_inline_video_bytes = kMaxInlineVideoBytes);

/// Decoded bytes an audio part carries: its data URL's payload, else its
/// local file. nullopt when neither holds any.
[[nodiscard]] std::optional<std::uintmax_t> audio_part_decoded_bytes(
    const ContentPart& part) noexcept;

/// Seconds of sound a RIFF/WAVE file holds, read from its `fmt ` byte rate
/// and its `data` chunk size. nullopt for anything else.
[[nodiscard]] std::optional<double> wav_duration_seconds(std::istream& input);

/// How long an ISO base media file (MP4, MOV, M4V, 3GP) lasts and how many
/// frames a second its video track shows.
struct Mp4Timing {
    /// The movie's length (`mvhd`).
    double seconds = 0;
    /// Frames of the first video track over its length (`stts` samples per
    /// `mdhd` second); 0 when it has none or they cannot be read.
    double frames_per_second = 0;
};

/// The timing of the ISO base media file @p input holds, read from the boxes
/// inside `moov`, wherever in the file it lies. nullopt for anything else.
[[nodiscard]] std::optional<Mp4Timing> mp4_timing(std::istream& input);

/// Responses API audio understanding: about 600 context tokens a minute.
inline constexpr std::size_t kAudioTokensPerSecond = 10;
/// A recording whose length is unknown reserves the 20 minutes one
/// recording may last (codex-rs MAX_AUDIO_SECONDS).
inline constexpr std::size_t kMaxAudioSeconds = 20 * 60;

/// Context tokens an audio part takes: its WAV duration when the header
/// says it, else the full allowance of one recording.
[[nodiscard]] std::size_t estimated_audio_tokens(const ContentPart& part) noexcept;

[[nodiscard]] inline std::optional<EncodedImagePart> encode_image_part(
    const ContentPart& part) {
    if (part.type != ContentPartType::Image) {
        return std::nullopt;
    }
    return encode_media_part(part);
}

[[nodiscard]] inline bool message_has_image_input(const std::vector<ContentPart>& parts) noexcept {
    for (const auto& part : parts) {
        if (part.type == ContentPartType::Image) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline bool message_has_video_input(const std::vector<ContentPart>& parts) noexcept {
    for (const auto& part : parts) {
        if (part.type == ContentPartType::Video) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline bool message_has_audio_input(const std::vector<ContentPart>& parts) noexcept {
    for (const auto& part : parts) {
        if (part.type == ContentPartType::Audio) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline bool message_has_media_input(const std::vector<ContentPart>& parts) noexcept {
    for (const auto& part : parts) {
        if (is_media_part(part.type)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] std::string render_content_parts_as_text(
    const std::vector<ContentPart>& parts);

[[nodiscard]] inline std::string collapse_text_parts(const std::vector<ContentPart>& parts) {
    std::string text;
    for (const auto& part : parts) {
        if (part.type == ContentPartType::Text) {
            text += part.text;
        }
    }
    return text;
}

// ---------------------------------------------------------------------------
// StreamChunk — represents a single chunk from an LLM streaming response.
// ---------------------------------------------------------------------------
/// ContinuationItem kind of a provider's own opaque checkpoint of a
/// conversation (see ChatRequest::native_compaction). It rides on the last
/// user message a compaction retains; the producing model and endpoint replay
/// it in place of the history it condenses, every other one ignores it and
/// reads Filo's portable text summary instead.
inline constexpr std::string_view kCheckpointContinuationKind = "checkpoint";

/// ContinuationItem kind of a durable reasoning-effort change. The provider
/// owns the wire shape (codex-rs `configuration_update`); the conversation
/// only remembers that the selection changed, and the provider replays it
/// where the change happened.
inline constexpr std::string_view kReasoningEffortContinuationKind =
    "reasoning_effort";

/// ContinuationItem kinds of the standing guidance a provider gives a model
/// that works against a time budget (Filo's `persistent` effort): the mode's
/// instructions, and the budget of the current turn. Like an effort change,
/// they ride on the message where they took effect.
inline constexpr std::string_view kPersistentModeContinuationKind = "persistent_mode";
inline constexpr std::string_view kPersistentBudgetContinuationKind = "persistent_turn_budget";

/// ContinuationItem kind of a provider's own form of the message it rides
/// on. The producing model and endpoint send the item in that message's
/// place; every other one reads the message itself.
inline constexpr std::string_view kNativeMessageContinuationKind = "native_message";

struct ContinuationItem {
    std::string provider = {}; ///< Wire-protocol owner (for example "openai" or "anthropic").
    std::string kind = {};     ///< Kind of the provider item (for example "checkpoint"); informational and forward-compatible.
    std::string payload = {};  ///< Complete provider JSON item, replayed without interpretation.
    std::string origin_model = {}; ///< Canonical producer model; empty in legacy sessions.
    std::string origin_service = {}; ///< Configured provider and endpoint; never a credential.
    /// Retires the latest item of the same kind: recorded only when one
    /// precedes it. Never stored; a recorded item is matched by payload.
    bool retraction = false;
    /// The request's own parameters carry the same setting, so the first such
    /// item of a conversation that has no reply yet is recorded as its
    /// baseline. Never stored.
    bool restates_request = false;
    /// A new conversation's starting setting: later items of the same kind
    /// compare against it, but no wire sends it. Stored.
    bool baseline = false;

    /// Whether a request for @p model on @p service carries this item.
    /// Items recorded before provenance existed go where @p legacy allows.
    [[nodiscard]] bool replays_on(std::string_view model, std::string_view service,
                                  bool legacy) const noexcept {
        if (origin_model.empty() || origin_service.empty()) return legacy;
        return origin_model == model && origin_service == service;
    }
};

[[nodiscard]] bool has_valid_continuation_payload(
    const ContinuationItem& item);

struct AuthenticationRecoveryRequest {
    std::string provider_id;
    std::string reason;
    // True only when the provider rejected the request before producing model
    // output or tool calls, making a post-login replay safe.
    bool retry_safe = false;
};

/// Why a provider left a turn open instead of finishing it. Only a caller
/// that continues turns (ChatRequest::continue_open_turns) receives anything
/// but None: the transport turns a partial answer back into an error for
/// every other caller.
enum class OpenTurn : std::uint8_t {
    None,
    /// The response completed with end_turn=false: the model stopped to
    /// report progress before finishing its turn.
    Unfinished,
    /// The server interrupted the generation; the answer is partial.
    Interrupted,
    /// A content filter blocked the response; the answer is partial.
    ContentFiltered,
    /// The provider ended a response that could not satisfy the request's
    /// schema (Anthropic `schema_enforcement_failed`). Nothing in it may run
    /// or stay in the conversation: the same request is sent again.
    Discarded,
};

struct StreamChunk {
    std::string content = {};           // Text content from the model
    std::string reasoning_content = {}; // Provider-specific thinking/reasoning content
    std::string stop_reason = {};       // Provider terminal reason, populated on final chunks when available
    std::vector<ToolCall> tools = {};   // Tool calls (if any)
    bool is_final = false;         // True if this is the last chunk
    bool is_error = false;         // True if this chunk represents an API/HTTP error
    bool incomplete_tool_call = false; // True if the stream ended mid-tool_use block
    // The provider ended the turn while a tool it runs itself (an advisor
    // consultation) was still pending; sending the same turn again lets it
    // finish. Each wire maps its own signal here (Anthropic: stop_reason
    // "pause_turn"), so the agent never reads a vendor's stop reason.
    bool server_tool_pending = false;
    // Why the provider left the turn open, if it did. The agent continues
    // the turn from what arrived instead of ending it.
    OpenTurn open_turn = OpenTurn::None;
    // What the provider asks the model when that turn goes on. Empty: the
    // conversation is sent again as it stands, and the model resumes.
    std::string open_turn_guidance = {};
    // The provider's own form of that guidance (kNativeMessageContinuationKind),
    // when it does not send it as a user message.
    std::optional<ContinuationItem> open_turn_guidance_item = {};
    std::vector<ContinuationItem> continuation_items = {}; // Opaque signed/encrypted reasoning state
    std::optional<AuthenticationRecoveryRequest> authentication_recovery = {};
    // A provider-side advisor consultation the provider reported. The core
    // never learns which provider ran it, only what it produced.
    std::optional<AdvisorEvent> advisor_event = {};
    // Wire-protocol family that produced reasoning_content (for example
    // "kimi" or "dashscope"). This prevents reasoning text from one provider
    // being replayed through another provider after a live model switch.
    std::string reasoning_protocol = {};
    // True when the transport is discarding the in-progress generation because
    // RetryController is restarting the request. Not a terminal event: Agent
    // clears accumulators and the TUI retracts the live card.
    bool reset_attempt = false;
    // True when the transport lost the stream after the answer had already
    // started, so the answer on screen is a prefix of what the model was
    // writing. The turn can be continued from that prefix; the agent owns the
    // conversation and asks the model to resume.
    bool transport_cut = false;
    // True when the provider refused the request as larger than the model's
    // context window. The agent can compact the conversation and send again.
    bool context_overflow = false;
    // On a final chunk: the speed the response was served at, and why a fast
    // request was not. Empty when the transport did not settle one.
    std::optional<SpeedOutcome> speed = {};

    // Present on transport retries and failures only. Never sent to a model.
    std::shared_ptr<const transport::FailureInfo> failure_info = {};

    // Factory methods for common cases
    [[nodiscard]] static StreamChunk make_final(
        std::string stop_reason = {},
        bool incomplete_tool_call = false,
        OpenTurn open_turn = OpenTurn::None,
        std::string open_turn_guidance = {},
        std::optional<ContinuationItem> open_turn_guidance_item = {}) {
        return StreamChunk{
            .content = {},
            .reasoning_content = {},
            .stop_reason = std::move(stop_reason),
            .tools = {},
            .is_final = true,
            .is_error = false,
            .incomplete_tool_call = incomplete_tool_call,
            .open_turn = open_turn,
            .open_turn_guidance = std::move(open_turn_guidance),
            .open_turn_guidance_item = std::move(open_turn_guidance_item),
        };
    }
    [[nodiscard]] static StreamChunk make_error(std::string message) {
        return StreamChunk{
            .content = std::move(message),
            .reasoning_content = {},
            .stop_reason = {},
            .tools = {},
            .is_final = true,
            .is_error = true,
        };
    }
    [[nodiscard]] static StreamChunk make_attempt_reset(std::string status = {}) {
        StreamChunk chunk;
        chunk.content = std::move(status);
        chunk.reset_attempt = true;
        return chunk;
    }
    [[nodiscard]] static StreamChunk make_authentication_error(
        std::string message,
        AuthenticationRecoveryRequest recovery) {
        StreamChunk chunk = make_error(std::move(message));
        chunk.authentication_recovery = std::move(recovery);
        return chunk;
    }
    [[nodiscard]] static StreamChunk make_content(std::string text) {
        return StreamChunk{
            .content = std::move(text),
            .reasoning_content = {},
            .stop_reason = {},
            .tools = {},
            .is_final = false,
            .is_error = false,
        };
    }
    [[nodiscard]] static StreamChunk make_tools(std::vector<ToolCall> tool_calls) {
        return StreamChunk{
            .content = {},
            .reasoning_content = {},
            .stop_reason = {},
            .tools = std::move(tool_calls),
            .is_final = false,
            .is_error = false,
        };
    }
    [[nodiscard]] static StreamChunk make_reasoning(std::string text) {
        return StreamChunk{
            .content = {},
            .reasoning_content = std::move(text),
            .stop_reason = {},
            .tools = {},
            .is_final = false,
            .is_error = false,
        };
    }
    /// One advisor consultation the provider reported.
    [[nodiscard]] static StreamChunk make_advisor_event(AdvisorEvent event) {
        StreamChunk chunk;
        chunk.advisor_event = std::move(event);
        return chunk;
    }
};

struct Tool {
    std::string type = "function";
    core::tools::ToolDefinition function;
};

/// A change to the tools a conversation declares, recorded on the message
/// after which it took effect. A protocol that accepts tool declarations in
/// the conversation (Kimi `system` messages with `tools` / `unload_tools`)
/// replays them there, so the request's top-level tool list never changes
/// and the provider's prompt cache survives a tool-set change. Every other
/// protocol ignores them and sends the current tools (see ToolDeclarations.hpp).
struct ToolDeclarationChange {
    /// The conversation's first declaration: @c declared is the whole tool
    /// set, sent as the request's top-level tools.
    bool baseline = false;
    /// Unloaded before @c declared is applied. A redefined tool appears in
    /// both lists: a provider refuses to redeclare a tool still declared.
    std::vector<std::string> removed = {};
    std::vector<Tool> declared = {};

    [[nodiscard]] bool empty() const noexcept {
        return !baseline && removed.empty() && declared.empty();
    }
};

/// The prompt size a provider reported for the request a message ended (the
/// request carried the history up to and including that message).
struct ReportedPromptSize {
    std::string target;             ///< LLMProvider::context_key of the request.
    std::size_t prompt_tokens = 0;  ///< 0: nothing was reported.
    std::uint64_t digest = 0;       ///< conversation::Anchor digest of that history.
    /// Filo's estimate of the tools the request offered; nullopt when not recorded.
    std::optional<std::size_t> tool_tokens = {};
};

struct Message {
    std::string role = {};
    std::string content = {};
    std::string name = {};                 // Optional, for tool role
    std::string tool_call_id = {};         // Optional, for tool role
    std::vector<ToolCall> tool_calls = {}; // Optional, for assistant role
    std::string reasoning_content = {};    // Optional provider-specific reasoning text
    std::string reasoning_elapsed = {};    // Display-only phase duration (e.g. "7s"); persisted for resume, never sent upstream
    std::vector<ContentPart> content_parts = {}; // Optional, for multimodal user input
    std::string input_text = {};            // Original editable prompt before mention/media expansion
    bool synthetic = false;                // Internal context record, not a visible user prompt
    std::vector<ContinuationItem> continuation_items = {}; // Opaque provider continuation state
    // Empty for legacy/session-authored messages. New streamed reasoning is
    // tagged with the producing wire protocol so serializers can replay only
    // state they own while the UI remains provider-neutral.
    std::string reasoning_protocol = {};
    // Display-only: net file changes of the agent turn this message ends.
    // Persisted for resume, never sent upstream.
    core::changes::TurnChanges turn_changes = {};
    // Display-only: how the transcript lays this message out (e.g. one section
    // per review comment). Persisted for resume, never sent upstream.
    std::vector<DisplaySection> display_sections = {};
    // Context record: the tools the conversation declared after this message.
    // Persisted; sent only by protocols that declare tools in the conversation.
    ToolDeclarationChange tool_declarations = {};
    // Context record: what the provider measured. Persisted so a resumed
    // session counts its context from a measurement, never sent upstream.
    ReportedPromptSize reported_prompt = {};
    // Live history only. Removing these bytes leaves the saved result's
    // reference and any reminders appended after the preview.
    struct ToolPreview {
        std::size_t offset = 0;
        std::size_t length = 0;
    } tool_preview = {};

    /// Whether the reasoning text came from @p protocol, or from a session
    /// that did not record its origin.
    [[nodiscard]] bool reasoning_from(std::string_view protocol) const noexcept {
        return reasoning_protocol.empty() || reasoning_protocol == protocol;
    }
};

struct ChatRequest {
    std::string model;
    std::vector<Message> messages;
    bool stream = true;
    std::optional<float> temperature;
    std::optional<int> max_tokens;
    std::vector<Tool> tools = {};
    /// Tools the conversation could use but this request does not declare:
    /// on-demand tools it has not loaded yet (core/tools/SelectTools.hpp).
    /// Never sent; `select_tools` loads them, and an `exec` script may call
    /// them directly.
    std::vector<Tool> withheld_tools = {};
    /// The caller rejects any tool call in the reply: `tools` is declared only
    /// because the cached prompt prefix holds it. A protocol says so on the
    /// wire (`tool_choice:"none"`) only where the endpoint is known to accept
    /// it and to keep the cache (Anthropic drops the cached messages, Z.ai and
    /// MiMo document only "auto"), so the caller must still cope with a call.
    bool tool_calls_refused = false;
    ResponseFormat response_format;  ///< For JSON mode / structured outputs
    std::string previous_response_id = {}; ///< Responses API incremental continuation id
    std::string prompt_cache_key = {};     ///< Responses API prompt cache key
    std::string service_tier = {};         ///< Responses API service_tier (e.g. "priority")
    /// The speed the caller asks for (FastMode.hpp). Empty follows the
    /// provider's own default (a configured `service_tier`, a Codex catalog's
    /// default tier); the transport settles it before the request is written,
    /// so a protocol's serializer always sees a value.
    std::optional<Speed> speed = {};
    std::string effort = {};               ///< Optional effort hint ("low"/"medium"/"high"/"max")
    std::string session_id = {};            ///< Internal session scope for accounting/routing decisions
    std::string transport_turn_id = {};     ///< Short-lived provider transport scope for one agent turn
    /// The delegated worker this request belongs to (codex-rs
    /// `x-openai-subagent`). Empty for a conversation's own requests. The
    /// provider's wire decides how to name it, if at all.
    std::string subagent_label = {};
    /// The thread that spawned this conversation (codex-rs
    /// `x-codex-parent-thread-id`). Empty for a conversation the user
    /// started.
    std::string parent_thread_id = {};
    /// The turn that spawned this conversation (codex-rs `parent_turn_id`).
    /// Empty for a conversation the user started.
    std::string parent_turn_id = {};
    /// The first turn of the tree this conversation belongs to (codex-rs
    /// `root_turn_id`). A delegated worker keeps the root of the tree it
    /// belongs to, so the whole tree is attributed to one turn.
    std::string root_turn_id = {};
    /// The conversation this request belongs to. A delegated worker owns its
    /// own conversation: it never continues the thread of the conversation
    /// that spawned it, and it keeps its own prompt cache (codex-rs gives
    /// every subagent session its own thread id). Empty: the provider uses
    /// the request's session id.
    std::string conversation_scope = {};
    /// Conversation whose requests may continue a server-side thread. Only an
    /// agent's own step loop sets it; every other request (keep-warm replays,
    /// side queries, compaction) leaves it empty and is sent unthreaded, so it
    /// can never consume the conversation's thread.
    std::string continuation_scope = {};
    /// The caller continues a turn the provider leaves open (end_turn=false,
    /// or an interrupted response). Only an agent's own step loop sets it;
    /// every other request (compaction, side queries, reviews) would take a
    /// partial answer for a finished one, so an interrupted response reaches
    /// it as an error.
    bool continue_open_turns = false;
    /// Ask for the provider's own checkpoint of `messages` instead of a reply
    /// (only when ProviderCapabilities::supports_native_compaction). The
    /// answer carries one ContinuationItem of kind kCheckpointContinuationKind.
    bool native_compaction = false;
    /// Which retention the request's prompt prefix is worth (see
    /// PromptCacheTtlPolicy). Only an agent's own top-level step loop marks
    /// its requests Conversation; a keep-warm replay copies the mark.
    PromptCacheScope prompt_cache_scope = PromptCacheScope::Auxiliary;
    /// False when nothing will read this request's prompt prefix again (the
    /// summary of a conversation whose cache has expired): wires that mark
    /// cache breakpoints then send none, since a cache write costs more than
    /// plain input on Anthropic and is pure overhead for a prefix used once.
    bool cache_prefix = true;
    /// Trailing messages only this request carries (an agent's step-budget
    /// notice): the conversation never keeps them, so the next request
    /// diverges right before them. Wires that place a cache breakpoint on the
    /// latest message place it on the last message before these instead; a
    /// cache entry that ends in one of them is never read again.
    std::size_t request_local_messages = 0;
    bool stream_include_usage = false;      ///< Per-request stream usage request (OpenAI-compatible APIs)
    std::unordered_map<std::string, std::string> auth_properties = {}; ///< Provider auth metadata projected into the request lifecycle
    core::context::PromptPlan prompt_plan = {}; ///< Structured stable-to-dynamic system prompt.
    /// Reasoning controls the provider's live catalog reported for `model`.
    /// Model discovery is provider-scoped and never writes to the global
    /// registry, so the transport copies this onto the request (the way it
    /// copies `max_tokens`) to let a serializer honor a model the registry has
    /// never seen. Empty when the provider reported no capability catalog.
    std::optional<ModelReasoningProfile> catalog_reasoning = {};
    /// Serving endpoint's context limit, when its live catalog supplied one.
    std::optional<int> catalog_context_window = {};
    /// The wire ids the live catalog lists behind `model`, with their
    /// per-id request values (ModelInfo::catalog_skus). Empty when it lists none.
    std::vector<CatalogSku> catalog_skus = {};
    /// Wire the serving endpoint declares for this model, when its live catalog
    /// names one. Empty means the provider's default wire. Copied onto the
    /// request for the same reason as `catalog_context_window`: discovery is
    /// provider-scoped and never reaches the global registry.
    std::optional<std::string> catalog_wire_protocol = {};
    /// Set by apply_tool_declarations: `tools` is the conversation's baseline
    /// and each Message::tool_declarations change is sent in place, as a
    /// `system` message with `unload_tools` / `tools`.
    bool tool_declarations_replayed = false;
    /// Output verbosity the serving endpoint's live catalog prescribes for
    /// `model`, sent as `text.verbosity`. Copied for the same reason.
    std::optional<std::string> catalog_verbosity = {};
    /// `service_tier` ids the live catalog accepts for `model`; nullopt when it
    /// does not say. Copied for the same reason.
    std::optional<std::vector<std::string>> catalog_service_tiers = {};
    /// The live catalog's tier for a request that configures none.
    std::string catalog_default_service_tier = {};
    /// The live catalog says this model accepts durable reasoning-effort
    /// updates (codex-rs `supports_reasoning_effort_updates`). Copied for the
    /// same reason as the other catalog fields: discovery is provider-scoped
    /// and never reaches the global registry.
    bool catalog_supports_reasoning_effort_updates = false;
    /// Live catalog's `tool_mode`, when the row names one. Unset: the curated
    /// card decides. A row that names `direct` turns the code harness off.
    std::optional<CatalogToolMode> catalog_tool_mode = {};
    /// The live catalog's replacement for the guidance a model hears after a
    /// content filter blocked its answer. Unset: the wire's own text.
    std::optional<std::string> catalog_content_filter_guidance = {};
    /// A provider-hosted advisor: the provider runs a second model inside this
    /// turn, on its own credential. Only the provider's wire knows how to
    /// declare one, so the request carries the specification and the
    /// provider's adapter renders it.
    std::optional<AdvisorSpec> advisor = {};

    /// The message a breakpoint on "the latest message" belongs on: the last
    /// one before the request-local tail (request_local_messages). Empty when
    /// the request has no message the conversation keeps.
    [[nodiscard]] std::optional<std::size_t> latest_cacheable_message() const noexcept {
        if (request_local_messages >= messages.size()) return std::nullopt;
        return messages.size() - 1 - request_local_messages;
    }
};

[[nodiscard]] inline bool message_has_image_input(const Message& msg) noexcept {
    return message_has_image_input(msg.content_parts);
}

[[nodiscard]] inline bool message_has_video_input(const Message& msg) noexcept {
    return message_has_video_input(msg.content_parts);
}

[[nodiscard]] inline bool message_has_audio_input(const Message& msg) noexcept {
    return message_has_audio_input(msg.content_parts);
}

[[nodiscard]] inline bool message_has_media_input(const Message& msg) noexcept {
    return message_has_media_input(msg.content_parts);
}

[[nodiscard]] inline bool request_has_image_input(const ChatRequest& req) noexcept {
    for (const auto& msg : req.messages) {
        if (message_has_image_input(msg)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline bool request_has_video_input(const ChatRequest& req) noexcept {
    for (const auto& msg : req.messages) {
        if (message_has_video_input(msg)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline bool request_has_audio_input(const ChatRequest& req) noexcept {
    for (const auto& msg : req.messages) {
        if (message_has_audio_input(msg)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline bool request_has_media_input(const ChatRequest& req) noexcept {
    for (const auto& msg : req.messages) {
        if (message_has_media_input(msg)) {
            return true;
        }
    }
    return false;
}

/// Text bytes one message contributes to a serialized request, before JSON
/// syntax and escaping. Media read from disk at serialization time is not
/// counted.
[[nodiscard]] inline std::size_t estimated_message_bytes(const Message& msg) noexcept {
    std::size_t bytes = msg.role.size() + msg.content.size() + msg.name.size()
        + msg.tool_call_id.size() + msg.reasoning_content.size();
    for (const auto& call : msg.tool_calls) {
        bytes += call.id.size() + call.function.name.size() + call.function.arguments.size();
    }
    for (const auto& part : msg.content_parts) bytes += part.text.size() + part.url.size();
    for (const auto& item : msg.continuation_items) bytes += item.payload.size();
    return bytes;
}

/// Capacity a serializer should reserve for @p req: its system prompt, tools
/// and (unless @p include_messages is false) messages, plus headroom for
/// JSON syntax and escaping. A body holding the whole conversation that grows
/// by doubling instead copies itself at every step, and each outgrown block
/// stays resident in the allocator's cache. Overestimating costs nothing
/// resident: pages never written are never touched.
[[nodiscard]] inline std::size_t estimated_request_bytes(const ChatRequest& req,
                                                         bool include_messages = true) noexcept {
    std::size_t bytes = 0;
    for (const auto& layer : req.prompt_plan.layers()) bytes += layer.content.size();
    // Tool schemas are rendered at serialization time; a typical one is ~1 KiB.
    bytes += req.tools.size() * 1024;
    if (include_messages) {
        for (const auto& msg : req.messages) bytes += estimated_message_bytes(msg) + 128;
    }
    return bytes + bytes / 8 + 8192;
}

[[nodiscard]] inline bool latest_user_message_has_image_input(const ChatRequest& req) noexcept {
    for (auto it = req.messages.rbegin(); it != req.messages.rend(); ++it) {
        if (it->role == "user") {
            return message_has_image_input(*it);
        }
    }
    return false;
}

[[nodiscard]] inline bool latest_user_message_has_video_input(const ChatRequest& req) noexcept {
    for (auto it = req.messages.rbegin(); it != req.messages.rend(); ++it) {
        if (it->role == "user") {
            return message_has_video_input(*it);
        }
    }
    return false;
}

[[nodiscard]] inline bool latest_user_message_has_media_input(const ChatRequest& req) noexcept {
    for (auto it = req.messages.rbegin(); it != req.messages.rend(); ++it) {
        if (it->role == "user") {
            return message_has_media_input(*it);
        }
    }
    return false;
}

[[nodiscard]] inline std::string message_text_for_display(const Message& msg) {
    if (!msg.content.empty()) {
        return msg.content;
    }
    return render_content_parts_as_text(msg.content_parts);
}

inline void degrade_message_to_text_only(Message& msg) {
    if (msg.content.empty()) {
        msg.content = render_content_parts_as_text(msg.content_parts);
    }
    msg.content_parts.clear();
}

struct MediaDegradationOptions {
    bool images = true;
    bool videos = true;
    bool audio = true;
};

[[nodiscard]] inline bool degrades_media_part(const ContentPart& part,
                                   const MediaDegradationOptions options) noexcept {
    return (options.images && part.type == ContentPartType::Image)
        || (options.videos && part.type == ContentPartType::Video)
        || (options.audio && part.type == ContentPartType::Audio);
}

[[nodiscard]] inline bool message_has_degradable_media_input(
    const Message& msg,
    const MediaDegradationOptions options) noexcept {
    return std::ranges::any_of(msg.content_parts,
                               [&](const ContentPart& part) { return degrades_media_part(part, options); });
}

/// codex-rs mcp_tool_call.rs sanitize_mcp_tool_result_for_model: what a model
/// reads in place of media a tool returned that it cannot take.
[[nodiscard]] std::string omitted_tool_media_note(ContentPartType type);

/// A tool result keeps the media this model takes and its text; each part
/// it cannot take leaves a note saying so, after the result's text.
void degrade_tool_result_media(Message& msg, const MediaDegradationOptions options);

/// Replaces every audio part of @p req with the note that the model does not
/// take audio, where it stood: unlike an unseen image, a recording sent to a
/// model that cannot hear it is refused by the endpoint, even in the latest
/// message.
void omit_audio_inputs(ChatRequest& req);

void degrade_historical_media_inputs(
    ChatRequest& req,
    MediaDegradationOptions options = {});

inline void degrade_historical_image_inputs(ChatRequest& req) {
    degrade_historical_media_inputs(req, {.images = true, .videos = false, .audio = false});
}

inline void degrade_historical_video_inputs(ChatRequest& req) {
    degrade_historical_media_inputs(req, {.images = false, .videos = true, .audio = false});
}

/// Where a wire format can carry media a tool returned (an image `read`
/// opened). Filo stores it on the `tool` message itself.
enum class ToolResultMediaPlacement {
    /// The tool-result block itself accepts media (Anthropic Messages).
    native,
    /// Tool messages are text-only, but a user message may follow them: the
    /// media moves into one synthetic user message after the run of results.
    follow_up_user,
    /// Neither: a user message may not follow a tool message (Mistral). The
    /// tool result keeps its text description only.
    omit,
};

/// Tool-result images one request carries at most. Every read image
/// stays in history, so without a bound a long session outgrows the request
/// limits (Anthropic: 32 MB body, 2000 px per side above 20 images; Gemini:
/// 20 MB inline) and every later turn fails. The bytes are raw file bytes:
/// base64 adds a third, which still leaves room for the conversation.
inline constexpr std::size_t kMaxToolResultImages = 20;
inline constexpr std::uintmax_t kMaxToolResultImageBytes = 10 * 1024 * 1024;

/// Detaches the oldest tool-result media once they exceed the budget above
/// (MediaWindow.hpp); each detached result says how to view the file again.
void bound_tool_result_media(ChatRequest& req);

/// Rewrites media on `tool` messages for a wire format that cannot carry it
/// there. Deterministic in the history, so every request of a conversation
/// rewrites the same prefix the same way and prompt caches still match.
void place_tool_result_media(ChatRequest& req, ToolResultMediaPlacement placement);

/// The single entry point a provider calls: bounds the tool-result media of
/// a request, then places it where `placement` says the wire format can
/// carry it. A format that omits it skips the bound, whose notes would
/// promise a view the model never had.
inline void fit_tool_result_media(ChatRequest& req, ToolResultMediaPlacement placement) {
    if (placement != ToolResultMediaPlacement::omit) bound_tool_result_media(req);
    place_tool_result_media(req, placement);
}

[[nodiscard]] inline std::size_t count_image_inputs(const ChatRequest& req) noexcept {
    std::size_t count = 0;
    for (const auto& message : req.messages) {
        for (const auto& part : message.content_parts) {
            if (part.type == ContentPartType::Image) {
                ++count;
            }
        }
    }
    return count;
}

/// Replaces the oldest image parts with a text placeholder once a request
/// exceeds the provider's per-request image @p limit (MediaWindow.hpp).
void bound_image_inputs(ChatRequest& req, std::size_t limit);

struct Serializer {
    enum class ReasoningContentPolicy {
        Omit,
        NonEmptyOwned,
        EveryAssistant,
    };

    // How owned assistant reasoning is represented in the messages array.
    // SiblingField is the OpenAI-compatible `reasoning_content` key; ThinkingBlocks
    // is the typed content-array shape (`thinking` + `text`).
    enum class ReasoningContentLayout {
        SiblingField,
        ThinkingBlocks,
    };

    enum class EmptyAssistantContentPolicy {
        Null,
        EmptyStringWhenReasoning,
        EmptyString,
    };

    enum class SystemPromptLayout {
        Leading,
        DynamicTail,
    };

    /// How an `input_audio` part carries its recording: OpenAI's raw base64
    /// beside a `format` name, or a `data:` URL naming the media type.
    enum class AudioPartShape {
        Base64AndFormat,
        DataUrl,
    };

    struct PromptCacheAnchors {
        bool first_system_message = false;
        bool latest_message = false;
        bool last_tool = false;
    };

    struct Options {
        // Vendor extension: providers disagree on whether historical assistant
        // reasoning is forbidden, replayed only when present, or structurally
        // required even when empty. Disabled by default. `reasoning_protocol`
        // identifies the wire family that owns non-empty replay state.
        ReasoningContentPolicy reasoning_content_policy =
            ReasoningContentPolicy::Omit;
        ReasoningContentLayout reasoning_layout =
            ReasoningContentLayout::SiblingField;
        std::string reasoning_protocol;
        // OpenAI-compatible endpoints disagree on the representation of an
        // assistant turn that has no visible text. Some require an empty
        // string for every assistant turn, including tool-call-only turns.
        EmptyAssistantContentPolicy empty_assistant_content_policy =
            EmptyAssistantContentPolicy::Null;
        // OpenAI-compatible providers do not all agree on completion-budget
        // spelling.
        std::string max_tokens_field = "max_tokens";
        // Some providers need provider-specific schema normalization.
        std::function<std::string(std::string_view, bool)> transform_tool_schema;
        std::function<std::optional<std::string>(const Tool&)> serialize_tool_override;
        // When set, tool schemas are projected into the provider's
        // constrained-decoding subset and flagged strict, so the sampler cannot
        // emit an out-of-shape argument. A tool whose contract does not survive
        // the projection is sent permissively instead of weakened.
        std::optional<core::tools::schema::StrictDialect> strict_tools;
        // The endpoint honours `tool_choice:"none"` without losing the cached
        // prefix, so ChatRequest::tool_calls_refused is sent as that.
        bool supports_tool_choice_none = false;
        // Provider-neutral cache anchors. Protocol adapters opt in and own the
        // wire contract; the shared serializer only applies the requested JSON
        // annotation to the selected content/tool objects.
        PromptCacheAnchors prompt_cache;
        // A trailing system message is not universally accepted. Protocols
        // must opt in after verifying their endpoint's message-order contract.
        SystemPromptLayout system_prompt_layout = SystemPromptLayout::Leading;
        // Recordings outside this policy, and every recording when it
        // carries none (the default), are sent as the note saying why.
        AudioInputPolicy audio;
        AudioPartShape audio_shape = AudioPartShape::Base64AndFormat;
        std::uintmax_t max_inline_video_bytes = kMaxInlineVideoBytes;
    };

    /// One tool in the Chat Completions `tools` shape, without a cache anchor.
    static std::string serialize_tool(const Tool& tool, const Options& options);

    /// The `system` messages that replay one recorded declaration change:
    /// unloads first, in a message of their own (an endpoint refuses both in
    /// one message, and a redefined tool must be unloaded before it is
    /// declared again).
    static void append_tool_declaration_messages(std::string& payload,
                                                 const ToolDeclarationChange& change,
                                                 const Options& options);

    static std::string serialize(const ChatRequest& req);

    static std::string serialize(const ChatRequest& req, const Options& options);
};

} // namespace core::llm
