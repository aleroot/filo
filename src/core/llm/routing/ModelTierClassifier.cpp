#include "ModelTierClassifier.hpp"

#include "../../utils/DetachedWorkTracker.hpp"
#include "../LLMProvider.hpp"

#include <algorithm>
#include <cctype>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>

namespace core::llm::routing {

namespace {

// What the classifier reads: enough to see the task, bounded so a prompt
// carrying whole files does not make every turn pay for reading them twice.
constexpr std::size_t kMaxPromptBytes = 4000;
constexpr std::size_t kMaxPreviousReplyBytes = 1500;

constexpr std::string_view kInstructions =
    "You choose which model tier should handle the next turn of a coding agent.\n"
    "\n"
    "Tiers:\n"
    "- fast: no real work. Greetings, thanks, a yes/no answer, or one mechanical step "
    "already agreed on (commit, push, rename) that needs no investigation.\n"
    "- balanced: a contained task. A focused change in known code, explaining code, a quick "
    "lookup, running and fixing a test.\n"
    "- powerful: open-ended or high-stakes work. Debugging an unknown cause, investigation, "
    "design or architecture, changes across several files, research, review, or anything "
    "where a careless answer would be costly.\n"
    "\n"
    "When the message approves or continues earlier work (\"ok\", \"proceed\", \"go ahead\"), "
    "judge the work it starts, using the previous assistant reply.\n"
    "Do not answer the user's message. Answer with exactly one word: fast, balanced or powerful.";

[[nodiscard]] bool is_utf8_continuation(char byte) noexcept {
    return (static_cast<unsigned char>(byte) & 0xC0) == 0x80;
}

/// The first @p bytes of @p text, never ending inside a character.
[[nodiscard]] std::string_view utf8_head(std::string_view text, std::size_t bytes) noexcept {
    if (text.size() <= bytes) return text;
    while (bytes > 0 && is_utf8_continuation(text[bytes])) --bytes;
    return text.substr(0, bytes);
}

/// The last @p bytes of @p text, never starting inside a character.
[[nodiscard]] std::string_view utf8_tail(std::string_view text, std::size_t bytes) noexcept {
    if (text.size() <= bytes) return text;
    std::size_t start = text.size() - bytes;
    while (start < text.size() && is_utf8_continuation(text[start])) ++start;
    return text.substr(start);
}

} // namespace

ChatRequest tier_classification_request(std::string_view prompt, std::string_view previous_reply) {
    std::string user;
    if (!previous_reply.empty()) {
        user += "Previous assistant reply (end):\n";
        user += utf8_tail(previous_reply, kMaxPreviousReplyBytes);
        user += "\n\n";
    }
    user += "User message:\n";
    user += utf8_head(prompt, kMaxPromptBytes);

    ChatRequest request;
    request.messages.push_back({.role = "system", .content = std::string(kInstructions)});
    request.messages.push_back({.role = "user", .content = std::move(user)});
    return request;
}

std::optional<Tier> parse_tier_answer(std::string_view answer) noexcept {
    const auto is_noise = [](char ch) {
        return std::isspace(static_cast<unsigned char>(ch)) || ch == '.' || ch == '"' || ch == '`'
            || ch == '*' || ch == '\'';
    };
    while (!answer.empty() && is_noise(answer.front())) answer.remove_prefix(1);
    while (!answer.empty() && is_noise(answer.back())) answer.remove_suffix(1);

    std::string word(answer);
    for (char& ch : word) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (word == "fast") return Tier::Fast;
    if (word == "balanced") return Tier::Balanced;
    if (word == "powerful") return Tier::Powerful;
    return std::nullopt;
}

std::optional<Tier> classify_tier_with_model(std::shared_ptr<LLMProvider> provider,
                                             bool owns_provider,
                                             ChatRequest request,
                                             std::chrono::milliseconds timeout,
                                             const std::atomic<bool>& stop) {
    // How often a wait looks at @p stop.
    constexpr auto kStopPoll = std::chrono::milliseconds{50};

    // The worker owns everything it touches, so it may outlive this call.
    struct Call {
        std::mutex mutex;
        std::condition_variable finished;
        bool done = false;
        bool failed = false;
        std::string answer;
    };
    auto call = std::make_shared<Call>();
    if (stop.load(std::memory_order_acquire)) return std::nullopt;

    std::thread(core::utils::DetachedWorkTracker::track(
        [provider, request = std::move(request), call] {
        bool failed = false;
        std::string answer;
        try {
            provider->stream_response(request, [&](const StreamChunk& chunk) {
                if (chunk.is_error) failed = true;
                else answer += chunk.content;
            });
        } catch (...) {
            failed = true;
        }
        std::lock_guard lock(call->mutex);
        call->failed = failed;
        call->answer = std::move(answer);
        call->done = true;
        call->finished.notify_all();
    })).detach();

    const auto deadline = std::chrono::steady_clock::now() + timeout;
    std::unique_lock lock(call->mutex);
    while (!call->done) {
        const auto now = std::chrono::steady_clock::now();
        if (stop.load(std::memory_order_acquire) || now >= deadline) {
            lock.unlock();
            if (owns_provider) provider->cancel();
            return std::nullopt;
        }
        call->finished.wait_until(lock, std::min(deadline, now + kStopPoll));
    }
    if (call->failed) return std::nullopt;
    return parse_tier_answer(call->answer);
}

} // namespace core::llm::routing
