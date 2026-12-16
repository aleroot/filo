#include "ModelGuidance.hpp"

#include <array>
#include <charconv>

namespace core::context {

namespace {

// ── OpenAI GPT ─────────────────────────────────────────────────────────────
// GPT-5 and later follow instructions literally. Read that way, "do not edit
// unless asked" turns a reported bug into a report, and "skipped steps go in
// the first sentence" headlines every answer with what was not done. The
// Codex client gives these models the opposite defaults (codex-rs
// models-manager models.json, model_messages.instructions_template:
// "Autonomy and persistence", "Rules for getting work done"); this profile
// carries those defaults in Filo's words and tool vocabulary.

[[nodiscard]] bool equals_ignoring_ascii_case(std::string_view text,
                                              std::string_view lower) noexcept {
    if (text.size() != lower.size()) return false;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        const char folded = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
        if (folded != lower[i]) return false;
    }
    return true;
}

/// The generation of an OpenAI GPT id (gpt-5.6-terra → 5, openai/gpt-6 → 6),
/// or 0 for anything else.
[[nodiscard]] int openai_gpt_generation(std::string_view model_id) noexcept {
    if (const auto slash = model_id.rfind('/'); slash != std::string_view::npos) {
        model_id.remove_prefix(slash + 1);
    }
    constexpr std::string_view kPrefix = "gpt-";
    if (model_id.size() <= kPrefix.size()
        || !equals_ignoring_ascii_case(model_id.substr(0, kPrefix.size()), kPrefix)) {
        return 0;
    }
    model_id.remove_prefix(kPrefix.size());
    int generation = 0;
    const auto parsed =
        std::from_chars(model_id.data(), model_id.data() + model_id.size(), generation);
    return parsed.ec == std::errc{} ? generation : 0;
}

/// gpt-5, gpt-5.6-terra, gpt-6.2-sol, openai/gpt-6...; not gpt-4o or gpt-oss.
[[nodiscard]] bool is_openai_gpt_5_or_later(std::string_view model_id) noexcept {
    return openai_gpt_generation(model_id) >= 5;
}

/// gpt-6, gpt-6.2-astra, openai/gpt-6.2-sol...
[[nodiscard]] bool is_openai_gpt_6_or_later(std::string_view model_id) noexcept {
    return openai_gpt_generation(model_id) >= 6;
}

constexpr std::array kOpenAIGptRules{
    WorkingRuleOverride{
        .rule = WorkingRule::ReportedProblems,
        .text = "When the user reports a bug, points out a mistake, or finds an unmet "
                "requirement, assume they want it fixed: investigate, fix, and verify. Answer "
                "without editing only when the user asks just for an explanation or a "
                "diagnosis, or tells you not to change anything.",
    },
    WorkingRuleOverride{
        .rule = WorkingRule::EvidenceBeforeClaims,
        .text = "\"Done\", \"fixed\", or \"verified\" requires evidence observed this "
                "session: tool output, the file as it now reads, a passing command; never "
                "present a workaround as a fix. Lead with what you did and found. State "
                "anything that failed or is still unverified once, plainly, after the "
                "result. Never add what you did not do or what remains unchanged, such as \"no "
                "code changed\" or \"no files were edited\", unless the user asked.",
    },
};

constexpr char kOpenAIGptInstructionText[] =
    "\n\n[Model guidance]\n"
    "- When the user asks for new work or a fix, own it end to end: implement, verify, and "
    "report the result. Do not stop at a plan, a description of what you could do, an offer "
    "to do it, or a partial answer while authorized, in-scope work remains.\n"
    "- When the user follows up, questions your approach, or points out a mistake, carry the "
    "work through to a useful result instead of only acknowledging or explaining it.\n"
    "- Do not invent requirements, precautions, or approval steps that block or narrow the "
    "work. A precaution you chose, or a rule from an earlier task, binds only when the user, "
    "the project's instructions, or a real technical dependency requires it.\n"
    "- Before finishing, check the result against what the user asked for and complete "
    "anything still pending that you can do.\n"
    "- The current mode's limits still apply: in PLAN or RESEARCH mode, finishing the work "
    "means a complete plan or answer, not edits.";
constexpr std::string_view kOpenAIGptInstructions = kOpenAIGptInstructionText;

// GPT-6 delegates on its own and over-delegates under prompts written for
// other models: a subagent to scout before any search of its own, one
// subagent for one small job. oh-my-pi gives the GPT-6 line a "restrained"
// delegation tier for this (catalog rules classes/openai.kdl delegation-bias,
// prompts/system/system-prompt.md).
constexpr char kGpt6DelegationText[] =
    "\n- Work inline first. Delegate to a subagent only when two or more independent parts of "
    "the work each need more than a handful of your own tool calls, or reading them yourself "
    "would flood your context, and decide after your own first searches and reads, never "
    "before them. Do not open with a subagent that explores, and do not delegate a single part, "
    "a small edit, or a direct question.";

template <std::size_t A, std::size_t B>
[[nodiscard]] consteval std::array<char, A + B - 1> join(const char (&a)[A], const char (&b)[B]) {
    std::array<char, A + B - 1> joined{};
    for (std::size_t i = 0; i + 1 < A; ++i) joined[i] = a[i];
    for (std::size_t i = 0; i < B; ++i) joined[A - 1 + i] = b[i];
    return joined;
}

constexpr auto kOpenAIGpt6InstructionText = join(kOpenAIGptInstructionText, kGpt6DelegationText);
constexpr std::string_view kOpenAIGpt6Instructions(kOpenAIGpt6InstructionText.data(),
                                                   kOpenAIGpt6InstructionText.size() - 1);

// ── Qwen4-Max ──────────────────────────────────────────────────────────────
// Qwen Code gives qwen4-max one extra line in its main-session prompt
// (prompts.ts QWEN4_MAX_PLAIN_LANGUAGE_GUIDANCE, #19084): left alone, the
// model writes figurative progress updates and invents labels for things.

/// qwen4-max under any vendor prefix, matched exactly like Qwen Code.
[[nodiscard]] bool is_qwen4_max(std::string_view model_id) noexcept {
    if (const auto slash = model_id.rfind('/'); slash != std::string_view::npos) {
        model_id.remove_prefix(slash + 1);
    }
    return equals_ignoring_ascii_case(model_id, "qwen4-max");
}

constexpr std::string_view kQwen4MaxInstructions =
    "\n\n[Model guidance]\n"
    "- Plain language: use plain, literal language in replies and progress updates. State the "
    "actual behavior, cause, or result in ordinary technical terms. Replace figurative "
    "phrasing, personification, and invented labels with direct descriptions. Use metaphors "
    "and analogies only when the user asks for them or the requested genre calls for them.";

// ── Registry ───────────────────────────────────────────────────────────────
// First match wins: list narrower profiles before broader ones.
constexpr std::array kProfiles{
    ModelGuidance{
        .name = "openai_gpt6",
        .matches = is_openai_gpt_6_or_later,
        .rule_overrides = kOpenAIGptRules,
        .instructions = kOpenAIGpt6Instructions,
    },
    ModelGuidance{
        .name = "openai_gpt",
        .matches = is_openai_gpt_5_or_later,
        .rule_overrides = kOpenAIGptRules,
        .instructions = kOpenAIGptInstructions,
    },
    ModelGuidance{
        .name = "qwen4_max",
        .matches = is_qwen4_max,
        .rule_overrides = {},
        .instructions = kQwen4MaxInstructions,
    },
};

} // namespace

std::span<const ModelGuidance> model_guidance_profiles() noexcept {
    return kProfiles;
}

const ModelGuidance* find_model_guidance(std::string_view model_id) noexcept {
    for (const auto& profile : model_guidance_profiles()) {
        if (profile.matches(model_id)) return &profile;
    }
    return nullptr;
}

} // namespace core::context
