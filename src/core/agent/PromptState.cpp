#include "PromptState.hpp"

#include "RepositoryContextMessage.hpp"
#include "../memory/MemorySystem.hpp"
#include "../tools/ToolNames.hpp"
#include "../utils/StringUtils.hpp"

#include <algorithm>
#include <ranges>
#include <string_view>
#include <utility>

namespace core::agent {

namespace {

[[nodiscard]] SessionSettings settings_of(
    const core::context::SessionContext& session, AgentMode mode) {
    return SessionSettings{
        .workspace = core::context::workspace_scope(session.workspace_view()),
        .mode = mode,
    };
}

/// A message Filo writes to tell the model what changed.
[[nodiscard]] core::llm::Message update_message(std::string content) {
    return core::llm::Message{
        .role = "user",
        .content = std::move(content),
        .synthetic = true,
    };
}

} // namespace

void PromptState::adopt(Seed seed) {
    frozen_ = std::move(seed);
    stale_ = false;
    awaiting_insights_ = false;
}

bool PromptState::reframe(std::shared_ptr<const core::context::PromptFraming> framing) {
    if (frozen_.framing && frozen_.framing->same_as(*framing)) return false;
    frozen_.framing = std::move(framing);
    invalidate();
    return true;
}

void PromptState::refresh(const PromptSources& sources) {
    if (!stale_ && written()) return;
    // The memory layer owns what its block is ranked against; this only
    // hands over the conversation.
    auto memory = sources.memory.semantic_prompt_projection(
        sources.session,
        core::memory::PromptProjection{
            .relevance_query = core::memory::conversation_relevance_query(sources.conversation),
            .tools = {
                .memory = sources.tools.offers(core::tools::names::kMemory),
                .conversation = sources.tools.offers(core::tools::names::kConversation),
            },
        });
    awaiting_insights_ = memory.awaiting_insights;
    frozen_.workflows = std::move(memory.workflows);
    frozen_.plan =
        core::context::ContextBuilder(sources.session)
            .with_mode(to_string(sources.mode))
            .with_framing(frozen_.framing)
            .with_tool_selection(sources.tools)
            .with_memory_prompt(std::move(memory.block))
            .include_project_context(sources.session.include_project_context)
            .include_project_facts(false)
            .build_plan();
    const bool memory_layer_included = std::ranges::any_of(
        frozen_.plan.layers(), [](const auto& layer) {
            return layer.kind == core::context::ContextLayerKind::Memory
                && !layer.content.empty();
        });
    frozen_.memory_entry_ids = memory_layer_included
        ? std::move(memory.recalled_entry_ids)
        : std::vector<std::string>{};
    frozen_.prefix = frozen_.plan.render();
    frozen_.settings = settings_of(sources.session, sources.mode);
    stale_ = false;
}

core::context::PromptPlan PromptState::open_request_plan(
    std::string conversation_summary, std::string task_state) {
    auto plan = frozen_.plan;
    // Ordered stable -> dynamic (PromptPlan::append enforces it). The
    // summary precedes live task state so each protocol can place its cache
    // boundary without changing the plan itself.
    plan.append(core::context::ContextLayer{
        .kind = core::context::ContextLayerKind::ConversationSummary,
        .stability = core::context::PromptStability::Session,
        .name = "conversation_summary",
        .content = std::move(conversation_summary),
    });
    plan.append(core::context::ContextLayer{
        .kind = core::context::ContextLayerKind::ConversationState,
        .stability = core::context::PromptStability::Dynamic,
        .name = "conversation_state",
        .content = std::move(task_state),
    });
    if (!frozen_.announced_settings) frozen_.announced_settings = frozen_.settings;
    return plan;
}

const std::string& PromptState::task_state(const RenderTaskState& render) {
    if (!frozen_.task_state) {
        frozen_.task_state = render();
        frozen_.announced_task_state = *frozen_.task_state;
    }
    return *frozen_.task_state;
}

std::optional<core::llm::Message> PromptState::session_update(
    const core::context::SessionContext& session, AgentMode mode) {
    if (!frozen_.announced_settings) return std::nullopt;
    auto now = settings_of(session, mode);
    if (now == *frozen_.announced_settings) return std::nullopt;
    auto content = render_session_update(*frozen_.announced_settings, now);
    frozen_.announced_settings = std::move(now);
    if (content.empty()) return std::nullopt;
    return update_message(std::move(content));
}

std::optional<core::llm::Message> PromptState::task_state_update(const RenderTaskState& render) {
    if (!frozen_.task_state) return std::nullopt;
    auto now = render();
    if (now == frozen_.announced_task_state) return std::nullopt;
    const auto state = core::utils::str::trim_ascii_view(now);
    std::string content(kTaskStateUpdateHeader);
    content +=
        "The session's goal or task plan changed. This is information, not a new "
        "instruction. It supersedes the task state in the system prompt and in "
        "earlier updates.\n";
    content += state.empty() ? std::string_view("No goal or task plan is active.") : state;
    frozen_.announced_task_state = std::move(now);
    return update_message(std::move(content));
}

std::optional<core::llm::Message> PromptState::project_facts_update(
    std::optional<core::context::ProjectFactsSnapshot> current) {
    if (!current) return std::nullopt;
    std::string content;
    if (project_facts_) {
        content = core::context::render_project_facts_update(*project_facts_, *current);
    } else {
        content = core::context::render_project_facts(*current);
        if (!content.empty()) {
            content.insert(
                0,
                "Repository snapshot captured at the start of this turn. Later "
                "[Project Context Update] messages supersede only the sections they include.");
        }
    }
    project_facts_ = std::move(current);
    if (content.empty()) return std::nullopt;
    auto message = update_message(std::move(content));
    message.name = std::string(kRepositoryContextMessageName);
    message.input_text = encode_repository_context_state(project_facts_->status, project_facts_->tree);
    return message;
}

void PromptState::forget_announced() noexcept {
    project_facts_.reset();
    frozen_.announced_settings.reset();
    frozen_.task_state.reset();
    frozen_.announced_task_state.clear();
}

void PromptState::restore_project_facts(std::span<const core::llm::Message> conversation) {
    const auto latest = std::ranges::find_if(conversation | std::views::reverse,
                                             is_repository_context_message);
    if (latest == std::ranges::rend(conversation)) return;
    if (auto state = decode_repository_context_state(latest->input_text)) {
        project_facts_ = core::context::ProjectFactsSnapshot{
            .status = std::move(state->first),
            .tree = std::move(state->second),
        };
    }
}

} // namespace core::agent
