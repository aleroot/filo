#include "PromptState.hpp"

#include "PromptSeedCodec.hpp"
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

[[nodiscard]] std::string layer_content(const core::context::PromptPlan& plan,
                                        core::context::ContextLayerKind kind) {
    const auto layer = std::ranges::find(plan.layers(), kind, &core::context::ContextLayer::kind);
    return layer == plan.layers().end() ? std::string{} : layer->content;
}

[[nodiscard]] SessionSettings settings_of(const core::context::SessionContext& session,
                                          AgentMode mode,
                                          const core::context::PromptPlan& plan) {
    auto settings = describe_project(plan);
    settings.workspace = core::context::workspace_scope(session.workspace_view());
    settings.mode = mode;
    return settings;
}

/// The memory layer owns what its block is ranked against; this only hands
/// over the conversation.
[[nodiscard]] core::memory::SemanticPromptProjection recall(const PromptSources& sources) {
    return sources.memory.semantic_prompt_projection(
        sources.session,
        core::memory::PromptProjection{
            .relevance_query = core::memory::conversation_relevance_query(sources.conversation),
            .tools = {
                .memory = sources.tools.offers(core::tools::names::kMemory),
                .conversation = sources.tools.offers(core::tools::names::kConversation),
            },
        });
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

SessionSettings describe_project(const core::context::PromptPlan& plan) {
    return SessionSettings{
        .steering = layer_content(plan, core::context::ContextLayerKind::ProjectSteering),
        .skills = layer_content(plan, core::context::ContextLayerKind::SkillCatalog),
    };
}

void PromptState::adopt(Seed seed) {
    frozen_ = std::move(seed);
    stale_ = false;
    recall_again_ = false;
}

void PromptState::invalidate(Memories memories) noexcept {
    stale_ = true;
    if (memories == Memories::Keep) return;
    recall_again_ = true;
    set_aside_.reset();
}

void PromptState::outdate() noexcept {
    if (frozen_.carried) {
        frozen_.outdated = true;
    } else {
        stale_ = true;
    }
}

void PromptState::set_aside() {
    if (!set_aside_ && cached()) set_aside_ = frozen_;
}

bool PromptState::bring_back() {
    if (!set_aside_) return false;
    adopt(std::move(*set_aside_));
    set_aside_.reset();
    return true;
}

std::string PromptState::saved() const {
    return cached() ? encode_prompt_seed(frozen_) : std::string{};
}

bool PromptState::resume(std::string_view saved,
                         std::span<const core::llm::Message> conversation) {
    auto seed = decode_prompt_seed(saved);
    if (!seed || seed->settings.workspace.primary != frozen_.settings.workspace.primary
        || seed->tools != frozen_.tools) {
        return false;
    }
    seed->framing = std::move(frozen_.framing);
    seed->target = std::move(frozen_.target);
    seed->workflows = std::move(frozen_.workflows);
    seed->awaiting_insights = frozen_.awaiting_insights;
    seed->outdated = true;
    adopt(std::move(*seed));
    recheck_project_ = true;
    rewind_announced(conversation);
    return true;
}

void PromptState::take_insights(const PromptSources& sources) {
    if (!frozen_.awaiting_insights) return;
    if (!frozen_.carried) {
        stale_ = true;
        return;
    }
    frozen_.workflows = recall(sources).workflows;
    frozen_.awaiting_insights = false;
}

bool PromptState::reframe(std::shared_ptr<const core::context::PromptFraming> framing,
                          std::string target) {
    const bool same_target = frozen_.target == target;
    frozen_.target = std::move(target);
    if (frozen_.framing && frozen_.framing->same_as(*framing)) return false;
    frozen_.framing = std::move(framing);
    if (same_target) {
        outdate();
    } else {
        invalidate(Memories::Keep);
    }
    return true;
}

core::context::ContextBuilder PromptState::project_builder(
    const core::context::SessionContext& session, AgentMode mode) const {
    return core::context::ContextBuilder(session)
        .with_mode(to_string(mode))
        .with_framing(frozen_.framing)
        .include_project_context(session.include_project_context)
        .include_project_facts(false);
}

void PromptState::refresh(const PromptSources& sources) {
    if (!stale_ && written()) return;
    std::string memory_block;
    if (recall_again_ || frozen_.awaiting_insights || !frozen_.announced_settings) {
        auto memory = recall(sources);
        frozen_.awaiting_insights = memory.awaiting_insights;
        frozen_.workflows = std::move(memory.workflows);
        frozen_.memory_entry_ids = std::move(memory.recalled_entry_ids);
        memory_block = std::move(memory.block);
    } else {
        memory_block = layer_content(frozen_.plan, core::context::ContextLayerKind::Memory);
    }
    frozen_.plan = project_builder(sources.session, sources.mode)
                       .with_tool_selection(sources.tools)
                       .with_memory_prompt(std::move(memory_block))
                       .build_plan();
    if (layer_content(frozen_.plan, core::context::ContextLayerKind::Memory).empty()) {
        frozen_.memory_entry_ids.clear();
    }
    frozen_.prefix = frozen_.plan.render();
    frozen_.settings = settings_of(sources.session, sources.mode, frozen_.plan);
    frozen_.tools = sources.tools;
    frozen_.carried = false;
    frozen_.outdated = false;
    stale_ = false;
    recall_again_ = false;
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
    frozen_.carried = true;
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
    auto now = *frozen_.announced_settings;
    now.mode = mode;
    now.workspace = core::context::workspace_scope(session.workspace_view());
    const bool recheck = std::exchange(recheck_project_, false);
    if (!recheck && now == *frozen_.announced_settings) return std::nullopt;
    // A folder can bring instructions and skills of its own. A new primary
    // rewrites the prompt, which states its own.
    if (recheck
        || (now.workspace.directories != frozen_.announced_settings->workspace.directories
            && now.workspace.primary == frozen_.announced_settings->workspace.primary)) {
        now = settings_of(session, mode, project_builder(session, mode).build_plan());
    }
    auto content = render_session_update(
        *frozen_.announced_settings, now,
        frozen_.framing ? frozen_.framing->mode_rules(to_string(mode)) : std::string{});
    frozen_.announced_settings = std::move(now);
    if (content.empty()) return std::nullopt;
    return announce(std::move(content));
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
    return announce(std::move(content));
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
    forget_announced_settings();
    frozen_.task_state.reset();
    frozen_.announced_task_state.clear();
}

void PromptState::forget_announced_settings() noexcept {
    frozen_.announced_settings.reset();
    frozen_.announcements.clear();
    // The conversation it opened is gone, so writing it again costs nothing.
    frozen_.carried = false;
    if (frozen_.outdated) stale_ = true;
}

core::llm::Message PromptState::announce(std::string content) {
    frozen_.announcements.push_back({
        .message = content,
        .settings = frozen_.announced_settings.value_or(frozen_.settings),
        .task_state = frozen_.announced_task_state,
    });
    return update_message(std::move(content));
}

void PromptState::rewind_announced(std::span<const core::llm::Message> conversation) {
    // A rewind keeps the oldest messages, so the updates left are the first.
    auto& told = frozen_.announcements;
    auto left = told.begin();
    for (const auto& message : conversation) {
        if (left == told.end()) return;
        if (message.synthetic && message.content == left->message) ++left;
    }
    if (left == told.end()) return;
    told.erase(left, told.end());
    if (frozen_.announced_settings) {
        frozen_.announced_settings = told.empty() ? frozen_.settings : told.back().settings;
    }
    if (frozen_.task_state) {
        frozen_.announced_task_state = told.empty() ? *frozen_.task_state : told.back().task_state;
    }
}

void PromptState::restore_project_facts(std::span<const core::llm::Message> conversation) {
    project_facts_.reset();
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
