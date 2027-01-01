cmake_minimum_required(VERSION 3.28...4.3)
# Only the Makefiles presets use the job limiter. A generator override
# (e.g. -G Ninja in CI) must still find its own build tool.
if(CMAKE_GENERATOR STREQUAL "Unix Makefiles" AND FILO_MAKE_PROGRAM)
    set(CMAKE_MAKE_PROGRAM "${FILO_MAKE_PROGRAM}" CACHE FILEPATH "Make program" FORCE)
endif()

project(filo VERSION 0.1.0 LANGUAGES CXX)

if(APPLE)
    enable_language(OBJCXX)
endif()

include(GNUInstallDirs)

set(FILO_GENERATED_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(FILO_GENERATED_VERSION_HEADER
    "${FILO_GENERATED_INCLUDE_DIR}/core/version/Version.hpp")
configure_file(
    cmake/Version.hpp.in
    "${FILO_GENERATED_VERSION_HEADER}"
    @ONLY
)

# The built-in shell command rules are data; embed the JSON verbatim so the
# binary and the documented file can never disagree.
set(FILO_DEFAULT_COMMAND_RULES_JSON
    "${CMAKE_CURRENT_SOURCE_DIR}/src/core/permissions/default_command_rules.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${FILO_DEFAULT_COMMAND_RULES_JSON}")
file(READ "${FILO_DEFAULT_COMMAND_RULES_JSON}" FILO_DEFAULT_COMMAND_RULES)
set(FILO_GENERATED_COMMAND_RULES_SOURCE
    "${FILO_GENERATED_INCLUDE_DIR}/core/permissions/DefaultCommandRules.cpp")
configure_file(
    cmake/DefaultCommandRules.cpp.in
    "${FILO_GENERATED_COMMAND_RULES_SOURCE}"
    @ONLY
)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# Filo has no C++ modules. Left on (the default from C++20 with Ninja), CMake
# scans every source and compiles it with module flags that ccache cannot
# cache: CI recompiled ~685 of 902 translation units on every run.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set_property(GLOBAL PROPERTY USE_FOLDERS ON)
set_property(GLOBAL PROPERTY PREDEFINED_TARGETS_FOLDER "CMake")

option(FILO_ENABLE_PYTHON "Enable embedded Python support via pybind11" ON)
option(FILO_ENABLE_JAVASCRIPT "Enable the JavaScript tool script (exec) via QuickJS" ON)
option(FILO_ENABLE_LLAMACPP "Enable embedded local GGUF inference via llama.cpp" OFF)
option(FILO_ENABLE_IPO "Enable interprocedural optimization for Release-like builds" ON)
option(FILO_ENABLE_NATIVE_TUNING "Enable host-specific CPU tuning (-march=native)" OFF)
option(FILO_ENABLE_TSAN "Enable ThreadSanitizer instrumentation" OFF)
option(FILO_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(FILO_BUILD_INTEGRATION_TESTS
    "Build the integration test binaries (test_integration, test_landrun_native) and their ctest entries" ON)

if(CMAKE_GENERATOR STREQUAL "Xcode")
    set(CMAKE_XCODE_GENERATE_SCHEME ON CACHE BOOL "Generate Xcode schemes" FORCE)
    set(CMAKE_XCODE_GENERATE_TOP_LEVEL_PROJECT_ONLY ON CACHE BOOL
        "Generate only the top-level Xcode project" FORCE)
endif()

include(cmake/CPM.cmake)
include(CheckIPOSupported)

set(_filo_saved_folder "${CMAKE_FOLDER}")
set(CMAKE_FOLDER "Dependencies")

# Add CLI11 for arg parsing
CPMAddPackage("gh:CLIutils/CLI11@2.7.2")

# Add simdjson for MCP communication (replacing nlohmann/json)
CPMAddPackage("gh:simdjson/simdjson@5.5.0")

# Terminal UI
# Pinned to a main commit past v7.0.3 for two fixes no release carries yet:
# #1351 (drain all queued input per frame, so a large paste lands at once) and
# #1384 (print only the cells that changed). Move back to a release tag once
# one includes them.
set(FILO_FTXUI_VERSION 7.1.0)
set(FILO_FTXUI_COMMIT 3008fc004d317e50932c0178876b0021a9a88411)
string(REGEX REPLACE "[^0-9]" "" FILO_FTXUI_ABI_EPOCH "${FILO_FTXUI_VERSION}")
CPMAddPackage(
    NAME FTXUI
    GITHUB_REPOSITORY ArthurSonzogni/FTXUI
    GIT_TAG ${FILO_FTXUI_COMMIT}
    VERSION ${FILO_FTXUI_VERSION})
if(APPLE AND TARGET screen)
    # FTXUI's ref.cpp only forces inline symbol exports for Windows DLLs.
    # On macOS it produces an empty object, which libtool warns about.
    get_target_property(filo_ftxui_screen_sources screen SOURCES)
    list(FILTER filo_ftxui_screen_sources EXCLUDE REGEX "(^|/)src/ftxui/util/ref\\.cpp$")
    set_property(TARGET screen PROPERTY SOURCES "${filo_ftxui_screen_sources}")
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
    foreach(ftxui_target screen dom component)
        if(TARGET ${ftxui_target})
            target_compile_options(${ftxui_target} PRIVATE -Wno-shorten-64-to-32)
        endif()
    endforeach()
endif()
if(TARGET ftxui::ftxui)
    set(FILO_FTXUI_TARGETS ftxui::ftxui)
else()
    set(FILO_FTXUI_TARGETS ftxui::screen ftxui::dom ftxui::component)
endif()

# Add CPR for HTTP requests.
# Use the system-installed libcurl so it has the distro's CA bundle paths
# already baked in — avoids "unable to get local issuer certificate" errors
# that occur when CPR builds its own curl from source without a CA path.
if(APPLE)
    # Let the active SDK resolve the library at link time. An absolute path
    # cached by find_library becomes invalid when Xcode replaces its SDK.
    add_library(CURL::libcurl INTERFACE IMPORTED GLOBAL)
    set_target_properties(CURL::libcurl PROPERTIES
        INTERFACE_LINK_LIBRARIES "-lcurl"
    )
    set(CPR_USE_EXISTING_CURL_TARGET ON CACHE BOOL "" FORCE)
else()
    set(CPR_USE_SYSTEM_CURL ON CACHE BOOL "" FORCE)
endif()
CPMAddPackage(
    NAME cpr
    GITHUB_REPOSITORY libcpr/cpr
    GIT_TAG 1.15.1
    VERSION 1.15.1
    EXCLUDE_FROM_ALL YES
)
if(APPLE AND TARGET cpr)
    # CPR 1.14.2's parameters.cpp and payload.cpp are empty placeholders.
    # ssl_ctx.cpp has definitions only with the OpenSSL backend; macOS uses
    # DarwinSSL by default. Avoid adding empty objects to the static archive.
    get_target_property(filo_cpr_sources cpr SOURCES)
    list(FILTER filo_cpr_sources EXCLUDE REGEX "(^|/)(parameters|payload)\\.cpp$")
    if(NOT CPR_FORCE_OPENSSL_BACKEND)
        list(FILTER filo_cpr_sources EXCLUDE REGEX "(^|/)ssl_ctx\\.cpp$")
    endif()
    set_property(TARGET cpr PROPERTY SOURCES "${filo_cpr_sources}")
endif()

# Add cpp-httplib for HTTP server support.
#
# On AppleClang/Xcode, FindZLIB exposes the SDK's usr/include directory as a
# system include. Passing that path explicitly breaks libc++'s include_next
# checks for C library wrappers such as <cctype> and <cstdio>.
if(APPLE)
    set(HTTPLIB_USE_ZLIB_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
endif()
CPMAddPackage("gh:yhirose/cpp-httplib@0.72.0")

# Unicode algorithms (UAX #29 word segmentation, case folding, normalization).
# Memory recall ranks text with BM25, and a hand-rolled ASCII tokenizer cannot
# segment accented, Cyrillic or CJK prompts. uni-algo is the standard
# dependency-free alternative to ICU: std-library only, no exceptions/RTTI.
CPMAddPackage("gh:uni-algo/uni-algo@1.2.0")

# JavaScript for the tool script (exec). quickjs-ng is one C library with no
# further dependencies. The CLI and examples are not part of Filo. Without it,
# models trained to script their tools are offered direct tools instead.
if(FILO_ENABLE_JAVASCRIPT)
    CPMAddPackage(
        NAME quickjs
        GITHUB_REPOSITORY quickjs-ng/quickjs
        GIT_TAG v0.18.0
        VERSION 0.18.0
        EXCLUDE_FROM_ALL YES
        OPTIONS
            "QJS_BUILD_CLI_STATIC OFF"
            "QJS_BUILD_EXAMPLES OFF"
            "QJS_ENABLE_INSTALL OFF"
    )
endif()

if(FILO_ENABLE_PYTHON)
    set(PYBIND11_FINDPYTHON ON CACHE BOOL "" FORCE)
    CPMAddPackage(
        NAME pybind11
        GITHUB_REPOSITORY pybind/pybind11
        GIT_TAG v3.1.0
        VERSION 3.1.0
    )
endif()

if(FILO_ENABLE_LLAMACPP)
    # llama.cpp declares C++17 as its supported language level and explicitly
    # asks downstreams not to raise it. Isolate the dependency from Filo's
    # C++26 default, then restore the application standard immediately.
    set(_filo_saved_cxx_standard "${CMAKE_CXX_STANDARD}")
    set(CMAKE_CXX_STANDARD 17)
    CPMAddPackage(
        NAME llama_cpp
        GITHUB_REPOSITORY ggml-org/llama.cpp
        GIT_TAG b13661
        EXCLUDE_FROM_ALL YES
        OPTIONS
            "BUILD_SHARED_LIBS OFF"
            "LLAMA_BUILD_COMMON ON"
            "LLAMA_BUILD_TESTS OFF"
            "LLAMA_BUILD_TOOLS OFF"
            "LLAMA_BUILD_EXAMPLES OFF"
            "LLAMA_BUILD_SERVER OFF"
            "LLAMA_OPENSSL OFF"
    )
    set(CMAKE_CXX_STANDARD "${_filo_saved_cxx_standard}")
    unset(_filo_saved_cxx_standard)

    if(TARGET llama-common)
        set(FILO_LLAMACPP_COMMON_TARGET llama-common)
    elseif(TARGET common)
        set(FILO_LLAMACPP_COMMON_TARGET common)
    else()
        message(FATAL_ERROR "llama.cpp did not provide its common utilities target")
    endif()

    # Treat upstream headers as external at the consumer boundary. llama.cpp's
    # public Jinja headers intentionally contain TU-local helpers that otherwise
    # trip Filo's warnings-as-errors policy when included from C++26 sources.
    set_property(TARGET llama ${FILO_LLAMACPP_COMMON_TARGET} PROPERTY SYSTEM TRUE)
endif()

set(CMAKE_FOLDER "${_filo_saved_folder}")
unset(_filo_saved_folder)

set(FILO_CORE_SOURCES
    src/exec/Server.cpp
    src/exec/Daemon.cpp
    src/exec/ApiGateway.cpp
    src/exec/openai/OpenAIChatCompletionStreamEncoder.cpp
    src/exec/Prompter.cpp
    src/exec/ProviderRuntime.cpp
    src/exec/acp/AcpProtocol.cpp
    src/exec/acp/AcpSession.cpp
    src/exec/acp/AcpServer.cpp
    src/core/jsonrpc/StdioLineReader.cpp
    src/core/mcp/McpDispatcher.cpp
    src/core/mcp/McpClientSession.cpp
    src/core/mcp/McpOAuth.cpp
    src/core/mcp/McpConnectionManager.cpp
    src/core/mcp/McpServerStatus.cpp
    src/core/mcp/McpDynamicFeatureTools.cpp
    src/core/mcp/McpTaskManager.cpp
    src/core/mcp/McpRoots.cpp
    src/core/mcp/RemoteActivity.cpp
    src/core/mcp/McpSamplingBridge.cpp
    src/core/mcp/ToolCallResult.cpp
    src/tui/ActivityTimer.cpp
    src/tui/RedrawThrottle.cpp
    src/tui/Autocomplete.cpp
    src/tui/CommandLookup.cpp
    src/tui/Conversation.cpp
    src/tui/CodeBlockRunner.cpp
    src/tui/CodeBlockRunServices.cpp
    src/tui/DiffPreview.cpp
    src/tui/FileSystemPicker.cpp
    src/tui/FileSystemPickerView.cpp
    src/tui/editor/ExternalEditorController.cpp
    src/tui/editor/PromptBuffer.cpp
    src/tui/editor/PromptEditorCatalog.cpp
    src/tui/editor/SystemPromptEditor.cpp
    src/tui/viewer/DiffViewerCatalog.cpp
    src/tui/viewer/ExternalDiffViewerController.cpp
    src/tui/viewer/TerminalDiffViewer.cpp
    src/tui/HistoryComponent.cpp
    src/tui/TranscriptViewport.cpp
    src/tui/ElementLayout.cpp
    src/tui/CellRaster.cpp
    src/tui/FaultBarrier.cpp
    src/tui/MarkdownRenderer.cpp
    src/tui/MarkdownBlockCache.cpp
    src/tui/DocumentLink.cpp
    src/tui/DocumentView.cpp
    src/tui/DocumentImage.cpp
    src/tui/DocumentReader.cpp
    src/tui/DocumentPane.cpp
    src/tui/TerminalImages.cpp
    src/tui/MainApp.cpp
    src/tui/MemoryMenu.cpp
    src/tui/ModelPickerRows.cpp
    src/tui/ModelSelectionHistory.cpp
    src/tui/SubagentSettings.cpp
    src/tui/SubagentSettingsPage.cpp
    src/tui/EffortSettings.cpp
    src/tui/EffortSettingsPage.cpp
    src/tui/ToolSettingsPage.cpp
    src/tui/KeyInput.cpp
    src/tui/MidTurnSubmit.cpp
    src/tui/MouseWheel.cpp
    src/tui/BookmarksPanel.cpp
    src/tui/InlineLineEdit.cpp
    src/tui/SessionPicker.cpp
    src/tui/ThreadTabGestures.cpp
    src/tui/NotesPanel.cpp
    src/tui/PromptsPicker.cpp
    src/tui/WorkActivity.cpp
    src/tui/ThreadRuntime.cpp
    src/tui/ThreadForker.cpp
    src/tui/ForkTabCloser.cpp
    src/tui/ForkTabSweeper.cpp
    src/tui/ThreadModalHost.cpp
    src/tui/PromptCacheDialogs.cpp
    src/tui/PromptCacheWatch.cpp
    src/tui/SessionReplay.cpp
    src/tui/Text.cpp
    src/tui/TextLayout.cpp
    src/tui/TerminalTheme.cpp
    src/tui/PromptInput.cpp
    src/tui/PromptHighlights.cpp
    src/tui/PromptComponents.cpp
    src/tui/SettingsInput.cpp
    src/tui/QuestionDialog.cpp
    src/tui/QuestionDialogController.cpp
    src/tui/QuestionDialogView.cpp
    src/tui/RewindActions.cpp
    src/tui/RewindPicker.cpp
    src/tui/RemoteActivityPanel.cpp
    src/tui/StatusFooterLayout.cpp
    src/tui/ReviewCard.cpp
    src/tui/ToolResultParsing.cpp
    src/tui/UsageDetailsPanel.cpp
    src/tui/UsageResetController.cpp
    src/tui/WorkspaceDetailsPanel.cpp
    src/tui/AnchoredPopover.cpp
    src/tui/McpServersPanel.cpp
    src/tui/AgentsVisualizerPanel.cpp
    src/tui/SelectionClipboardCopier.cpp
    src/tui/SelectionDragTracker.cpp
    src/tui/ModelCatalogStatus.cpp
    src/tui/ModelCatalogWatch.cpp
    src/core/budget/TokenLedger.cpp
    src/core/config/ConfigManager.cpp
    src/core/config/ConfigSource.cpp
    src/core/config/SubagentOverlay.cpp
    src/core/config/ModelChain.cpp
    src/core/config/ConfigDocument.cpp
    src/core/config/ModelDefaultsPersistence.cpp
    src/core/config/SessionModelOverride.cpp
    src/core/llm/providers/RouterProvider.cpp
    src/core/llm/providers/AntigravityModelCatalogSelector.cpp
    src/core/llm/providers/QwenModelCatalogSelector.cpp
    src/core/llm/providers/QwenProvider.cpp
    src/core/llm/providers/QwenRequestBudget.cpp
    src/core/llm/providers/MiniMaxProvider.cpp
    src/core/llm/providers/MiniMaxRequestBudget.cpp
    src/core/llm/AnthropicNativeContent.cpp
    src/core/llm/KimiModelTraits.cpp
    src/core/llm/AntigravityModelTraits.cpp
    src/core/llm/AntigravityUsageClient.cpp
    src/core/llm/CodexUsageClient.cpp
    src/core/llm/ClaudeUsageResets.cpp
    src/core/llm/ZaiUsageResets.cpp
    src/core/llm/KimiUsageResets.cpp
    src/core/llm/UsageResets.cpp
    src/core/llm/QwenModelTraits.cpp
    src/core/llm/QwenSubscription.cpp
    src/core/llm/ZaiModelTraits.cpp
    src/core/llm/MistralModelTraits.cpp
    src/core/llm/LLMProvider.cpp
    src/core/llm/HttpLLMProvider.cpp
    src/core/llm/HttpStreamExchange.cpp
    src/core/llm/EndpointModelCards.cpp
    src/core/llm/RequestValidation.cpp
    src/core/llm/ResponseInterrupts.cpp
    src/core/llm/MediaSnapshots.cpp
    src/core/llm/transport/StreamResilience.cpp
    src/core/llm/transport/EventStreamFramer.cpp
    src/core/llm/transport/WebSocketLane.cpp
    src/core/llm/ModelCatalogDiscovery.cpp
    src/core/llm/ModelCatalogProvider.cpp
    src/core/llm/CatalogToolMode.cpp
    src/core/llm/ModelMetadata.cpp
    src/core/llm/ReasoningEffortResolution.cpp
    src/core/llm/ReplyLoopGuard.cpp
    src/core/llm/ContextOverflow.cpp
    src/core/llm/catalog/AnthropicModelCatalogProvider.cpp
    src/core/llm/catalog/MiniMaxModelCatalogProvider.cpp
    src/core/llm/catalog/CodeAssistModelCatalogProvider.cpp
    src/core/llm/catalog/CompatibleModelMetadata.cpp
    src/core/llm/catalog/CodexModelCatalogProvider.cpp
    src/core/llm/catalog/GeminiModelCatalogProvider.cpp
    src/core/llm/catalog/KimiModelCatalogProvider.cpp
    src/core/llm/catalog/MistralModelCatalogProvider.cpp
    src/core/llm/catalog/ModelCatalogJson.cpp
    src/core/llm/catalog/ModelCatalogTraits.cpp
    src/core/llm/catalog/OllamaModelCatalogProvider.cpp
    src/core/llm/catalog/OpenAICompatibleModelCatalogProvider.cpp
    src/core/llm/catalog/QwenModelCatalogProvider.cpp
    src/core/llm/catalog/QwenSubscriptionModelCatalogProvider.cpp
    src/core/llm/catalog/XaiModelCatalogProvider.cpp
    src/core/llm/MimoModelTraits.cpp
    src/core/llm/Models.cpp
    src/core/llm/AudioInput.cpp
    src/core/llm/MediaRejection.cpp
    src/core/llm/Serializer.cpp
    src/core/llm/ModelRegistry.cpp
    src/core/llm/ProviderCatalogGrouping.cpp
    src/core/llm/ProviderClientIdentity.cpp
    src/core/llm/ProviderCredentialStatus.cpp
    src/core/llm/transport/CurlWebSocketTransport.cpp
    src/core/llm/transport/ProviderEgress.cpp
    src/core/llm/transport/ConnectionReuse.cpp
    src/core/llm/protocols/OpenAIProtocol.cpp
    src/core/llm/protocols/ApiProtocol.cpp
    src/core/llm/protocols/ProviderLimits.cpp
    src/core/llm/protocols/ZaiProtocol.cpp
    src/core/llm/protocols/OpenAIUsage.cpp
    src/core/llm/protocols/ReasoningEffortRejection.cpp
    src/core/llm/protocols/OpenAIResponsesProtocol.cpp
    src/core/llm/protocols/CodexPersistentMode.cpp
    src/core/llm/protocols/CodexToolUpdates.cpp
    src/core/llm/protocols/ResponseItemIds.cpp
    src/core/llm/protocols/MistralProtocol.cpp
    src/core/llm/protocols/MimoProtocol.cpp
    src/core/llm/protocols/KimiProtocol.cpp
    src/core/llm/protocols/GrokBillingUsage.cpp
    src/core/llm/protocols/GrokImage.cpp
    src/core/llm/protocols/GrokProtocol.cpp
    src/core/llm/protocols/DashScopeProtocol.cpp
    src/core/llm/protocols/QwenSubscriptionProtocol.cpp
    src/core/llm/protocols/QwenToolSchema.cpp
    src/core/llm/protocols/ThinkingTagLeak.cpp
    src/core/llm/protocols/AnthropicProtocol.cpp
    src/core/llm/protocols/AnthropicAdvisor.cpp
    src/core/llm/advisor/AdvisorBriefing.cpp
    src/core/llm/advisor/AdvisorHosts.cpp
    src/core/llm/advisor/AdvisorService.cpp
    src/core/llm/advisor/ConversationAdvisor.cpp
    src/core/llm/protocols/ClaudeProtocol.cpp
    src/core/llm/protocols/ClaudeMessageThreads.cpp
    src/core/llm/continuation/ThreadLedger.cpp
    src/core/llm/ClaudeBilling.cpp
    src/core/llm/ClaudeCodeClient.cpp
    src/core/llm/ClaudeControlPlane.cpp
    src/core/llm/ClaudeControlPlaneSource.cpp
    src/core/llm/ControlPlaneCache.cpp
    src/core/llm/protocols/MiniMaxProtocol.cpp
    src/core/llm/protocols/MiniMaxImage.cpp
    src/core/llm/protocols/MiniMaxPromptCache.cpp
    src/core/llm/MiniMaxModelTraits.cpp
    src/core/llm/MiniMaxUsageClient.cpp
    src/core/llm/AccountDocumentHttp.cpp
    src/core/llm/MimoUsageClient.cpp
    src/core/llm/AccountUsageSource.cpp
    src/core/llm/MistralUsageClient.cpp
    src/core/llm/KimiUsageClient.cpp
    src/core/llm/KimiCacheLifetimes.cpp
    src/core/llm/protocols/GeminiProtocol.cpp
    src/core/llm/protocols/GeminiToolRelay.cpp
    src/core/llm/protocols/GeminiCodeAssistProtocol.cpp
    src/core/llm/protocols/GeminiAntigravityProtocol.cpp
    src/core/llm/protocols/OllamaProtocol.cpp
    src/core/llm/protocols/SseUtils.cpp
    src/core/llm/ProviderFactory.cpp
    src/core/llm/RequestedModel.cpp
    src/core/llm/SideRequest.cpp
    src/core/llm/PromptCacheProfile.cpp
    src/core/llm/PromptCacheCalibration.cpp
    src/core/llm/routing/PolicyConfig.cpp
    src/core/llm/routing/ProviderHealth.cpp
    src/core/llm/routing/ModelChainHealth.cpp
    src/core/llm/routing/ModelChainWalk.cpp
    src/core/llm/routing/PolicyLoader.cpp
    src/core/llm/routing/RouterEngine.cpp
    src/core/llm/routing/CacheAffinity.cpp
    src/core/llm/routing/ResponseSpeed.cpp
    src/core/llm/routing/ModelTierClassifier.cpp
    src/core/llm/CodexRateCard.cpp
    src/core/llm/PlanCreditPricing.cpp
    src/core/llm/routing/AutoClassifier.cpp
    src/core/llm/routing/ComplexityScorer.cpp
    src/core/auth/FileTokenStore.cpp
    src/core/auth/ConfigCredentialSource.cpp
    src/core/auth/AuthBrowserLauncher.cpp
    src/core/auth/ApiKeyPromptStrategy.cpp
    src/core/auth/GoogleCodeAssist.cpp
    src/core/auth/GoogleOAuthFlow.cpp
    src/core/auth/GoogleAntigravityOAuthFlow.cpp
    src/core/auth/AntigravityClientCredentials.cpp
    src/core/auth/AppCredentialImport.cpp
    src/core/auth/AntigravityAppImport.cpp
    src/core/auth/ChatGptAppImport.cpp
    src/core/auth/StoredAppCredentialReader.cpp
    src/core/auth/SystemKeyring.cpp
    src/core/auth/IdTokenClaims.cpp
    src/core/auth/GoogleOAuthCredentialSource.cpp
    src/core/auth/ClaudeOAuthFlow.cpp
    src/core/auth/DeviceIdentity.cpp
    src/core/auth/OAuthPkce.cpp
    src/core/auth/OAuthLoopback.cpp
    src/core/auth/OAuthTokenEndpoint.cpp
    src/core/auth/OpenAIOAuthFlow.cpp
    src/core/auth/CodexClientIdentity.cpp
    src/core/auth/KimiOAuthFlow.cpp
    src/core/auth/KimiSessionStore.cpp
    src/core/auth/MimoOAuthFlow.cpp
    src/core/auth/MimoAuthenticationStrategy.cpp
    src/core/auth/QwenSubscriptionAuthenticationStrategy.cpp
    src/core/auth/QwenSubscriptionOAuthFlow.cpp
    src/core/auth/QwenOAuthFlow.cpp
    src/core/auth/XaiOAuthFlow.cpp
    src/core/auth/OidcOAuthFlow.cpp
    src/core/auth/MistralOAuthFlow.cpp
    src/core/auth/OAuthTokenManager.cpp
    src/core/auth/OAuthCredentialSource.cpp
    src/core/auth/XaiOAuthCredentialSource.cpp
    src/core/auth/AuthenticationManager.cpp
    src/core/auth/AuthLogin.cpp
    src/core/auth/ui/ConsoleAuthUI.cpp
    src/core/agent/Agent.cpp
    src/core/agent/AgentCapabilities.cpp
    src/core/agent/AgentJournal.cpp
    src/core/agent/AutoGraphOrchestrator.cpp
    src/core/agent/BoostPipeline.cpp
    src/core/scm/EphemeralWorktree.cpp
    src/core/scm/BranchWorktree.cpp
    src/core/scm/MainCheckout.cpp
    src/core/scm/WorktreeSupport.cpp
    src/core/fork/ConversationFork.cpp
    src/core/fork/ForkJson.cpp
    src/core/fork/ForkLedger.cpp
    src/core/fork/ForkMessages.cpp
    src/core/fork/ForkWorkspace.cpp
    src/core/agent/AutoModePolicy.cpp
    src/core/agent/AutoQualityLedger.cpp
    src/core/agent/AutoTurnCoordinator.cpp
    src/core/agent/DelegatedAgentRunner.cpp
    src/core/agent/StepBudget.cpp
    src/core/agent/ToolBatch.cpp
    src/core/agent/ToolBatchRunner.cpp
    src/core/agent/HookPayloads.cpp
    src/core/agent/ReplyRecovery.cpp
    src/core/agent/ReplyStream.cpp
    src/core/agent/ToolPermissions.cpp
    src/core/agent/ToolDispatcher.cpp
    src/core/agent/ToolOffer.cpp
    src/core/agent/CompactionSummary.cpp
    src/core/agent/CacheContinuation.cpp
    src/core/agent/PromptCacheRenewal.cpp
    src/core/agent/CompactionCoordinator.cpp
    src/core/agent/LoopBreaker.cpp
    src/core/agent/Conversation.cpp
    src/core/agent/WorkerCompletion.cpp
    src/core/agent/WorkerChain.cpp
    src/core/agent/MemoryMaintenance.cpp
    src/core/agent/CompactionFiles.cpp
    src/core/agent/HistoryCompactor.cpp
    src/core/agent/PromptCacheGuard.cpp
    src/core/agent/SessionUpdate.cpp
    src/core/agent/PlanHandoff.cpp
    src/core/agent/PromptCacheTracker.cpp
    src/core/agent/PromptState.cpp
    src/core/agent/PromptSeedCodec.cpp
    src/core/agent/TurnCacheKeeper.cpp
    src/core/agent/RequestFingerprint.cpp
    src/core/agent/HistoryCompactionPlanner.cpp
    src/core/agent/SemanticHistoryEditor.cpp
    src/core/agent/ToolCallDeduplicator.cpp
    src/core/agent/UnfinishedReply.cpp
    src/core/agent/ScriptToolHost.cpp
    src/core/agent/ToolCallPlanner.cpp
    src/core/agent/ToolOutputHistory.cpp
    src/core/agent/HistoryMicrocompaction.cpp
    src/core/agent/TruncatedToolOutput.cpp
    src/core/verification/Verification.cpp
    src/core/agent/ToolRecovery.cpp
    src/core/agent/ToolResultStore.cpp
    src/core/agent/AgentDefinitionRegistry.cpp
    src/core/agent/SubagentOrchestrator.cpp
    src/core/tools/ToolSchema.cpp
    src/core/tools/ArgumentCoercion.cpp
    src/core/tools/StrictToolSchema.cpp
    src/core/llm/ToolCallAssembly.cpp
    src/core/llm/ToolDeclarations.cpp
    src/core/llm/ToolTranscript.cpp
    src/core/llm/ToolCallIds.cpp
    src/core/llm/ConversationDigest.cpp
    src/core/llm/StrictToolPolicy.cpp
    src/core/llm/FastMode.cpp
    src/core/scm/GitProvider.cpp
    src/core/scm/GitWorkspaceCoordinator.cpp
    src/core/scm/ScmFactory.cpp
    src/core/utils/Base64.cpp
    src/core/utils/ClientPlatform.cpp
    src/core/utils/InterruptSignal.cpp
    src/core/utils/DetachedWorkTracker.cpp
    src/core/utils/DeadlineScheduler.cpp
    src/core/utils/Gzip.cpp
    src/core/utils/HtmlText.cpp
    src/core/utils/Crypto.cpp
    src/core/utils/Xxh64.cpp
    src/core/utils/InterprocessFile.cpp
    src/core/utils/FileClone.cpp
    src/core/utils/FileStamp.cpp
    src/core/utils/FileSystemUtils.cpp
    src/core/utils/ImageHeader.cpp
    src/core/utils/MountTable.cpp
    src/core/utils/ProcessUtils.cpp
    src/core/utils/ShellCommand.cpp
    src/core/hooks/HookManager.cpp
    src/core/memory/MemoryBackgroundService.cpp
    src/core/memory/MemoryStore.cpp
    src/core/memory/MemoryLocation.cpp
    src/core/memory/MemoryRelevance.cpp
    src/core/utils/TextRelevance.cpp
    src/core/memory/MemorySystem.cpp
    src/core/memory/UserInsights.cpp
    src/core/memory/ToolRecoveryMemory.cpp
    src/core/notes/Answers.cpp
    src/core/notes/NoteReference.cpp
    src/core/notes/NoteStore.cpp
    src/core/notes/OpenItems.cpp
    src/core/notes/NotesSource.cpp
    src/core/work/WorkRunner.cpp
    src/core/work/WorkSession.cpp
    src/core/power/SleepInhibitor.cpp
    src/core/power/WakeHold.cpp
    src/core/power/linux/LinuxSleepInhibitor.cpp
    src/core/power/macos/MacOSSleepInhibitor.cpp
    src/core/workspace/AgentIgnore.cpp
    src/core/workspace/MentionIndex.cpp
    src/core/workspace/PathVisibility.cpp
    src/core/workspace/Workspace.cpp
    src/core/workspace/FileAccessScope.cpp
    src/core/context/ContextBuilder.cpp
    src/core/context/ContextMentions.cpp
    src/core/context/PromptReference.cpp
    src/core/context/CodexInstructions.cpp
    src/core/context/CodexPromptFraming.cpp
    src/core/context/PromptFraming.cpp
    src/core/context/PromptFramingFactory.cpp
    src/core/context/ModelGuidance.cpp
    src/core/context/PromptCode.cpp
    src/core/context/PromptPlan.cpp
    src/core/context/ContextWindowTracker.cpp
    src/core/context/ContextGauge.cpp
    src/core/context/ContextCalibration.cpp
    src/core/context/MentionPathUtils.cpp
    src/core/context/SessionContext.cpp
    src/core/context/SteeringGuard.cpp
    src/core/context/SteeringLoader.cpp
    src/core/context/WorkingRules.cpp
    src/core/context/WorkspaceUpdate.cpp
    src/core/code/CodeBlock.cpp
    src/core/code/InteractiveCodeRunner.cpp
    src/core/landrun/LandrunDriverFactory.cpp
    src/core/landrun/LandrunDescriptorSanitizer.cpp
    src/core/landrun/ConfinedCommand.cpp
    src/core/landrun/LandrunEnvironment.cpp
    src/core/landrun/LandrunHelper.cpp
    src/core/landrun/LandrunLaunch.cpp
    src/core/landrun/LandrunPathProtection.cpp
    src/core/landrun/LandrunPolicyCompiler.cpp
    src/core/landrun/LandrunReadiness.cpp
    src/core/landrun/LandrunRuntime.cpp
    src/core/landrun/LandrunStatus.cpp
    src/core/landrun/SandboxReport.cpp
    src/core/landrun/linux/LinuxLandlockDriver.cpp
    src/core/landrun/linux/LinuxSeccompHardening.cpp
    src/core/landrun/macos/MacOSSeatbeltDriver.cpp
    src/core/policy/ApprovalChannel.cpp
    src/core/policy/PolicyRules.cpp
    src/core/policy/PolicySnapshot.cpp
    src/core/policy/PolicySource.cpp
    src/core/policy/PolicyFamily.cpp
    src/core/policy/NetworkPolicyFamily.cpp
    src/core/net/NetworkAddress.cpp
    src/core/net/EgressScope.cpp
    src/core/tools/SteeringEnforcement.cpp
    src/core/tools/ShellTool.cpp
    src/core/tools/shell/CommandProcess.cpp
    src/core/tools/shell/ShellSessions.cpp
    src/core/tools/VerificationTool.cpp
    src/core/tools/ApplyPatchTool.cpp
    src/core/tools/CodexPatch.cpp
    src/core/tools/PathVisibilityToolDecorator.cpp
    src/core/tools/FileSearchTool.cpp
    src/core/tools/ReadTool.cpp
    src/core/tools/read/ReadTypes.cpp
    src/core/tools/read/SerializedPathRecovery.cpp
    src/core/tools/read/PathDiagnostics.cpp
    src/core/tools/read/ImageFile.cpp
    src/core/tools/read/MediaFile.cpp
    src/core/tools/read/TextFileReader.cpp
    src/core/tools/read/ResourceReader.cpp
    src/core/tools/read/NotebookReader.cpp
    src/core/tools/read/ReaderWorker.cpp
    src/core/tools/read/ReaderProfile.cpp
    src/core/tools/read/EvidenceSelector.cpp
    src/core/tools/WriteFileTool.cpp
    src/core/tools/ToolDiffUtils.cpp
    src/core/tools/PatchTargets.cpp
    src/core/changes/ConversationChanges.cpp
    src/core/changes/FileChangeJson.cpp
    src/core/changes/MutationScope.cpp
    src/core/changes/PatchExport.cpp
    src/core/changes/StoredDiff.cpp
    src/core/changes/TurnChangeTracker.cpp
    src/core/changes/TurnRevert.cpp
    src/core/changes/TurnRecovery.cpp
    src/core/changes/ObjectStore.cpp
    src/core/changes/RecoveryManifestJson.cpp
    src/core/changes/RecoveryStore.cpp
    src/core/persistence/AmendedFile.cpp
    src/core/persistence/BundleFile.cpp
    src/core/changes/WorkspaceMutationGate.cpp
    src/core/changes/WorkspaceInventory.cpp
    src/core/tools/ListDirectoryTool.cpp
    src/core/tools/ReplaceTool.cpp
    src/core/tools/GrepSearchTool.cpp
    src/core/tools/DeleteFileTool.cpp
    src/core/tools/MoveFileTool.cpp
    src/core/tools/CreateDirectoryTool.cpp
    src/core/tools/OpenDocumentTool.cpp
    src/core/tools/ForkTool.cpp
    src/core/tools/SearchReplaceTool.cpp
    src/core/tools/NearMatch.cpp
    src/core/tools/AskUserQuestionTool.cpp
    src/core/tools/ActivateSkillTool.cpp
    src/core/tools/MemoryTool.cpp
    src/core/tools/TodoTool.cpp
    src/core/tools/ReadToolResultTool.cpp
    src/core/tools/SelectTools.cpp
    src/core/tools/ToolSearch.cpp
    src/core/tools/ToolSelection.cpp
    src/core/tools/AdvisorTool.cpp
    src/core/tools/ReviewTool.cpp
    src/core/tools/ExecTool.cpp
    src/core/tools/ToolResultMedia.cpp
    src/core/tools/AsyncUserMessages.cpp
    src/core/tools/SleepTool.cpp
    src/core/tools/ConversationTool.cpp
    src/core/tools/BuiltinToolRegistry.cpp
    src/core/tools/ToolManager.cpp
    src/core/tools/ToolPolicy.cpp
    src/core/tools/AnthropicWebSearchBackend.cpp
    src/core/tools/GeminiWebSearchBackend.cpp
    src/core/tools/DashScopeWebSearchBackend.cpp
    src/core/tools/DirectWebFetchBackend.cpp
    src/core/tools/KimiWebBackend.cpp
    src/core/tools/MiniMaxWebSearchBackend.cpp
    src/core/tools/MimoWebSearchBackend.cpp
    src/core/tools/McpHttpToolCall.cpp
    src/core/tools/QwenSubscriptionWebSearchBackend.cpp
    src/core/tools/OpenAIWebSearchBackend.cpp
    src/core/tools/CodexWebRun.cpp
    src/core/tools/GrokWebSearchBackend.cpp
    src/core/tools/ZaiWebBackend.cpp
    src/core/tools/WebAccess.cpp
    src/core/tools/WebAccessDefaults.cpp
    src/core/tools/WebFetchTool.cpp
    src/core/tools/WebSearchTool.cpp
    src/core/tools/Frontmatter.cpp
    src/core/tools/SkillRegistry.cpp
    src/core/utils/JsonUtils.cpp
    src/core/utils/JsonValue.cpp
    src/core/llm/OneShotCompletion.cpp
    src/core/logging/Logger.cpp
    src/core/commands/CommandExecutor.cpp
    src/core/commands/InlineCommands.cpp
    src/core/commands/GoalExecutor.cpp
    src/core/commands/GoalToolEvidence.cpp
    src/core/commands/IssueQueueExecutor.cpp
    src/core/commands/NoteCommand.cpp
    src/core/commands/ReviewExecutor.cpp
    src/core/review/Git.cpp
    src/core/review/Plan.cpp
    src/core/review/Prompt.cpp
    src/core/review/PromptSupport.cpp
    src/core/review/Findings.cpp
    src/core/review/Annotations.cpp
    src/core/review/TurnRunners.cpp
    src/core/review/Engine.cpp
    src/core/review/Fallback.cpp
    src/core/review/RunReview.cpp
    src/core/review/Scope.cpp
    src/core/review/Reviewer.cpp
    src/core/review/ReviewSteering.cpp
    src/core/review/SummaryPrompt.cpp
    src/core/commands/SkillCommandLoader.cpp
    src/core/tools/SkillLoader.cpp
    src/core/tools/TaskTool.cpp
    src/core/session/BookmarkStore.cpp
    src/core/session/ExecutionJournal.cpp
    src/core/session/JournalMembers.cpp
    src/core/session/SessionRetention.cpp
    src/core/session/SessionStore.cpp
    src/core/session/ThreadCatalog.cpp
    src/core/session/ActiveSessionLease.cpp
    src/core/session/GoalManager.cpp
    src/core/goal/GoalGraph.cpp
    src/core/goal/GoalVerifier.cpp
    src/core/goal/WorkEvidence.cpp
    src/core/goal/EvidenceTrail.cpp
    src/core/goal/GoalReflector.cpp
    src/core/goal/GoalPlanner.cpp
    src/core/goal/GoalScheduler.cpp
    src/core/goal/GoalEngine.cpp
    src/core/goal/IssueQueue.cpp
    src/core/goal/IssueHost.cpp
    src/core/session/TodoManager.cpp
    src/core/session/SessionReport.cpp
    src/core/session/SessionEfficiencyController.cpp
    src/core/session/SessionHandoff.cpp
    src/core/session/SessionDigest.cpp
    src/core/session/SessionHistory.cpp
    src/core/session/SessionEmbeddings.cpp
    src/core/session/SessionSearch.cpp
    src/core/session/RecurringPrompts.cpp
    src/core/session/SessionTranscriptReader.cpp
    src/core/session/SessionReference.cpp
    src/core/session/SessionReferenceCatalogue.cpp
    src/core/net/NetworkTraffic.cpp
    src/core/task/TaskService.cpp
    src/core/task/WorkStore.cpp
    src/core/history/PromptHistoryStore.cpp
    src/core/history/PromptTree.cpp
    src/core/permissions/ClaudePermissionRules.cpp
    src/core/permissions/PermissionSystem.cpp
    src/core/permissions/ShellCommandParser.cpp
    src/core/permissions/CommandPolicy.cpp
    src/core/cli/TrustFlagResolver.cpp
    src/core/cli/WorkDirLayout.cpp
    src/core/cli/ConfigTransfer.cpp
    src/core/cli/OptionValueGuard.cpp
    src/core/portability/ConfigBundle.cpp
    src/core/portability/ConfigPortability.cpp
)

# Lampo is a native macOS App Store app: its backends only exist in Apple
# builds. Every other platform simply never registers them in the prompt-editor
# or diff-comparer catalogs. Keep native Apple transports in Objective-C++;
# the provider and agent runtime remain portable C++.
if(APPLE)
    list(APPEND FILO_CORE_SOURCES
        src/core/llm/transport/AppleWebSocketTransport.mm
        src/tui/lampo/LampoCliSession.mm
        src/tui/editor/LampoPromptEditor.cpp
        src/tui/viewer/LampoDiffViewer.cpp
    )
    set_source_files_properties(
        src/core/llm/transport/AppleWebSocketTransport.mm
        src/tui/lampo/LampoCliSession.mm
        PROPERTIES COMPILE_OPTIONS "-fobjc-arc"
    )
    set_source_files_properties(tests/test_lampo_cli_session.cpp
        PROPERTIES LANGUAGE OBJCXX COMPILE_OPTIONS "-fobjc-arc")
endif()

file(GLOB_RECURSE FILO_HEADER_FILES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.hpp"
)
list(SORT FILO_HEADER_FILES)

if(FILO_ENABLE_PYTHON)
    list(APPEND FILO_CORE_SOURCES
        src/core/tools/PythonManager.cpp
        src/core/tools/PythonTool.cpp
        src/core/tools/PythonInterpreterTool.cpp
    )
endif()

if(FILO_ENABLE_LLAMACPP)
    list(APPEND FILO_CORE_SOURCES
        src/core/llm/providers/LlamaCppProvider.cpp
    )
endif()

add_library(filo_build_options INTERFACE)
target_compile_features(filo_build_options INTERFACE cxx_std_26)
set_target_properties(filo_build_options PROPERTIES FOLDER "Filo/Internal")

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(filo_build_options INTERFACE
        -Wall
        -Wextra
        -Wpedantic
        -Wno-missing-field-initializers
    )

    # GCC rejects out-of-order designated initializers; Clang only warns, so
    # make it an error there too or the mistake surfaces in CI alone.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(filo_build_options INTERFACE -Werror=reorder-init-list)
    endif()

    if(FILO_WARNINGS_AS_ERRORS)
        target_compile_options(filo_build_options INTERFACE -Werror)
    endif()

    if(FILO_ENABLE_NATIVE_TUNING)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
            message(WARNING "FILO_ENABLE_NATIVE_TUNING is not supported with AppleClang; leaving host-specific tuning disabled.")
        else()
            target_compile_options(filo_build_options INTERFACE -march=native)
        endif()
    endif()

    if(FILO_ENABLE_TSAN)
        target_compile_options(filo_build_options INTERFACE
            -fsanitize=thread
            -fno-omit-frame-pointer
        )
        target_link_options(filo_build_options INTERFACE -fsanitize=thread)
    endif()
endif()

set(FILO_IPO_SUPPORTED OFF)
if(FILO_ENABLE_IPO)
    check_ipo_supported(
        RESULT filo_ipo_supported
        OUTPUT filo_ipo_output
        LANGUAGES CXX
    )
    if(filo_ipo_supported)
        set(FILO_IPO_SUPPORTED ON)
    else()
        message(STATUS "IPO/LTO disabled: ${filo_ipo_output}")
    endif()
endif()

add_library(filo_core STATIC ${FILO_CORE_SOURCES})
target_sources(filo_core PRIVATE
    ${FILO_HEADER_FILES}
    "${FILO_GENERATED_VERSION_HEADER}"
    "${FILO_GENERATED_COMMAND_RULES_SOURCE}"
)
target_include_directories(filo_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${FILO_GENERATED_INCLUDE_DIR}"
)
target_compile_definitions(filo_core PUBLIC FILO_FTXUI_ABI_EPOCH=${FILO_FTXUI_ABI_EPOCH})
target_link_libraries(filo_core
    PUBLIC
        filo_build_options
        simdjson::simdjson
        ${FILO_FTXUI_TARGETS}
        cpr::cpr
        httplib::httplib
        uni-algo::uni-algo
        ${CMAKE_DL_LIBS}
    PRIVATE
        CLI11::CLI11
)

# zlib backs core::utils::gzip: Claude request bodies (as Claude Code sends
# them) and compressed configuration bundles. On Apple, link by name so the
# active SDK supplies the library: ZLIB::ZLIB would add its usr/include as a system
# include and break libc++'s include_next (see the cpp-httplib note above).
if(APPLE)
    target_link_libraries(filo_core PUBLIC -lz)
else()
    find_package(ZLIB REQUIRED)
    target_link_libraries(filo_core PUBLIC ZLIB::ZLIB)
endif()

if(APPLE)
    target_link_libraries(filo_core
        PUBLIC
            "-framework Foundation"
            "-framework AppKit"
            "-framework CFNetwork"
            "-framework CoreFoundation"
            "-framework IOKit"
    )
endif()

set_target_properties(filo_core PROPERTIES
    FOLDER "Filo"
    INTERPROCEDURAL_OPTIMIZATION_RELEASE ${FILO_IPO_SUPPORTED}
    INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO ${FILO_IPO_SUPPORTED}
    INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL ${FILO_IPO_SUPPORTED}
)

# ThinLTO compiles the whole program again at every link: minutes of CPU for
# each executable. The cache limits that to the modules that changed.
if(APPLE AND FILO_IPO_SUPPORTED)
    target_link_options(filo_core INTERFACE
        "$<$<NOT:$<CONFIG:Debug>>:LINKER:-cache_path_lto,${CMAKE_BINARY_DIR}/lto-cache,-prune_after_lto,86400>")
endif()

if(FILO_ENABLE_PYTHON)
    target_link_libraries(filo_core PUBLIC pybind11::embed)
    target_compile_definitions(filo_core PUBLIC FILO_ENABLE_PYTHON)
endif()

if(FILO_ENABLE_JAVASCRIPT)
    target_link_libraries(filo_core PRIVATE qjs)
    target_compile_definitions(filo_core PUBLIC FILO_ENABLE_JAVASCRIPT)
endif()

if(FILO_ENABLE_LLAMACPP)
    target_link_libraries(filo_core PUBLIC llama PRIVATE ${FILO_LLAMACPP_COMMON_TARGET})
    target_compile_definitions(filo_core PUBLIC FILO_ENABLE_LLAMACPP)
endif()

add_executable(filo src/main.cpp)
target_link_libraries(filo PRIVATE filo_core CLI11::CLI11)
set_target_properties(filo PROPERTIES
    FOLDER "Filo"
    INTERPROCEDURAL_OPTIMIZATION_RELEASE ${FILO_IPO_SUPPORTED}
    INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO ${FILO_IPO_SUPPORTED}
    INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL ${FILO_IPO_SUPPORTED}
)

# Explicitly built, offline benchmark for lossless request-preparation changes.
add_executable(filo_context_benchmark EXCLUDE_FROM_ALL
    benchmarks/context_preparation.cpp)
target_link_libraries(filo_context_benchmark PRIVATE filo_core)
set_target_properties(filo_context_benchmark PROPERTIES FOLDER "Filo/Benchmarks")

# Explicitly built, offline benchmark for the bytes Filo's persistence writes.
add_executable(filo_disk_write_benchmark EXCLUDE_FROM_ALL
    benchmarks/disk_writes.cpp)
target_link_libraries(filo_disk_write_benchmark PRIVATE filo_core)
set_target_properties(filo_disk_write_benchmark PROPERTIES FOLDER "Filo/Benchmarks")

install(TARGETS filo
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    COMPONENT Runtime
)
install(FILES LICENSE NOTICE
    DESTINATION "${CMAKE_INSTALL_DOCDIR}"
    COMPONENT Runtime
)

enable_testing()
set(_filo_saved_folder "${CMAKE_FOLDER}")
set(CMAKE_FOLDER "Dependencies")
CPMAddPackage("gh:catchorg/Catch2@3.16.1")
if(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
    foreach(catch2_target Catch2 Catch2WithMain)
        if(TARGET ${catch2_target})
            target_compile_options(${catch2_target} PRIVATE -Wno-shorten-64-to-32)
        endif()
    endforeach()
endif()
set(CMAKE_FOLDER "${_filo_saved_folder}")
unset(_filo_saved_folder)

set(FILO_UNIT_TEST_SOURCES
    tests/test_boost.cpp
    tests/test_auto_mode.cpp
    tests/test_verification.cpp
    tests/test_reasoning_capabilities.cpp
    tests/test_reply_loop_guard.cpp
    tests/test_unfinished_reply.cpp
    tests/test_tool_batch.cpp
    tests/test_reply_recovery.cpp
    tests/test_tool_dispatcher.cpp
    tests/test_compaction_coordinator.cpp
    tests/test_loop_breaker.cpp
    tests/test_agent_conversation.cpp
    tests/test_prompt_state.cpp
    tests/test_prompt_resume.cpp
    tests/test_worker_completion.cpp
    tests/test_sleep_tool.cpp
    tests/test_response_item_ids.cpp
    tests/test_goal_graph.cpp
    tests/test_issue_queue.cpp
    tests/test_tools.cpp
    tests/test_codex_patch.cpp
    tests/test_output_capture.cpp
    tests/test_python_namespaces.cpp
    tests/test_tool_diff_utils.cpp
    tests/test_read_image.cpp
    tests/test_media_snapshots.cpp
    tests/test_read_resources.cpp
    tests/test_ascii_utils.cpp
    tests/test_base64_utils.cpp
    tests/test_xxh64.cpp
    tests/test_shared_string.cpp
    tests/test_gzip.cpp
    tests/test_client_platform.cpp
    tests/test_interrupt_signal.cpp
    tests/test_mime_utils.cpp
    tests/test_uri_utils.cpp
    tests/test_json_writer.cpp
    tests/test_config_portability.cpp
    tests/test_interprocess_file.cpp
    tests/test_network_traffic.cpp
    tests/test_memory_store.cpp
    tests/test_memory_location.cpp
    tests/test_ctest_names.cpp
    tests/test_cxx26_portability.cpp
    tests/test_memory_relevance.cpp
    tests/test_note_open_items.cpp
    tests/test_note_store.cpp
    tests/test_note_command.cpp
    tests/test_work_runner.cpp
    tests/test_session_search.cpp
    tests/test_memory_maintenance.cpp
    tests/test_memory_system.cpp
    tests/test_agent_ignore.cpp
    tests/test_workspace.cpp
    tests/test_commands.cpp
    tests/test_review.cpp
    tests/test_review_annotations.cpp
    tests/test_review_tool.cpp
    tests/test_review_card.cpp
    tests/test_history.cpp
    tests/test_prompt_tree.cpp
    tests/test_history_compaction_planner.cpp
    tests/test_config_manager.cpp
    tests/test_config_overlay.cpp
    tests/test_model_chain.cpp
    tests/test_requested_model.cpp
    tests/test_subagent_settings.cpp
    tests/test_effort_settings.cpp
    tests/test_model_defaults_persistence.cpp
    tests/test_session_model_override.cpp
    tests/test_context_mentions.cpp
    tests/test_session_reference.cpp
    tests/test_note_reference.cpp
    tests/test_context_builder.cpp
    tests/test_model_guidance.cpp
    tests/test_steering_guard.cpp
    tests/test_context_window.cpp
    tests/test_context_gauge.cpp
    tests/test_provider_switching.cpp
    tests/test_openai_provider.cpp
    tests/test_openai_stream_encoder.cpp
    tests/test_openai_responses_protocol.cpp
    tests/test_gpt63_astra.cpp
    tests/test_codex_web_run.cpp
    tests/test_exec_tool.cpp
    tests/test_command_sessions.cpp
    tests/test_sse_utils.cpp
    tests/test_model_catalog_provider.cpp
    tests/test_model_registry.cpp
    tests/test_model_in_use_notice.cpp
    tests/test_provider_catalog_grouping.cpp
    tests/test_provider_credential_status.cpp
    tests/test_grok_provider.cpp
    tests/test_grok_image.cpp
    tests/test_grok_enhanced.cpp
    tests/test_gemini_provider.cpp
    tests/test_claude_provider.cpp
    tests/test_claude_control_plane.cpp
    tests/test_script_tool_host.cpp
    tests/test_anthropic_advisor.cpp
    tests/test_agent_advisor.cpp
    tests/test_hosted_advisor.cpp
    tests/test_message_threads.cpp
    tests/test_mistral_provider.cpp
    tests/test_mimo_provider.cpp
    tests/test_audio_input.cpp
    tests/test_minimax_provider.cpp
    tests/test_minimax_image.cpp
    tests/test_usage_snapshot_cache.cpp
    tests/test_kimi_provider.cpp
    tests/test_tool_declarations.cpp
    tests/test_plan_handoff.cpp
    tests/test_select_tools.cpp
    tests/test_tool_search.cpp
    tests/test_tool_selection.cpp
    tests/test_tool_settings.cpp
    tests/test_qwen_provider.cpp
    tests/test_qwen_oauth.cpp
    tests/test_qwen_subscription.cpp
    tests/test_thinking_tag_leak.cpp
    tests/test_media_rejection.cpp
    tests/test_xai_oauth.cpp
    tests/test_mistral_oauth.cpp
    tests/test_zai_provider.cpp
    tests/test_ollama_provider.cpp
    tests/test_llamacpp_provider.cpp
    tests/test_mcp_server.cpp
    tests/test_remote_activity.cpp
    tests/test_status_footer_layout.cpp
    tests/test_mcp_tasks.cpp
    tests/test_detached_work.cpp
    tests/test_mcp_connection_manager.cpp
    tests/test_oauth.cpp
    tests/test_crypto.cpp
    tests/test_logger.cpp
    tests/test_hook_manager.cpp
    tests/test_tier1.cpp
    tests/test_routing.cpp
    tests/test_router_provider.cpp
    tests/test_provider_health.cpp
    tests/test_auto_classifier.cpp
    tests/test_complexity_scorer.cpp
    tests/test_prompt_input.cpp
    tests/test_prompt_highlights.cpp
    tests/test_inline_commands.cpp
    tests/test_prompt_cursor_sweep.cpp
    tests/test_fault_barrier.cpp
    tests/test_http_response_lifecycle.cpp
    tests/test_stream_resilience.cpp
    tests/test_provider_limits.cpp
    tests/test_http_stream_parts.cpp
    tests/test_execution_journal.cpp
    tests/test_journal_members.cpp
    tests/test_session.cpp
    tests/test_session_retention.cpp
    tests/test_bookmark_store.cpp
    tests/test_thread_catalog.cpp
    tests/test_session_picker.cpp
    tests/test_thread_tab_editing.cpp
    tests/test_bookmarks_panel.cpp
    tests/test_notes_panel.cpp
    tests/test_prompts_picker.cpp
    tests/test_thread_runtime.cpp
    tests/test_model_selection_history.cpp
    tests/test_model_catalog_status.cpp
    tests/test_status_quick_pick.cpp
    tests/test_ctrl_c_policy.cpp
    tests/test_thread_modal_host.cpp
    tests/test_prompt_cache_guard.cpp
    tests/test_turn_cache_keeper.cpp
    tests/test_compaction_files.cpp
    tests/test_deadline_scheduler.cpp
    tests/test_prompt_cache_dialogs.cpp
    tests/test_prompt_cache_watch.cpp
    tests/test_session_efficiency.cpp
    tests/test_sessions_lifecycle.cpp
    tests/test_budget_tracker.cpp
    tests/test_token_ledger.cpp
    tests/test_usage_details_panel.cpp
    tests/test_usage_resets.cpp
    tests/test_workspace_details_panel.cpp
    tests/test_mcp_servers_panel.cpp
    tests/test_agents_visualizer_panel.cpp
    tests/test_document_reader.cpp
    tests/test_terminal_images.cpp
    tests/test_open_document_tool.cpp
    tests/test_fork.cpp
    tests/test_thread_forker.cpp
    tests/test_fork_tab_closer.cpp
    tests/test_agent_permissions.cpp
    tests/test_command_policy.cpp
    tests/test_subagent_orchestrator.cpp
    tests/test_skill_loader.cpp
    tests/test_skill_commands.cpp
    tests/test_plugin_bundles.cpp
    tests/test_activity_timer.cpp
    tests/test_redraw_throttle.cpp
    tests/test_conversation.cpp
    tests/test_turn_file_changes.cpp
    tests/test_patch_export.cpp
    tests/test_conversation_changes.cpp
    tests/test_turn_revert.cpp
    tests/test_shell_command.cpp
    tests/test_amended_file.cpp
    tests/test_bundle_file.cpp
    tests/test_object_store.cpp
    tests/test_diff_comparer.cpp
    tests/test_lampo_cli_session.cpp
    tests/test_turn_change_tracker.cpp
    tests/test_code_blocks.cpp
    tests/test_markdown_renderer.cpp
    tests/test_markdown_block_cache.cpp
    tests/test_cell_raster.cpp
    tests/test_ftxui_row_diff.cpp
    tests/test_ftxui_input_drain.cpp
    tests/test_prompt_components.cpp
    tests/test_settings_input.cpp
    tests/test_file_system_picker.cpp
    tests/test_question_dialog.cpp
    tests/test_history_component.cpp
    tests/test_key_input.cpp
    tests/test_mid_turn_submit.cpp
    tests/test_selection_drag.cpp
    tests/test_model_catalog_watch.cpp
    tests/test_prompt_editor.cpp
    tests/test_session_replay.cpp
    tests/test_text.cpp
    tests/test_tui_theme.cpp
    tests/test_permission_system.cpp
    tests/test_permission_gate_deadlock.cpp
    tests/test_concurrent_queue.cpp
    tests/test_main_exit.cpp
    tests/test_prompter_mode.cpp
    tests/test_mcp_client_session.cpp
    tests/test_mcp_http_tool_call.cpp
    tests/test_connection_reuse.cpp
    tests/test_antigravity_transport_headers.cpp
    tests/test_mcp_oauth.cpp
    tests/test_request_replay_cache.cpp
    tests/test_agent_stop.cpp
    tests/test_acp.cpp
    tests/test_agent_loop_control.cpp
    tests/test_tool_loop_efficiency.cpp
    tests/test_tool_output_history.cpp
    tests/test_history_microcompaction.cpp
    tests/test_agent_loop_reuse.cpp
    tests/test_tool_schema.cpp
    tests/test_argument_coercion.cpp
    tests/test_tool_transcript.cpp
    tests/test_strict_tool_schema.cpp
    tests/test_fast_mode.cpp
    tests/test_tool_recovery.cpp
    tests/test_semantic_history_editor.cpp
    tests/test_mcp_resources.cpp
    tests/test_trust_flag_resolver.cpp
    tests/test_option_value_guard.cpp
    tests/test_work_dir_layout.cpp
    tests/test_landrun.cpp
    tests/test_network_policy.cpp
    tests/test_sleep_inhibitor.cpp
)

set(FILO_INTEGRATION_TEST_SOURCES
    tests/test_integration_advisor_live.cpp
    tests/test_integration_daemon_reliability.cpp
    tests/test_integration_mcp_client_session.cpp
    tests/test_integration_prompt_input.cpp
    tests/test_integration_provider_http.cpp
    tests/test_integration_qwen.cpp
    tests/test_integration_minimax.cpp
    tests/test_integration_mimo.cpp
    tests/test_integration_python_children.cpp
    tests/test_integration_shell_tool.cpp
    tests/test_integration_web_tools.cpp
    tests/test_curl_websocket_transport.cpp
)

add_executable(filo_tests ${FILO_UNIT_TEST_SOURCES})
target_link_libraries(filo_tests PRIVATE filo_core CLI11::CLI11 Catch2::Catch2WithMain)
target_compile_definitions(filo_tests PRIVATE FILO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
set_target_properties(filo_tests PROPERTIES
    FOLDER "Tests"
    INTERPROCEDURAL_OPTIMIZATION_RELEASE ${FILO_IPO_SUPPORTED}
    INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO ${FILO_IPO_SUPPORTED}
    INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL ${FILO_IPO_SUPPORTED}
)

if(FILO_BUILD_INTEGRATION_TESTS)
    add_executable(test_integration ${FILO_INTEGRATION_TEST_SOURCES})
    target_link_libraries(test_integration PRIVATE filo_core Catch2::Catch2WithMain)
    set_target_properties(test_integration PROPERTIES
        FOLDER "Tests"
        INTERPROCEDURAL_OPTIMIZATION_RELEASE ${FILO_IPO_SUPPORTED}
        INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO ${FILO_IPO_SUPPORTED}
        INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL ${FILO_IPO_SUPPORTED}
    )

    # Everything but the cases that need a live model service, split so that
    # `ctest --parallel` runs the waits of its local servers and shells side by
    # side. Labelled "integration" so CI can exclude them (ctest -LE integration).
    set(filo_integration_shards 16)
    foreach(filo_test_number RANGE 1 ${filo_integration_shards})
        math(EXPR filo_test_shard "${filo_test_number} - 1")
        add_test(NAME filo_integration_shard_${filo_test_number}
            COMMAND test_integration "~[live]"
                --order rand
                --rng-seed 1
                --shard-count ${filo_integration_shards}
                --shard-index ${filo_test_shard}
                --reporter compact)
        set_tests_properties(filo_integration_shard_${filo_test_number} PROPERTIES
            TIMEOUT 120 LABELS integration)
    endforeach()
endif()

add_executable(test_agent_freeze tests/test_agent_freeze.cpp)
target_link_libraries(test_agent_freeze PRIVATE filo_core)
set_target_properties(test_agent_freeze PROPERTIES
    FOLDER "Tests"
    INTERPROCEDURAL_OPTIMIZATION_RELEASE ${FILO_IPO_SUPPORTED}
    INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO ${FILO_IPO_SUPPORTED}
    INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL ${FILO_IPO_SUPPORTED}
)

add_executable(test_tui_freeze tests/test_tui_freeze.cpp)
target_link_libraries(test_tui_freeze PRIVATE filo_core)
set_target_properties(test_tui_freeze PROPERTIES
    FOLDER "Tests"
    INTERPROCEDURAL_OPTIMIZATION_RELEASE ${FILO_IPO_SUPPORTED}
    INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO ${FILO_IPO_SUPPORTED}
    INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL ${FILO_IPO_SUPPORTED}
)

# The native sandbox test drives Landlock and Seatlock for real: it forks
# children, confines them, and proves the network is denied. That needs a host
# sandbox and a writable temp tree, so it is an integration test and follows
# the same local-only gate as test_integration. CI configures with
# FILO_BUILD_INTEGRATION_TESTS=OFF and never builds or runs it.
if(FILO_BUILD_INTEGRATION_TESTS)
    add_executable(test_landrun_native tests/test_landrun_native.cpp)
    target_link_libraries(test_landrun_native PRIVATE filo_core)
    set_target_properties(test_landrun_native PROPERTIES FOLDER "Tests")
    add_test(NAME landrun_native_confinement COMMAND test_landrun_native)
    set_tests_properties(landrun_native_confinement PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 30
        LABELS integration
    )
endif()

add_test(NAME filo_version COMMAND filo --version)
if(UNIX AND FILO_BUILD_INTEGRATION_TESTS)
    find_program(FILO_TEST_PYTHON NAMES python3)
    if(FILO_TEST_PYTHON)
        add_test(NAME network_policy_cli_integration
            COMMAND ${FILO_TEST_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_network_policy_cli.py $<TARGET_FILE:filo>)
        add_test(NAME status_quick_pick_integration
            COMMAND ${FILO_TEST_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_status_quick_pick.py $<TARGET_FILE:filo>)
        set_tests_properties(status_quick_pick_integration PROPERTIES TIMEOUT 45 LABELS integration)
        set_tests_properties(network_policy_cli_integration PROPERTIES
            SKIP_RETURN_CODE 77 TIMEOUT 45 LABELS integration)
    endif()
endif()
add_test(NAME filo_config_overlay_cli
    COMMAND ${CMAKE_COMMAND}
        -DFILO_EXECUTABLE=$<TARGET_FILE:filo>
        -DTEST_ROOT=${CMAKE_CURRENT_BINARY_DIR}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_config_overlay_cli.cmake)
set_tests_properties(filo_version PROPERTIES
    PASS_REGULAR_EXPRESSION "^filo ${PROJECT_VERSION}"
    TIMEOUT 10
)

set(filo_ftxui_consumers filo filo_tests test_agent_freeze test_tui_freeze)
if(FILO_BUILD_INTEGRATION_TESTS)
    list(APPEND filo_ftxui_consumers test_integration test_landrun_native)
endif()
foreach(filo_ftxui_consumer ${filo_ftxui_consumers})
    target_compile_definitions(${filo_ftxui_consumer}
        PRIVATE FILO_FTXUI_ABI_EPOCH=${FILO_FTXUI_ABI_EPOCH}
    )
endforeach()

# The cases mostly wait rather than compute, so there are more shards than cores
# would suggest: `ctest --parallel 16` finishes in seconds.
set(FILO_TEST_SHARDS 16 CACHE STRING "Number of independent filo_tests processes used by CTest")
if(FILO_TEST_SHARDS LESS 1)
    message(FATAL_ERROR "FILO_TEST_SHARDS must be at least 1")
endif()

# One CTest entry per Catch2 test made CTest launch filo_tests more than 5,000
# times. Every shard uses the same randomized order and seed: Catch2 requires
# that to guarantee disjoint, complete coverage when tests contain sections.
math(EXPR filo_test_last_shard "${FILO_TEST_SHARDS} - 1")
foreach(filo_test_shard RANGE 0 ${filo_test_last_shard})
    math(EXPR filo_test_number "${filo_test_shard} + 1")
    add_test(NAME filo_unit_shard_${filo_test_number}
        COMMAND filo_tests "~[integration]"
            --order rand
            --rng-seed 1
            --shard-count ${FILO_TEST_SHARDS}
            --shard-index ${filo_test_shard}
            --reporter compact)
    set_tests_properties(filo_unit_shard_${filo_test_number} PROPERTIES
        LABELS unit
        TIMEOUT 600
    )
endforeach()

if(FILO_BUILD_INTEGRATION_TESTS)
    add_test(NAME filo_integration_unit
        COMMAND filo_tests "[integration]" --reporter compact)
    set_tests_properties(filo_integration_unit PROPERTIES
        LABELS integration
        TIMEOUT 600
    )
endif()

if(FILO_BUILD_INTEGRATION_TESTS)
    add_custom_target(run_integration_tests
        COMMAND ${CMAKE_CTEST_COMMAND} -C $<CONFIG> --output-on-failure
            --parallel ${filo_integration_shards} -R "^filo_integration_shard_"
        DEPENDS test_integration
        USES_TERMINAL
    )
endif()

source_group(
    TREE "${CMAKE_CURRENT_SOURCE_DIR}/src"
    PREFIX "Source Files"
    FILES
        src/main.cpp
        ${FILO_CORE_SOURCES}
        ${FILO_HEADER_FILES}
)

source_group(
    TREE "${CMAKE_CURRENT_SOURCE_DIR}/tests"
    PREFIX "Test Files"
    FILES
        tests/test_tools.cpp
        tests/test_python_namespaces.cpp
        tests/test_read_image.cpp
        tests/test_media_snapshots.cpp
        tests/test_read_resources.cpp
        tests/test_ascii_utils.cpp
        tests/test_base64_utils.cpp
        tests/test_xxh64.cpp
        tests/test_shared_string.cpp
        tests/test_gzip.cpp
        tests/test_client_platform.cpp
        tests/test_interrupt_signal.cpp
        tests/test_crypto.cpp
        tests/test_mime_utils.cpp
        tests/test_uri_utils.cpp
        tests/test_json_writer.cpp
        tests/test_config_portability.cpp
        tests/test_memory_store.cpp
        tests/test_memory_system.cpp
        tests/test_commands.cpp
        tests/test_review.cpp
        tests/test_review_annotations.cpp
        tests/test_review_tool.cpp
        tests/test_review_card.cpp
        tests/test_history.cpp
        tests/test_prompt_tree.cpp
        tests/test_config_manager.cpp
        tests/test_model_chain.cpp
        tests/test_requested_model.cpp
        tests/test_model_defaults_persistence.cpp
        tests/test_session_model_override.cpp
        tests/test_context_mentions.cpp
        tests/test_session_reference.cpp
        tests/test_note_reference.cpp
        tests/test_context_gauge.cpp
        tests/test_context_window.cpp
        tests/test_openai_provider.cpp
        tests/test_openai_stream_encoder.cpp
        tests/test_openai_responses_protocol.cpp
        tests/test_model_catalog_provider.cpp
        tests/test_provider_catalog_grouping.cpp
        tests/test_provider_credential_status.cpp
        tests/test_grok_provider.cpp
        tests/test_grok_image.cpp
        tests/test_grok_enhanced.cpp
        tests/test_gemini_provider.cpp
        tests/test_claude_provider.cpp
        tests/test_claude_control_plane.cpp
        tests/test_message_threads.cpp
        tests/test_mistral_provider.cpp
        tests/test_mimo_provider.cpp
        tests/test_audio_input.cpp
        tests/test_minimax_provider.cpp
        tests/test_minimax_image.cpp
        tests/test_usage_snapshot_cache.cpp
        tests/test_kimi_provider.cpp
        tests/test_qwen_provider.cpp
        tests/test_qwen_oauth.cpp
        tests/test_qwen_subscription.cpp
        tests/test_thinking_tag_leak.cpp
        tests/test_media_rejection.cpp
        tests/test_zai_provider.cpp
        tests/test_ollama_provider.cpp
        tests/test_llamacpp_provider.cpp
        tests/test_mcp_server.cpp
        tests/test_mcp_tasks.cpp
        tests/test_mcp_connection_manager.cpp
        tests/test_oauth.cpp
        tests/test_logger.cpp
        tests/test_hook_manager.cpp
        tests/test_tier1.cpp
        tests/test_routing.cpp
        tests/test_router_provider.cpp
        tests/test_auto_classifier.cpp
        tests/test_prompt_input.cpp
        tests/test_prompt_highlights.cpp
        tests/test_inline_commands.cpp
        tests/test_prompt_cursor_sweep.cpp
        tests/test_fault_barrier.cpp
        tests/test_session.cpp
        tests/test_session_retention.cpp
        tests/test_bookmark_store.cpp
        tests/test_thread_catalog.cpp
        tests/test_session_picker.cpp
        tests/test_thread_tab_editing.cpp
        tests/test_bookmarks_panel.cpp
        tests/test_notes_panel.cpp
        tests/test_prompts_picker.cpp
        tests/test_thread_runtime.cpp
        tests/test_model_selection_history.cpp
        tests/test_model_catalog_status.cpp
        tests/test_status_quick_pick.cpp
        tests/test_ctrl_c_policy.cpp
        tests/test_thread_modal_host.cpp
        tests/test_prompt_cache_guard.cpp
        tests/test_turn_cache_keeper.cpp
        tests/test_compaction_files.cpp
        tests/test_deadline_scheduler.cpp
        tests/test_prompt_cache_dialogs.cpp
        tests/test_prompt_cache_watch.cpp
        tests/test_agent_ignore.cpp
        tests/test_session_efficiency.cpp
        tests/test_sessions_lifecycle.cpp
        tests/test_budget_tracker.cpp
        tests/test_agent_permissions.cpp
        tests/test_command_policy.cpp
        tests/test_subagent_orchestrator.cpp
        tests/test_skill_loader.cpp
        tests/test_plugin_bundles.cpp
        tests/test_activity_timer.cpp
        tests/test_redraw_throttle.cpp
        tests/test_conversation.cpp
        tests/test_turn_file_changes.cpp
        tests/test_turn_change_tracker.cpp
        tests/test_conversation_changes.cpp
        tests/test_turn_revert.cpp
        tests/test_amended_file.cpp
        tests/test_bundle_file.cpp
        tests/test_object_store.cpp
        tests/test_markdown_renderer.cpp
        tests/test_markdown_block_cache.cpp
        tests/test_cell_raster.cpp
        tests/test_ftxui_row_diff.cpp
        tests/test_ftxui_input_drain.cpp
        tests/test_prompt_components.cpp
        tests/test_settings_input.cpp
        tests/test_file_system_picker.cpp
        tests/test_question_dialog.cpp
        tests/test_history_component.cpp
        tests/test_key_input.cpp
        tests/test_mid_turn_submit.cpp
        tests/test_selection_drag.cpp
        tests/test_model_catalog_watch.cpp
        tests/test_prompt_editor.cpp
        tests/test_session_replay.cpp
        tests/test_text.cpp
        tests/test_tui_theme.cpp
        tests/test_agent_freeze.cpp
        tests/test_workspace.cpp
        tests/test_tui_freeze.cpp
        tests/test_permission_system.cpp
        tests/test_main_exit.cpp
        tests/test_prompter_mode.cpp
        tests/test_mcp_client_session.cpp
        tests/test_mcp_http_tool_call.cpp
        tests/test_connection_reuse.cpp
        tests/test_antigravity_transport_headers.cpp
        tests/test_mcp_oauth.cpp
        tests/test_integration_daemon_reliability.cpp
        tests/test_integration_mcp_client_session.cpp
        tests/test_integration_prompt_input.cpp
        tests/test_integration_provider_http.cpp
        tests/test_integration_qwen.cpp
        tests/test_integration_minimax.cpp
        tests/test_integration_mimo.cpp
        tests/test_integration_python_children.cpp
        tests/test_integration_shell_tool.cpp
        tests/test_integration_web_tools.cpp
        tests/test_curl_websocket_transport.cpp
        tests/test_request_replay_cache.cpp
        tests/test_agent_loop_control.cpp
        tests/test_tool_output_history.cpp
        tests/test_history_microcompaction.cpp
        tests/test_agent_loop_reuse.cpp
        tests/test_tool_schema.cpp
        tests/test_tool_recovery.cpp
        tests/test_semantic_history_editor.cpp
        tests/test_mcp_resources.cpp
        tests/test_trust_flag_resolver.cpp
        tests/test_work_dir_layout.cpp
        tests/test_sleep_inhibitor.cpp
)
