<p align="center">
  <h1 align="center">Filo</h1>
  <p align="center">A high-performance AI coding agent for the terminal, written in modern C++.</p>
</p>

<p align="center">
  <a href="https://github.com/aleroot/filo/actions/workflows/ci.yml"><img src="https://github.com/aleroot/filo/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/C%2B%2B-26-00599C?logo=cplusplus&logoColor=white" alt="C++26">
  <img src="https://img.shields.io/badge/platforms-Linux%20%7C%20macOS-blue" alt="Platforms: Linux | macOS">
  <img src="https://img.shields.io/badge/MCP-server%20%2B%20client-8A2BE2" alt="MCP server and client">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-green" alt="License: Apache 2.0"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#features">Features</a> ·
  <a href="#runtime-modes">Runtime modes</a> ·
  <a href="#lampo">Lampo</a> ·
  <a href="#settings">Settings</a> ·
  <a href="#moving-your-setup-to-another-machine">Moving your setup</a>
</p>

<p align="center">
  <img src="docs/filo.png" alt="Filo terminal UI screenshot" width="1100" />
</p>

**Filo** is a high-performance AI coding assistant written in modern C++.

It began as the *handyman* for [Lampo](https://apps.apple.com/app/lampo/id6760648195): the private, on-device AI workspace for Apple Silicon. Lampo ships on the Mac App Store under App Sandbox, so it cannot freely reach the filesystem, shell, or developer tooling. Filo was built to sit beside it and do that work: open projects, read and write files, search code, apply patches, and run commands when Lampo’s models need real hands on the machine.

After those early days, Filo grew into a fully fledged terminal coding agent that stands on its own. You can run it end-to-end without Lampo: interactive TUI, skills, session resume, and non-interactive prompter mode for scripts and CI. The Lampo partnership remains first-class when you want it.

Because Filo is written in modern C++, it can be compiled with embedded [llama.cpp](https://github.com/ggml-org/llama.cpp) (`FILO_ENABLE_LLAMACPP=ON`) and run local GGUF models **in-process**, no separate inference server required. Pair that with any remote providers you configure, and Filo’s built-in **smart router** can blend them: prefer local for everyday work, fall back or escalate to remote when a task needs more capacity, and keep spend/quota guardrails under your control.

It runs in multiple runtime modes:
- interactive terminal app (TUI)
- non-interactive prompter mode for scripts/CI
- MCP server over stdio
- HTTP daemon exposing MCP and/or compatible chat API endpoints

Switch models with `--model` or `/model` — local, hybrid, or remote, no lock-in.

## Highlights

<table>
<tr><td><b>A real terminal interface</b></td><td>Full FTXUI TUI with streaming tool output, slash-command autocomplete, session resume, context mentions, and clipboard image paste.</td></tr>
<tr><td><b>Embedded local AI</b></td><td>C++ core can link <code>llama.cpp</code> for in-process GGUF inference; Ollama over localhost is first-class too. The HTTP daemon binds <code>127.0.0.1</code> by default.</td></tr>
<tr><td><b>Smart hybrid routing</b></td><td>In-process policies (<code>smart</code>, <code>fallback</code>, <code>latency</code>, <code>load_balance</code>) mix local and remote backends with automatic fallback, spend/quota guardrails, and complexity-based tier routing.</td></tr>
<tr><td><b>MCP server and client</b></td><td>Expose Filo’s coding tools to hosts such as Lampo, or connect Filo to external MCP servers over stdio or Streamable HTTP.</td></tr>
<tr><td><b>Prompter for automation</b></td><td>Single-shot and streaming modes for scripts and CI, with <code>text</code>, <code>json</code>, and <code>stream-json</code> output formats.</td></tr>
<tr><td><b>Agent Skills</b></td><td>On-demand instruction packages under <code>.filo/skills</code>, slash-command activation, and compatibility with common skill roots.</td></tr>
<tr><td><b>Embedded Python</b></td><td>Persistent in-process interpreter tool with optional <code>FILO_PYTHON_VENV</code> isolation.</td></tr>
</table>

## Quick start

### Prerequisites

- CMake `>= 3.28`
- C++26 compiler (GCC 15+ or Clang 17+ recommended)
- OpenSSL
- Python 3 (required when `FILO_ENABLE_PYTHON=ON`, which is the default)

### Build and run

The Linux Makefiles and macOS Xcode build presets reserve most of the CPU
for other work. They use one build job per four cores, rounded down with a
minimum of one. Linux counts available processors and macOS counts physical
cores. A four-core Raspberry Pi uses one job and a 12-core Mac uses three.
Rerun the configure preset once for existing build directories. To override
the default, pass `--parallel N` to `cmake --build` or set
`CMAKE_BUILD_PARALLEL_LEVEL=N`.

<details>
<summary><b>Linux</b></summary>

```bash
cmake --preset linux-debug
cmake --build --preset linux-debug
ctest --preset linux-debug --output-on-failure
cmake --build --preset linux-debug --target run_integration_tests
./build/Linux/linux-debug/filo
```

</details>

<details>
<summary><b>macOS</b></summary>

```bash
cmake --preset xcode-debug
cmake --build --preset xcode-debug
ctest --preset xcode-debug --output-on-failure
cmake --build --preset xcode-debug --target run_integration_tests
./build/Darwin/xcode-debug/Debug/filo
```

On macOS, the default also runs `xcodebuild` at utility priority. An explicit
job count restores normal priority. Builds launched inside Xcode keep their
own settings.

</details>

<details>
<summary><b>With embedded <code>llama.cpp</code></b></summary>

Build with embedded local GGUF inference:

```bash
cmake --preset linux-debug -DFILO_ENABLE_LLAMACPP=ON
cmake --build --preset linux-debug
```

Then select a `llamacpp` provider/model from the TUI (`/model`) after configuring the local backend.

</details>

### Install

```bash
# Linux
cmake --install build/Linux/linux-debug --prefix "$HOME/.local"

# macOS (Xcode preset — select the configuration explicitly)
cmake --install build/Darwin/xcode-debug --config Debug --prefix "$HOME/.local"
```

The executable is installed to `<prefix>/bin/filo`. Verify with `filo --version`.

Configure providers and credentials from the TUI (`/settings`, `/model`, `/login`) or your preferred environment. Local backends such as Ollama (`http://localhost:11434` by default) and embedded `llama.cpp` need no cloud keys.

## Features

### Local-first architecture

- Local providers are first-class: Ollama over localhost and embedded `llama.cpp` for in-process GGUF inference (`FILO_ENABLE_LLAMACPP=ON`).
- Router guardrails can exempt providers flagged as local (`enforce_on_local: false`), keeping embedded local backends available when remote limits are hit.
- The daemon listens on `127.0.0.1` by default.

### Embedded smart routing

- In-process router engine with policy rules and strategies: `smart`, `fallback`, `latency`, `load_balance`.
- Automatic fallback chains with per-candidate retries.
- Provider health memory: rate limits parsed from real response headers (`retry-after`, subscription window resets) cool a provider down across requests instead of re-hammering it, and a circuit breaker backs off repeatedly failing providers.
- Optional wait-for-reset failover: when every routed provider is rate-limited, the router can park the turn until the soonest provider reset and resume automatically — overnight jobs finish without anyone typing "continue".
- Guardrails for spend and quota reserves (`max_session_cost_usd`, token/request/window reserve ratios).
- Auto-classifier that scores prompt complexity and routes to fast/balanced/powerful tiers.

### Embedded Python runtime

- Built-in `python` tool executes code inside an embedded interpreter.
- Interpreter state persists across calls (variables/imports/functions carry over).
- Optional venv isolation via `FILO_PYTHON_VENV`.

### Agent execution modes

| Mode | Behaviour |
|---|---|
| `AUTO` | Routes each request to direct execution, orchestration, or Boost; escalates failed verification automatically |
| `BUILD` | General-purpose single-agent software workflow |
| `DEBUG` | Enforces a reproduce → inspect → fix → verify loop |
| `RESEARCH` | Read-only analysis and planning |
| `EXECUTE` | Applies instructions directly, keeping permission checks |

For orchestrated turns AUTO plans a small typed DAG and runs only its independent read-only
frontier through subagents, while the parent stays the single writer. It records the starting
branch, revision, and dirty paths, then audits the final state so branch/HEAD transitions or lost
pre-existing changes cannot pass silently.

### Forks: threads the model starts

In the TUI the model can fork its own conversation with the `fork` tool. A fork is a new thread
that starts as a copy of the conversation (all of it, only requests and answers, or nothing), works
on its own assignment while the parent continues, and shows up as a tab you can open and steer.
A fork in the parent's own directory gets the whole conversation by default and starts with the
parent's exact prompt, so its first request re-reads the parent's prompt cache. A fork anywhere
else gets only the requests and answers by default: its prompt cannot reuse that cache, and every
inherited tool result would be sent again on each of its requests. It can still read the parent's
whole conversation with the `conversation` tool. `at` forks from an earlier turn: the fork keeps the
parent's turns up to one of the user's prompts (`1` the first, `-1` the latest, `-2` without the
current turn) and leaves a dead end behind.
It can work in another root of the workspace, such as a second repository, and gets its own git
worktree and branch when another thread already writes in that repository. A fork given a `base`
(for example `upstream/main`) always gets its own worktree, on a new branch from that commit without
the checkout's uncommitted changes and with no upstream set: work meant for a pull request, which
leaves alone a checkout another root builds against.

When a fork is done it delivers a report: the outcome, a summary, artifacts such as a branch or pull
request, and how it checked the work, or why it could not. Forks started with the same `group` report together once all
of them delivered; a `then` set for the group makes the parent continue with that follow-up on its
own, but only when every fork finished. The parent also hears from forks that deliver while it is
closed, the next time it is opened. Starting a fork asks for approval unless YOLO is on; at most
four forks of one thread work at once, and a fork cannot fork again. `/fork` still copies the
conversation by hand.

While forks work, the parent can send them a message with the `tell` action when it learns something
that changes their work. Each fork also knows which other forks of its parent are still working, and
on what, so they stay out of each other's way.

The work of a fork in a worktree comes back with the `fork` tool's `land` action, which also asks
for approval unless YOLO is on. By default what the fork changed, committed or not, becomes
uncommitted changes in your checkout for you to review; `land_as: merge` merges its branch instead.
Each fork lands all or nothing: one whose changes do not apply cleanly leaves your checkout as it
was. Once landed, the fork's worktree and branch are removed. A fork can land its own work when you
ask it to in its tab.

<details>
<summary><b>Execution profiles: subagents on another provider or model</b></summary>

Subagent profiles can deliberately use a different configured provider and model from the parent conversation. Give the profile a descriptive, task-oriented name and ask the parent to select it with `subagent_type`.

```json
{
  "subagents": {
    "luna-explore": {
      "description": "Low-cost, read-only codebase investigation with GPT-5.6 Luna.",
      "provider": "openai",
      "model": "gpt-5.6-luna",
      "use_allow_list": true,
      "allowed_tools": ["read", "file_search", "grep_search", "list_directory"],
      "allow_task_tool": false,
      "max_steps": 24
    }
  }
}
```

Profiles inherit the parent provider/model when their respective fields are omitted.

You can also ask for a model in the conversation: "use GPT-6.1 Terra for this in a subagent", "explore this with Luna" or "review it with the latest Opus". The `task` and `review` tools take an optional `model` (and `provider`, when several providers serve it) that replaces the configured one for that call. Any profile accepts it and keeps its own tools, permissions and step limit. The id must be exact; for a short name, the tool answers with the matching ids of your signed-in providers and the model picks one. A model you asked for has no fallback: if it cannot run, the call says so instead of using another one. Resuming the task stays on that model.

The same goes for effort: "use Astra at high effort" or "explore this at low effort" sets the optional `reasoning_effort` (`auto`, `off`, `low` to `ultra`) for that call, with or without a model.

A new subagent starts from the conversation that delegated to it, unless the `task` call passes `fork_turns: "none"`. A profile's `fork_turns` (`"all"` or `"none"`) sets what a call that omits it gets. The built-in `explore` profile uses `"none"`: a search task is self-contained, and a worker that inherits the whole request tends to redo the parts that went to other workers.

The built-in `code-review` profile also decides who reviews: `/review` and the `review` tool use its `provider` and `model`. When that is not the conversation's own model, the review names it ("Reviewed by …" in `/review`, and in the review card header).

```json
{
  "subagents": {
    "code-review": { "provider": "openai", "model": "gpt-6.1-terra" }
  }
}
```

A subagent can also list `alternatives`: up to three more models, tried in order when the one before cannot serve the work. That happens when the model is signed out, out of quota or unreachable, or its provider is not configured. The conversation's own model is always the last resort. `avoid_conversation` keeps a subagent off the model the conversation runs on unless nothing else can serve it: `"model"` avoids that exact model, `"provider"` avoids everything on the conversation's provider. A review should come from a model that did not write the code, so with this configuration an OpenAI conversation is reviewed by MiniMax first and every other conversation by GPT-6.1 Terra:

```json
{
  "subagents": {
    "code-review": {
      "provider": "openai", "model": "gpt-6.1-terra",
      "alternatives": [
        { "provider": "minimax", "model": "MiniMax-M3.1-Flash", "reasoning_effort": "high" }
      ],
      "avoid_conversation": "provider"
    }
  }
}
```

Each alternative takes `provider`, `model` and `reasoning_effort`. Fields it leaves out work as they do for the profile itself, and an alternative without its own effort uses the profile's. The same keys apply to `explore`, `general` and your own profiles. Every list ends with the conversation's own model, so the work still runs when no configured model can. A delegated task (`task` or `delegate_task`) moves to the next model when its worker failed before using any tool, and is carried on from where it stopped when it ran out of quota partway; the result says which model ran it and why the ones before did not. A review moves only the files its reviewer could not review, and names the models that actually reviewed. `memory` moves to the next model when its provider fails it. `reader` takes only its own `provider` and `model`.

A provider that reports a rate limit (an exhausted plan quota included) is passed over by every subagent's list until the reset it reported, so a new review or task does not spend a failed request finding out again. The conversation's own model is never passed over.

The model and effort of each subagent can also be chosen in `/settings` → **Agents**: Enter opens the model picker for the selected agent, Left/Right changes its effort (`off` turns thinking off) and Backspace returns both to the inherited values. Choices are saved in `subagents.json`, next to `settings.json` for the User scope and in `.filo/` for the Workspace scope (under `--config`, in that config's own state directory), and apply to every open conversation at once.

</details>

<details>
<summary><b>Verification, recipes and hooks</b></summary>

A turn that changed the workspace must end with fresh verification evidence. On `stop` Filo runs
project completion hooks; a successful hook marked `quality_gate` is authoritative. Otherwise AUTO
runs the smallest deterministic gate from the repository recipe catalog, discovered from CMake
presets, package scripts, Cargo, Go, Swift, Maven, and Gradle metadata. The `run_verification`
tool executes recipes as argv arrays — never a model-authored shell string — and returns typed
receipts; evidence is bound to the latest mutation, so a later edit invalidates it.

Teams can declare portable, shell-free recipes in `.filo/verification.json`:

```json
{
  "version": 1,
  "recipes": [
    {
      "id": "quality",
      "kind": "test",
      "executable": "ctest",
      "arguments": ["--preset", "linux-debug", "--output-on-failure"],
      "required": true
    }
  ]
}
```

Kinds are `build`, `test`, `lint`, `typecheck`, `format`, `workflow`, and `custom`. Recipes remain
subject to workspace confinement, tool policy, timeouts, and permission prompts, and a remembered
permission is scoped to that recipe rather than every future verification.

Hook events are `user_prompt_submit`, `pre_tool_use`, `post_tool_use`, `post_tool_batch`, and
`stop`, each accepting an optional `matcher` regex over the JSON payload plus `fail_closed` and
`quality_gate` flags. Payloads arrive on stdin and in `FILO_HOOK_PAYLOAD_B64`. A `stop` hook passes
on exit `0` and can request another turn with exit `2` or `{"decision":"block","reason":"…"}`;
repeated feedback is capped at three turns so a broken hook cannot loop forever.

</details>

<details>
<summary><b>More features</b></summary>

- C++26 core with streaming-first provider protocols
- TUI built with FTXUI
- Context mentions (`@file`, quoted paths, and escaped paths like `@My\ Folder/file.txt`)
- Conversation references: type `#` and a few words of a past conversation's title to pick it (rows show turns, age and date); the prompt gets `#<session-id>`, which inlines a bounded digest of that conversation — its opening request, a sample of distinctive earlier replies when space is tight, the latest messages and tool call hints. Tool output stays out of the digest. Messages are numbered and the digest ends by saying whether it is complete; when it is not, the agent reads the rest with its `conversation` tool, page by page from any message number (tool output on request, unless steering is withheld), and a read stays valid while the referenced conversation keeps growing. `#"name"` works for `/rename`d sessions. In the picker, `#1`, `#2`… pick this project's conversations newest-first (like `/resume 1`) and `#-1` the oldest; Tab swaps the number for the stable id, so a sent `#2` stays plain text. `#` stays plain text unless it names a saved session (`#123`, `# Heading`, `#include` are untouched), and is ignored inside fenced code blocks.
- Edit a sent prompt: double-click (or Option-click) your message in the transcript — the composer loads the original text and the bubble is marked. Enter rewinds the conversation to that point (branching the session, as `/rewind` does) and resends the edited prompt; Esc restores your draft unchanged. The same edit is available from the keyboard: `/rewind` or double-`Esc` on an empty prompt, then pick the message.
- Agent Skills support with `.filo/skills` and on-demand activation
- `Ctrl+V` clipboard paste support (text paste and clipboard-image insertion as `@"<path>"`)
- First-class thread management (`Ctrl+N` new thread, `/threads` for active runtimes; `Ctrl+H`/`Ctrl+J` aliases on enhanced-keyboard terminals) — hidden threads keep working while you switch tabs. **Shift+←** and **Shift+→** cycle through open threads in banner order, wrapping at either end. These work with the default macOS Terminal profile. On terminals that report Ctrl with digits, **Ctrl+1** through **Ctrl+9** jump to the first through ninth tab. On an empty prompt, `Ctrl+D` archives and closes the current idle secondary thread; the main thread retains double-`Ctrl+D` app exit. In `/threads`, `C` closes any idle non-main thread without deleting its saved session. `/sessions` remains the saved-conversation manager.
- Session persistence and resume
- Global + workspace config layering
- MCP dispatcher shared across stdio and HTTP transports
- OAuth and API-key credentials

</details>

## Runtime modes

| Mode | Command |
|---|---|
| Interactive TUI | `filo` |
| Prompter (single-shot) | `filo --prompt "Summarize this diff"` |
| Agent Client Protocol (Xcode, Zed) | `filo --acp` |
| MCP over stdio | `filo --mcp stdio` or `filo --mcp stdio --headless` |
| MCP over TCP (HTTP `/mcp` endpoint) | `filo --mcp --headless --port 8080` or `filo --mcp tcp --headless --port 8080` |
| API gateway only | `filo --api --headless --port 8080` |
| MCP + API gateway | `filo --mcp --headless --api --port 8080` |

`--acp` speaks the [Agent Client Protocol](https://agentclientprotocol.com) on stdin/stdout. That is the whole standard: the editor is the client, it launches Filo, and Filo is the agent. Any editor that can launch an ACP agent uses the same command. Xcode 27: Settings → Intelligence → Add an Agent, set Executable to the absolute path of `filo` (`which filo`; `~` may not expand), leave Interpreter empty, and add one argument: `--acp`. Zed uses the same binary under `agent_servers` (`command` plus `args: ["--acp"]`). Optional further arguments, one per row: `--model` then `provider/model`, or `--yolo` to skip permission prompts. Credentials must already be in Filo's store or in the environment the editor passes — the editor does not load your shell profile. The editor's project directory is the session workspace, and MCP servers it passes (Xcode's own build, test and preview tools among them) are connected for that session. One `filo` process can serve several projects at once.

In the editor, Filo offers its modes (`plan` is the read-only one, and Xcode's "Implement this Plan" returns to the mode used before), a model picker that lists every signed-in provider as `provider/model`, reasoning effort, and the slash commands `/help`, `/mode`, `/model`, `/effort` and `/compact`. Edits show as diffs, the to-do list as the plan, questions as a form, and past conversations can be listed, resumed and deleted. When a provider sign-in expires, editors with terminal sign-in (Xcode) offer to run `filo --auth <provider>`. Point the editor at a stable, release build: a debug build is slower, and every rebuild changes its signature, so Xcode asks again whether to trust it. To diagnose an editor integration, set `FILO_ACP_TRACE=/path/to/file` in the agent's environment; every protocol message is appended there, including prompts, file contents and MCP credentials, so remove it afterwards.

<details>
<summary><b>Daemon and transport</b></summary>

- `--mcp` without a value defaults to `tcp`.
- `--mcp tcp` starts the HTTP daemon and exposes MCP on `/mcp`.
- `--mcp stdio` runs an MCP server over standard input/output (headless).
- `--daemon` is still accepted as a deprecated alias for `--mcp tcp`.
- Set `FILO_MCP_BEARER_TOKEN` to require `Authorization: Bearer <token>` on `/mcp`.
- For LAN worker deployments, use `--host 0.0.0.0` only with a bearer token and network access controls.
- The API gateway is off by default to keep daemon startup minimal and local-first.
- `--api` starts the same HTTP daemon and exposes compatible chat proxy endpoints:
  - `GET /v1/models`
  - `POST /v1/chat/completions`
  - `POST /v1/messages`
- Combine `--api` with `--mcp` if you want both `/mcp` and `/v1/*` on one port.
- Model routing in API gateway endpoints:
  - `policy/<policy_name>` routes via Filo smart router policy.
  - `<provider>/<model>` routes directly to a configured provider/model.
  - `<provider>` routes to that provider's default configured model.

</details>

<details>
<summary><b>Command-line flags</b></summary>

**Modes**

- `--version` print the Filo version and exit
- `--mcp [tcp|stdio]` run as MCP server (default transport: `tcp`)
- `--acp` speak the Agent Client Protocol on stdin/stdout
- `--daemon` deprecated alias for `--mcp tcp`
- `--api` enable optional chat API proxy mode
- `filo --auth <provider> [login|logout]` authenticate or sign out and exit
- `--export <file|->` / `--import <file|->` move settings, providers, logins and memories between machines; `--config <bundle>` uses a bundle in place. Bundles named `*.gz` are gzip-compressed (see [Moving your setup to another machine](#moving-your-setup-to-another-machine))

**Sessions and models**

- `--model <MODEL|PROVIDER|PROVIDER/MODEL>` select a model for this process only without changing saved defaults
- `--memory <off|default|PATH>` choose the memory store for this process only (see [Memory](#memory)); `FILO_MEMORY` does the same when the flag is absent
- `-r, --resume [id|index|name]` resume a saved session (names are set with `/rename`)
- `-c, --continue` continue the latest project-scoped session (TUI + prompter)
- `--list-sessions` list resumable sessions
- `--dump-session <id|index|name|file>` print a saved conversation as one JSON document

**Prompter**

- `--prompter` force non-interactive mode
- `--prompt`, `-p` prompt text
- `--output-format`, `-o` one of `text`, `json`, `stream-json`
- `--input-format` one of `text`, `stream-json`
- `--include-partial-messages` include deltas in `stream-json`

**Workspace and safety**

- `--work-dir`, `-w` add a workspace directory; the first one is primary and later ones are additional allowed directories. Relative entries resolve against the directory Filo was **launched from**, not against the primary, so `-w proj -w .` opens `proj` as primary and its parent as an additional root. Redundant roots (duplicates, paths inside the primary, missing paths) are dropped with a warning naming each one.
- `--steering [default|fallback|none|<path>]` which project steering files to load; overrides the saved `steering_mode` setting for that run. `fallback` walks the workspace roots in order and uses the first one that has any. A bare path selects a custom file or directory.
- `--no-steering` alias for `--steering none`
- `-s, --sandbox [read-only|workspace-write|off]` controls `landrun` (default: `off`); bare `-s`/`--sandbox` enables `workspace-write`, and sandboxed commands get a private `TMPDIR` that is deleted when Filo exits. `read-only` blocks workspace mutations from both native file tools and child processes while preserving a writable private temp root. Opt-in secure modes use native Landlock + seccomp on Linux and the native Seatbelt SPI on macOS—never `sandbox-exec`—and deny child network access.
- `--policy <kind>=<argument>` enforce a policy, repeatable. `network=ask` asks before a destination you did not configure; `network=<file>` loads a policy file (JSON). The network policy requires `--sandbox`. See [Network policy](#network-policy).

</details>

<details>
<summary><b>Prompter examples</b></summary>

```bash
# Direct prompt
filo --prompt "Review this patch for regressions"

# Stdin only
git diff | filo

# Prompt + stdin context
cat README.md | filo --prompt "Summarize the key setup steps"

# JSON output for automation
filo -p "Generate release notes from these commits" -o json

# Stream JSON events
filo -p "Explain the architecture" -o stream-json --include-partial-messages

# Continue latest project-scoped session
filo --continue -p "Now apply the follow-up refactor"

# Multi-project workspace: ../Lampo is primary, ../filo is additional.
# Both are relative to the directory this command runs in.
filo -w ../Lampo -w ../filo
```

</details>

## Lampo

[Lampo](https://apps.apple.com/app/lampo/id6760648195) is a private, on-device AI workspace for Apple Silicon (macOS). Filo and Lampo integrate in both directions:

| Direction | What it enables |
|---|---|
| **Filo → Lampo (MCP tools)** | Lampo’s local models can call Filo’s coding tools — filesystem, shell, search, patches — outside Lampo’s App Sandbox. |
| **Lampo → Filo (prompt editor)** | Edit Filo’s current draft in Lampo’s Prompter UI (`Ctrl+G`), then return the saved text to the TUI. |
| **Lampo → Filo (diff comparer)** | Open the file changes a turn just made in Lampo’s Comparer (`Ctrl+X` or `/changes`; the whole conversation with `Ctrl+Shift+X` or `/changes all`), one window with a tab per file. |

### 1) Filo as an MCP tools server for Lampo

Filo’s MCP server (`filo-mcp`) exposes local coding tools so a host such as Lampo can act on the real filesystem and run shell commands. Server instructions describe the preferred workflow: search before reading, line-sliced reads for large files, `search_replace` / `apply_patch` for edits, and persistent shell state across calls.

**Coding-oriented tools include** (MCP registration set):

- **Read / search:** `read`, `list_directory`, `file_search`, `grep_search`
- **Write / edit:** `write_file`, `search_replace`, `apply_patch`, `replace`, `delete_file`, `move_file`, `create_directory`
- **Shell:** `run_terminal_command`
- **Workspace / orchestration:** `get_workspace_config`, `delegate_task`
- **Web (when enabled):** `fetch_url`. `web_search` is not exposed: it runs through the active LLM provider, and the MCP server has none.
- **Skills:** `activate_skill` when instruction skills are installed

Paths may be absolute or relative to the active workspace. Use `--work-dir` / `-w` to set the primary project and optional additional allowed roots.

<details>
<summary><b>Streamable HTTP (Filo daemon)</b></summary>

Best when Filo should keep running independently of Lampo:

```bash
# Preferred modern flags (binds 127.0.0.1:8080 by default)
filo --mcp tcp --headless --host 127.0.0.1 --port 8080

# Deprecated but still accepted alias for --mcp tcp:
# filo --daemon --headless --host 127.0.0.1 --port 8080
```

Health check:

```bash
curl http://127.0.0.1:8080/ping
```

In Lampo, set **Transport** to `Streamable HTTP` and the endpoint to:

```text
http://127.0.0.1:8080/mcp
```

Optional auth for the HTTP MCP endpoint:

```bash
export FILO_MCP_BEARER_TOKEN="your-secret"
filo --mcp tcp --headless --host 127.0.0.1 --port 8080
```

Clients must then send `Authorization: Bearer <token>`. Prefer localhost unless remote access is required; if you bind `0.0.0.0`, combine a bearer token with firewall rules and never expose MCP to the public internet unprotected.

</details>

<details>
<summary><b>macOS: run the daemon transparently with <code>launchctl</code></b></summary>

To keep Filo available for Lampo without a terminal window, install a user LaunchAgent that runs the same MCP TCP command at login and restarts it if it exits.

```bash
# 1) Write ~/Library/LaunchAgents/com.filo.mcp.plist (adjust ProgramArguments paths)
# 2) Load it:
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.filo.mcp.plist
# later:
launchctl bootout gui/$(id -u) ~/Library/LaunchAgents/com.filo.mcp.plist
```

Minimal plist shape: `Label` `com.filo.mcp`, `RunAtLoad` + `KeepAlive` true, `ProgramArguments` = absolute path to `filo` plus `--mcp` `tcp` `--headless` `--host` `127.0.0.1` `--port` `8080`, optional `StandardOutPath` / `StandardErrorPath` under `~/Library/Logs`. Point Lampo at `http://127.0.0.1:8080/mcp` as usual.

</details>

### 2) Lampo as Filo’s prompt editor

On macOS, Filo can open the current draft in Lampo’s Prompter instead of `$VISUAL` / `$EDITOR`. Filo implements Lampo’s client-neutral Prompter CLI protocol natively — no adapter script is required.

**Interactive setup**

1. Install [Lampo from the Mac App Store](https://apps.apple.com/app/lampo/id6760648195)
2. In Filo’s TUI, open **`/settings`**
3. Choose **Lampo** as the prompt editor backend

**Usage**

- Press **`Ctrl+G`** to edit the current draft in Lampo
- Filo shows opening / editing state, then restores the saved text into the input box when you save in Lampo
- Cancelling in Lampo leaves Filo’s draft unchanged

> Lampo is opt-in, available only in macOS builds, and does not change the behaviour of other editor backends.

### 3) Lampo as Filo’s diff comparer

Every agent turn ends with the net changes it made, listed under its answer. Filo can hand those changes to Lampo’s Comparer instead of keeping them in the terminal, speaking the same client-neutral CLI protocol family — no adapter script is required.

**Interactive setup**

1. Install [Lampo from the Mac App Store](https://apps.apple.com/app/lampo/id6760648195)
2. In Filo’s TUI, open **`/settings`**
3. Choose **Lampo** as the diff comparer

**Usage**

- Press **`Ctrl+X`** or run **`/changes`** to open the most recent turn that changed files
- Press **`Ctrl+Shift+X`** or run **`/changes all`** to open everything the conversation changed: one net diff per file, from before the first turn touched it to now. `Ctrl+Shift+X` needs a terminal that reports Shift with Ctrl (kitty keyboard protocol or modifyOtherKeys: kitty, Ghostty, WezTerm, iTerm2 with CSI u); macOS Terminal sends the same key for both, so use `/changes all` there. A file edited outside Filo over lines a turn wrote is named instead of being folded into the diff
- Each file in a change box also carries a **`↗`** affordance that opens just that file
- Lampo opens one window with a tab per file, reconstructed from the turn’s unified diff
- Add comments in Lampo, then choose **Send Comments** to return them to Filo's prompt draft. As in Lampo's own chat, a comment belongs to the comparison it was made in: Filo keeps it with that turn, shows it again when you reopen the turn or one of its files, and saves it with the conversation. Each comment reaches the prompt once; later sends add only new comments, while edits and removals update what the turn keeps. Comments made in `/changes all` reach the prompt but are not kept, because the whole conversation has no single turn to hold them.
- Filo negotiates structured annotations with the running Lampo. Older Lampo versions keep the existing Markdown comments workflow.
- Closing the Lampo window without sending keeps the turn's comments unchanged.
- A turn that changed nothing, or whose changes carry no diff (binary files, or a file beyond a size budget), says so instead of opening an empty window

> The comparer is opt-in. `Built in` keeps every diff in the transcript, and `Terminal` pages it through `$PAGER` — on any platform.

### File recovery

`/revert` restores the most recent turn's recorded file changes; `/rewind`
rewinds conversation history. Recovery uses native filesystem checkpoints and
works without Git or any other source-control system. Original bytes and file
permissions are saved before writes, separately from the bounded display diff.
Shell, Python, MCP, and hook changes are discovered with a bounded workspace
scan, honoring `.ignore`, `.agentignore`, and `.gitignore` patterns. Symlinks and
Filo's own state are excluded from automatic scans.

On session resume, an unfinished checkpoint is reconciled against actual files
and surfaced for review through `/changes` and `/revert`. Commands are never
automatically replayed. A possibly live recorded shell process group blocks
recovery; a revert also refuses active tool and hook writers in the same Filo
process and later conflicting edits,
then verifies restored contents. Earlier test results do not certify recovered
files: rerun the checks appropriate to the state you intend to keep.

Checkpoints live beside session journals under `recovery/<session-id>/`.
Original storage is capped at 8 MiB per file, 64 MiB and 4,096 files per turn;
the automatic inventory follows the existing 1,000-file turn scan limit.
The newest eight completed checkpoints are retained per session, and all of
them are deleted once the session has been idle for the Revert History setting
(7 days by default, see [Settings](#settings)). Older text
changes can still use their saved diffs; unsupported, excluded, or over-budget
paths are reported as incomplete coverage. Deleting a session removes its
checkpoints. External services and processes that deliberately detach from a
managed process group are outside this recovery boundary.

## Network policy

A model can be talked into sending your project somewhere else, and nothing
in its logs has to show it. `--policy` decides every request that carries the
conversation, a file or tool arguments, before it leaves the process, and binds
the connection to that decision.

```bash
filo --sandbox workspace-write --policy network=ask
filo --sandbox workspace-write --policy network=./policy.json
```

`network=ask` asks before a destination you did not configure; `network=<file>`
loads a JSON policy. With `network=ask`, the provider you selected and the MCP
servers you configured are allowed unless a rule refuses them. In a JSON
policy, `default: deny` also denies those destinations unless a rule allows
them. `--policy` names the kind,
so a new kind is a new name and not a new flag; `network` is the only one
today.

```json
{
  "version": 1, "default": "deny",
  "rules": [{"id": "github", "effect": "allow", "principal": "web_tool",
             "host": "api.github.com", "port": 443}]
}
```

This example only allows the listed web tool destination. Add explicit rules
for the selected model provider and any MCP servers you want to use.

A rule may narrow `principal` (`web_tool`, `child_process`, `mcp_server`,
`model_provider`, optionally `kind:name`), `operation` (`read`, `write`,
`connect`, `invoke`, `infer`), `flow` (`inbound`, `outbound`,
`bidirectional`), `host` (`example.com`, `*.example.com` or a CIDR range) and
`port` (a number or `low-high`). Read from the given path only, never the
workspace; a file that does not parse stops startup.

Web fetches are `read` operations with `bidirectional` flow: the URL can
contain data sent to the destination. An inbound-only rule does not allow them.

The decision binds the connection: no proxy, no redirect, and a host name
reaches only public addresses (`localhost` only loopback, other private hosts
only as an IP literal). Covered: the model provider (Kimi video uploads and
MiniMax token counts included), remote MCP servers, direct web fetches. A
question is shown in the chat that caused it and withdrawn when it stops. Your
own sign-in is not filtered; a refused MCP server is refused before it is
contacted, so its sign-in is never renewed.

Under a policy:

- web search and local stdio MCP servers are unavailable
- shell processes have no network, so `git` over the network and package installs fail
- a WebSocket provider falls back to HTTPS
- sign-in and catalog refreshes that carry no conversation are not mediated

The provider you selected still receives the conversation, and an approved
destination can still receive data in a URL: this is destination authorization,
not a guarantee against data disclosure.
Approvals show the destination, not the request contents. A session approval is
limited to that chat and expires after 12 hours or when the chat is closed.
On macOS sandboxed commands can broadly read host files, with exceptions for
known sensitive paths; the sandbox is not a general file-confidentiality
boundary. Tool output can be included in the conversation sent to the model
provider. Use a provider you trust with that data.

## Settings

Most day-to-day options live in the interactive TUI. Open **`/settings`** for user/workspace preferences (start mode, approval mode, UI chrome, prompt editor, diff comparer, auto-compaction, tool compression, steering mode, storage retention, default effort, tools); `/settings <category>` opens one category directly. Model selection is separate via **`/model`**.

Preferences persist to `~/.config/filo/settings.json` (user) and `./.filo/settings.json` (workspace). Workspace values override user values.

<details>
<summary><b>All settings</b></summary>

| Setting | Key | Options |
|---|---|---|
| Start Mode | `default_mode` | `AUTO`, `BUILD`, `DEBUG`, `RESEARCH`, `EXECUTE` |
| Approval Mode | `default_approval_mode` | `prompt`, `yolo` |
| Default Router Policy | `default_router_policy` | configured policy names |
| Mid-Turn Submit | `mid_turn_submit` | `steer` (default: redirect the active turn), `queue` (let the active turn finish, then run next); `Option+Enter` does the other |
| Prompt Editor | `prompt_editor` | `system` (uses `$VISUAL` / `$EDITOR`), `lampo` (macOS), or an editor command |
| Diff Comparer | `diff_comparer` | `builtin` (the transcript), `terminal` (uses `$PAGER`), `lampo` (macOS), or a pager command |
| Startup Banner | `ui_banner` | `show`, `hide` |
| Footer | `ui_footer` | `show`, `hide` |
| Model Badge | `ui_model_info` | `show`, `hide` |
| Context Meter | `ui_context_usage` | `show`, `hide` |
| Message Timestamps | `ui_timestamps` | `show`, `hide` |
| Activity Spinner | `ui_spinner` | `show`, `hide` |
| Reasoning | `ui_reasoning` | `show`, `hide` |
| Effort · All Providers | `reasoning_effort` | `auto` (default: each model's own default), `off`, `low`, `medium`, `high`, `xhigh`, `max`, `ultra`, `persistent` |
| Effort · Footer Badge | `ui_effort` | `always` (default: the footer's model badge names the effort on every turn), `changed` (only after `/effort` changed it) |
| Effort · one provider | `providers.<name>.reasoning_effort` | the levels above, or `inherit` to follow All Providers over a level set in `config.json` |
| Theme | `ui_theme` | `auto` (asks the terminal for its background at startup), `dark`, `light` |
| Prompt Height | `ui_input_height` | How much of the terminal height the prompt box may grow to for a multi-line prompt before it scrolls: `50%` (default), presets `25%`, `40%`, `60%`, `75%`, `90%`, or any `10%`–`90%`. Follows the terminal when it is resized. In `/settings`, press `E` to type a custom value |
| Auto-Compaction | `auto_compact_threshold` | `auto` (default: 75% of the model's context window, or the provider's own limit where it has one: 90% on OpenAI Responses wires that compact server-side, as Codex does), a share of the window `25%`, `40%`, `50%`, `60%`, `90%` or any `1%`–`100%`, `0` (off), or a fixed token count such as `400000` / `400k` (capped at 75% of the window). In `/settings`, press `E` to type a custom value |
| Tool Compression | `context_compression` | `off`, `light`, `full`, `ultra` |
| Steering Mode | `steering_mode` | `default`, `fallback`, `none` |
| Cold-Cache Guard | `prompt_cache_guard_tokens` | `0` (off), `50000`, `100000` (default), `200000` |
| Cache Expiry Notice | `prompt_cache_notice_seconds` | `auto` (default: a tenth of the cache lifetime, at least 60 s, so 1 min for a 5-minute cache and 6 min for a 1-hour one), `0` (off), `30`, `60`, `120` |
| Cache Keep-Warm | `prompt_cache_keep_warm` | `ask` (default), `auto`, `compact` (at the notice, writes a summary from the warm cache; your next message uses it only if the cache has expired by then) |
| Conversation Retention | `session_retention_days` | `0` (keep forever, default), `30`, `90`, `180`, `365`, or any number of days |
| Revert History | `revert_history_days` | `1`, `7` (default), `30`, `0` (keep with the conversation), or any number of days |
| Tools · Built-in | `builtin_tools` | `full` (default), `advanced`, `basic`, `minimal`, `none`, or a comma-separated list of tool names |
| Tools · one MCP server | `mcp_tool_loading.<name>` | `auto` (withheld only past a tenth of the context window, 20,000 tokens at most), `loaded` (every schema in each request), `on_demand` (loaded through `select_tools`); overrides the server's `deferred` |
| Tools · MCP server's off tools | `mcp_tool_disabled.<name>` | a comma-separated list of that server's tools to withhold from every conversation |

`--steering` on the command line overrides the saved `steering_mode` for that run only.

**Effort.** A turn runs at the level `/effort` (or `--effort`) set for the
conversation; otherwise at the provider's own `reasoning_effort`; otherwise at
the level set for all providers; otherwise at the model's default. `/settings` →
**Effort** (also `/settings effort` or `/effort defaults`) edits the last two:
one row for all providers and one per provider you can use, each showing the
level in effect and where it comes from. A change applies to every open
conversation from its next turn. Some providers ship with a level of their own
(such as Grok, `high`); they keep it until you change their row.
`/effort status` lists all four and marks the one in use. The same keys work in
`config.json`.

The two **Storage** settings are read from the user `settings.json` only, so a
repository's `.filo/settings.json` can never decide what is deleted. They are
applied in the background each time the interactive app starts:

- Conversation Retention deletes saved conversations idle for longer than the
  setting, together with their execution journal, revert history and
  offloaded tool output (and journals or tool output that belong to no saved
  conversation). Conversations you named with `/rename` or bookmarked with
  `/bookmark` are always kept.
- Revert History deletes the file checkpoints behind `/revert` of conversations
  idle for longer than the setting; the conversation itself stays, and
  `/revert` falls back to its saved text diffs.

Nothing a running Filo process has open is touched, and lock files left by
deleted sessions are cleaned up. The **Storage** page of `/settings` also shows
how much disk the saved conversations, their revert history, journals and tool
output take, measured in the background each time `/settings` opens.

Saved conversations (`~/.local/share/filo/sessions/session-*.filo`) are Filo
bundles: one file holding the conversation and the records each later save
appended, compressed to about a third of their JSON size. A bundle is not JSON
on purpose, since its first snapshot alone would be out of date; to read one
yourself, `filo --dump-session <id|index|name|file> | jq` prints the whole
conversation. Conversations older versions saved (`session-*.json` with a
`.json.log`) are still read, and become bundles when next saved or, once idle,
in the same pass, with their revert checkpoints; contents and modification
times are kept, and older and newer versions never hold the same conversation
open at once.

</details>

### Choosing tools

`/settings` → **Tools** (also `/settings tools`) chooses which tools the model
is offered: a preset scale for Filo's built-in tools, a switch per tool, and a
row per MCP server. Enter on a server opens its own tools, each with a switch;
Esc returns to the list.

For a single run, `--tools` overrides the saved choice without changing it:
`filo --tools minimal -p "…"`, `--tools shell,read`, or `--tools none`. It works
in the TUI, `-p` and ACP, and lasts until you change tools in `/settings`.

| Preset | Built-in tools offered |
|---|---|
| Minimal | `run_terminal_command` |
| Basic | adds what a shell does badly: `read` (images, PDFs, line ranges), `apply_patch` (exact multi-file edits), `web_search`, `fetch_url`, `AskUserQuestion` |
| Advanced | adds `grep_search`, `file_search`, `list_directory`, `write_file`, `replace`, `run_verification`, `write_todos`, `task`, `memory`, `conversation` |
| Full | every built-in tool (default), including ones added later |

Switching a tool by hand makes a Custom selection; the scale keeps it one step
to the left of Minimal while you try presets. Presets never remove MCP or skill
tools, `read_tool_result` (which pages output a tool saved) or `select_tools`.
The prompt follows the selection on every framing, Filo's own and the Codex
template: without `task` it does not describe subagents, without `memory` it
asks for no memory capture, without the dedicated search tools it sends searches
to the shell, and without the dedicated tools the working rules ask the model to
combine steps into one command or script. Workflows that pick their own tools
(`/review`, memory upkeep, subagent profiles) are not affected by the built-in
presets. A change applies to every open conversation from its next request;
`filo -p`, ACP and the daemon's `/api/chat` read the setting when they start.

Switching an MCP tool off is different from a preset: it removes that one tool
from the whole process, so no conversation, subagent or external MCP client is
offered it and every call to it is refused, until you switch it back on. The
choice is saved per server as `mcp_tool_disabled` in `settings.json` (the
workspace list replaces the user's); a tool the server no longer has is simply
inert.

`filo -p` connects the same MCP servers as the TUI and waits up to 10 seconds for
them before its first request. A server that fails is reported on stderr and the
run goes on without it. As with the shell, a run without `--trust-tools` calls
their tools without asking.

### Deferred MCP tools

An MCP server with many tools costs their full schemas on every request. By
default (`auto`) Filo declares MCP tools while all of them together fit in a
tenth of the model's context window, up to 20,000 tokens; beyond that it
withholds them. A withheld tool is named, with a one-line summary, in a
`select_tools` tool instead: the model loads tools by exact name, or describes
what it needs in `query` and gets the best matches (BM25 over each tool's name,
description and parameters), then calls them from its next step. A loaded tool
stays loaded for the conversation (until a compaction drops the call that loaded
it). This works with every provider. Where declaring a tool mid-conversation
would lose the prompt cache, the model calls it through a fixed
`call_added_tool` instead; permissions and the transcript see the real tool.

Mark a server `"deferred": true` in `mcp_servers` (`config.json` or
`./.filo/config.json`) to withhold its tools whatever their size:

```json
{"mcp_servers": [{"name": "linear", "transport": "http", "url": "https://mcp.linear.app/mcp", "deferred": true}]}
```

Code-mode models (GPT on the Codex prompt, which call tools from `exec`
scripts) find withheld tools the way Codex does: `tools.tool_search({query})`
returns the matches with their TypeScript declarations, and the script calls
them directly; the `exec` description leaves them out.

The **Tools** page of `/settings` switches a server between Loaded, Automatic
and On demand without reconnecting it, and saves the choice as `mcp_tool_loading` in
`settings.json`, over the server's own `deferred`. Enter on the server opens its
tools so you can switch individual ones off (`mcp_tool_disabled`).

Changing the tools a request offers normally invalidates the provider's prompt
cache. On Kimi Code models whose catalog sets `supports_dynamic_tools`, Filo
instead declares added, removed or changed tools as messages in the
conversation, so loading a tool, reconnecting an MCP server or switching to a
read-only mode keeps the cache.

### Slash commands

| Command | What it does |
|---|---|
| `/settings` | Interactive preferences panel (user or workspace scope) |
| `/dir`   | Add an extra directory, or change the primary working directory |
| `/model` | Switch model / provider / router target |
| `/auth` · `/login` | Authenticate with a provider |
| `/logout` | Sign out of a provider OAuth session |
| `/compression` · `/compress` | Tool output compression (`off`, `light`, `full`, `ultra`) |
| `/steering` · `/agents` | Inspect steering files, switch mode, load or unload individual files |
| `/effort` | Model effort for this conversation (`auto`, `off`, `low`, `medium`, `high`, `xhigh`, `max`, `ultra`, `persistent`); `status` shows what decides it, `defaults` opens its settings |
| `/yolo` | Toggle auto-approval for sensitive tools |
| `/mcp` | List or manage external MCP tool servers |
| `/profile` | List, switch, or clear named profiles |
| `/threads` · `/new` | Switch, rename, create, or close active threads |
| `/sessions` · `/resume` · `/continue` · `/rename` | Manage and resume saved conversation sessions |
| `/prompts` · Ctrl+T | Browse previous prompts. In a draft, type `/prompts` and press Enter to replace it with a selection, or press Ctrl+T to insert at the cursor. Enter inserts the selected prompt and Esc keeps your draft unchanged. |
| `/bookmark [label\|reply\|off]` · `/bookmarks` | Bookmark a conversation (listed first in `/sessions`, kept by retention) or one of its replies; browse bookmarks, this project's first, and open a reply scrolled into view. `B` toggles a bookmark in `/sessions`, `/threads` and the prompts picker (Ctrl+T, `/prompts`), which stars bookmarked threads and lists only them with `*` |
| `/goal` · `/todo` · `/memory` | Session goal, todos, and durable memory |
| `/help` | Full command and keyboard shortcut list |

Write `ultrathink` anywhere in a prompt to run that one turn at `xhigh` effort without
changing `/effort`; a session already at `xhigh` or above is left alone, models
without `xhigh` get their nearest supported level, and providers with no effort
control (for example Gemini API keys or Ollama) run the turn as usual. The word is
ignored when it is quoted, bracketed, in backticks, or part of a file name or path; in
prompts that start with `/` or `!`, skill bodies, `@` files, editor attachments and
input piped alongside `-p`. It works in the terminal, `filo -p` and editors (ACP).
Set `FILO_DISABLE_ULTRATHINK=1` to turn it off.

Skills without an `entry_point` also appear as slash commands: `/<skill-name> [arguments]`.
Skills are discovered from every workspace root and the primary wins name collisions,
except executable (Python `entry_point`) skills, which load only from your own skill
directories and the primary workspace.

### Memory

Durable memory and automatic capture are enabled by default. Models can save stable
preferences and project facts in `~/.config/filo/memory.json` (or
`$XDG_CONFIG_HOME/filo/memory.json`). Entries are bound to the current project's
canonical checkout root; subdirectories share that root, while separate Git
worktrees remain isolated. Session-scoped entries also require the same session.
Recall, tool calls, `/memory` entry commands, and background capture use this same
boundary. Old entries without project identity are preserved but excluded from
recall; explicitly import a reviewed Markdown export into the intended project
with `/memory load` to adopt them. Saved settings remain shared and are respected.
Use `/memory auto off` to stop automatic capture, `/memory off` to disable memory
(`/memory on` brings back the same settings), and `/memory auto on` to re-enable
saving. Background review, consolidation, and skill curation remain off by default.
`/memory pause` stops recall and saving for the current session only, and
`/memory resume` turns them back on; a resumed session keeps its pause.

To start from a blank sheet, or to build up a separate memory, choose the store
for one run with `--memory` (or the `FILO_MEMORY` environment variable; the flag
wins). Neither changes the settings saved in a store:

```bash
filo --memory=off               # no memory at all: nothing recalled, saved, or offered as a tool
filo --memory=~/filo-lab.json   # a separate store, created on first save
filo --memory=~/filo-lab/       # a directory means memory.json inside it
filo --memory=default           # the standard store, even when FILO_MEMORY is set
```

`--export` and `--import` use the chosen store too. Each saved session records the
store it ran with; resuming it with another one keeps this run's store and prints
how to get the original back.
Run `/memory` to open the interactive menu for project entries, capture settings,
session controls, and Markdown import/export. `/memory status` prints the text summary.

### Searching conversations

The agent's `conversation` tool searches saved messages, including turns recovered
from the journal after compaction. The first hits also carry the surrounding
exchange — the opening prompt, the last assistant reply and the next user prompt,
which may correct it — and every message is numbered for `read`. `scan` finds a
case-sensitive literal in one conversation, in message order. A memory can cite
the message it came from (`origin_message`). Setting `FILO_CONVERSATION_VECTORS`
to a local word2vec text file lets semantically similar messages fill result
slots left over after lexical search; nothing is downloaded and lexical search
always works without it (see `SessionEmbeddings.hpp` for the file format).

## Moving your setup to another machine

`filo --export` writes your user configuration to one portable JSON bundle and
`filo --import` applies it on another machine, so you do not have to sign in or
reconfigure providers again. Both commands do their work and exit. A bundle
whose file name ends in `.gz` (or any bundle exported with `--compress`) is
gzip-compressed; `--import` and `--config` read plain and compressed bundles
alike, so there is nothing to unpack.

```bash
# Everything except secrets: settings, providers, MCP servers, memories
filo --export filo-setup.json

# Include OAuth logins, API keys and MCP headers/env, compressed
filo --export filo-setup.json.gz --include-secrets

# Only Claude (its provider entry and its OAuth login)
filo --export claude.json.gz --only claude --include-secrets

# See what would be exported, without writing anything
filo --export --dry-run --only providers

# On the other machine: preview, then apply
filo --import filo-setup.json.gz --dry-run
filo --import filo-setup.json.gz

# Or use a bundle in place, without importing it
filo --config claude.json.gz

# Encrypt in transit with any tool that reads stdin, e.g. age
filo --export - --include-secrets | age -p > filo-setup.age
age -d filo-setup.age | filo --import -
```

<details>
<summary><b>Selecting items</b></summary>

`--only` and `--except` take comma-separated or repeated
selectors and work with both commands. A selector is a kind, `kind:pattern`, or a
bare pattern that matches item names of every kind. Patterns support `*` and `?`.

| Kind | One item per | Notes |
|---|---|---|
| `settings` | top-level key of `config.json`, `auth_defaults.json`, `model_defaults.json`, `profile_defaults.json`, `settings.json` | e.g. `settings:default_provider` |
| `providers` | `providers.<name>` across those files | `api_key` is a secret |
| `mcp` | user-level MCP server | `headers`, `env` and client secrets are secrets |
| `credentials` | OAuth login (`oauth_<name>.json`, plus companion files such as Kimi's device id) | exported only with `--include-secrets` |
| `memories` | project (`~/src/app`) or `global` | archived and session-scoped memories stay behind |

Examples: `--only providers,credentials`, `--only 'memories:*filo'`,
`--except settings`, `--only 'providers:qwen*'`.

</details>

<details>
<summary><b>Secrets and shared logins</b></summary>

Without `--include-secrets`, logins are left out and secret fields
are cut from the remaining items. The export report lists what was withheld.
Importing a bundle without secrets never erases a key: the destination keeps
its own value for every field that was withheld. Bundle files are created
owner-only (`0600`), and Filo refuses to print a bundle containing credentials
to a terminal. Anyone holding a bundle with secrets can use your accounts, so
move it privately and delete it afterwards.

**Shared logins.** Many providers rotate refresh tokens. If two machines use one
imported login at the same time, the first one to refresh it can sign the other
out. In that case, sign in again with `filo --auth <provider>`.

</details>

<details>
<summary><b>Import behaviour</b></summary>

Every selected item is checked before anything is written.
If one item is invalid, nothing is imported. Configuration items replace the
destination's entry with the same name. A `config.json` that does not exist yet
starts from Filo's shipped defaults. Items that will be replaced are first saved to
`~/.config/filo/backups/import-<time>.json`, which `filo --import` can restore.
Memories are merged: facts already present are skipped, and each new fact gets
a fresh local id. Memory paths under the exporting user's home directory move to
the importing user's home directory automatically. For other layouts, use
`--map-path FROM=TO`, for example `--map-path /work=/srv/work`. You can write
`FROM` as stored in the bundle (`~/...`) or as it was on the source machine.

</details>

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, PR guidelines, and code style.

## License

Apache License 2.0. See [LICENSE](LICENSE).
