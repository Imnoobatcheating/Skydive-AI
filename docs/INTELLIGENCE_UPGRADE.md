# Skydive AI — Intelligence Upgrade

## Overview

The Intelligence Upgrade resolves the root failure where websites (such as YouTube, Google, or GitHub) were misclassified as desktop applications and passed to `open_app("youtube")`, while adding universal target resolution, Vietnamese/English natural-language intent understanding, capability-aware planning, and bounded deterministic self-correction.

## 1. Universal Target Resolver (`backend/app/target_resolver.py`)

Before planning any actions, `TargetResolver.resolve()` deterministically classifies user targets into structured `TargetCategory` values (`schemas.py`):

| Category | Examples | Resolution Behavior |
|---|---|---|
| `desktop_app` | Chrome, Notepad, Calculator, Paint (and known unsupported apps like Photoshop, Blender, AutoCAD) | Supported allowlisted apps resolve to canonical app IDs; unsupported desktop apps are flagged `supported=False` honestly rather than guessed or invoked via shell. |
| `website` | YouTube, Google, GitHub, Wikipedia, Gmail, Stack Overflow, Reddit, Docs, etc. | Resolved to canonical `https://` URLs with `browser_app="chrome"`. **Never passed to `open_app`.** |
| `url` | Explicit `http://` or `https://` URLs | Validated scheme and routed through Chrome browser navigation. |
| `file` | Explicit local file paths or vague references (`"file này"`) | Existing explicit paths are inspected via safe read-only paths; vague file references request clarification instead of inventing paths. |
| `folder` | `Documents`, `Desktop`, `Downloads` | Resolved to standard user directories without destructive actions. |
| `browser_tab` | `"current browser tab"`, `"tab hiện tại"` | Targets active Chrome window/tab context. |
| `app_window` | `"mở lại cửa sổ đang làm việc"`, `"active window"` | Focuses existing application window without spawning duplicates. |
| `ui_element` | Buttons, menus, search fields | Routed to UIA/DOM element grounding. |
| `search_query` | `"Tìm một video Minecraft hay."` | Routes to browser search & inspect workflow. |
| `ambiguous` | Underspecified references | Sets `requires_clarification=True` so Skydive asks instead of guessing. |

## 2. Natural-Language Intent Understanding (`backend/app/intent_engine.py`)

`IntentEngine` supports English, Vietnamese, and mixed VI/EN informal phrasing deterministically before falling back to the local Qwen text model:

- `"Mở YouTube."` → `navigate` to `https://www.youtube.com/` via Chrome (`website`).
- `"Vào YouTube xem Minecraft."` / `"Mở video đầu tiên về Minecraft."` / `"Open YouTube and play a Minecraft video"` → `search` on YouTube with constraint `open_result:true` (opens top grounded result and verifies navigation).
- `"Tìm một video Minecraft hay."` → `search` on YouTube with `open_result:false` (inspects and ranks results without auto-playing).
- `"Tìm tutorial Java rồi ghi lại vào Notepad."` → multi-app workflow (`search` + `output_app:notepad`).
- `"Đọc file này và tóm tắt."` → `requires_clarification=True` (asks user for the exact file path; never fabricates one).
- `"Mở lại cửa sổ đang làm việc."` → `interact_ui` with `focus_previous_window`.

## 3. Capability-Aware Planning & Bounded Self-Correction

- **`AdaptivePlanner.inspect_capabilities()`** (`backend/app/adaptive_planner.py`): Evaluates whether the requested target is supported by `ActionRegistry` and `BrowserAdapter` before generating stages. Unsupported desktop apps (e.g. `"Open Photoshop"`) produce an honest `ASK_FOR_CLARIFICATION` plan explaining the capability limit instead of failing mid-execution or inventing shell commands.
- **`AgentCore._parse_and_validate_plan()`** (`backend/app/agent.py`): Includes a deterministic, bounded self-correction rule — if an LLM planner ever proposes `open_app("youtube")` (or another known website), Skydive rewrites it to `open_url("https://www.youtube.com/")` before running `ActionRegistry` and `SafetyEngine` validation.
- **Safety Preserved**: `ActionRegistry` allowlist, `SafetyEngine`, Normal/Turbo approval boundaries, and `EmergencyStop` remain fully enforced on every rewritten or planned action.

## 4. Video Playback & Verification (`backend/app/autonomy_orchestrator.py`)

When the user explicitly requests opening/playing a video (`open_result:true`), `AutonomyOrchestrator`:
1. Reuses existing Chrome when available and navigates to YouTube.
2. Searches and inspects real grounded video results via Phase 3 Hybrid Browser Perception.
3. Ranks results with `SemanticRanker`.
4. Validates the top grounded video URL through `AutonomyPolicy` + `SafetyEngine` and opens it.
5. Verifies navigation against the actual browser URL before reporting completion.

When the user only asks to find/recommend videos (`open_result:false`), Skydive stops after presenting grounded ranked results without playing a video.
