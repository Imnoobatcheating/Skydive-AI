# Skydive AI — Phase 0 Baseline Freeze

**Frozen At**: 2027-01-01
**Project Directory**: `<project-root>`
**Target Architecture Track**: `autonomy = broad`, `browser interaction = hybrid` (Browser DOM/CDP deferred to later phase)

---

## 1. Current Architecture

### Backend (`backend/app/`, Python 3.12 + FastAPI + SQLite)
- `config.py` — API token, SQLite path (`backend/data/skydive.db`), Windows Credential Manager secret storage.
- `schemas.py` — Pydantic models for settings, actions, plans, observations, desktop snapshots, tasks, and goals (`GoalState`, `GoalPredicateItem`, `GoalBudget`, `GoalRecord`).
- `database.py` — Thread-safe transactional SQLite storage (`conversations`, `messages`, `tasks`, `task_steps`, `task_checkpoints`, `goals`, `goal_checkpoints`, `settings`, `audit_log`, `memory`), safe additive migrations, secret/base64 stripping, and startup interruption marking (`mark_interrupted_tasks`, `mark_interrupted_goals`).
- `providers.py` — `AIProviderManager` for Cloud (OpenAI-compatible) and Local (Ollama `qwen2.5:1.5b` text + `moondream` vision), strict `role="text"` vs `role="vision"` separation, `num_predict=640` JSON mode, `done_reason` tracking, `json.JSONDecoder().raw_decode()` extraction.
- `scheduler.py` — `ResourceScheduler` (`max_concurrency=1`) for 8 GB RAM / Intel Core i3-1115G4 hardware.
- `controller.py` — `DesktopController` (allowlisted apps: `notepad`, `calc`, `mspaint`, `chrome`; trusted Chrome path resolution; `open_url` with safe `http`/`https` validation; shared `normalize_url`, `urls_equivalent`, `compare_browser_urls`; PyAutoGUI + Win32 window focus).
- `vision.py` — `VisionEngine` (on-demand screenshots, Windows UI Automation control grounding & Chrome address-bar URL + `DocumentControl` traversal, UIA text readback, optional Tesseract OCR, on-demand `moondream` analysis, multi-source deduplication).
- `desktop_intelligence.py` — `DesktopIntelligence` (`DesktopSnapshot`, Win32 window enumeration, PID/process lookup, `IsHungAppWindow` responsiveness check, `diff_snapshots`, stale HWND detection).
- `action_registry.py` — Allowlisted action validation and strict UIA-grounded `click_element` execution.
- `security.py` — `SafetyEngine` (Normal/Turbo execution policy, context-aware `OPEN_URL` classification, `HIGH` risk approval for destructive/sensitive actions, blocked system hotkeys).
- `agent.py` — `AgentCore` (11-state Hybrid Agent loop `run_task_hybrid`, bounded recovery/replanning, `OPEN_URL` duplicate guard + `MAX_OPEN_URL_RETRIES=1`, non-idempotent timeout guard, `safe_resume_task`, single bounded plan-repair attempt) + `EmergencyStop`.
- `goal_engine.py` — `GoalEngine` (13-state Goal Mode machine, `GoalEvaluator`, natural-language predicate parser, grounded action metadata validator, bounded goal loop reusing `run_task_hybrid`, safe resume).
- `main.py` — FastAPI REST server on `127.0.0.1:8765` with `X-Skydive-Token` authentication.

### Frontend (`frontend/`, Electron + React + TypeScript + Vite)
- `electron/main.ts`, `electron/preload.ts` — Hardened Electron shell (`contextIsolation: true`, `nodeIntegration: false`, `sandbox: true`, strict CSP, global `Ctrl+Shift+Escape` Emergency Stop).
- `src/App.tsx`, `src/api.ts`, `src/types.ts`, `src/index.css` — Dark minimal desktop UI with Chat, Goal Mode, Tasks, Activity History, Normal/Turbo toggle, Live Screen Preview, Desktop Intelligence, Hybrid Agent, Vision & Perception status, and Approval modals.

---

## 2. Active API Surface
- Health & Mode: `GET /health`, `PUT /api/execution-mode`, `GET/PUT /api/settings`
- Providers: `POST /api/providers/test`, `GET /api/providers/local-models`, `GET /api/providers/capabilities`
- Vision & Screen: `GET /api/screen/capture`, `GET /api/screen/ocr`, `GET /api/vision/observe`, `GET /api/vision/status`, `POST /api/vision/analyze`, `POST /api/vision/ask`
- Desktop Intelligence: `GET /api/desktop/status`, `GET /api/desktop/windows`, `GET /api/desktop/observe`, `GET /api/desktop/changes`
- Chat & Conversations: `GET/POST /api/conversations`, `GET /api/conversations/{id}/messages`, `POST /api/chat`
- Tasks & Hybrid Agent: `GET /api/tasks`, `GET /api/tasks/resumable`, `GET /api/tasks/{id}`, `GET /api/tasks/{id}/checkpoints`, `POST /api/tasks/{id}/step|run|run-hybrid|pause|resume|resume-safe|approve|cancel`, `GET /api/agent/status`, `GET /api/resources/status`
- Goal Mode: `GET/POST /api/goals`, `GET /api/goals/{id}`, `GET /api/goals/{id}/checkpoints`, `POST /api/goals/{id}/run|approve|pause|resume|cancel`
- Safety & Audit: `POST /api/emergency-stop`, `POST /api/emergency-stop/reset`, `GET /api/audit`, `POST /api/memory/clear`

---

## 3. Baseline Verification Results (Pre-Phase 1)
Executed on `<project-root>` before any Phase 1 edits:

- **Python compile** (`py_compile app/*.py`): **PASS** (`exit 0`)
- **Backend pytest** (`pytest -q`): **PASS** (`119 passed, 1 warning in 18.35s`, `exit 0` across 20 test modules)
- **Frontend TypeScript** (`npx tsc --noEmit`): **PASS** (`exit 0`)
- **Frontend production build** (`npm run build` — `vite build && tsc -p tsconfig.electron.json`): **PASS** (`exit 0`, built in `2.01s`)

---

## 4. Confirmed Baseline Limitations
1. **No unified World State abstraction**: `DesktopIntelligence` and `VisionEngine` expose separate snapshots without a single freshness-validated World State combining active window, minimized windows, dialogs, browser presence, tab titles, and UIA metadata.
2. **No pre-planning Intent Engine**: Requests go directly to `GoalEngine` regex parsing or LLM planning without structured intent classification (`SEARCH_WEB`, `FIND_CONTENT`, `READ_CONTENT`, `NAVIGATE`, `OPEN_APPLICATION`, `FILE_OPERATION`, `DESKTOP_INTERACTION`, `MULTI_STEP_TASK`, `UNKNOWN`) or clarification gating for ambiguous prompts.
3. **No scoped per-task Task Memory**: Runtime context (intent, reuse decision, verified URLs, completed/failed steps, replan notes) is spread across local variables and DB rows rather than an isolated per-task memory object.
4. **No explicit App Reuse Intelligence**: Reuse vs. launch decisions are implicit inside `controller.open_app` and `_prune_already_verified_steps` rather than a dedicated pre-plan decision layer.
5. **Hardware & optional tools**: Intel Core i3-1115G4 (CPU-only) with 7.73 GB RAM; Tesseract OCR is not installed (optional); Browser DOM/CDP is not yet implemented (planned for a later phase).

---

## 5. Protected Invariants (Must Not Be Broken)
- `SafetyEngine` Normal/Turbo policy and `HIGH`-risk approval requirements (including context-aware `OPEN_URL` classification).
- `ActionRegistry` strict allowlist and UIA grounding rules.
- `EmergencyStop` highest-priority halt and reset behavior.
- Strict model-role separation (`qwen2.5:1.5b` text planner vs. `moondream` on-demand vision) and `ResourceScheduler(max_concurrency=1)`.
- Existing SQLite tables, migrations, checkpoints, and `mark_interrupted_tasks` / `mark_interrupted_goals` safe-resume guarantees.
- `OPEN_URL` duplicate navigation guard and `MAX_OPEN_URL_RETRIES` cap.
- Existing 119 backend tests and frontend production build.
