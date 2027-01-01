# Skydive AI — Windows Desktop AI Agent

Independent, privacy-first Windows desktop AI agent built with **Python (FastAPI + SQLite)** and **Electron + React + TypeScript**.

## Architecture
- `backend/app/main.py` — FastAPI localhost-only server with token authentication (`X-Skydive-Token`).
- `backend/app/providers.py` — `AIProviderManager` supporting **Local (Ollama)**, **Cloud (OpenAI-compatible)**, and **Hybrid** routing with cloud-screenshot privacy guard.
- `backend/app/vision.py` — On-demand screenshot capture (`mss` + `PIL`) and optional OCR (`pytesseract`).
- `backend/app/controller.py` — Validated Windows desktop controller (`pyautogui` + `pywin32` window inspection/focus).
- `backend/app/action_registry.py` — Strict allowlisted action registry (no arbitrary Python/shell execution).
- `backend/app/security.py` — `SafetyEngine` risk assessment, sensitive action approval gating, and blocked system hotkeys.
- `backend/app/agent.py` — `AgentCore` structured planning, step-by-step execution, max-step guard, and independent `EmergencyStop`.
- `backend/app/database.py` — SQLite persistence for conversations, messages, tasks, steps, settings, audit logs, and memory.
- `frontend/` — Electron (`contextIsolation: true`, `nodeIntegration: false`, `sandbox: true`, global `Ctrl+Shift+Escape` emergency stop) + React/Vite dark UI.

## Quick Start (Windows PowerShell)
```powershell
# 1. Setup backend & frontend
.\scripts\setup.ps1

# 2. Launch in development mode
.\scripts\dev.ps1
```

## Local AI (Ollama)
Ollama was not detected on PATH during initial inspection. To use Local mode:
1. Install Ollama from https://ollama.com/download
2. Pull a model: `ollama pull llama3.2` (and optionally `ollama pull llava` for vision)
3. Click **Settings -> Test Local** in Skydive AI.

## Cloud AI
Configure an OpenAI-compatible endpoint and API key in **Settings**. Keys are stored in **Windows Credential Manager** via `keyring`.

## Testing
```powershell
cd backend
.\.venv\Scripts\python -m pytest -v
```

## Notes
- **npm 11+**: `scripts/setup.ps1` automatically runs `node node_modules/electron/install.js` if `electron.exe` was skipped by npm's `allowScripts` policy.
- **Optional OCR**: Install `pytesseract` and Tesseract OCR if you want local OCR via `/api/screen/ocr`.
