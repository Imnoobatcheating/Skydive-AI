# Skydive AI — Windows Installation & Build Guide

## 1. Release Artifacts

Running `scripts/build.ps1` produces standalone Windows x64 artifacts in `release/`:

| Artifact | Path | Purpose |
|---|---|---|
| Windows x64 NSIS Installer | `release\Skydive AI Setup 1.0.0.exe` | Interactive installer with optional install directory, Desktop shortcut, Start Menu shortcut, and uninstaller. |
| Differential Update Blockmap | `release\Skydive AI Setup 1.0.0.exe.blockmap` | Used by `electron-updater` for efficient updates. |
| Update Feed Metadata | `release\latest.yml` | Version & SHA-512 integrity manifest consumed by `electron-updater`. |
| Unpacked Standalone App | `release\win-unpacked\Skydive AI.exe` | Direct executable with bundled `resources\backend\skydive-backend.exe`. |

## 2. Installing on Windows

1. Double-click `Skydive AI Setup 1.0.0.exe`.
   - **Code Signing Note**: This build is currently **unsigned** because no Authenticode code-signing certificate is configured in this workspace. Windows SmartScreen may show a "Windows protected your PC" prompt; click **More info → Run anyway** only when installing your own locally built package.
2. Choose an installation folder (defaults to `%LOCALAPPDATA%\Programs\Skydive AI`; no administrator elevation required).
3. Complete the installer. It creates:
   - Desktop shortcut: **Skydive AI**
   - Start Menu entry: **Skydive AI**
   - Uninstaller registered in Windows **Apps & Features**
4. Double-click the **Skydive AI** icon to launch. No Python installation, virtual environment, or terminal window is required.

## 3. Automatic Backend Lifecycle

When launched as a packaged Windows app:
- Electron enforces a **single-instance lock** (`app.requestSingleInstanceLock()`). Launching a second copy focuses the existing window instead of spawning duplicate windows or backends.
- `BackendManager` automatically spawns the bundled `resources\backend\skydive-backend.exe` bound strictly to `127.0.0.1:8765` with a fresh per-session authentication token (`X-Skydive-Token`).
- Startup readiness is verified via `GET http://127.0.0.1:8765/health`. If startup fails or the backend crashes, a clear error banner is displayed in the UI (no infinite restart loop).
- Closing Skydive AI gracefully stops `skydive-backend.exe` (with Windows process-tree cleanup fallback on its own spawned PID only), leaving zero orphaned backend processes.

## 4. Persistent User Data & Uninstallation

User data is stored **outside** the application installation directory so upgrades and reinstalls never delete history or settings:

- **SQLite Database & Settings**: `%APPDATA%\skydive-ai-desktop\data\skydive.db` (configured via `SKYDIVE_DATA_DIR`)
- **Cloud API Keys (if configured)**: Windows Credential Manager (`keyring` service `SkydiveAI`)
- **Uninstall Behavior**: `deleteAppDataOnUninstall: false` preserves `%APPDATA%\skydive-ai-desktop\data` unless manually removed by the user.

## 5. Optional Local AI Dependency (Ollama)

Skydive AI launches and runs without Ollama, but local text planning and local vision require Ollama on `http://127.0.0.1:11434`:
- Text planning model: `qwen2.5:1.5b`
- Vision fallback model: `moondream`

Check Ollama and model connectivity anytime inside **Settings & About**.

## 6. Rebuilding From Source

Prerequisites: Python 3.12+ (with `backend\.venv` and `pyinstaller`) and Node.js 20+ / npm.

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1
```

Build stages:
1. PyInstaller packages `backend\run_backend.py` + FastAPI + UIA DLLs into `backend\dist\skydive-backend\skydive-backend.exe`.
2. Vite + TypeScript compile the React renderer (`frontend\dist`) and Electron main/preload (`frontend\dist-electron`).
3. `electron-builder` packages `release\Skydive AI Setup 1.0.0.exe`, `latest.yml`, `.blockmap`, and `release\win-unpacked\`.
