# Skydive AI — Automatic Updates Architecture & Release Guide

## 1. Architecture

Skydive AI integrates real `electron-updater` in `frontend/electron/updater.ts` (`UpdateController`), wired through secure Electron IPC (`preload.ts`) to the **Settings & About** panel in `frontend/src/App.tsx`.

### Key Guarantees
- **HTTPS Feed Validation**: Production update feeds MUST use `https://`. Untrusted schemes (`http://`, `file://`, `javascript:`) are rejected. Local loopback HTTP (`http://127.0.0.1:<port>`) is permitted **only** when `SKYDIVE_ALLOW_LOCAL_TEST_UPDATE_FEED=1` is explicitly set for local testing.
- **Metadata & Integrity Verification**: Update metadata (`latest.yml`) is validated for semantic version format, non-downgrade (`version >= currentVersion`), release file entries, and mandatory SHA-512 checksums. `electron-updater` verifies the downloaded package SHA-512 hash before marking it ready.
- **No Silent Interruption of Active Work**: Before calling `autoUpdater.quitAndInstall()`, `UpdateController.installUpdate()` queries `GET http://127.0.0.1:8765/health` (`active_task_id`, `active_goal_id`, `active_autonomy_goal_id`). If any task or autonomous goal is running, installation transitions to `deferred` and refuses to restart until the user finishes, pauses, or stops the active task.
- **Clean Backend Shutdown Before Install**: When the user confirms **Restart to Install**, `beforeInstall()` cleanly stops the bundled `skydive-backend.exe` first so no locked executable prevents file replacement.
- **User Data Preservation**: Settings and SQLite history live in `%APPDATA%\skydive-ai-desktop\data\skydive.db` (outside the app install folder) and are never overwritten during updates.
- **Single-Flight Concurrency Protection**: `checkInFlight`, `downloadInFlight`, and `installInFlight` guards prevent simultaneous conflicting checks, downloads, or installs.

## 2. Release Channel Configuration

`frontend/package.json` currently includes a placeholder generic HTTPS publish entry:

```json
"publish": [
  {
    "provider": "generic",
    "url": "https://updates.skydiveai.example/win"
  }
]
```

To enable live production updates:
1. Replace `https://updates.skydiveai.example/win` with your real HTTPS release server URL (or switch `provider` to `"github"` with `owner` and `repo`), OR pass `SKYDIVE_UPDATE_URL=https://...` at runtime.
2. Upload these 3 files from `release/` to the HTTPS feed on each version bump:
   - `latest.yml`
   - `Skydive AI Setup <version>.exe`
   - `Skydive AI Setup <version>.exe.blockmap`

## 3. Code Signing Status

- **Current Status**: **Not code-signed** (no Authenticode certificate is configured in this repository; `win.signAndEditExecutable` is `false` and `CSC_IDENTITY_AUTO_DISCOVERY=false` in `scripts/build.ps1`).
- **Production Recommendation**: For public distribution without Windows SmartScreen warnings, configure a trusted Windows code-signing certificate (`CSC_LINK` and `CSC_KEY_PASSWORD` environment variables or an EV hardware token / Azure Trusted Signing) and remove `signAndEditExecutable: false`.

## 4. Local Isolated Testing

Automatic update flows were tested locally without publishing a public release using `frontend/tests/test_updater_and_lifecycle.mjs`, which starts an isolated loopback HTTP feed server (`127.0.0.1`) serving real `latest.yml` and SHA-512 verified artifacts to verify:
1. HTTPS feed URL enforcement and untrusted scheme rejection
2. Missing SHA-512 / invalid metadata / downgrade rejection
3. No-update-available handling
4. Update-available detection
5. Download HTTP 500 failure recovery
6. Corrupted/interrupted download SHA-512 mismatch rejection
7. Active-task deferral (`deferred` state; refuses to interrupt active task/goal)
8. Clean backend stop + `quitAndInstall` once task completes
9. Persistent user data preservation outside the installation directory

Run the update and lifecycle test suite anytime:

```powershell
Set-Location frontend
node tests\test_updater_and_lifecycle.mjs
```
