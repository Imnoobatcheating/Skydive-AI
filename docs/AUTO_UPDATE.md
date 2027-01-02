# Skydive AI — Automatic Updates Architecture & Release Guide

## 1. Default Production Channel: GitHub Releases

Skydive AI uses **GitHub Releases** as its default production update provider via `electron-builder` (`25.1.8`) and `electron-updater` (`6.8.11`).

Configuration in `frontend/package.json`:

```json
"publish": [
  {
    "provider": "github",
    "owner": "Imnoobatcheating",
    "repo": "Skydive-AI",
    "releaseType": "release"
  }
]
```

During Windows packaging (`npm run build:win`), `electron-builder` generates `resources/app-update.yml` inside the installed application with:

```yaml
owner: Imnoobatcheating
repo: Skydive-AI
provider: github
releaseType: release
updaterCacheDirName: skydive-ai-desktop-updater
```

Because `Imnoobatcheating/Skydive-AI` is a **public** repository, `electron-updater`'s `GitHubProvider` reads published releases directly over HTTPS without requiring or embedding any GitHub personal access token, OAuth token, or secret.

## 2. Provider Selection Precedence (`frontend/electron/updater.ts`)

`resolveUpdateProviderConfig()` enforces a single deterministic decision path initialized **once** in `UpdateController.init()` (and never overwritten during periodic checks):

1. **Explicit `SKYDIVE_UPDATE_URL` or `feedUrl` (valid)** → **Generic** provider (`autoUpdater.setFeedURL({ provider: "generic", url })` called exactly once).
   - Production Generic feeds must use `https://`.
   - Local loopback HTTP (`http://127.0.0.1:<port>` or `http://localhost:<port>`) is allowed **only** when `SKYDIVE_ALLOW_LOCAL_TEST_UPDATE_FEED=1` is explicitly set.
2. **Explicit `SKYDIVE_UPDATE_URL` or `feedUrl` (invalid)** → **Invalid** (`phase: "error"`). Fails safely with a clear error and **never** silently falls back to GitHub.
3. **No custom URL + packaged production build (`app.isPackaged === true`)** → **GitHub** provider loaded natively from `resources/app-update.yml` (without calling `setFeedURL`).
4. **No custom URL + development build (`app.isPackaged === false`)** → **Disabled**. Production update checks are skipped in dev builds unless a valid local test feed is explicitly configured.

## 3. Security & Reliability Safeguards

- **Integrity & Metadata Validation**: `validateUpdateMetadata()` validates SemVer 2.0.0 version format, rejects prereleases when `allowPrerelease = false`, rejects downgrades (`compareSemver(new, current) < 0`, ignoring `+build` metadata and ranking `-prerelease < release`), and requires non-empty release files with SHA-512 checksums. `electron-updater` verifies downloaded installer SHA-512 hashes before marking an update ready.
- **No Interruption of Active Tasks**: Before restarting, `installUpdate()` checks `GET http://127.0.0.1:8765/health` (`active_task_id`, `active_goal_id`, `active_autonomy_goal_id`). If any task or autonomous goal is running, installation transitions to `deferred` and refuses to restart.
- **Clean Backend Shutdown Before Install**: `beforeInstall()` cleanly stops the bundled `skydive-backend.exe` before calling `autoUpdater.quitAndInstall(false, true)`.
- **Single-Flight Protection**: `checkInFlight`, `downloadInFlight`, and `installInFlight` prevent concurrent conflicting checks, downloads, or restart calls.
- **User Data Preservation**: SQLite history and settings live in `%APPDATA%\skydive-ai-desktop\data\skydive.db` (outside the installation directory) and remain intact across updates.
- **Check Schedule**: Packaged builds check for updates 12 seconds after startup and every 6 hours thereafter, plus manual **Check for Updates** in Settings & About. Download and restart remain explicit user actions (`autoDownload = false`, `autoInstallOnAppQuit = false`).

## 4. Required GitHub Release Assets & Release Procedure

### Release Steps
1. Bump `"version"` in `frontend/package.json` (e.g., `1.0.0` → `1.0.1`).
2. Build and verify locally:
   ```powershell
   Set-Location frontend
   $env:CSC_IDENTITY_AUTO_DISCOVERY = "false"
   npm run build
   npx tsc --noEmit
   npm run build:win
   ```
3. Verify `release/latest.yml` version, file size, and SHA-512 match the generated installer bytes.
4. Create a published (non-draft, non-prerelease) GitHub Release tagged `v<version>` on `Imnoobatcheating/Skydive-AI` and upload **all three assets**:
   - `latest.yml`
   - `Skydive-AI-Setup-<version>.exe`
   - `Skydive-AI-Setup-<version>.exe.blockmap`

> **GitHub Asset Naming:** `frontend/package.json` configures `build.nsis.artifactName = "Skydive-AI-Setup-${version}.${ext}"`, so `electron-builder` directly outputs `Skydive-AI-Setup-<version>.exe` and `Skydive-AI-Setup-<version>.exe.blockmap` matching `latest.yml` and `GitHubProvider.resolveFiles()` with no manual renaming required.

## 5. Local Isolated Test Feed

To test update flows locally without publishing to GitHub:
- Set `SKYDIVE_UPDATE_URL=http://127.0.0.1:<port>` and `SKYDIVE_ALLOW_LOCAL_TEST_UPDATE_FEED=1`.
- Or run the automated updater & lifecycle test suite (no internet required):
  ```powershell
  Set-Location frontend
  node tests\test_updater_and_lifecycle.mjs
  ```

## 6. Code Signing Limitations

- Builds are currently **unsigned** (`win.signAndEditExecutable: false`, no Authenticode certificate configured).
- Windows SmartScreen may warn on first run or update install until a trusted Windows code-signing certificate (`CSC_LINK` / `CSC_KEY_PASSWORD` or Azure Trusted Signing) is configured and `signAndEditExecutable` is re-enabled.

## 7. Verification Status

- **Implemented**: GitHub Releases publish config (`Imnoobatcheating/Skydive-AI`), unified `resolveUpdateProviderConfig()`, SemVer 2.0.0 `compareSemver()`, `installUpdate()` single-flight race fix, and safety guards.
- **Unit-tested**: 17/17 tests passing in `frontend/tests/test_updater_and_lifecycle.mjs` (GitHub default, Generic override, invalid URL non-fallback, loopback opt-in, dev-mode disable, single-init, periodic invariance, SemVer/prerelease/SHA-512/downgrade checks, active-task deferral, backend-stop-before-restart ordering, single-flight concurrency, and real `skydive-backend.exe` lifecycle).
- **Build-verified**: Both `1.0.0` (`release/v1.0.0/` + `release/`) and `1.0.1` (`release/v1.0.1-test/`) Windows x64 NSIS installers built cleanly with matching `latest.yml`, `.blockmap`, SHA-512 hashes, and `app-update.yml` pointing to `Imnoobatcheating/Skydive-AI` (zero placeholder URLs).
- **GitHub-published**: **Verified** — `v1.0.1` published on `Imnoobatcheating/Skydive-AI` with `latest.yml`, `Skydive-AI-Setup-1.0.1.exe`, and `Skydive-AI-Setup-1.0.1.exe.blockmap` (public `latest.yml` reachable via HTTP 200 with matching size `106081367` and SHA-512).
- **Installed-app GitHub E2E-verified (2027-01-01)**: **Passed** — Live auto-update from installed `1.0.0` to `1.0.1` completed end-to-end:
  - GitHub Releases provider detected `v1.0.1` from `Imnoobatcheating/Skydive-AI`.
  - Update downloaded and installed cleanly.
  - Application restarted as `v1.0.1` with packaged updater config (`resources/app-update.yml`) pointing to `Imnoobatcheating/Skydive-AI`.
  - Bundled backend connected; Ollama connected with `Qwen 2.5 1.5B` and `Moondream` available.
  - User data preserved across the upgrade (pre-upgrade backup retained at `Desktop/Skydive-Backup-20270101`).
