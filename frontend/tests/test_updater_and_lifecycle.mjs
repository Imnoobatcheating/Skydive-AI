import assert from "node:assert/strict";
import crypto from "node:crypto";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import http from "node:http";
import Module from "node:module";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, "..");
const distElectronDir = path.join(frontendRoot, "dist-electron");
const backendExePath = path.resolve(frontendRoot, "..", "backend", "dist", "skydive-backend", "skydive-backend.exe");

function startLocalFeedServer(handler) {
  return new Promise((resolve) => {
    const server = http.createServer(handler);
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, port: addr.port, url: `http://127.0.0.1:${addr.port}` });
    });
  });
}

function parseSimpleLatestYml(text) {
  const versionMatch = text.match(/^version:\s*(.+)$/m);
  const urlMatch = text.match(/url:\s*(.+)$/m);
  const shaMatch = text.match(/sha512:\s*(.+)$/m);
  return {
    version: versionMatch ? versionMatch[1].trim() : "",
    files: urlMatch || shaMatch ? [{ url: urlMatch ? urlMatch[1].trim() : "", sha512: shaMatch ? shaMatch[1].trim() : "" }] : [],
  };
}

function createUpdateHarness() {
  const fakeAutoUpdater = new EventEmitter();
  fakeAutoUpdater.autoDownload = true;
  fakeAutoUpdater.autoInstallOnAppQuit = true;
  fakeAutoUpdater.allowDowngrade = true;
  fakeAutoUpdater.allowPrerelease = true;
  fakeAutoUpdater._feedUrl = "";
  fakeAutoUpdater._lastInfo = null;
  fakeAutoUpdater.setFeedURLCalls = [];
  fakeAutoUpdater.checkCalls = 0;
  fakeAutoUpdater.downloadCalls = 0;
  fakeAutoUpdater.quitAndInstallCalls = 0;
  fakeAutoUpdater.callOrder = [];
  fakeAutoUpdater.customCheckHandler = null;
  fakeAutoUpdater.customDownloadHandler = null;

  fakeAutoUpdater.resetMetrics = () => {
    fakeAutoUpdater.removeAllListeners();
    fakeAutoUpdater._feedUrl = "";
    fakeAutoUpdater._lastInfo = null;
    fakeAutoUpdater.setFeedURLCalls = [];
    fakeAutoUpdater.checkCalls = 0;
    fakeAutoUpdater.downloadCalls = 0;
    fakeAutoUpdater.quitAndInstallCalls = 0;
    fakeAutoUpdater.callOrder = [];
    fakeAutoUpdater.customCheckHandler = null;
    fakeAutoUpdater.customDownloadHandler = null;
  };

  fakeAutoUpdater.setFeedURL = (opts) => {
    fakeAutoUpdater.setFeedURLCalls.push(opts);
    fakeAutoUpdater._feedUrl = typeof opts === "string" ? opts : opts.url;
  };

  fakeAutoUpdater.checkForUpdates = async () => {
    fakeAutoUpdater.checkCalls += 1;
    if (fakeAutoUpdater.customCheckHandler) {
      return fakeAutoUpdater.customCheckHandler();
    }
    fakeAutoUpdater.emit("checking-for-update");
    if (!fakeAutoUpdater._feedUrl) {
      // Simulated packaged GitHub provider check (no setFeedURL override)
      const info = { version: "1.0.0", files: [] };
      fakeAutoUpdater.emit("update-not-available", info);
      return { updateInfo: info };
    }
    const res = await fetch(`${fakeAutoUpdater._feedUrl}/latest.yml`);
    if (!res.ok) {
      const err = new Error(`Feed HTTP ${res.status}`);
      fakeAutoUpdater.emit("error", err);
      throw err;
    }
    const text = await res.text();
    const info = parseSimpleLatestYml(text);
    fakeAutoUpdater._lastInfo = info;
    if (!info.version || info.version === "1.0.0") {
      fakeAutoUpdater.emit("update-not-available", info);
      return { updateInfo: info };
    }
    fakeAutoUpdater.emit("update-available", info);
    return { updateInfo: info };
  };

  fakeAutoUpdater.downloadUpdate = async () => {
    fakeAutoUpdater.downloadCalls += 1;
    if (fakeAutoUpdater.customDownloadHandler) {
      return fakeAutoUpdater.customDownloadHandler();
    }
    const info = fakeAutoUpdater._lastInfo;
    if (!info || !info.files?.[0]?.url) {
      const err = new Error("No update file URL available");
      fakeAutoUpdater.emit("error", err);
      throw err;
    }
    const fileEntry = info.files[0];
    const res = await fetch(`${fakeAutoUpdater._feedUrl}/${fileEntry.url}`);
    if (!res.ok) {
      const err = new Error(`Download HTTP ${res.status}`);
      fakeAutoUpdater.emit("error", err);
      throw err;
    }
    const buf = Buffer.from(await res.arrayBuffer());
    fakeAutoUpdater.emit("download-progress", { percent: 50, bytesPerSecond: 102400 });
    const actualSha = crypto.createHash("sha512").update(buf).digest("base64");
    if (actualSha !== fileEntry.sha512) {
      const err = new Error("SHA-512 checksum mismatch (corrupted or interrupted download)");
      fakeAutoUpdater.emit("error", err);
      throw err;
    }
    fakeAutoUpdater.emit("download-progress", { percent: 100, bytesPerSecond: 102400 });
    fakeAutoUpdater.emit("update-downloaded", info);
    return ["local-artifact"];
  };

  fakeAutoUpdater.quitAndInstall = () => {
    fakeAutoUpdater.quitAndInstallCalls += 1;
    fakeAutoUpdater.callOrder.push("quitAndInstall");
  };

  const origLoad = Module._load;
  Module._load = function (request, parent, isMain) {
    if (request === "electron") {
      return { app: { getVersion: () => "1.0.0", isPackaged: true } };
    }
    if (request === "electron-updater") {
      return { autoUpdater: fakeAutoUpdater };
    }
    return origLoad.call(this, request, parent, isMain);
  };

  const require = Module.createRequire(import.meta.url);
  delete require.cache[path.join(distElectronDir, "updater.js")];
  const updaterMod = require(path.join(distElectronDir, "updater.js"));
  const backendMgrMod = require(path.join(distElectronDir, "backendManager.js"));
  Module._load = origLoad;

  return { fakeAutoUpdater, updaterMod, backendMgrMod };
}

async function runTests() {
  const { fakeAutoUpdater, updaterMod, backendMgrMod } = createUpdateHarness();
  const {
    UpdateController,
    compareSemver,
    resolveUpdateProviderConfig,
    validateUpdateFeedUrl,
    validateUpdateMetadata,
  } = updaterMod;
  const { BackendManager } = backendMgrMod;

  let passed = 0;
  async function test(name, fn) {
    await fn();
    passed += 1;
    console.log(`PASS [${passed}]: ${name}`);
  }

  // 1. Provider selection: GitHub default for packaged builds
  await test("Provider selection: packaged build without custom URL selects GitHub and never calls setFeedURL", async () => {
    fakeAutoUpdater.resetMetrics();
    const resolved = resolveUpdateProviderConfig({ isPackaged: true, feedUrl: "", allowLocalTestFeed: false });
    assert.equal(resolved.provider, "github");
    assert.equal(resolved.canCheck, true);

    const ctrl = new UpdateController({
      currentVersion: "1.0.0",
      isPackaged: true,
      feedUrl: "",
      isAgentBusy: async () => false,
      beforeInstall: async () => {},
    });
    ctrl.init();
    assert.equal(ctrl.getProviderConfig().provider, "github");
    assert.equal(fakeAutoUpdater.setFeedURLCalls.length, 0);
    assert.equal(fakeAutoUpdater.allowDowngrade, false);
    assert.equal(fakeAutoUpdater.allowPrerelease, false);

    // Multiple periodic checks must never call setFeedURL or overwrite GitHub provider
    process.env.SKYDIVE_UPDATE_URL = "https://should-not-overwrite.example/win";
    try {
      const st1 = await ctrl.checkForUpdates();
      const st2 = await ctrl.checkForUpdates();
      assert.equal(st1.provider, "github");
      assert.equal(st2.provider, "github");
      assert.equal(fakeAutoUpdater.setFeedURLCalls.length, 0);
      assert.equal(fakeAutoUpdater.checkCalls, 2);
    } finally {
      delete process.env.SKYDIVE_UPDATE_URL;
      ctrl.dispose();
    }
  });

  // 2. Provider selection: Generic custom HTTPS URL override initialized once
  await test("Provider selection: valid custom HTTPS URL selects Generic and initializes exactly once", async () => {
    fakeAutoUpdater.resetMetrics();
    const ctrl = new UpdateController({
      currentVersion: "1.0.0",
      isPackaged: true,
      feedUrl: "https://updates.example.com/win/",
      isAgentBusy: async () => false,
      beforeInstall: async () => {},
    });
    ctrl.init();
    ctrl.init(); // Repeated init must be a no-op
    assert.equal(ctrl.getProviderConfig().provider, "generic");
    assert.equal(ctrl.getProviderConfig().feedUrl, "https://updates.example.com/win");
    assert.equal(fakeAutoUpdater.setFeedURLCalls.length, 1);
    assert.deepEqual(fakeAutoUpdater.setFeedURLCalls[0], {
      provider: "generic",
      url: "https://updates.example.com/win",
    });
    ctrl.dispose();
  });

  // 3. Provider selection: invalid custom URL fails safely and NEVER falls back to GitHub
  await test("Provider selection: invalid custom URL fails safely and never falls back to GitHub", async () => {
    fakeAutoUpdater.resetMetrics();
    for (const badUrl of ["http://updates.example.com/win", "file:///C:/temp", "javascript:alert(1)", "not-a-url"]) {
      const ctrl = new UpdateController({
        currentVersion: "1.0.0",
        isPackaged: true,
        feedUrl: badUrl,
        allowLocalTestFeed: false,
        isAgentBusy: async () => false,
        beforeInstall: async () => {},
      });
      ctrl.init();
      assert.equal(ctrl.getProviderConfig().provider, "invalid");
      assert.equal(ctrl.getStatus().phase, "error");
      const st = await ctrl.checkForUpdates();
      assert.equal(st.phase, "error");
      assert.equal(st.provider, "invalid");
      assert.equal(fakeAutoUpdater.setFeedURLCalls.length, 0);
      assert.equal(fakeAutoUpdater.checkCalls, 0);
      ctrl.dispose();
    }
  });

  // 4. Local loopback HTTP feed opt-in gating
  await test("Provider selection: loopback HTTP feed requires explicit SKYDIVE_ALLOW_LOCAL_TEST_UPDATE_FEED opt-in", async () => {
    assert.equal(validateUpdateFeedUrl("http://127.0.0.1:9999", false).valid, false);
    assert.equal(validateUpdateFeedUrl("http://localhost:9999", false).valid, false);
    assert.equal(validateUpdateFeedUrl("http://127.0.0.1:9999", true).valid, true);
    assert.equal(validateUpdateFeedUrl("http://127.0.0.1:9999", true).isLocalTestFeed, true);
    assert.equal(validateUpdateFeedUrl("http://example.com:9999", true).valid, false);
  });

  // 5. Development build without local test feed disables production update checks
  await test("Provider selection: development build without custom feed does not perform production update checks", async () => {
    fakeAutoUpdater.resetMetrics();
    const ctrl = new UpdateController({
      currentVersion: "1.0.0",
      isPackaged: false,
      feedUrl: "",
      isAgentBusy: async () => false,
      beforeInstall: async () => {},
    });
    ctrl.init();
    assert.equal(ctrl.getProviderConfig().provider, "disabled");
    const st = await ctrl.checkForUpdates();
    assert.equal(st.phase, "idle");
    assert.equal(st.provider, "disabled");
    assert.equal(fakeAutoUpdater.setFeedURLCalls.length, 0);
    assert.equal(fakeAutoUpdater.checkCalls, 0);
    ctrl.dispose();
  });

  // 6. SemVer 2.0.0 comparison & metadata validation (prerelease, +build, SHA-512, downgrade)
  await test("SemVer & metadata validation: prerelease/build precedence, missing SHA-512, invalid version, downgrade", async () => {
    assert.equal(compareSemver("1.0.0+build.1", "1.0.0+build.99"), 0);
    assert.equal(compareSemver("1.0.0-alpha.1", "1.0.0"), -1);
    assert.equal(compareSemver("1.0.0-alpha.2", "1.0.0-alpha.10"), -1);
    assert.equal(compareSemver("1.0.0-alpha.1", "1.0.0-beta.1"), -1);
    assert.equal(compareSemver("1.0.0-1", "1.0.0-alpha"), -1);
    assert.equal(compareSemver("1.0.1", "1.0.0"), 1);

    const validSha = crypto.createHash("sha512").update("payload").digest("base64");
    assert.equal(validateUpdateMetadata(null, "1.0.0").valid, false);
    assert.equal(validateUpdateMetadata({ version: "not-semver", files: [{ url: "a.exe", sha512: validSha }] }, "1.0.0").valid, false);
    assert.equal(validateUpdateMetadata({ version: "1.0.1", files: [{ url: "a.exe" }] }, "1.0.0").valid, false);
    assert.equal(validateUpdateMetadata({ version: "0.9.9", files: [{ url: "a.exe", sha512: validSha }] }, "1.0.0").valid, false);
    assert.equal(validateUpdateMetadata({ version: "1.0.0-beta.1", files: [{ url: "a.exe", sha512: validSha }] }, "1.0.0", false).valid, false);
    assert.equal(validateUpdateMetadata({ version: "1.0.1-rc.1", files: [{ url: "a.exe", sha512: validSha }] }, "1.0.0", false).valid, false);
    assert.equal(validateUpdateMetadata({ version: "1.0.1", files: [{ url: "a.exe", sha512: validSha }] }, "1.0.0", false).valid, true);
  });

  // Real local HTTP test feed for full check -> download -> integrity -> defer -> install lifecycle
  const artifactBytes = Buffer.from("SKYDIVE-AI-UPDATE-PAYLOAD-V1.0.1-VERIFIED");
  const artifactSha512 = crypto.createHash("sha512").update(artifactBytes).digest("base64");
  let scenario = "no-update";

  const feed = await startLocalFeedServer((req, res) => {
    if (req.url === "/latest.yml") {
      if (scenario === "no-update") {
        res.writeHead(200, { "Content-Type": "text/yaml" });
        res.end(`version: 1.0.0\nfiles:\n  - url: Skydive-1.0.0.exe\n    sha512: ${artifactSha512}\n`);
        return;
      }
      if (scenario === "invalid-metadata") {
        res.writeHead(200, { "Content-Type": "text/yaml" });
        res.end(`version: 1.0.1\nfiles:\n  - url: Skydive-1.0.1.exe\n`);
        return;
      }
      if (scenario === "downgrade") {
        res.writeHead(200, { "Content-Type": "text/yaml" });
        res.end(`version: 0.9.5\nfiles:\n  - url: Skydive-0.9.5.exe\n    sha512: ${artifactSha512}\n`);
        return;
      }
      res.writeHead(200, { "Content-Type": "text/yaml" });
      res.end(`version: 1.0.1\nfiles:\n  - url: Skydive-1.0.1.exe\n    sha512: ${artifactSha512}\n`);
      return;
    }
    if (req.url === "/Skydive-1.0.1.exe") {
      if (scenario === "download-fail") {
        res.writeHead(500);
        res.end("Internal Server Error");
        return;
      }
      if (scenario === "corrupted-download") {
        res.writeHead(200, { "Content-Type": "application/octet-stream" });
        res.end(Buffer.from("CORRUPTED-BYTES"));
        return;
      }
      res.writeHead(200, { "Content-Type": "application/octet-stream" });
      res.end(artifactBytes);
      return;
    }
    res.writeHead(404);
    res.end("Not Found");
  });

  try {
    fakeAutoUpdater.resetMetrics();
    let busyFlag = false;

    const controller = new UpdateController({
      currentVersion: "1.0.0",
      isPackaged: true,
      feedUrl: feed.url,
      allowLocalTestFeed: true,
      isAgentBusy: async () => busyFlag,
      beforeInstall: async () => {
        fakeAutoUpdater.callOrder.push("beforeInstall");
      },
    });
    controller.init();

    // 7. No update available
    await test("Lifecycle: No update available", async () => {
      scenario = "no-update";
      const st = await controller.checkForUpdates();
      assert.equal(st.phase, "not-available");
      assert.equal(st.availableVersion, null);
    });

    // 8. Metadata missing SHA-512 rejected
    await test("Lifecycle: Metadata missing SHA-512 rejected safely", async () => {
      scenario = "invalid-metadata";
      const st = await controller.checkForUpdates();
      assert.equal(st.phase, "error");
      assert.match(st.message, /SHA-512/i);
    });

    // 9. Downgrade rejected
    await test("Lifecycle: Downgrade release rejected safely", async () => {
      scenario = "downgrade";
      const st = await controller.checkForUpdates();
      assert.equal(st.phase, "error");
      assert.match(st.message, /downgrade/i);
    });

    // 10. Download failure handled safely
    await test("Lifecycle: Download HTTP 500 failure handled safely", async () => {
      scenario = "download-fail";
      const avail = await controller.checkForUpdates();
      assert.equal(avail.phase, "available");
      const dl = await controller.downloadUpdate();
      assert.equal(dl.phase, "error");
      assert.match(dl.message, /500/);
    });

    // 11. Corrupted download rejected by SHA-512
    await test("Lifecycle: Corrupted download rejected by SHA-512 integrity check", async () => {
      scenario = "corrupted-download";
      const avail = await controller.checkForUpdates();
      assert.equal(avail.phase, "available");
      const dl = await controller.downloadUpdate();
      assert.equal(dl.phase, "error");
      assert.match(dl.message, /SHA-512|checksum/i);
    });

    // 12. Single-flight concurrency for check, download, and install
    await test("Concurrency: repeated check/download/install calls remain single-flight", async () => {
      const beforeChecks = fakeAutoUpdater.checkCalls;
      fakeAutoUpdater.customCheckHandler = async () => {
        await new Promise((r) => setTimeout(r, 80));
        const info = { version: "1.0.1", files: [{ url: "Skydive-1.0.1.exe", sha512: artifactSha512 }] };
        fakeAutoUpdater._lastInfo = info;
        fakeAutoUpdater.emit("update-available", info);
        return { updateInfo: info };
      };
      await Promise.all([controller.checkForUpdates(), controller.checkForUpdates(), controller.checkForUpdates()]);
      assert.equal(fakeAutoUpdater.checkCalls - beforeChecks, 1);
      fakeAutoUpdater.customCheckHandler = null;

      const beforeDownloads = fakeAutoUpdater.downloadCalls;
      fakeAutoUpdater.customDownloadHandler = async () => {
        await new Promise((r) => setTimeout(r, 80));
        fakeAutoUpdater.emit("update-downloaded", { version: "1.0.1", files: [{ url: "Skydive-1.0.1.exe", sha512: artifactSha512 }] });
        return ["local-artifact"];
      };
      await Promise.all([controller.downloadUpdate(), controller.downloadUpdate(), controller.downloadUpdate()]);
      assert.equal(fakeAutoUpdater.downloadCalls - beforeDownloads, 1);
      fakeAutoUpdater.customDownloadHandler = null;
    });

    // 13. Active agent task defers installation
    await test("Safety: active agent task defers installation without stopping backend or restarting", async () => {
      busyFlag = true;
      const res = await controller.installUpdate();
      assert.equal(res.ok, false);
      assert.equal(res.deferred, true);
      assert.equal(res.status.phase, "deferred");
      assert.deepEqual(fakeAutoUpdater.callOrder, []);
    });

    // 14. Backend shutdown strictly precedes quitAndInstall, and repeated install calls remain single-flight
    await test("Safety: backend shutdown completes strictly before quitAndInstall (single-flight)", async () => {
      busyFlag = false;
      const [r1, r2] = await Promise.all([controller.installUpdate(), controller.installUpdate()]);
      assert.equal(r1.ok, true);
      assert.equal(r2.ok, false);
      await new Promise((r) => setTimeout(r, 350));
      assert.deepEqual(fakeAutoUpdater.callOrder, ["beforeInstall", "quitAndInstall"]);
      assert.equal(fakeAutoUpdater.quitAndInstallCalls, 1);
    });

    // 15. Periodic check count never called setFeedURL more than once for Generic
    await test("Provider invariance: Generic setFeedURL was called exactly once across full lifecycle", async () => {
      assert.equal(fakeAutoUpdater.setFeedURLCalls.length, 1);
    });

    controller.dispose();
  } finally {
    feed.server.close();
  }

  // 16. BackendManager missing executable fails cleanly
  await test("Packaging: BackendManager reports clear error when bundled executable is missing", async () => {
    const tmpUserData = fs.mkdtempSync(path.join(os.tmpdir(), "skydive-bm-missing-"));
    const mgr = new BackendManager({
      isPackaged: true,
      resourcesPath: path.join(tmpUserData, "missing-resources"),
      userDataPath: tmpUserData,
      port: 18769,
    });
    const st = await mgr.start();
    assert.equal(st.phase, "error");
    assert.match(st.message, /not found/i);
    fs.rmSync(tmpUserData, { recursive: true, force: true });
  });

  // 17. BackendManager spawns real skydive-backend.exe and shuts down cleanly
  if (fs.existsSync(backendExePath)) {
    await test("Packaging: BackendManager spawns real skydive-backend.exe, verifies /health, and shuts down cleanly", async () => {
      const tmpUserData = fs.mkdtempSync(path.join(os.tmpdir(), "skydive-bm-live-"));
      const mgr = new BackendManager({
        isPackaged: true,
        resourcesPath: path.dirname(path.dirname(backendExePath)),
        backendExeOverride: backendExePath,
        userDataPath: tmpUserData,
        port: 18767,
        startupTimeoutMs: 20000,
      });
      const st = await mgr.start();
      assert.equal(st.phase, "ready", `Expected ready, got ${st.phase}: ${st.message}`);
      assert.ok(st.pid && st.pid > 0);
      assert.equal((await mgr.checkHealth())?.ok, true);
      assert.equal(await mgr.isAgentBusy(), false);
      assert.equal(fs.existsSync(path.join(tmpUserData, "data", "skydive.db")), true);
      await mgr.stop();
      assert.equal(await mgr.checkHealth(), null);
      fs.rmSync(tmpUserData, { recursive: true, force: true });
    });
  }

  console.log(`\nALL ${passed} UPDATER & LIFECYCLE TESTS PASSED.`);
}

runTests().catch((err) => {
  console.error("TEST FAILURE:", err);
  process.exit(1);
});
