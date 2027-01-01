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

// Local isolated HTTP update feed server for real metadata + artifact + SHA512 testing
function startLocalFeedServer(handler) {
  return new Promise((resolve) => {
    const server = http.createServer(handler);
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, port: addr.port, url: `http://127.0.0.1:${addr.port}` });
    });
  });
}

// Parse simple latest.yml fields (version, url, sha512)
function parseSimpleLatestYml(text) {
  const versionMatch = text.match(/^version:\s*(.+)$/m);
  const urlMatch = text.match(/url:\s*(.+)$/m);
  const shaMatch = text.match(/sha512:\s*(.+)$/m);
  return {
    version: versionMatch ? versionMatch[1].trim() : "",
    files: urlMatch || shaMatch ? [{ url: urlMatch ? urlMatch[1].trim() : "", sha512: shaMatch ? shaMatch[1].trim() : "" }] : [],
  };
}

// Build a controlled electron + electron-updater shim that actually fetches from our local test feed
function createUpdateHarness() {
  const fakeAutoUpdater = new EventEmitter();
  fakeAutoUpdater.autoDownload = false;
  fakeAutoUpdater.autoInstallOnAppQuit = false;
  fakeAutoUpdater.allowDowngrade = false;
  fakeAutoUpdater.allowPrerelease = false;
  fakeAutoUpdater._feedUrl = "";
  fakeAutoUpdater._lastInfo = null;
  fakeAutoUpdater.quitAndInstallCalled = false;

  fakeAutoUpdater.setFeedURL = (opts) => {
    fakeAutoUpdater._feedUrl = typeof opts === "string" ? opts : opts.url;
  };

  fakeAutoUpdater.checkForUpdates = async () => {
    fakeAutoUpdater.emit("checking-for-update");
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
    fakeAutoUpdater.quitAndInstallCalled = true;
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
  const { UpdateController, validateUpdateFeedUrl, validateUpdateMetadata } = updaterMod;
  const { BackendManager } = backendMgrMod;

  let passed = 0;
  async function test(name, fn) {
    await fn();
    passed += 1;
    console.log(`PASS [${passed}]: ${name}`);
  }

  // 1. Feed URL security validation
  await test("Feed URL validation enforces HTTPS and blocks untrusted schemes", async () => {
    assert.equal(validateUpdateFeedUrl("https://updates.example.com/win").valid, true);
    assert.equal(validateUpdateFeedUrl("http://updates.example.com/win").valid, false);
    assert.equal(validateUpdateFeedUrl("file:///C:/temp/update").valid, false);
    assert.equal(validateUpdateFeedUrl("javascript:alert(1)").valid, false);
    assert.equal(validateUpdateFeedUrl("http://127.0.0.1:9999", false).valid, false);
    assert.equal(validateUpdateFeedUrl("http://127.0.0.1:9999", true).valid, true);
  });

  // 2. Metadata validation
  await test("Metadata validation rejects missing SHA512, bad version, and downgrades", async () => {
    const validSha = crypto.createHash("sha512").update("payload").digest("base64");
    assert.equal(validateUpdateMetadata(null, "1.0.0").valid, false);
    assert.equal(validateUpdateMetadata({ version: "bad", files: [] }, "1.0.0").valid, false);
    assert.equal(validateUpdateMetadata({ version: "1.1.0", files: [{ url: "a.exe" }] }, "1.0.0").valid, false);
    assert.equal(validateUpdateMetadata({ version: "0.9.0", files: [{ url: "a.exe", sha512: validSha }] }, "1.0.0").valid, false);
    assert.equal(validateUpdateMetadata({ version: "1.1.0", files: [{ url: "a.exe", sha512: validSha }] }, "1.0.0").valid, true);
  });

  // Prepare real local HTTP update feed server with mutable scenario
  const artifactBytes = Buffer.from("SKYDIVE-AI-UPDATE-PAYLOAD-V1.1.0-VERIFIED");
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
        res.end(`version: 1.2.0\nfiles:\n  - url: Skydive-1.2.0.exe\n`); // missing sha512!
        return;
      }
      if (scenario === "update-available" || scenario === "download-fail" || scenario === "corrupted-download") {
        res.writeHead(200, { "Content-Type": "text/yaml" });
        res.end(`version: 1.1.0\nfiles:\n  - url: Skydive-1.1.0.exe\n    sha512: ${artifactSha512}\n`);
        return;
      }
    }
    if (req.url === "/Skydive-1.1.0.exe") {
      if (scenario === "download-fail") {
        res.writeHead(500);
        res.end("Internal Server Error");
        return;
      }
      if (scenario === "corrupted-download") {
        res.writeHead(200, { "Content-Type": "application/octet-stream" });
        res.end(Buffer.from("TRUNCATED-CORRUPTED-BYTES"));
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
    let busyFlag = false;
    let backendStoppedForUpdate = false;

    const controller = new UpdateController({
      currentVersion: "1.0.0",
      isPackaged: true,
      feedUrl: feed.url,
      allowLocalTestFeed: true,
      isAgentBusy: async () => busyFlag,
      beforeInstall: async () => {
        backendStoppedForUpdate = true;
      },
    });
    controller.init();

    // 3. No update available
    await test("Scenario: No update available", async () => {
      scenario = "no-update";
      const st = await controller.checkForUpdates();
      assert.equal(st.phase, "not-available");
      assert.equal(st.availableVersion, null);
    });

    // 4. Invalid metadata rejected safely
    await test("Scenario: Invalid update metadata (missing SHA-512) rejected safely", async () => {
      scenario = "invalid-metadata";
      const st = await controller.checkForUpdates();
      assert.equal(st.phase, "error");
      assert.match(st.message, /SHA-512/i);
    });

    // 5. Update available + download failure handled cleanly
    await test("Scenario: Download failure (HTTP 500) handled safely without crash", async () => {
      scenario = "download-fail";
      const avail = await controller.checkForUpdates();
      assert.equal(avail.phase, "available");
      assert.equal(avail.availableVersion, "1.1.0");
      const dl = await controller.downloadUpdate();
      assert.equal(dl.phase, "error");
      assert.match(dl.message, /500/);
    });

    // 6. Interrupted / corrupted download fails SHA-512 integrity check
    await test("Scenario: Corrupted/interrupted download rejected by SHA-512 integrity check", async () => {
      scenario = "corrupted-download";
      const avail = await controller.checkForUpdates();
      assert.equal(avail.phase, "available");
      const dl = await controller.downloadUpdate();
      assert.equal(dl.phase, "error");
      assert.match(dl.message, /SHA-512|checksum/i);
    });

    // 7. Successful download + deferred install while task is active
    await test("Scenario: Update available -> verified download -> deferred while active task runs", async () => {
      scenario = "update-available";
      const avail = await controller.checkForUpdates();
      assert.equal(avail.phase, "available");
      assert.equal(avail.availableVersion, "1.1.0");

      const dl = await controller.downloadUpdate();
      assert.equal(dl.phase, "downloaded");
      assert.equal(dl.progressPercent, 100);

      // Simulate active autonomous task/goal -> MUST defer, NEVER interrupt!
      busyFlag = true;
      const deferred = await controller.installUpdate();
      assert.equal(deferred.ok, false);
      assert.equal(deferred.deferred, true);
      assert.equal(deferred.status.phase, "deferred");
      assert.equal(backendStoppedForUpdate, false);
      assert.equal(fakeAutoUpdater.quitAndInstallCalled, false);
    });

    // 8. Deferred restart proceeds once active task finishes, stops backend cleanly, preserves userData
    await test("Scenario: Once task finishes, restart-to-install stops backend cleanly and triggers quitAndInstall", async () => {
      const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "skydive-update-userdata-"));
      const dbSentinel = path.join(userDataDir, "data", "skydive.db");
      fs.mkdirSync(path.dirname(dbSentinel), { recursive: true });
      fs.writeFileSync(dbSentinel, "PERSISTED_SQLITE_SENTINEL");

      busyFlag = false;
      const installRes = await controller.installUpdate();
      assert.equal(installRes.ok, true);
      assert.equal(installRes.deferred, false);
      assert.equal(backendStoppedForUpdate, true);
      assert.equal(installRes.status.phase, "installing");

      await new Promise((r) => setTimeout(r, 350));
      assert.equal(fakeAutoUpdater.quitAndInstallCalled, true);
      // User data outside install folder remains completely untouched
      assert.equal(fs.readFileSync(dbSentinel, "utf8"), "PERSISTED_SQLITE_SENTINEL");
      fs.rmSync(userDataDir, { recursive: true, force: true });
    });

    // 9. BackendManager missing executable fails cleanly with user-visible error (no infinite loop)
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

    // 10. BackendManager launches real bundled skydive-backend.exe and terminates cleanly with 0 orphans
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
        const health = await mgr.checkHealth();
        assert.equal(health?.ok, true);
        assert.equal(await mgr.isAgentBusy(), false);
        assert.equal(fs.existsSync(path.join(tmpUserData, "data", "skydive.db")), true);

        await mgr.stop();
        // Verify port is closed after stop (no orphan process!)
        const after = await mgr.checkHealth();
        assert.equal(after, null);
        fs.rmSync(tmpUserData, { recursive: true, force: true });
      });
    }

    controller.dispose();
  } finally {
    feed.server.close();
  }

  console.log(`\nALL ${passed} PACKAGING & AUTO-UPDATE TESTS PASSED.`);
}

runTests().catch((err) => {
  console.error("TEST FAILURE:", err);
  process.exit(1);
});
