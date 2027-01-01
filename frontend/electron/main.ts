import { app, BrowserWindow, globalShortcut, ipcMain, session } from "electron";
import path from "path";
import { BackendManager, type StartupStatus } from "./backendManager";
import { UpdateController, type UpdateStatus } from "./updater";

let mainWindow: BrowserWindow | null = null;
let backendManager: BackendManager | null = null;
let updateController: UpdateController | null = null;
let isQuitting = false;

const DEV_URL = process.env.VITE_DEV_SERVER_URL || "";

// Single-instance lock: prevent duplicate windows and duplicate backend processes
const gotSingleInstanceLock = app.requestSingleInstanceLock();
if (!gotSingleInstanceLock) {
  app.quit();
} else {
  app.on("second-instance", () => {
    if (mainWindow) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.focus();
    }
  });
}

function buildCsp(backendUrl: string): string {
  const backendOrigin = new URL(backendUrl).origin;
  if (DEV_URL) {
    const devOrigin = new URL(DEV_URL).origin;
    const wsOrigin = devOrigin.replace(/^http/, "ws");
    return [
      "default-src 'self'",
      `script-src 'self' ${devOrigin}`,
      `style-src 'self' 'unsafe-inline' ${devOrigin}`,
      "img-src 'self' data:",
      `connect-src 'self' ${backendOrigin} ${devOrigin} ${wsOrigin}`,
      "font-src 'self'",
      "object-src 'none'",
      "base-uri 'self'",
      "frame-ancestors 'none'",
    ].join("; ");
  }
  return [
    "default-src 'self'",
    "script-src 'self'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data:",
    `connect-src 'self' ${backendOrigin}`,
    "font-src 'self'",
    "object-src 'none'",
    "base-uri 'self'",
    "frame-ancestors 'none'",
  ].join("; ");
}

function sendStartupStatus(status: StartupStatus) {
  mainWindow?.webContents.send("startup-status", status);
}

function sendUpdateStatus(status: UpdateStatus) {
  mainWindow?.webContents.send("update-status", status);
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1400,
    height: 860,
    minWidth: 1080,
    minHeight: 680,
    backgroundColor: "#0e1014",
    title: "Skydive AI",
    icon: path.join(__dirname, "../build/icon.ico"),
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  mainWindow.webContents.on("did-fail-load", (_e, code, desc, url) => {
    console.error(`[Renderer] did-fail-load (${code}): ${desc} -> ${url}`);
  });

  mainWindow.webContents.on("render-process-gone", (_e, details) => {
    console.error(`[Renderer] render-process-gone: ${details.reason}`);
  });

  mainWindow.webContents.on("console-message", (_e, level, message, line, sourceId) => {
    console.log(`[Renderer console L${level}] ${message} (${sourceId}:${line})`);
  });

  mainWindow.webContents.on("did-finish-load", () => {
    if (backendManager) {
      sendStartupStatus(backendManager.getStatus());
    }
    if (updateController) {
      sendUpdateStatus(updateController.getStatus());
    }
  });

  if (DEV_URL) {
    mainWindow.loadURL(DEV_URL);
  } else {
    mainWindow.loadFile(path.join(__dirname, "../dist/index.html"));
  }

  mainWindow.on("closed", () => {
    mainWindow = null;
  });
}

if (gotSingleInstanceLock) {
  app.whenReady().then(async () => {
    backendManager = new BackendManager({
      isPackaged: app.isPackaged,
      resourcesPath: process.resourcesPath,
      userDataPath: app.getPath("userData"),
      backendUrlEnv: process.env.SKYDIVE_BACKEND_URL,
      apiTokenEnv: process.env.SKYDIVE_API_TOKEN,
      backendExeOverride: process.env.SKYDIVE_BACKEND_EXE,
      onStatusChange: sendStartupStatus,
    });

    const cfg = backendManager.getConfig();
    const csp = buildCsp(cfg.backendUrl);
    session.defaultSession.webRequest.onHeadersReceived((details, callback) => {
      callback({
        responseHeaders: {
          ...details.responseHeaders,
          "Content-Security-Policy": [csp],
        },
      });
    });

    updateController = new UpdateController({
      currentVersion: app.getVersion(),
      isPackaged: app.isPackaged,
      isAgentBusy: async () => (backendManager ? backendManager.isAgentBusy() : false),
      beforeInstall: async () => {
        isQuitting = true;
        if (backendManager) {
          await backendManager.stop();
        }
      },
      onStatusChange: sendUpdateStatus,
    });
    updateController.init();

    // Register IPC handlers before opening the window so renderer calls resolve cleanly
    ipcMain.handle("get-config", () => ({
      backendUrl: cfg.backendUrl,
      apiToken: cfg.apiToken,
    }));

    ipcMain.handle("get-app-info", () => ({
      version: app.getVersion(),
      isPackaged: app.isPackaged,
      platform: process.platform,
      arch: process.arch,
      dataDir: cfg.dataDir,
      backendManaged: cfg.managed,
      startup: backendManager?.getStatus() ?? null,
      update: updateController?.getStatus() ?? null,
    }));

    ipcMain.handle("get-startup-status", () => backendManager?.getStatus() ?? null);
    ipcMain.handle("get-update-status", () => updateController?.getStatus() ?? null);
    ipcMain.handle("check-for-updates", async () => updateController?.checkForUpdates() ?? null);
    ipcMain.handle("download-update", async () => updateController?.downloadUpdate() ?? null);
    ipcMain.handle("install-update", async () => updateController?.installUpdate() ?? null);

    // Start bundled backend (or verify dev backend) before creating main window
    await backendManager.start();
    createWindow();

    // Global emergency stop hotkey
    globalShortcut.register("CommandOrControl+Shift+Escape", async () => {
      try {
        await fetch(`${cfg.backendUrl}/api/emergency-stop`, {
          method: "POST",
          headers: { "X-Skydive-Token": cfg.apiToken },
        });
      } catch {
        // Backend may be offline
      }
      mainWindow?.webContents.send("emergency-stop-triggered");
    });
  });

  app.on("before-quit", (event) => {
    if (!isQuitting && backendManager) {
      event.preventDefault();
      isQuitting = true;
      updateController?.dispose();
      void backendManager.stop().finally(() => {
        app.quit();
      });
    }
  });

  app.on("will-quit", () => {
    globalShortcut.unregisterAll();
    updateController?.dispose();
  });

  app.on("window-all-closed", () => {
    if (process.platform !== "darwin") {
      app.quit();
    }
  });
}
