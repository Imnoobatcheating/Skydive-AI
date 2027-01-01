import { app } from "electron";
import { autoUpdater, type ProgressInfo, type UpdateInfo } from "electron-updater";

export type UpdatePhase =
  | "idle"
  | "checking"
  | "available"
  | "not-available"
  | "downloading"
  | "downloaded"
  | "deferred"
  | "installing"
  | "error";

export interface UpdateStatus {
  phase: UpdatePhase;
  currentVersion: string;
  availableVersion: string | null;
  progressPercent: number;
  bytesPerSecond: number;
  message: string;
  lastCheckedAt: number | null;
  lastResult: string;
  deferredReason: string | null;
  feedUrl: string;
  feedConfigured: boolean;
  codeSigned: boolean;
}

export interface UpdateFeedValidation {
  valid: boolean;
  normalizedUrl: string;
  reason: string;
  isLocalTestFeed: boolean;
}

export function validateUpdateFeedUrl(rawUrl: string, allowLocalTestFeed = false): UpdateFeedValidation {
  const trimmed = (rawUrl || "").trim();
  if (!trimmed) {
    return { valid: false, normalizedUrl: "", reason: "Update feed URL is not configured.", isLocalTestFeed: false };
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return { valid: false, normalizedUrl: "", reason: `Invalid update feed URL: ${trimmed}`, isLocalTestFeed: false };
  }

  const host = parsed.hostname.toLowerCase();
  const isLoopback = host === "127.0.0.1" || host === "localhost";

  if (parsed.protocol === "https:") {
    return { valid: true, normalizedUrl: parsed.toString().replace(/\/$/, ""), reason: "Valid HTTPS update feed.", isLocalTestFeed: false };
  }

  if (parsed.protocol === "http:" && isLoopback && allowLocalTestFeed) {
    return {
      valid: true,
      normalizedUrl: parsed.toString().replace(/\/$/, ""),
      reason: "Local loopback test update feed explicitly enabled.",
      isLocalTestFeed: true,
    };
  }

  return {
    valid: false,
    normalizedUrl: "",
    reason: `Update feed must use HTTPS (rejected scheme '${parsed.protocol}' for host '${host}').`,
    isLocalTestFeed: false,
  };
}

export function compareSemver(a: string, b: string): number {
  const clean = (v: string) =>
    v
      .trim()
      .replace(/^v/i, "")
      .split("-")[0]
      .split(".")
      .map((n) => Number.parseInt(n, 10) || 0);
  const pa = clean(a);
  const pb = clean(b);
  for (let i = 0; i < 3; i++) {
    const diff = (pa[i] ?? 0) - (pb[i] ?? 0);
    if (diff !== 0) return diff > 0 ? 1 : -1;
  }
  return 0;
}

export function validateUpdateMetadata(meta: Partial<UpdateInfo> | null | undefined, currentVersion: string): {
  valid: boolean;
  version: string;
  reason: string;
} {
  if (!meta || typeof meta !== "object") {
    return { valid: false, version: "", reason: "Update metadata is empty or malformed." };
  }
  const version = typeof meta.version === "string" ? meta.version.trim() : "";
  if (!/^\d+\.\d+\.\d+([-.+][0-9A-Za-z.-]+)?$/.test(version)) {
    return { valid: false, version: "", reason: `Invalid version format in update metadata: '${version}'.` };
  }
  const files = Array.isArray(meta.files) ? meta.files : [];
  if (files.length === 0) {
    return { valid: false, version, reason: "Update metadata is missing release file entries." };
  }
  for (const f of files) {
    if (!f || typeof f.url !== "string" || !f.url.trim()) {
      return { valid: false, version, reason: "Update metadata contains an entry without a valid file URL." };
    }
    if (!f.sha512 || typeof f.sha512 !== "string" || f.sha512.trim().length < 32) {
      return { valid: false, version, reason: `Update file '${f.url}' is missing a valid SHA-512 integrity hash.` };
    }
  }
  if (compareSemver(version, currentVersion) < 0) {
    return { valid: false, version, reason: `Rejected downgrade metadata (${version} < ${currentVersion}).` };
  }
  return { valid: true, version, reason: "Valid update metadata." };
}

export interface UpdaterControllerOptions {
  currentVersion: string;
  isPackaged: boolean;
  feedUrl?: string;
  allowLocalTestFeed?: boolean;
  isAgentBusy: () => Promise<boolean>;
  beforeInstall: () => Promise<void>;
  onStatusChange?: (status: UpdateStatus) => void;
}

export class UpdateController {
  private status: UpdateStatus;
  private checkInFlight = false;
  private downloadInFlight = false;
  private installInFlight = false;
  private periodicTimer: NodeJS.Timeout | null = null;
  private readonly isPackaged: boolean;
  private readonly isAgentBusy: () => Promise<boolean>;
  private readonly beforeInstall: () => Promise<void>;
  private readonly onStatusChange?: (status: UpdateStatus) => void;
  private initialized = false;

  constructor(options: UpdaterControllerOptions) {
    this.isPackaged = options.isPackaged;
    this.isAgentBusy = options.isAgentBusy;
    this.beforeInstall = options.beforeInstall;
    this.onStatusChange = options.onStatusChange;

    const rawFeed = options.feedUrl ?? process.env.SKYDIVE_UPDATE_URL ?? "";
    const allowLocal = Boolean(
      options.allowLocalTestFeed ?? process.env.SKYDIVE_ALLOW_LOCAL_TEST_UPDATE_FEED === "1"
    );
    const validation = rawFeed ? validateUpdateFeedUrl(rawFeed, allowLocal) : null;

    this.status = {
      phase: "idle",
      currentVersion: options.currentVersion,
      availableVersion: null,
      progressPercent: 0,
      bytesPerSecond: 0,
      message: validation
        ? validation.valid
          ? "Update feed configured."
          : validation.reason
        : "Automatic updates use the configured release channel when packaged.",
      lastCheckedAt: null,
      lastResult: "Not checked yet",
      deferredReason: null,
      feedUrl: validation?.valid ? validation.normalizedUrl : "",
      feedConfigured: Boolean(validation?.valid || options.isPackaged),
      codeSigned: false,
    };

    if (validation?.valid) {
      autoUpdater.setFeedURL({ provider: "generic", url: validation.normalizedUrl });
    }
  }

  getStatus(): UpdateStatus {
    return { ...this.status };
  }

  private emit(patch: Partial<UpdateStatus>) {
    this.status = { ...this.status, ...patch };
    this.onStatusChange?.(this.getStatus());
  }

  init() {
    if (this.initialized) return;
    this.initialized = true;

    autoUpdater.autoDownload = false;
    autoUpdater.autoInstallOnAppQuit = false;
    autoUpdater.allowDowngrade = false;
    autoUpdater.allowPrerelease = false;

    autoUpdater.on("checking-for-update", () => {
      this.emit({
        phase: "checking",
        message: "Checking for updates...",
        deferredReason: null,
      });
    });

    autoUpdater.on("update-available", (info: UpdateInfo) => {
      const check = validateUpdateMetadata(info, this.status.currentVersion);
      if (!check.valid) {
        this.checkInFlight = false;
        this.emit({
          phase: "error",
          availableVersion: null,
          lastCheckedAt: Date.now(),
          lastResult: `Rejected invalid update metadata: ${check.reason}`,
          message: check.reason,
        });
        return;
      }
      this.checkInFlight = false;
      this.emit({
        phase: "available",
        availableVersion: check.version,
        progressPercent: 0,
        lastCheckedAt: Date.now(),
        lastResult: `Update v${check.version} is available.`,
        message: `Version ${check.version} is available. Click Download Update when ready.`,
      });
    });

    autoUpdater.on("update-not-available", (info: UpdateInfo) => {
      this.checkInFlight = false;
      this.emit({
        phase: "not-available",
        availableVersion: null,
        progressPercent: 0,
        lastCheckedAt: Date.now(),
        lastResult: `Up to date (v${info?.version || this.status.currentVersion}).`,
        message: `Skydive AI v${this.status.currentVersion} is up to date.`,
      });
    });

    autoUpdater.on("download-progress", (progress: ProgressInfo) => {
      this.emit({
        phase: "downloading",
        progressPercent: Math.max(0, Math.min(100, Math.round(progress.percent))),
        bytesPerSecond: Math.round(progress.bytesPerSecond || 0),
        message: `Downloading update... ${Math.round(progress.percent)}%`,
      });
    });

    autoUpdater.on("update-downloaded", (info: UpdateInfo) => {
      this.downloadInFlight = false;
      this.emit({
        phase: "downloaded",
        availableVersion: info.version,
        progressPercent: 100,
        bytesPerSecond: 0,
        lastResult: `Update v${info.version} downloaded and integrity-verified.`,
        message: `Update v${info.version} is ready. Restart Skydive AI to install.`,
      });
    });

    autoUpdater.on("error", (err: Error) => {
      this.checkInFlight = false;
      this.downloadInFlight = false;
      this.installInFlight = false;
      const reason = err?.message || "Unknown update error";
      this.emit({
        phase: "error",
        bytesPerSecond: 0,
        lastCheckedAt: Date.now(),
        lastResult: `Update error: ${reason}`,
        message: `Update failed safely: ${reason}`,
      });
    });

    // Startup check (delayed 12s so UI and backend settle first) and periodic 6-hour check
    if (this.isPackaged) {
      setTimeout(() => {
        void this.checkForUpdates();
      }, 12000);
      this.periodicTimer = setInterval(() => {
        void this.checkForUpdates();
      }, 6 * 60 * 60 * 1000);
    }
  }

  dispose() {
    if (this.periodicTimer) {
      clearInterval(this.periodicTimer);
      this.periodicTimer = null;
    }
  }

  async checkForUpdates(): Promise<UpdateStatus> {
    if (this.checkInFlight || this.downloadInFlight || this.installInFlight) {
      return this.getStatus();
    }

    if (!this.isPackaged && !this.status.feedUrl) {
      this.emit({
        phase: "idle",
        lastCheckedAt: Date.now(),
        lastResult: "Development build — automatic updates apply to packaged Windows builds.",
        message: "Automatic updates are active in installed Windows builds (or when SKYDIVE_UPDATE_URL is configured).",
      });
      return this.getStatus();
    }

    const customUrl = process.env.SKYDIVE_UPDATE_URL;
    if (customUrl) {
      const check = validateUpdateFeedUrl(
        customUrl,
        process.env.SKYDIVE_ALLOW_LOCAL_TEST_UPDATE_FEED === "1"
      );
      if (!check.valid) {
        this.emit({
          phase: "error",
          lastCheckedAt: Date.now(),
          lastResult: check.reason,
          message: check.reason,
        });
        return this.getStatus();
      }
      autoUpdater.setFeedURL({ provider: "generic", url: check.normalizedUrl });
    }

    this.checkInFlight = true;
    this.emit({
      phase: "checking",
      message: "Checking for updates...",
      deferredReason: null,
    });

    try {
      const result = await autoUpdater.checkForUpdates();
      if (!result) {
        this.checkInFlight = false;
        this.emit({
          phase: "not-available",
          lastCheckedAt: Date.now(),
          lastResult: `Up to date (v${this.status.currentVersion}).`,
          message: `Skydive AI v${this.status.currentVersion} is up to date.`,
        });
      }
    } catch (err) {
      this.checkInFlight = false;
      const msg = err instanceof Error ? err.message : String(err);
      this.emit({
        phase: "error",
        lastCheckedAt: Date.now(),
        lastResult: `Update check failed: ${msg}`,
        message: `Could not check for updates: ${msg}`,
      });
    }
    return this.getStatus();
  }

  async downloadUpdate(): Promise<UpdateStatus> {
    if (this.downloadInFlight || this.installInFlight) {
      return this.getStatus();
    }
    if (this.status.phase !== "available") {
      return this.getStatus();
    }

    this.downloadInFlight = true;
    this.emit({
      phase: "downloading",
      progressPercent: 0,
      message: `Downloading update v${this.status.availableVersion}...`,
    });

    try {
      await autoUpdater.downloadUpdate();
    } catch (err) {
      this.downloadInFlight = false;
      const msg = err instanceof Error ? err.message : String(err);
      this.emit({
        phase: "error",
        lastResult: `Download failed: ${msg}`,
        message: `Update download failed: ${msg}`,
      });
    }
    return this.getStatus();
  }

  async installUpdate(): Promise<{ ok: boolean; deferred: boolean; message: string; status: UpdateStatus }> {
    if (this.installInFlight) {
      return {
        ok: false,
        deferred: false,
        message: "Update installation is already in progress.",
        status: this.getStatus(),
      };
    }

    if (this.status.phase !== "downloaded" && this.status.phase !== "deferred") {
      return {
        ok: false,
        deferred: false,
        message: "No downloaded update is ready to install.",
        status: this.getStatus(),
      };
    }

    // Never interrupt an active autonomous task or goal.
    const busy = await this.isAgentBusy();
    if (busy) {
      const reason =
        "Update installation deferred because a task or autonomous goal is actively running. Complete, pause, or stop it before restarting.";
      this.emit({
        phase: "deferred",
        deferredReason: reason,
        lastResult: "Restart deferred (active task running).",
        message: reason,
      });
      return { ok: false, deferred: true, message: reason, status: this.getStatus() };
    }

    this.installInFlight = true;
    this.emit({
      phase: "installing",
      deferredReason: null,
      message: "Stopping backend cleanly and restarting to apply update...",
    });

    try {
      await this.beforeInstall();
      // Give the renderer a moment to flush state before quitAndInstall
      setTimeout(() => {
        autoUpdater.quitAndInstall(false, true);
      }, 250);
      return {
        ok: true,
        deferred: false,
        message: "Restarting Skydive AI to install update...",
        status: this.getStatus(),
      };
    } catch (err) {
      this.installInFlight = false;
      const msg = err instanceof Error ? err.message : String(err);
      this.emit({
        phase: "error",
        lastResult: `Install failed: ${msg}`,
        message: `Could not launch installer: ${msg}`,
      });
      return { ok: false, deferred: false, message: msg, status: this.getStatus() };
    }
  }
}

export function getAppVersion(): string {
  try {
    return app.getVersion();
  } catch {
    return "1.0.0";
  }
}
