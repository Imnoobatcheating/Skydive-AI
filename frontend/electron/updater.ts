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

export type UpdateProviderKind = "github" | "generic" | "disabled" | "invalid";

export interface UpdateStatus {
  phase: UpdatePhase;
  provider: UpdateProviderKind;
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

export interface ResolvedUpdateProvider {
  provider: UpdateProviderKind;
  feedUrl: string;
  isLocalTestFeed: boolean;
  reason: string;
  canCheck: boolean;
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
    return {
      valid: true,
      normalizedUrl: parsed.toString().replace(/\/$/, ""),
      reason: "Valid HTTPS custom update feed.",
      isLocalTestFeed: false,
    };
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

/**
 * Single authoritative provider-selection path:
 * 1. Explicit custom feedUrl / SKYDIVE_UPDATE_URL -> Generic (if valid) or Invalid (never falls back to GitHub).
 * 2. No custom URL + packaged production build -> GitHub Releases from app-update.yml.
 * 3. No custom URL + development build -> Disabled (never runs production update checks).
 */
export function resolveUpdateProviderConfig(params: {
  isPackaged: boolean;
  feedUrl?: string;
  allowLocalTestFeed?: boolean;
}): ResolvedUpdateProvider {
  const rawFeed = (params.feedUrl ?? "").trim();
  if (rawFeed) {
    const validation = validateUpdateFeedUrl(rawFeed, Boolean(params.allowLocalTestFeed));
    if (validation.valid) {
      return {
        provider: "generic",
        feedUrl: validation.normalizedUrl,
        isLocalTestFeed: validation.isLocalTestFeed,
        reason: validation.reason,
        canCheck: true,
      };
    }
    return {
      provider: "invalid",
      feedUrl: "",
      isLocalTestFeed: false,
      reason: validation.reason,
      canCheck: false,
    };
  }

  if (params.isPackaged) {
    return {
      provider: "github",
      feedUrl: "",
      isLocalTestFeed: false,
      reason: "Using GitHub Releases (Imnoobatcheating/Skydive-AI) from packaged update config.",
      canCheck: true,
    };
  }

  return {
    provider: "disabled",
    feedUrl: "",
    isLocalTestFeed: false,
    reason: "Development build — production update checks are disabled unless a valid local test feed is configured.",
    canCheck: false,
  };
}

const SEMVER_RE = /^v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+([0-9A-Za-z.-]+))?$/;

function parseSemver(raw: string): { major: number; minor: number; patch: number; prerelease: string[] } | null {
  const m = SEMVER_RE.exec((raw || "").trim());
  if (!m) return null;
  const prerelease = m[4] ? m[4].split(".") : [];
  if (prerelease.some((id) => id.length === 0)) return null;
  return {
    major: Number.parseInt(m[1], 10),
    minor: Number.parseInt(m[2], 10),
    patch: Number.parseInt(m[3], 10),
    prerelease,
  };
}

/** SemVer 2.0.0 precedence comparison (ignores +build metadata; prerelease < release). */
export function compareSemver(a: string, b: string): number {
  const pa = parseSemver(a);
  const pb = parseSemver(b);
  if (!pa || !pb) {
    throw new Error(`Invalid semantic version comparison: '${a}' vs '${b}'`);
  }
  for (const k of ["major", "minor", "patch"] as const) {
    if (pa[k] !== pb[k]) return pa[k] > pb[k] ? 1 : -1;
  }
  const preA = pa.prerelease;
  const preB = pb.prerelease;
  if (preA.length === 0 && preB.length === 0) return 0;
  if (preA.length === 0) return 1;
  if (preB.length === 0) return -1;

  const len = Math.max(preA.length, preB.length);
  for (let i = 0; i < len; i++) {
    if (i >= preA.length) return -1;
    if (i >= preB.length) return 1;
    const idA = preA[i];
    const idB = preB[i];
    if (idA === idB) continue;
    const numA = /^\d+$/.test(idA);
    const numB = /^\d+$/.test(idB);
    if (numA && numB) {
      return Number.parseInt(idA, 10) > Number.parseInt(idB, 10) ? 1 : -1;
    }
    if (numA !== numB) {
      return numA ? -1 : 1; // Numeric identifiers always have lower precedence than non-numeric
    }
    return idA > idB ? 1 : -1;
  }
  return 0;
}

export function validateUpdateMetadata(
  meta: Partial<UpdateInfo> | null | undefined,
  currentVersion: string,
  allowPrerelease = false
): {
  valid: boolean;
  version: string;
  reason: string;
} {
  if (!meta || typeof meta !== "object") {
    return { valid: false, version: "", reason: "Update metadata is empty or malformed." };
  }
  const version = typeof meta.version === "string" ? meta.version.trim() : "";
  const parsedNew = parseSemver(version);
  if (!parsedNew) {
    return { valid: false, version: "", reason: `Invalid version format in update metadata: '${version}'.` };
  }
  if (!allowPrerelease && parsedNew.prerelease.length > 0) {
    return { valid: false, version, reason: `Rejected prerelease update (${version}) while prereleases are disabled.` };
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
  const parsedCur = parseSemver(currentVersion);
  if (!parsedCur) {
    return { valid: false, version, reason: `Current application version '${currentVersion}' is not valid semver.` };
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
  private startupTimer: NodeJS.Timeout | null = null;
  private readonly isPackaged: boolean;
  private readonly providerConfig: ResolvedUpdateProvider;
  private readonly isAgentBusy: () => Promise<boolean>;
  private readonly beforeInstall: () => Promise<void>;
  private readonly onStatusChange?: (status: UpdateStatus) => void;
  private initialized = false;

  constructor(options: UpdaterControllerOptions) {
    this.isPackaged = options.isPackaged;
    this.isAgentBusy = options.isAgentBusy;
    this.beforeInstall = options.beforeInstall;
    this.onStatusChange = options.onStatusChange;

    const rawFeed = options.feedUrl !== undefined ? options.feedUrl : process.env.SKYDIVE_UPDATE_URL ?? "";
    const allowLocal =
      options.allowLocalTestFeed !== undefined
        ? options.allowLocalTestFeed
        : process.env.SKYDIVE_ALLOW_LOCAL_TEST_UPDATE_FEED === "1";

    this.providerConfig = resolveUpdateProviderConfig({
      isPackaged: options.isPackaged,
      feedUrl: rawFeed,
      allowLocalTestFeed: allowLocal,
    });

    this.status = {
      phase: this.providerConfig.provider === "invalid" ? "error" : "idle",
      provider: this.providerConfig.provider,
      currentVersion: options.currentVersion,
      availableVersion: null,
      progressPercent: 0,
      bytesPerSecond: 0,
      message: this.providerConfig.reason,
      lastCheckedAt: null,
      lastResult:
        this.providerConfig.provider === "invalid"
          ? `Configuration error: ${this.providerConfig.reason}`
          : "Not checked yet",
      deferredReason: null,
      feedUrl: this.providerConfig.feedUrl,
      feedConfigured: this.providerConfig.canCheck,
      codeSigned: false,
    };
  }

  getProviderConfig(): ResolvedUpdateProvider {
    return { ...this.providerConfig };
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

    // Configure Generic feed exactly once ONLY when explicitly selected and valid.
    // Packaged GitHub builds rely on electron-builder's generated app-update.yml without calling setFeedURL.
    if (this.providerConfig.provider === "generic") {
      autoUpdater.setFeedURL({ provider: "generic", url: this.providerConfig.feedUrl });
    }

    autoUpdater.on("checking-for-update", () => {
      this.emit({
        phase: "checking",
        message: "Checking for updates...",
        deferredReason: null,
      });
    });

    autoUpdater.on("update-available", (info: UpdateInfo) => {
      const check = validateUpdateMetadata(info, this.status.currentVersion, autoUpdater.allowPrerelease);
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

    // Startup check (12s delay so UI and backend settle) + periodic 6-hour check
    if (this.isPackaged && this.providerConfig.canCheck) {
      this.startupTimer = setTimeout(() => {
        void this.checkForUpdates();
      }, 12000);
      this.periodicTimer = setInterval(() => {
        void this.checkForUpdates();
      }, 6 * 60 * 60 * 1000);
    }
  }

  dispose() {
    if (this.startupTimer) {
      clearTimeout(this.startupTimer);
      this.startupTimer = null;
    }
    if (this.periodicTimer) {
      clearInterval(this.periodicTimer);
      this.periodicTimer = null;
    }
  }

  async checkForUpdates(): Promise<UpdateStatus> {
    if (this.checkInFlight || this.downloadInFlight || this.installInFlight) {
      return this.getStatus();
    }

    if (this.providerConfig.provider === "invalid") {
      this.emit({
        phase: "error",
        lastCheckedAt: Date.now(),
        lastResult: `Configuration error: ${this.providerConfig.reason}`,
        message: this.providerConfig.reason,
      });
      return this.getStatus();
    }

    if (!this.providerConfig.canCheck) {
      this.emit({
        phase: "idle",
        lastCheckedAt: Date.now(),
        lastResult: this.providerConfig.reason,
        message: this.providerConfig.reason,
      });
      return this.getStatus();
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

    this.installInFlight = true;

    // Never interrupt an active autonomous task or goal.
    let busy = false;
    try {
      busy = await this.isAgentBusy();
    } catch {
      busy = false;
    }
    if (busy) {
      this.installInFlight = false;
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

    this.emit({
      phase: "installing",
      deferredReason: null,
      message: "Stopping backend cleanly and restarting to apply update...",
    });

    try {
      await this.beforeInstall();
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
