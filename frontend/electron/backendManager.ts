import { ChildProcess, execFile, spawn } from "child_process";
import crypto from "crypto";
import fs from "fs";
import path from "path";

export type StartupPhase = "starting" | "ready" | "error" | "crashed" | "stopped";

export interface StartupStatus {
  phase: StartupPhase;
  message: string;
  backendUrl: string;
  managed: boolean;
  pid: number | null;
  dataDir: string;
  recentLogs: string[];
}

export interface BackendManagerOptions {
  isPackaged: boolean;
  resourcesPath: string;
  userDataPath: string;
  backendUrlEnv?: string;
  apiTokenEnv?: string;
  backendExeOverride?: string;
  port?: number;
  startupTimeoutMs?: number;
  onStatusChange?: (status: StartupStatus) => void;
}

export class BackendManager {
  private child: ChildProcess | null = null;
  private stopping = false;
  private recentLogs: string[] = [];
  private status: StartupStatus;
  private readonly host = "127.0.0.1";
  private readonly port: number;
  private readonly apiToken: string;
  private readonly backendUrl: string;
  private readonly dataDir: string;
  private readonly managed: boolean;
  private readonly backendExePath: string;
  private readonly startupTimeoutMs: number;
  private readonly onStatusChange?: (status: StartupStatus) => void;

  constructor(options: BackendManagerOptions) {
    this.port = options.port ?? Number(process.env.SKYDIVE_PORT || "8765");
    this.dataDir = process.env.SKYDIVE_DATA_DIR || path.join(options.userDataPath, "data");
    this.startupTimeoutMs = options.startupTimeoutMs ?? 30000;
    this.onStatusChange = options.onStatusChange;

    // Managed mode when packaged, or when explicitly requested via override/env.
    const forceManaged = Boolean(options.backendExeOverride || process.env.SKYDIVE_MANAGED_BACKEND === "1");
    this.managed = options.isPackaged || forceManaged;

    this.backendExePath =
      options.backendExeOverride ||
      path.join(options.resourcesPath, "backend", "skydive-backend.exe");

    if (this.managed) {
      this.backendUrl = `http://${this.host}:${this.port}`;
      this.apiToken = options.apiTokenEnv || crypto.randomBytes(24).toString("hex");
    } else {
      this.backendUrl = options.backendUrlEnv || `http://${this.host}:${this.port}`;
      this.apiToken = options.apiTokenEnv || "";
    }

    this.status = {
      phase: "starting",
      message: this.managed ? "Starting bundled Skydive backend..." : "Connecting to Skydive backend...",
      backendUrl: this.backendUrl,
      managed: this.managed,
      pid: null,
      dataDir: this.dataDir,
      recentLogs: [],
    };
  }

  getConfig(): { backendUrl: string; apiToken: string; dataDir: string; managed: boolean } {
    return {
      backendUrl: this.backendUrl,
      apiToken: this.apiToken,
      dataDir: this.dataDir,
      managed: this.managed,
    };
  }

  getStatus(): StartupStatus {
    return { ...this.status, recentLogs: [...this.recentLogs] };
  }

  private updateStatus(phase: StartupPhase, message: string) {
    this.status = {
      ...this.status,
      phase,
      message,
      pid: this.child?.pid ?? null,
      recentLogs: [...this.recentLogs],
    };
    this.onStatusChange?.(this.getStatus());
  }

  private appendLog(line: string) {
    const clean = line.trim();
    if (!clean) return;
    // Never store or expose raw API token in logs
    const safe = this.apiToken ? clean.split(this.apiToken).join("[REDACTED]") : clean;
    this.recentLogs.push(safe);
    if (this.recentLogs.length > 25) {
      this.recentLogs.shift();
    }
  }

  async checkHealth(): Promise<{
    ok: boolean;
    active_task_id?: string | null;
    active_goal_id?: string | null;
    active_autonomy_goal_id?: string | null;
  } | null> {
    try {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 2000);
      const res = await fetch(`${this.backendUrl}/health`, { signal: controller.signal });
      clearTimeout(timer);
      if (!res.ok) return null;
      return (await res.json()) as {
        ok: boolean;
        active_task_id?: string | null;
        active_goal_id?: string | null;
        active_autonomy_goal_id?: string | null;
      };
    } catch {
      return null;
    }
  }

  async isAgentBusy(): Promise<boolean> {
    const health = await this.checkHealth();
    if (!health) return false;
    return Boolean(health.active_task_id || health.active_goal_id || health.active_autonomy_goal_id);
  }

  async start(): Promise<StartupStatus> {
    this.stopping = false;

    if (!this.managed) {
      // Development mode: verify external backend readiness without spawning a duplicate.
      const ready = await this.waitForHealth(5000);
      if (ready) {
        this.updateStatus("ready", "Connected to local Skydive backend.");
      } else {
        this.updateStatus(
          "error",
          `Could not reach backend at ${this.backendUrl}. Start the backend with scripts/dev.ps1 or check port ${this.port}.`
        );
      }
      return this.getStatus();
    }

    if (!fs.existsSync(this.backendExePath)) {
      this.updateStatus(
        "error",
        `Bundled backend executable was not found at ${this.backendExePath}. Reinstall Skydive AI.`
      );
      return this.getStatus();
    }

    // Refuse to silently hijack an unknown process already bound to the target port.
    const existing = await this.checkHealth();
    if (existing?.ok) {
      this.updateStatus(
        "error",
        `Port ${this.port} is already occupied by another backend instance. Close the other Skydive instance and retry.`
      );
      return this.getStatus();
    }

    try {
      fs.mkdirSync(this.dataDir, { recursive: true });
    } catch (err) {
      this.updateStatus("error", `Failed to prepare data directory ${this.dataDir}: ${String(err)}`);
      return this.getStatus();
    }

    this.updateStatus("starting", "Starting Skydive AI backend service...");

    try {
      this.child = spawn(this.backendExePath, [], {
        cwd: path.dirname(this.backendExePath),
        windowsHide: true,
        stdio: ["ignore", "pipe", "pipe"],
        env: {
          ...process.env,
          SKYDIVE_HOST: this.host,
          SKYDIVE_PORT: String(this.port),
          SKYDIVE_API_TOKEN: this.apiToken,
          SKYDIVE_DATA_DIR: this.dataDir,
          PYTHONUNBUFFERED: "1",
        },
      });
    } catch (err) {
      this.updateStatus("error", `Failed to launch Skydive backend: ${String(err)}`);
      return this.getStatus();
    }

    this.child.stdout?.on("data", (chunk: Buffer) => {
      for (const line of chunk.toString("utf8").split(/\r?\n/)) {
        this.appendLog(line);
      }
    });

    this.child.stderr?.on("data", (chunk: Buffer) => {
      for (const line of chunk.toString("utf8").split(/\r?\n/)) {
        this.appendLog(line);
      }
    });

    this.child.on("error", (err) => {
      this.appendLog(`Backend process error: ${err.message}`);
      if (!this.stopping) {
        this.updateStatus("crashed", `Backend process failed to start: ${err.message}`);
      }
    });

    this.child.on("exit", (code, signal) => {
      const pid = this.child?.pid ?? null;
      this.child = null;
      if (this.stopping) {
        this.updateStatus("stopped", "Backend stopped cleanly.");
        return;
      }
      const detail = code !== null ? `exit code ${code}` : `signal ${signal || "unknown"}`;
      this.appendLog(`Backend exited unexpectedly (${detail}, pid=${pid})`);
      this.updateStatus(
        "crashed",
        `Skydive backend stopped unexpectedly (${detail}). Restart Skydive AI to recover.`
      );
    });

    const ready = await this.waitForHealth(this.startupTimeoutMs);
    if (ready && this.child) {
      this.updateStatus("ready", "Skydive AI backend is running.");
    } else if (this.status.phase !== "crashed") {
      await this.stop();
      this.updateStatus(
        "error",
        `Skydive backend did not become ready within ${Math.round(this.startupTimeoutMs / 1000)}s.`
      );
    }
    return this.getStatus();
  }

  private async waitForHealth(timeoutMs: number): Promise<boolean> {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      if (this.managed && !this.child) {
        return false;
      }
      const health = await this.checkHealth();
      if (health?.ok) {
        return true;
      }
      await new Promise((resolve) => setTimeout(resolve, 350));
    }
    return false;
  }

  async stop(): Promise<void> {
    this.stopping = true;
    const proc = this.child;
    if (!proc || !proc.pid) {
      return;
    }

    const pid = proc.pid;
    const exited = new Promise<boolean>((resolve) => {
      let settled = false;
      const done = (val: boolean) => {
        if (!settled) {
          settled = true;
          resolve(val);
        }
      };
      proc.once("exit", () => done(true));
      setTimeout(() => done(false), 1800);
    });

    try {
      proc.kill("SIGTERM");
    } catch {
      // Fall through to Windows taskkill if process did not handle SIGTERM
    }

    const graceful = await exited;
    if (!graceful && process.platform === "win32") {
      await new Promise<void>((resolve) => {
        execFile("taskkill", ["/PID", String(pid), "/T", "/F"], { windowsHide: true }, () => resolve());
      });
    } else if (!graceful) {
      try {
        proc.kill("SIGKILL");
      } catch {
        // Ignore if already exited
      }
    }
    this.child = null;
  }
}
