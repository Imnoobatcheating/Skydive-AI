import { useEffect, useState } from "react";
import {
  Camera,
  CheckCircle2,
  History,
  ListTodo,
  MessageSquarePlus,
  Mic,
  Pause,
  Play,
  Send,
  Settings,
  ShieldAlert,
  Square,
  Target,
  Trash2,
} from "lucide-react";
import { api, initApiConfig } from "./api";
import type {
  AppInfo,
  AppSettings,
  AuditItem,
  AutonomyProgress,
  AutonomyStatus,
  Conversation,
  GoalItem,
  Message,
  StartupStatus,
  TaskItem,
  UpdateStatus,
} from "./types";

type Tab = "chat" | "goals" | "tasks" | "history";

export default function App() {
  const [tab, setTab] = useState<Tab>("chat");
  const [connected, setConnected] = useState(false);
  const [stopped, setStopped] = useState(false);
  const [activeWindow, setActiveWindow] = useState("Unknown");
  const [executionMode, setExecutionMode] = useState<"normal" | "turbo">("normal");
  const [modeError, setModeError] = useState("");
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [showSettings, setShowSettings] = useState(false);
  const [cloudKeyInput, setCloudKeyInput] = useState("");
  const [testMsg, setTestMsg] = useState("");
  const [appInfo, setAppInfo] = useState<AppInfo | null>(null);
  const [startupStatus, setStartupStatus] = useState<StartupStatus | null>(null);
  const [updateStatus, setUpdateStatus] = useState<UpdateStatus | null>(null);
  const [updateActionBusy, setUpdateActionBusy] = useState(false);

  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | undefined>();
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [useVision, setUseVision] = useState(false);
  const [planMode, setPlanMode] = useState(true);
  const [busy, setBusy] = useState(false);

  const [tasks, setTasks] = useState<TaskItem[]>([]);
  const [goals, setGoals] = useState<GoalItem[]>([]);
  const [activeGoalId, setActiveGoalId] = useState<string | null>(null);
  const [autonomyStatus, setAutonomyStatus] = useState<AutonomyStatus | null>(null);
  const [activeProgress, setActiveProgress] = useState<AutonomyProgress | null>(null);
  const [goalInput, setGoalInput] = useState("");
  const [goalBusy, setGoalBusy] = useState(false);
  const [goalError, setGoalError] = useState("");
  const [audit, setAudit] = useState<AuditItem[]>([]);
  const [pendingApproval, setPendingApproval] = useState<{
    taskId: string;
    reason: string;
    action: { description: string; action_type: string; risk_level: string };
  } | null>(null);

  const [screenshot, setScreenshot] = useState<string>("");
  const [captureTime, setCaptureTime] = useState<string>("");
  const [liveObserve, setLiveObserve] = useState(false);
  const [showOverlay, setShowOverlay] = useState(true);
  const [lastVerification, setLastVerification] = useState<{
    verified: boolean;
    confidence: number;
    verification_method: string;
    expected_state: string;
    observed_state: string;
    reason: string;
  } | null>(null);
  const [lastRecovery, setLastRecovery] = useState<{ recovered: boolean; strategy?: string; reason: string } | null>(null);
  const [agentStatus, setAgentStatus] = useState<{
    task_id: string | null;
    goal: string;
    state: string;
    current_step: number;
    total_steps: number;
    execution_mode: "normal" | "turbo";
    active_model: string;
    perception_sources: string[];
    recovery_attempts: number;
    replan_attempts: number;
    awaiting_approval: boolean;
    error: string;
  } | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [desktopStatus, setDesktopStatus] = useState<{
    foreground_app: string;
    active_window: { title: string; process_name: string; responsive: boolean } | null;
    visible_window_count: number;
    uia_controls_count: number;
    perception_sources: string[];
    responsive: boolean;
    confidence: number;
    timestamp: number;
    last_change: { change_type: string; summary: string } | null;
  } | null>(null);
  const [visionStatus, setVisionStatus] = useState<{
    ollama_connected: boolean;
    installed_models?: string[];
    installed_vision_models?: string[];
    text_model: { provider: string; model: string };
    vision_model: { provider: string; model: string; available: boolean; message: string };
    ocr: { available: boolean; languages: string[]; vietnamese_supported: boolean };
    uia: { available: boolean };
    last_observation_at: number;
    perception_sources: string[];
    vision_latency_ms: number;
    last_analysis: string;
    last_vision_error: string;
  } | null>(null);
  const [detectedElements, setDetectedElements] = useState<
    Array<{
      id?: string;
      name: string;
      control_type: string;
      source: string;
      confidence: number;
      visible?: boolean;
      enabled?: boolean;
      norm_x: number;
      norm_y: number;
      norm_width: number;
      norm_height: number;
    }>
  >([]);

  useEffect(() => {
    (async () => {
      await initApiConfig();
      if (window.skydiveAPI?.getAppInfo) {
        try {
          const info = await window.skydiveAPI.getAppInfo();
          setAppInfo(info);
          if (info.startup) setStartupStatus(info.startup);
          if (info.update) setUpdateStatus(info.update);
        } catch {
          // Running in browser dev mode without Electron preload
        }
      }
      await refreshHealth();
      try {
        const s = await api.getSettings();
        setSettings(s);
        setExecutionMode(s.execution_mode || "normal");
        setConversations(await api.listConversations());
        setTasks(await api.listTasks());
        const loadedGoals = await api.listGoals();
        setGoals(loadedGoals);
        if (loadedGoals.length > 0) setActiveGoalId(loadedGoals[0].id);
        setAutonomyStatus(await api.getAutonomyStatus());
        setAudit(await api.getAudit());
        setVisionStatus(await api.getVisionStatus());
        setAgentStatus(await api.getAgentStatus());
        setDesktopStatus(await api.getDesktopStatus());
      } catch {
        // Backend may not be running or token not set
      }
    })();

    const unsubStop = window.skydiveAPI?.onEmergencyStop(() => {
      setStopped(true);
      setLiveObserve(false);
    });
    const unsubStartup = window.skydiveAPI?.onStartupStatus?.((status) => {
      setStartupStatus(status);
      if (status.phase === "ready") {
        void refreshHealth();
      } else if (status.phase === "error" || status.phase === "crashed") {
        setConnected(false);
      }
    });
    const unsubUpdate = window.skydiveAPI?.onUpdateStatus?.((status) => {
      setUpdateStatus(status);
    });
    return () => {
      unsubStop?.();
      unsubStartup?.();
      unsubUpdate?.();
    };
  }, []);

  useEffect(() => {
    if (!liveObserve || !connected || stopped) return;
    const ms = Math.max(1000, (settings?.screenshot_interval_sec ?? 2) * 1000);
    const id = setInterval(() => {
      void captureNow();
    }, ms);
    return () => clearInterval(id);
  }, [liveObserve, connected, stopped, settings?.screenshot_interval_sec]);

  async function refreshHealth() {
    try {
      const h = await api.health();
      setConnected(h.ok);
      setStopped(h.emergency_stopped);
      if (h.execution_mode) setExecutionMode(h.execution_mode);
      setActiveWindow(h.active_window?.title || "Desktop");
    } catch {
      setConnected(false);
    }
  }

  async function captureNow() {
    try {
      const res = await api.captureScreen();
      setScreenshot(`data:image/png;base64,${res.image_base64}`);
      setActiveWindow(res.active_window?.title || "Desktop");
      setCaptureTime(new Date(res.captured_at * 1000).toLocaleTimeString());
      try {
        const obs = await api.observeVision();
        setDetectedElements(obs.elements.slice(0, 12));
        setVisionStatus(await api.getVisionStatus());
      } catch {
        // Optional grounding overlay
      }
    } catch {
      setLiveObserve(false);
    }
  }

  async function analyzeScreenNow() {
    if (analyzing) return;
    setAnalyzing(true);
    try {
      const cap = await api.captureScreen();
      setScreenshot(`data:image/png;base64,${cap.image_base64}`);
      setActiveWindow(cap.active_window?.title || "Desktop");
      setCaptureTime(new Date(cap.captured_at * 1000).toLocaleTimeString());
      const res = await api.analyzeScreen();
      setDetectedElements(res.observation.elements.slice(0, 12));
      setVisionStatus(await api.getVisionStatus());
    } catch {
      // Errors surfaced via visionStatus
    } finally {
      setAnalyzing(false);
    }
  }

  async function openConversation(id: string) {
    setActiveConvId(id);
    setTab("chat");
    setMessages(await api.getMessages(id));
  }

  async function newChat() {
    const conv = await api.createConversation();
    setConversations((prev) => [conv, ...prev]);
    setActiveConvId(conv.id);
    setMessages([]);
    setTab("chat");
  }

  async function sendMessage() {
    if (!input.trim() || busy) return;
    setBusy(true);
    try {
      const text = input.trim();
      setInput("");
      const res = await api.chat({
        conversation_id: activeConvId,
        message: text,
        use_vision: useVision,
        execute_plan: planMode,
      });
      setActiveConvId(res.conversation_id);
      setMessages(await api.getMessages(res.conversation_id));
      setConversations(await api.listConversations());
      if (res.task) {
        setTasks(await api.listTasks());
        setAudit(await api.getAudit());
        if (res.execution?.status === "awaiting_approval" && res.execution.approval) {
          setPendingApproval({
            taskId: res.task.id,
            reason: res.execution.approval.reason,
            action: res.execution.approval.action,
          });
        }
      }
    } catch (e) {
      setMessages((prev) => [
        ...prev,
        { id: String(Date.now()), conversation_id: activeConvId || "", role: "assistant", content: `Error: ${String(e)}`, created_at: Date.now() / 1000 },
      ]);
    } finally {
      setBusy(false);
    }
  }

  async function stepTask(taskId: string) {
    const res = await api.stepTask(taskId);
    if (res.verification) setLastVerification(res.verification);
    if (res.recovery !== undefined) setLastRecovery(res.recovery);
    if (res.status === "awaiting_approval" && res.approval) {
      setPendingApproval({ taskId, reason: res.approval.reason, action: res.approval.action });
    }
    setTasks(await api.listTasks());
    setAudit(await api.getAudit());
  }

  async function decideApproval(approved: boolean) {
    if (!pendingApproval) return;
    const { taskId } = pendingApproval;
    setPendingApproval(null);
    await api.approveTask(taskId, approved);
    setTasks(await api.listTasks());
    setAudit(await api.getAudit());
  }

  async function switchExecutionMode(next: "normal" | "turbo") {
    if (next === executionMode || busy) return;
    setModeError("");
    try {
      const res = await api.setExecutionMode(next);
      setExecutionMode(res.execution_mode);
      if (settings) setSettings({ ...settings, execution_mode: res.execution_mode });
      setAudit(await api.getAudit());
    } catch (e) {
      setModeError(String(e));
    }
  }

  async function refreshGoals(selectId?: string) {
    const list = await api.listGoals();
    setGoals(list);
    const targetId = selectId || activeGoalId || (list.length > 0 ? list[0].id : null);
    if (selectId) setActiveGoalId(selectId);
    else if (!activeGoalId && list.length > 0) setActiveGoalId(list[0].id);
    setTasks(await api.listTasks());
    setAudit(await api.getAudit());
    setAgentStatus(await api.getAgentStatus());
    try {
      setAutonomyStatus(await api.getAutonomyStatus());
      if (targetId) setActiveProgress(await api.getAutonomyProgress(targetId));
    } catch {
      // ignore if goal not tracked in progress endpoint
    }
  }

  async function startGoal() {
    if (!goalInput.trim() || goalBusy || stopped) return;
    setGoalBusy(true);
    setGoalError("");
    try {
      const text = goalInput.trim();
      setGoalInput("");
      const started = await api.startAutonomy(text, true);
      setActiveProgress(started);
      await refreshGoals(started.goal_id);
    } catch (e) {
      setGoalError(String(e));
    } finally {
      setGoalBusy(false);
    }
  }

  async function handleGoalApproval(goalId: string, approved: boolean) {
    if (goalBusy) return;
    setGoalBusy(true);
    setGoalError("");
    try {
      const bound = activeProgress?.goal_id === goalId ? activeProgress.bound_approval : null;
      if (bound) {
        await api.approveAutonomy({
          goal_id: goalId,
          approved,
          approval_id: bound.approval_id,
          action_type: bound.action_type,
          target_resource: bound.target_resource,
        });
      } else {
        await api.approveGoal(goalId, approved);
      }
      await refreshGoals(goalId);
    } catch (e) {
      setGoalError(String(e));
    } finally {
      setGoalBusy(false);
    }
  }

  async function handleGoalResume(goalId: string) {
    if (goalBusy || stopped) return;
    setGoalBusy(true);
    setGoalError("");
    try {
      await api.resumeGoal(goalId);
      await refreshGoals(goalId);
    } catch (e) {
      setGoalError(String(e));
    } finally {
      setGoalBusy(false);
    }
  }

  const activeGoal = goals.find((g) => g.id === activeGoalId) || goals[0] || null;

  async function toggleEmergencyStop() {
    if (stopped) {
      await api.resetEmergencyStop();
      setStopped(false);
    } else {
      await api.emergencyStop();
      setStopped(true);
      setLiveObserve(false);
    }
    setAudit(await api.getAudit());
  }

  async function saveSettings() {
    if (!settings) return;
    const updated = await api.updateSettings(settings, cloudKeyInput || undefined);
    setSettings(updated);
    setCloudKeyInput("");
    setShowSettings(false);
    try {
      setVisionStatus(await api.getVisionStatus());
    } catch {
      // ignore if offline
    }
  }

  async function testProvider(provider: "cloud" | "local") {
    if (!settings) return;
    setTestMsg(`Testing ${provider}...`);
    const res = await api.testProvider(
      provider,
      provider === "cloud" ? settings.cloud_endpoint : settings.ollama_endpoint,
      provider === "cloud" ? cloudKeyInput || undefined : undefined,
      provider === "cloud" ? settings.cloud_model : settings.local_model
    );
    setTestMsg(res.message);
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-group">
          <strong>Skydive AI</strong>
          <span className={`badge ${connected ? "ok" : "danger"}`}>
            {connected ? "Backend Connected" : "Backend Offline"}
          </span>
          <span className="badge">Mode: {settings?.mode || "local"}</span>
          <span className="badge">
            Model: {settings?.mode === "cloud" ? settings.cloud_model : settings?.local_model || "llama3.2"}
          </span>
        </div>
        <div className="topbar-group">
          <div className="mode-switch" title={modeError || "Switch between Normal (confirm actions) and Turbo (autonomous execution)"}>
            <button
              className={`mode-btn ${executionMode === "normal" ? "active-normal" : ""}`}
              disabled={busy}
              onClick={() => void switchExecutionMode("normal")}
            >
              NORMAL
            </button>
            <button
              className={`mode-btn ${executionMode === "turbo" ? "active-turbo" : ""}`}
              disabled={busy}
              onClick={() => void switchExecutionMode("turbo")}
            >
              TURBO
            </button>
          </div>
          <button className={`btn ${stopped ? "primary" : "danger"}`} onClick={() => void toggleEmergencyStop()}>
            <Square size={13} />
            {stopped ? "Resume (Reset Stop)" : "STOP"}
          </button>
          <button className="btn" onClick={() => setShowSettings(true)}>
            <Settings size={13} /> Settings
          </button>
        </div>
      </header>

      {startupStatus && (startupStatus.phase === "starting" || startupStatus.phase === "error" || startupStatus.phase === "crashed") && (
        <div
          style={{
            padding: "8px 14px",
            background: startupStatus.phase === "starting" ? "rgba(56,189,248,0.12)" : "rgba(239,68,68,0.14)",
            borderBottom: "1px solid var(--border)",
            color: startupStatus.phase === "starting" ? "#7dd3fc" : "#fca5a5",
            fontSize: 12,
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 12,
          }}
        >
          <span>
            <strong>{startupStatus.phase === "starting" ? "Starting Backend:" : "Backend Startup Error:"}</strong>{" "}
            {startupStatus.message}
          </span>
          <button className="btn" style={{ padding: "2px 8px", fontSize: 11 }} onClick={() => void refreshHealth()}>
            Retry Connection
          </button>
        </div>
      )}

      <div className="main-grid">
        <aside className="sidebar">
          <button className="btn primary" onClick={() => void newChat()}>
            <MessageSquarePlus size={14} /> New Chat
          </button>
          <div className="section-label">Workspace</div>
          <button className={`nav-btn ${tab === "chat" ? "active" : ""}`} onClick={() => setTab("chat")}>
            <MessageSquarePlus size={14} /> Chat
          </button>
          <button className={`nav-btn ${tab === "goals" ? "active" : ""}`} onClick={() => setTab("goals")}>
            <Target size={14} /> Goal Mode
          </button>
          <button className={`nav-btn ${tab === "tasks" ? "active" : ""}`} onClick={() => setTab("tasks")}>
            <ListTodo size={14} /> Tasks
          </button>
          <button className={`nav-btn ${tab === "history" ? "active" : ""}`} onClick={() => setTab("history")}>
            <History size={14} /> Activity History
          </button>

          <div className="section-label">Conversations</div>
          {conversations.map((c) => (
            <button
              key={c.id}
              className={`nav-btn ${activeConvId === c.id ? "active" : ""}`}
              onClick={() => void openConversation(c.id)}
            >
              <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{c.title}</span>
            </button>
          ))}
        </aside>

        <main className="center-pane">
          {tab === "chat" && (
            <>
              <div className="messages">
                {messages.length === 0 && (
                  <div className="muted" style={{ margin: "auto", textAlign: "center" }}>
                    Ask Skydive AI to analyze your screen or create a structured desktop action plan.
                  </div>
                )}
                {messages.map((m) => (
                  <div key={m.id} className={`msg ${m.role}`}>
                    {m.content}
                  </div>
                ))}
              </div>
              <div className="composer">
                <div className="composer-row muted">
                  <label><input type="checkbox" checked={planMode} onChange={(e) => setPlanMode(e.target.checked)} /> Plan Mode</label>
                  <label><input type="checkbox" checked={useVision} onChange={(e) => setUseVision(e.target.checked)} /> Attach Screenshot</label>
                  <span style={{ marginLeft: "auto" }}>Emergency hotkey: Ctrl+Shift+Escape</span>
                </div>
                <div className="composer-row">
                  <input
                    type="text"
                    placeholder="Describe a task or ask a question..."
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={(e) => e.key === "Enter" && void sendMessage()}
                  />
                  <button className="btn ghost" title="Voice input (configure in Settings)">
                    <Mic size={15} />
                  </button>
                  <button className="btn primary" disabled={busy || stopped} onClick={() => void sendMessage()}>
                    <Send size={14} /> Send
                  </button>
                </div>
              </div>
            </>
          )}

          {tab === "goals" && (
            <div className="messages">
              <div className="card">
                <div className="row-between" style={{ marginBottom: 8 }}>
                  <strong>Goal Mode</strong>
                  <span className="badge">Policy: {executionMode.toUpperCase()}</span>
                </div>
                <div className="muted" style={{ marginBottom: 8 }}>
                  Define a verifiable end state. Skydive observes via UIA, executes bounded steps, verifies each transition, and only completes on live evidence.
                </div>
                <div className="composer-row">
                  <input
                    type="text"
                    placeholder='e.g. Open Chrome to https://the-internet.herokuapp.com/add_remove_elements/, add 3 elements and delete 1'
                    value={goalInput}
                    disabled={goalBusy || stopped}
                    onChange={(e) => setGoalInput(e.target.value)}
                    onKeyDown={(e) => e.key === "Enter" && void startGoal()}
                    style={{ flex: 1, padding: "8px 10px", borderRadius: 6, border: "1px solid var(--border)", background: "var(--panel)", color: "var(--text)" }}
                  />
                  <button className="btn primary" disabled={goalBusy || stopped || !goalInput.trim()} onClick={() => void startGoal()}>
                    <Target size={13} /> {goalBusy ? "Working..." : "Start Goal"}
                  </button>
                </div>
                {goalError && <div style={{ color: "var(--danger)", marginTop: 6, fontSize: 12 }}>{goalError}</div>}
              </div>

              {activeGoal && (
                <div className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                  <div className="row-between">
                    <div>
                      <strong>{activeGoal.normalized_objective}</strong>
                      <div className="muted" style={{ marginTop: 2 }}>ID: {activeGoal.id.slice(0, 8)} · Mode: {activeGoal.execution_mode.toUpperCase()}</div>
                    </div>
                    <span
                      className={`badge ${
                        activeGoal.state === "completed"
                          ? "ok"
                          : activeGoal.state === "failed" || activeGoal.state === "cancelled"
                            ? "danger"
                            : ""
                      }`}
                    >
                      {activeGoal.state.toUpperCase()}
                    </span>
                  </div>

                  <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                    <span className="badge">Actions: {activeGoal.actions_executed} / {activeGoal.budget?.max_actions ?? 30}</span>
                    <span className="badge">Replans: {activeGoal.replan_attempts} / {activeGoal.budget?.max_replans ?? 5}</span>
                    <span className="badge">Recoveries: {activeGoal.recovery_attempts}</span>
                    <span className="badge">Limit: {Math.round(activeGoal.budget?.max_duration_sec ?? 300)}s</span>
                    {activeProgress?.goal_id === activeGoal.id && activeProgress.strategy && (
                      <span className="badge">Strategy: {activeProgress.strategy}</span>
                    )}
                    {autonomyStatus?.current_application && (
                      <span className="badge">App: {autonomyStatus.current_application}</span>
                    )}
                    {autonomyStatus?.active_browser_tab && (
                      <span className="badge">Tab: {autonomyStatus.active_browser_tab.slice(0, 32)}</span>
                    )}
                    <span className={`badge ${autonomyStatus?.browser_cdp_connected ? "ok" : ""}`}>
                      CDP: {autonomyStatus?.browser_cdp_connected ? "Connected" : "UIA Fallback"}
                    </span>
                  </div>

                  {activeGoal.state === "waiting_for_approval" &&
                    (activeGoal.pending_approval || (activeProgress?.goal_id === activeGoal.id && activeProgress.bound_approval)) && (
                    <div className="card" style={{ borderColor: "var(--warn)" }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 6, color: "var(--warn)", marginBottom: 4 }}>
                        <ShieldAlert size={15} /> <strong>Approval Required</strong>
                      </div>
                      {activeProgress?.goal_id === activeGoal.id && activeProgress.bound_approval ? (
                        <>
                          <div className="muted">{activeProgress.bound_approval.reason}</div>
                          <div style={{ marginTop: 6, fontSize: 12 }}>
                            <strong>{activeProgress.bound_approval.action_type}</strong> ({activeProgress.bound_approval.autonomy_level} · {activeProgress.bound_approval.risk_level} · {activeProgress.bound_approval.reversible ? "reversible" : "non-reversible"}): {activeProgress.bound_approval.description}
                          </div>
                          {activeProgress.bound_approval.target_resource && (
                            <div className="muted" style={{ marginTop: 3, fontSize: 11 }}>
                              Target: {activeProgress.bound_approval.target_resource} (Stage: {activeProgress.bound_approval.stage_id})
                            </div>
                          )}
                        </>
                      ) : activeGoal.pending_approval ? (
                        <>
                          <div className="muted">{activeGoal.pending_approval.reason}</div>
                          <div style={{ marginTop: 6, fontSize: 12 }}>
                            <strong>{activeGoal.pending_approval.action.action_type}</strong> ({activeGoal.pending_approval.action.risk_level}): {activeGoal.pending_approval.action.description}
                          </div>
                        </>
                      ) : null}
                      <div style={{ display: "flex", gap: 8, marginTop: 8 }}>
                        <button className="btn primary" disabled={goalBusy || stopped} onClick={() => void handleGoalApproval(activeGoal.id, true)}>
                          Approve &amp; Continue
                        </button>
                        <button className="btn" disabled={goalBusy} onClick={() => void handleGoalApproval(activeGoal.id, false)}>
                          Deny
                        </button>
                      </div>
                    </div>
                  )}

                  <div>
                    <div className="muted" style={{ marginBottom: 6 }}>Verified Progress Checklist</div>
                    <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                      {activeGoal.progress.map((item) => (
                        <div key={item.id} className="row-between" style={{ padding: "5px 8px", borderRadius: 6, background: "var(--panel)", border: "1px solid var(--border)" }}>
                          <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                            <CheckCircle2 size={13} color={item.done ? "#22c55e" : "#8b93a5"} />
                            <span>{item.label}</span>
                            {!item.required && <span className="muted">(milestone)</span>}
                          </span>
                          <span className="muted" style={{ fontSize: 11 }}>{item.evidence || "pending"}</span>
                        </div>
                      ))}
                    </div>
                  </div>

                  {activeGoal.current_action && (
                    <div style={{ fontSize: 12 }}>
                      <span className="muted">Current Action: </span>
                      <strong>{activeGoal.current_action.action_type}</strong> — {activeGoal.current_action.description}
                    </div>
                  )}

                  {activeGoal.current_observation && (
                    <div style={{ fontSize: 12 }}>
                      <span className="muted">Last Observation: </span>
                      {activeGoal.current_observation.active_window || "Desktop"}
                      {activeGoal.current_observation.browser_url ? ` · URL: ${activeGoal.current_observation.browser_url}` : ""}
                      {activeGoal.current_observation.uia_elements_count !== undefined
                        ? ` · UIA controls: ${activeGoal.current_observation.uia_elements_count}`
                        : ""}
                    </div>
                  )}

                  {activeGoal.error && (
                    <div style={{ color: "var(--danger)", fontSize: 12 }}>
                      <strong>Status Detail:</strong> {activeGoal.error}
                    </div>
                  )}

                  {activeProgress?.goal_id === activeGoal.id && activeProgress.research_report && activeProgress.research_report.observed_facts.length > 0 && (
                    <div className="card">
                      <div style={{ fontWeight: 600, marginBottom: 4 }}>Grounded Research Sources</div>
                      {activeProgress.research_report.observed_facts.slice(0, 5).map((f, idx) => (
                        <div key={idx} className="muted" style={{ fontSize: 12, marginTop: 3 }}>
                          {idx + 1}. {f.title} ({f.result_type}, score {f.relevance_score}) — {f.source_url}
                        </div>
                      ))}
                    </div>
                  )}

                  {activeGoal.state === "completed" && activeGoal.evidence.length > 0 && (
                    <div className="card" style={{ borderColor: "rgba(34,197,94,0.4)" }}>
                      <div style={{ color: "var(--ok)", fontWeight: 600, marginBottom: 4 }}>Final Verification Evidence</div>
                      {activeGoal.evidence
                        .filter((e) => e.required)
                        .map((ev) => (
                          <div key={ev.predicate_id} className="muted" style={{ fontSize: 12, marginTop: 2 }}>
                            • {ev.label}: {ev.evidence} ({ev.verification_method}, {Math.round(ev.confidence * 100)}%)
                          </div>
                        ))}
                    </div>
                  )}

                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                    {activeGoal.state === "idle" && (
                      <button className="btn primary" disabled={goalBusy || stopped} onClick={async () => {
                        setGoalBusy(true);
                        try {
                          await api.runGoal(activeGoal.id);
                          await refreshGoals(activeGoal.id);
                        } finally {
                          setGoalBusy(false);
                        }
                      }}>
                        <Play size={12} /> Run Goal
                      </button>
                    )}
                    {["analyzing", "planning", "executing", "verifying", "recovering", "replanning", "waiting_for_approval"].includes(activeGoal.state) && (
                      <button className="btn" onClick={async () => { await api.pauseGoal(activeGoal.id); await refreshGoals(activeGoal.id); }}>
                        <Pause size={12} /> Pause
                      </button>
                    )}
                    {["paused", "interrupted", "failed"].includes(activeGoal.state) && activeGoal.resumable && (
                      <button className="btn primary" disabled={goalBusy || stopped} onClick={() => void handleGoalResume(activeGoal.id)}>
                        <Play size={12} /> Safe Resume
                      </button>
                    )}
                    {!["completed", "cancelled"].includes(activeGoal.state) && (
                      <button className="btn" onClick={async () => { await api.cancelGoal(activeGoal.id); await refreshGoals(activeGoal.id); }}>
                        Cancel Goal
                      </button>
                    )}
                    <button className={`btn ${stopped ? "primary" : "danger"}`} onClick={() => void toggleEmergencyStop()}>
                      <Square size={12} /> {stopped ? "Reset Stop" : "Emergency Stop"}
                    </button>
                  </div>
                </div>
              )}

              {goals.length > 0 && (
                <div className="card">
                  <div className="muted" style={{ marginBottom: 6 }}>Goal History ({goals.length})</div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                    {goals.slice(0, 10).map((g) => (
                      <button
                        key={g.id}
                        className={`nav-btn ${activeGoal?.id === g.id ? "active" : ""}`}
                        onClick={() => setActiveGoalId(g.id)}
                        style={{ justifyContent: "space-between" }}
                      >
                        <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{g.normalized_objective}</span>
                        <span className="badge">{g.state}</span>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {tab === "tasks" && (
            <div className="messages">
              {tasks.length === 0 && <div className="muted">No tasks yet.</div>}
              {tasks.map((t) => (
                <div key={t.id} className="card">
                  <div className="row-between">
                    <strong>{t.goal}</strong>
                    <span className="badge">{t.status}</span>
                  </div>
                  <div className="muted" style={{ margin: "6px 0" }}>
                    Step {t.current_step} / {t.plan?.steps?.length || 0} {t.error ? `— ${t.error}` : ""}
                  </div>
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                    <button className="btn primary" disabled={stopped || t.status === "completed" || t.status === "cancelled"} onClick={async () => {
                      const res = await api.runTaskHybrid(t.id);
                      if (res.verification) setLastVerification(res.verification);
                      if (res.recovery !== undefined) setLastRecovery(res.recovery);
                      if (res.status === "awaiting_approval" && res.approval) {
                        setPendingApproval({ taskId: t.id, reason: res.approval.reason, action: res.approval.action });
                      }
                      setTasks(await api.listTasks());
                      setAudit(await api.getAudit());
                      setAgentStatus(await api.getAgentStatus());
                    }}>
                      <Play size={12} /> Run All
                    </button>
                    <button className="btn" disabled={stopped || t.status === "completed" || t.status === "cancelled"} onClick={() => void stepTask(t.id)}>
                      Step
                    </button>
                    <button className="btn" onClick={async () => {
                      if (t.status === "interrupted" || t.status === "paused" || t.status === "failed") {
                        const res = await api.safeResumeTask(t.id);
                        if (res.verification) setLastVerification(res.verification);
                        if (res.status === "awaiting_approval" && res.approval) {
                          setPendingApproval({ taskId: t.id, reason: res.approval.reason, action: res.approval.action });
                        }
                      } else {
                        await api.pauseTask(t.id);
                      }
                      setTasks(await api.listTasks());
                      setAudit(await api.getAudit());
                      setAgentStatus(await api.getAgentStatus());
                    }}>
                      {t.status === "interrupted" || t.status === "paused" || t.status === "failed" ? "Safe Resume" : "Pause"}
                    </button>
                    <button className="btn" onClick={async () => { await api.cancelTask(t.id); setTasks(await api.listTasks()); }}>
                      Cancel
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}

          {tab === "history" && (
            <div className="messages">
              <div className="row-between">
                <strong>Audit Log</strong>
                <button className="btn" onClick={async () => { await api.clearMemory(); setConversations([]); setMessages([]); setAudit(await api.getAudit()); }}>
                  <Trash2 size={13} /> Clear Memory
                </button>
              </div>
              {audit.map((a) => (
                <div key={a.id} className="card">
                  <div className="row-between">
                    <span>{a.summary}</span>
                    <span className="muted">{new Date(a.created_at * 1000).toLocaleTimeString()}</span>
                  </div>
                  <div className="muted">{a.event_type}</div>
                </div>
              ))}
            </div>
          )}
        </main>

        <aside className="right-pane">
          <div className="row-between">
            <strong>Screen Preview</strong>
            <div style={{ display: "flex", gap: 6 }}>
              <button className="btn" onClick={() => void captureNow()}><Camera size={13} /> Capture</button>
              <button className="btn" disabled={analyzing} onClick={() => void analyzeScreenNow()}>
                {analyzing ? "Analyzing..." : "Analyze Screen"}
              </button>
              <button className="btn" onClick={() => setLiveObserve((v) => !v)}>
                {liveObserve ? <Pause size={13} /> : <Play size={13} />} {liveObserve ? "Pause" : "Observe"}
              </button>
            </div>
          </div>
          {screenshot ? (
            <div style={{ position: "relative" }}>
              <img src={screenshot} className="preview-img" alt="Desktop screenshot preview" />
              {showOverlay &&
                detectedElements
                  .filter((el) => el.norm_width > 0 && el.norm_height > 0)
                  .map((el, i) => (
                    <div
                      key={i}
                      title={`${el.name} (${el.control_type} · ${el.source} · ${Math.round(el.confidence * 100)}%)`}
                      style={{
                        position: "absolute",
                        left: `${el.norm_x * 100}%`,
                        top: `${el.norm_y * 100}%`,
                        width: `${el.norm_width * 100}%`,
                        height: `${el.norm_height * 100}%`,
                        border: "1px solid #3b82f6",
                        pointerEvents: "none",
                        borderRadius: 2,
                      }}
                    />
                  ))}
            </div>
          ) : (
            <div className="card muted" style={{ textAlign: "center", padding: "36px 12px" }}>
              No screenshot captured yet. Observation is paused by default.
            </div>
          )}
          <label className="muted" style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <input type="checkbox" checked={showOverlay} onChange={(e) => setShowOverlay(e.target.checked)} />
            Show UI Grounding Overlay ({detectedElements.length} elements)
          </label>
          <div className="card">
            <div className="muted">Active Window</div>
            <div>{activeWindow}</div>
            <div className="muted" style={{ marginTop: 6 }}>
              Status: {liveObserve ? "Polling screenshots" : "Paused"} {captureTime ? `(${captureTime})` : ""}
            </div>
          </div>
          {desktopStatus && (
            <div className="card">
              <div className="row-between">
                <span className="muted">Desktop Intelligence</span>
                <button
                  className="btn"
                  style={{ padding: "2px 8px", fontSize: 11 }}
                  onClick={async () => {
                    await api.refreshDesktop();
                    setDesktopStatus(await api.getDesktopStatus());
                  }}
                >
                  Refresh Desktop
                </button>
              </div>
              <div className="row-between" style={{ marginTop: 4, fontSize: 12 }}>
                <span className="muted">Active App</span>
                <span>{desktopStatus.foreground_app || "Desktop"}</span>
              </div>
              <div className="row-between" style={{ marginTop: 3, fontSize: 12 }}>
                <span className="muted">Visible Windows</span>
                <span>{desktopStatus.visible_window_count} (UIA: {desktopStatus.uia_controls_count})</span>
              </div>
              <div className="row-between" style={{ marginTop: 3, fontSize: 12 }}>
                <span className="muted">Responsiveness</span>
                <span style={{ color: desktopStatus.responsive ? "var(--ok)" : "var(--danger)" }}>
                  {desktopStatus.responsive ? "Responsive" : "Not Responding"}
                </span>
              </div>
              <div className="row-between" style={{ marginTop: 3, fontSize: 12 }}>
                <span className="muted">Confidence</span>
                <span>{Math.round(desktopStatus.confidence * 100)}% ({desktopStatus.perception_sources.join("+")})</span>
              </div>
              {desktopStatus.last_change && (
                <div className="muted" style={{ marginTop: 4, fontSize: 11 }}>
                  Last change: {desktopStatus.last_change.summary}
                </div>
              )}
            </div>
          )}
          {agentStatus && (
            <div className="card">
              <div className="row-between">
                <span className="muted">Hybrid Agent</span>
                <span className={`badge ${agentStatus.state === "completed" ? "ok" : agentStatus.state === "failed" ? "danger" : ""}`}>
                  {agentStatus.state.toUpperCase()}
                </span>
              </div>
              {agentStatus.goal && (
                <div style={{ marginTop: 4, fontSize: 12, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                  {agentStatus.goal}
                </div>
              )}
              <div className="row-between" style={{ marginTop: 4, fontSize: 12 }}>
                <span className="muted">Step</span>
                <span>{agentStatus.current_step} / {agentStatus.total_steps}</span>
              </div>
              <div className="row-between" style={{ marginTop: 3, fontSize: 12 }}>
                <span className="muted">Recovery / Replan</span>
                <span>{agentStatus.recovery_attempts} / {agentStatus.replan_attempts}</span>
              </div>
              <div className="row-between" style={{ marginTop: 3, fontSize: 12 }}>
                <span className="muted">Approval</span>
                <span>{agentStatus.awaiting_approval ? "Waiting" : "Clear"}</span>
              </div>
            </div>
          )}
          {visionStatus && (
            <div className="card">
              <div className="row-between">
                <span className="muted">Vision &amp; Perception</span>
                <span className="muted">{visionStatus.perception_sources.join(" + ") || "idle"}</span>
              </div>
              <div className="row-between" style={{ marginTop: 4, fontSize: 12 }}>
                <span className="muted">Ollama</span>
                <span style={{ color: visionStatus.ollama_connected ? "var(--ok)" : "var(--danger)" }}>
                  {visionStatus.ollama_connected ? "Connected" : "Offline"}
                </span>
              </div>
              <div className="row-between" style={{ marginTop: 3, fontSize: 12 }}>
                <span className="muted">Text Model</span>
                <span>{visionStatus.text_model.model}</span>
              </div>
              <div className="row-between" style={{ marginTop: 3, fontSize: 12 }}>
                <span className="muted">Vision Model</span>
                <span style={{ color: visionStatus.vision_model.available ? "var(--ok)" : "var(--muted)" }}>
                  {visionStatus.vision_model.model} ({visionStatus.vision_model.available ? "Ready" : "Not installed"})
                </span>
              </div>
              <div className="row-between" style={{ marginTop: 3, fontSize: 12 }}>
                <span className="muted">UI Automation</span>
                <span style={{ color: visionStatus.uia.available ? "var(--ok)" : "var(--muted)" }}>
                  {visionStatus.uia.available ? "Active" : "Fallback"}
                </span>
              </div>
              <div className="row-between" style={{ marginTop: 3, fontSize: 12 }}>
                <span className="muted">OCR (Tesseract)</span>
                <span style={{ color: visionStatus.ocr.available ? "var(--ok)" : "var(--muted)" }}>
                  {visionStatus.ocr.available ? (visionStatus.ocr.vietnamese_supported ? "eng+vie" : "eng") : "Not installed"}
                </span>
              </div>
              {visionStatus.vision_latency_ms > 0 && (
                <div className="muted" style={{ marginTop: 4 }}>Vision latency: {visionStatus.vision_latency_ms} ms</div>
              )}
              {visionStatus.last_analysis && (
                <div style={{ marginTop: 5, fontSize: 12 }}>{visionStatus.last_analysis}</div>
              )}
              {visionStatus.last_vision_error && (
                <div className="muted" style={{ marginTop: 5, color: "var(--warn)" }}>{visionStatus.last_vision_error}</div>
              )}
              {!visionStatus.vision_model.available && visionStatus.vision_model.message && (
                <div className="muted" style={{ marginTop: 5, color: "var(--warn)" }}>{visionStatus.vision_model.message}</div>
              )}
            </div>
          )}
          {lastVerification && (
            <div className="card">
              <div className="row-between">
                <span className="muted">Last Verification</span>
                <span className={`badge ${lastVerification.verified ? "ok" : "danger"}`}>
                  {lastVerification.verified ? "Verified" : "Failed"} ({Math.round(lastVerification.confidence * 100)}%)
                </span>
              </div>
              <div style={{ marginTop: 4 }}>{lastVerification.reason}</div>
              <div className="muted" style={{ marginTop: 4 }}>
                Method: {lastVerification.verification_method || "n/a"}
              </div>
              {lastRecovery && (
                <div className="muted" style={{ marginTop: 4 }}>
                  Recovery ({lastRecovery.strategy || "auto"}): {lastRecovery.reason}
                </div>
              )}
            </div>
          )}
          {detectedElements.length > 0 && (
            <div className="card">
              <div className="muted">Grounded UI Elements ({detectedElements.length})</div>
              {detectedElements.slice(0, 6).map((el, i) => (
                <div key={el.id || i} className="row-between" style={{ marginTop: 4, fontSize: 12 }}>
                  <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                    {el.name} <span className="muted">({el.control_type})</span>
                  </span>
                  <span className="muted">{el.source} · {Math.round(el.confidence * 100)}%</span>
                </div>
              ))}
            </div>
          )}
          <div className="card">
            <div className="muted">Recent Tasks</div>
            {tasks.slice(0, 4).map((t) => (
              <div key={t.id} className="row-between" style={{ marginTop: 6 }}>
                <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{t.goal}</span>
                <CheckCircle2 size={13} color={t.status === "completed" ? "#22c55e" : "#8b93a5"} />
              </div>
            ))}
          </div>
        </aside>
      </div>

      {pendingApproval && (
        <div className="modal-backdrop">
          <div className="modal" style={{ width: 420 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8, color: "var(--warn)" }}>
              <ShieldAlert size={18} /> <strong>Approval Required</strong>
            </div>
            <div className="muted">{pendingApproval.reason}</div>
            <div className="card">
              <div><strong>Action:</strong> {pendingApproval.action.action_type}</div>
              <div><strong>Risk:</strong> {pendingApproval.action.risk_level}</div>
              <div><strong>Description:</strong> {pendingApproval.action.description}</div>
            </div>
            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
              <button className="btn" onClick={() => void decideApproval(false)}>Deny</button>
              <button className="btn primary" onClick={() => void decideApproval(true)}>Approve Step</button>
            </div>
          </div>
        </div>
      )}

      {showSettings && (
        <div className="modal-backdrop">
          <div className="modal" style={{ maxHeight: "88vh", overflowY: "auto" }}>
            <div className="row-between">
              <strong>Settings &amp; About</strong>
              <button className="btn ghost" onClick={() => setShowSettings(false)}>Close</button>
            </div>
            {settings && (
              <>
                <div className="field">
                  <label>Operating Mode</label>
                  <select value={settings.mode} onChange={(e) => setSettings({ ...settings, mode: e.target.value as AppSettings["mode"] })}>
                    <option value="local">Local (Ollama)</option>
                    <option value="cloud">Cloud (OpenAI-compatible)</option>
                    <option value="hybrid">Hybrid</option>
                  </select>
                </div>
                <div className="field">
                  <label>Ollama Endpoint</label>
                  <input value={settings.ollama_endpoint} onChange={(e) => setSettings({ ...settings, ollama_endpoint: e.target.value })} />
                </div>
                <div className="field">
                  <label>Local Text Model</label>
                  <input value={settings.local_model} onChange={(e) => setSettings({ ...settings, local_model: e.target.value })} />
                </div>
                <div className="field">
                  <label>Local Vision Model {visionStatus?.installed_vision_models?.length ? `(Installed: ${visionStatus.installed_vision_models.join(", ")})` : ""}</label>
                  <input value={settings.local_vision_model} onChange={(e) => setSettings({ ...settings, local_vision_model: e.target.value })} />
                </div>
                <div className="field">
                  <label>Cloud Endpoint</label>
                  <input value={settings.cloud_endpoint} onChange={(e) => setSettings({ ...settings, cloud_endpoint: e.target.value })} />
                </div>
                <div className="field">
                  <label>Cloud API Key (stored in Windows Credential Manager)</label>
                  <input type="password" placeholder={settings.cloud_api_key_set ? "Configured (leave blank to keep)" : "Enter API key"} value={cloudKeyInput} onChange={(e) => setCloudKeyInput(e.target.value)} />
                </div>
                <div className="field">
                  <label>Cloud Model</label>
                  <input value={settings.cloud_model} onChange={(e) => setSettings({ ...settings, cloud_model: e.target.value })} />
                </div>
                <label><input type="checkbox" checked={settings.require_confirmation} onChange={(e) => setSettings({ ...settings, require_confirmation: e.target.checked })} /> Require confirmation for input & sensitive actions</label>
                <label><input type="checkbox" checked={settings.allow_cloud_screenshots} onChange={(e) => setSettings({ ...settings, allow_cloud_screenshots: e.target.checked })} /> Allow sending screenshots to cloud provider</label>
                <div style={{ display: "flex", gap: 8 }}>
                  <button className="btn" onClick={() => void testProvider("local")}>Test Local</button>
                  <button className="btn" onClick={() => void testProvider("cloud")}>Test Cloud</button>
                </div>
                {testMsg && <div className="muted">{testMsg}</div>}
              </>
            )}

            <div className="card" style={{ marginTop: 8, display: "flex", flexDirection: "column", gap: 6 }}>
              <div className="row-between">
                <strong>About &amp; Updates</strong>
                <span className="badge">v{appInfo?.version || updateStatus?.currentVersion || "1.0.0"}</span>
              </div>
              <div className="row-between" style={{ fontSize: 12 }}>
                <span className="muted">Backend Status</span>
                <span style={{ color: connected ? "var(--ok)" : "var(--danger)" }}>
                  {connected ? "Connected" : startupStatus?.phase || "Offline"}
                  {appInfo ? (appInfo.backendManaged ? " (Bundled)" : " (Dev)") : ""}
                </span>
              </div>
              <div className="row-between" style={{ fontSize: 12 }}>
                <span className="muted">Ollama Status</span>
                <span style={{ color: visionStatus?.ollama_connected ? "var(--ok)" : "var(--muted)" }}>
                  {visionStatus ? (visionStatus.ollama_connected ? "Connected" : "Offline") : "Unknown"}
                </span>
              </div>
              <div className="row-between" style={{ fontSize: 12 }}>
                <span className="muted">Active Models</span>
                <span>
                  Text: {visionStatus?.text_model.model || settings?.local_model || "n/a"} · Vision:{" "}
                  {visionStatus?.vision_model.model || settings?.local_vision_model || "n/a"}
                </span>
              </div>
              <div className="row-between" style={{ fontSize: 12 }}>
                <span className="muted">Update Status</span>
                <span>
                  {updateStatus
                    ? updateStatus.availableVersion
                      ? `${updateStatus.phase} (v${updateStatus.availableVersion})`
                      : updateStatus.phase
                    : "idle"}
                </span>
              </div>
              {updateStatus?.phase === "downloading" && (
                <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <div style={{ height: 6, background: "var(--border)", borderRadius: 4, overflow: "hidden" }}>
                    <div style={{ width: `${updateStatus.progressPercent}%`, height: "100%", background: "#38bdf8" }} />
                  </div>
                  <div className="muted" style={{ fontSize: 11 }}>{updateStatus.progressPercent}% downloaded</div>
                </div>
              )}
              {updateStatus?.message && (
                <div className="muted" style={{ fontSize: 11, color: updateStatus.phase === "error" || updateStatus.phase === "deferred" ? "var(--warn)" : undefined }}>
                  {updateStatus.message}
                </div>
              )}
              <div className="muted" style={{ fontSize: 11 }}>
                Last update result: {updateStatus?.lastResult || "Not checked yet"}
              </div>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginTop: 4 }}>
                <button
                  className="btn"
                  disabled={updateActionBusy || !window.skydiveAPI?.checkForUpdates || updateStatus?.phase === "checking" || updateStatus?.phase === "downloading"}
                  onClick={async () => {
                    if (!window.skydiveAPI?.checkForUpdates) return;
                    setUpdateActionBusy(true);
                    try {
                      const next = await window.skydiveAPI.checkForUpdates();
                      if (next) setUpdateStatus(next);
                    } finally {
                      setUpdateActionBusy(false);
                    }
                  }}
                >
                  Check for Updates
                </button>
                {updateStatus?.phase === "available" && window.skydiveAPI?.downloadUpdate && (
                  <button
                    className="btn primary"
                    disabled={updateActionBusy}
                    onClick={async () => {
                      setUpdateActionBusy(true);
                      try {
                        const next = await window.skydiveAPI?.downloadUpdate?.();
                        if (next) setUpdateStatus(next);
                      } finally {
                        setUpdateActionBusy(false);
                      }
                    }}
                  >
                    Download v{updateStatus.availableVersion}
                  </button>
                )}
                {(updateStatus?.phase === "downloaded" || updateStatus?.phase === "deferred") && window.skydiveAPI?.installUpdate && (
                  <button
                    className="btn primary"
                    disabled={updateActionBusy}
                    onClick={async () => {
                      setUpdateActionBusy(true);
                      try {
                        const res = await window.skydiveAPI?.installUpdate?.();
                        if (res?.status) setUpdateStatus(res.status);
                      } finally {
                        setUpdateActionBusy(false);
                      }
                    }}
                  >
                    Restart to Install
                  </button>
                )}
              </div>
            </div>

            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
              <button className="btn" onClick={() => setShowSettings(false)}>Cancel</button>
              {settings && <button className="btn primary" onClick={() => void saveSettings()}>Save Settings</button>}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
