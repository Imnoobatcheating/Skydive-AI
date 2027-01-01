import type { AppSettings, AuditItem, AutonomyProgress, AutonomyStatus, Conversation, GoalBudget, GoalItem, Message, TaskItem } from "./types";

let BASE_URL = "http://127.0.0.1:8765";
let API_TOKEN = "";

export async function initApiConfig() {
  if (window.skydiveAPI) {
    const cfg = await window.skydiveAPI.getConfig();
    if (cfg.backendUrl) BASE_URL = cfg.backendUrl;
    if (cfg.apiToken) API_TOKEN = cfg.apiToken;
  }
}

export function setApiToken(token: string) {
  API_TOKEN = token;
}

async function req<T>(path: string, options: RequestInit = {}): Promise<T> {
  const res = await fetch(`${BASE_URL}${path}`, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      "X-Skydive-Token": API_TOKEN,
      ...(options.headers || {}),
    },
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () =>
    req<{
      ok: boolean;
      emergency_stopped: boolean;
      mode: string;
      execution_mode: "normal" | "turbo";
      active_task_id: string | null;
      active_window: { title: string };
    }>("/health"),
  setExecutionMode: (execution_mode: "normal" | "turbo") =>
    req<{ ok: boolean; execution_mode: "normal" | "turbo" }>("/api/execution-mode", {
      method: "PUT",
      body: JSON.stringify({ execution_mode }),
    }),
  getSettings: () => req<AppSettings>("/api/settings"),
  updateSettings: (settings: AppSettings, cloud_api_key?: string) =>
    req<AppSettings>("/api/settings", {
      method: "PUT",
      body: JSON.stringify({ settings, cloud_api_key }),
    }),
  testProvider: (provider: "cloud" | "local", endpoint?: string, api_key?: string, model?: string) =>
    req<{ ok: boolean; message: string; models?: string[] }>("/api/providers/test", {
      method: "POST",
      body: JSON.stringify({ provider, endpoint, api_key, model }),
    }),
  captureScreen: () =>
    req<{ ok: boolean; image_base64: string; width: number; height: number; captured_at: number; active_window: { title: string } }>(
      "/api/screen/capture"
    ),
  observeVision: () =>
    req<{
      observation_id: string;
      active_window: { title: string };
      dialogs: string[];
      menus_open: string[];
      focused_text: string;
      perception_sources: string[];
      elements: Array<{
        id: string;
        name: string;
        control_type: string;
        source: string;
        confidence: number;
        visible: boolean;
        enabled: boolean;
        norm_x: number;
        norm_y: number;
        norm_width: number;
        norm_height: number;
      }>;
    }>("/api/vision/observe"),
  getVisionStatus: () =>
    req<{
      ollama_connected: boolean;
      installed_models: string[];
      installed_vision_models: string[];
      text_model: { provider: string; model: string; supports_vision: boolean };
      vision_model: { provider: string; model: string; supports_vision: boolean; available: boolean; message: string; recommended_local: string };
      ocr: { available: boolean; executable_path: string | null; languages: string[]; vietnamese_supported: boolean; setup_instructions: string };
      uia: { available: boolean };
      last_observation_at: number;
      perception_sources: string[];
      vision_latency_ms: number;
      last_analysis: string;
      last_vision_error: string;
    }>("/api/vision/status"),
  analyzeScreen: () =>
    req<{
      ok: boolean;
      error: string;
      perception_sources: string[];
      vision_latency_ms: number;
      observation: {
        active_window: { title: string };
        vision_summary: string;
        vision_model: string;
        elements: Array<{
          id: string;
          name: string;
          control_type: string;
          source: string;
          confidence: number;
          norm_x: number;
          norm_y: number;
          norm_width: number;
          norm_height: number;
        }>;
      };
    }>("/api/vision/analyze?include_ocr=true", { method: "POST" }),
  listConversations: () => req<Conversation[]>("/api/conversations"),
  createConversation: () => req<Conversation>("/api/conversations", { method: "POST" }),
  getMessages: (id: string) => req<Message[]>(`/api/conversations/${id}/messages`),
  chat: (payload: { conversation_id?: string; message: string; use_vision: boolean; execute_plan: boolean }) =>
    req<{
      conversation_id: string;
      reply: string;
      task?: TaskItem;
      execution?: {
        status: string;
        message?: string;
        approval?: { step_index: number; action: { description: string; action_type: string; risk_level: string }; reason: string };
      };
      error?: string;
    }>("/api/chat", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  listTasks: () => req<TaskItem[]>("/api/tasks"),
  listGoals: () => req<GoalItem[]>("/api/goals"),
  createGoal: (goal: string, auto_run = true, budget?: Partial<GoalBudget>) =>
    req<GoalItem>("/api/goals", {
      method: "POST",
      body: JSON.stringify({ goal, auto_run, budget }),
    }),
  getGoal: (id: string) => req<GoalItem>(`/api/goals/${id}`),
  runGoal: (id: string) => req<GoalItem>(`/api/goals/${id}/run`, { method: "POST" }),
  approveGoal: (id: string, approved: boolean) =>
    req<GoalItem>(`/api/goals/${id}/approve`, {
      method: "POST",
      body: JSON.stringify({ approved }),
    }),
  pauseGoal: (id: string) => req<GoalItem>(`/api/goals/${id}/pause`, { method: "POST" }),
  resumeGoal: (id: string) => req<GoalItem>(`/api/goals/${id}/resume`, { method: "POST" }),
  cancelGoal: (id: string) => req<GoalItem>(`/api/goals/${id}/cancel`, { method: "POST" }),
  getAutonomyStatus: () => req<AutonomyStatus>("/api/autonomy/status"),
  startAutonomy: (goal: string, auto_run = true, budget?: Partial<GoalBudget>) =>
    req<AutonomyProgress>("/api/autonomy/start", {
      method: "POST",
      body: JSON.stringify({ goal, auto_run, budget }),
    }),
  getAutonomyProgress: (id: string) => req<AutonomyProgress>(`/api/autonomy/tasks/${id}/progress`),
  approveAutonomy: (payload: {
    goal_id: string;
    approved: boolean;
    approval_id?: string;
    action_type?: string;
    target_resource?: string;
  }) =>
    req<AutonomyProgress>("/api/autonomy/approve", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  listResumableTasks: () => req<TaskItem[]>("/api/tasks/resumable"),
  getTaskCheckpoints: (id: string) =>
    req<Array<{ id: string; step_index: number; agent_state: string; execution_mode: string; completed_steps: number[]; reason: string; created_at: number }>>(
      `/api/tasks/${id}/checkpoints`
    ),
  safeResumeTask: (id: string) =>
    req<{
      status: string;
      state?: string;
      message?: string;
      verification?: { verified: boolean; confidence: number; verification_method: string; expected_state: string; observed_state: string; reason: string };
      recovery?: { recovered: boolean; strategy?: string; reason: string } | null;
      approval?: { step_index: number; action: { description: string; action_type: string; risk_level: string }; reason: string };
    }>(`/api/tasks/${id}/resume-safe`, { method: "POST" }),
  getResourceStatus: () =>
    req<{
      max_concurrency: number;
      active_model: string | null;
      last_model: string | null;
      total_inferences: number;
      last_latency_ms: number;
      free_ram_gb: number;
      memory_pressure: boolean;
    }>("/api/resources/status"),
  getDesktopStatus: () =>
    req<{
      observation_id: string;
      timestamp: number;
      foreground_app: string;
      active_window: { hwnd: number; title: string; process_name: string; app_type: string; responsive: boolean } | null;
      visible_window_count: number;
      minimized_count: number;
      same_app_window_count: number;
      active_dialog_count: number;
      uia_controls_count: number;
      menus_open: string[];
      perception_sources: string[];
      responsive: boolean;
      confidence: number;
      last_change: { change_type: string; summary: string; timestamp: number } | null;
    }>("/api/desktop/status"),
  refreshDesktop: () => req<{ observation_id: string }>("/api/desktop/observe?include_uia=true&force=true"),
  stepTask: (id: string) =>
    req<{
      status: string;
      message?: string;
      verification?: { verified: boolean; confidence: number; verification_method: string; expected_state: string; observed_state: string; reason: string };
      recovery?: { recovered: boolean; strategy?: string; reason: string } | null;
      approval?: { step_index: number; action: { description: string; action_type: string; risk_level: string }; reason: string };
    }>(`/api/tasks/${id}/step`, { method: "POST" }),
  runTask: (id: string) =>
    req<{
      status: string;
      state?: string;
      message?: string;
      verification?: { verified: boolean; confidence: number; verification_method: string; expected_state: string; observed_state: string; reason: string };
      recovery?: { recovered: boolean; strategy?: string; reason: string } | null;
      approval?: { step_index: number; action: { description: string; action_type: string; risk_level: string }; reason: string };
    }>(`/api/tasks/${id}/run`, { method: "POST" }),
  runTaskHybrid: (id: string) =>
    req<{
      status: string;
      state?: string;
      message?: string;
      verification?: { verified: boolean; confidence: number; verification_method: string; expected_state: string; observed_state: string; reason: string };
      recovery?: { recovered: boolean; strategy?: string; reason: string } | null;
      approval?: { step_index: number; action: { description: string; action_type: string; risk_level: string }; reason: string };
    }>(`/api/tasks/${id}/run-hybrid`, { method: "POST" }),
  getAgentStatus: () =>
    req<{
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
    }>("/api/agent/status"),
  pauseTask: (id: string) => req<{ ok: boolean }>(`/api/tasks/${id}/pause`, { method: "POST" }),
  resumeTask: (id: string) => req<{ ok: boolean }>(`/api/tasks/${id}/resume`, { method: "POST" }),
  approveTask: (id: string, approved: boolean) =>
    req<{ status: string; message?: string }>(`/api/tasks/${id}/approve`, {
      method: "POST",
      body: JSON.stringify({ approved }),
    }),
  cancelTask: (id: string) => req<{ ok: boolean }>(`/api/tasks/${id}/cancel`, { method: "POST" }),
  emergencyStop: () => req<{ ok: boolean; emergency_stopped: boolean }>("/api/emergency-stop", { method: "POST" }),
  resetEmergencyStop: () => req<{ ok: boolean; emergency_stopped: boolean }>("/api/emergency-stop/reset", { method: "POST" }),
  getAudit: () => req<AuditItem[]>("/api/audit"),
  clearMemory: () => req<{ ok: boolean }>("/api/memory/clear", { method: "POST" }),
};
