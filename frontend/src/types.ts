export type OperatingMode = "cloud" | "local" | "hybrid";
export type ExecutionMode = "normal" | "turbo";

export interface AppSettings {
  mode: OperatingMode;
  execution_mode: ExecutionMode;
  cloud_provider: string;
  cloud_endpoint: string;
  cloud_model: string;
  cloud_vision_model: string;
  cloud_api_key_set: boolean;
  ollama_endpoint: string;
  local_model: string;
  local_vision_model: string;
  text_provider: "cloud" | "local";
  vision_provider: "cloud" | "local";
  allow_cloud_screenshots: boolean;
  screenshot_interval_sec: number;
  max_task_steps: number;
  require_confirmation: boolean;
  desktop_automation_enabled: boolean;
  ocr_enabled: boolean;
  voice_enabled: boolean;
  tts_enabled: boolean;
  emergency_hotkey: string;
  theme: string;
  startup_launch: boolean;
}

export interface Message {
  id: string;
  conversation_id: string;
  role: "user" | "assistant" | "system";
  content: string;
  metadata?: Record<string, unknown>;
  created_at: number;
}

export interface Conversation {
  id: string;
  title: string;
  created_at: number;
  updated_at: number;
}

export interface AgentAction {
  id: string;
  action_type: string;
  params: Record<string, unknown>;
  description: string;
  risk_level: string;
  requires_approval: boolean;
}

export interface TaskItem {
  id: string;
  goal: string;
  status: string;
  current_step: number;
  error: string;
  plan?: {
    goal?: string;
    reasoning?: string;
    steps?: AgentAction[];
  };
  steps?: Array<{
    step_index: number;
    action: AgentAction;
    status: string;
    result: Record<string, unknown>;
  }>;
  updated_at: number;
}

export interface AuditItem {
  id: string;
  event_type: string;
  summary: string;
  created_at: number;
}

export interface GoalProgressItem {
  id: string;
  label: string;
  done: boolean;
  required: boolean;
  evidence: string;
  verification_method: string;
  confidence: number;
  observation_id: string;
}

export interface GoalEvidenceItem {
  predicate_id: string;
  label: string;
  kind: string;
  required: boolean;
  satisfied: boolean;
  evidence: string;
  verification_method: string;
  confidence: number;
  observation_id: string;
  verified_at: number;
}

export interface GoalBudget {
  max_actions: number;
  max_replans: number;
  max_recovery_attempts_per_step: number;
  max_duration_sec: number;
}

export interface GoalItem {
  id: string;
  original_request: string;
  normalized_objective: string;
  execution_mode: ExecutionMode;
  state: string;
  task_id: string | null;
  progress: GoalProgressItem[];
  budget: GoalBudget;
  actions_executed: number;
  replan_attempts: number;
  recovery_attempts: number;
  current_action: { action_type: string; description: string; params?: Record<string, unknown> } | null;
  current_observation: {
    observation_id?: string;
    active_window?: string;
    browser_url?: string;
    control_counts?: Record<string, number>;
    perception_sources?: string[];
    uia_elements_count?: number;
  } | null;
  pending_approval?: {
    step_index: number;
    action: { description: string; action_type: string; risk_level: string };
    reason: string;
  } | null;
  evidence: GoalEvidenceItem[];
  error: string;
  stop_reason: string;
  resumable: boolean;
  created_at: number;
  updated_at: number;
}

export interface BoundApprovalItem {
  approval_id: string;
  task_id: string;
  goal_id?: string | null;
  stage_id: string;
  action_type: string;
  target_application: string;
  target_resource: string;
  description: string;
  autonomy_level: string;
  risk_level: string;
  reversible: boolean;
  expected_consequence: string;
  reason: string;
  created_at: number;
}

export interface AutonomyProgress {
  ok: boolean;
  goal_id: string;
  objective: string;
  state: string;
  execution_mode: ExecutionMode;
  strategy: string;
  verified_required_count: number;
  total_required_count: number;
  remaining_work: string[];
  actions_executed: number;
  replan_attempts: number;
  recovery_attempts: number;
  bound_approval: BoundApprovalItem | null;
  sources: string[];
  files_modified: string[];
  error: string;
  stop_reason: string;
  resumable: boolean;
  research_report?: {
    query: string;
    generated_summary: string;
    observed_facts: Array<{ title: string; source_url: string; result_type: string; relevance_score: number }>;
  } | null;
  final_report?: {
    completed: boolean;
    verified_outcomes: string[];
    sources: string[];
    files_modified: string[];
    remaining_work: string[];
    failure_detail: string;
  } | null;
}

export interface AutonomyStatus {
  active_goal_id: string | null;
  latest_goal_id: string | null;
  emergency_stopped: boolean;
  execution_mode: ExecutionMode;
  current_application: string;
  active_browser_tab: string;
  browser_cdp_connected: boolean;
  goal_summary: AutonomyProgress | null;
}

export interface StartupStatus {
  phase: "starting" | "ready" | "error" | "crashed" | "stopped";
  message: string;
  backendUrl: string;
  managed: boolean;
  pid: number | null;
  dataDir: string;
  recentLogs: string[];
}

export interface UpdateStatus {
  phase:
    | "idle"
    | "checking"
    | "available"
    | "not-available"
    | "downloading"
    | "downloaded"
    | "deferred"
    | "installing"
    | "error";
  provider?: "github" | "generic" | "disabled" | "invalid";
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

export interface AppInfo {
  version: string;
  isPackaged: boolean;
  platform: string;
  arch: string;
  dataDir: string;
  backendManaged: boolean;
  startup: StartupStatus | null;
  update: UpdateStatus | null;
}

declare global {
  interface Window {
    skydiveAPI?: {
      getConfig: () => Promise<{ backendUrl: string; apiToken: string }>;
      getAppInfo?: () => Promise<AppInfo>;
      getStartupStatus?: () => Promise<StartupStatus | null>;
      getUpdateStatus?: () => Promise<UpdateStatus | null>;
      checkForUpdates?: () => Promise<UpdateStatus | null>;
      downloadUpdate?: () => Promise<UpdateStatus | null>;
      installUpdate?: () => Promise<{ ok: boolean; deferred: boolean; message: string; status: UpdateStatus } | null>;
      onEmergencyStop: (cb: () => void) => () => void;
      onStartupStatus?: (cb: (status: StartupStatus) => void) => () => void;
      onUpdateStatus?: (cb: (status: UpdateStatus) => void) => () => void;
    };
  }
}
