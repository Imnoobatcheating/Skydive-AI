from __future__ import annotations
from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class OperatingMode(str, Enum):
    CLOUD = "cloud"
    LOCAL = "local"
    HYBRID = "hybrid"


class ExecutionMode(str, Enum):
    NORMAL = "normal"
    TURBO = "turbo"


class AgentState(str, Enum):
    IDLE = "idle"
    PLANNING = "planning"
    OBSERVING = "observing"
    WAITING_FOR_APPROVAL = "waiting_for_approval"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    RECOVERING = "recovering"
    REPLANNING = "replanning"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskBoundaries(BaseModel):
    max_duration_sec: float = 90.0
    max_actions: int = 15
    max_replan_attempts: int = 2
    max_recovery_attempts_per_step: int = 2
    cancellation_timeout_sec: float = 5.0


class ActionType(str, Enum):
    OPEN_APP = "open_app"
    OPEN_URL = "open_url"
    CLICK_ELEMENT = "click_element"
    MOVE_MOUSE = "move_mouse"
    CLICK = "click"
    RIGHT_CLICK = "right_click"
    DOUBLE_CLICK = "double_click"
    TYPE_TEXT = "type_text"
    PRESS_KEY = "press_key"
    HOTKEY = "hotkey"
    SCROLL = "scroll"
    DRAG_DROP = "drag_drop"
    FOCUS_WINDOW = "focus_window"
    WAIT = "wait"
    SCREENSHOT = "screenshot"
    FINISH = "finish"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    BLOCKED = "blocked"


class AgentAction(BaseModel):
    id: str = Field(default_factory=lambda: "act")
    action_type: ActionType
    params: dict[str, Any] = Field(default_factory=dict)
    description: str = ""
    expected_result: str = ""
    expected_control_delta: Optional[dict[str, Any]] = None
    depends_on: list[str] = Field(default_factory=list)
    confidence: float = 1.0
    max_retries: int = 1
    risk_level: RiskLevel = RiskLevel.LOW
    requires_approval: bool = False


class GoalPredicate(BaseModel):
    expected_url_contains: str = ""
    expected_control_counts: dict[str, int] = Field(default_factory=dict)
    description: str = ""


class GoalState(str, Enum):
    IDLE = "idle"
    ANALYZING = "analyzing"
    PLANNING = "planning"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    RECOVERING = "recovering"
    REPLANNING = "replanning"
    WAITING_FOR_APPROVAL = "waiting_for_approval"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


class GoalPredicateType(str, Enum):
    WINDOW_VISIBLE = "window_visible"
    BROWSER_URL = "browser_url"
    UIA_ELEMENT_EXISTS = "uia_element_exists"
    UIA_ELEMENT_COUNT = "uia_element_count"
    TEXT_READBACK = "text_readback"
    STATE_TRANSITION = "state_transition"


class GoalPredicateItem(BaseModel):
    id: str = Field(default_factory=lambda: "pred")
    kind: GoalPredicateType
    label: str
    params: dict[str, Any] = Field(default_factory=dict)
    required_for_completion: bool = True
    satisfied: bool = False
    evidence: str = ""
    verification_method: str = ""
    confidence: float = 0.0
    verified_at: float = 0.0
    observation_id: str = ""


class GoalBudget(BaseModel):
    max_actions: int = Field(default=30, ge=1, le=100)
    max_replans: int = Field(default=5, ge=0, le=20)
    max_recovery_attempts_per_step: int = Field(default=2, ge=0, le=5)
    max_duration_sec: float = Field(default=300.0, ge=5.0, le=1800.0)


class GoalCreateRequest(BaseModel):
    goal: str
    budget: Optional[GoalBudget] = None
    predicates: Optional[list[GoalPredicateItem]] = None
    auto_run: bool = False


class GoalRecord(BaseModel):
    id: str
    original_request: str
    normalized_objective: str
    execution_mode: ExecutionMode = ExecutionMode.NORMAL
    state: GoalState = GoalState.IDLE
    task_id: Optional[str] = None
    predicates: list[GoalPredicateItem] = Field(default_factory=list)
    progress: list[dict[str, Any]] = Field(default_factory=list)
    budget: GoalBudget = Field(default_factory=GoalBudget)
    actions_executed: int = 0
    replan_attempts: int = 0
    recovery_attempts: int = 0
    current_action: Optional[dict[str, Any]] = None
    current_observation: Optional[dict[str, Any]] = None
    pending_approval: Optional[dict[str, Any]] = None
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    error: str = ""
    stop_reason: str = ""
    resumable: bool = False
    created_at: float = 0.0
    updated_at: float = 0.0


class UIElement(BaseModel):
    id: str = ""
    observation_id: str = ""
    hwnd: int = 0
    process_name: str = ""
    name: str
    element_type: str = "window"
    control_type: str = "Window"
    description: str = ""
    value: str = ""
    source: Literal["uia", "window_api", "ocr", "vision_model", "visual_guess"] = "window_api"
    confidence: float = 0.95
    visible: bool = True
    enabled: bool = True
    is_password: Optional[bool] = None
    x: int = 0
    y: int = 0
    width: int = 0
    height: int = 0
    norm_x: float = 0.0
    norm_y: float = 0.0
    norm_width: float = 0.0
    norm_height: float = 0.0


class VisualObservation(BaseModel):
    observation_id: str = ""
    captured_at: float = 0.0
    width: int = 0
    height: int = 0
    image_hash: str = ""
    screen_changed: bool = False
    active_window: dict[str, Any] = Field(default_factory=dict)
    visible_windows: list[dict[str, Any]] = Field(default_factory=list)
    elements: list[UIElement] = Field(default_factory=list)
    dialogs: list[str] = Field(default_factory=list)
    menus_open: list[str] = Field(default_factory=list)
    browser_url: str = ""
    control_counts: dict[str, int] = Field(default_factory=dict)
    focused_text: str = ""
    ocr_text: str = ""
    ocr_available: bool = False
    vision_summary: str = ""
    vision_provider: str = ""
    vision_model: str = ""
    vision_latency_ms: int = 0
    vision_error: str = ""
    perception_sources: list[str] = Field(default_factory=list)


class StepVerification(BaseModel):
    verified: bool
    confidence: float = 1.0
    expected_state: str = ""
    observed_state: str = ""
    verification_method: str = ""
    reason: str = ""
    needs_user_help: bool = False


class ExecutionPlan(BaseModel):
    goal: str
    reasoning: str = ""
    stop_condition: str = ""
    steps: list[AgentAction] = Field(default_factory=list)


class AgentRuntimeStatus(BaseModel):
    task_id: Optional[str] = None
    goal: str = ""
    state: AgentState = AgentState.IDLE
    current_step: int = 0
    total_steps: int = 0
    execution_mode: ExecutionMode = ExecutionMode.NORMAL
    active_model: str = ""
    perception_sources: list[str] = Field(default_factory=list)
    last_verification: Optional[dict[str, Any]] = None
    recovery_attempts: int = 0
    replan_attempts: int = 0
    awaiting_approval: bool = False
    error: str = ""


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    INTERRUPTED = "interrupted"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class FailureCategory(str, Enum):
    ELEMENT_NOT_FOUND = "element_not_found"
    STALE_ELEMENT = "stale_element"
    WINDOW_CHANGED = "window_changed"
    TIMEOUT = "timeout"
    VERIFICATION_FAILED = "verification_failed"
    APPLICATION_NOT_RESPONDING = "application_not_responding"
    MODEL_UNAVAILABLE = "model_unavailable"
    RESOURCE_PRESSURE = "resource_pressure"
    POLICY_DENIED = "policy_denied"
    USER_CANCELLED = "user_cancelled"
    UNKNOWN_ERROR = "unknown_error"


class AppSettings(BaseModel):
    mode: OperatingMode = OperatingMode.LOCAL
    execution_mode: ExecutionMode = ExecutionMode.NORMAL
    cloud_provider: str = "openai_compatible"
    cloud_endpoint: str = "https://api.openai.com/v1"
    cloud_model: str = "gpt-4o-mini"
    cloud_vision_model: str = "gpt-4o-mini"
    cloud_api_key_set: bool = False
    ollama_endpoint: str = "http://127.0.0.1:11434"
    local_model: str = "qwen2.5:1.5b"
    local_vision_model: str = "moondream"
    text_provider: Literal["cloud", "local"] = "local"
    vision_provider: Literal["cloud", "local"] = "local"
    allow_cloud_screenshots: bool = False
    text_timeout_sec: float = 90.0
    vision_timeout_sec: float = 90.0
    vision_max_width: int = 768
    vision_image_quality: int = 75
    ocr_languages: str = "eng+vie"
    screenshot_interval_sec: float = 2.0
    max_task_steps: int = 15
    require_confirmation: bool = True
    desktop_automation_enabled: bool = True
    ocr_enabled: bool = True
    voice_enabled: bool = False
    tts_enabled: bool = False
    emergency_hotkey: str = "Ctrl+Shift+Escape"
    theme: str = "dark"
    startup_launch: bool = False


class SettingsUpdateRequest(BaseModel):
    settings: AppSettings
    cloud_api_key: Optional[str] = None


class ExecutionModeUpdateRequest(BaseModel):
    execution_mode: ExecutionMode


class ChatRequest(BaseModel):
    conversation_id: Optional[str] = None
    message: str
    use_vision: bool = False
    execute_plan: bool = False


class ApprovalDecisionRequest(BaseModel):
    approved: bool
    note: str = ""


class ProviderTestRequest(BaseModel):
    provider: Literal["cloud", "local"]
    endpoint: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None


class DesktopChange(BaseModel):
    change_type: str
    summary: str
    hwnd: int = 0
    app_name: str = ""
    timestamp: float = 0.0


class WindowInfo(BaseModel):
    hwnd: int
    title: str
    pid: int = 0
    process_name: str = ""
    app_type: str = "desktop_app"
    x: int = 0
    y: int = 0
    width: int = 0
    height: int = 0
    visible: bool = True
    minimized: bool = False
    is_foreground: bool = False
    responsive: bool = True
    is_dialog: bool = False


class DesktopSnapshot(BaseModel):
    observation_id: str = ""
    timestamp: float = 0.0
    active_window: Optional[WindowInfo] = None
    foreground_app: str = ""
    visible_windows: list[WindowInfo] = Field(default_factory=list)
    minimized_count: int = 0
    same_app_windows: list[WindowInfo] = Field(default_factory=list)
    active_dialogs: list[WindowInfo] = Field(default_factory=list)
    uia_controls_count: int = 0
    menus_open: list[str] = Field(default_factory=list)
    perception_sources: list[str] = Field(default_factory=list)
    confidence: float = 0.95
    changes: list[DesktopChange] = Field(default_factory=list)


class VisionAskRequest(BaseModel):
    question: str
    include_ocr: bool = True
    use_vision_model: bool = True


class IntentType(str, Enum):
    OPEN_APPLICATION = "open_application"
    SEARCH_WEB = "search_web"
    FIND_CONTENT = "find_content"
    READ_CONTENT = "read_content"
    NAVIGATE = "navigate"
    FILE_OPERATION = "file_operation"
    DESKTOP_INTERACTION = "desktop_interaction"
    MULTI_STEP_TASK = "multi_step_task"
    UNKNOWN = "unknown"


class TargetCategory(str, Enum):
    DESKTOP_APP = "desktop_app"
    WEBSITE = "website"
    URL = "url"
    FILE = "file"
    FOLDER = "folder"
    BROWSER_TAB = "browser_tab"
    WINDOW = "window"
    UI_ELEMENT = "ui_element"
    SEARCH_QUERY = "search_query"
    TASK_TARGET = "task_target"
    AMBIGUOUS = "ambiguous"


class ResolvedTarget(BaseModel):
    raw_target: str = ""
    category: TargetCategory = TargetCategory.AMBIGUOUS
    canonical_name: str = ""
    resolved_url: str = ""
    browser_app: str = ""
    supported: bool = True
    confidence: float = 0.0
    requires_clarification: bool = False
    reason: str = ""


class ParsedIntent(BaseModel):
    intent_type: IntentType = IntentType.UNKNOWN
    primary_goal: str = ""
    target_application: str = ""
    target_content: str = ""
    resolved_target: Optional[ResolvedTarget] = None
    requested_operation: str = ""
    constraints: list[str] = Field(default_factory=list)
    risk_level: RiskLevel = RiskLevel.LOW
    confidence: float = 0.0
    requires_clarification: bool = False
    clarification_question: str = ""
    reasoning_summary: str = ""
    used_llm: bool = False


class BrowserPresence(BaseModel):
    running: bool = False
    browser_name: str = ""
    window_count: int = 0
    active_window_hwnd: int = 0
    active_window_title: str = ""
    active_url: str = ""
    url_verified: bool = False
    visible_tab_titles: list[str] = Field(default_factory=list)


class WorldStateSnapshot(BaseModel):
    snapshot_id: str = ""
    timestamp: float = 0.0
    max_age_sec: float = 2.0
    stale: bool = False
    active_window: Optional[WindowInfo] = None
    foreground_app: str = ""
    visible_windows: list[WindowInfo] = Field(default_factory=list)
    minimized_windows: list[WindowInfo] = Field(default_factory=list)
    minimized_count: int = 0
    dialogs: list[WindowInfo] = Field(default_factory=list)
    browser: BrowserPresence = Field(default_factory=BrowserPresence)
    uia_controls_count: int = 0
    uia_observation_id: str = ""
    perception_sources: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    changes: list[DesktopChange] = Field(default_factory=list)


class AppReuseDecision(BaseModel):
    decision: Literal[
        "reuse_already_on_target",
        "reuse_navigate_or_interact",
        "launch_app",
        "no_app_needed",
    ] = "no_app_needed"
    target_app: str = ""
    reuse_existing: bool = False
    existing_hwnd: int = 0
    existing_title: str = ""
    needs_navigation: bool = False
    already_on_target: bool = False
    reason: str = ""


class IntentAnalyzeRequest(BaseModel):
    request: str
    use_llm_fallback: bool = False


class StrategyType(str, Enum):
    REUSE_EXISTING_APP = "reuse_existing_app"
    OPEN_APPLICATION = "open_application"
    NAVIGATE_TO_TARGET = "navigate_to_target"
    SEARCH_AND_INSPECT = "search_and_inspect"
    READ_AND_EXTRACT = "read_and_extract"
    MULTI_STAGE_WORKFLOW = "multi_stage_workflow"
    ASK_FOR_CLARIFICATION = "ask_for_clarification"
    STOP_UNSAFE = "stop_unsafe"


class StageStatus(str, Enum):
    PENDING = "pending"
    SATISFIED = "satisfied"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"


class PlanStage(BaseModel):
    stage_id: str
    description: str
    intent_type: IntentType = IntentType.UNKNOWN
    target_application: str = ""
    action_type: Optional[ActionType] = None
    action_params: dict[str, Any] = Field(default_factory=dict)
    dependencies: list[str] = Field(default_factory=list)
    expected_result: str = ""
    verification_requirements: list[str] = Field(default_factory=list)
    risk_level: RiskLevel = RiskLevel.LOW
    complexity: Literal["low", "medium", "high"] = "low"
    status: StageStatus = StageStatus.PENDING
    capability_limitation: str = ""


class StrategyDecision(BaseModel):
    strategy: StrategyType
    reason: str = ""
    reuse_decision: Optional[AppReuseDecision] = None
    safe_to_execute: bool = True
    requires_clarification: bool = False


class AdaptivePlan(BaseModel):
    goal_id: str
    intent: ParsedIntent
    objective: str
    stages: list[PlanStage] = Field(default_factory=list)
    strategy: StrategyType = StrategyType.ASK_FOR_CLARIFICATION
    strategy_reason: str = ""
    constraints: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    requires_clarification: bool = False
    created_at: float = 0.0


class BrowserElement(BaseModel):
    element_id: str
    backend_node_id: Optional[int] = None
    tag: str = ""
    role: str = ""
    accessible_name: str = ""
    placeholder: str = ""
    text: str = ""
    href: str = ""
    input_type: str = ""
    visible: bool = True
    enabled: bool = True
    bounds: dict[str, int] = Field(default_factory=dict)
    source: Literal["cdp_dom", "cdp_ax", "uia", "vision"] = "cdp_dom"
    confidence: float = 0.95


class BrowserObservation(BaseModel):
    observation_id: str = ""
    browser: str = "chrome"
    tab_id: str = ""
    page_title: str = ""
    page_url: str = ""
    url_verified: bool = False
    document_ready_state: str = "unknown"
    observed_at: float = 0.0
    is_fresh: bool = True
    source: Literal["cdp", "uia", "vision", "hybrid"] = "cdp"
    elements: list[BrowserElement] = Field(default_factory=list)
    links: list[dict[str, str]] = Field(default_factory=list)
    text_blocks: list[str] = Field(default_factory=list)
    accessibility_summary: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    warnings: list[str] = Field(default_factory=list)


class SearchResultItem(BaseModel):
    position: int
    title: str
    description: str = ""
    url: str = ""
    source_channel: str = ""
    result_type: Literal["video", "channel", "playlist", "ad", "web", "unknown"] = "web"
    evidence_source: str = "cdp"
    confidence: float = 0.9
    relevance_score: float = 0.0
    ranking_explanation: str = ""


class SemanticCandidate(BaseModel):
    element: BrowserElement
    score: float
    evidence: list[str] = Field(default_factory=list)


class SemanticRankResult(BaseModel):
    query: str
    candidates: list[SemanticCandidate] = Field(default_factory=list)
    ambiguous: bool = False
    recommended: Optional[BrowserElement] = None
    reason: str = ""


class BrowserConnectRequest(BaseModel):
    endpoint: str
    tab_id: Optional[str] = None


class BrowserSearchRequest(BaseModel):
    query: str
    platform: Literal["youtube", "web"] = "youtube"
    max_results: int = Field(default=10, ge=1, le=20)


class BrowserInspectRequest(BaseModel):
    query: Optional[str] = None
    include_vision_fallback: bool = False


class AutonomyLevel(str, Enum):
    ROUTINE = "level_1_routine"
    SIGNIFICANT = "level_2_significant"
    SENSITIVE = "level_3_sensitive"
    PROHIBITED = "level_4_prohibited"


class AutonomyPolicyDecision(BaseModel):
    level: AutonomyLevel
    policy_decision: Literal["auto", "require_approval", "deny"]
    risk_level: RiskLevel
    reversible: bool = True
    requires_approval: bool = False
    reason: str = ""
    target_summary: str = ""
    expected_consequence: str = ""


class BoundApprovalRequest(BaseModel):
    approval_id: str
    task_id: str
    goal_id: Optional[str] = None
    stage_id: str = ""
    action_type: str
    target_application: str = ""
    target_resource: str = ""
    description: str = ""
    autonomy_level: AutonomyLevel = AutonomyLevel.SIGNIFICANT
    risk_level: RiskLevel = RiskLevel.MEDIUM
    reversible: bool = True
    expected_consequence: str = ""
    reason: str = ""
    created_at: float = 0.0


class ResearchEvidenceItem(BaseModel):
    source_url: str = ""
    page_title: str = ""
    title: str
    description: str = ""
    source_channel: str = ""
    result_type: str = "web"
    observed_at: float = 0.0
    evidence_source: str = "cdp"
    confidence: float = 0.0
    relevance_score: float = 0.0
    ranking_explanation: str = ""
    warnings: list[str] = Field(default_factory=list)


class ResearchReport(BaseModel):
    query: str
    observed_facts: list[ResearchEvidenceItem] = Field(default_factory=list)
    generated_summary: str = ""
    source_urls: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    created_at: float = 0.0


class AutonomyStartRequest(BaseModel):
    goal: str
    budget: Optional[GoalBudget] = None
    auto_run: bool = True


class AutonomyTaskActionRequest(BaseModel):
    goal_id: str


class BoundApprovalDecisionRequest(BaseModel):
    goal_id: str
    approved: bool
    approval_id: Optional[str] = None
    action_type: Optional[str] = None
    target_resource: Optional[str] = None
    note: str = ""
