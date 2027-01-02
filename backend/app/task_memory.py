from __future__ import annotations
import re
import threading
import time
from typing import Any, Optional, Union
from pydantic import BaseModel, Field
from .controller import normalize_url
from .interaction_contracts import AppContextState, UnifiedObservation
from .schemas import AdaptivePlan, AppReuseDecision, ParsedIntent

_SENSITIVE_KEY_TOKENS = (
    "password", "passwd", "pwd", "passphrase", "secret", "token", "api_key", "apikey",
    "authorization", "cookie", "credential", "otp", "pin", "cvv", "cvc",
    "mật khẩu", "mat_khau", "image_base64", "screenshot_base64", "raw_screenshot", "base64", "ui_dump",
)

_SENSITIVE_INLINE_RE = re.compile(
    r"(?i)\b(password|passwd|pwd|token|secret|otp|pin|cvv|api[_-]?key|authorization|bearer|mật\s*khẩu)\s*([:=]\s*\S+|\s+[A-Za-z0-9._-]{4,})"
)


def _redact_sensitive_text(text: str, max_len: int = 300) -> str:
    """Scrub inline credential/token/OTP patterns from context strings before storing."""
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return ""
    scrubbed = _SENSITIVE_INLINE_RE.sub(r"\1=[REDACTED]", cleaned)
    return scrubbed[:max_len]


def _sanitize_memory_value(obj: Any) -> Any:
    """Recursively strip sensitive credentials and screenshot base64 across nested dicts and lists."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if any(tok in kl for tok in _SENSITIVE_KEY_TOKENS):
                continue
            out[k] = _sanitize_memory_value(v)
        return out
    if isinstance(obj, list):
        return [_sanitize_memory_value(item) for item in obj]
    if isinstance(obj, str):
        return _redact_sensitive_text(obj, max_len=500)
    return obj


class TaskMemoryRecord(BaseModel):
    task_id: str
    user_goal: str
    intent: Optional[ParsedIntent] = None
    active_application: str = ""
    visited_applications: list[str] = Field(default_factory=list)
    app_contexts: dict[str, AppContextState] = Field(default_factory=dict)
    pending_next_action: str = ""
    reuse_decision: Optional[AppReuseDecision] = None
    selected_strategy: str = ""
    plan_stages: list[dict[str, Any]] = Field(default_factory=list)
    failure_classifications: list[str] = Field(default_factory=list)
    verified_urls: list[str] = Field(default_factory=list)
    completed_steps: list[dict[str, Any]] = Field(default_factory=list)
    failed_steps: list[dict[str, Any]] = Field(default_factory=list)
    replan_notes: list[str] = Field(default_factory=list)
    created_at: float = 0.0
    updated_at: float = 0.0


class TaskMemoryStore:
    """Strictly task-scoped working memory (isolated per task_id; never stores secrets or screenshot base64)."""

    MAX_RECORDS = 200

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: dict[str, TaskMemoryRecord] = {}

    def create(
        self,
        task_id: str,
        user_goal: str,
        intent: Optional[ParsedIntent] = None,
        active_application: str = "",
        reuse_decision: Optional[AppReuseDecision] = None,
    ) -> TaskMemoryRecord:
        now = time.time()
        rec = TaskMemoryRecord(
            task_id=task_id,
            user_goal=user_goal,
            intent=intent.model_copy(deep=True) if intent is not None else None,
            active_application=active_application,
            reuse_decision=reuse_decision.model_copy(deep=True) if reuse_decision is not None else None,
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            if len(self._records) >= self.MAX_RECORDS and task_id not in self._records:
                oldest_id = min(self._records, key=lambda k: self._records[k].updated_at)
                self._records.pop(oldest_id, None)
            self._records[task_id] = rec
        return rec.model_copy(deep=True)

    def get(self, task_id: str) -> Optional[TaskMemoryRecord]:
        with self._lock:
            rec = self._records.get(task_id)
            return rec.model_copy(deep=True) if rec else None

    def set_context(
        self,
        task_id: str,
        *,
        intent: Optional[ParsedIntent] = None,
        active_application: Optional[str] = None,
        reuse_decision: Optional[AppReuseDecision] = None,
    ) -> None:
        with self._lock:
            rec = self._records.get(task_id)
            if not rec:
                return
            if intent is not None:
                rec.intent = intent.model_copy(deep=True)
            if active_application is not None:
                rec.active_application = active_application
            if reuse_decision is not None:
                rec.reuse_decision = reuse_decision.model_copy(deep=True)
            rec.updated_at = time.time()

    def record_verified_url(self, task_id: str, url: str) -> None:
        canon = normalize_url(url)["canonical"]
        if not canon:
            return
        with self._lock:
            rec = self._records.get(task_id)
            if not rec:
                return
            if canon not in rec.verified_urls:
                rec.verified_urls.append(canon)
            rec.updated_at = time.time()

    def has_verified_url(self, task_id: str, url: str) -> bool:
        canon = normalize_url(url)["canonical"]
        if not canon:
            return False
        with self._lock:
            rec = self._records.get(task_id)
            return bool(rec and canon in rec.verified_urls)

    def record_step(
        self,
        task_id: str,
        step_index: int,
        action_type: str,
        status: str,
        summary: str,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        clean_details = _sanitize_memory_value(details or {})
        entry = {
            "step_index": int(step_index),
            "action_type": action_type,
            "status": status,
            "summary": summary[:300],
            "details": clean_details,
            "recorded_at": time.time(),
        }
        with self._lock:
            rec = self._records.get(task_id)
            if not rec:
                return
            if status == "completed":
                rec.completed_steps.append(entry)
            else:
                rec.failed_steps.append(entry)
            rec.updated_at = time.time()

    def record_plan(self, task_id: str, plan: AdaptivePlan) -> None:
        stages_summary = _sanitize_memory_value(
            [
                {
                    "stage_id": s.stage_id,
                    "description": s.description[:200],
                    "target_application": s.target_application,
                    "status": s.status.value,
                    "risk_level": s.risk_level.value,
                    "dependencies": list(s.dependencies),
                }
                for s in plan.stages
            ]
        )
        with self._lock:
            rec = self._records.get(task_id)
            if not rec:
                return
            rec.selected_strategy = plan.strategy.value
            rec.plan_stages = stages_summary
            rec.updated_at = time.time()

    def record_failure_classification(self, task_id: str, category: str) -> None:
        cleaned = (category or "").strip()[:60]
        if not cleaned:
            return
        with self._lock:
            rec = self._records.get(task_id)
            if not rec:
                return
            rec.failure_classifications.append(cleaned)
            rec.failure_classifications = rec.failure_classifications[-20:]
            rec.updated_at = time.time()

    def add_replan_note(self, task_id: str, note: str) -> None:
        cleaned = (note or "").strip()[:300]
        if not cleaned:
            return
        with self._lock:
            rec = self._records.get(task_id)
            if not rec:
                return
            rec.replan_notes.append(cleaned)
            rec.replan_notes = rec.replan_notes[-10:]
            rec.updated_at = time.time()

    def build_replan_summary(self, task_id: str) -> str:
        rec = self.get(task_id)
        if not rec:
            return ""
        parts = [f"Task goal: {rec.user_goal}"]
        if rec.intent:
            parts.append(f"Intent: {rec.intent.intent_type.value} ({rec.intent.requested_operation})")
        if rec.active_application:
            parts.append(f"Active app: {rec.active_application}")
        if rec.verified_urls:
            parts.append(f"Verified URLs: {', '.join(rec.verified_urls[-5:])}")
        if rec.completed_steps:
            parts.append(f"Completed steps: {len(rec.completed_steps)}")
        if rec.failed_steps:
            last_fail = rec.failed_steps[-1]
            parts.append(f"Last failure: {last_fail['action_type']} — {last_fail['summary']}")
        return "\n".join(parts)

    def register_app_context(
        self,
        task_id: str,
        context_or_obs: Union[AppContextState, UnifiedObservation],
        *,
        task_relationship: str = "",
        pending_next_action: str = "",
        set_active: bool = True,
    ) -> Optional[AppContextState]:
        """Register or refresh a sanitized, task-scoped AppContextState (never overwrites newer with older obs)."""
        if isinstance(context_or_obs, UnifiedObservation):
            obs = context_or_obs
            app_id = (obs.app_id or obs.process_name.lower().removesuffix(".exe") or "unknown").strip().lower()
            incoming = AppContextState(
                task_id=task_id,
                app_id=app_id,
                app_type=obs.app_type,
                process_name=obs.process_name,
                pid=obs.pid,
                hwnd=obs.hwnd,
                window_title=_redact_sensitive_text(obs.window_title, 200),
                current_url=obs.page_url if obs.app_type == "browser" else "",
                ui_context_summary=_redact_sensitive_text(
                    f"{obs.window_title} ({len(obs.elements)} elements, source={obs.source_backend.value})",
                    300,
                ),
                task_relationship=_redact_sensitive_text(task_relationship, 80),
                pending_next_action=_redact_sensitive_text(pending_next_action, 200),
                observation_id=obs.observation_id,
                observed_at=float(obs.timestamp or time.time()),
                max_age_sec=float(obs.max_age_sec or 2.5),
                stale=bool(obs.stale),
                requires_reobservation=bool(obs.stale),
            )
        else:
            raw = context_or_obs
            app_id = (raw.app_id or "").strip().lower()
            if not app_id:
                return None
            incoming = AppContextState(
                task_id=task_id,
                app_id=app_id,
                app_type=raw.app_type,
                process_name=raw.process_name,
                pid=int(raw.pid or 0),
                hwnd=int(raw.hwnd or 0),
                window_title=_redact_sensitive_text(raw.window_title, 200),
                current_url=raw.current_url if raw.app_type == "browser" else "",
                ui_context_summary=_redact_sensitive_text(raw.ui_context_summary, 300),
                last_verified_state=_redact_sensitive_text(raw.last_verified_state, 200),
                verified_progress=[_redact_sensitive_text(p, 200) for p in raw.verified_progress[-20:] if p],
                unverified_notes=[_redact_sensitive_text(n, 200) for n in raw.unverified_notes[-10:] if n],
                pending_next_action=_redact_sensitive_text(pending_next_action or raw.pending_next_action, 200),
                task_relationship=_redact_sensitive_text(task_relationship or raw.task_relationship, 80),
                observation_id=raw.observation_id,
                observed_at=float(raw.observed_at or time.time()),
                max_age_sec=float(raw.max_age_sec or 2.5),
                stale=bool(raw.stale),
                requires_reobservation=bool(raw.requires_reobservation or raw.stale),
            )

        with self._lock:
            rec = self._records.get(task_id)
            if not rec:
                return None
            existing = rec.app_contexts.get(incoming.app_id)
            if existing is not None:
                # Reject older observations so stale data never overwrites newer context
                if existing.observed_at > 0 and incoming.observed_at > 0 and incoming.observed_at < existing.observed_at:
                    return existing.model_copy(deep=True)
                # Detect window/process identity change -> invalidate old window-specific verified state
                hwnd_changed = bool(existing.hwnd and incoming.hwnd and existing.hwnd != incoming.hwnd)
                proc_changed = bool(
                    existing.process_name
                    and incoming.process_name
                    and existing.process_name.lower() != incoming.process_name.lower()
                )
                if not hwnd_changed and not proc_changed:
                    if not incoming.last_verified_state:
                        incoming.last_verified_state = existing.last_verified_state
                    if not incoming.verified_progress:
                        incoming.verified_progress = list(existing.verified_progress)
                    if not incoming.task_relationship:
                        incoming.task_relationship = existing.task_relationship
                else:
                    incoming.verified_progress = list(existing.verified_progress)
                    incoming.last_verified_state = ""

            rec.app_contexts[incoming.app_id] = incoming
            if set_active:
                rec.active_application = incoming.app_id
            if incoming.app_id not in rec.visited_applications:
                rec.visited_applications.append(incoming.app_id)
            if incoming.pending_next_action:
                rec.pending_next_action = incoming.pending_next_action
            rec.updated_at = time.time()
            return incoming.model_copy(deep=True)

    def update_app_context(
        self,
        task_id: str,
        app_id: str,
        *,
        observation: Optional[UnifiedObservation] = None,
        ui_context_summary: Optional[str] = None,
        current_url: Optional[str] = None,
        verified_state: Optional[str] = None,
        unverified_note: Optional[str] = None,
        pending_next_action: Optional[str] = None,
    ) -> Optional[AppContextState]:
        """Update an existing task-scoped AppContextState while keeping verified progress separate from assumptions."""
        key = (app_id or "").strip().lower()
        if not key:
            return None
        with self._lock:
            rec = self._records.get(task_id)
            if not rec or key not in rec.app_contexts:
                return None
            ctx = rec.app_contexts[key]
            if observation is not None:
                if ctx.observed_at > 0 and observation.timestamp > 0 and observation.timestamp < ctx.observed_at:
                    return ctx.model_copy(deep=True)
                hwnd_changed = bool(ctx.hwnd and observation.hwnd and ctx.hwnd != observation.hwnd)
                proc_changed = bool(
                    ctx.process_name
                    and observation.process_name
                    and ctx.process_name.lower() != observation.process_name.lower()
                )
                ctx.hwnd = observation.hwnd
                ctx.pid = observation.pid
                ctx.process_name = observation.process_name
                ctx.window_title = _redact_sensitive_text(observation.window_title, 200)
                ctx.observation_id = observation.observation_id
                ctx.observed_at = float(observation.timestamp or time.time())
                ctx.stale = bool(observation.stale)
                ctx.requires_reobservation = bool(observation.stale)
                if observation.app_type == "browser":
                    ctx.current_url = observation.page_url
                if hwnd_changed or proc_changed:
                    ctx.last_verified_state = ""
                    ctx.requires_reobservation = True
            if ui_context_summary is not None:
                ctx.ui_context_summary = _redact_sensitive_text(ui_context_summary, 300)
            if current_url is not None and ctx.app_type == "browser":
                ctx.current_url = current_url.strip()
            if verified_state is not None:
                clean_v = _redact_sensitive_text(verified_state, 200)
                ctx.last_verified_state = clean_v
                if clean_v and clean_v not in ctx.verified_progress:
                    ctx.verified_progress.append(clean_v)
                    ctx.verified_progress = ctx.verified_progress[-20:]
            if unverified_note is not None:
                clean_u = _redact_sensitive_text(unverified_note, 200)
                if clean_u:
                    ctx.unverified_notes.append(clean_u)
                    ctx.unverified_notes = ctx.unverified_notes[-10:]
            if pending_next_action is not None:
                clean_next = _redact_sensitive_text(pending_next_action, 200)
                ctx.pending_next_action = clean_next
                rec.pending_next_action = clean_next
            rec.updated_at = time.time()
            return ctx.model_copy(deep=True)

    def get_app_context(
        self,
        task_id: str,
        app_id: Optional[str] = None,
        *,
        check_freshness: bool = True,
    ) -> Optional[AppContextState]:
        """Retrieve a task-scoped AppContextState; automatically flags stale if TTL has expired."""
        with self._lock:
            rec = self._records.get(task_id)
            if not rec:
                return None
            key = (app_id or rec.active_application or "").strip().lower()
            if not key or key not in rec.app_contexts:
                return None
            ctx = rec.app_contexts[key]
            if check_freshness and ctx.observed_at > 0 and (time.time() - ctx.observed_at) > ctx.max_age_sec:
                ctx.stale = True
                ctx.requires_reobservation = True
            return ctx.model_copy(deep=True)

    def switch_active_app(
        self,
        task_id: str,
        target_app_id: str,
        *,
        pending_next_action: Optional[str] = None,
    ) -> Optional[AppContextState]:
        """Switch active application within a task; preserves original goal and requires re-observation on return."""
        key = (target_app_id or "").strip().lower()
        if not key:
            return None
        with self._lock:
            rec = self._records.get(task_id)
            if not rec or key not in rec.app_contexts:
                return None
            prev_key = rec.active_application
            if prev_key and prev_key in rec.app_contexts and prev_key != key:
                rec.app_contexts[prev_key].stale = True
                rec.app_contexts[prev_key].requires_reobservation = True
            ctx = rec.app_contexts[key]
            # Switching back always requires fresh re-observation before trusting cached window/URL state
            ctx.stale = True
            ctx.requires_reobservation = True
            if pending_next_action is not None:
                clean_next = _redact_sensitive_text(pending_next_action, 200)
                ctx.pending_next_action = clean_next
                rec.pending_next_action = clean_next
            rec.active_application = key
            if key not in rec.visited_applications:
                rec.visited_applications.append(key)
            rec.updated_at = time.time()
            return ctx.model_copy(deep=True)

    def mark_app_context_stale(
        self,
        task_id: str,
        app_id: Optional[str] = None,
        *,
        invalidate_window: bool = False,
    ) -> bool:
        """Mark one or all app contexts in a task stale; optionally clear old window-specific identity."""
        with self._lock:
            rec = self._records.get(task_id)
            if not rec:
                return False
            targets = [rec.app_contexts[app_id.strip().lower()]] if (app_id and app_id.strip().lower() in rec.app_contexts) else (
                list(rec.app_contexts.values()) if app_id is None else []
            )
            if not targets:
                return False
            for ctx in targets:
                ctx.stale = True
                ctx.requires_reobservation = True
                if invalidate_window:
                    ctx.hwnd = 0
                    ctx.pid = 0
                    ctx.current_url = ""
                    ctx.observation_id = ""
                    ctx.last_verified_state = ""
            rec.updated_at = time.time()
            return True

    def validate_app_context_identity(
        self,
        task_id: str,
        app_id: str,
        *,
        observed_hwnd: int = 0,
        observed_pid: int = 0,
        observed_process: str = "",
    ) -> tuple[bool, str]:
        """Validate stored app context against live window/process identity; invalidates old context on mismatch."""
        key = (app_id or "").strip().lower()
        with self._lock:
            rec = self._records.get(task_id)
            if not rec or key not in rec.app_contexts:
                return False, f"No application context registered for '{app_id}' in task '{task_id}'."
            ctx = rec.app_contexts[key]
            if ctx.hwnd and observed_hwnd and ctx.hwnd != observed_hwnd:
                old_hwnd = ctx.hwnd
                ctx.stale = True
                ctx.requires_reobservation = True
                ctx.hwnd = 0
                ctx.observation_id = ""
                ctx.last_verified_state = ""
                return False, f"HWND changed for '{app_id}': stored={old_hwnd}, observed={observed_hwnd}; invalidated old window context."
            if ctx.process_name and observed_process and ctx.process_name.lower() != observed_process.lower():
                old_proc = ctx.process_name
                ctx.stale = True
                ctx.requires_reobservation = True
                ctx.hwnd = 0
                ctx.pid = 0
                ctx.observation_id = ""
                ctx.last_verified_state = ""
                return False, f"Process mismatch for '{app_id}': stored='{old_proc}', observed='{observed_process}'."
            if ctx.pid and observed_pid and ctx.pid != observed_pid:
                old_pid = ctx.pid
                ctx.stale = True
                ctx.requires_reobservation = True
                ctx.pid = 0
                ctx.observation_id = ""
                return False, f"PID changed for '{app_id}': stored={old_pid}, observed={observed_pid}; re-observation required."
            return True, ""

    def clear_app_contexts(self, task_id: str) -> None:
        """Clear all cross-application contexts for a task without deleting the task record itself."""
        with self._lock:
            rec = self._records.get(task_id)
            if not rec:
                return
            rec.app_contexts.clear()
            rec.visited_applications.clear()
            rec.pending_next_action = ""
            rec.updated_at = time.time()

    def clear(self, task_id: str) -> None:
        with self._lock:
            self._records.pop(task_id, None)
