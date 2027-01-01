from __future__ import annotations
import threading
import time
from typing import Any, Optional
from pydantic import BaseModel, Field
from .controller import normalize_url
from .schemas import AdaptivePlan, AppReuseDecision, ParsedIntent

_SENSITIVE_KEY_TOKENS = (
    "password", "passwd", "secret", "token", "api_key", "apikey",
    "authorization", "cookie", "credential", "image_base64", "screenshot_base64", "base64",
)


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
    return obj


class TaskMemoryRecord(BaseModel):
    task_id: str
    user_goal: str
    intent: Optional[ParsedIntent] = None
    active_application: str = ""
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

    def clear(self, task_id: str) -> None:
        with self._lock:
            self._records.pop(task_id, None)
