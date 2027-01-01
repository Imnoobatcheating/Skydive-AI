import asyncio
import sqlite3
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from fastapi.testclient import TestClient
from app.action_registry import ActionRegistry
from app.agent import AgentCore, EmergencyStop, classify_failure
from app.config import API_TOKEN
from app.controller import DesktopController
from app.database import Database
from app.main import app
from app.providers import AIProviderManager
from app.scheduler import ResourceScheduler
from app.schemas import ActionType, AgentAction, AppSettings, ExecutionMode, FailureCategory, StepVerification
from app.security import SafetyEngine
from app.vision import VisionEngine


def test_sqlite_safe_migration_preserves_existing_data_and_strips_secrets(tmp_path):
    db_file = tmp_path / "legacy.db"
    # Create an older pre-migration tasks table
    conn = sqlite3.connect(str(db_file))
    conn.executescript(
        """
        CREATE TABLE tasks (
            id TEXT PRIMARY KEY,
            conversation_id TEXT,
            goal TEXT NOT NULL,
            status TEXT NOT NULL,
            plan_json TEXT DEFAULT '{}',
            current_step INTEGER DEFAULT 0,
            error TEXT DEFAULT '',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        INSERT INTO tasks VALUES ('old-1', NULL, 'Legacy goal', 'running', '{}', 1, '', 1.0, 1.0);
        """
    )
    conn.commit()
    conn.close()

    # Opening Database must safely migrate columns and preserve 'old-1'
    db = Database(db_file)
    interrupted = db.mark_interrupted_tasks()
    assert len(interrupted) == 1 and interrupted[0]["id"] == "old-1"
    saved = db.get_task("old-1")
    assert saved is not None and saved["status"] == "interrupted"
    assert saved["execution_mode"] == "normal"

    # Sensitive fields are stripped before persistence
    db.add_task_step("old-1", 0, {"action_type": "click", "password": "secret"}, "completed", {"image_base64": "HUGE_B64", "ok": True})
    saved2 = db.get_task("old-1")
    assert "password" not in saved2["steps"][0]["action"]
    assert "image_base64" not in saved2["steps"][0]["result"]


def test_all_eleven_failure_categories_classified_correctly():
    assert classify_failure("Stale element reference obs-1:uia:1") == FailureCategory.STALE_ELEMENT
    assert classify_failure("No visible enabled UI element matching 'Foo'") == FailureCategory.ELEMENT_NOT_FOUND
    assert classify_failure("Active window 'Chrome' did not match 'Notepad'") == FailureCategory.WINDOW_CHANGED
    assert classify_failure("Ollama request timed out after 45s") == FailureCategory.TIMEOUT
    assert classify_failure("App is not responding") == FailureCategory.APPLICATION_NOT_RESPONDING
    assert classify_failure("Model 'moondream' is not installed in Ollama") == FailureCategory.MODEL_UNAVAILABLE
    assert classify_failure("Insufficient memory (OOM) to load model") == FailureCategory.RESOURCE_PRESSURE
    assert classify_failure("Action blocked by safety policy") == FailureCategory.POLICY_DENIED
    assert classify_failure("Emergency stop is active") == FailureCategory.USER_CANCELLED
    assert classify_failure("mismatch", verification=StepVerification(verified=False, reason="mismatch")) == FailureCategory.VERIFICATION_FAILED
    assert classify_failure("something completely unexpected") == FailureCategory.UNKNOWN_ERROR


@pytest.mark.asyncio
async def test_checkpoint_restart_and_safe_resume_skips_completed_and_enforces_policy(tmp_path):
    db_file = tmp_path / "resume.db"
    db1 = Database(db_file)
    ctrl = MagicMock(spec=DesktopController)
    ctrl.wait.return_value = {"ok": True}
    ctrl.type_text.return_value = {"ok": True}
    settings = AppSettings(execution_mode=ExecutionMode.NORMAL, require_confirmation=True)

    ag1 = AgentCore(db1, AIProviderManager(settings), ActionRegistry(ctrl, VisionEngine()), SafetyEngine(), EmergencyStop())
    task = db1.create_task(
        "Two-step task",
        plan={
            "steps": [
                AgentAction(action_type=ActionType.WAIT, params={"seconds": 0.001}, description="Step 0").model_dump(),
                AgentAction(action_type=ActionType.TYPE_TEXT, params={"text": "Resume OK"}, description="Step 1").model_dump(),
            ]
        },
        execution_mode="normal",
    )

    # Run until step 0 completes and step 1 pauses at WAITING_FOR_APPROVAL (creating checkpoints)
    r1 = await ag1.run_task_hybrid(task["id"], settings, verify_visual=False)
    assert r1["status"] == "awaiting_approval"
    assert ctrl.wait.call_count == 1
    assert len(db1.get_checkpoints(task["id"])) >= 2

    # Simulate application restart: new Database + new AgentCore
    db2 = Database(db_file)
    interrupted = db2.mark_interrupted_tasks()
    assert any(t["id"] == task["id"] for t in interrupted)
    assert db2.get_task(task["id"])["status"] == "interrupted"
    # Verify NO automatic execution occurred on restart
    assert ctrl.type_text.call_count == 0

    # Explicit user Safe Resume: skips completed step 0, revalidates step 1, STILL requires approval in Normal Mode!
    ag2 = AgentCore(db2, AIProviderManager(settings), ActionRegistry(ctrl, VisionEngine()), SafetyEngine(), EmergencyStop())
    r2 = await ag2.safe_resume_task(task["id"], settings, verify_visual=False)
    assert r2["status"] == "awaiting_approval"
    assert ctrl.wait.call_count == 1  # step 0 was NOT replayed!
    assert ctrl.type_text.call_count == 0  # checkpoint did NOT bypass approval!

    # Now user approves step 1 -> completes cleanly
    r3 = await ag2.run_task_hybrid(task["id"], settings, verify_visual=False)
    assert r3["status"] == "completed"
    assert ctrl.type_text.call_count == 1


@pytest.mark.asyncio
async def test_resource_scheduler_serializes_and_releases_under_memory_pressure():
    sched = ResourceScheduler(max_concurrency=1)
    order = []

    async def job(tag: str):
        order.append(f"start-{tag}")
        await asyncio.sleep(0.02)
        order.append(f"end-{tag}")
        return tag

    with patch("app.scheduler.get_free_ram_gb", return_value=3.5):
        res = await asyncio.gather(
            sched.run_serialized("qwen2.5:1.5b", "text", "http://127.0.0.1:11434", lambda: job("A")),
            sched.run_serialized("qwen2.5:1.5b", "text", "http://127.0.0.1:11434", lambda: job("B")),
        )
    assert res == ["A", "B"]
    assert order == ["start-A", "end-A", "start-B", "end-B"]

    # Under memory pressure (< 1.2 GB free), switching models releases previous model
    with patch("app.scheduler.get_free_ram_gb", return_value=0.8), patch.object(sched, "release_model", new=AsyncMock(return_value=True)) as mock_rel:
        await sched.run_serialized("moondream", "vision", "http://127.0.0.1:11434", lambda: job("C"))
        mock_rel.assert_awaited_once_with("qwen2.5:1.5b", "http://127.0.0.1:11434")
        assert sched.memory_pressure_events >= 1


def test_resumable_and_resource_status_api_endpoints():
    client = TestClient(app)
    headers = {"X-Skydive-Token": API_TOKEN}
    assert client.get("/api/tasks/resumable", headers=headers).status_code == 200
    r_res = client.get("/api/resources/status", headers=headers)
    assert r_res.status_code == 200
    body = r_res.json()
    assert body["max_concurrency"] == 1
    assert "free_ram_gb" in body
