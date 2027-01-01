from unittest.mock import MagicMock
from fastapi.testclient import TestClient
from app.action_registry import ActionRegistry
from app.agent import AgentCore, EmergencyStop
from app.config import API_TOKEN
from app.controller import DesktopController
from app.database import Database
from app.main import app, agent as main_agent
from app.providers import AIProviderManager
from app.schemas import ActionType, AgentAction, AppSettings, ExecutionMode
from app.security import SafetyEngine
from app.vision import VisionEngine


def _make_agent(tmp_path, settings: AppSettings):
    db = Database(tmp_path / "modes.db")
    ctrl = MagicMock(spec=DesktopController)
    ctrl.open_app.return_value = {"ok": True, "app": "notepad", "exe": "notepad.exe", "pid": 999}
    ctrl.type_text.return_value = {"ok": True, "length": 10}
    ctrl.click.return_value = {"ok": True}
    ctrl.scroll.return_value = {"ok": True}
    ctrl.press_key.return_value = {"ok": True}
    ctrl.hotkey.return_value = {"ok": True}
    ctrl.focus_window.return_value = {"ok": True}
    ctrl.wait.return_value = {"ok": True}
    reg = ActionRegistry(ctrl, VisionEngine())
    stop = EmergencyStop()
    ag = AgentCore(db, AIProviderManager(settings), reg, SafetyEngine(), stop)
    return db, ag, ctrl, stop


def test_normal_mode_requires_approval_for_type_text(tmp_path):
    settings = AppSettings(execution_mode=ExecutionMode.NORMAL, require_confirmation=True)
    db, ag, ctrl, _ = _make_agent(tmp_path, settings)
    task = db.create_task(
        "Type",
        plan={"steps": [AgentAction(action_type=ActionType.TYPE_TEXT, params={"text": "Hello"}, description="Type greeting").model_dump()]},
    )
    res = ag.run_task(task["id"], settings, verify_visual=False)
    assert res["status"] == "awaiting_approval"
    ctrl.type_text.assert_not_called()


def test_turbo_mode_auto_executes_open_app_and_type_text(tmp_path):
    settings = AppSettings(execution_mode=ExecutionMode.TURBO, require_confirmation=True)
    db, ag, ctrl, _ = _make_agent(tmp_path, settings)
    task = db.create_task(
        "Open and type",
        plan={
            "steps": [
                AgentAction(action_type=ActionType.OPEN_APP, params={"app": "notepad"}, description="Open Notepad").model_dump(),
                AgentAction(action_type=ActionType.TYPE_TEXT, params={"text": "Hello Turbo"}, description="Type text").model_dump(),
            ]
        },
    )
    res = ag.run_task(task["id"], settings, verify_visual=False)
    assert res["status"] == "completed"
    ctrl.open_app.assert_called_once_with("notepad")
    ctrl.type_text.assert_called_once_with("Hello Turbo")


def test_turbo_mode_auto_approves_routine_actions():
    safety = SafetyEngine()
    routine = [
        AgentAction(action_type=ActionType.OPEN_APP, params={"app": "notepad"}, description="Open Notepad"),
        AgentAction(action_type=ActionType.TYPE_TEXT, params={"text": "abc"}, description="Type text"),
        AgentAction(action_type=ActionType.CLICK, params={"x": 10, "y": 10}, description="Click editor"),
        AgentAction(action_type=ActionType.SCROLL, params={"clicks": -3}, description="Scroll down"),
        AgentAction(action_type=ActionType.PRESS_KEY, params={"key": "enter"}, description="Press Enter"),
        AgentAction(action_type=ActionType.HOTKEY, params={"keys": ["ctrl", "c"]}, description="Copy"),
        AgentAction(action_type=ActionType.FOCUS_WINDOW, params={"title": "Notepad"}, description="Focus window"),
        AgentAction(action_type=ActionType.WAIT, params={"seconds": 0.1}, description="Wait"),
    ]
    for act in routine:
        decision, _, _ = safety.evaluate_policy(act, execution_mode=ExecutionMode.TURBO, require_confirmation=True)
        assert decision == "auto"


def test_turbo_mode_still_requires_approval_for_sensitive_actions(tmp_path):
    settings = AppSettings(execution_mode=ExecutionMode.TURBO, require_confirmation=True)
    db, ag, ctrl, _ = _make_agent(tmp_path, settings)
    for desc in ("Delete project files", "Send email to boss", "Confirm purchase checkout", "Install software package", "Change account password"):
        task = db.create_task(
            desc,
            plan={"steps": [AgentAction(action_type=ActionType.CLICK, params={"x": 50, "y": 50}, description=desc).model_dump()]},
        )
        res = ag.run_task(task["id"], settings, verify_visual=False)
        assert res["status"] == "awaiting_approval"
    ctrl.click.assert_not_called()


def test_turbo_cannot_bypass_allowlist(tmp_path):
    settings = AppSettings(execution_mode=ExecutionMode.TURBO)
    db, ag, ctrl, _ = _make_agent(tmp_path, settings)
    task = db.create_task(
        "Bypass",
        plan={"steps": [AgentAction(action_type=ActionType.OPEN_APP, params={"app": "powershell.exe"}, description="Open shell").model_dump()]},
    )
    res = ag.run_task(task["id"], settings, verify_visual=False)
    assert res["status"] == "failed"
    assert res.get("stage") == "validation"
    ctrl.open_app.assert_not_called()


def test_emergency_stop_and_pause_resume_in_turbo(tmp_path):
    settings = AppSettings(execution_mode=ExecutionMode.TURBO)
    db, ag, _, stop = _make_agent(tmp_path, settings)
    t1 = db.create_task("Stop test", plan={"steps": [AgentAction(action_type=ActionType.WAIT, params={"seconds": 0.01}).model_dump()]})
    stop.trigger()
    assert ag.run_task(t1["id"], settings, verify_visual=False)["status"] == "cancelled"
    stop.reset()

    t2 = db.create_task("Pause test", plan={"steps": [AgentAction(action_type=ActionType.WAIT, params={"seconds": 0.01}).model_dump()]})
    ag.pause_task(t2["id"])
    assert ag.run_task(t2["id"], settings, verify_visual=False)["status"] == "paused"
    ag.resume_task(t2["id"])
    assert ag.run_task(t2["id"], settings, verify_visual=False)["status"] == "completed"


def test_max_steps_prevents_infinite_loop(tmp_path):
    settings = AppSettings(execution_mode=ExecutionMode.TURBO, max_task_steps=2)
    db, ag, _, _ = _make_agent(tmp_path, settings)
    steps = [AgentAction(action_type=ActionType.WAIT, params={"seconds": 0.001}).model_dump() for _ in range(5)]
    task = db.create_task("Loop guard", plan={"steps": steps})
    res = ag.run_task(task["id"], settings, verify_visual=False)
    assert res["status"] == "failed"
    assert "Max task steps" in res.get("message", "")


def test_execution_mode_persists_across_restart_and_locks_while_running(tmp_path):
    db_file = tmp_path / "persist.db"
    db1 = Database(db_file)
    s1 = AppSettings(execution_mode=ExecutionMode.TURBO)
    db1.save_setting("app_settings", s1.model_dump())

    # Simulate restart by opening fresh Database instance
    db2 = Database(db_file)
    loaded = AppSettings(**db2.load_setting("app_settings"))
    assert loaded.execution_mode == ExecutionMode.TURBO

    # API endpoint blocks switching while a task is actively running
    client = TestClient(app)
    headers = {"X-Skydive-Token": API_TOKEN}
    main_agent.active_task_id = "active-123"
    try:
        r_conflict = client.put("/api/execution-mode", json={"execution_mode": "turbo"}, headers=headers)
        assert r_conflict.status_code == 409
    finally:
        main_agent.active_task_id = None

    r_ok = client.put("/api/execution-mode", json={"execution_mode": "turbo"}, headers=headers)
    assert r_ok.status_code == 200 and r_ok.json()["execution_mode"] == "turbo"
    # Restore default normal
    client.put("/api/execution-mode", json={"execution_mode": "normal"}, headers=headers)
