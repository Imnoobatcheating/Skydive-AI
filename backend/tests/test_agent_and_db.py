from app.agent import AgentCore, EmergencyStop
from app.database import Database
from app.providers import AIProviderManager
from app.schemas import ActionType, AgentAction, AppSettings
from app.security import SafetyEngine
from app.action_registry import ActionRegistry
from app.controller import DesktopController
from app.vision import VisionEngine


def test_sqlite_persistence_and_clear(tmp_path):
    db = Database(tmp_path / "test.db")
    conv = db.create_conversation("Hello")
    db.add_message(conv["id"], "user", "Hi")
    assert len(db.get_messages(conv["id"])) == 1
    db.log_audit("test", "Audit entry")
    assert len(db.list_audit()) == 1
    db.clear_memory()
    assert db.list_conversations() == []


def test_emergency_stop_cancels_task(tmp_path):
    db = Database(tmp_path / "agent.db")
    stop = EmergencyStop()
    stop.trigger()
    agent = AgentCore(
        db=db,
        providers=AIProviderManager(AppSettings()),
        registry=ActionRegistry(DesktopController(), VisionEngine()),
        safety=SafetyEngine(),
        emergency_stop=stop,
    )
    task = db.create_task(
        goal="test",
        plan={"steps": [AgentAction(action_type=ActionType.FINISH, params={"summary": "ok"}).model_dump()]},
    )
    res = agent.execute_next_step(task["id"], AppSettings())
    assert res["status"] == "cancelled"
