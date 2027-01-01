from __future__ import annotations
import asyncio
import json
import time
from unittest.mock import AsyncMock

from app.action_registry import ActionRegistry
from app.adaptive_planner import AdaptivePlanner
from app.agent import AgentCore, EmergencyStop
from app.controller import DesktopController
from app.database import Database
from app.desktop_intelligence import DesktopIntelligence
from app.goal_engine import parse_goal_request
from app.intent_engine import IntentEngine
from app.providers import AIProviderManager
from app.schemas import (
    ActionType,
    AppSettings,
    BrowserPresence,
    ExecutionMode,
    IntentType,
    StrategyType,
    TargetCategory,
    WorldStateSnapshot,
)
from app.security import SafetyEngine
from app.strategy_selector import StrategySelector
from app.target_resolver import TargetResolver
from app.task_memory import TaskMemoryStore
from app.vision import VisionEngine
from app.world_state import WorldStateManager


# 1-7. Universal target classification table
def test_universal_target_resolver_categories():
    t_yt = TargetResolver.resolve("YouTube")
    assert t_yt.category == TargetCategory.WEBSITE and t_yt.resolved_url == "https://www.youtube.com/" and t_yt.browser_app == "chrome"

    t_g = TargetResolver.resolve("Google")
    assert t_g.category == TargetCategory.WEBSITE and t_g.resolved_url == "https://www.google.com/"

    t_gh = TargetResolver.resolve("GitHub")
    assert t_gh.category == TargetCategory.WEBSITE and t_gh.resolved_url == "https://github.com/"

    t_ch = TargetResolver.resolve("Google Chrome")
    assert t_ch.category == TargetCategory.DESKTOP_APP and t_ch.canonical_name == "chrome" and t_ch.supported is True

    t_np = TargetResolver.resolve("Notepad")
    assert t_np.category == TargetCategory.DESKTOP_APP and t_np.canonical_name == "notepad" and t_np.supported is True

    t_pdf = TargetResolver.resolve("a local PDF")
    assert t_pdf.category == TargetCategory.FILE and t_pdf.requires_clarification is True

    t_file = TargetResolver.resolve(r"C:\Users\demo\Documents\notes.pdf")
    assert t_file.category == TargetCategory.FILE and t_file.requires_clarification is False

    t_dir = TargetResolver.resolve("Documents")
    assert t_dir.category == TargetCategory.FOLDER and t_dir.canonical_name == "Documents"

    t_tab = TargetResolver.resolve("current browser tab")
    assert t_tab.category == TargetCategory.BROWSER_TAB

    t_unsup = TargetResolver.resolve("Open Photoshop")
    assert t_unsup.category == TargetCategory.DESKTOP_APP and t_unsup.supported is False


# 8 & 14. Website NEVER passed to open_app; LLM hallucination open_app("youtube") self-corrects to open_url
def test_website_never_sent_to_open_app_and_self_corrects(tmp_path):
    db = Database(tmp_path / "self_corr.db")
    settings = AppSettings(execution_mode=ExecutionMode.NORMAL, require_confirmation=True)
    pm = AIProviderManager(settings)
    reg = ActionRegistry(DesktopController(), VisionEngine())
    agent = AgentCore(db, pm, reg, SafetyEngine(), EmergencyStop())

    # Mock LLM erroneously outputting open_app("youtube")
    pm.chat = AsyncMock(
        return_value={
            "content": json.dumps(
                {
                    "goal": "Open YouTube",
                    "steps": [{"action_type": "open_app", "params": {"app": "youtube"}, "description": "Open YouTube"}],
                }
            ),
            "done_reason": "stop",
        }
    )
    plan = asyncio.run(agent.create_plan("Open YouTube"))
    assert len(plan.steps) == 1
    assert plan.steps[0].action_type == ActionType.OPEN_URL
    assert plan.steps[0].params["url"] == "https://www.youtube.com/"
    # Normal mode approval preserved on rewritten open_url!
    assert plan.steps[0].requires_approval is True
    assert pm.chat.await_count == 1  # Fixed deterministically in 0 extra LLM retries!


# 11 & 12. Vietnamese informal, English, and mixed-language intent understanding
def test_vietnamese_informal_and_mixed_language_intents():
    ie = IntentEngine()

    i1 = ie.classify_deterministic("Mở YouTube.")
    assert i1.intent_type == IntentType.NAVIGATE and i1.target_application == "chrome" and i1.target_content == "https://www.youtube.com/"

    i2 = ie.classify_deterministic("Vào YouTube xem Minecraft.")
    assert i2.intent_type == IntentType.FIND_CONTENT and "minecraft" in i2.target_content.lower() and "open_result:true" in i2.constraints

    i3 = ie.classify_deterministic("Tìm một video Minecraft hay.")
    assert i3.intent_type == IntentType.FIND_CONTENT and "minecraft" in i3.target_content.lower() and "open_result:false" in i3.constraints

    i4 = ie.classify_deterministic("Mở video đầu tiên về Minecraft.")
    assert i4.intent_type == IntentType.FIND_CONTENT and "minecraft" in i4.target_content.lower() and "open_result:true" in i4.constraints

    i5 = ie.classify_deterministic("Tìm tutorial Java rồi ghi lại vào Notepad.")
    assert i5.intent_type == IntentType.MULTI_STEP_TASK and "output_app:notepad" in i5.constraints and "java" in i5.target_content.lower()

    i6 = ie.classify_deterministic("Đọc file này và tóm tắt.")
    assert i6.intent_type == IntentType.READ_CONTENT and i6.requires_clarification is True

    i7 = ie.classify_deterministic("Mở lại cửa sổ đang làm việc.")
    assert i7.intent_type == IntentType.DESKTOP_INTERACTION and i7.requested_operation == "focus_previous_window"


# 9 & 13. Capability-aware planning: Chrome reuse & unsupported desktop app rejected cleanly
def test_capability_aware_planning_chrome_reuse_and_unsupported_app():
    ctrl = DesktopController()
    vis = VisionEngine()
    intel = DesktopIntelligence(ctrl, vis)
    ws = WorldStateManager(intel, vis)
    reg = ActionRegistry(ctrl, vis)
    tm = TaskMemoryStore()
    planner = AdaptivePlanner(ws, StrategySelector(), reg, tm)
    ie = IntentEngine()

    snap_chrome = WorldStateSnapshot(
        snapshot_id="ws-ch",
        timestamp=time.time(),
        browser=BrowserPresence(running=True, browser_name="chrome", window_count=1, active_window_hwnd=10),
        confidence=0.95,
    )

    # Opening YouTube with Chrome already running -> skips open_app, emits ONLY open_url!
    i_yt = ie.classify_deterministic("Mở YouTube.")
    _, preds_yt = parse_goal_request("Mở YouTube.")
    tm.create("g-yt", i_yt.primary_goal, intent=i_yt)
    plan_yt = planner.build_plan("g-yt", i_yt, preds_yt, world_state_snap=snap_chrome)
    assert [s.action_type for s in plan_yt.stages] == [ActionType.OPEN_URL]
    assert plan_yt.stages[0].action_params["url"] == "https://www.youtube.com/"

    # Unsupported desktop app ("Open Photoshop") -> returns ASK_FOR_CLARIFICATION with 0 invalid stages
    i_ps = ie.classify_deterministic("Open Photoshop")
    tm.create("g-ps", i_ps.primary_goal, intent=i_ps)
    plan_ps = planner.build_plan("g-ps", i_ps, [], world_state_snap=snap_chrome)
    assert plan_ps.strategy == StrategyType.ASK_FOR_CLARIFICATION and plan_ps.stages == []
    assert any("Photoshop" in m for m in plan_ps.missing_information)
