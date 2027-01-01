import json
from unittest.mock import AsyncMock, patch
import pytest
from app.action_registry import ActionRegistry
from app.agent import AgentCore, EmergencyStop
from app.controller import DesktopController
from app.database import Database
from app.providers import AIProviderManager
from app.schemas import ActionType, AgentAction, AppSettings, OperatingMode, UIElement, VisualObservation
from app.security import SafetyEngine
from app.vision import VisionEngine


@pytest.mark.asyncio
async def test_vision_model_structured_analysis_and_bbox_clamping():
    vision = VisionEngine()
    settings = AppSettings(mode=OperatingMode.LOCAL, local_vision_model="llava")
    pm = AIProviderManager(settings)
    obs = VisualObservation(width=1920, height=1080)
    mock_resp = {
        "content": json.dumps({
            "summary": "Notepad editor open",
            "dialogs": ["Find"],
            "elements": [
                {"name": "Text Editor", "control_type": "Edit", "description": "Main text area", "norm_x": 0.1, "norm_y": 0.2, "norm_width": 0.8, "norm_height": 1.5, "confidence": 0.9},
            ],
        }),
        "provider": "local",
        "model": "llava",
    }
    with patch.object(pm, "chat", new=AsyncMock(return_value=mock_resp)):
        enriched = await vision.analyze_with_vision_model(pm, obs, "AAAA")
        assert enriched.vision_summary == "Notepad editor open"
        assert "Find" in enriched.dialogs
        assert len(enriched.elements) == 1
        el = enriched.elements[0]
        assert el.source == "vision_model"
        assert el.norm_height == 1.0  # clamped
        assert el.x == 192 and el.y == 216


@pytest.mark.asyncio
async def test_vision_rejects_text_only_model():
    vision = VisionEngine()
    settings = AppSettings(mode=OperatingMode.LOCAL, local_vision_model="llama3.2")
    pm = AIProviderManager(settings)
    with pytest.raises(ValueError, match="does not declare vision capability"):
        await vision.analyze_with_vision_model(pm, VisualObservation(), "AAAA")


@pytest.mark.asyncio
async def test_vision_respects_cloud_privacy_control():
    vision = VisionEngine()
    settings = AppSettings(mode=OperatingMode.CLOUD, cloud_vision_model="gpt-4o-mini", allow_cloud_screenshots=False)
    pm = AIProviderManager(settings)
    with pytest.raises(PermissionError):
        await vision.analyze_with_vision_model(pm, VisualObservation(), "AAAA")


def test_find_element_prefers_uia_and_rejects_low_confidence():
    vision = VisionEngine()
    obs = VisualObservation(elements=[
        UIElement(name="Save", control_type="Button", source="vision_model", confidence=0.45),
        UIElement(name="Save", control_type="Button", source="uia", confidence=0.95),
    ])
    best = vision.find_element(obs, "save", min_confidence=0.7)
    assert best is not None and best.source == "uia"

    low_only = VisualObservation(elements=[
        UIElement(name="Cancel", control_type="Button", source="vision_model", confidence=0.4),
    ])
    assert vision.find_element(low_only, "cancel", min_confidence=0.7) is None


def test_adaptive_recovery_detects_dialog_and_grounds_window(tmp_path):
    db = Database(tmp_path / "rec.db")
    agent = AgentCore(db, AIProviderManager(AppSettings()), ActionRegistry(DesktopController(), VisionEngine()), SafetyEngine(), EmergencyStop())
    failed = AgentAction(action_type=ActionType.FOCUS_WINDOW, params={"title": "notepad"})

    obs_dialog = VisualObservation(dialogs=["Save Changes"])
    rec1 = agent.recover_step(failed, obs_dialog)
    assert rec1["recovered"] is False and rec1["needs_approval"] is True

    obs_win = VisualObservation(elements=[UIElement(name="Untitled - Notepad", control_type="Window", source="window_api", confidence=0.95)])
    rec2 = agent.recover_step(failed, obs_win)
    assert rec2["recovered"] is True
    assert rec2["revised_action"]["params"]["title"] == "Untitled - Notepad"
