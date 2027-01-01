import json
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from app.action_registry import ActionRegistry
from app.agent import AgentCore, EmergencyStop
from app.controller import DesktopController
from app.database import Database
from app.providers import AIProviderManager
from app.schemas import ActionType, AgentAction, AppSettings, OperatingMode, UIElement, VisualObservation
from app.security import SafetyEngine
from app.vision import VisionEngine


def test_qwen_text_model_is_not_vision_capable():
    caps = AIProviderManager.detect_capabilities("qwen2.5:1.5b", "local")
    assert caps["supports_text"] is True
    assert caps["supports_vision"] is False


@pytest.mark.asyncio
async def test_invalid_bounding_boxes_discarded_and_confidence_capped():
    vision = VisionEngine()
    pm = AIProviderManager(AppSettings(mode=OperatingMode.LOCAL, local_vision_model="llava"))
    obs = VisualObservation(observation_id="obs-1", width=1920, height=1080)
    mock_resp = {
        "content": json.dumps({
            "summary": "Test UI",
            "elements": [
                {"name": "ZeroArea", "control_type": "Button", "norm_x": 0.1, "norm_y": 0.1, "norm_width": 0.0, "norm_height": 0.05, "confidence": 0.99},
                {"name": "NegativeX", "control_type": "Button", "norm_x": -0.2, "norm_y": 0.1, "norm_width": 0.1, "norm_height": 0.05, "confidence": 0.99},
                {"name": "ValidBtn", "control_type": "Button", "norm_x": 0.2, "norm_y": 0.3, "norm_width": 0.1, "norm_height": 0.05, "confidence": 0.99},
            ],
        }),
        "provider": "local",
        "model": "llava",
    }
    with patch.object(pm, "chat", new=AsyncMock(return_value=mock_resp)):
        out = await vision.analyze_with_vision_model(pm, obs, "AAAA")
        names = [e.name for e in out.elements]
        assert names == ["ValidBtn"]
        assert out.elements[0].confidence <= 0.85


def test_ambiguous_element_matching_rejected():
    vision = VisionEngine()
    obs = VisualObservation(
        observation_id="obs-amb",
        elements=[
            UIElement(id="obs-amb:uia:1", observation_id="obs-amb", name="OK", control_type="Button", source="uia", confidence=0.95, x=100, y=100, width=60, height=30),
            UIElement(id="obs-amb:uia:2", observation_id="obs-amb", name="OK", control_type="Button", source="uia", confidence=0.95, x=300, y=100, width=60, height=30),
        ],
    )
    res = vision.ground_element(obs, "OK", control_type="Button")
    assert res["ok"] is False
    assert res["ambiguous"] is True
    assert len(res["candidates"]) == 2


def test_stale_element_reference_rejected_by_registry():
    vision = VisionEngine()
    vision.last_observation = VisualObservation(
        observation_id="obs-new",
        elements=[
            UIElement(id="obs-new:uia:1", observation_id="obs-new", name="File", control_type="MenuItem", source="uia", confidence=0.95, x=10, y=10, width=40, height=20),
        ],
    )
    ctrl = MagicMock(spec=DesktopController)
    reg = ActionRegistry(ctrl, vision)
    assert vision.is_element_stale("obs-old:uia:1") is True
    assert vision.is_element_stale("obs-new:uia:1") is False

    res = reg.execute(AgentAction(action_type=ActionType.CLICK_ELEMENT, params={"target": "File", "element_id": "obs-old:uia:1"}))
    assert res["ok"] is False
    assert "stale" in res["error"].lower()
    ctrl.click.assert_not_called()


def test_type_text_semantic_verification_uia_readback_and_ocr_fallback(tmp_path):
    db = Database(tmp_path / "ver.db")
    vision = VisionEngine()
    ag = AgentCore(db, AIProviderManager(AppSettings()), ActionRegistry(DesktopController(), vision), SafetyEngine(), EmergencyStop())
    action = AgentAction(action_type=ActionType.TYPE_TEXT, params={"text": "Skydive Vision Test"})

    # 1. UIA readback matches
    before = VisualObservation(observation_id="obs-1", image_hash="h1", focused_text="")
    after_ok = VisualObservation(
        observation_id="obs-2",
        image_hash="h2",
        focused_text="Skydive Vision Test",
        elements=[UIElement(name="Text editor", control_type="Document", source="uia", value="Skydive Vision Test")],
    )
    v_ok = ag.verify_step(action, before, after_ok, {"ok": True})
    assert v_ok.verified is True
    assert v_ok.verification_method == "uia_text_readback"

    # 2. UIA readback present but text missing -> must FAIL even if image_hash changed!
    after_wrong = VisualObservation(
        observation_id="obs-3",
        image_hash="h3",
        focused_text="unrelated text",
        elements=[UIElement(name="Text editor", control_type="Document", source="uia", value="unrelated text")],
    )
    with patch.object(vision, "run_ocr", return_value={"ok": False, "text": ""}):
        v_fail = ag.verify_step(action, before, after_wrong, {"ok": True})
        assert v_fail.verified is False
        assert v_fail.verification_method == "uia_text_readback"

    # 3. OCR fallback confirms text when UIA text empty
    after_ocr = VisualObservation(observation_id="obs-4", image_hash="h4", focused_text="")
    with patch.object(vision, "run_ocr", return_value={"ok": True, "text": "Header Skydive Vision Test Footer"}):
        v_ocr = ag.verify_step(action, before, after_ocr, {"ok": True})
        assert v_ocr.verified is True
        assert v_ocr.verification_method == "ocr_readback"


def test_click_verification_detects_menu_transition_and_rejects_no_change(tmp_path):
    db = Database(tmp_path / "clk.db")
    ag = AgentCore(db, AIProviderManager(AppSettings()), ActionRegistry(DesktopController(), VisionEngine()), SafetyEngine(), EmergencyStop())
    action = AgentAction(action_type=ActionType.CLICK_ELEMENT, params={"target": "File"})

    before = VisualObservation(observation_id="obs-1", image_hash="same", menus_open=[])
    after_menu = VisualObservation(observation_id="obs-2", image_hash="diff", menus_open=["PopupMenu(5 items)"])
    v_open = ag.verify_step(action, before, after_menu, {"ok": True})
    assert v_open.verified is True
    assert v_open.verification_method == "uia_menu_transition"

    after_same = VisualObservation(observation_id="obs-3", image_hash="same", menus_open=[])
    v_none = ag.verify_step(action, before, after_same, {"ok": True})
    assert v_none.verified is False


def test_recovery_handles_unavailable_element_and_regrounds_fresh_element(tmp_path):
    db = Database(tmp_path / "rec2.db")
    ag = AgentCore(db, AIProviderManager(AppSettings()), ActionRegistry(DesktopController(), VisionEngine()), SafetyEngine(), EmergencyStop())

    # Unavailable element -> escalates cleanly without infinite loop
    act_missing = AgentAction(action_type=ActionType.CLICK_ELEMENT, params={"target": "NonExistentButton"})
    rec_missing = ag.recover_step(act_missing, VisualObservation(observation_id="obs-1", elements=[]))
    assert rec_missing["recovered"] is False
    assert rec_missing["strategy"] == "element_unavailable"
    assert rec_missing["needs_approval"] is True

    # Stale element -> re-grounds with fresh element_id
    fresh_obs = VisualObservation(
        observation_id="obs-2",
        elements=[UIElement(id="obs-2:uia:1", observation_id="obs-2", name="File", control_type="MenuItem", source="uia", confidence=0.95, x=10, y=10, width=50, height=25)],
    )
    act_stale = AgentAction(action_type=ActionType.CLICK_ELEMENT, params={"target": "File", "element_id": "obs-old:uia:1"})
    rec_fresh = ag.recover_step(act_stale, fresh_obs)
    assert rec_fresh["recovered"] is True
    assert rec_fresh["strategy"] == "reground_element"
    assert rec_fresh["revised_action"]["params"]["element_id"] == "obs-2:uia:1"
