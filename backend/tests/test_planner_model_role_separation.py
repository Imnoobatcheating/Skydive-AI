import json
from unittest.mock import AsyncMock, patch
import httpx
import pytest
from app.action_registry import ActionRegistry
from app.agent import AgentCore, EmergencyStop
from app.controller import DesktopController
from app.database import Database
from app.providers import AIProviderManager
from app.schemas import AppSettings, OperatingMode, VisualObservation
from app.security import SafetyEngine
from app.vision import VisionEngine


@pytest.mark.asyncio
async def test_planner_always_uses_qwen_even_when_screenshot_attached(tmp_path):
    """Planner MUST always invoke text role (qwen2.5:1.5b), never switching planner to vision model or llava."""
    db = Database(tmp_path / "role.db")
    settings = AppSettings(mode=OperatingMode.LOCAL, local_model="qwen2.5:1.5b", local_vision_model="moondream")
    pm = AIProviderManager(settings, config_source="sqlite")
    vision = VisionEngine()
    ag = AgentCore(db, pm, ActionRegistry(DesktopController(), vision), SafetyEngine(), EmergencyStop())

    sent_payloads = []

    async def fake_post(url, json=None, **kwargs):
        sent_payloads.append(json)
        req = httpx.Request("POST", url)
        if json["model"] == "moondream":
            return httpx.Response(200, json={"message": {"content": "Chrome browser visible."}}, request=req)
        plan_json = {
            "goal": "Open Chrome",
            "reasoning": "Launch Chrome",
            "steps": [{"action_type": "open_app", "params": {"app": "chrome"}, "description": "Open Chrome"}],
        }
        return httpx.Response(200, json={"message": {"content": __import__("json").dumps(plan_json)}}, request=req)

    mock_client = AsyncMock()
    mock_client.__aenter__.return_value.post.side_effect = fake_post

    with patch("httpx.AsyncClient", return_value=mock_client), patch("app.scheduler.get_free_ram_gb", return_value=4.0):
        # Even with image_base64 attached, vision analyzes image separately with moondream,
        # and planner ALWAYS calls qwen2.5:1.5b with NO images attached!
        plan = await ag.create_plan("Open Chrome", image_base64="AAAA")
        assert len(plan.steps) == 1
        assert plan.steps[0].params["app"] == "chrome"
        assert len(sent_payloads) == 2
        assert sent_payloads[0]["model"] == "moondream"
        assert sent_payloads[1]["model"] == "qwen2.5:1.5b"
        assert "images" not in sent_payloads[1]["messages"][-1]
        assert pm.last_request_trace["caller"] == "AgentCore.create_plan"
        assert pm.last_request_trace["role"] == "text"
        assert pm.last_request_trace["actual_model"] == "qwen2.5:1.5b"


@pytest.mark.asyncio
async def test_uia_first_planning_without_screenshot_never_invokes_moondream_or_llava(tmp_path):
    db = Database(tmp_path / "uia_first.db")
    settings = AppSettings(mode=OperatingMode.LOCAL, local_model="qwen2.5:1.5b", local_vision_model="moondream")
    pm = AIProviderManager(settings, config_source="sqlite")
    ag = AgentCore(db, pm, ActionRegistry(DesktopController(), VisionEngine()), SafetyEngine(), EmergencyStop())

    called_models = []

    async def fake_post(url, json=None, **kwargs):
        called_models.append(json["model"])
        req = httpx.Request("POST", url)
        plan_json = {
            "goal": "Open Chrome",
            "reasoning": "Launch Chrome",
            "steps": [{"action_type": "open_app", "params": {"app": "chrome"}, "description": "Open Chrome"}],
        }
        return httpx.Response(200, json={"message": {"content": __import__("json").dumps(plan_json)}}, request=req)

    mock_client = AsyncMock()
    mock_client.__aenter__.return_value.post.side_effect = fake_post

    with patch("httpx.AsyncClient", return_value=mock_client), patch("app.scheduler.get_free_ram_gb", return_value=4.0):
        await ag.create_plan("Open Chrome and go to example.com", image_base64=None)
        assert called_models == ["qwen2.5:1.5b"]
        assert "moondream" not in called_models
        assert "llava" not in called_models


@pytest.mark.asyncio
async def test_text_role_rejects_image_base64_directly():
    pm = AIProviderManager(AppSettings(mode=OperatingMode.LOCAL, local_model="qwen2.5:1.5b", local_vision_model="moondream"))
    with pytest.raises(ValueError, match="Model-role violation"):
        await pm.chat([{"role": "user", "content": "hi"}], image_base64="AAAA", role="text")


@pytest.mark.asyncio
async def test_missing_moondream_produces_vision_specific_error_and_offline_produces_connection_error():
    pm = AIProviderManager(AppSettings(mode=OperatingMode.LOCAL, local_model="qwen2.5:1.5b", local_vision_model="moondream"))
    req = httpx.Request("POST", "http://127.0.0.1:11434/api/chat")

    # Missing moondream -> vision-specific LookupError
    mock_404 = AsyncMock()
    mock_404.__aenter__.return_value.post.return_value = httpx.Response(404, json={"error": "model 'moondream' not found"}, request=req)
    with patch("httpx.AsyncClient", return_value=mock_404):
        with pytest.raises(LookupError, match="vision model 'moondream'"):
            await pm.chat([{"role": "user", "content": "describe"}], image_base64="AAAA", role="vision")

    # Ollama offline -> ConnectionError
    mock_off = AsyncMock()
    mock_off.__aenter__.return_value.post.side_effect = httpx.ConnectError("connection refused")
    with patch("httpx.AsyncClient", return_value=mock_off):
        with pytest.raises(ConnectionError, match="offline"):
            await pm.chat([{"role": "user", "content": "plan"}], role="text")


def test_sqlite_and_runtime_settings_agree_across_restart(tmp_path):
    db_path = tmp_path / "restart_roles.db"
    db1 = Database(db_path)
    s1 = AppSettings(mode=OperatingMode.LOCAL, local_model="qwen2.5:1.5b", local_vision_model="moondream")
    db1.save_setting("app_settings", s1.model_dump())

    # Simulate restart loading from SQLite
    db2 = Database(db_path)
    loaded = AppSettings(**db2.load_setting("app_settings"))
    pm = AIProviderManager(loaded, config_source="sqlite")
    assert pm.settings.local_model == "qwen2.5:1.5b"
    assert pm.settings.local_vision_model == "moondream"
    assert pm.config_source == "sqlite"


@pytest.mark.asyncio
async def test_planner_timeout_diagnostics_bounded_options_and_single_recovery_retry(tmp_path):
    db = Database(tmp_path / "timeout_rec.db")
    settings = AppSettings(mode=OperatingMode.LOCAL, local_model="qwen2.5:1.5b", local_vision_model="moondream")
    pm = AIProviderManager(settings, config_source="sqlite")
    ag = AgentCore(db, pm, ActionRegistry(DesktopController(), VisionEngine()), SafetyEngine(), EmergencyStop())

    plan_json = {
        "goal": "Open Chrome",
        "steps": [{"action_type": "open_url", "params": {"url": "https://the-internet.herokuapp.com/add_remove_elements/"}, "description": "Open page"}],
    }
    calls = []

    async def fake_post(url, json=None, **kwargs):
        calls.append(json)
        if len(calls) == 1:
            raise httpx.ReadTimeout("cold load timeout")
        req = httpx.Request("POST", url)
        return httpx.Response(
            200,
            json={
                "message": {"content": __import__("json").dumps(plan_json)},
                "load_duration": 150_000_000,
                "prompt_eval_duration": 300_000_000,
                "eval_duration": 1_200_000_000,
                "eval_count": 42,
            },
            request=req,
        )

    mock_client = AsyncMock()
    mock_client.__aenter__.return_value.post.side_effect = fake_post

    with patch("httpx.AsyncClient", return_value=mock_client), \
         patch.object(pm.scheduler, "release_model", new=AsyncMock(return_value=True)) as mock_rel:
        plan = await ag.create_plan("Open Chrome Add/Remove Elements")
        assert len(plan.steps) == 1
        assert len(calls) == 2
        # Verify bounded num_predict & low temperature options were sent
        assert calls[1]["options"]["num_predict"] == 640
        assert calls[1]["options"]["temperature"] == 0.1
        # Verify idle vision model was released on timeout before retry
        mock_rel.assert_awaited_once_with("moondream", settings.ollama_endpoint)
        # Verify detailed timing breakdown in trace
        tr = pm.last_request_trace
        assert tr["model_load_ms"] == 150
        assert tr["prompt_eval_ms"] == 300
        assert tr["inference_ms"] == 1200
        assert tr["eval_tokens"] == 42
        assert "queue_wait_ms" in tr
