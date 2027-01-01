import json
from unittest.mock import AsyncMock, MagicMock, patch
import httpx
import pytest
from fastapi.testclient import TestClient
from app.config import API_TOKEN
from app.main import app, current_settings
from app.providers import AIProviderManager
from app.schemas import AppSettings, OperatingMode, UIElement, VisualObservation
from app.vision import VisionEngine, detect_tesseract, merge_elements, resolve_ocr_languages


@pytest.mark.asyncio
async def test_vision_model_availability_check():
    pm = AIProviderManager(AppSettings(mode=OperatingMode.LOCAL, local_vision_model="moondream"))
    with patch.object(pm, "list_local_models", new=AsyncMock(return_value=["qwen2.5:1.5b"])):
        avail, models, msg = await pm.check_local_model_available("moondream")
        assert avail is False
        assert "not installed" in msg.lower()
        assert models == ["qwen2.5:1.5b"]

    with patch.object(pm, "list_local_models", new=AsyncMock(return_value=["qwen2.5:1.5b", "moondream:latest"])):
        avail2, _, _ = await pm.check_local_model_available("moondream")
        assert avail2 is True


def test_ollama_image_payload_format():
    body = AIProviderManager.build_ollama_payload(
        model="moondream",
        messages=[{"role": "user", "content": "Describe this screenshot"}],
        image_base64="BASE64DATA",
        json_mode=True,
    )
    assert body["model"] == "moondream"
    assert body["format"] == "json"
    assert body["stream"] is False
    assert body["messages"][0]["images"] == ["BASE64DATA"]
    assert "BASE64DATA" not in body["messages"][0]["content"]


@pytest.mark.asyncio
async def test_invalid_vision_response_raises_error():
    vision = VisionEngine()
    pm = AIProviderManager(AppSettings(mode=OperatingMode.LOCAL, local_vision_model="llava"))
    obs = VisualObservation(observation_id="obs-1", width=1280, height=720)
    with patch.object(pm, "chat", new=AsyncMock(return_value={"content": "not valid json at all", "provider": "local", "model": "llava"})):
        with pytest.raises(ValueError, match="malformed"):
            await vision.analyze_with_vision_model(pm, obs, "AAAA")


@pytest.mark.asyncio
async def test_moondream_plain_text_inference_and_invalid_screenshot():
    vision = VisionEngine()
    pm = AIProviderManager(AppSettings(mode=OperatingMode.LOCAL, local_vision_model="moondream"))
    obs = VisualObservation(observation_id="obs-md", width=1920, height=1080)

    # Invalid base64 screenshot rejected before provider call
    with pytest.raises(ValueError, match="Invalid screenshot"):
        await vision.analyze_with_vision_model(pm, obs, "!!!not-base64!!!")

    # Valid Moondream plain-text description succeeds and sets perception_sources
    mock_resp = {
        "content": "The screenshot shows a Windows Notepad window with File, Edit, and View menus.",
        "provider": "local",
        "model": "moondream",
        "latency_ms": 1420,
    }
    with patch.object(pm, "chat", new=AsyncMock(return_value=mock_resp)):
        out = await vision.analyze_with_vision_model(pm, obs, "AAAA")
        assert "Notepad" in out.vision_summary
        assert out.vision_model == "moondream"
        assert out.vision_latency_ms == 1420
        assert "vision_model" in out.perception_sources


@pytest.mark.asyncio
async def test_ollama_offline_raises_connection_error():
    pm = AIProviderManager(AppSettings(mode=OperatingMode.LOCAL, local_vision_model="moondream"))
    mock_client = AsyncMock()
    mock_client.__aenter__.return_value.post.side_effect = httpx.ConnectError("connection refused")
    with patch("httpx.AsyncClient", return_value=mock_client):
        with pytest.raises(ConnectionError, match="offline"):
            await pm._chat_ollama([{"role": "user", "content": "describe"}], image_base64="AAAA")


def test_screenshot_compression_preserves_aspect_ratio():
    vision = VisionEngine()
    comp = vision.compress_screenshot_for_vision(max_width=768, quality=75)
    assert comp["sent_width"] <= 768
    assert comp["bytes"] > 0
    orig_ratio = comp["width"] / float(comp["height"])
    sent_ratio = comp["sent_width"] / float(comp["sent_height"])
    assert abs(orig_ratio - sent_ratio) < 0.05


@pytest.mark.asyncio
async def test_ollama_timeout_missing_model_and_oom_handling():
    pm = AIProviderManager(AppSettings(mode=OperatingMode.LOCAL, local_vision_model="moondream", vision_timeout_sec=5.0))

    # Timeout
    mock_client_to = AsyncMock()
    mock_client_to.__aenter__.return_value.post.side_effect = httpx.ReadTimeout("timed out")
    with patch("httpx.AsyncClient", return_value=mock_client_to):
        with pytest.raises(TimeoutError, match="timed out"):
            await pm._chat_ollama([{"role": "user", "content": "hi"}], image_base64="AAAA")

    # Missing model (404)
    req = httpx.Request("POST", "http://127.0.0.1:11434/api/chat")
    resp_404 = httpx.Response(404, json={"error": "model 'moondream' not found"}, request=req)
    mock_client_404 = AsyncMock()
    mock_client_404.__aenter__.return_value.post.return_value = resp_404
    with patch("httpx.AsyncClient", return_value=mock_client_404):
        with pytest.raises(LookupError, match="not installed"):
            await pm._chat_ollama([{"role": "user", "content": "hi"}], image_base64="AAAA")

    # Insufficient memory (500 OOM)
    resp_oom = httpx.Response(500, json={"error": "model requires more system memory (4.8 GiB) than is available"}, request=req)
    mock_client_oom = AsyncMock()
    mock_client_oom.__aenter__.return_value.post.return_value = resp_oom
    with patch("httpx.AsyncClient", return_value=mock_client_oom):
        with pytest.raises(MemoryError, match="Insufficient memory"):
            await pm._chat_ollama([{"role": "user", "content": "hi"}], image_base64="AAAA")


def test_ocr_detection_and_vietnamese_language_resolution():
    info = detect_tesseract()
    assert "available" in info and "vietnamese_supported" in info and "setup_instructions" in info
    assert resolve_ocr_languages("eng+vie", ["eng", "vie", "osd"]) == "eng+vie"
    assert resolve_ocr_languages("eng+vie", ["eng"]) == "eng"
    assert resolve_ocr_languages("vie", ["fra"]) == "fra"


def test_duplicate_element_merging_and_confidence_corroboration():
    uia_file = UIElement(
        id="obs-1:uia:1", observation_id="obs-1", name="File", control_type="MenuItem",
        source="uia", confidence=0.95, x=133, y=172, width=52, height=40,
    )
    vis_file = UIElement(
        id="obs-1:vis:1", observation_id="obs-1", name="File", control_type="MenuItem",
        source="vision_model", confidence=0.80, x=134, y=173, width=50, height=39,
    )
    ocr_edit = UIElement(
        id="obs-1:ocr:1", observation_id="obs-1", name="Edit", control_type="Text",
        source="ocr", confidence=0.85, x=195, y=172, width=55, height=40,
    )
    merged = merge_elements([vis_file, uia_file, ocr_edit])
    assert len(merged) == 2
    file_el = next(e for e in merged if e.name == "File")
    assert file_el.source == "uia"
    assert file_el.confidence == 0.98  # corroborated by second source


@pytest.mark.asyncio
async def test_perceive_keeps_uia_working_when_vision_model_missing():
    vision = VisionEngine()
    settings = AppSettings(mode=OperatingMode.LOCAL, local_vision_model="moondream", ocr_enabled=False)
    pm = AIProviderManager(settings)
    ctrl = MagicMock()
    ctrl.get_active_window.return_value = {"title": "Untitled - Notepad", "hwnd": 0}
    ctrl.list_windows.return_value = [{"title": "Untitled - Notepad", "hwnd": 0}]

    with patch.object(pm, "check_local_model_available", new=AsyncMock(return_value=(False, ["qwen2.5:1.5b"], "Model 'moondream' is not installed in Ollama."))):
        obs = await vision.perceive(ctrl, pm, settings, include_ocr=False, use_vision_model=True)
        assert "not installed" in obs.vision_error.lower()
        assert "window_api" in obs.perception_sources
        assert "vision_model" not in obs.perception_sources
        assert any("Notepad" in e.name for e in obs.elements)


def test_vision_analyze_endpoint_enforces_cloud_privacy():
    client = TestClient(app)
    headers = {"X-Skydive-Token": API_TOKEN}
    orig_mode = current_settings.mode
    orig_allow = current_settings.allow_cloud_screenshots
    try:
        current_settings.mode = OperatingMode.CLOUD
        current_settings.allow_cloud_screenshots = False
        r = client.post("/api/vision/analyze", headers=headers)
        assert r.status_code == 403
    finally:
        current_settings.mode = orig_mode
        current_settings.allow_cloud_screenshots = orig_allow
