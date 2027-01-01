from unittest.mock import AsyncMock, patch
import pytest
from app.providers import AIProviderManager
from app.schemas import AppSettings, OperatingMode


@pytest.mark.asyncio
async def test_moondream_installed_and_selected():
    pm = AIProviderManager(AppSettings(mode=OperatingMode.LOCAL, local_model="qwen2.5:1.5b", local_vision_model="moondream"))
    with patch.object(pm, "list_local_models", new=AsyncMock(return_value=["qwen2.5:1.5b", "moondream:latest"])):
        insp = await pm.inspect_local_vision_models("moondream")
        assert insp["ollama_connected"] is True
        assert insp["available"] is True
        assert insp["configured_model"] == "moondream"
        assert "moondream:latest" in insp["installed_vision_models"]


@pytest.mark.asyncio
async def test_llava_missing_reports_available_moondream_alternative():
    pm = AIProviderManager(AppSettings(mode=OperatingMode.LOCAL, local_model="qwen2.5:1.5b", local_vision_model="llava"))
    with patch.object(pm, "list_local_models", new=AsyncMock(return_value=["qwen2.5:1.5b", "moondream:latest"])):
        insp = await pm.inspect_local_vision_models("llava")
        assert insp["ollama_connected"] is True
        assert insp["available"] is False
        assert "llava" in insp["message"]
        assert "moondream:latest" in insp["message"]
        assert insp["installed_vision_models"] == ["moondream:latest"]


@pytest.mark.asyncio
async def test_missing_configured_model_when_no_vision_models_installed():
    pm = AIProviderManager(AppSettings(mode=OperatingMode.LOCAL, local_vision_model="llava"))
    with patch.object(pm, "list_local_models", new=AsyncMock(return_value=["qwen2.5:1.5b"])):
        insp = await pm.inspect_local_vision_models("llava")
        assert insp["ollama_connected"] is True
        assert insp["available"] is False
        assert insp["installed_vision_models"] == []
        assert "no vision-capable local models" in insp["message"].lower()


@pytest.mark.asyncio
async def test_ollama_unavailable_reported_cleanly():
    pm = AIProviderManager(AppSettings(mode=OperatingMode.LOCAL, local_vision_model="moondream"))
    with patch.object(pm, "list_local_models", new=AsyncMock(side_effect=ConnectionError("refused"))):
        insp = await pm.inspect_local_vision_models("moondream")
        assert insp["ollama_connected"] is False
        assert insp["available"] is False
        assert "unreachable" in insp["message"].lower()


def test_text_and_vision_model_selection_independent():
    s = AppSettings(mode=OperatingMode.LOCAL, local_model="qwen2.5:1.5b", local_vision_model="moondream")
    assert s.local_model == "qwen2.5:1.5b"
    assert s.local_vision_model == "moondream"
    assert AIProviderManager.detect_capabilities(s.local_model, "local")["supports_vision"] is False
    assert AIProviderManager.detect_capabilities(s.local_vision_model, "local")["supports_vision"] is True
