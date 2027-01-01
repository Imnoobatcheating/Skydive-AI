import pytest
from app.providers import AIProviderManager, extract_json_object
from app.schemas import AppSettings, OperatingMode


def test_extract_json_object_from_markdown():
    raw = '```json\n{"goal":"test","steps":[]}\n```'
    assert extract_json_object(raw) == {"goal": "test", "steps": []}


@pytest.mark.asyncio
async def test_cloud_screenshot_privacy_guard():
    settings = AppSettings(mode=OperatingMode.CLOUD, allow_cloud_screenshots=False)
    pm = AIProviderManager(settings)
    with pytest.raises(PermissionError):
        await pm.chat([{"role": "user", "content": "describe"}], image_base64="AAAA")


def test_hybrid_provider_routing():
    settings = AppSettings(mode=OperatingMode.HYBRID, text_provider="cloud", vision_provider="local")
    pm = AIProviderManager(settings)
    assert pm._select_provider(is_vision=False) == "cloud"
    assert pm._select_provider(is_vision=True) == "local"
