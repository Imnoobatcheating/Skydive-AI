from unittest.mock import patch
from fastapi.testclient import TestClient
from app.config import API_TOKEN
from app.controller import DesktopController
from app.desktop_intelligence import DesktopIntelligence, classify_app_type
from app.main import app
from app.schemas import DesktopSnapshot, WindowInfo
from app.vision import VisionEngine


def test_app_type_classification():
    assert classify_app_type("Notepad.exe") == "editor"
    assert classify_app_type("chrome.exe") == "browser"
    assert classify_app_type("CalculatorApp.exe") == "calculator"
    assert classify_app_type("unknown_app.exe") == "desktop_app"


def test_multi_window_same_process_and_dialog_ownership():
    di = DesktopIntelligence(DesktopController(), VisionEngine())
    fake_windows = [
        WindowInfo(hwnd=101, title="Doc1 - Notepad", pid=500, process_name="Notepad.exe", app_type="editor", is_foreground=True, responsive=True),
        WindowInfo(hwnd=102, title="Doc2 - Notepad", pid=500, process_name="Notepad.exe", app_type="editor", is_foreground=False, responsive=True),
        WindowInfo(hwnd=103, title="Find", pid=500, process_name="Notepad.exe", app_type="editor", is_dialog=True, responsive=True),
        WindowInfo(hwnd=201, title="Google Chrome", pid=800, process_name="chrome.exe", app_type="browser", is_foreground=False, responsive=True),
        WindowInfo(hwnd=202, title="Save As", pid=800, process_name="chrome.exe", app_type="browser", is_dialog=True, responsive=True),
    ]
    with patch.object(di, "_enumerate_windows", return_value=(fake_windows, 0)):
        snap = di.observe(include_uia=False, force=True)
        assert snap.active_window is not None and snap.active_window.hwnd == 101
        assert snap.foreground_app == "Notepad.exe"
        # Same-app windows = 3 Notepad windows (not Chrome)
        assert {w.hwnd for w in snap.same_app_windows} == {101, 102, 103}
        # Only Notepad's dialog (103), NOT Chrome's dialog (202)
        assert [d.hwnd for d in snap.active_dialogs] == [103]


def test_ui_change_detection_windows_menus_controls_and_responsiveness():
    prev = DesktopSnapshot(
        observation_id="d1",
        timestamp=100.0,
        foreground_app="Notepad.exe",
        active_window=WindowInfo(hwnd=101, title="Doc1 - Notepad", pid=500, process_name="Notepad.exe", x=10, y=10, width=800, height=600, is_foreground=True, responsive=True),
        visible_windows=[
            WindowInfo(hwnd=101, title="Doc1 - Notepad", pid=500, process_name="Notepad.exe", is_foreground=True),
        ],
        uia_controls_count=10,
        menus_open=[],
    )
    curr = DesktopSnapshot(
        observation_id="d2",
        timestamp=102.0,
        foreground_app="Notepad.exe",
        active_window=WindowInfo(hwnd=102, title="Doc2 - Notepad", pid=500, process_name="Notepad.exe", x=20, y=20, width=800, height=600, is_foreground=True, responsive=False),
        visible_windows=[
            WindowInfo(hwnd=102, title="Doc2 - Notepad", pid=500, process_name="Notepad.exe", is_foreground=True, responsive=False),
        ],
        uia_controls_count=14,
        menus_open=["Menu"],
    )
    changes = DesktopIntelligence.diff_snapshots(prev, curr)
    types = {c.change_type for c in changes}
    assert "window_opened" in types
    assert "window_closed" in types
    assert "active_window_changed" in types
    assert "menu_opened" in types
    assert "app_unresponsive" in types


def test_stale_window_handle_detection_and_cache_invalidation():
    di = DesktopIntelligence(DesktopController(), VisionEngine())
    w1 = WindowInfo(hwnd=555, title="Doc1 - Notepad", pid=500, process_name="Notepad.exe", is_foreground=True)
    with patch.object(di, "_enumerate_windows", return_value=([w1], 0)) as mock_enum:
        s1 = di.observe(include_uia=False, force=True)
        # Cached within TTL
        s2 = di.observe(include_uia=False, force=False)
        assert s1.observation_id == s2.observation_id
        assert mock_enum.call_count == 1

        # Invalidate cache -> forces fresh observation
        di.invalidate_cache()
        s3 = di.observe(include_uia=False, force=False)
        assert s3.observation_id != s1.observation_id
        assert mock_enum.call_count == 2

    with patch("app.desktop_intelligence.is_valid_window_handle", return_value=False):
        assert di.is_window_stale(555) is True
    with patch("app.desktop_intelligence.is_valid_window_handle", return_value=True):
        assert di.is_window_stale(555, expected_pid=500) is False
        assert di.is_window_stale(555, expected_pid=999) is True
        assert di.is_window_stale(777) is True


def test_desktop_intelligence_api_endpoints():
    client = TestClient(app)
    headers = {"X-Skydive-Token": API_TOKEN}

    r_status = client.get("/api/desktop/status", headers=headers)
    assert r_status.status_code == 200
    assert "visible_window_count" in r_status.json()

    r_wins = client.get("/api/desktop/windows", headers=headers)
    assert r_wins.status_code == 200
    assert isinstance(r_wins.json()["windows"], list)

    r_obs = client.get("/api/desktop/observe?include_uia=false&force=true", headers=headers)
    assert r_obs.status_code == 200
    assert r_obs.json()["observation_id"].startswith("desk-")

    r_chg = client.get("/api/desktop/changes", headers=headers)
    assert r_chg.status_code == 200
    assert isinstance(r_chg.json(), list)
