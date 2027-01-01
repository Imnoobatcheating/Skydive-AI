from unittest.mock import MagicMock, patch
from app.action_registry import ActionRegistry
from app.controller import DesktopController, normalize_allowed_app, validate_safe_url
from app.schemas import ActionType, AgentAction, ExecutionMode, RiskLevel
from app.security import SafetyEngine
from app.vision import VisionEngine


def test_chrome_aliases_and_path_rejection():
    for alias in ("chrome", "Chrome", "chrome.exe", "Google Chrome", "google-chrome"):
        assert normalize_allowed_app(alias) == "chrome"

    # Arbitrary executable paths and shell commands must still be rejected
    for bad in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\evil\chrome.exe",
        "powershell.exe",
        "cmd.exe",
    ):
        assert normalize_allowed_app(bad) is None


def test_chrome_already_running_focuses_without_spawning_duplicate():
    ctrl = DesktopController()
    fake_win = {"hwnd": 42, "title": "New Tab - Google Chrome"}
    with patch.object(ctrl, "list_windows", return_value=[fake_win]), \
         patch.object(ctrl, "focus_window", return_value={"ok": True, "window": fake_win}) as mock_focus, \
         patch("subprocess.Popen") as mock_popen:
        res = ctrl.open_app("Google Chrome")
        assert res["ok"] is True
        assert res["already_running"] is True
        mock_focus.assert_called_once_with("New Tab - Google Chrome")
        mock_popen.assert_not_called()


def test_chrome_launches_via_trusted_path_when_not_running():
    ctrl = DesktopController()
    fake_proc = MagicMock(pid=777)
    with patch.object(ctrl, "list_windows", return_value=[]), \
         patch("app.controller.resolve_chrome_executable", return_value=r"C:\Program Files\Google\Chrome\Application\chrome.exe"), \
         patch("subprocess.Popen", return_value=fake_proc) as mock_popen, \
         patch("time.sleep"):
        res = ctrl.open_app("chrome")
        assert res["ok"] is True
        assert res["already_running"] is False
        assert res["pid"] == 777
        mock_popen.assert_called_once_with([r"C:\Program Files\Google\Chrome\Application\chrome.exe"])


def test_url_validation_allows_http_https_and_rejects_unsafe_schemes():
    assert validate_safe_url("https://the-internet.herokuapp.com/")[0] is True
    assert validate_safe_url("http://127.0.0.1:8765/health")[0] is True

    for unsafe in (
        "javascript:alert(1)",
        "file:///C:/Windows/win.ini",
        "data:text/html,<script>alert(1)</script>",
        "vbscript:msgbox(1)",
        "chrome://settings",
        "ftp://example.com/file",
        "https://example.com/foo bar",
        "",
    ):
        ok, err = validate_safe_url(unsafe)
        assert ok is False, f"Expected '{unsafe}' to be rejected"
        assert err

    reg = ActionRegistry(DesktopController(), VisionEngine())
    ok, _ = reg.validate_action(AgentAction(action_type=ActionType.OPEN_URL, params={"url": "javascript:alert(1)"}))
    assert ok is False


def test_open_url_policy_in_normal_and_turbo_modes():
    safety = SafetyEngine()
    safe_nav = AgentAction(action_type=ActionType.OPEN_URL, params={"url": "https://the-internet.herokuapp.com/"}, description="Open test page")
    sens_nav = AgentAction(action_type=ActionType.OPEN_URL, params={"url": "https://shop.example/checkout"}, description="Open checkout")

    # Normal Mode requires confirmation for OPEN_URL
    dec_n, _, _ = safety.evaluate_policy(safe_nav, execution_mode=ExecutionMode.NORMAL, require_confirmation=True)
    assert dec_n == "require_approval"

    # Turbo Mode auto-approves safe http/https navigation
    dec_t, _, _ = safety.evaluate_policy(safe_nav, execution_mode=ExecutionMode.TURBO, require_confirmation=True)
    assert dec_t == "auto"

    # Turbo Mode STILL requires approval for sensitive URLs (checkout/pay/delete/transfer)
    dec_ts, risk_ts, _ = safety.evaluate_policy(sens_nav, execution_mode=ExecutionMode.TURBO, require_confirmation=True)
    assert dec_ts == "require_approval" and risk_ts == RiskLevel.HIGH
