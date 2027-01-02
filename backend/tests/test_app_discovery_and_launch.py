import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from app.action_registry import ActionRegistry
from app.adaptive_planner import AdaptivePlanner, validate_adaptive_plan
from app.agent import AgentCore, EmergencyStop
from app.app_discovery import (
    AppDiscoveryRegistry,
    DiscoveredApp,
    _build_aliases,
    _discover_start_menu_apps,
    set_app_registry,
    validate_executable_target,
    validate_shortcut_args,
)
from app.controller import DesktopController, normalize_allowed_app
from app.database import Database
from app.intent_engine import IntentEngine
from app.providers import AIProviderManager
from app.schemas import ActionType, AgentAction, AppSettings, IntentType, RiskLevel, TargetCategory, WorldStateSnapshot
from app.security import SafetyEngine
from app.strategy_selector import StrategySelector
from app.target_resolver import TargetResolver
from app.task_memory import TaskMemoryStore
from app.vision import VisionEngine
from app.world_state import WorldStateManager


@pytest.fixture
def isolated_registry(tmp_path: Path):
    """Build an isolated AppDiscoveryRegistry backed by real temporary dummy .exe files (no OS scan, no real launches)."""
    ag_dir = tmp_path / "Programs" / "Antigravity"
    ag_dir.mkdir(parents=True)
    ag_exe = ag_dir / "Antigravity.exe"
    ag_exe.write_bytes(b"MZ")

    vscode_dir = tmp_path / "Program Files" / "Microsoft VS Code"
    vscode_dir.mkdir(parents=True)
    vscode_exe = vscode_dir / "Code.exe"
    vscode_exe.write_bytes(b"MZ")

    vn_dir = tmp_path / "Ứng Dụng Việt" / "Ghi Chú"
    vn_dir.mkdir(parents=True)
    vn_exe = vn_dir / "GhiChu.exe"
    vn_exe.write_bytes(b"MZ")

    dup1_dir = tmp_path / "VendorA" / "Studio"
    dup1_dir.mkdir(parents=True)
    dup1_exe = dup1_dir / "Studio.exe"
    dup1_exe.write_bytes(b"MZ")

    dup2_dir = tmp_path / "VendorB" / "Studio"
    dup2_dir.mkdir(parents=True)
    dup2_exe = dup2_dir / "Studio.exe"
    dup2_exe.write_bytes(b"MZ")

    apps = [
        DiscoveredApp(
            app_id="notepad",
            display_name="Notepad",
            aliases=("notepad", "notepad.exe"),
            source="builtin",
            launch_kind="executable",
            target="notepad.exe",
        ),
        DiscoveredApp(
            app_id="calc",
            display_name="Calculator",
            aliases=("calc", "calc.exe", "calculator", "máy tính"),
            source="builtin",
            launch_kind="executable",
            target="calc.exe",
        ),
        DiscoveredApp(
            app_id="mspaint",
            display_name="Paint",
            aliases=("mspaint", "mspaint.exe", "paint"),
            source="builtin",
            launch_kind="executable",
            target="mspaint.exe",
        ),
        DiscoveredApp(
            app_id="chrome",
            display_name="Google Chrome",
            aliases=("chrome", "chrome.exe", "google chrome", "google-chrome"),
            source="builtin",
            launch_kind="executable",
            target="chrome.exe",
        ),
        DiscoveredApp(
            app_id="antigravity",
            display_name="Antigravity",
            aliases=_build_aliases("Antigravity", str(ag_exe)),
            source="start_menu_user",
            launch_kind="executable",
            target=str(ag_exe),
            working_dir=str(ag_dir),
        ),
        DiscoveredApp(
            app_id="visual-studio-code",
            display_name="Visual Studio Code",
            aliases=_build_aliases("Visual Studio Code", str(vscode_exe)),
            source="start_menu_user",
            launch_kind="executable",
            target=str(vscode_exe),
            working_dir=str(vscode_dir),
        ),
        DiscoveredApp(
            app_id="ghi-chú-việt",
            display_name="Ghi Chú Việt",
            aliases=_build_aliases("Ghi Chú Việt", str(vn_exe)),
            source="start_menu_user",
            launch_kind="executable",
            target=str(vn_exe),
            working_dir=str(vn_dir),
        ),
        # Duplicate target (same exe as Antigravity) should deduplicate cleanly
        DiscoveredApp(
            app_id="antigravity",
            display_name="Antigravity",
            aliases=("antigravity",),
            source="start_menu_common",
            launch_kind="executable",
            target=str(ag_exe),
        ),
        # Two genuinely different executables both named "Studio" -> ambiguous
        DiscoveredApp(
            app_id="studio",
            display_name="Studio",
            aliases=("studio", "studio.exe"),
            source="start_menu_user",
            launch_kind="executable",
            target=str(dup1_exe),
        ),
        DiscoveredApp(
            app_id="studio",
            display_name="Studio",
            aliases=("studio", "studio.exe"),
            source="start_menu_common",
            launch_kind="executable",
            target=str(dup2_exe),
        ),
        # UWP Store app
        DiscoveredApp(
            app_id="spotify-music",
            display_name="Spotify Music",
            aliases=("spotify", "spotify music"),
            source="store_app",
            launch_kind="uwp",
            target="SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify",
        ),
    ]

    reg = AppDiscoveryRegistry(ttl_seconds=60.0, refresh_cooldown_seconds=0.0, discovery_fn=lambda: list(apps))
    set_app_registry(reg)
    try:
        yield reg, apps, ag_exe, vscode_exe, vn_exe
    finally:
        set_app_registry(None)


def test_resolve_by_name_alias_case_insensitive_and_vietnamese(isolated_registry):
    reg, _, ag_exe, vscode_exe, vn_exe = isolated_registry

    # Exact & case-insensitive
    r1 = reg.resolve("Antigravity")
    assert r1.ok and r1.app is not None
    assert r1.app.app_id == "antigravity"
    assert r1.app.target == str(ag_exe)

    r2 = reg.resolve("aNtIgRaViTy")
    assert r2.ok and r2.app is not None and r2.app.app_id == "antigravity"

    # Alias: VS Code -> Visual Studio Code (with spaces in path)
    r3 = reg.resolve("VS Code")
    assert r3.ok and r3.app is not None
    assert r3.app.app_id == "visual-studio-code"
    assert r3.app.target == str(vscode_exe)
    assert "Program Files" in r3.app.target

    r4 = reg.resolve("vscode")
    assert r4.ok and r4.app is not None and r4.app.app_id == "visual-studio-code"

    # Vietnamese name & path with spaces
    r5 = reg.resolve("ghi chú việt")
    assert r5.ok and r5.app is not None
    assert r5.app.target == str(vn_exe)


def test_legacy_aliases_remain_compatible(isolated_registry):
    assert normalize_allowed_app("Notepad") == "notepad"
    assert normalize_allowed_app("notepad.exe") == "notepad"
    assert normalize_allowed_app("Calculator") == "calc"
    assert normalize_allowed_app("calc") == "calc"
    assert normalize_allowed_app("Paint") == "mspaint"
    assert normalize_allowed_app("mspaint.exe") == "mspaint"
    assert normalize_allowed_app("Google Chrome") == "chrome"


def test_nonexistent_app_returns_not_found_without_inventing_path(isolated_registry):
    reg, *_ = isolated_registry
    res = reg.resolve("DefinitelyNotInstalledApp999")
    assert res.status == "not_found"
    assert res.app is None
    assert "not found" in res.error.lower() or "not installed" in res.error.lower()


def test_duplicate_app_names_require_disambiguation(isolated_registry):
    reg, *_ = isolated_registry
    res = reg.resolve("Studio")
    assert res.status == "ambiguous"
    assert res.app is None
    assert len(res.candidates) == 2
    assert "multiple installed applications" in res.error.lower()

    # ActionRegistry must refuse to pick blindly
    action_reg = ActionRegistry(DesktopController(), VisionEngine())
    ok, err = action_reg.validate_action(AgentAction(action_type=ActionType.OPEN_APP, params={"app": "Studio"}))
    assert ok is False
    assert "multiple" in err.lower()

    # Explicit disambiguated app_id succeeds
    chosen_id = res.candidates[0].app_id
    r_exact = reg.resolve(chosen_id)
    assert r_exact.ok and r_exact.app is not None and r_exact.app.app_id == chosen_id


def test_broken_shortcut_and_unsafe_shortcut_rejected_during_discovery(tmp_path: Path):
    menu_dir = tmp_path / "StartMenu"
    menu_dir.mkdir()
    good_exe = tmp_path / "Apps" / "Good App" / "GoodApp.exe"
    good_exe.parent.mkdir(parents=True)
    good_exe.write_bytes(b"MZ")
    bat_file = tmp_path / "Apps" / "evil.bat"
    bat_file.write_text("@echo off\n", encoding="utf-8")

    # Create dummy .lnk files (content read via mock lnk_reader)
    links = {
        "Good App.lnk": (str(good_exe), "--profile default", str(good_exe.parent)),
        "Broken App.lnk": (str(tmp_path / "Missing" / "Deleted.exe"), "", ""),
        "Corrupt.lnk": None,
        "Evil PowerShell.lnk": (r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe", "-NoProfile", ""),
        "Evil Batch.lnk": (str(bat_file), "", ""),
        "Injected Args.lnk": (str(good_exe), "--open && cmd.exe /c whoami", ""),
        "Encoded Args.lnk": (str(good_exe), "-EncodedCommand SQBFAFgA", ""),
        "Uninstall Good App.lnk": (str(good_exe), "--uninstall", ""),
    }
    for name in links:
        (menu_dir / name).write_bytes(b"LNK")

    discovered = _discover_start_menu_apps(
        menu_dirs=[("start_menu_user", menu_dir)],
        lnk_reader=lambda p: links.get(p.name),
    )
    assert len(discovered) == 1
    assert discovered[0].display_name == "Good App"
    assert discovered[0].target == str(good_exe)
    assert discovered[0].args == ("--profile", "default")


def test_command_injection_and_blocked_targets_rejected(isolated_registry):
    action_reg = ActionRegistry(DesktopController(), VisionEngine())
    malicious_inputs = [
        "cmd",
        "cmd.exe",
        "powershell",
        "powershell.exe",
        "pwsh",
        "regedit",
        "mshta",
        "wscript.exe",
        "antigravity && calc",
        "notepad; whoami",
        "notepad | calc",
        "$(calc)",
        r"C:\Windows\System32\notepad.exe",
        r"..\Antigravity.exe",
        "/usr/bin/notepad",
        'notepad" --evil',
    ]
    for bad in malicious_inputs:
        ok, err = action_reg.validate_action(AgentAction(action_type=ActionType.OPEN_APP, params={"app": bad}))
        assert ok is False, f"Expected '{bad}' to be rejected"
        assert "unsupported" in err.lower()

    # Direct shortcut validator checks
    assert validate_shortcut_args("--normal-flag value")[0] is True
    assert validate_shortcut_args("foo && bar")[0] is False
    assert validate_shortcut_args("/c dir")[0] is False
    assert validate_executable_target(r"C:\Windows\System32\cmd.exe", require_exists=False)[0] is False


def test_deleted_target_after_planning_fails_cleanly_before_launch(isolated_registry):
    reg, _, ag_exe, _, _ = isolated_registry
    ctrl = DesktopController()

    # Plan/validate succeeds while exe exists
    action_reg = ActionRegistry(ctrl, VisionEngine())
    action = AgentAction(action_type=ActionType.OPEN_APP, params={"app": "Antigravity"})
    ok, err = action_reg.validate_action(action)
    assert ok is True and err == ""
    assert action.params["app"] == "antigravity"

    # Simulate uninstall after planning
    ag_exe.unlink()

    with patch("app.controller.subprocess.Popen") as mock_popen:
        res = ctrl.open_app("antigravity")
        assert res["ok"] is False
        assert "no longer available" in res["error"].lower() or "does not exist" in res["error"].lower()
        mock_popen.assert_not_called()


def test_cache_refreshes_for_newly_installed_app(tmp_path: Path):
    installed: list[DiscoveredApp] = []
    new_exe = tmp_path / "NewTool.exe"
    new_exe.write_bytes(b"MZ")

    reg = AppDiscoveryRegistry(ttl_seconds=300.0, refresh_cooldown_seconds=0.0, discovery_fn=lambda: list(installed))
    assert reg.resolve("NewTool").status == "not_found"

    # Simulate user installing NewTool
    installed.append(
        DiscoveredApp(
            app_id="newtool",
            display_name="NewTool",
            aliases=("newtool", "newtool.exe"),
            source="start_menu_user",
            launch_kind="executable",
            target=str(new_exe),
        )
    )
    res = reg.resolve("NewTool")
    assert res.ok and res.app is not None and res.app.target == str(new_exe)


def test_uwp_store_app_launches_safely_with_shell_false(isolated_registry):
    ctrl = DesktopController()
    fake_proc = MagicMock(pid=4321)
    with patch("app.controller.subprocess.Popen", return_value=fake_proc) as mock_popen, patch("app.controller.time.sleep"):
        res = ctrl.open_app("Spotify")
        assert res["ok"] is True
        assert res["app"] == "spotify-music"
        mock_popen.assert_called_once_with(
            ["explorer.exe", r"shell:AppsFolder\SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify"],
            shell=False,
        )


@pytest.mark.asyncio
async def test_end_to_end_planner_validator_executor_opens_antigravity(isolated_registry, tmp_path: Path):
    _, _, ag_exe, _, _ = isolated_registry

    # 1. TargetResolver & IntentEngine classify "Mở Antigravity" as supported OPEN_APPLICATION
    resolved = TargetResolver.resolve("Mở Antigravity")
    assert resolved.category == TargetCategory.DESKTOP_APP
    assert resolved.supported is True
    assert resolved.canonical_name == "antigravity"

    intent = IntentEngine().classify_deterministic("Mở Antigravity")
    assert intent.intent_type == IntentType.OPEN_APPLICATION
    assert intent.target_application == "antigravity"
    assert intent.requires_clarification is False

    # 2. AdaptivePlanner builds & validates a valid open_app stage for Antigravity
    ctrl = DesktopController()
    vis = VisionEngine()
    action_reg = ActionRegistry(ctrl, vis)
    ws = MagicMock(spec=WorldStateManager)
    snap = WorldStateSnapshot(stale=False)
    ws.get_current_world_state.return_value = snap
    planner = AdaptivePlanner(ws, StrategySelector(), action_reg, TaskMemoryStore())
    adaptive_plan = planner.build_plan("goal-ag-1", intent, [], world_state_snap=snap)
    ok_ap, ap_errs = validate_adaptive_plan(adaptive_plan, action_reg)
    assert ok_ap is True, f"Unexpected adaptive plan errors: {ap_errs}"
    assert any(st.action_type == ActionType.OPEN_APP and st.action_params.get("app") == "antigravity" for st in adaptive_plan.stages)

    # 3. AgentCore.create_plan -> ActionRegistry.validate_action -> SafetyEngine -> DesktopController.open_app
    db = Database(tmp_path / "e2e_ag.db")
    pm = AIProviderManager(AppSettings())
    llm_plan = {
        "goal": "Open Antigravity",
        "reasoning": "Launch installed Antigravity desktop app.",
        "steps": [
            {
                "action_type": "open_app",
                "params": {"app": "Antigravity"},
                "description": "Open Antigravity",
                "expected_result": "Antigravity window opens",
                "confidence": 0.95,
            }
        ],
    }
    mock_chat = AsyncMock(return_value={"content": json.dumps(llm_plan)})
    fake_proc = MagicMock(pid=9876)
    with patch.object(pm, "chat", new=mock_chat), patch("app.controller.subprocess.Popen", return_value=fake_proc) as mock_popen, patch("app.controller.time.sleep"):
        agent = AgentCore(db, pm, action_reg, SafetyEngine(), EmergencyStop())
        plan = await agent.create_plan("Mở Antigravity")
        assert len(plan.steps) == 1
        step = plan.steps[0]
        assert step.action_type == ActionType.OPEN_APP
        assert step.params["app"] == "antigravity"
        assert step.risk_level == RiskLevel.LOW

        exec_res = action_reg.execute(step)
        assert exec_res["ok"] is True
        assert exec_res["app"] == "antigravity"
        assert exec_res["pid"] == 9876
        mock_popen.assert_called_once_with([str(ag_exe)], shell=False, cwd=str(ag_exe.parent))
