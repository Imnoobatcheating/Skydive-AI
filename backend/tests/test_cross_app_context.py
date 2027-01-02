import time
import pytest

from app.interaction_contracts import AppContextState, InteractionBackendType, UnifiedObservation
from app.schemas import WindowInfo
from app.task_memory import TaskMemoryStore


def _make_obs(
    *,
    obs_id: str,
    app_id: str,
    process_name: str,
    hwnd: int,
    pid: int,
    title: str,
    app_type: str = "desktop_app",
    page_url: str = "",
    timestamp: float | None = None,
    max_age_sec: float = 5.0,
    stale: bool = False,
) -> UnifiedObservation:
    win = WindowInfo(
        hwnd=hwnd,
        title=title,
        pid=pid,
        process_name=process_name,
        app_type=app_type,
        is_foreground=True,
    )
    return UnifiedObservation(
        observation_id=obs_id,
        app_id=app_id,
        window=win,
        page_url=page_url,
        url_verified=bool(page_url),
        timestamp=time.time() if timestamp is None else timestamp,
        max_age_sec=max_age_sec,
        stale=stale,
        confidence=0.95,
        source_backend=InteractionBackendType.BROWSER_DOM if app_type == "browser" else InteractionBackendType.WINDOWS_UIA,
    )


def test_register_switch_retrieve_and_preserve_original_goal():
    tm = TaskMemoryStore()
    goal = "Open YouTube, find Fabric 1.21.11 tutorial, and save notes in Notepad"
    tm.create("task-1", goal)

    chrome_obs = _make_obs(
        obs_id="uobs-c1",
        app_id="chrome",
        process_name="chrome.exe",
        hwnd=1001,
        pid=5001,
        title="YouTube - Google Chrome",
        app_type="browser",
        page_url="https://www.youtube.com/results?search_query=fabric+1.21.11",
    )
    notepad_obs = _make_obs(
        obs_id="uobs-n1",
        app_id="notepad",
        process_name="notepad.exe",
        hwnd=2002,
        pid=6002,
        title="Untitled - Notepad",
        app_type="editor",
    )

    c_ctx = tm.register_app_context("task-1", chrome_obs, task_relationship="primary_target", pending_next_action="select_video")
    assert c_ctx is not None
    assert c_ctx.app_id == "chrome"
    assert c_ctx.hwnd == 1001 and c_ctx.pid == 5001
    assert c_ctx.current_url == "https://www.youtube.com/results?search_query=fabric+1.21.11"

    n_ctx = tm.register_app_context("task-1", notepad_obs, task_relationship="output_target")
    assert n_ctx is not None and n_ctx.app_id == "notepad"

    # Switch back to Chrome -> requires re-observation, preserves original goal & visited order
    switched = tm.switch_active_app("task-1", "chrome", pending_next_action="open_selected_video")
    assert switched is not None
    assert switched.stale is True
    assert switched.requires_reobservation is True
    assert switched.pending_next_action == "open_selected_video"

    rec = tm.get("task-1")
    assert rec is not None
    assert rec.user_goal == goal
    assert rec.active_application == "chrome"
    assert rec.visited_applications == ["chrome", "notepad"]


def test_task_isolation_and_missing_context_handling():
    tm = TaskMemoryStore()
    tm.create("task-A", "Task A")
    tm.create("task-B", "Task B")

    tm.register_app_context(
        "task-A",
        AppContextState(task_id="task-A", app_id="chrome", app_type="browser", hwnd=111, pid=222, current_url="https://a.example"),
    )

    # Task B cannot see Task A's context
    assert tm.get_app_context("task-B", "chrome") is None
    assert tm.get_app_context("task-A", "chrome") is not None

    # Missing task or missing app handled gracefully
    assert tm.get_app_context("nonexistent-task", "chrome") is None
    assert tm.get_app_context("task-A", "notepad") is None
    assert tm.switch_active_app("task-A", "notepad") is None
    assert tm.update_app_context("task-A", "notepad", verified_state="x") is None
    assert tm.mark_app_context_stale("nonexistent-task") is False


def test_stale_observation_hwnd_change_and_process_mismatch_invalidation():
    tm = TaskMemoryStore()
    tm.create("task-inv", "Check invalidation")
    now = time.time()

    # 1. TTL expiration marks context stale automatically
    tm.register_app_context(
        "task-inv",
        _make_obs(
            obs_id="uobs-old",
            app_id="chrome",
            process_name="chrome.exe",
            hwnd=3001,
            pid=7001,
            title="Chrome",
            app_type="browser",
            page_url="https://youtube.com",
            timestamp=now - 10.0,
            max_age_sec=2.0,
        ),
    )
    stale_ctx = tm.get_app_context("task-inv", "chrome", check_freshness=True)
    assert stale_ctx is not None and stale_ctx.stale is True and stale_ctx.requires_reobservation is True

    # 2. HWND change invalidates old window-specific context
    tm.register_app_context(
        "task-inv",
        _make_obs(obs_id="uobs-fresh", app_id="chrome", process_name="chrome.exe", hwnd=3001, pid=7001, title="Chrome", app_type="browser", timestamp=now),
    )
    ok_hwnd, msg_hwnd = tm.validate_app_context_identity("task-inv", "chrome", observed_hwnd=9999, observed_pid=7001, observed_process="chrome.exe")
    assert ok_hwnd is False
    assert "3001" in msg_hwnd and "9999" in msg_hwnd
    ctx_after_hwnd = tm.get_app_context("task-inv", "chrome", check_freshness=False)
    assert ctx_after_hwnd is not None and ctx_after_hwnd.hwnd == 0 and ctx_after_hwnd.stale is True

    # 3. Process identity mismatch invalidates context
    tm.register_app_context(
        "task-inv",
        _make_obs(obs_id="uobs-ag", app_id="antigravity", process_name="Antigravity.exe", hwnd=4001, pid=8001, title="Workspace", timestamp=now),
    )
    ok_proc, msg_proc = tm.validate_app_context_identity("task-inv", "antigravity", observed_hwnd=4001, observed_pid=8001, observed_process="other.exe")
    assert ok_proc is False
    assert "mismatch" in msg_proc.lower()
    ctx_after_proc = tm.get_app_context("task-inv", "antigravity", check_freshness=False)
    assert ctx_after_proc is not None and ctx_after_proc.hwnd == 0 and ctx_after_proc.pid == 0 and ctx_after_proc.stale is True


def test_verified_vs_unverified_progress_and_monotonic_timestamp_guard():
    tm = TaskMemoryStore()
    tm.create("task-prog", "Verify progress separation")
    t_newer = time.time()
    t_older = t_newer - 5.0

    tm.register_app_context(
        "task-prog",
        _make_obs(obs_id="uobs-new", app_id="chrome", process_name="chrome.exe", hwnd=5001, pid=9001, title="Newer Page", app_type="browser", page_url="https://youtube.com/watch?v=abc", timestamp=t_newer),
    )
    tm.update_app_context(
        "task-prog",
        "chrome",
        verified_state="Opened YouTube watch page",
        unverified_note="Assumed video is playing",
    )

    ctx = tm.get_app_context("task-prog", "chrome", check_freshness=False)
    assert ctx is not None
    assert ctx.last_verified_state == "Opened YouTube watch page"
    assert ctx.verified_progress == ["Opened YouTube watch page"]
    assert ctx.unverified_notes == ["Assumed video is playing"]
    assert "Assumed video is playing" not in ctx.verified_progress

    # Older observation MUST NOT overwrite newer context
    older_obs = _make_obs(
        obs_id="uobs-stale-old",
        app_id="chrome",
        process_name="chrome.exe",
        hwnd=5001,
        pid=9001,
        title="Older Home Page",
        app_type="browser",
        page_url="https://youtube.com/",
        timestamp=t_older,
    )
    kept = tm.register_app_context("task-prog", older_obs)
    assert kept is not None
    assert kept.observation_id == "uobs-new"
    assert kept.current_url == "https://youtube.com/watch?v=abc"

    kept2 = tm.update_app_context("task-prog", "chrome", observation=older_obs)
    assert kept2 is not None and kept2.observation_id == "uobs-new"


def test_sensitive_redaction_cleanup_and_existing_task_memory_regression():
    tm = TaskMemoryStore()
    tm.create("task-sec", "Security & cleanup test")

    tm.register_app_context(
        "task-sec",
        AppContextState(
            task_id="task-sec",
            app_id="chrome",
            app_type="browser",
            hwnd=6001,
            pid=9100,
            window_title="Sign In - password=SuperSecret99",
            ui_context_summary="User entered token=abc123xyz and otp=654321",
            observed_at=time.time(),
        ),
    )
    ctx = tm.get_app_context("task-sec", "chrome", check_freshness=False)
    assert ctx is not None
    dumped = ctx.model_dump_json()
    assert "SuperSecret99" not in dumped
    assert "abc123xyz" not in dumped
    assert "654321" not in dumped
    assert "[REDACTED]" in dumped

    # Existing TaskMemory regression: record_step strips secrets/base64, verified_urls works, clear removes everything
    tm.record_step(
        "task-sec",
        0,
        "open_url",
        "completed",
        "Opened page",
        details={"password": "leak", "otp": "111222", "screenshot_base64": "AAAA", "url": "https://example.com"},
    )
    tm.record_verified_url("task-sec", "https://www.example.com/")
    assert tm.has_verified_url("task-sec", "https://example.com") is True
    rec = tm.get("task-sec")
    assert rec is not None
    step_details = rec.completed_steps[0]["details"]
    assert "password" not in step_details and "otp" not in step_details and "screenshot_base64" not in step_details

    # Clearing task-scoped context on completion/cancellation removes all app contexts
    tm.clear_app_contexts("task-sec")
    assert tm.get_app_context("task-sec", "chrome") is None
    tm.clear("task-sec")
    assert tm.get("task-sec") is None
