from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path

import httpx
import pytest


BACKEND_EXE = Path(__file__).resolve().parent.parent / "dist" / "skydive-backend" / "skydive-backend.exe"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(port: int, timeout: float = 20.0) -> dict:
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
            if r.status_code == 200:
                return r.json()
        except Exception as exc:
            last_err = exc
        time.sleep(0.25)
    raise AssertionError(f"Backend did not become healthy on port {port}: {last_err}")


def test_config_honors_skydive_data_dir_env(tmp_path):
    """config.py must store SQLite DB inside SKYDIVE_DATA_DIR outside install folders."""
    custom_dir = tmp_path / "appdata_skydive" / "data"
    env = os.environ.copy()
    env["SKYDIVE_DATA_DIR"] = str(custom_dir)
    # Run in an isolated Python subprocess so module-level config evaluates cleanly
    code = (
        "from app import config; "
        "print(str(config.DATA_DIR)); "
        "print(str(config.DB_PATH))"
    )
    res = subprocess.run(
        [str(Path(__file__).resolve().parent.parent / ".venv" / "Scripts" / "python.exe"), "-c", code],
        cwd=str(Path(__file__).resolve().parent.parent),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [l.strip() for l in res.stdout.strip().splitlines() if l.strip()]
    assert Path(lines[0]).resolve() == custom_dir.resolve()
    assert Path(lines[1]).resolve() == (custom_dir / "skydive.db").resolve()
    assert custom_dir.exists()


@pytest.mark.skipif(not BACKEND_EXE.exists(), reason="Standalone skydive-backend.exe not built yet")
def test_standalone_backend_exe_lifecycle_persistence_and_clean_shutdown(tmp_path):
    """Verify bundled skydive-backend.exe starts without venv, persists SQLite across restarts, and exits cleanly."""
    data_dir = tmp_path / "user_data"
    port = _free_port()
    token = "test-pkg-lifecycle-token-998877"
    env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
        "PATH": os.environ.get("PATH", ""),
        "TEMP": str(tmp_path),
        "TMP": str(tmp_path),
        "SKYDIVE_HOST": "127.0.0.1",
        "SKYDIVE_PORT": str(port),
        "SKYDIVE_API_TOKEN": token,
        "SKYDIVE_DATA_DIR": str(data_dir),
    }

    # First launch: health, auth enforcement, intent resolution, settings write
    proc1 = subprocess.Popen(
        [str(BACKEND_EXE)],
        cwd=str(BACKEND_EXE.parent),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        health = _wait_health(port)
        assert health["ok"] is True
        assert Path(health["data_dir"]).resolve() == data_dir.resolve()
        assert health["active_task_id"] is None

        # Unauthenticated request rejected
        r_unauth = httpx.get(f"http://127.0.0.1:{port}/api/settings", timeout=2.0)
        assert r_unauth.status_code == 401

        headers = {"X-Skydive-Token": token}
        # Persist a custom setting in SQLite
        cur = httpx.get(f"http://127.0.0.1:{port}/api/settings", headers=headers, timeout=2.0).json()
        cur["max_task_steps"] = 19
        upd = httpx.put(
            f"http://127.0.0.1:{port}/api/settings",
            headers=headers,
            json={"settings": cur},
            timeout=2.0,
        )
        assert upd.status_code == 200
        assert upd.json()["max_task_steps"] == 19

        # Universal target intelligence works in frozen binary
        r_intent = httpx.post(
            f"http://127.0.0.1:{port}/api/intent/analyze",
            headers=headers,
            json={"request": "Vào YouTube xem Minecraft."},
            timeout=5.0,
        )
        assert r_intent.status_code == 200
        intent = r_intent.json()["intent"]
        assert intent["resolved_target"]["category"] == "website"
        assert intent["target_application"] == "chrome"
        assert "open_result:true" in intent["constraints"]
    finally:
        proc1.terminate()
        try:
            proc1.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc1.kill()
            proc1.wait(timeout=5)

    # Confirm DB persisted outside binary directory and process is gone
    assert proc1.poll() is not None
    assert (data_dir / "skydive.db").exists()

    # Second launch (simulating app restart / post-update launch): SQLite data preserved
    port2 = _free_port()
    env["SKYDIVE_PORT"] = str(port2)
    proc2 = subprocess.Popen(
        [str(BACKEND_EXE)],
        cwd=str(BACKEND_EXE.parent),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        _wait_health(port2)
        headers = {"X-Skydive-Token": token}
        persisted = httpx.get(f"http://127.0.0.1:{port2}/api/settings", headers=headers, timeout=2.0).json()
        assert persisted["max_task_steps"] == 19
    finally:
        proc2.terminate()
        try:
            proc2.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc2.kill()
            proc2.wait(timeout=5)
    assert proc2.poll() is not None
