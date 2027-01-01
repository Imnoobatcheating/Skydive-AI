from __future__ import annotations
import asyncio
import ctypes
import sys
import time
from typing import Any, Awaitable, Callable, Optional
import httpx


def get_free_ram_gb() -> float:
    """Return approximate free physical RAM in GB on Windows without external dependencies."""
    if sys.platform != "win32":
        return 4.0
    try:
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return round(stat.ullAvailPhys / (1024 ** 3), 2)
    except Exception:
        pass
    return 0.0


class ResourceScheduler:
    """Conservative single-slot local model scheduler for low-RAM Windows machines (7.73 GB / i3)."""

    MIN_FREE_RAM_FOR_SWITCH_GB = 1.2

    def __init__(self, max_concurrency: int = 1) -> None:
        self._sem = asyncio.Semaphore(max(1, max_concurrency))
        self.max_concurrency = max(1, max_concurrency)
        self.active_model: Optional[str] = None
        self.last_model: Optional[str] = None
        self.last_role: Optional[str] = None
        self.total_inferences: int = 0
        self.last_queue_wait_ms: int = 0
        self.last_latency_ms: int = 0
        self.last_error: str = ""
        self.memory_pressure_events: int = 0

    async def release_model(self, model: str, ollama_endpoint: str) -> bool:
        """Ask Ollama to unload an idle model immediately (keep_alive=0) to relieve RAM pressure."""
        if not model:
            return False
        base = ollama_endpoint.rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                await client.post(f"{base}/api/generate", json={"model": model, "keep_alive": 0, "prompt": ""})
            return True
        except Exception:
            return False

    async def run_serialized(
        self,
        model: str,
        role: str,
        ollama_endpoint: str,
        coro_fn: Callable[[], Awaitable[Any]],
    ) -> Any:
        """Run a local model inference under strict concurrency=1, measuring queue wait and releasing idle model if RAM is low."""
        t_wait = time.monotonic()
        async with self._sem:
            self.last_queue_wait_ms = int((time.monotonic() - t_wait) * 1000)
            free_gb = get_free_ram_gb()
            if self.last_model and self.last_model != model and free_gb > 0 and free_gb < self.MIN_FREE_RAM_FOR_SWITCH_GB:
                self.memory_pressure_events += 1
                await self.release_model(self.last_model, ollama_endpoint)

            self.active_model = model
            t0 = time.monotonic()
            try:
                res = await coro_fn()
                self.last_latency_ms = int((time.monotonic() - t0) * 1000)
                self.total_inferences += 1
                self.last_model = model
                self.last_role = role
                self.last_error = ""
                return res
            except Exception as exc:
                self.last_error = str(exc)
                if "memory" in str(exc).lower() or "oom" in str(exc).lower():
                    self.memory_pressure_events += 1
                raise
            finally:
                self.active_model = None

    def get_status(self) -> dict[str, Any]:
        free_gb = get_free_ram_gb()
        return {
            "max_concurrency": self.max_concurrency,
            "active_model": self.active_model,
            "last_model": self.last_model,
            "last_role": self.last_role,
            "total_inferences": self.total_inferences,
            "last_queue_wait_ms": self.last_queue_wait_ms,
            "last_latency_ms": self.last_latency_ms,
            "free_ram_gb": free_gb,
            "memory_pressure": bool(free_gb > 0 and free_gb < self.MIN_FREE_RAM_FOR_SWITCH_GB),
            "memory_pressure_events": self.memory_pressure_events,
            "last_error": self.last_error,
        }
