from __future__ import annotations
import json
import logging
import time
from typing import Any, Literal, Optional
import httpx
from .config import get_secret
from .scheduler import ResourceScheduler
from .schemas import AppSettings, OperatingMode

logger = logging.getLogger("skydive.providers")


VISION_MODEL_HINTS = (
    "llava", "bakllava", "moondream", "vision", "vl", "gpt-4o", "gpt-4-turbo",
    "claude-3", "gemini", "pixtral", "minicpm-v",
)


class AIProviderManager:
    """Manages Cloud (OpenAI-compatible) and Local (Ollama) AI providers and Hybrid routing."""

    def __init__(
        self,
        settings: AppSettings,
        scheduler: Optional[ResourceScheduler] = None,
        config_source: str = "default",
    ):
        self.settings = settings
        self.scheduler = scheduler or ResourceScheduler(max_concurrency=1)
        self.config_source: str = config_source
        self.last_request_trace: Optional[dict[str, Any]] = None

    def update_settings(self, settings: AppSettings, config_source: str = "runtime_update") -> None:
        self.settings = settings
        self.config_source = config_source

    @staticmethod
    def detect_capabilities(model: str, provider: str) -> dict[str, Any]:
        lower = (model or "").lower()
        supports_vision = any(hint in lower for hint in VISION_MODEL_HINTS)
        return {
            "provider": provider,
            "model": model,
            "supports_text": True,
            "supports_vision": supports_vision,
        }

    @staticmethod
    def build_ollama_payload(
        model: str,
        messages: list[dict[str, Any]],
        image_base64: Optional[str] = None,
        json_mode: bool = False,
        keep_alive: Optional[str] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Construct Ollama /api/chat payload with standard image input list and bounded generation options."""
        payload_messages = [dict(m) for m in messages]
        if image_base64 and payload_messages:
            payload_messages[-1]["images"] = [image_base64]
        body: dict[str, Any] = {
            "model": model,
            "messages": payload_messages,
            "stream": False,
        }
        if json_mode:
            body["format"] = "json"
        if keep_alive is not None:
            body["keep_alive"] = keep_alive
        if options:
            body["options"] = options
        return body

    async def check_local_model_available(
        self, model: str, endpoint: Optional[str] = None
    ) -> tuple[bool, list[str], str]:
        """Verify that a requested model is actually installed in Ollama."""
        try:
            models = await self.list_local_models(endpoint=endpoint)
        except Exception as exc:
            return False, [], f"Ollama endpoint unreachable: {exc}"
        target = (model or "").strip().lower()
        if not target:
            return False, models, "No local model configured."
        for m in models:
            ml = m.lower()
            if ml == target or ml.startswith(f"{target}:") or target.startswith(f"{ml}:"):
                return True, models, f"Model '{m}' is available in Ollama."
        return (
            False,
            models,
            f"Model '{model}' is not installed in Ollama (installed: {', '.join(models) or 'none'}).",
        )

    async def inspect_local_vision_models(
        self, configured_model: str, endpoint: Optional[str] = None
    ) -> dict[str, Any]:
        """Query Ollama /api/tags, validate configured vision model, and list available vision alternatives."""
        avail, installed, base_msg = await self.check_local_model_available(configured_model, endpoint=endpoint)
        ollama_connected = bool(installed) or ("unreachable" not in base_msg.lower())
        vision_models = [
            m for m in installed if self.detect_capabilities(m, "local")["supports_vision"]
        ]
        if not ollama_connected:
            msg = base_msg
        elif avail:
            msg = f"Vision model '{configured_model}' is installed and ready."
        elif vision_models:
            msg = (
                f"Configured vision model '{configured_model}' is not installed in Ollama. "
                f"Available installed vision model(s): {', '.join(vision_models)}."
            )
        else:
            msg = (
                f"Configured vision model '{configured_model}' is not installed in Ollama "
                f"and no vision-capable local models were found (installed: {', '.join(installed) or 'none'})."
            )
        return {
            "ollama_connected": ollama_connected,
            "configured_model": configured_model,
            "available": avail,
            "installed_models": installed,
            "installed_vision_models": vision_models,
            "message": msg,
        }

    def _cloud_headers(self, api_key: Optional[str] = None) -> dict[str, str]:
        key = api_key if api_key is not None else get_secret("cloud_api_key", "")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _select_provider(self, is_vision: bool) -> str:
        if self.settings.mode == OperatingMode.CLOUD:
            return "cloud"
        if self.settings.mode == OperatingMode.LOCAL:
            return "local"
        return self.settings.vision_provider if is_vision else self.settings.text_provider

    async def list_local_models(self, endpoint: Optional[str] = None) -> list[str]:
        base = (endpoint or self.settings.ollama_endpoint).rstrip("/")
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{base}/api/tags")
            resp.raise_for_status()
            data = resp.json()
            return [m.get("name", "") for m in data.get("models", []) if m.get("name")]

    async def test_connection(
        self,
        provider: str,
        endpoint: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> dict[str, Any]:
        try:
            if provider == "local":
                base = (endpoint or self.settings.ollama_endpoint).rstrip("/")
                models = await self.list_local_models(base)
                return {
                    "ok": True,
                    "provider": "local",
                    "endpoint": base,
                    "models": models,
                    "message": f"Connected to Ollama ({len(models)} model(s) found).",
                }
            base = (endpoint or self.settings.cloud_endpoint).rstrip("/")
            target_model = model or self.settings.cloud_model
            headers = self._cloud_headers(api_key)
            if "Authorization" not in headers:
                return {
                    "ok": False,
                    "provider": "cloud",
                    "endpoint": base,
                    "message": "No cloud API key configured.",
                }
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(f"{base}/models", headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    models = [m.get("id", "") for m in data.get("data", []) if m.get("id")]
                    return {
                        "ok": True,
                        "provider": "cloud",
                        "endpoint": base,
                        "models": models[:30],
                        "message": f"Connected to cloud endpoint ({len(models)} models listed).",
                    }
                return {
                    "ok": False,
                    "provider": "cloud",
                    "endpoint": base,
                    "message": f"Endpoint responded with HTTP {resp.status_code} for model {target_model}.",
                }
        except Exception as exc:
            return {"ok": False, "provider": provider, "message": str(exc)}

    async def chat(
        self,
        messages: list[dict[str, Any]],
        image_base64: Optional[str] = None,
        json_mode: bool = False,
        role: Optional[Literal["text", "vision"]] = None,
        caller: str = "providers.chat",
    ) -> dict[str, Any]:
        resolved_role: Literal["text", "vision"] = role or ("vision" if image_base64 else "text")
        if resolved_role == "text" and image_base64:
            raise ValueError("Model-role violation: text role must not receive image_base64; use vision role for image analysis.")

        is_vision = resolved_role == "vision"
        provider = self._select_provider(is_vision=is_vision)

        # Privacy guard: never silently upload screenshots to cloud
        if is_vision and provider == "cloud" and not self.settings.allow_cloud_screenshots:
            raise PermissionError(
                "Sending screenshots to a cloud provider is disabled. Enable it in Settings or switch vision provider to local."
            )

        if provider == "local":
            return await self._chat_ollama(
                messages,
                image_base64=image_base64 if is_vision else None,
                json_mode=json_mode,
                role=resolved_role,
                caller=caller,
            )
        return await self._chat_cloud(
            messages,
            image_base64=image_base64 if is_vision else None,
            json_mode=json_mode,
            role=resolved_role,
            caller=caller,
        )

    async def _chat_ollama(
        self,
        messages: list[dict[str, Any]],
        image_base64: Optional[str] = None,
        json_mode: bool = False,
        role: Optional[Literal["text", "vision"]] = None,
        caller: str = "providers._chat_ollama",
    ) -> dict[str, Any]:
        resolved_role: Literal["text", "vision"] = role or ("vision" if image_base64 else "text")
        base = self.settings.ollama_endpoint.rstrip("/")
        model = self.settings.local_vision_model if resolved_role == "vision" else self.settings.local_model

        trace = {
            "caller": caller,
            "role": resolved_role,
            "provider": "local",
            "configured_model": model,
            "actual_model": model,
            "config_source": self.config_source,
            "has_image": bool(image_base64),
            "json_mode": bool(json_mode),
        }
        self.last_request_trace = trace
        logger.info(
            "Ollama request: caller=%s role=%s configured_model=%s actual_model=%s config_source=%s has_image=%s",
            trace["caller"],
            trace["role"],
            trace["configured_model"],
            trace["actual_model"],
            trace["config_source"],
            trace["has_image"],
        )

        # Use short keep_alive for local vision models to avoid holding Qwen + Moondream in RAM together on 8GB systems
        keep_alive = "60s" if resolved_role == "vision" else "2m"
        # Bound token generation on CPU-only hardware to prevent runaway JSON/text responses causing timeouts
        if resolved_role == "vision":
            gen_options = {"temperature": 0.2, "num_predict": 180}
        elif json_mode:
            gen_options = {"temperature": 0.1, "num_predict": 640}
        else:
            gen_options = {"temperature": 0.3, "num_predict": 512}

        body = self.build_ollama_payload(
            model,
            messages,
            image_base64=image_base64 if resolved_role == "vision" else None,
            json_mode=json_mode,
            keep_alive=keep_alive,
            options=gen_options,
        )
        timeout_sec = float(
            self.settings.vision_timeout_sec if resolved_role == "vision" else self.settings.text_timeout_sec
        )
        t0 = time.monotonic()

        async def _invoke() -> dict[str, Any]:
            async with httpx.AsyncClient(timeout=timeout_sec) as client:
                resp = await client.post(f"{base}/api/chat", json=body)
                resp.raise_for_status()
                return resp.json()

        try:
            data = await self.scheduler.run_serialized(model, resolved_role, base, _invoke)
        except httpx.TimeoutException as exc:
            q_ms = self.scheduler.last_queue_wait_ms
            free_ram = self.scheduler.get_status()["free_ram_gb"]
            raise TimeoutError(
                f"Ollama {resolved_role} request for '{model}' timed out after {timeout_sec:.0f}s "
                f"(queue_wait_ms={q_ms}, free_ram_gb={free_ram})."
            ) from exc
        except httpx.ConnectError as exc:
            raise ConnectionError(f"Ollama server at {base} is offline or unreachable.") from exc
        except httpx.HTTPStatusError as exc:
            err_text = ""
            try:
                err_text = str(exc.response.json().get("error", ""))
            except Exception:
                err_text = exc.response.text[:200]
            low = err_text.lower()
            if exc.response.status_code == 404 or "not found" in low:
                raise LookupError(f"Ollama {resolved_role} model '{model}' is not installed: {err_text}") from exc
            if "memory" in low or "oom" in low:
                raise MemoryError(f"Insufficient memory to run {resolved_role} model '{model}': {err_text}") from exc
            raise RuntimeError(f"Ollama HTTP {exc.response.status_code} ({resolved_role}/{model}): {err_text}") from exc

        content = data.get("message", {}).get("content", "")
        done_reason = str(data.get("done_reason", "") or "")
        wall_ms = int((time.monotonic() - t0) * 1000)
        load_ms = int(data.get("load_duration", 0) / 1e6)
        prompt_eval_ms = int(data.get("prompt_eval_duration", 0) / 1e6)
        inference_ms = int(data.get("eval_duration", 0) / 1e6)
        eval_tokens = int(data.get("eval_count", 0) or 0)
        trace.update(
            {
                "queue_wait_ms": self.scheduler.last_queue_wait_ms,
                "model_load_ms": load_ms,
                "prompt_eval_ms": prompt_eval_ms,
                "inference_ms": inference_ms,
                "eval_tokens": eval_tokens,
                "done_reason": done_reason,
                "total_ms": wall_ms,
            }
        )
        self.last_request_trace = trace
        return {
            "content": content,
            "provider": "local",
            "model": model,
            "role": resolved_role,
            "done_reason": done_reason,
            "latency_ms": wall_ms,
            "trace": trace,
        }

    async def _chat_cloud(
        self,
        messages: list[dict[str, Any]],
        image_base64: Optional[str] = None,
        json_mode: bool = False,
        role: Optional[Literal["text", "vision"]] = None,
        caller: str = "providers._chat_cloud",
    ) -> dict[str, Any]:
        resolved_role: Literal["text", "vision"] = role or ("vision" if image_base64 else "text")
        base = self.settings.cloud_endpoint.rstrip("/")
        model = self.settings.cloud_vision_model if resolved_role == "vision" else self.settings.cloud_model
        headers = self._cloud_headers()
        if "Authorization" not in headers:
            raise RuntimeError("Cloud API key is not configured.")

        trace = {
            "caller": caller,
            "role": resolved_role,
            "provider": "cloud",
            "configured_model": model,
            "actual_model": model,
            "config_source": self.config_source,
            "has_image": bool(image_base64),
            "json_mode": bool(json_mode),
        }
        self.last_request_trace = trace

        formatted = []
        for i, m in enumerate(messages):
            if resolved_role == "vision" and image_base64 and i == len(messages) - 1 and m.get("role") == "user":
                formatted.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": str(m.get("content", ""))},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{image_base64}"},
                            },
                        ],
                    }
                )
            else:
                formatted.append({"role": m.get("role", "user"), "content": str(m.get("content", ""))})

        body: dict[str, Any] = {"model": model, "messages": formatted}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(f"{base}/chat/completions", headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return {"content": content, "provider": "cloud", "model": model, "role": resolved_role, "trace": trace}


def extract_json_object(text: str) -> dict[str, Any]:
    """Safely extract a valid JSON object from model output (tolerating prose/fences, never accepting malformed/truncated JSON)."""
    if not isinstance(text, str) or not text.strip():
        return {}
    s = text.strip()
    try:
        parsed = json.loads(s)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        pass

    # Scan for valid JSON objects embedded inside explanatory text or markdown fences
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    pos = 0
    while True:
        idx = s.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end = decoder.raw_decode(s, idx)
            if isinstance(obj, dict):
                candidates.append(obj)
            pos = max(idx + 1, end)
        except Exception:
            pos = idx + 1

    if not candidates:
        return {}
    # Prefer an object containing a 'steps' list (planner schema), otherwise the largest valid dict
    for cand in candidates:
        if isinstance(cand.get("steps"), list):
            return cand
    return max(candidates, key=len)
