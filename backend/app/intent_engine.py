from __future__ import annotations
import math
import re
from typing import Optional
from .controller import normalize_allowed_app
from .providers import AIProviderManager, extract_json_object
from .schemas import IntentType, ParsedIntent, RiskLevel, TargetCategory
from .target_resolver import TargetResolver

_INTENT_LLM_SYSTEM_PROMPT = """You classify user desktop requests into a strict JSON object:
{
  "intent_type": "open_application|search_web|find_content|read_content|navigate|file_operation|desktop_interaction|multi_step_task|unknown",
  "primary_goal": "<concise goal>",
  "target_application": "<installed app name/id or empty>",
  "target_content": "<query, url, or text if explicitly given, else empty>",
  "requested_operation": "<short verb phrase>",
  "constraints": [],
  "risk_level": "low|medium|high",
  "confidence": 0.0,
  "requires_clarification": false,
  "clarification_question": "<only if unclear>",
  "reasoning_summary": "<1 short sentence>"
}
Never invent missing URLs, filenames, or targets. If ambiguous, set intent_type="unknown" and requires_clarification=true."""

_VAGUE_REQUESTS = {
    "do it", "open", "open it", "click", "click it", "click that", "find it", "search",
    "help", "run", "start", "fix it", "go", "ok", "yes",
    "làm đi", "mở", "mở nó", "mở nó ra", "tìm", "tìm cái đó", "bấm vào đó", "chạy đi", "xem đi",
}

_URL_RE = re.compile(r"https?://[^\s\"'<>),]+", re.IGNORECASE)
_PLATFORMS: dict[str, tuple[str, ...]] = {
    "youtube": ("youtube", "youtu.be"),
    "google": ("google",),
    "github": ("github",),
    "wikipedia": ("wikipedia", "wiki"),
}
_APP_MENTIONS: tuple[tuple[str, str], ...] = (
    ("notepad", "notepad"),
    ("calculator", "calc"),
    ("calc", "calc"),
    ("mspaint", "mspaint"),
    ("paint", "mspaint"),
    ("google chrome", "chrome"),
    ("chrome", "chrome"),
    ("trình duyệt", "chrome"),
    ("browser", "chrome"),
)


def _extract_platform(low: str) -> str:
    for plat, hints in _PLATFORMS.items():
        if any(h in low for h in hints):
            return plat
    return ""


def _extract_app(low: str) -> str:
    for phrase, canonical in _APP_MENTIONS:
        if re.search(rf"\b{re.escape(phrase)}\b", low):
            return canonical
    return ""


def _extract_search_query(text: str, platform: str) -> str:
    # Remove leading Vietnamese/English informal action verbs & trailing platform/output/open-video clauses
    q = text.strip()
    q = re.sub(
        r"^(?:please\s+)?(?:(?:mở|vào|open|go\s+to)\s+\w+\s*,?\s*(?:và|rồi|để|and|to)?\s*)?"
        r"(?:tìm(?:\s+kiếm)?|xem|mở\s+video(?:\s+đầu\s+tiên)?(?:\s+về)?|play(?:\s+a)?|watch(?:\s+a)?|search(?:\s+for)?|find(?:\s+a)?|look\s+up)\s+",
        "",
        q,
        flags=re.IGNORECASE,
    )
    q = re.sub(r",?\s*\b(?:rồi|và|and|then)\s+(?:ghi(?:\s+lại)?|nhập|write|type|put|save)\b.*$", "", q, flags=re.IGNORECASE)
    q = re.sub(
        r",?\s*\b(?:rồi|và|and|then)\s+(?:open|play|watch|mở|xem)\s+(?:the\s+)?(?:(?:first|best|top|most\s+relevant)\s+)?(?:video|clip|result)\b.*$",
        "",
        q,
        flags=re.IGNORECASE,
    )
    if platform:
        q = re.sub(rf"\b(?:trên|on|in|at|from)\s+{re.escape(platform)}\b", "", q, flags=re.IGNORECASE)
        q = re.sub(rf"\b{re.escape(platform)}\b", "", q, flags=re.IGNORECASE)
    tut_m = re.match(r"^(?:a|an|some|the)?\s*tutorial\s+(?:about|on|for)\s+(.+)$", q.strip(" .,:-"), flags=re.IGNORECASE)
    if tut_m:
        q = f"{tut_m.group(1).strip(' .,:-')} tutorial"
    else:
        q = re.sub(r"^(?:một|1|a|an|some|the\s+first|first)\s+(?:video|clip)?\s*(?:về|about)?\s*", "", q, flags=re.IGNORECASE)
        q = re.sub(r"\b(?:video|hay|good|best)\s*$", "", q, flags=re.IGNORECASE)
    return " ".join(q.strip(" .,:-").split())


class IntentEngine:
    """Structured user intent classifier: fast deterministic rules first, optional existing-provider LLM fallback."""

    CLARIFICATION_CONFIDENCE_THRESHOLD = 0.6

    def __init__(self, providers: Optional[AIProviderManager] = None) -> None:
        self.providers = providers

    def classify_deterministic(self, request: str) -> ParsedIntent:
        """Classify clear requests deterministically without invoking an LLM."""
        raw = " ".join((request or "").strip().split())
        low = raw.lower()

        # 0. Empty or obviously ambiguous requests -> ask clarification, never invent targets
        if not raw or low in _VAGUE_REQUESTS or len(raw) < 3:
            return ParsedIntent(
                intent_type=IntentType.UNKNOWN,
                primary_goal=raw,
                confidence=0.2,
                requires_clarification=True,
                clarification_question="Please specify which application, website, or content you want Skydive to work with.",
                reasoning_summary="Request is empty or lacks a concrete target.",
            )

        url_m = _URL_RE.search(raw)
        url = url_m.group(0).rstrip(".,;:") if url_m else ""
        resolved = TargetResolver.resolve(raw)
        platform = _extract_platform(low)
        if not platform and resolved.category == TargetCategory.WEBSITE:
            platform = resolved.raw_target.lower()
        app = _extract_app(low)
        if not app and resolved.category == TargetCategory.DESKTOP_APP and resolved.supported:
            app = resolved.canonical_name

        # 0b. Re-focus previous / working window (e.g. "Mở lại cửa sổ đang làm việc")
        if resolved.category == TargetCategory.WINDOW:
            return ParsedIntent(
                intent_type=IntentType.DESKTOP_INTERACTION,
                primary_goal=raw,
                resolved_target=resolved,
                requested_operation="focus_previous_window",
                risk_level=RiskLevel.LOW,
                confidence=0.88,
                requires_clarification=False,
                reasoning_summary="Request to return focus to the working application window.",
            )

        # 1. File operations (distinguish destructive delete/overwrite vs read/save)
        file_destructive = bool(re.search(r"\b(delete|remove|xóa|xoá|overwrite|ghi đè|format)\b.*\b(file|folder|tệp|thư mục|document)\b", low))
        file_write = bool(re.search(r"\b(save|rename|move|copy|create|lưu|đổi tên|tạo)\b.*\b(file|folder|tệp|thư mục)\b", low))
        if file_destructive or file_write:
            risk = RiskLevel.HIGH if file_destructive else RiskLevel.MEDIUM
            return ParsedIntent(
                intent_type=IntentType.FILE_OPERATION,
                primary_goal=raw,
                target_application=app,
                resolved_target=resolved,
                requested_operation="delete_file" if file_destructive else "modify_file",
                risk_level=risk,
                confidence=0.9,
                requires_clarification=False,
                reasoning_summary="Detected file operation with explicit safety risk classification.",
            )

        # 2. Read-only content inspection (including "Đọc file này và tóm tắt")
        if re.search(r"^(read|summarize|describe|what is on|what's on|đọc|tóm tắt|xem nội dung)\b", low) and not re.search(
            r"\b(type|enter|click|delete|add|open|mở|nhập|bấm)\b", low
        ):
            needs_clar = resolved.category == TargetCategory.FILE and resolved.requires_clarification
            return ParsedIntent(
                intent_type=IntentType.READ_CONTENT,
                primary_goal=raw,
                target_application=app,
                target_content=resolved.canonical_name if resolved.category == TargetCategory.FILE and not needs_clar else "",
                resolved_target=resolved,
                requested_operation="read_and_summarize" if re.search(r"\b(summarize|tóm tắt)\b", low) else "read_content",
                risk_level=RiskLevel.LOW,
                confidence=0.88 if not needs_clar else 0.65,
                requires_clarification=needs_clar,
                clarification_question="Please specify the file path or open the document you want me to read and summarize." if needs_clar else "",
                reasoning_summary="Read-only content inspection request.",
            )

        # 3. Search / Find / Watch / Play content on web or video platform (EN + VI + mixed informal)
        has_search_verb = bool(re.search(r"\b(search|find|look up|tìm|tìm kiếm)\b", low))
        wants_open_video = bool(
            re.search(
                r"\b(play|watch|xem|mở\s+video(?:\s+đầu\s+tiên)?|open\s+(?:the\s+)?(?:(?:first|best|top|most\s+relevant)\s+)?video)\b",
                low,
            )
        )
        has_content_noun = bool(re.search(r"\b(video|tutorial|hướng dẫn|article|song|music|nhạc|bài viết|docs|documentation|clip)\b", low))
        wants_notepad_chain = "notepad" in low and bool(re.search(r"\b(ghi(?:\s+lại)?|nhập|write|type|put|save)\b", low))

        if (has_search_verb or wants_open_video) and (platform or has_content_noun or re.search(r"\b(web|google|internet|online|youtube)\b", low)):
            query = _extract_search_query(raw, platform)
            if not query or query.lower() in ("video", "cái đó", "it", "something", "gì đó"):
                return ParsedIntent(
                    intent_type=IntentType.UNKNOWN,
                    primary_goal=raw,
                    target_application="chrome",
                    resolved_target=resolved,
                    confidence=0.35,
                    requires_clarification=True,
                    clarification_question="What specific topic or keywords would you like me to search for?",
                    reasoning_summary="Search/watch intent detected, but topic/query is missing or ambiguous.",
                )
            eff_platform = platform or ("youtube" if (wants_open_video or "video" in low or "tutorial" in low or "hướng dẫn" in low) else "web")
            constraints = [f"platform:{eff_platform}"]
            if wants_open_video:
                constraints.append("open_result:true")
            else:
                constraints.append("open_result:false")
            if wants_notepad_chain:
                constraints.append("output_app:notepad")
                return ParsedIntent(
                    intent_type=IntentType.MULTI_STEP_TASK,
                    primary_goal=raw,
                    target_application="chrome",
                    target_content=query,
                    resolved_target=resolved,
                    requested_operation="search_and_write_notepad",
                    constraints=constraints,
                    risk_level=RiskLevel.MEDIUM,
                    confidence=0.93,
                    requires_clarification=False,
                    reasoning_summary=f"Multi-step research-to-Notepad workflow for '{query}'.",
                )
            itype = IntentType.FIND_CONTENT if (eff_platform == "youtube" or has_content_noun or wants_open_video) else IntentType.SEARCH_WEB
            return ParsedIntent(
                intent_type=itype,
                primary_goal=raw,
                target_application="chrome",
                target_content=query,
                resolved_target=resolved,
                requested_operation="find_and_open_video" if wants_open_video else f"search_{eff_platform}",
                constraints=constraints,
                risk_level=RiskLevel.LOW,
                confidence=0.93,
                requires_clarification=False,
                reasoning_summary=f"Detected {'find & open video' if wants_open_video else 'content lookup'} for '{query}' via Chrome (never open_app on website).",
            )

        # 4. Multi-step tasks (chained operations with 'and'/'then'/'và'/'rồi' + multiple actions)
        action_verbs = re.findall(
            r"\b(open|navigate|go to|add|delete|remove|type|enter|write|click|press|scroll|mở|nhập|bấm|xóa|thêm)\b",
            low,
        )
        has_chain = bool(re.search(r"\b(and|then|after that|và|rồi|sau đó)\b|,", low))
        if len(action_verbs) >= 2 and has_chain and not (url and len(action_verbs) == 2 and set(action_verbs) <= {"open", "navigate", "go to"}):
            risk = RiskLevel.HIGH if any(k in low for k in ("delete", "remove", "xóa", "pay", "checkout")) else RiskLevel.MEDIUM
            return ParsedIntent(
                intent_type=IntentType.MULTI_STEP_TASK,
                primary_goal=raw,
                target_application="chrome" if (url or resolved.category == TargetCategory.WEBSITE) else app,
                target_content=url or resolved.resolved_url,
                resolved_target=resolved,
                requested_operation="multi_step_execution",
                constraints=[f"url:{url}"] if url else [],
                risk_level=risk,
                confidence=0.9,
                requires_clarification=False,
                reasoning_summary=f"Detected multi-step desktop workflow ({len(action_verbs)} chained action verbs).",
            )

        # 5. Direct URL or Website navigation (e.g., "Mở YouTube.", "Open GitHub", "Open https://example.com")
        if url or resolved.category == TargetCategory.WEBSITE:
            dest_url = url or resolved.resolved_url
            return ParsedIntent(
                intent_type=IntentType.NAVIGATE,
                primary_goal=raw,
                target_application="chrome",
                target_content=dest_url,
                resolved_target=resolved,
                requested_operation="open_url",
                risk_level=RiskLevel.MEDIUM,
                confidence=0.96,
                requires_clarification=False,
                reasoning_summary=f"Resolved website/URL target '{dest_url}' for Chrome browser navigation (not open_app).",
            )

        # 6. Open desktop application (dynamically discovered OR honestly flagged unsupported/ambiguous)
        if re.search(r"^(?:please\s+)?(?:open|launch|start|mở)\s+", low) and (app or resolved.category == TargetCategory.DESKTOP_APP):
            if resolved.category == TargetCategory.DESKTOP_APP and not resolved.supported:
                return ParsedIntent(
                    intent_type=IntentType.OPEN_APPLICATION,
                    primary_goal=raw,
                    target_application=resolved.raw_target,
                    resolved_target=resolved,
                    requested_operation="open_app",
                    risk_level=RiskLevel.LOW,
                    confidence=0.92 if not resolved.requires_clarification else 0.7,
                    requires_clarification=resolved.requires_clarification,
                    clarification_question=resolved.reason if resolved.requires_clarification else "",
                    reasoning_summary=resolved.reason,
                )
            canonical = normalize_allowed_app(app) or app
            return ParsedIntent(
                intent_type=IntentType.OPEN_APPLICATION,
                primary_goal=raw,
                target_application=canonical,
                resolved_target=resolved,
                requested_operation="open_app",
                risk_level=RiskLevel.LOW,
                confidence=0.96,
                requires_clarification=False,
                reasoning_summary=f"Explicit request to open installed application '{canonical}'.",
            )

        # 7. Direct desktop interaction (click, type, scroll, hotkey)
        if re.search(r"\b(click|type|enter|press|scroll|bấm|nhập|cuộn)\b", low):
            quoted = re.search(r"[\"']([^\"']+)[\"']", raw)
            risk = RiskLevel.HIGH if re.search(r"\b(delete|remove|xóa|submit|send)\b", low) else RiskLevel.MEDIUM
            return ParsedIntent(
                intent_type=IntentType.DESKTOP_INTERACTION,
                primary_goal=raw,
                target_application=app,
                target_content=quoted.group(1) if quoted else "",
                requested_operation="desktop_interaction",
                risk_level=risk,
                confidence=0.82,
                requires_clarification=False,
                reasoning_summary="Direct desktop UI interaction request.",
            )

        # 8. Unclassified / ambiguous -> low confidence, flag clarification
        return ParsedIntent(
            intent_type=IntentType.UNKNOWN,
            primary_goal=raw,
            target_application=app,
            confidence=0.4,
            requires_clarification=True,
            clarification_question=f"Could you clarify the exact application, website, or action you want for: '{raw}'?",
            reasoning_summary="Could not confidently classify intent without guessing missing details.",
        )

    async def analyze_intent(self, request: str, use_llm_fallback: bool = True) -> ParsedIntent:
        """Analyze user request: deterministic first; only invokes existing text model when uncertain and requested."""
        det = self.classify_deterministic(request)
        # Skip LLM when deterministic classification is confident OR when input is trivially empty/vague
        if det.confidence >= 0.75 or det.confidence <= 0.35 or not use_llm_fallback or self.providers is None:
            return det

        try:
            res = await self.providers.chat(
                [
                    {"role": "system", "content": _INTENT_LLM_SYSTEM_PROMPT},
                    {"role": "user", "content": f"User request: {request}"},
                ],
                image_base64=None,
                json_mode=True,
                role="text",
                caller="IntentEngine.analyze_intent",
            )
            data = extract_json_object(str(res.get("content", "")))
            if not data or "intent_type" not in data:
                return det
            itype = IntentType(str(data["intent_type"]).lower())
            raw_conf = data.get("confidence")
            try:
                f_conf = float(raw_conf)
                valid_conf = not (math.isnan(f_conf) or math.isinf(f_conf)) and 0.0 <= f_conf <= 1.0
            except Exception:
                f_conf = 0.0
                valid_conf = False
            conf = f_conf if valid_conf else 0.0
            req_clar = (
                bool(data.get("requires_clarification", False))
                or not valid_conf
                or conf < self.CLARIFICATION_CONFIDENCE_THRESHOLD
                or itype == IntentType.UNKNOWN
            )
            risk_raw = str(data.get("risk_level", "low")).lower()
            risk = RiskLevel(risk_raw) if risk_raw in ("low", "medium", "high") else RiskLevel.LOW
            llm_app = str(data.get("target_application") or "").strip().lower()
            mentioned_app = _extract_app(request.lower())
            # Never accept a hallucinated desktop app not mentioned in the user request (except chrome for web intents)
            if llm_app and llm_app != mentioned_app:
                if not (llm_app == "chrome" and itype in (IntentType.SEARCH_WEB, IntentType.FIND_CONTENT, IntentType.NAVIGATE)):
                    llm_app = mentioned_app
            return ParsedIntent(
                intent_type=itype,
                primary_goal=str(data.get("primary_goal") or request),
                target_application=llm_app,
                target_content=str(data.get("target_content") or ""),
                requested_operation=str(data.get("requested_operation") or ""),
                constraints=[str(c) for c in (data.get("constraints") or []) if isinstance(c, str)],
                risk_level=risk,
                confidence=conf,
                requires_clarification=req_clar,
                clarification_question=str(data.get("clarification_question") or det.clarification_question) if req_clar else "",
                reasoning_summary=str(data.get("reasoning_summary") or ""),
                used_llm=True,
            )
        except Exception:
            return det
