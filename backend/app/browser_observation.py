from __future__ import annotations
import re
import time
import uuid
from typing import Any, Optional
from urllib.parse import urljoin, urlparse
from .agent import sanitize_untrusted_text
from .schemas import BrowserElement, BrowserObservation, SearchResultItem, VisualObservation

_SENSITIVE_FIELD_RE = re.compile(
    r"(password|passwd|pwd|secret|token|otp|pin|cvv|cvc|card[-_]?num|cc[-_]?num|credit[-_]?card|ssn|auth|cookie)",
    re.IGNORECASE,
)

_INTERACTIVE_TAGS = frozenset({"a", "button", "input", "textarea", "select"})
_INTERACTIVE_ROLES = frozenset({"searchbox", "textbox", "combobox", "button", "link", "tab", "menuitem", "checkbox"})

DEFAULT_RANK_WEIGHTS: dict[str, float] = {
    "title": 0.40,
    "description": 0.30,
    "channel": 0.15,
    "completeness": 0.10,
    "context": 0.05,
}


def _clean_text(s: str, max_len: int = 300) -> str:
    collapsed = " ".join((s or "").split())
    safe, _ = sanitize_untrusted_text(collapsed)
    return safe[:max_len]


def _attrs_to_dict(attrs: Any) -> dict[str, str]:
    if not isinstance(attrs, list):
        return {}
    out: dict[str, str] = {}
    for i in range(0, len(attrs) - 1, 2):
        out[str(attrs[i]).lower()] = str(attrs[i + 1])
    return out


def is_sensitive_field(attrs: dict[str, str], accessible_name: str = "") -> bool:
    """Exclude hidden fields, password inputs, and credential/payment fields from browser observations."""
    itype = (attrs.get("type") or "").lower()
    if itype in ("password", "hidden"):
        return True
    if (attrs.get("aria-hidden") or "").lower() == "true":
        return True
    combined = " ".join(
        [
            attrs.get("name", ""),
            attrs.get("id", ""),
            attrs.get("autocomplete", ""),
            attrs.get("placeholder", ""),
            attrs.get("aria-label", ""),
            accessible_name,
        ]
    )
    return bool(_SENSITIVE_FIELD_RE.search(combined))


def _collect_node_text(node: dict[str, Any], max_chars: int = 240) -> str:
    parts: list[str] = []

    def _rec(n: dict[str, Any], depth: int) -> None:
        if depth > 4 or sum(len(p) for p in parts) >= max_chars:
            return
        if n.get("nodeType") == 3:
            val = (n.get("nodeValue") or "").strip()
            if val:
                parts.append(val)
            return
        for ch in n.get("children") or []:
            if isinstance(ch, dict):
                _rec(ch, depth + 1)

    _rec(node, 0)
    return _clean_text(" ".join(parts), max_len=max_chars)


def build_observation_from_cdp(
    page_meta: dict[str, Any],
    dom_root: Optional[dict[str, Any]] = None,
    ax_nodes: Optional[list[dict[str, Any]]] = None,
    max_elements: int = 120,
    max_text_blocks: int = 40,
) -> BrowserObservation:
    """Build a normalized, sanitized BrowserObservation from restricted CDP DOM & Accessibility snapshots."""
    obs_id = f"bobs-{uuid.uuid4().hex[:8]}"
    now = time.time()
    page_url = str(page_meta.get("url", ""))
    page_title = _clean_text(str(page_meta.get("title", "")), 200)
    tab_id = str(page_meta.get("tab_id", ""))

    elements: list[BrowserElement] = []
    links: list[dict[str, str]] = []
    text_blocks: list[str] = []
    ax_summary: list[str] = []
    warnings: list[str] = []
    seen_links: set[str] = set()
    dom_idx = 0

    if isinstance(dom_root, dict) and dom_root:
        def _walk_dom(node: dict[str, Any], depth: int = 0) -> None:
            nonlocal dom_idx
            if depth > 12 or len(elements) >= max_elements:
                return
            tag = str(node.get("localName") or node.get("nodeName") or "").lower()
            attrs = _attrs_to_dict(node.get("attributes"))

            if tag == "iframe":
                src = attrs.get("src", "")
                if src and page_url and urlparse(src).netloc and urlparse(src).netloc != urlparse(page_url).netloc:
                    warnings.append(f"Cross-origin iframe '{urlparse(src).netloc}' is not directly inspectable.")
                if isinstance(node.get("contentDocument"), dict):
                    _walk_dom(node["contentDocument"], depth + 1)
                return

            if tag in ("script", "style", "noscript", "svg"):
                return

            # Skip hidden or sensitive credential inputs completely
            if tag in ("input", "textarea", "select") and is_sensitive_field(attrs):
                return
            if "hidden" in attrs or "display:none" in (attrs.get("style") or "").replace(" ", "").lower():
                return

            role = (attrs.get("role") or "").lower()
            aria_label = _clean_text(attrs.get("aria-label") or attrs.get("title") or "", 160)
            placeholder = _clean_text(attrs.get("placeholder") or "", 120)
            text = _collect_node_text(node, 220) if tag not in ("input", "textarea") else ""

            if tag in _INTERACTIVE_TAGS or role in _INTERACTIVE_ROLES:
                href = attrs.get("href", "").strip()
                if href and page_url and not href.startswith(("http://", "https://", "javascript:", "mailto:")):
                    href = urljoin(page_url, href)
                if href.lower().startswith("javascript:"):
                    href = ""
                dom_idx += 1
                el = BrowserElement(
                    element_id=f"{obs_id}:dom:{dom_idx}",
                    backend_node_id=int(node["backendNodeId"]) if node.get("backendNodeId") else None,
                    tag=tag,
                    role=role or ("link" if tag == "a" else ("button" if tag == "button" else ("textbox" if tag in ("input", "textarea") else tag))),
                    accessible_name=aria_label or text or placeholder,
                    placeholder=placeholder,
                    text=text,
                    href=href,
                    input_type=(attrs.get("type") or "").lower(),
                    visible=True,
                    enabled=("disabled" not in attrs),
                    source="cdp_dom",
                    confidence=0.95,
                )
                elements.append(el)
                if href and (text or aria_label) and href not in seen_links:
                    seen_links.add(href)
                    links.append({"title": aria_label or text, "url": href, "tag": tag})
            elif tag in ("h1", "h2", "h3", "p", "yt-formatted-string") and text and len(text_blocks) < max_text_blocks:
                if text not in text_blocks:
                    text_blocks.append(text)

            for ch in node.get("children") or []:
                if isinstance(ch, dict):
                    _walk_dom(ch, depth + 1)
            for sr in node.get("shadowRoots") or []:
                if isinstance(sr, dict):
                    _walk_dom(sr, depth + 1)

        _walk_dom(dom_root, 0)

    # Accessibility tree enrichment (deduplicated, excluding password/hidden fields)
    ax_idx = 0
    for ax in (ax_nodes or [])[:200]:
        if not isinstance(ax, dict) or ax.get("ignored"):
            continue
        role = str((ax.get("role") or {}).get("value") or "").lower()
        name = _clean_text(str((ax.get("name") or {}).get("value") or ""), 160)
        if not name or _SENSITIVE_FIELD_RE.search(name):
            continue
        if role in _INTERACTIVE_ROLES:
            ax_summary.append(f"{role}: {name}")
            if len(elements) < max_elements:
                ax_idx += 1
                elements.append(
                    BrowserElement(
                        element_id=f"{obs_id}:ax:{ax_idx}",
                        backend_node_id=int(ax["backendDOMNodeId"]) if ax.get("backendDOMNodeId") else None,
                        role=role,
                        accessible_name=name,
                        text=name,
                        visible=True,
                        enabled=True,
                        source="cdp_ax",
                        confidence=0.93,
                    )
                )

    ready = "complete" if (elements or text_blocks or ax_summary) else "loading"
    conf = 0.96 if (page_url and (elements or ax_summary)) else (0.75 if page_url else 0.4)
    return BrowserObservation(
        observation_id=obs_id,
        browser="chrome",
        tab_id=tab_id,
        page_title=page_title,
        page_url=page_url,
        url_verified=bool(page_url.startswith(("http://", "https://"))),
        document_ready_state=ready,
        observed_at=now,
        is_fresh=True,
        source="cdp",
        elements=elements,
        links=links[:80],
        text_blocks=text_blocks,
        accessibility_summary=ax_summary[:40],
        confidence=conf,
        warnings=warnings,
    )


def build_observation_from_uia(vis_obs: VisualObservation) -> BrowserObservation:
    """Convert existing Windows UI Automation observation into normalized BrowserObservation."""
    obs_id = vis_obs.observation_id or f"bobs-uia-{uuid.uuid4().hex[:8]}"
    els: list[BrowserElement] = []
    links: list[dict[str, str]] = []
    text_blocks: list[str] = []
    idx = 0
    for u in vis_obs.elements:
        if u.source != "uia" or not u.visible:
            continue
        if _SENSITIVE_FIELD_RE.search(u.name or ""):
            continue
        idx += 1
        role = u.control_type.lower()
        name = _clean_text(u.name, 160)
        els.append(
            BrowserElement(
                element_id=u.id or f"{obs_id}:uia:{idx}",
                tag=role,
                role="textbox" if role in ("edit", "document") else ("link" if role == "hyperlink" else role),
                accessible_name=name,
                text=_clean_text(u.value or name, 200),
                visible=u.visible,
                enabled=u.enabled,
                bounds={"x": u.x, "y": u.y, "width": u.width, "height": u.height},
                source="uia",
                confidence=u.confidence,
            )
        )
        if role == "hyperlink" and name:
            links.append({"title": name, "url": "", "tag": "a"})
        elif role == "text" and name and len(text_blocks) < 30:
            text_blocks.append(name)

    page_url = vis_obs.browser_url or ""
    return BrowserObservation(
        observation_id=obs_id,
        browser="chrome",
        page_title=_clean_text(str((vis_obs.active_window or {}).get("title", "")), 200),
        page_url=page_url,
        url_verified=bool(page_url),
        document_ready_state="complete" if els else "unknown",
        observed_at=vis_obs.captured_at or time.time(),
        is_fresh=True,
        source="uia",
        elements=els[:120],
        links=links[:50],
        text_blocks=text_blocks,
        confidence=0.88 if els else 0.5,
        warnings=["Using Windows UI Automation fallback (CDP not connected)."],
    )


def build_observation_from_vision(vis_obs: VisualObservation) -> BrowserObservation:
    """Convert Moondream visual summary into BrowserObservation (supporting evidence only; requires re-grounding)."""
    obs_id = vis_obs.observation_id or f"bobs-vis-{uuid.uuid4().hex[:8]}"
    summary = _clean_text(vis_obs.vision_summary or "", 800)
    return BrowserObservation(
        observation_id=obs_id,
        browser="chrome",
        page_title=_clean_text(str((vis_obs.active_window or {}).get("title", "")), 200),
        page_url=vis_obs.browser_url or "",
        url_verified=False,
        document_ready_state="unknown",
        observed_at=vis_obs.captured_at or time.time(),
        is_fresh=True,
        source="vision",
        elements=[],
        links=[],
        text_blocks=[summary] if summary else [],
        confidence=0.6 if summary else 0.2,
        warnings=[
            "Observation produced via Vision fallback; visual suggestions are NOT authoritative element IDs and must be re-grounded via DOM or UIA before interaction."
        ],
    )


def extract_search_results(obs: BrowserObservation, platform: str = "auto", max_results: int = 15) -> list[SearchResultItem]:
    """Extract grounded search results from observed links/elements without inventing any metadata."""
    is_yt = platform == "youtube" or "youtube.com" in (obs.page_url or "").lower()
    results: list[SearchResultItem] = []
    seen_urls: set[str] = set()

    for link in obs.links:
        title = _clean_text(link.get("title", ""), 200)
        url = (link.get("url") or "").strip()
        if not title or len(title) < 3:
            continue
        if url and url in seen_urls:
            continue
        low_title = title.lower()
        low_url = url.lower()

        rtype: str = "web"
        if is_yt:
            if "sponsored" in low_title or "ad ·" in low_title or "/pagead/" in low_url:
                rtype = "ad"
            elif "/watch?v=" in low_url or "/shorts/" in low_url:
                rtype = "video"
            elif "/playlist?list=" in low_url:
                rtype = "playlist"
            elif "/@" in low_url or "/channel/" in low_url or "/c/" in low_url:
                rtype = "channel"
            else:
                # Skip YouTube navigation chrome (Home, Shorts, Subscriptions, etc.)
                continue

        if url:
            seen_urls.add(url)
        results.append(
            SearchResultItem(
                position=len(results) + 1,
                title=title,
                description="",
                url=url,
                source_channel="",
                result_type=rtype,  # type: ignore[arg-type]
                evidence_source=obs.source,
                confidence=obs.confidence,
            )
        )
        if len(results) >= max_results:
            break

    return results


def rank_search_results(
    query: str,
    results: list[SearchResultItem],
    weights: Optional[dict[str, float]] = None,
) -> list[SearchResultItem]:
    """Deterministic relevance ranking with transparent explanations (never infers popularity/quality without evidence)."""
    w = dict(DEFAULT_RANK_WEIGHTS)
    if weights:
        w.update(weights)
    q_tokens = [t for t in re.findall(r"[a-z0-9\u00c0-\u1ef9]+", (query or "").lower()) if len(t) >= 2]
    if not q_tokens:
        return list(results)

    ranked: list[SearchResultItem] = []
    for item in results:
        copy = item.model_copy(deep=True)
        t_low = copy.title.lower()
        d_low = copy.description.lower()
        c_low = copy.source_channel.lower()

        title_hits = sum(1 for tok in q_tokens if tok in t_low) / len(q_tokens)
        desc_hits = sum(1 for tok in q_tokens if tok in d_low) / len(q_tokens) if d_low else 0.0
        chan_hits = sum(1 for tok in q_tokens if tok in c_low) / len(q_tokens) if c_low else 0.0
        completeness = (
            (0.4 if copy.title else 0.0)
            + (0.3 if copy.url else 0.0)
            + (0.2 if copy.description else 0.0)
            + (0.1 if copy.source_channel else 0.0)
        )
        context_score = 0.0 if copy.result_type == "ad" else (1.0 if copy.result_type in ("video", "web") else 0.5)

        score = (
            w["title"] * title_hits
            + w["description"] * desc_hits
            + w["channel"] * chan_hits
            + w["completeness"] * completeness
            + w["context"] * context_score
        )
        if copy.result_type == "ad":
            score *= 0.25

        copy.relevance_score = round(score, 4)
        copy.ranking_explanation = (
            f"title={title_hits:.2f}*{w['title']:.2f}, desc={desc_hits:.2f}*{w['description']:.2f}, "
            f"channel={chan_hits:.2f}*{w['channel']:.2f}, completeness={completeness:.2f}, type={copy.result_type}"
        )
        ranked.append(copy)

    ranked.sort(key=lambda r: (r.relevance_score, -r.position), reverse=True)
    return ranked
