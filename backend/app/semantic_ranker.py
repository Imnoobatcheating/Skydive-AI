from __future__ import annotations
import re
from typing import Optional
from .schemas import BrowserElement, BrowserObservation, SemanticCandidate, SemanticRankResult

_SEARCH_HINTS = ("search", "tìm", "tìm kiếm", "query", "find")
_INPUT_ROLES = frozenset({"searchbox", "textbox", "combobox", "edit"})
_BUTTON_ROLES = frozenset({"button", "menuitem", "tab"})
_LINK_ROLES = frozenset({"link", "hyperlink"})


class SemanticRanker:
    """Deterministic multi-signal semantic ranker for grounded browser elements with ambiguity detection."""

    MIN_CONFIDENCE = 0.45
    AMBIGUITY_MARGIN = 0.08

    def rank(
        self,
        obs: BrowserObservation,
        query: str,
        preferred_role: Optional[str] = None,
        max_candidates: int = 5,
    ) -> SemanticRankResult:
        q = " ".join((query or "").strip().split())
        q_low = q.lower()
        if not q_low:
            return SemanticRankResult(query=q, ambiguous=True, reason="Empty target query.")

        q_tokens = [t for t in re.findall(r"[a-z0-9\u00c0-\u1ef9]+", q_low) if len(t) >= 2]
        wants_search = any(h in q_low for h in _SEARCH_HINTS) and ("box" in q_low or "field" in q_low or "input" in q_low or "bar" in q_low or "ô" in q_low or preferred_role == "searchbox")
        wants_button = "button" in q_low or "nút" in q_low or preferred_role == "button"
        wants_link = "link" in q_low or "liên kết" in q_low or preferred_role == "link"

        scored: list[SemanticCandidate] = []
        for el in obs.elements:
            if not el.visible or not el.enabled:
                continue
            if el.input_type in ("password", "hidden"):
                continue

            score = 0.0
            evidence: list[str] = []
            name_low = (el.accessible_name or "").lower()
            ph_low = (el.placeholder or "").lower()
            text_low = (el.text or "").lower()
            role_low = (el.role or "").lower()
            tag_low = (el.tag or "").lower()

            # Role/semantic context match
            if wants_search:
                if role_low == "searchbox" or el.input_type == "search":
                    score += 0.45
                    evidence.append("role/type=searchbox")
                elif role_low in _INPUT_ROLES or tag_low in ("input", "textarea"):
                    score += 0.30
                    evidence.append("interactive_input")
                else:
                    # Penalize non-inputs when user explicitly asked for a search field
                    score -= 0.25
            elif wants_button:
                if role_low in _BUTTON_ROLES or tag_low == "button":
                    score += 0.30
                    evidence.append("role=button")
            elif wants_link:
                if role_low in _LINK_ROLES or tag_low == "a":
                    score += 0.30
                    evidence.append("role=link")
            elif preferred_role and role_low == preferred_role.lower():
                score += 0.30
                evidence.append(f"preferred_role={preferred_role}")

            # Exact or strong token overlap on accessible_name, placeholder, text
            if q_low == name_low or q_low == text_low or q_low == ph_low:
                score += 0.55
                evidence.append("exact_label_match")
            else:
                if q_tokens:
                    name_overlap = sum(1 for t in q_tokens if t in name_low) / len(q_tokens)
                    ph_overlap = sum(1 for t in q_tokens if t in ph_low) / len(q_tokens)
                    txt_overlap = sum(1 for t in q_tokens if t in text_low) / len(q_tokens)
                    if name_overlap > 0:
                        score += 0.35 * name_overlap
                        evidence.append(f"accessible_name_overlap={name_overlap:.2f}")
                    if ph_overlap > 0:
                        score += 0.25 * ph_overlap
                        evidence.append(f"placeholder_overlap={ph_overlap:.2f}")
                    if txt_overlap > 0 and txt_overlap > name_overlap:
                        score += 0.20 * txt_overlap
                        evidence.append(f"text_overlap={txt_overlap:.2f}")

            # Search-specific label boost
            if wants_search and any(h in f"{name_low} {ph_low}" for h in _SEARCH_HINTS):
                score += 0.20
                evidence.append("search_label_hint")

            # Source trust weighting
            if el.source in ("cdp_dom", "cdp_ax"):
                score += 0.05
            elif el.source == "vision":
                score *= 0.6

            final_score = round(max(0.0, min(1.0, score)), 4)
            if final_score >= self.MIN_CONFIDENCE and evidence:
                scored.append(SemanticCandidate(element=el, score=final_score, evidence=evidence))

        scored.sort(key=lambda c: c.score, reverse=True)
        top = scored[:max_candidates]
        if not top:
            return SemanticRankResult(
                query=q,
                candidates=[],
                ambiguous=False,
                recommended=None,
                reason=f"No grounded browser element matched '{q}' with sufficient confidence.",
            )

        if len(top) >= 2 and (top[0].score - top[1].score) < self.AMBIGUITY_MARGIN:
            return SemanticRankResult(
                query=q,
                candidates=top,
                ambiguous=True,
                recommended=None,
                reason=(
                    f"Ambiguous match for '{q}': top candidates '{top[0].element.accessible_name}' ({top[0].score:.2f}) "
                    f"and '{top[1].element.accessible_name}' ({top[1].score:.2f}) are too close."
                ),
            )

        return SemanticRankResult(
            query=q,
            candidates=top,
            ambiguous=False,
            recommended=top[0].element,
            reason=f"Selected '{top[0].element.accessible_name}' ({top[0].element.element_id}, score={top[0].score:.2f}).",
        )
