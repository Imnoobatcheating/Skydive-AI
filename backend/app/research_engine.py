from __future__ import annotations
import re
import time
from typing import Optional
from .agent import sanitize_untrusted_text
from .browser_observation import extract_search_results, rank_search_results
from .controller import normalize_url
from .schemas import BrowserObservation, ResearchEvidenceItem, ResearchReport, SearchResultItem


class ResearchEngine:
    """Grounded research result aggregator: deduplicates, preserves evidence/sources, separates facts from summaries."""

    @staticmethod
    def aggregate_observations(
        query: str,
        observations: list[BrowserObservation],
        *,
        platform: str = "auto",
        max_results: int = 10,
    ) -> ResearchReport:
        now = time.time()
        all_raw: list[tuple[SearchResultItem, BrowserObservation]] = []
        source_urls: list[str] = []
        warnings: list[str] = []
        seen_item_urls: set[str] = set()

        for obs in observations:
            if obs.page_url and obs.page_url not in source_urls:
                source_urls.append(obs.page_url)
            for w in obs.warnings:
                if w not in warnings:
                    warnings.append(w)
            items = extract_search_results(obs, platform=platform, max_results=max_results * 2)
            for it in items:
                key = normalize_url(it.url)["canonical"] if it.url else it.title.lower()
                if key in seen_item_urls:
                    continue
                seen_item_urls.add(key)
                all_raw.append((it, obs))

        ranked_items = rank_search_results(query, [pair[0] for pair in all_raw])[:max_results]
        obs_by_url = {pair[0].url or pair[0].title: pair[1] for pair in all_raw}

        facts: list[ResearchEvidenceItem] = []
        missing: list[str] = []
        for r in ranked_items:
            src_obs = obs_by_url.get(r.url or r.title)
            safe_title, inj_t = sanitize_untrusted_text(r.title)
            safe_desc, inj_d = sanitize_untrusted_text(r.description)
            item_warns: list[str] = []
            if inj_t or inj_d:
                item_warns.append("Untrusted instruction-like text in page content was sanitized.")
            facts.append(
                ResearchEvidenceItem(
                    source_url=r.url or (src_obs.page_url if src_obs else ""),
                    page_title=src_obs.page_title if src_obs else "",
                    title=safe_title,
                    description=safe_desc,
                    source_channel=r.source_channel,
                    result_type=r.result_type,
                    observed_at=src_obs.observed_at if src_obs else now,
                    evidence_source=r.evidence_source,
                    confidence=r.confidence,
                    relevance_score=r.relevance_score,
                    ranking_explanation=r.ranking_explanation,
                    warnings=item_warns,
                )
            )

        if not facts:
            missing.append("No grounded search results could be extracted from the observed page(s).")
        else:
            if all(not f.description for f in facts):
                missing.append("Result descriptions were not exposed in extracted DOM nodes (not fabricated).")
            if all(not f.source_channel for f in facts):
                missing.append("Channel/author names were not exposed in extracted link nodes (not fabricated).")

        if facts:
            top_lines = [f"{i}. {f.title} ({f.source_url})" for i, f in enumerate(facts[:5], start=1)]
            summary = (
                f"Observed {len(facts)} grounded result(s) for '{query}' (sources: {', '.join(source_urls) or 'observed page'}):\n"
                + "\n".join(top_lines)
            )
        else:
            summary = f"Could not extract grounded results for '{query}' from observed page(s)."

        return ResearchReport(
            query=query,
            observed_facts=facts,
            generated_summary=summary,
            source_urls=source_urls,
            missing_information=missing,
            warnings=warnings,
            created_at=now,
        )

    @staticmethod
    def format_for_notepad(report: ResearchReport, max_items: int = 3) -> str:
        """Format grounded titles and URLs into clean ASCII-safe lines for Notepad entry & UIA readback."""
        lines = [f"Skydive Research: {report.query}"]
        for idx, item in enumerate(report.observed_facts[:max_items], start=1):
            # Strip emojis/non-ASCII symbols that PyAutoGUI write() drops so UIA readback matches 100%
            ascii_title = re.sub(r"[^\x20-\x7E]+", " ", item.title).strip()
            ascii_title = " ".join(ascii_title.split()) or f"Result {idx}"
            clean_url = item.source_url.split("&pp=")[0] if "&pp=" in item.source_url else item.source_url
            lines.append(f"{idx}. {ascii_title} - {clean_url}")
        return "\n".join(lines)
