"""Authorized Public Web, Website SEO & Citation Verification Connector (Modules L2, L3, L5, L9)."""

from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote_plus, urlparse

import httpx

from ..core.database import MetadataStore, new_id, utc_now


def _normalize_url(raw_url: str) -> str:
    url = raw_url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Invalid public website URL.")
    return url


def audit_public_website(url: str) -> dict[str, Any]:
    """Check public website availability, HTTPS, title, meta description, viewport, and conversion hints."""
    norm_url = _normalize_url(url)
    retrieved_at = datetime.now(timezone.utc).isoformat()
    try:
        with httpx.Client(timeout=6.0, follow_redirects=True) as client:
            resp = client.get(norm_url, headers={"User-Agent": "DataGeniusAI-AuditBot/1.0"})
        body = resp.text[:150_000]
        title_m = re.search(r"<title[^>]*>(.*?)</title>", body, re.IGNORECASE | re.DOTALL)
        desc_m = re.search(r'<meta[^>]+name=["\']description["\'][^>]+content=["\'](.*?)["\']', body, re.IGNORECASE | re.DOTALL)
        viewport_m = re.search(r'<meta[^>]+name=["\']viewport["\']', body, re.IGNORECASE)
        h1_m = re.search(r"<h1[^>]*>(.*?)</h1>", body, re.IGNORECASE | re.DOTALL)

        title = html.unescape(re.sub(r"\s+", " ", title_m.group(1)).strip()) if title_m else "Missing <title>"
        desc = html.unescape(re.sub(r"\s+", " ", desc_m.group(1)).strip()) if desc_m else "Missing meta description"
        h1 = html.unescape(re.sub(r"<[^>]+>", "", h1_m.group(1)).strip()) if h1_m else "No <h1> headline found"

        recommendations = []
        if str(resp.url).startswith("http://"):
            recommendations.append("Enable HTTPS redirect to protect visitor trust and search ranking.")
        if desc.startswith("Missing"):
            recommendations.append("Add a clear 140-160 character meta description for search click-through.")
        if not viewport_m:
            recommendations.append("Add responsive mobile viewport tag for smartphone shoppers.")
        if h1.startswith("No <h1>"):
            recommendations.append("Add a single clear H1 value proposition above the fold.")

        return {
            "available": True,
            "url": str(resp.url),
            "http_status": resp.status_code,
            "uses_https": str(resp.url).startswith("https://"),
            "mobile_viewport": bool(viewport_m),
            "title": title[:160],
            "meta_description": desc[:240],
            "h1_headline": h1[:160],
            "recommendations": recommendations or ["Baseline technical SEO tags (HTTPS, title, viewport, H1) are present."],
            "retrieved_at": retrieved_at,
        }
    except Exception as exc:
        return {
            "available": False,
            "url": norm_url,
            "reason": f"Could not reach public website ({exc}). Offline or blocked — skipped without fabricating findings.",
            "retrieved_at": retrieved_at,
        }


def fetch_public_market_context(
    store: MetadataStore,
    project_id: str,
    topic: str,
) -> dict[str, Any]:
    """Query public Wikipedia summary for verified background context; never invent statistics."""
    clean_topic = re.sub(r"[^A-Za-z0-9\s\-&]", "", topic).strip()
    if not clean_topic:
        return {"available": False, "reason": "Provide an industry or market topic to research.", "citations": []}

    retrieved_at = utc_now()
    api_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote_plus(clean_topic)}"
    try:
        with httpx.Client(timeout=6.0, follow_redirects=True) as client:
            resp = client.get(api_url, headers={"User-Agent": "DataGeniusAI-Research/1.0"})
        if resp.status_code != 200:
            return {
                "available": False,
                "reason": f"No exact public encyclopedic overview returned (HTTP {resp.status_code}). Provide official filings or URLs for deeper research.",
                "citations": [],
            }
        data = resp.json()
        page_url = data.get("content_urls", {}).get("desktop", {}).get("page", api_url)
        summary = data.get("extract", "")
        cit_id = new_id()
        store.execute(
            """INSERT INTO research_citations
               (id, project_id, source_title, publisher, url, published_date, data_period, retrieved_at, reliability_tier)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                cit_id,
                project_id,
                data.get("title", clean_topic),
                "Wikipedia (Contextual Overview — Secondary Source)",
                page_url,
                data.get("timestamp", "unknown"),
                "Public reference overview (non-financial)",
                retrieved_at,
                "secondary",
            ),
        )
        return {
            "available": True,
            "title": data.get("title", clean_topic),
            "summary": summary,
            "citation": {
                "id": cit_id,
                "source_title": data.get("title", clean_topic),
                "publisher": "Wikipedia (Secondary Contextual Source)",
                "url": page_url,
                "retrieved_at": retrieved_at,
                "limitation": "General background only; obtain official filings/industry reports for market size or CAGR.",
            },
        }
    except Exception as exc:
        return {
            "available": False,
            "reason": f"External research unreachable ({exc}). Running in 100% honest local-data mode without fabricated market figures.",
            "citations": [],
        }
