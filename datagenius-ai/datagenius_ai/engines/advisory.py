"""Business Problem-Solving Intelligence, Peer Benchmarking & Growth Advisor (Modules K & L)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from .decision_intel import decompose_root_cause


def diagnose_business_problem(
    problem_statement: str,
    df: pd.DataFrame,
    eda: dict[str, Any],
    quality: dict[str, Any],
    ml_result: dict[str, Any] | None = None,
    business_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Synthesize evidence-backed diagnosis, uncertainty disclosures, and 30/60/90-day roadmap."""
    roles = eda["roles"]
    kpis = eda["kpis"]
    segments = eda.get("segments", [])
    trend = eda.get("time_trend", {})
    ctx = business_context or {}
    root_cause = decompose_root_cause(df, eda)

    sales_col = roles.get("sales")
    profit_col = roles.get("profit")
    cat_col = roles.get("category")

    # 1. Identify unprofitable / weak segments from actual data
    weak_segments: list[dict[str, Any]] = []
    strong_segments: list[dict[str, Any]] = []
    if segments and cat_col:
        for seg in segments:
            name = seg.get(cat_col)
            if profit_col and f"{profit_col}_sum" in seg:
                p_sum = float(seg[f"{profit_col}_sum"])
                s_sum = float(seg.get(f"{sales_col}_sum", 0))
                margin = round((p_sum / s_sum * 100), 1) if s_sum else 0.0
                entry = {"segment": name, "sales": round(s_sum, 2), "profit": round(p_sum, 2), "margin_pct": margin}
                if p_sum <= 0 or margin < 8.0:
                    weak_segments.append(entry)
                else:
                    strong_segments.append(entry)
            else:
                strong_segments.append({"segment": name, "sales": round(float(seg.get(f"{sales_col}_sum", 0)), 2)})

    # 2. Form & Test Analytical Hypotheses against Evidence
    hypotheses: list[dict[str, Any]] = []
    if weak_segments:
        worst = min(weak_segments, key=lambda x: x.get("profit", 0))
        hypotheses.append({
            "hypothesis": f"Margin erosion is concentrated in '{worst['segment']}'",
            "status": "Confirmed in Data",
            "evidence": f"{worst['segment']} generated ${worst['sales']:,.2f} in sales with ${worst['profit']:,.2f} profit ({worst['margin_pct']}% margin).",
            "confidence": "High",
        })
    if trend.get("available"):
        hypotheses.append({
            "hypothesis": f"Top-line trajectory shows {trend['direction']} momentum over {trend['periods']} months",
            "status": "Confirmed in Data",
            "evidence": f"Slope is {trend['slope_per_month']:+,.2f}/month ({trend['period_change_pct']:+.1f}% net change).",
            "confidence": "High",
        })
    if quality.get("issue_count", 0) > 0:
        hypotheses.append({
            "hypothesis": "Data quality anomalies (missing values/outliers/duplicates) may distort KPI decisions",
            "status": "Confirmed in Data",
            "evidence": f"Quality score is {quality['quality_score']}/100 across {quality['issue_count']} flagged issues.",
            "confidence": "Medium",
        })
    if not any("customer" in c.lower() for c in df.columns):
        hypotheses.append({
            "hypothesis": "Repeat purchase / customer churn cannot be measured directly yet",
            "status": "Working Hypothesis / Missing Data",
            "evidence": "No Customer ID or cohort subscription tenure column detected in uploaded dataset.",
            "confidence": "Low (Data Gap)",
        })

    # 3. Honest External Research / Peer / Market / Funding Boundary
    company_name = ctx.get("company_name") or "User Business (Uploaded Dataset)"
    industry = ctx.get("industry") or (f"Segmented Commerce ({cat_col})" if cat_col else "General Enterprise")
    geography = ctx.get("geography") or "Unspecified Geography"
    website = ctx.get("website")
    live_web_enabled = bool(ctx.get("live_web_enabled", False))

    competitor_benchmark = {
        "company_metrics_source": "Internal Measured (Uploaded Dataset)",
        "external_research_available": live_web_enabled,
        "honesty_disclosure": (
            "Live external web search is disabled in local-only mode; private competitor financials are not fabricated. "
            "Provide verified competitor names or enable web search to populate public peer benchmarks with source citations."
            if not live_web_enabled
            else "External peer checks require verified public citations."
        ),
        "peer_matching_rubric": ["Geography overlap", "Business model & pricing", "Customer segment (B2B/B2C)", "Company maturity/revenue tier"],
        "swot": {
            "strengths": [f"Strong performance in {s['segment']}" for s in strong_segments[:2]] or ["Active transactional dataset with measurable unit KPIs"],
            "weaknesses": [f"Margin drag in {w['segment']} ({w.get('margin_pct', 0)}%)" for w in weak_segments[:2]] or [f"Data quality score {quality['quality_score']}/100 needs cleanup"],
            "opportunities": ["Reprice or bundle low-margin segments", "Automate anomaly & margin-leakage alerts"],
            "threats": ["Rising discount/cost compression if negative-margin segments scale", "Incomplete customer retention tracking"],
        },
    }

    market_and_growth = {
        "industry": industry,
        "geography": geography,
        "market_sizing_status": "External market CAGR / TAM unavailable offline — provide official industry filings or enable live research before citing market growth rates.",
        "digital_presence_assessment": (
            f"Website '{website}' queued for public SEO/conversion audit."
            if website
            else "No official website or social handle supplied; request verified URLs before recommending paid ad spend."
        ),
        "physical_expansion_assessment": (
            f"Geographic breakdown detected on '{roles['region']}'. Validate regional demand density and delivery unit cost via a low-cost pilot before opening physical outlets."
            if roles.get("region")
            else "No geographic column present; supply city/region sales and fulfillment costs before evaluating physical outlets."
        ),
        "funding_options": [
            {"instrument": "Retained Earnings / Cash Optimization", "fit": "Immediate if low-margin SKUs are corrected", "tradeoff": "Zero equity dilution; slower scale"},
            {"instrument": "Government / MSME / Innovation Grants", "fit": f"Check active official schemes in {geography}", "tradeoff": "Eligibility & compliance paperwork; verify active deadline on official portal"},
            {"instrument": "Revenue-Based Financing / Working Capital Line", "fit": "Only when gross margin > 25% and payback < 6 months", "tradeoff": "Fixed repayment burden; requires healthy unit economics"},
            {"instrument": "Angel / Seed Venture Capital", "fit": "High-growth scalable software/commerce with proven retention", "tradeoff": "Equity dilution & governance milestones; requires verified cohort retention data"},
        ],
    }

    # 4. Prioritized Actions & 30 / 60 / 90-Day Roadmap
    actions: list[dict[str, Any]] = []
    if weak_segments:
        w0 = weak_segments[0]
        actions.append({
            "priority": 1,
            "action": f"Audit pricing, discounts, and fulfillment cost on '{w0['segment']}'",
            "expected_impact": "Protect net profit margin and eliminate negative-margin orders",
            "effort": "Low-Medium",
            "horizon": "0-30 Days (Quick Win)",
            "owner": "Finance & Category Lead",
            "risk": "Volume dip if price increase exceeds customer willingness to pay",
        })
    if quality.get("issue_count", 0) > 0:
        actions.append({
            "priority": 2,
            "action": f"Approve and run cleaning plan to resolve {quality['issue_count']} data quality issues",
            "expected_impact": f"Raise dataset trust from {quality['quality_score']}/100 toward 95+/100",
            "effort": "Low",
            "horizon": "0-30 Days (Quick Win)",
            "owner": "Data / Ops Analyst",
            "risk": "Verify business-key deduplication rules before dropping rows",
        })
    if strong_segments:
        s0 = strong_segments[0]
        actions.append({
            "priority": 3,
            "action": f"Reallocate promotion budget toward top-performing '{s0['segment']}'",
            "expected_impact": "Increase blended margin and return on marketing spend",
            "effort": "Medium",
            "horizon": "31-60 Days (Pilot)",
            "owner": "Growth & Marketing Team",
            "risk": "Channel saturation; test on 20% holdout region first",
        })
    actions.append({
        "priority": 4,
        "action": "Instrument customer IDs, repeat cohorts, and marketing attribution before scaling acquisition",
        "expected_impact": "Unlock true CAC, LTV, and churn diagnosis",
        "effort": "Medium",
        "horizon": "61-90 Days (Scale)",
        "owner": "Engineering & BI Lead",
        "risk": "Tracking gaps delay causal attribution",
    })

    roadmap_30_60_90 = {
        "days_0_30": [a["action"] for a in actions if "30" in a["horizon"]],
        "days_31_60": [a["action"] for a in actions if "60" in a["horizon"]],
        "days_61_90": [a["action"] for a in actions if "90" in a["horizon"]],
        "abort_triggers": [
            "Gross margin drops > 3 percentage points during pricing/discount tests",
            "Customer complaint rate spikes after SKU/channel changes",
        ],
    }

    main_problem = (
        f"Margin drag in '{weak_segments[0]['segment']}' ({weak_segments[0].get('margin_pct', 0)}% margin) alongside {quality['issue_count']} data quality risks."
        if weak_segments
        else f"Need deeper cohort & unit-driver visibility across {kpis['row_count']:,} records (Problem: {problem_statement or 'General optimization'})."
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "company": company_name,
        "problem_statement": problem_statement,
        "main_diagnosis": main_problem,
        "root_cause": root_cause,
        "hypotheses": hypotheses,
        "strong_segments": strong_segments[:5],
        "weak_segments": weak_segments[:5],
        "competitor_benchmark": competitor_benchmark,
        "market_and_growth": market_and_growth,
        "prioritized_actions": actions,
        "roadmap_30_60_90": roadmap_30_60_90,
        "missing_information": [
            "Customer-level IDs & acquisition cost (CAC) for true retention/LTV modeling",
            "Competitor pricing/public filings or verified business website URL for live benchmarking",
        ],
        "ml_highlight": (
            f"Best ML model '{ml_result['best_model']}' validated on {ml_result['test_rows']} test rows."
            if ml_result and ml_result.get("best_model")
            else "Run ML Intelligence studio to benchmark predictive drivers."
        ),
    }
