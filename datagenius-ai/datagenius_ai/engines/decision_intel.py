"""Decision Intelligence Engine: Root-Cause Decomposition, Loss Hunter, What-If Simulator & Plain-English Q&A."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from .ml import forecast_time_series


def decompose_root_cause(df: pd.DataFrame, eda: dict[str, Any]) -> dict[str, Any]:
    """Quantify why performance changed (Volume vs Ticket vs Margin) and how much money is leaking."""
    roles = eda["roles"]
    sales_col = roles.get("sales")
    profit_col = roles.get("profit")
    cat_col = roles.get("category")
    reg_col = roles.get("region")
    date_col = roles.get("date")

    out: dict[str, Any] = {
        "period_drivers": {"available": False},
        "loss_leakage": {"available": False, "negative_records": 0, "recoverable_profit_potential": 0.0, "worst_segments": []},
        "concentration_risk": {"available": False},
        "plain_english_summary": [],
    }
    if not sales_col or df.empty:
        return out

    # 1. Period-over-Period Variance Decomposition (Volume vs Avg Ticket vs Margin)
    if date_col and date_col in df.columns:
        dated = df.dropna(subset=[date_col]).sort_values(date_col)
        if len(dated) >= 10:
            mid = len(dated) // 2
            p1, p2 = dated.iloc[:mid], dated.iloc[mid:]
            v1, v2 = len(p1), len(p2)
            s1, s2 = float(p1[sales_col].sum()), float(p2[sales_col].sum())
            avg1, avg2 = (s1 / v1 if v1 else 0.0), (s2 / v2 if v2 else 0.0)

            vol_delta_pct = round(((v2 - v1) / v1 * 100), 2) if v1 else 0.0
            ticket_delta_pct = round(((avg2 - avg1) / abs(avg1) * 100), 2) if avg1 else 0.0
            rev_delta = round(s2 - s1, 2)
            rev_delta_pct = round(((s2 - s1) / abs(s1) * 100), 2) if s1 else 0.0

            # Decompose dollar revenue change into Volume Effect + Ticket/Price Effect
            volume_effect = round((v2 - v1) * avg1, 2)
            ticket_effect = round((avg2 - avg1) * v2, 2)
            primary_driver = "Order Volume" if abs(volume_effect) >= abs(ticket_effect) else "Average Order Value / Price"

            driver_info: dict[str, Any] = {
                "available": True,
                "first_half_window": f"{p1[date_col].min().strftime('%Y-%m-%d')} to {p1[date_col].max().strftime('%Y-%m-%d')}",
                "second_half_window": f"{p2[date_col].min().strftime('%Y-%m-%d')} to {p2[date_col].max().strftime('%Y-%m-%d')}",
                "revenue_change": rev_delta,
                "revenue_change_pct": rev_delta_pct,
                "volume_change_pct": vol_delta_pct,
                "avg_ticket_change_pct": ticket_delta_pct,
                "volume_effect_dollars": volume_effect,
                "ticket_effect_dollars": ticket_effect,
                "primary_driver": primary_driver,
            }
            if profit_col and profit_col in df.columns:
                pr1, pr2 = float(p1[profit_col].sum()), float(p2[profit_col].sum())
                m1 = (pr1 / s1 * 100) if s1 else 0.0
                m2 = (pr2 / s2 * 100) if s2 else 0.0
                driver_info["profit_change"] = round(pr2 - pr1, 2)
                driver_info["margin_shift_pp"] = round(m2 - m1, 2)

            out["period_drivers"] = driver_info
            direction_word = "grew" if rev_delta >= 0 else "dropped"
            out["plain_english_summary"].append(
                f"Revenue {direction_word} by {abs(rev_delta_pct):.1f}% (${rev_delta:+,.2f}) in the second half — driven mainly by {primary_driver} "
                f"(Volume {vol_delta_pct:+.1f}%, Avg Order {ticket_delta_pct:+.1f}%)."
            )

    # 2. Loss & Margin Leakage Hunter
    if profit_col and profit_col in df.columns:
        neg_mask = df[profit_col] < 0
        neg_cnt = int(neg_mask.sum())
        neg_loss = float(abs(df.loc[neg_mask, profit_col].sum())) if neg_cnt else 0.0
        total_rev = float(df[sales_col].sum())
        worst_segs: list[dict[str, Any]] = []
        if cat_col and cat_col in df.columns:
            grp = df.groupby(cat_col, dropna=False).agg({sales_col: "sum", profit_col: "sum"}).reset_index()
            grp["margin_pct"] = np.where(grp[sales_col] != 0, grp[profit_col] / grp[sales_col] * 100, 0.0)
            grp = grp.sort_values(profit_col, ascending=True)
            for _, row in grp.head(3).iterrows():
                worst_segs.append({
                    "segment": str(row[cat_col]),
                    "sales": round(float(row[sales_col]), 2),
                    "profit": round(float(row[profit_col]), 2),
                    "margin_pct": round(float(row["margin_pct"]), 2),
                })

        out["loss_leakage"] = {
            "available": True,
            "negative_records": neg_cnt,
            "negative_records_pct": round(neg_cnt / max(len(df), 1) * 100, 2),
            "total_loss_dollars": round(neg_loss, 2),
            "recoverable_profit_potential": round(neg_loss, 2),
            "revenue_at_loss_pct": round(float(df.loc[neg_mask, sales_col].sum()) / total_rev * 100, 2) if (neg_cnt and total_rev) else 0.0,
            "worst_segments": worst_segs,
        }
        if neg_cnt > 0:
            out["plain_english_summary"].append(
                f"You have {neg_cnt:,} loss-making transactions ({out['loss_leakage']['negative_records_pct']}%) leaking ${neg_loss:,.2f} in direct profit."
            )

    # 3. Pareto 80/20 Concentration Risk
    dim_col = cat_col or reg_col
    if dim_col and dim_col in df.columns:
        grp = df.groupby(dim_col, dropna=False)[sales_col].sum().sort_values(ascending=False)
        total = float(grp.sum())
        if total > 0 and len(grp) >= 2:
            top_name = str(grp.index[0])
            top_share = round(float(grp.iloc[0]) / total * 100, 1)
            out["concentration_risk"] = {
                "available": True,
                "dimension": dim_col,
                "top_entity": top_name,
                "top_share_pct": top_share,
                "risk_level": "High" if top_share >= 60 else ("Moderate" if top_share >= 40 else "Balanced"),
            }
            if top_share >= 50:
                out["plain_english_summary"].append(
                    f"Concentration alert: '{top_name}' alone generates {top_share}% of total {sales_col} (high dependency risk)."
                )

    return out


def simulate_what_if(
    df: pd.DataFrame,
    eda: dict[str, Any],
    price_change_pct: float = 0.0,
    volume_change_pct: float = 0.0,
    cost_reduction_pct: float = 0.0,
    target_segment: str | None = None,
) -> dict[str, Any]:
    """Simulate financial impact of pricing, volume, and cost levers grounded in uploaded data."""
    roles = eda["roles"]
    sales_col = roles.get("sales")
    profit_col = roles.get("profit")
    cat_col = roles.get("category")

    if not sales_col or df.empty:
        raise ValueError("Dataset needs a primary numeric revenue/sales column for simulation.")

    work = df.copy()
    if target_segment and cat_col and cat_col in work.columns:
        mask = work[cat_col].astype(str) == str(target_segment)
    else:
        mask = pd.Series(True, index=work.index)

    base_sales_all = float(work[sales_col].sum())
    has_profit = bool(profit_col and profit_col in work.columns)
    base_profit_all = float(work[profit_col].sum()) if has_profit else base_sales_all * 0.15

    seg_sales = float(work.loc[mask, sales_col].sum())
    seg_profit = float(work.loc[mask, profit_col].sum()) if has_profit else seg_sales * 0.15
    seg_cost = seg_sales - seg_profit

    other_sales = base_sales_all - seg_sales
    other_profit = base_profit_all - seg_profit

    vol_mult = 1.0 + (volume_change_pct / 100.0)
    price_mult = 1.0 + (price_change_pct / 100.0)
    cost_mult = 1.0 - (cost_reduction_pct / 100.0)

    new_seg_sales = seg_sales * vol_mult * price_mult
    new_seg_cost = seg_cost * vol_mult * cost_mult
    new_seg_profit = new_seg_sales - new_seg_cost

    sim_sales = round(other_sales + new_seg_sales, 2)
    sim_profit = round(other_profit + new_seg_profit, 2)
    base_margin = round((base_profit_all / base_sales_all * 100), 2) if base_sales_all else 0.0
    sim_margin = round((sim_profit / sim_sales * 100), 2) if sim_sales else 0.0

    return {
        "scope": target_segment or "Entire Business",
        "levers": {
            "price_change_pct": price_change_pct,
            "volume_change_pct": volume_change_pct,
            "cost_reduction_pct": cost_reduction_pct,
        },
        "baseline": {
            "revenue": round(base_sales_all, 2),
            "profit": round(base_profit_all, 2),
            "margin_pct": base_margin,
            "profit_estimated": not has_profit,
        },
        "simulated": {
            "revenue": sim_sales,
            "profit": sim_profit,
            "margin_pct": sim_margin,
        },
        "delta": {
            "revenue_change": round(sim_sales - base_sales_all, 2),
            "profit_change": round(sim_profit - base_profit_all, 2),
            "margin_shift_pp": round(sim_margin - base_margin, 2),
        },
        "assumptions": [
            "Simulates linear arithmetic impact on selected scope without assuming customer churn elasticity.",
            "Validate price increases on a 10-20% holdout group before full rollout.",
        ],
    }


def answer_plain_english_question(
    df: pd.DataFrame,
    eda: dict[str, Any],
    quality: dict[str, Any],
    root_cause: dict[str, Any],
    question: str,
) -> dict[str, Any]:
    """Answer arbitrary user business questions deterministically in simple, jargon-free English."""
    q = question.lower().strip()
    roles = eda["roles"]
    sales_col = roles.get("sales")
    profit_col = roles.get("profit")
    cat_col = roles.get("category")
    reg_col = roles.get("region")
    date_col = roles.get("date")

    evidence_points: list[str] = []
    answer = ""

    # 1. Compare two specific category/region values if mentioned
    mentioned_entities: list[tuple[str, str]] = []
    for dim in (cat_col, reg_col):
        if dim and dim in df.columns:
            for val in df[dim].dropna().unique():
                if str(val).lower() in q:
                    mentioned_entities.append((dim, str(val)))

    if len(mentioned_entities) >= 2 and sales_col:
        lines = []
        for dim, val in mentioned_entities[:4]:
            sub = df[df[dim].astype(str) == val]
            s_val = float(sub[sales_col].sum())
            p_val = float(sub[profit_col].sum()) if profit_col else 0.0
            lines.append(f"**{val}** ({len(sub):,} rows): {sales_col} = ${s_val:,.2f}" + (f", {profit_col} = ${p_val:,.2f}" if profit_col else ""))
        answer = "Here is the exact side-by-side comparison from your dataset:\n" + "\n".join(f"- {l}" for l in lines)
        evidence_points.extend(lines)

    # 2. Why / losing money / profit down / problem
    elif any(k in q for k in ("why", "drop", "declin", "loss", "losing", "hurt", "problem", "issue", "low", "worst")):
        summary = root_cause.get("plain_english_summary", [])
        worst = root_cause.get("loss_leakage", {}).get("worst_segments", [])
        if worst:
            w0 = worst[0]
            answer = (
                f"Your biggest problem area is **{w0['segment']}**, which generated ${w0['sales']:,.2f} in {sales_col} "
                f"with **${w0['profit']:,.2f}** net profit ({w0['margin_pct']}% margin)."
            )
            if root_cause["loss_leakage"]["negative_records"] > 0:
                answer += (
                    f" Across the dataset, **{root_cause['loss_leakage']['negative_records']:,} orders** are losing money, "
                    f"costing **${root_cause['loss_leakage']['total_loss_dollars']:,.2f}** in recoverable profit."
                )
        elif summary:
            answer = " ".join(summary)
        else:
            answer = f"Dataset has {len(df):,} records with Quality Score {quality['quality_score']}/100 and no negative-profit column detected."
        evidence_points.extend(summary)

    # 3. Top / best performers
    elif any(k in q for k in ("top", "best", "highest", "most", "winner", "star")) and sales_col:
        dim = reg_col if ("region" in q or "city" in q or "mall" in q or "area" in q) and reg_col else cat_col
        if dim and dim in df.columns:
            grp = df.groupby(dim, dropna=False)[sales_col].sum().sort_values(ascending=False).head(5)
            lines = [f"{i+1}. {idx}: ${val:,.2f}" for i, (idx, val) in enumerate(grp.items())]
            answer = f"Top performers by **{sales_col}** across **{dim}**:\n" + "\n".join(lines)
            evidence_points.extend(lines)

    # 4. Forecast / future / growth
    elif any(k in q for k in ("forecast", "future", "predict", "next", "grow", "trend")):
        fc = forecast_time_series(df, date_col, sales_col, horizon=4)
        if fc.get("available"):
            next_p = fc["forecast"][0]
            end_p = fc["forecast"][-1]
            answer = (
                f"Monthly {sales_col} trend is **{fc['slope_per_month']:+,.2f}/month**. "
                f"Next month ({next_p['period']}) projection is **${next_p['forecast']:,.2f}** "
                f"(95% range: ${next_p['lower_95']:,.2f} to ${next_p['upper_95']:,.2f}); "
                f"month 4 ({end_p['period']}) is projected at **${end_p['forecast']:,.2f}**."
            )
            evidence_points.append(answer)
        else:
            answer = f"Cannot build a multi-month forecast yet: {fc.get('reason', 'Need date + numeric metric columns.')}"

    # 5. Data Quality / Cleanliness
    elif any(k in q for k in ("clean", "missing", "null", "duplicate", "quality", "mistake", "error")):
        answer = (
            f"Your data trust score is **{quality['quality_score']}/100** with **{quality['issue_count']} detected issue(s)** "
            f"({quality['approval_required_count']} requiring your approval before changing data)."
        )
        evidence_points = [i["title"] for i in quality.get("issues", [])[:5]]

    # 6. Numeric threshold lookup (e.g. "how many orders > 500")
    elif sales_col and re.search(r"(>|greater than|above|<|less than|below)\s*\d+", q):
        m_gt = re.search(r"(?:>|greater than|above)\s*(\d+(?:\.\d+)?)", q)
        m_lt = re.search(r"(?:<|less than|below)\s*(\d+(?:\.\d+)?)", q)
        sub = df
        desc = []
        if m_gt:
            v = float(m_gt.group(1))
            sub = sub[sub[sales_col] > v]
            desc.append(f"{sales_col} > {v}")
        if m_lt:
            v = float(m_lt.group(1))
            sub = sub[sub[sales_col] < v]
            desc.append(f"{sales_col} < {v}")
        answer = f"Found **{len(sub):,} matching records** ({round(len(sub)/max(len(df),1)*100, 1)}% of data) for {' & '.join(desc)}, totaling **${sub[sales_col].sum():,.2f}**."
        evidence_points.append(answer)

    if not answer:
        kpis = eda["kpis"]
        # Even without a Profit column, surface top cost/outlier/performance insights honestly
        segments = eda.get("segments", [])
        extra = ""
        if segments and cat_col and sales_col:
            top_s = segments[0]
            bot_s = segments[-1]
            extra = (
                f" Highest total {sales_col} is in **{top_s[cat_col]}** (${top_s[f'{sales_col}_sum']:,.2f}), "
                f"while **{bot_s[cat_col]}** is lowest (${bot_s[f'{sales_col}_sum']:,.2f})."
            )
        answer = (
            f"Analyzed **{kpis['row_count']:,} records** across **{kpis['col_count']} columns**. "
            f"Total {sales_col or 'primary metric'} is **${kpis['total_primary_metric']:,.2f}**, "
            f"profit is **${kpis['total_profit']:,.2f}** ({kpis['profit_margin_pct']:.1f}% margin), "
            f"and data quality is **{quality['quality_score']}/100**.{extra}"
        )
        evidence_points.extend(root_cause.get("plain_english_summary", []))

    return {
        "question": question,
        "plain_answer": answer,
        "evidence": evidence_points[:6],
        "root_cause": root_cause,
    }


def build_business_health_pulse(
    df: pd.DataFrame,
    eda: dict[str, Any],
    quality: dict[str, Any],
    root_cause: dict[str, Any],
) -> dict[str, Any]:
    """Compute founder-friendly Business Health Score, 3 recovery scenarios, and urgent alerts."""
    kpis = eda["kpis"]
    roles = eda["roles"]
    leak = root_cause.get("loss_leakage", {})
    conc = root_cause.get("concentration_risk", {})
    drivers = root_cause.get("period_drivers", {})

    total_rev = float(kpis.get("total_primary_metric", 0.0))
    total_profit = float(kpis.get("total_profit", 0.0))
    margin_pct = float(kpis.get("profit_margin_pct", 0.0))
    quality_score = float(quality.get("quality_score", 100.0))
    recoverable = float(leak.get("recoverable_profit_potential", 0.0))

    # Composite Business Health Score (0-100): Data Trust (35%) + Profitability/Balance (40%) + Stability (25%)
    trust_pts = (quality_score / 100.0) * 35.0
    if roles.get("profit"):
        margin_pts = max(0.0, min(40.0, (margin_pct + 5.0) * 1.3))
    else:
        margin_pts = 28.0
    stability_pts = 25.0
    if conc.get("available") and conc.get("risk_level") == "High":
        stability_pts -= 10.0
    if drivers.get("available") and drivers.get("revenue_change_pct", 0) < -5:
        stability_pts -= 8.0
    health_score = round(max(10.0, min(100.0, trust_pts + margin_pts + stability_pts)), 0)

    # 3 Realistic Turnaround Scenarios (grounded in actual dataset baseline)
    base_profit = total_profit if roles.get("profit") else total_rev * 0.15
    scenarios = [
        {
            "name": "Conservative Fix",
            "assumption": "Recover 35% of negative-margin losses + 3% cost trim",
            "projected_gain": round(recoverable * 0.35 + total_rev * 0.015, 2),
            "new_profit": round(base_profit + recoverable * 0.35 + total_rev * 0.015, 2),
        },
        {
            "name": "Realistic Plan",
            "assumption": "Recover 70% of loss leaks + 5% price/mix uplift on top segments",
            "projected_gain": round(recoverable * 0.70 + total_rev * 0.035, 2),
            "new_profit": round(base_profit + recoverable * 0.70 + total_rev * 0.035, 2),
        },
        {
            "name": "Aggressive Growth",
            "assumption": "Eliminate 100% negative-margin discounts + 10% volume growth",
            "projected_gain": round(recoverable + total_rev * 0.06, 2),
            "new_profit": round(base_profit + recoverable + total_rev * 0.06, 2),
        },
    ]

    alerts: list[dict[str, str]] = []
    if leak.get("negative_records", 0) > 0:
        alerts.append({
            "severity": "high",
            "title": f"${recoverable:,.2f} Profit Leaking Across {leak['negative_records']} Orders",
            "detail": f"Worst segment: {leak['worst_segments'][0]['segment']} ({leak['worst_segments'][0]['margin_pct']}% margin)." if leak.get("worst_segments") else "Negative-profit transactions detected.",
        })
    if conc.get("available") and conc.get("risk_level") in ("High", "Moderate"):
        alerts.append({
            "severity": "medium",
            "title": f"{conc['risk_level']} Dependency on '{conc['top_entity']}' ({conc['top_share_pct']}%)",
            "detail": f"Diversify revenue outside {conc['top_entity']} to protect cash flow.",
        })
    if quality.get("issue_count", 0) > 0:
        alerts.append({
            "severity": "medium",
            "title": f"{quality['issue_count']} Data Mistakes May Distort Decisions",
            "detail": f"Data Trust Score is {quality_score}/100. Use 'Fix My Data' to repair safely with Undo support.",
        })
    if not alerts:
        alerts.append({
            "severity": "low",
            "title": "Healthy Baseline Operations Detected",
            "detail": "No severe leaks or data errors found. Focus on top-segment growth experiments.",
        })

    return {
        "health_score": int(health_score),
        "health_label": "Strong" if health_score >= 78 else ("Needs Attention" if health_score >= 55 else "Critical Action Needed"),
        "recoverable_profit": round(recoverable, 2),
        "quality_score": quality_score,
        "total_revenue": round(total_rev, 2),
        "total_profit": round(total_profit, 2),
        "margin_pct": round(margin_pct, 1),
        "alerts": alerts,
        "scenarios": scenarios,
        "plain_english_drivers": root_cause.get("plain_english_summary", []),
    }

