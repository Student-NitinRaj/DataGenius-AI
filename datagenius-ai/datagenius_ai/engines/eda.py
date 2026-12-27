"""Automated Exploratory Data Analysis & Statistical Inference Engine (Module E)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def _detect_roles(df: pd.DataFrame) -> dict[str, str | None]:
    """Identify primary numeric, profit, quantity, categorical, and datetime columns."""
    cols_lower = {c.lower().strip(): c for c in df.columns}
    sales_col = next((cols_lower[k] for k in ("sales", "revenue", "price", "amount", "total", "salary") if k in cols_lower), None)
    profit_col = next((cols_lower[k] for k in ("profit", "margin", "earnings", "net_profit") if k in cols_lower), None)
    qty_col = next((cols_lower[k] for k in ("quantity", "qty", "units", "count") if k in cols_lower), None)
    cat_col = next((cols_lower[k] for k in ("category", "department", "segment", "type", "sub-category") if k in cols_lower), None)
    reg_col = next((cols_lower[k] for k in ("region", "country", "state", "city", "shopping_mall", "location") if k in cols_lower), None)
    date_col = next((c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])), None)

    num_cols = [c for c in df.select_dtypes(include=np.number).columns if "id" not in c.lower()]
    if not sales_col and num_cols:
        sales_col = num_cols[0]
    if profit_col == sales_col:
        profit_col = None
    if not profit_col:
        other_nums = [c for c in num_cols if c != sales_col]
        if other_nums and any(k in other_nums[0].lower() for k in ("profit", "margin", "score", "bonus", "net")):
            profit_col = other_nums[0]
    if not cat_col:
        obj_cols = [c for c in df.select_dtypes(include="object").columns if 2 <= df[c].nunique() <= 20]
        cat_col = obj_cols[0] if obj_cols else None
    if not reg_col:
        obj_cols = [c for c in df.select_dtypes(include="object").columns if c != cat_col and 2 <= df[c].nunique() <= 25]
        reg_col = obj_cols[0] if obj_cols else None

    return {
        "sales": sales_col,
        "profit": profit_col,
        "quantity": qty_col,
        "category": cat_col,
        "region": reg_col,
        "date": date_col,
    }


def run_eda_suite(df: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive stats, correlations, hypothesis tests, trends, and KPIs."""
    roles = _detect_roles(df)
    num_cols = [c for c in df.select_dtypes(include=np.number).columns]
    cat_cols = [c for c in df.select_dtypes(include="object").columns if 2 <= df[c].nunique() <= 25]

    # 1. Descriptive Statistics
    descriptive: dict[str, Any] = {}
    for col in num_cols[:12]:
        s = df[col].dropna()
        if s.empty:
            continue
        descriptive[col] = {
            "count": int(len(s)),
            "mean": round(float(s.mean()), 4),
            "median": round(float(s.median()), 4),
            "std": round(float(s.std(ddof=1)) if len(s) > 1 else 0.0, 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
            "skew": round(float(s.skew()) if len(s) > 2 else 0.0, 4),
        }

    # 2. Correlation Analysis (Pearson + Spearman)
    correlations: list[dict[str, Any]] = []
    if len(num_cols) >= 2:
        clean_num = df[num_cols[:8]].dropna()
        if len(clean_num) >= 5:
            p_mat = clean_num.corr(method="pearson")
            s_mat = clean_num.corr(method="spearman")
            seen = set()
            for c1 in p_mat.columns:
                for c2 in p_mat.columns:
                    if c1 == c2 or (c2, c1) in seen:
                        continue
                    seen.add((c1, c2))
                    r_val = float(p_mat.loc[c1, c2])
                    rho_val = float(s_mat.loc[c1, c2])
                    if not np.isnan(r_val):
                        correlations.append({
                            "col_a": c1,
                            "col_b": c2,
                            "pearson_r": round(r_val, 4),
                            "spearman_rho": round(rho_val, 4) if not np.isnan(rho_val) else 0.0,
                            "strength": "strong" if abs(r_val) >= 0.7 else ("moderate" if abs(r_val) >= 0.4 else "weak"),
                            "note": "Correlation does not imply causation.",
                        })
            correlations.sort(key=lambda x: abs(x["pearson_r"]), reverse=True)

    # 3. Hypothesis Testing (Group differences via ANOVA / Kruskal-Wallis & Chi-Square)
    hypothesis_tests: list[dict[str, Any]] = []
    target_metric = roles["sales"]
    if target_metric and roles["category"] and roles["category"] in df.columns:
        cat_col = roles["category"]
        groups = [g[target_metric].dropna().values for _, g in df.groupby(cat_col) if len(g[target_metric].dropna()) >= 3]
        if len(groups) >= 2:
            stat, p_val = stats.kruskal(*groups)
            hypothesis_tests.append({
                "test_name": f"Kruskal-Wallis H-test ({target_metric} across {cat_col})",
                "statistic": round(float(stat), 4),
                "p_value": round(float(p_val), 6),
                "significant_at_0_05": bool(p_val < 0.05),
                "interpretation": (
                    f"{cat_col} segments show statistically significant differences in {target_metric} (p={p_val:.4g})."
                    if p_val < 0.05
                    else f"No statistically significant difference in {target_metric} across {cat_col} (p={p_val:.4g})."
                ),
                "assumptions": "Non-parametric rank test; robust to skewness and non-normality.",
            })

    if len(cat_cols) >= 2:
        ct = pd.crosstab(df[cat_cols[0]], df[cat_cols[1]])
        if ct.shape[0] >= 2 and ct.shape[1] >= 2 and ct.values.sum() >= 20:
            chi2, p_val, dof, _ = stats.chi2_contingency(ct)
            hypothesis_tests.append({
                "test_name": f"Chi-Square Independence ({cat_cols[0]} vs {cat_cols[1]})",
                "statistic": round(float(chi2), 4),
                "p_value": round(float(p_val), 6),
                "significant_at_0_05": bool(p_val < 0.05),
                "interpretation": (
                    f"Distribution of {cat_cols[0]} depends significantly on {cat_cols[1]} (dof={dof}, p={p_val:.4g})."
                    if p_val < 0.05
                    else f"{cat_cols[0]} and {cat_cols[1]} appear statistically independent (p={p_val:.4g})."
                ),
                "assumptions": "Assumes independent observations and expected cell frequencies >= 5.",
            })

    # 4. Business KPI & Segment Breakdown
    kpis: dict[str, Any] = {
        "row_count": int(len(df)),
        "col_count": int(len(df.columns)),
        "primary_metric_col": target_metric,
        "profit_col": roles["profit"],
        "category_col": roles["category"],
        "region_col": roles["region"],
        "date_col": roles["date"],
        "total_primary_metric": round(float(df[target_metric].sum()), 2) if target_metric else 0.0,
        "avg_primary_metric": round(float(df[target_metric].mean()), 2) if target_metric else 0.0,
        "total_profit": round(float(df[roles["profit"]].sum()), 2) if roles["profit"] else 0.0,
        "avg_quantity": round(float(df[roles["quantity"]].mean()), 2) if roles["quantity"] else 1.0,
    }
    if kpis["total_primary_metric"] and roles["profit"]:
        kpis["profit_margin_pct"] = round(kpis["total_profit"] / kpis["total_primary_metric"] * 100, 2)
    else:
        kpis["profit_margin_pct"] = 0.0

    segments: list[dict[str, Any]] = []
    if roles["category"] and target_metric:
        agg_dict: dict[str, Any] = {target_metric: ["count", "sum", "mean"]}
        if roles["profit"] and roles["profit"] != target_metric:
            agg_dict[roles["profit"]] = ["sum", "mean"]
        grp = df.groupby(roles["category"], dropna=False).agg(agg_dict)
        grp.columns = ["_".join(col).strip("_") for col in grp.columns]
        grp = grp.reset_index().sort_values(f"{target_metric}_sum", ascending=False)
        segments = grp.head(15).fillna(0).to_dict(orient="records")

    # 5. Time-Series Trend Assessment
    time_trend: dict[str, Any] = {"available": False}
    if roles["date"] and target_metric:
        ts = df[[roles["date"], target_metric]].dropna().copy()
        if len(ts) >= 6:
            ts["period"] = ts[roles["date"]].dt.to_period("M").dt.to_timestamp()
            monthly = ts.groupby("period")[target_metric].sum().sort_index()
            if len(monthly) >= 3:
                x = np.arange(len(monthly))
                slope, intercept = np.polyfit(x, monthly.values, 1)
                first_val, last_val = float(monthly.iloc[0]), float(monthly.iloc[-1])
                pct_change = round(((last_val - first_val) / abs(first_val)) * 100, 2) if first_val else 0.0
                time_trend = {
                    "available": True,
                    "periods": int(len(monthly)),
                    "slope_per_month": round(float(slope), 2),
                    "direction": "upward" if slope > 0 else ("downward" if slope < 0 else "flat"),
                    "first_period": monthly.index[0].strftime("%Y-%m"),
                    "last_period": monthly.index[-1].strftime("%Y-%m"),
                    "period_change_pct": pct_change,
                    "monthly_series": [
                        {"period": idx.strftime("%Y-%m-%d"), "value": round(float(val), 2)}
                        for idx, val in monthly.items()
                    ],
                }

    # 6. Evidence-backed Findings Summary
    findings: list[dict[str, Any]] = []
    if segments and roles["category"]:
        top_seg = segments[0]
        findings.append({
            "title": f"Top {roles['category']} driver: {top_seg[roles['category']]}",
            "evidence": f"Accounts for {top_seg[f'{target_metric}_sum']:,.2f} across {int(top_seg[f'{target_metric}_count'])} records.",
            "status": "Confirmed in Data",
            "limitation": "Observational aggregation; does not isolate promotional or seasonal effects.",
        })
    if correlations:
        top_c = correlations[0]
        findings.append({
            "title": f"Strongest linear relationship: {top_c['col_a']} & {top_c['col_b']}",
            "evidence": f"Pearson r = {top_c['pearson_r']}, Spearman rho = {top_c['spearman_rho']}.",
            "status": "Confirmed in Data",
            "limitation": top_c["note"],
        })
    if hypothesis_tests:
        findings.append({
            "title": hypothesis_tests[0]["test_name"],
            "evidence": hypothesis_tests[0]["interpretation"],
            "status": "Confirmed in Data",
            "limitation": hypothesis_tests[0]["assumptions"],
        })
    if time_trend.get("available"):
        findings.append({
            "title": f"Monthly {target_metric} trajectory is {time_trend['direction']}",
            "evidence": f"Slope {time_trend['slope_per_month']:+,.2f}/month ({time_trend['period_change_pct']:+.1f}% from {time_trend['first_period']} to {time_trend['last_period']}).",
            "status": "Confirmed in Data",
            "limitation": "Linear trend summarizes net direction; inspect monthly peaks/troughs before budgeting.",
        })

    return {
        "roles": roles,
        "kpis": kpis,
        "descriptive": descriptive,
        "correlations": correlations[:10],
        "hypothesis_tests": hypothesis_tests,
        "segments": segments,
        "time_trend": time_trend,
        "findings": findings,
    }
