"""Deterministic EDA, statistical testing, ML modeling, and BI chart builder."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def align_semantic_columns(df: pd.DataFrame) -> dict[str, str | None]:
    """Identify primary metric, profit/secondary metric, quantity, category, region, and date columns."""
    lower_map = {str(c).lower().strip(): str(c) for c in df.columns}
    num_cols = [str(c) for c in df.select_dtypes(include=[np.number]).columns]
    cat_cols = [
        str(c)
        for c in df.select_dtypes(exclude=[np.number, "datetime64[ns]", "datetime64"]).columns
        if 2 <= df[c].nunique(dropna=True) <= 40
    ]
    date_cols = [str(c) for c in df.select_dtypes(include=["datetime64[ns]", "datetime64"]).columns]

    def pick_from(candidates: list[str]) -> str | None:
        for cand in candidates:
            if cand in lower_map:
                return lower_map[cand]
        return None

    sales_col = pick_from(["sales", "revenue", "price", "amount", "total", "total_price", "value"]) or (num_cols[0] if num_cols else None)
    profit_col = pick_from(["profit", "margin", "net_profit", "earnings", "gain"]) or (
        next((c for c in num_cols if c != sales_col), None)
    )
    qty_col = pick_from(["quantity", "qty", "units", "count", "volume"]) or (
        next((c for c in num_cols if c not in {sales_col, profit_col}), None)
    )
    cat_col = pick_from(["category", "department", "segment", "type", "product_category", "sub-category"]) or (
        cat_cols[0] if cat_cols else None
    )
    reg_col = pick_from(["region", "shopping_mall", "country", "state", "city", "location", "branch"]) or (
        next((c for c in cat_cols if c != cat_col), None)
    )
    date_col = pick_from(["order date", "order_date", "invoice_date", "date", "created_at", "timestamp"]) or (
        date_cols[0] if date_cols else None
    )

    return {
        "sales": sales_col,
        "profit": profit_col,
        "quantity": qty_col,
        "category": cat_col,
        "region": reg_col,
        "date": date_col,
    }


def _normal_two_sided_p(z: float) -> float:
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def run_eda_and_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive stats, top correlations, and two-group significance tests."""
    cols = align_semantic_columns(df)
    num_cols = [str(c) for c in df.select_dtypes(include=[np.number]).columns]

    describe_dict: list[dict[str, Any]] = []
    if num_cols:
        desc = df[num_cols].describe().T.reset_index().rename(columns={"index": "column"})
        for _, row in desc.iterrows():
            describe_dict.append(
                {
                    "column": str(row["column"]),
                    "count": int(row["count"]),
                    "mean": round(float(row["mean"]), 3) if pd.notna(row["mean"]) else None,
                    "std": round(float(row["std"]), 3) if pd.notna(row["std"]) else None,
                    "min": round(float(row["min"]), 3) if pd.notna(row["min"]) else None,
                    "median": round(float(row["50%"]), 3) if pd.notna(row["50%"]) else None,
                    "max": round(float(row["max"]), 3) if pd.notna(row["max"]) else None,
                }
            )

    # Pairwise Pearson correlations
    correlations: list[dict[str, Any]] = []
    if len(num_cols) >= 2:
        corr_matrix = df[num_cols].corr(numeric_only=True)
        seen: set[tuple[str, str]] = set()
        for c1 in num_cols:
            for c2 in num_cols:
                if c1 == c2 or (c2, c1) in seen:
                    continue
                seen.add((c1, c2))
                r = corr_matrix.loc[c1, c2]
                if pd.notna(r):
                    correlations.append({"feature_a": c1, "feature_b": c2, "pearson_r": round(float(r), 4)})
        correlations.sort(key=lambda item: abs(item["pearson_r"]), reverse=True)

    # Hypothesis test: compare top-2 groups of primary category on primary metric (Welch approx)
    hypothesis_tests: list[dict[str, Any]] = []
    metric = cols["sales"]
    group_col = cols["category"]
    if metric and group_col and pd.api.types.is_numeric_dtype(df[metric]):
        top_groups = df[group_col].dropna().value_counts().head(2).index.tolist()
        if len(top_groups) == 2:
            g1 = df.loc[df[group_col] == top_groups[0], metric].dropna().astype(float)
            g2 = df.loc[df[group_col] == top_groups[1], metric].dropna().astype(float)
            if len(g1) >= 5 and len(g2) >= 5:
                se = math.sqrt((g1.var(ddof=1) / len(g1)) + (g2.var(ddof=1) / len(g2)))
                if se > 0:
                    z_stat = (float(g1.mean()) - float(g2.mean())) / se
                    p_val = _normal_two_sided_p(z_stat)
                    hypothesis_tests.append(
                        {
                            "test": "Two-sample Welch mean difference",
                            "hypothesis": f"{metric} differs between {group_col}='{top_groups[0]}' and '{top_groups[1]}'",
                            "group_a": str(top_groups[0]),
                            "mean_a": round(float(g1.mean()), 2),
                            "group_b": str(top_groups[1]),
                            "mean_b": round(float(g2.mean()), 2),
                            "z_statistic": round(z_stat, 3),
                            "p_value": round(p_val, 6),
                            "significant_at_0_05": p_val < 0.05,
                        }
                    )

    return {
        "aligned_columns": cols,
        "summary_stats": describe_dict,
        "top_correlations": correlations[:8],
        "hypothesis_tests": hypothesis_tests,
    }


def run_ml_benchmark(df: pd.DataFrame) -> dict[str, Any]:
    """Train Ridge vs RandomForest with proper train/test split & leakage checks."""
    cols = align_semantic_columns(df)
    target = cols["profit"] or cols["sales"]
    if not target or not pd.api.types.is_numeric_dtype(df[target]):
        return {"status": "skipped", "reason": "No numeric target column available for regression."}

    candidate_features = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if str(c) != target and not any(k in str(c).lower() for k in ("id", "uuid", "code", "zip"))
    ]
    if not candidate_features or len(df) < 30:
        return {"status": "skipped", "reason": "Need at least 30 rows and 1 non-ID numeric feature."}

    work = df[candidate_features + [target]].dropna()
    if len(work) < 30:
        return {"status": "skipped", "reason": "Insufficient non-null rows after alignment."}

    X = work[candidate_features]
    y = work[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    ridge = Ridge(alpha=1.0).fit(X_train, y_train)
    rf = RandomForestRegressor(n_estimators=60, max_depth=8, random_state=42, n_jobs=1).fit(X_train, y_train)

    models_out = []
    best_model_name = "Ridge"
    best_r2 = -1e9
    best_rf_importances: list[dict[str, Any]] = []

    for name, mdl in [("Ridge Regression (Baseline)", ridge), ("Random Forest Regressor", rf)]:
        preds = mdl.predict(X_test)
        r2 = float(r2_score(y_test, preds))
        rmse = float(math.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        models_out.append(
            {
                "model": name,
                "r2_test": round(r2, 4),
                "rmse_test": round(rmse, 3),
                "mae_test": round(mae, 3),
            }
        )
        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name

    for feat, imp in sorted(zip(candidate_features, rf.feature_importances_), key=lambda x: x[1], reverse=True):
        best_rf_importances.append({"feature": str(feat), "importance": round(float(imp), 4)})

    return {
        "status": "completed",
        "target": target,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "features_used": [str(c) for c in candidate_features],
        "leakage_guard": "Excluded identifier/code columns; fitted strictly on 80% training split.",
        "best_model": best_model_name,
        "model_comparison": models_out,
        "feature_importance": best_rf_importances[:8],
    }


def build_dashboard_bundle(df: pd.DataFrame) -> dict[str, Any]:
    """Produce KPIs and plain-JSON Plotly specs (no bdata) for the native BI Canvas."""
    cols = align_semantic_columns(df)
    sales_col = cols["sales"]
    profit_col = cols["profit"]
    qty_col = cols["quantity"]
    cat_col = cols["category"]
    reg_col = cols["region"]
    date_col = cols["date"]

    total_sales = float(df[sales_col].sum()) if sales_col else float(len(df))
    total_profit = float(df[profit_col].sum()) if profit_col else 0.0
    margin_pct = round((total_profit / total_sales * 100), 2) if total_sales else 0.0
    avg_qty = round(float(df[qty_col].mean()), 2) if qty_col else 1.0

    kpis = [
        {"label": f"Total {sales_col or 'Records'}", "value": f"{total_sales:,.2f}" if sales_col else f"{len(df):,}", "raw": total_sales},
        {"label": f"Total {profit_col or 'Secondary Metric'}", "value": f"{total_profit:,.2f}", "raw": total_profit},
        {"label": "Margin / Ratio", "value": f"{margin_pct:.1f}%", "raw": margin_pct},
        {"label": "Total Rows", "value": f"{len(df):,}", "raw": len(df)},
        {"label": f"Avg {qty_col or 'Columns'}", "value": f"{avg_qty:.2f}" if qty_col else f"{len(df.columns)}", "raw": avg_qty},
    ]

    charts: list[dict[str, Any]] = []

    # Chart 1: Time Series + Linear Trendline
    if date_col and sales_col:
        ts_df = df[[date_col, sales_col]].copy()
        ts_df[date_col] = pd.to_datetime(ts_df[date_col], errors="coerce")
        ts_df = ts_df.dropna(subset=[date_col])
        if not ts_df.empty:
            monthly = ts_df.groupby(ts_df[date_col].dt.to_period("M"))[sales_col].sum().reset_index()
            monthly["month"] = monthly[date_col].dt.strftime("%Y-%m-%d")
            x_vals = monthly["month"].tolist()
            y_vals = [round(float(v), 2) for v in monthly[sales_col].tolist()]
            traces = [
                {
                    "type": "scatter",
                    "mode": "lines+markers",
                    "name": sales_col,
                    "x": x_vals,
                    "y": y_vals,
                    "line": {"color": "#38bdf8", "width": 3},
                    "fill": "tozeroy",
                    "fillcolor": "rgba(56, 189, 248, 0.10)",
                }
            ]
            if len(y_vals) >= 3:
                idx = np.arange(len(y_vals))
                slope, intercept = np.polyfit(idx, y_vals, 1)
                trend = [round(float(slope * i + intercept), 2) for i in idx]
                traces.append(
                    {
                        "type": "scatter",
                        "mode": "lines",
                        "name": "Linear Forecast Trend",
                        "x": x_vals,
                        "y": trend,
                        "line": {"color": "#f43f5e", "width": 2, "dash": "dot"},
                    }
                )
            charts.append(
                {
                    "id": "trend_over_time",
                    "title": f"{sales_col} Over Time + Linear Trend",
                    "takeaway": "Tracks monthly trajectory against fitted linear slope.",
                    "data": traces,
                    "layout": {"xaxis": {"title": "Month"}, "yaxis": {"title": sales_col}},
                }
            )

    # Chart 2: Category Breakdown Donut
    if cat_col and sales_col:
        cat_df = df.groupby(cat_col, dropna=False)[sales_col].sum().sort_values(ascending=False).head(10).reset_index()
        charts.append(
            {
                "id": "category_share",
                "title": f"{sales_col} Share by {cat_col}",
                "takeaway": f"Top segment '{cat_df.iloc[0][cat_col]}' drives {cat_df.iloc[0][sales_col] / max(cat_df[sales_col].sum(), 1e-9) * 100:.1f}% of volume.",
                "data": [
                    {
                        "type": "pie",
                        "hole": 0.45,
                        "labels": [str(v) for v in cat_df[cat_col].tolist()],
                        "values": [round(float(v), 2) for v in cat_df[sales_col].tolist()],
                    }
                ],
                "layout": {},
            }
        )

    # Chart 3: Region / Secondary Dimension Bar
    if reg_col and sales_col:
        reg_df = df.groupby(reg_col, dropna=False)[sales_col].sum().sort_values(ascending=False).head(12).reset_index()
        charts.append(
            {
                "id": "region_bar",
                "title": f"{sales_col} by {reg_col}",
                "takeaway": f"Highest contributing {reg_col}: {reg_df.iloc[0][reg_col]}.",
                "data": [
                    {
                        "type": "bar",
                        "name": sales_col,
                        "x": [str(v) for v in reg_df[reg_col].tolist()],
                        "y": [round(float(v), 2) for v in reg_df[sales_col].tolist()],
                        "marker": {"color": "#8b5cf6"},
                    }
                ],
                "layout": {"xaxis": {"title": reg_col}, "yaxis": {"title": sales_col}},
            }
        )

    # Chart 4: Category Margin Comparison
    if cat_col and sales_col and profit_col:
        m_df = df.groupby(cat_col)[[sales_col, profit_col]].mean().reset_index().head(10)
        charts.append(
            {
                "id": "category_avg_compare",
                "title": f"Avg {sales_col} vs {profit_col} by {cat_col}",
                "takeaway": "Reveals margin efficiency across categories.",
                "data": [
                    {
                        "type": "bar",
                        "name": f"Avg {sales_col}",
                        "x": [str(v) for v in m_df[cat_col].tolist()],
                        "y": [round(float(v), 2) for v in m_df[sales_col].tolist()],
                        "marker": {"color": "#06b6d4"},
                    },
                    {
                        "type": "bar",
                        "name": f"Avg {profit_col}",
                        "x": [str(v) for v in m_df[cat_col].tolist()],
                        "y": [round(float(v), 2) for v in m_df[profit_col].tolist()],
                        "marker": {"color": "#10b981"},
                    },
                ],
                "layout": {"barmode": "group", "xaxis": {"title": cat_col}, "yaxis": {"title": "Average"}},
            }
        )

    # Chart 5: Scatter Relationship
    if sales_col and profit_col:
        sample = df[[sales_col, profit_col] + ([cat_col] if cat_col else [])].dropna().head(400)
        charts.append(
            {
                "id": "scatter_relationship",
                "title": f"{sales_col} vs {profit_col} Distribution",
                "takeaway": "Highlights high-profit deals vs negative-margin outliers.",
                "data": [
                    {
                        "type": "scatter",
                        "mode": "markers",
                        "name": "Transactions",
                        "x": [round(float(v), 2) for v in sample[sales_col].tolist()],
                        "y": [round(float(v), 2) for v in sample[profit_col].tolist()],
                        "text": [str(v) for v in sample[cat_col].tolist()] if cat_col else [],
                        "marker": {"size": 8, "color": "#22d3ee", "opacity": 0.72},
                    }
                ],
                "layout": {"xaxis": {"title": sales_col}, "yaxis": {"title": profit_col}},
            }
        )

    return {
        "aligned_columns": cols,
        "kpis": kpis,
        "charts": charts,
        "filter_options": {
            "category_col": cat_col,
            "categories": sorted([str(v) for v in df[cat_col].dropna().unique().tolist()])[:40] if cat_col else [],
            "region_col": reg_col,
            "regions": sorted([str(v) for v in df[reg_col].dropna().unique().tolist()])[:40] if reg_col else [],
        },
    }
