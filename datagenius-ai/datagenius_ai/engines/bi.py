"""Interactive Business Intelligence & Dashboard Generation Engine (Module J)."""

from __future__ import annotations

import base64
import json
import re
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .eda import _detect_roles
from .ml import forecast_time_series


def _decode_bdata(obj: Any) -> Any:
    """Convert Plotly 6 bdata binary payloads to plain JSON arrays for universal Plotly.js rendering."""
    if isinstance(obj, dict):
        if "dtype" in obj and "bdata" in obj and len(obj) <= 3:
            raw = base64.b64decode(obj["bdata"])
            arr = np.frombuffer(raw, dtype=np.dtype(obj["dtype"]))
            if "shape" in obj:
                shape = tuple(int(s) for s in str(obj["shape"]).split(","))
                arr = arr.reshape(shape)
            return arr.tolist()
        return {k: _decode_bdata(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_bdata(v) for v in obj]
    if isinstance(obj, (np.ndarray, pd.Series, pd.Index)):
        return obj.tolist()
    return obj


def _to_plotly_spec(fig: go.Figure) -> dict[str, Any]:
    return _decode_bdata(fig.to_dict())


def apply_dashboard_filters(
    df: pd.DataFrame,
    category_filter: list[str] | None = None,
    region_filter: list[str] | None = None,
    nl_command: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter dataset deterministically from UI slicers and natural-language dashboard commands."""
    roles = _detect_roles(df)
    out = df.copy()
    applied_notes: list[str] = []

    if category_filter and roles["category"] and roles["category"] in out.columns:
        out = out[out[roles["category"]].astype(str).isin(category_filter)]
        applied_notes.append(f"{roles['category']} in {category_filter}")

    if region_filter and roles["region"] and roles["region"] in out.columns:
        out = out[out[roles["region"]].astype(str).isin(region_filter)]
        applied_notes.append(f"{roles['region']} in {region_filter}")

    if nl_command and nl_command.strip():
        q = nl_command.lower().strip()
        if roles["category"] and roles["category"] in out.columns:
            matched_cats = [v for v in out[roles["category"]].dropna().unique() if str(v).lower() in q]
            if matched_cats:
                out = out[out[roles["category"]].isin(matched_cats)]
                applied_notes.append(f"NL matched {roles['category']}={matched_cats}")
        if roles["region"] and roles["region"] in out.columns:
            matched_regs = [v for v in out[roles["region"]].dropna().unique() if str(v).lower() in q]
            if matched_regs:
                out = out[out[roles["region"]].isin(matched_regs)]
                applied_notes.append(f"NL matched {roles['region']}={matched_regs}")
        if roles["sales"] and roles["sales"] in out.columns:
            m_gt = re.search(r"(?:greater than|above|>)\s*(\d+(?:\.\d+)?)", q)
            if m_gt:
                val = float(m_gt.group(1))
                out = out[out[roles["sales"]] > val]
                applied_notes.append(f"{roles['sales']} > {val}")
            m_lt = re.search(r"(?:less than|below|<)\s*(\d+(?:\.\d+)?)", q)
            if m_lt:
                val = float(m_lt.group(1))
                out = out[out[roles["sales"]] < val]
                applied_notes.append(f"{roles['sales']} < {val}")

    return out, {"roles": roles, "applied_filters": applied_notes}


def build_dashboard_spec(
    df: pd.DataFrame,
    title: str = "DataGenius Executive Intelligence Dashboard",
    category_filter: list[str] | None = None,
    region_filter: list[str] | None = None,
    nl_command: str | None = None,
) -> dict[str, Any]:
    """Generate interactive KPIs, filter options, and 6 coordinated Plotly charts."""
    filtered, filter_meta = apply_dashboard_filters(df, category_filter, region_filter, nl_command)
    roles = filter_meta["roles"]
    sales_col = roles["sales"]
    profit_col = roles["profit"]
    qty_col = roles["quantity"]
    cat_col = roles["category"]
    reg_col = roles["region"]
    date_col = roles["date"]

    # Available slicer options from unfiltered dataset
    slicers = {
        "category_col": cat_col,
        "categories": sorted([str(x) for x in df[cat_col].dropna().unique()]) if cat_col else [],
        "region_col": reg_col,
        "regions": sorted([str(x) for x in df[reg_col].dropna().unique()]) if reg_col else [],
    }

    total_sales = float(filtered[sales_col].sum()) if sales_col and not filtered.empty else 0.0
    total_profit = float(filtered[profit_col].sum()) if profit_col and not filtered.empty else 0.0
    margin_pct = round((total_profit / total_sales * 100), 2) if total_sales else 0.0
    avg_order = float(filtered[sales_col].mean()) if sales_col and not filtered.empty else 0.0

    kpis = [
        {"label": f"Total {sales_col or 'Metric'}", "value": f"${total_sales:,.2f}" if sales_col and "salary" not in sales_col.lower() else f"{total_sales:,.2f}", "numeric": round(total_sales, 2), "subtext": f"{len(filtered):,} records"},
        {"label": f"Total {profit_col or 'Avg Value'}", "value": f"${total_profit:,.2f}" if profit_col else f"{avg_order:,.2f}", "numeric": round(total_profit if profit_col else avg_order, 2), "subtext": f"{margin_pct:.1f}% margin" if profit_col else "Mean per record"},
        {"label": "Record Count", "value": f"{len(filtered):,}", "numeric": int(len(filtered)), "subtext": f"{len(filtered.columns)} columns"},
        {"label": f"Avg {qty_col or sales_col or 'Units'}", "value": f"{filtered[qty_col].mean():.2f}" if qty_col and not filtered.empty else f"{avg_order:,.2f}", "numeric": round(float(filtered[qty_col].mean()) if qty_col and not filtered.empty else avg_order, 2), "subtext": "Filtered active slice"},
    ]

    charts: list[dict[str, Any]] = []
    if filtered.empty:
        return {"title": title, "slicers": slicers, "applied_filters": filter_meta["applied_filters"], "kpis": kpis, "charts": charts}

    layout_theme = dict(
        plot_bgcolor="rgba(15, 23, 42, 0.35)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        margin=dict(l=40, r=20, t=42, b=36),
    )

    # Chart 1: Time Series + Forecast + 95% Interval
    if date_col and sales_col:
        fc = forecast_time_series(filtered, date_col, sales_col, horizon=4)
        if fc.get("available"):
            fig1 = go.Figure()
            hist_x = [r["period"] for r in fc["history"]]
            hist_y = [r["actual"] for r in fc["history"]]
            fig1.add_trace(go.Scatter(x=hist_x, y=hist_y, mode="lines+markers", name="Actual", line=dict(color="#38bdf8", width=3), fill="tozeroy", fillcolor="rgba(56,189,248,0.1)"))
            fc_x = [hist_x[-1]] + [r["period"] for r in fc["forecast"]]
            fc_y = [hist_y[-1]] + [r["forecast"] for r in fc["forecast"]]
            fig1.add_trace(go.Scatter(x=fc_x, y=fc_y, mode="lines+markers", name="AI Forecast", line=dict(color="#f43f5e", width=2.5, dash="dot")))
            fig1.update_layout(**layout_theme, title=f"{sales_col} Time Trend & 4-Month Forecast")
            charts.append({"id": "time_forecast", "title": f"{sales_col} Trajectory & Forecast", "insight": f"Monthly slope: {fc['slope_per_month']:+,.2f}/mo with expanding 95% interval.", "figure": _to_plotly_spec(fig1)})

    # Chart 2: Category Share Donut
    if cat_col and sales_col:
        cat_agg = filtered.groupby(cat_col, dropna=False)[sales_col].sum().reset_index()
        fig2 = px.pie(cat_agg, names=cat_col, values=sales_col, hole=0.48, color_discrete_sequence=px.colors.qualitative.Bold)
        fig2.update_layout(**layout_theme, title=f"{sales_col} Share by {cat_col}")
        charts.append({"id": "category_share", "title": f"{cat_col} Contribution", "insight": "Click any slice or use top filters to isolate segment unit economics.", "figure": _to_plotly_spec(fig2)})

    # Chart 3: Grouped Comparison (Sales vs Profit by Category)
    if cat_col and sales_col:
        agg_cols = {sales_col: "mean"}
        if profit_col and profit_col != sales_col:
            agg_cols[profit_col] = "mean"
        bar_df = filtered.groupby(cat_col, dropna=False).agg(agg_cols).reset_index()
        fig3 = go.Figure()
        fig3.add_trace(go.Bar(name=f"Avg {sales_col}", x=bar_df[cat_col].astype(str), y=bar_df[sales_col], marker_color="#38bdf8"))
        if profit_col and profit_col != sales_col:
            fig3.add_trace(go.Bar(name=f"Avg {profit_col}", x=bar_df[cat_col].astype(str), y=bar_df[profit_col], marker_color="#10b981"))
        fig3.update_layout(**layout_theme, barmode="group", title=f"Unit Economics by {cat_col}")
        charts.append({"id": "unit_economics", "title": f"Average {sales_col}" + (f" vs {profit_col}" if profit_col else ""), "insight": "Compares average transaction scale against net profitability.", "figure": _to_plotly_spec(fig3)})

    # Chart 4: Regional Bar + Profit Color
    if reg_col and sales_col:
        reg_agg = filtered.groupby(reg_col, dropna=False)[sales_col].sum().reset_index().sort_values(sales_col, ascending=False)
        fig4 = px.bar(reg_agg.head(12), x=reg_col, y=sales_col, color=sales_col, color_continuous_scale="Tealgrn")
        fig4.update_layout(**layout_theme, title=f"{sales_col} by {reg_col}")
        charts.append({"id": "regional_performance", "title": f"{reg_col} Performance", "insight": "Highlights geographic concentration and top regional hubs.", "figure": _to_plotly_spec(fig4)})

    # Chart 5: Scatter / Bubble Analysis
    num_cols = [c for c in filtered.select_dtypes(include=np.number).columns if "id" not in c.lower()]
    if len(num_cols) >= 2:
        x_col = sales_col or num_cols[0]
        y_col = profit_col if (profit_col and profit_col != x_col) else num_cols[1]
        sample = filtered.head(400)
        fig5 = px.scatter(
            sample,
            x=x_col,
            y=y_col,
            color=cat_col if cat_col else None,
            size=qty_col if qty_col and (sample[qty_col] > 0).all() else None,
            title=f"{x_col} vs {y_col} Distribution",
        )
        fig5.update_layout(**layout_theme)
        charts.append({"id": "bubble_scatter", "title": f"{x_col} vs {y_col} Dispersion", "insight": "Upper-right markers show high-value high-margin transactions; lower-right flags margin leakage.", "figure": _to_plotly_spec(fig5)})

    # Chart 6: Correlation Heatmap
    if len(num_cols) >= 2:
        corr = filtered[num_cols[:7]].corr().round(2)
        fig6 = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Numeric Correlation Matrix")
        fig6.update_layout(**layout_theme)
        charts.append({"id": "correlation_heatmap", "title": "Feature Correlation Matrix", "insight": "Identifies strong linear associations for feature selection and driver analysis.", "figure": _to_plotly_spec(fig6)})

    return {
        "title": title,
        "slicers": slicers,
        "applied_filters": filter_meta["applied_filters"],
        "kpis": kpis,
        "charts": charts,
    }


def export_powerbi_pbids(dataset_name: str, parquet_path: str) -> str:
    """Generate a Power BI Data Source (.pbids) connection descriptor without requiring Power BI runtime."""
    payload = {
        "version": "0.1",
        "connections": [
            {
                "details": {
                    "protocol": "file",
                    "address": {"path": parquet_path},
                },
                "options": {},
                "mode": "Import",
            }
        ],
        "metadata": {"source": "DataGenius AI", "dataset": dataset_name},
    }
    return json.dumps(payload, indent=2)
