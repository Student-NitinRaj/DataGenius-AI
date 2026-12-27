"""Coordinated Two-Level Reporting (Report A Plain & Report B Technical) + Verified Export Studio."""

from __future__ import annotations

import html
import json
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import EXPORT_DIR
from .ingestion import file_sha256


def generate_two_level_reports(
    project_name: str,
    dataset_name: str,
    version_num: int,
    problem_statement: str,
    quality: dict[str, Any],
    eda: dict[str, Any],
    ml: dict[str, Any],
    dashboard: dict[str, Any],
) -> tuple[str, str]:
    """Generate Report A (Plain Executive) and Report B (Technical Audit) from identical metrics."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    kpis = dashboard.get("kpis", [])
    kpi_cards_html = "".join(
        f"<div class='card'><div class='lbl'>{html.escape(k['label'])}</div><div class='val'>{html.escape(str(k['value']))}</div></div>"
        for k in kpis
    )
    findings = [c["takeaway"] for c in dashboard.get("charts", []) if c.get("takeaway")]
    if eda.get("top_correlations"):
        c0 = eda["top_correlations"][0]
        findings.append(
            f"Strongest measured statistical relationship: {c0['feature_a']} vs {c0['feature_b']} (r = {c0['pearson_r']})."
        )
    if ml.get("status") == "completed":
        best = max(ml["model_comparison"], key=lambda m: m["r2_test"])
        findings.append(
            f"Predictive benchmark ({ml['best_model']}) explains R2 = {best['r2_test']} of test-set variance in '{ml['target']}'."
        )

    base_css = """
    body{font-family:system-ui,-apple-system,sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:32px;line-height:1.6}
    .wrap{max-width:980px;margin:auto;background:#1e293b;padding:32px;border-radius:16px;border:1px solid #334155}
    h1,h2,h3{color:#f8fafc} .meta{color:#94a3b8;font-size:13px;margin-bottom:24px}
    .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}
    .card{background:#0f172a;padding:14px;border-radius:10px;border:1px solid #334155}
    .lbl{font-size:12px;color:#94a3b8;text-transform:uppercase}.val{font-size:22px;font-weight:700;color:#38bdf8}
    table{width:100%;border-collapse:collapse;margin:12px 0;font-size:14px}
    th,td{border:1px solid #334155;padding:8px 10px;text-align:left} th{background:#0f172a}
    .badge{display:inline-block;padding:2px 8px;border-radius:99px;font-size:12px;background:#1d4ed8;color:#fff}
    """

    findings_li = "".join(f"<li>{html.escape(f)}</li>" for f in findings) or "<li>Baseline descriptive profile completed.</li>"
    issues_li = "".join(
        f"<li><b>{html.escape(i['problem'])}</b> — affects {i['affected_pct']}% of rows ({html.escape(', '.join(i['columns']))}).</li>"
        for i in quality.get("issues", [])
    ) or "<li>No major data-quality anomalies detected.</li>"

    report_a = f"""<!doctype html><html><head><meta charset='utf-8'><title>Executive Business Report</title><style>{base_css}</style></head>
<body><div class='wrap'>
<span class='badge'>Report A • Plain-Language Executive Summary</span>
<h1>{html.escape(project_name)}: Business Diagnosis</h1>
<div class='meta'>Generated: {now_str} • Dataset: {html.escape(dataset_name)} (v{version_num}) • Quality Score: {quality['quality_score']}/100</div>
<h2>Business Question</h2><p>{html.escape(problem_statement or 'Evaluate overall business performance, margin health, and operational risks.')}</p>
<h2>Key Verified Numbers</h2><div class='grid'>{kpi_cards_html}</div>
<h2>What Is Happening in Simple Terms</h2><ul>{findings_li}</ul>
<h2>Data Health Check</h2><ul>{issues_li}</ul>
<h2>Recommended Next Actions (30 / 60 / 90 Days)</h2>
<ul>
<li><b>Days 1–30 (Quick Wins):</b> Resolve top quality issues in the Cleaning Studio and audit lowest-margin categories shown in the dashboard.</li>
<li><b>Days 31–60 (Experiments):</b> Run targeted pricing/retention tests on underperforming segments identified by correlation & significance checks.</li>
<li><b>Days 61–90 (Scale):</b> Operationalize forecasting and connect live external data/competitor benchmarks once verified public sources are added.</li>
</ul>
<h2>Mini Glossary</h2>
<ul><li><b>R2 (Model Fit):</b> Percentage of variation in your target metric explained on unseen test data (closer to 1.0 is stronger).</li>
<li><b>Correlation (r):</b> Measures whether two numbers move together (-1 to +1); correlation alone does not prove cause.</li></ul>
</div></body></html>"""

    stats_rows = "".join(
        f"<tr><td>{html.escape(s['column'])}</td><td>{s['count']}</td><td>{s['mean']}</td><td>{s['std']}</td><td>{s['min']}</td><td>{s['median']}</td><td>{s['max']}</td></tr>"
        for s in eda.get("summary_stats", [])
    )
    ml_rows = "".join(
        f"<tr><td>{html.escape(m['model'])}</td><td>{m['r2_test']}</td><td>{m['rmse_test']}</td><td>{m['mae_test']}</td></tr>"
        for m in ml.get("model_comparison", [])
    )
    report_b = f"""<!doctype html><html><head><meta charset='utf-8'><title>Technical Audit Report</title><style>{base_css}</style></head>
<body><div class='wrap'>
<span class='badge'>Report B • Technical & Statistical Audit</span>
<h1>{html.escape(project_name)} — Technical Specification & Findings</h1>
<div class='meta'>Generated: {now_str} • Source: {html.escape(dataset_name)} (Parquet v{version_num}) • Rows: {quality['row_count']:,} • Cols: {quality['col_count']}</div>
<h2>1. Coordinated KPI Baseline</h2><div class='grid'>{kpi_cards_html}</div>
<h2>2. Data Quality Profile (Score: {quality['quality_score']}/100)</h2><ul>{issues_li}</ul>
<h2>3. Descriptive Statistics</h2>
<table><thead><tr><th>Column</th><th>Count</th><th>Mean</th><th>Std</th><th>Min</th><th>Median</th><th>Max</th></tr></thead><tbody>{stats_rows}</tbody></table>
<h2>4. Machine Learning Validation</h2>
<p>Leakage Guard: {html.escape(str(ml.get('leakage_guard', ml.get('reason', 'N/A'))))}</p>
<table><thead><tr><th>Model</th><th>Test R2</th><th>RMSE</th><th>MAE</th></tr></thead><tbody>{ml_rows}</tbody></table>
<h2>5. Reproducibility & Limitations</h2>
<p>All metrics were computed deterministically with DuckDB, Pandas, and Scikit-learn on immutable Parquet version v{version_num}. External competitor benchmarks are omitted unless verified web connectors are configured.</p>
</div></body></html>"""

    return report_a, report_b


def build_verified_export(
    *,
    parquet_path: str,
    dataset_name: str,
    version_num: int,
    kind: str,
    report_a_html: str = "",
    report_b_html: str = "",
    sql_history: list[str] | None = None,
    python_history: list[str] | None = None,
) -> dict[str, Any]:
    """Generate an export file, verify its existence and size > 0, and return metadata."""
    stem = Path(dataset_name).stem.replace(" ", "_")
    uid = uuid.uuid4().hex[:8]
    df = pd.read_parquet(parquet_path)

    if kind == "csv":
        out = EXPORT_DIR / f"{stem}_v{version_num}_{uid}.csv"
        df.to_csv(out, index=False)
    elif kind == "xlsx":
        out = EXPORT_DIR / f"{stem}_v{version_num}_{uid}.xlsx"
        df.to_excel(out, index=False, engine="openpyxl")
    elif kind == "parquet":
        out = EXPORT_DIR / f"{stem}_v{version_num}_{uid}.parquet"
        df.to_parquet(out, index=False, engine="pyarrow")
    elif kind == "report_a":
        out = EXPORT_DIR / f"{stem}_Report_A_Executive_{uid}.html"
        out.write_text(report_a_html, encoding="utf-8")
    elif kind == "report_b":
        out = EXPORT_DIR / f"{stem}_Report_B_Technical_{uid}.html"
        out.write_text(report_b_html, encoding="utf-8")
    elif kind == "py":
        out = EXPORT_DIR / f"{stem}_pipeline_{uid}.py"
        code = "\n\n".join(python_history or ["# Reproducible DataGenius AI Script\nimport pandas as pd\ndf = pd.read_parquet('data.parquet')\nprint(df.describe())"])
        out.write_text(code, encoding="utf-8")
    elif kind == "sql":
        out = EXPORT_DIR / f"{stem}_queries_{uid}.sql"
        sql = "\n\n".join(sql_history or ["-- Reproducible DuckDB SQL\nSELECT COUNT(*) AS total_rows FROM data;"])
        out.write_text(sql, encoding="utf-8")
    elif kind == "ipynb":
        out = EXPORT_DIR / f"{stem}_notebook_{uid}.ipynb"
        nb = {
            "cells": [
                {"cell_type": "markdown", "metadata": {}, "source": [f"# DataGenius AI Notebook — {dataset_name} (v{version_num})"]},
                {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["import pandas as pd\ndf = pd.read_parquet('data.parquet')\ndf.head()"]},
            ],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        out.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    elif kind == "zip":
        out = EXPORT_DIR / f"{stem}_package_v{version_num}_{uid}.zip"
        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"{stem}_v{version_num}.csv", df.to_csv(index=False))
            if report_a_html:
                zf.writestr("Report_A_Executive.html", report_a_html)
            if report_b_html:
                zf.writestr("Report_B_Technical.html", report_b_html)
            zf.writestr("queries.sql", "\n\n".join(sql_history or ["SELECT COUNT(*) FROM data;"]))
            zf.writestr("pipeline.py", "\n\n".join(python_history or ["import pandas as pd\nprint('DataGenius AI')"]))
    else:
        raise ValueError(f"Unsupported export kind '{kind}'")

    if not out.exists() or out.stat().st_size == 0:
        raise RuntimeError(f"Export verification failed for {out}")

    return {
        "kind": kind,
        "filename": out.name,
        "file_path": str(out),
        "file_size_bytes": int(out.stat().st_size),
        "sha256": file_sha256(out),
        "verified": True,
    }
