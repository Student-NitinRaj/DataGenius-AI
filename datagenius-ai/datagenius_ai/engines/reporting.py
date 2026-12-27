"""Two-Level Coordinated Reporting System & Consistency QA Checker (Module L1)."""

from __future__ import annotations

import html
from datetime import datetime, timezone
from typing import Any


def build_coordinated_reports(
    project_name: str,
    dataset_name: str,
    dataset_version_num: int,
    quality: dict[str, Any],
    eda: dict[str, Any],
    advisory: dict[str, Any],
    ml_result: dict[str, Any] | None = None,
    citations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate Report A (Plain Executive) and Report B (Technical Audit) from one validated bundle."""
    report_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    kpis = eda["kpis"]
    findings = eda.get("findings", [])
    actions = advisory.get("prioritized_actions", [])
    roadmap = advisory.get("roadmap_30_60_90", {})

    # Shared canonical numbers verified across both reports
    canonical_metrics = {
        "row_count": kpis["row_count"],
        "col_count": kpis["col_count"],
        "total_primary_metric": kpis["total_primary_metric"],
        "total_profit": kpis["total_profit"],
        "profit_margin_pct": kpis["profit_margin_pct"],
        "quality_score": quality["quality_score"],
    }

    # --- REPORT A: Easy-to-Understand Business Report ---
    findings_html = "".join(
        f"<li><strong>{html.escape(f['title'])}:</strong> {html.escape(f['evidence'])} "
        f"<span class='badge'>{html.escape(f['status'])}</span></li>"
        for f in findings
    ) or "<li>Baseline descriptive summary compiled across uploaded records.</li>"

    actions_rows = "".join(
        f"<tr><td>#{a['priority']}</td><td>{html.escape(a['action'])}</td><td>{html.escape(a['expected_impact'])}</td>"
        f"<td>{html.escape(a['effort'])}</td><td>{html.escape(a['horizon'])}</td></tr>"
        for a in actions
    )

    report_a_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><title>Report A - Executive Business Brief | {html.escape(project_name)}</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1.5rem; color: #0f172a; line-height: 1.65; background: #f8fafc; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 1.5rem; margin-bottom: 1.25rem; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }}
  h1, h2 {{ color: #0f172a; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; }}
  .kpi {{ background: #f1f5f9; padding: 1rem; border-radius: 10px; }}
  .kpi .lbl {{ font-size: 0.78rem; text-transform: uppercase; color: #475569; font-weight: 700; }}
  .kpi .val {{ font-size: 1.45rem; font-weight: 800; color: #0284c7; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: #dcfce7; color: #166534; font-size: 0.75rem; font-weight: 600; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 0.75rem; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 0.65rem; text-align: left; font-size: 0.92rem; }}
  th {{ background: #e2e8f0; }}
</style>
</head>
<body>
  <div class="card">
    <h1>Executive Business Report: {html.escape(advisory.get('problem_statement') or project_name)}</h1>
    <p><strong>Report Date:</strong> {report_date} &bull; <strong>Dataset:</strong> {html.escape(dataset_name)} (v{dataset_version_num}) &bull; <strong>Scope:</strong> Plain-Language Stakeholder Brief</p>
    <p><strong>Executive Summary:</strong> {html.escape(advisory['main_diagnosis'])}</p>
    <div class="grid">
      <div class="kpi"><div class="lbl">Records Analyzed</div><div class="val">{canonical_metrics['row_count']:,}</div></div>
      <div class="kpi"><div class="lbl">Total {html.escape(str(kpis.get('primary_metric_col') or 'Revenue'))}</div><div class="val">{canonical_metrics['total_primary_metric']:,.2f}</div></div>
      <div class="kpi"><div class="lbl">Net Profit</div><div class="val">{canonical_metrics['total_profit']:,.2f}</div></div>
      <div class="kpi"><div class="lbl">Profit Margin / Data Trust</div><div class="val">{canonical_metrics['profit_margin_pct']:.1f}% / {canonical_metrics['quality_score']}/100</div></div>
    </div>
  </div>

  <div class="card">
    <h2>What Is Happening in the Business</h2>
    <ul>{findings_html}</ul>
  </div>

  <div class="card">
    <h2>Recommended Actions (Ranked by Priority)</h2>
    <table><thead><tr><th>Rank</th><th>Action</th><th>Expected Benefit</th><th>Effort</th><th>Timeline</th></tr></thead><tbody>{actions_rows}</tbody></table>
  </div>

  <div class="card">
    <h2>30 / 60 / 90-Day Execution Plan &amp; Missing Information</h2>
    <p><strong>0–30 Days:</strong> {html.escape('; '.join(roadmap.get('days_0_30', [])) or 'Clean critical quality gaps')}</p>
    <p><strong>31–60 Days:</strong> {html.escape('; '.join(roadmap.get('days_31_60', [])) or 'Run segment pricing & channel pilots')}</p>
    <p><strong>61–90 Days:</strong> {html.escape('; '.join(roadmap.get('days_61_90', [])) or 'Scale validated pilots with cohort tracking')}</p>
    <p><strong>Information Still Needed:</strong> {html.escape('; '.join(advisory.get('missing_information', [])))}</p>
  </div>

  <div class="card">
    <h2>Quick Glossary</h2>
    <p><strong>Profit Margin:</strong> Percentage of revenue remaining after costs. &bull; <strong>Confirmed in Data vs. Working Hypothesis:</strong> Facts directly measured in your file versus possibilities requiring additional tracking or research.</p>
  </div>
</body></html>"""

    # --- REPORT B: Advanced Professional & Technical Report ---
    corr_rows = "".join(
        f"<tr><td>{html.escape(c['col_a'])}</td><td>{html.escape(c['col_b'])}</td><td>{c['pearson_r']}</td><td>{c['spearman_rho']}</td><td>{c['strength']}</td></tr>"
        for c in eda.get("correlations", [])
    )
    test_rows = "".join(
        f"<tr><td>{html.escape(t['test_name'])}</td><td>{t['statistic']}</td><td>{t['p_value']}</td><td>{t['significant_at_0_05']}</td><td>{html.escape(t['interpretation'])}</td></tr>"
        for t in eda.get("hypothesis_tests", [])
    )
    ml_section = "<p>No ML model trained yet for this version.</p>"
    if ml_result and ml_result.get("model_comparison"):
        ml_rows = "".join(
            f"<tr><td>{html.escape(m['model'])}</td><td>{html.escape(str(m))}</td></tr>"
            for m in ml_result["model_comparison"]
        )
        ml_section = (
            f"<p><strong>Task:</strong> {html.escape(str(ml_result['task_type']))} | <strong>Target:</strong> {html.escape(str(ml_result.get('target_col')))} "
            f"| <strong>Best Model:</strong> {html.escape(str(ml_result.get('best_model')))} "
            f"| <strong>Leakage Columns Excluded:</strong> {html.escape(', '.join(ml_result.get('excluded_leakage_columns', [])) or 'None')}</p>"
            f"<table><thead><tr><th>Model</th><th>Cross-Validation &amp; Test Metrics</th></tr></thead><tbody>{ml_rows}</tbody></table>"
        )

    cite_rows = "".join(
        f"<tr><td>{html.escape(c['source_title'])}</td><td>{html.escape(c['publisher'])}</td><td>{html.escape(c['published_date'])}</td><td>{html.escape(c['data_period'])}</td><td>{html.escape(c['url'])}</td></tr>"
        for c in (citations or [])
    ) or "<tr><td colspan='5'>No external web sources cited (100% derived from uploaded dataset).</td></tr>"

    report_b_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><title>Report B - Technical &amp; Analytical Audit | {html.escape(project_name)}</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; max-width: 1080px; margin: 2rem auto; padding: 0 1.5rem; color: #e2e8f0; background: #0b0f19; line-height: 1.6; }}
  .card {{ background: #111827; border: 1px solid #1e293b; border-radius: 12px; padding: 1.5rem; margin-bottom: 1.25rem; }}
  h1, h2 {{ color: #38bdf8; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 0.75rem; }}
  th, td {{ border: 1px solid #334155; padding: 0.6rem; text-align: left; font-size: 0.88rem; }}
  th {{ background: #1e293b; color: #f8fafc; }}
  code {{ background: #1e293b; padding: 2px 6px; border-radius: 4px; color: #34d399; }}
</style>
</head>
<body>
  <div class="card">
    <h1>Technical &amp; Analytical Report (Report B): {html.escape(project_name)}</h1>
    <p><strong>Generated:</strong> {report_date} &bull; <strong>Dataset:</strong> {html.escape(dataset_name)} v{dataset_version_num} &bull; <strong>Rows:</strong> {canonical_metrics['row_count']:,} &bull; <strong>Cols:</strong> {canonical_metrics['col_count']}</p>
    <p><strong>Data Quality Score:</strong> {canonical_metrics['quality_score']}/100 ({quality['issue_count']} issues flagged; {quality['approval_required_count']} approval-gated)</p>
    <p><strong>Canonical Totals:</strong> Primary={canonical_metrics['total_primary_metric']:,.2f} | Profit={canonical_metrics['total_profit']:,.2f} | Margin={canonical_metrics['profit_margin_pct']:.1f}%</p>
  </div>

  <div class="card">
    <h2>Statistical Inference &amp; Hypothesis Tests</h2>
    <table><thead><tr><th>Test</th><th>Statistic</th><th>p-value</th><th>p &lt; 0.05</th><th>Interpretation</th></tr></thead><tbody>{test_rows or "<tr><td colspan='5'>Insufficient categorical/numeric pairs for non-parametric group test.</td></tr>"}</tbody></table>
  </div>

  <div class="card">
    <h2>Correlation Audit (Pearson &amp; Spearman)</h2>
    <table><thead><tr><th>Feature A</th><th>Feature B</th><th>Pearson r</th><th>Spearman rho</th><th>Strength</th></tr></thead><tbody>{corr_rows or "<tr><td colspan='5'>Need >=2 numeric columns.</td></tr>"}</tbody></table>
  </div>

  <div class="card">
    <h2>Machine Learning Evaluation &amp; Leakage Guard</h2>
    {ml_section}
  </div>

  <div class="card">
    <h2>External Citations &amp; Honesty Disclosure</h2>
    <p>{html.escape(advisory['competitor_benchmark']['honesty_disclosure'])}</p>
    <table><thead><tr><th>Source</th><th>Publisher</th><th>Published</th><th>Data Period</th><th>URL</th></tr></thead><tbody>{cite_rows}</tbody></table>
  </div>
</body></html>"""

    # Automated QA cross-check verifying identical underlying numbers in Report A and Report B
    qa_checks = {
        "row_count_match": f"{canonical_metrics['row_count']:,}" in report_a_html and f"{canonical_metrics['row_count']:,}" in report_b_html,
        "primary_metric_match": f"{canonical_metrics['total_primary_metric']:,.2f}" in report_a_html and f"{canonical_metrics['total_primary_metric']:,.2f}" in report_b_html,
        "profit_match": f"{canonical_metrics['total_profit']:,.2f}" in report_a_html and f"{canonical_metrics['total_profit']:,.2f}" in report_b_html,
        "quality_score_match": f"{canonical_metrics['quality_score']}/100" in report_a_html and f"{canonical_metrics['quality_score']}/100" in report_b_html,
    }

    return {
        "generated_at": report_date,
        "canonical_metrics": canonical_metrics,
        "qa_consistency_passed": all(qa_checks.values()),
        "qa_checks": qa_checks,
        "report_a_html": report_a_html,
        "report_b_html": report_b_html,
    }
