"""Verified Download & Export Studio (Module N)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import nbformat as nbf
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from ..core.config import settings
from ..core.database import MetadataStore, new_id, utc_now
from ..core.security import sanitize_cell_for_export
from .bi import export_powerbi_pbids
from .ingestion import sha256_file


def _sanitize_df_for_export(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.select_dtypes(include="object").columns:
        out[col] = out[col].map(sanitize_cell_for_export)
    return out


def _register_artifact(store: MetadataStore, project_id: str, run_id: str | None, kind: str, path: Path) -> dict[str, Any]:
    """Verify artifact exists & is non-empty before registering in download history."""
    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError(f"Export verification failed: '{path.name}' was not generated or is empty.")
    digest = sha256_file(path)
    size = int(path.stat().st_size)
    art_id = new_id()
    now = utc_now()
    store.execute(
        """INSERT INTO artifacts (id, project_id, run_id, kind, filename, file_path, file_size_bytes, sha256, verified, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)""",
        (art_id, project_id, run_id, kind, path.name, str(path), size, digest, now),
    )
    return {
        "artifact_id": art_id,
        "kind": kind,
        "filename": path.name,
        "file_size_bytes": size,
        "sha256": digest,
        "verified": True,
        "download_url": f"/api/v1/exports/{art_id}/download",
    }


def generate_all_exports(
    store: MetadataStore,
    project_id: str,
    dataset_name: str,
    parquet_path: str | Path,
    raw_path: str | Path | None,
    schema: list[dict[str, Any]],
    eda: dict[str, Any],
    advisory: dict[str, Any],
    reports: dict[str, Any],
    run_id: str | None = None,
    ml_result: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build and verify full export suite + complete project ZIP archive."""
    export_dir = settings.storage_dir / project_id / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(parquet_path)
    safe_df = _sanitize_df_for_export(df)
    artifacts: list[dict[str, Any]] = []
    generated_files: list[Path] = []

    # 1. Cleaned CSV
    csv_path = export_dir / f"{dataset_name}_cleaned.csv"
    safe_df.to_csv(csv_path, index=False)
    generated_files.append(csv_path)
    artifacts.append(_register_artifact(store, project_id, run_id, "csv", csv_path))

    # 2. Parquet
    pq_out = export_dir / f"{dataset_name}_cleaned.parquet"
    df.to_parquet(pq_out, index=False)
    generated_files.append(pq_out)
    artifacts.append(_register_artifact(store, project_id, run_id, "parquet", pq_out))

    # 3. Excel Workbook (Data + KPI Summary + Data Dictionary)
    xlsx_path = export_dir / f"{dataset_name}_workbook.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        safe_df.head(50000).to_excel(writer, sheet_name="Cleaned_Data", index=False)
        pd.DataFrame([eda["kpis"]]).to_excel(writer, sheet_name="Executive_KPIs", index=False)
        pd.DataFrame(schema).to_excel(writer, sheet_name="Data_Dictionary", index=False)
    generated_files.append(xlsx_path)
    artifacts.append(_register_artifact(store, project_id, run_id, "xlsx", xlsx_path))

    # 4. Report A & Report B HTML
    ra_path = export_dir / "report_a_executive.html"
    ra_path.write_text(reports["report_a_html"], encoding="utf-8")
    generated_files.append(ra_path)
    artifacts.append(_register_artifact(store, project_id, run_id, "report_a_html", ra_path))

    rb_path = export_dir / "report_b_technical.html"
    rb_path.write_text(reports["report_b_html"], encoding="utf-8")
    generated_files.append(rb_path)
    artifacts.append(_register_artifact(store, project_id, run_id, "report_b_html", rb_path))

    # 5. Executive PDF Summary (ReportLab)
    pdf_path = export_dir / "executive_summary.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    c.setFont("Helvetica-Bold", 15)
    c.drawString(48, 745, f"DataGenius AI Executive Brief: {dataset_name}")
    c.setFont("Helvetica", 10)
    lines = [
        f"Generated: {reports['generated_at']}",
        f"Records: {eda['kpis']['row_count']:,} | Columns: {eda['kpis']['col_count']}",
        f"Total Primary Metric: {eda['kpis']['total_primary_metric']:,.2f} | Profit: {eda['kpis']['total_profit']:,.2f}",
        f"Main Diagnosis: {advisory['main_diagnosis'][:95]}",
        "",
        "Top Findings:",
        *[f"- {f['title']}: {f['evidence'][:85]}" for f in eda.get("findings", [])[:5]],
        "",
        "Prioritized Recommendations:",
        *[f"- #{a['priority']} [{a['horizon']}] {a['action'][:80]}" for a in advisory.get("prioritized_actions", [])[:5]],
    ]
    y = 715
    for line in lines:
        c.drawString(48, y, line)
        y -= 18
    c.save()
    generated_files.append(pdf_path)
    artifacts.append(_register_artifact(store, project_id, run_id, "pdf", pdf_path))

    # 6. PowerPoint Executive Deck (.pptx)
    pptx_path = export_dir / "executive_presentation.pptx"
    prs = Presentation()
    slide1 = prs.slides.add_slide(prs.slide_layouts[0])
    slide1.shapes.title.text = f"DataGenius AI: {dataset_name}"
    slide1.placeholders[1].text = f"Executive Diagnosis & Growth Plan | {reports['generated_at']}"

    slide2 = prs.slides.add_slide(prs.slide_layouts[1])
    slide2.shapes.title.text = "Key Metrics & Validated Findings"
    tf2 = slide2.placeholders[1].text_frame
    tf2.text = f"Records: {eda['kpis']['row_count']:,} | Primary Total: {eda['kpis']['total_primary_metric']:,.2f} | Profit: {eda['kpis']['total_profit']:,.2f}"
    for f in eda.get("findings", [])[:4]:
        p = tf2.add_paragraph()
        p.text = f"{f['title']}: {f['evidence']}"
        p.level = 1

    slide3 = prs.slides.add_slide(prs.slide_layouts[1])
    slide3.shapes.title.text = "30 / 60 / 90-Day Action Plan"
    tf3 = slide3.placeholders[1].text_frame
    tf3.text = advisory["main_diagnosis"]
    for a in advisory.get("prioritized_actions", [])[:4]:
        p = tf3.add_paragraph()
        p.text = f"[{a['horizon']}] {a['action']} (Impact: {a['expected_impact']})"
        p.level = 1
    prs.save(str(pptx_path))
    generated_files.append(pptx_path)
    artifacts.append(_register_artifact(store, project_id, run_id, "pptx", pptx_path))

    # 7. Reproducible Python Script, SQL Queries & Jupyter Notebook
    py_code = f'''"""Reproducible DataGenius AI Analysis Script."""
import pandas as pd

df = pd.read_parquet("{pq_out.name}")
print("Shape:", df.shape)
print(df.describe(include="all").T.head(15))
'''
    py_path = export_dir / "reproducible_analysis.py"
    py_path.write_text(py_code, encoding="utf-8")
    generated_files.append(py_path)
    artifacts.append(_register_artifact(store, project_id, run_id, "py", py_path))

    sql_path = export_dir / "analytical_queries.sql"
    sql_path.write_text(
        f"-- DataGenius AI DuckDB Queries\nSELECT COUNT(*) AS total_rows FROM read_parquet('{pq_out.name}');\nDESCRIBE SELECT * FROM read_parquet('{pq_out.name}');\n",
        encoding="utf-8",
    )
    generated_files.append(sql_path)
    artifacts.append(_register_artifact(store, project_id, run_id, "sql", sql_path))

    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        nbf.v4.new_markdown_cell(f"# DataGenius AI Reproducible Notebook: {dataset_name}"),
        nbf.v4.new_code_cell(py_code),
    ]
    nb_path = export_dir / "analysis_notebook.ipynb"
    nbf.write(nb, str(nb_path))
    generated_files.append(nb_path)
    artifacts.append(_register_artifact(store, project_id, run_id, "ipynb", nb_path))

    # 8. Data Dictionary, Power BI PBIDS & Audit Log JSON
    dict_path = export_dir / "data_dictionary.json"
    dict_path.write_text(json.dumps({"schema": schema, "kpis": eda["kpis"], "ml_result": ml_result}, indent=2, default=str), encoding="utf-8")
    generated_files.append(dict_path)
    artifacts.append(_register_artifact(store, project_id, run_id, "data_dictionary", dict_path))

    pbids_path = export_dir / f"{dataset_name}.pbids"
    pbids_path.write_text(export_powerbi_pbids(dataset_name, str(pq_out.resolve())), encoding="utf-8")
    generated_files.append(pbids_path)
    artifacts.append(_register_artifact(store, project_id, run_id, "pbids", pbids_path))

    if raw_path and Path(raw_path).exists():
        generated_files.append(Path(raw_path))

    # 9. Complete Project Package ZIP
    zip_path = export_dir / f"{dataset_name}_complete_package.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in generated_files:
            if fp.exists():
                zf.write(fp, arcname=fp.name)
    artifacts.append(_register_artifact(store, project_id, run_id, "zip", zip_path))
    return artifacts
