"""Comprehensive data quality scanner with impact, trade-offs, and approval flags."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..config import DESTRUCTIVE_ROW_DROP_PCT


def analyze_data_quality(df: pd.DataFrame) -> dict[str, Any]:
    total_rows = max(len(df), 1)
    total_cells = max(total_rows * max(len(df.columns), 1), 1)
    issues: list[dict[str, Any]] = []
    penalty = 0.0

    # 1. Missing values
    null_counts = df.isna().sum()
    cols_with_nulls = [col for col, cnt in null_counts.items() if cnt > 0]
    if cols_with_nulls:
        rows_with_any_null = int(df.isna().any(axis=1).sum())
        pct = round(rows_with_any_null / total_rows * 100, 2)
        cell_pct = round(float(null_counts.sum()) / total_cells * 100, 2)
        penalty += min(30.0, cell_pct * 1.5)
        issues.append(
            {
                "id": "missing_values",
                "problem": "Missing Values Detected",
                "severity": "high" if pct >= 10 else "medium",
                "columns": [str(c) for c in cols_with_nulls],
                "affected_records": rows_with_any_null,
                "affected_pct": pct,
                "impact": f"{cell_pct}% of dataset cells are null; can skew averages and break ML training.",
                "recommended_solutions": [
                    {
                        "action_type": "impute_median_mode",
                        "label": "Median (numeric) + Mode (categorical) Imputation",
                        "pros": "Preserves all records with zero row loss.",
                        "cons": "Slightly reduces variance in heavily missing columns.",
                        "expected_info_loss": "Low (preserves 100% of rows)",
                        "requires_approval": False,
                    },
                    {
                        "action_type": "impute_knn",
                        "label": "KNN Imputation (Numeric Columns)",
                        "pros": "Uses multivariate similarity for more accurate numeric estimates.",
                        "cons": "Slower on wide tables; assumes feature scaling.",
                        "expected_info_loss": "Very Low",
                        "requires_approval": False,
                    },
                    {
                        "action_type": "drop_missing_rows",
                        "label": "Drop Rows Containing Missing Values",
                        "pros": "Leaves only complete original records.",
                        "cons": f"Permanently removes {pct}% ({rows_with_any_null}) rows.",
                        "expected_info_loss": f"{pct}% rows lost",
                        "requires_approval": pct >= DESTRUCTIVE_ROW_DROP_PCT,
                    },
                ],
                "requires_approval": pct >= DESTRUCTIVE_ROW_DROP_PCT,
            }
        )

    # 2. Exact Duplicate Rows
    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        pct = round(dup_count / total_rows * 100, 2)
        penalty += min(20.0, pct * 1.2)
        issues.append(
            {
                "id": "duplicate_rows",
                "problem": "Exact Duplicate Records",
                "severity": "high" if pct >= 5 else "medium",
                "columns": ["* (All columns)"],
                "affected_records": dup_count,
                "affected_pct": pct,
                "impact": "Inflates KPI sums, order counts, and distorts statistical tests.",
                "recommended_solutions": [
                    {
                        "action_type": "drop_duplicates",
                        "label": "Deduplicate Keeping First Occurrence",
                        "pros": "Eliminates double-counting cleanly.",
                        "cons": f"Removes {dup_count} duplicate rows ({pct}%).",
                        "expected_info_loss": f"None if true duplicates ({pct}% rows removed)",
                        "requires_approval": pct >= DESTRUCTIVE_ROW_DROP_PCT,
                    }
                ],
                "requires_approval": pct >= DESTRUCTIVE_ROW_DROP_PCT,
            }
        )

    # 3. Duplicate Business Keys
    key_candidates = [c for c in df.columns if any(k in str(c).lower() for k in ("order_id", "invoice_no", "transaction_id", "user_id", "customer_id"))]
    for kcol in key_candidates[:2]:
        non_null = df[kcol].dropna()
        if not non_null.empty:
            key_dups = int(non_null.duplicated().sum())
            if 0 < key_dups < len(non_null) * 0.5:
                pct = round(key_dups / total_rows * 100, 2)
                issues.append(
                    {
                        "id": f"business_key_{kcol}",
                        "problem": f"Repeated Business Key Values in '{kcol}'",
                        "severity": "low",
                        "columns": [str(kcol)],
                        "affected_records": key_dups,
                        "affected_pct": pct,
                        "impact": "May indicate multi-line items per order or duplicate entity keys.",
                        "recommended_solutions": [
                            {
                                "action_type": "inspect_only",
                                "label": "Keep for Grouping / Line-Item Aggregation",
                                "pros": "Avoids accidentally deleting valid multi-item transactions.",
                                "cons": "Must aggregate by key before entity-level joins.",
                                "expected_info_loss": "0%",
                                "requires_approval": False,
                            }
                        ],
                        "requires_approval": False,
                    }
                )

    # 4. Incorrect Data Types (numeric strings stored as object)
    type_mismatch_cols: list[str] = []
    for col in df.select_dtypes(include=["object", "string"]).columns:
        sample = df[col].dropna().astype(str).head(100)
        if sample.empty:
            continue
        cleaned = sample.str.replace(r"[,$% ]", "", regex=True)
        numeric_hits = pd.to_numeric(cleaned, errors="coerce").notna().sum()
        if numeric_hits >= len(sample) * 0.8:
            type_mismatch_cols.append(str(col))
    if type_mismatch_cols:
        penalty += min(15.0, len(type_mismatch_cols) * 5.0)
        issues.append(
            {
                "id": "type_mismatches",
                "problem": "Numeric Values Stored as Text",
                "severity": "medium",
                "columns": type_mismatch_cols,
                "affected_records": total_rows,
                "affected_pct": 100.0,
                "impact": "Prevents mathematical aggregation, correlation, and forecasting.",
                "recommended_solutions": [
                    {
                        "action_type": "cast_numeric",
                        "label": "Strip Currency/Commas & Cast to Numeric",
                        "pros": "Unlocks full KPI, statistical, and ML tooling.",
                        "cons": "Non-numeric tokens in those columns coerce to NaN.",
                        "expected_info_loss": "Minimal (unparseable text tokens become null)",
                        "requires_approval": False,
                    }
                ],
                "requires_approval": False,
            }
        )

    # 5. Numeric Outliers (IQR method)
    outlier_cols: list[str] = []
    outlier_rows_mask = pd.Series(False, index=df.index)
    for col in df.select_dtypes(include=[np.number]).columns:
        s = df[col].dropna()
        if len(s) < 12 or s.nunique() <= 5:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr <= 0:
            continue
        mask = (df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)
        if mask.sum() > 0:
            outlier_cols.append(str(col))
            outlier_rows_mask = outlier_rows_mask | mask.fillna(False)

    if outlier_cols:
        out_cnt = int(outlier_rows_mask.sum())
        pct = round(out_cnt / total_rows * 100, 2)
        penalty += min(12.0, pct * 0.4)
        issues.append(
            {
                "id": "outliers_iqr",
                "problem": "Statistical Outliers (1.5x IQR)",
                "severity": "medium" if pct >= 5 else "low",
                "columns": outlier_cols,
                "affected_records": out_cnt,
                "affected_pct": pct,
                "impact": "Extreme values can distort mean KPIs and linear regression slopes.",
                "recommended_solutions": [
                    {
                        "action_type": "clip_outliers_iqr",
                        "label": "Winsorize / Clip Values to IQR Bounds",
                        "pros": "Retains 100% of records while stabilizing models.",
                        "cons": "Caps extreme legitimate high-value orders.",
                        "expected_info_loss": "Low (tail values clamped)",
                        "requires_approval": False,
                    }
                ],
                "requires_approval": False,
            }
        )

    # 6. Constant Columns / Leakage Risk
    constant_cols = [str(c) for c in df.columns if df[c].nunique(dropna=False) <= 1]
    if constant_cols:
        penalty += 5.0
        issues.append(
            {
                "id": "constant_columns",
                "problem": "Zero-Variance / Constant Columns",
                "severity": "low",
                "columns": constant_cols,
                "affected_records": total_rows,
                "affected_pct": 100.0,
                "impact": "Adds zero analytical signal and creates noise in ML feature matrices.",
                "recommended_solutions": [
                    {
                        "action_type": "drop_constant_columns",
                        "label": "Remove Constant Columns",
                        "pros": "Simplifies schema without losing analytical variance.",
                        "cons": "Removes metadata columns if intentionally uniform.",
                        "expected_info_loss": "Zero analytical signal lost",
                        "requires_approval": True,
                    }
                ],
                "requires_approval": True,
            }
        )

    quality_score = round(max(5.0, 100.0 - penalty), 1)
    return {
        "quality_score": quality_score,
        "row_count": int(len(df)),
        "col_count": int(len(df.columns)),
        "issue_count": len(issues),
        "issues": issues,
    }
