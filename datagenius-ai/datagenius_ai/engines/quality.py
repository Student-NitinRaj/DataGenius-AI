"""Comprehensive Data Quality Profiling & Impact Assessment Engine (Module D)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def profile_data_quality(df: pd.DataFrame) -> dict[str, Any]:
    """Scan dataset for quality, integrity, outlier, leakage, and schema issues."""
    issues: list[dict[str, Any]] = []
    n_rows = max(len(df), 1)
    penalty = 0.0

    # 1. Missing Values
    for col in df.columns:
        null_cnt = int(df[col].isna().sum())
        if null_cnt > 0:
            pct = round(null_cnt / n_rows * 100, 2)
            penalty += min(pct * 0.4, 15.0)
            is_num = pd.api.types.is_numeric_dtype(df[col])
            issues.append({
                "id": f"missing::{col}",
                "issue_type": "missing_values",
                "title": f"Missing values in '{col}'",
                "affected_columns": [col],
                "affected_records": null_cnt,
                "affected_pct": pct,
                "impact": "Biases averages, breaks ML training, and drops rows during joins.",
                "recommended_solutions": ["median_imputation", "knn_imputation", "missingness_indicator"] if is_num else ["mode_imputation", "missingness_indicator", "drop_missing_rows"],
                "pros_cons": "Median/Mode preserves sample size (low loss) vs. Row removal preserves pure observations (reduces sample size).",
                "expected_info_loss": f"{pct}% variance shrinkage under single-value imputation" if pct > 5 else "Minimal (< 5%)",
                "requires_approval": pct > 5.0,
            })

    # 2. Exact Duplicate Rows
    dup_cnt = int(df.duplicated().sum())
    if dup_cnt > 0:
        pct = round(dup_cnt / n_rows * 100, 2)
        penalty += min(pct * 0.6, 15.0)
        issues.append({
            "id": "duplicates::exact_rows",
            "issue_type": "duplicate_rows",
            "title": "Exact duplicate records detected",
            "affected_columns": list(df.columns),
            "affected_records": dup_cnt,
            "affected_pct": pct,
            "impact": "Inflates revenue/order totals and causes data leakage across train/test splits.",
            "recommended_solutions": ["deduplicate_exact"],
            "pros_cons": "Pros: Eliminates double-counting; Cons: Removes repeated identical events if logs lacked timestamps.",
            "expected_info_loss": "0% unique records lost (redundant copies only)",
            "requires_approval": pct > 5.0,
        })

    # 3. Duplicate Business Keys (ID / Order ID / Invoice columns)
    for col in df.columns:
        low = col.lower()
        if any(k in low for k in ("order_id", "invoice_no", "invoice_id", "customer_id", "user_id")) and df[col].nunique(dropna=True) < len(df):
            dup_keys = int(df[col].duplicated(keep="first").sum())
            if dup_keys > 0 and dup_keys < n_rows * 0.9:
                pct = round(dup_keys / n_rows * 100, 2)
                issues.append({
                    "id": f"dup_key::{col}",
                    "issue_type": "duplicate_business_keys",
                    "title": f"Repeated key values in '{col}'",
                    "affected_columns": [col],
                    "affected_records": dup_keys,
                    "affected_pct": pct,
                    "impact": "May indicate line-item granularity or broken uniqueness if treated as primary key.",
                    "recommended_solutions": ["verify_granularity", "deduplicate_by_key"],
                    "pros_cons": "Pros: Enforces 1-to-1 entity grain; Cons: Drops line items if multi-line invoices are valid.",
                    "expected_info_loss": f"Up to {pct}% rows if collapsed blindly",
                    "requires_approval": True,
                })

    # 4. Numeric Stored as Object / Incorrect Data Types
    for col in df.select_dtypes(include="object").columns:
        sample = df[col].dropna().astype(str).str.replace(r"[$,%\s,]", "", regex=True)
        numeric_ratio = pd.to_numeric(sample, errors="coerce").notna().mean() if len(sample) > 0 else 0.0
        if numeric_ratio >= 0.8:
            penalty += 5.0
            issues.append({
                "id": f"type::{col}",
                "issue_type": "incorrect_data_type",
                "title": f"Numeric values stored as text in '{col}'",
                "affected_columns": [col],
                "affected_records": len(sample),
                "affected_pct": round(float(numeric_ratio * 100), 2),
                "impact": "Prevents aggregations, correlations, and ML modeling.",
                "recommended_solutions": ["cast_numeric"],
                "pros_cons": "Pros: Unlocks math & ML; Cons: Unparseable strings coerce to NaN.",
                "expected_info_loss": f"{round((1 - numeric_ratio) * 100, 2)}% unparseable cells",
                "requires_approval": numeric_ratio < 0.95,
            })

    # 5. Outliers (IQR) & Distribution Skew
    for col in df.select_dtypes(include=np.number).columns:
        s = df[col].dropna()
        if len(s) < 10 or s.nunique() < 5:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
            if outliers > 0:
                pct = round(outliers / n_rows * 100, 2)
                issues.append({
                    "id": f"outliers::{col}",
                    "issue_type": "outliers",
                    "title": f"Statistical IQR outliers in '{col}'",
                    "affected_columns": [col],
                    "affected_records": outliers,
                    "affected_pct": pct,
                    "impact": "Distorts linear regression slopes, mean KPIs, and StandardScaler ranges.",
                    "recommended_solutions": ["iqr_cap_outliers", "robust_scaling"],
                    "pros_cons": "Capping preserves row count while bounding extremes; RobustScaler preserves true values.",
                    "expected_info_loss": f"Tail values above {q3 + 1.5 * iqr:.2f} winsorized if capped",
                    "requires_approval": pct > 5.0,
                })
        skew = float(s.skew())
        if abs(skew) > 2.0:
            issues.append({
                "id": f"skew::{col}",
                "issue_type": "distribution_anomaly",
                "title": f"Severe distribution skewness ({skew:.2f}) in '{col}'",
                "affected_columns": [col],
                "affected_records": int(len(s)),
                "affected_pct": 100.0,
                "impact": "Parametric tests and linear models may violate normality assumptions.",
                "recommended_solutions": ["robust_scaling", "non_parametric_tests"],
                "pros_cons": "Use Spearman/Mann-Whitney or tree-based models instead of altering raw currency units.",
                "expected_info_loss": "0% when using non-parametric / tree methods",
                "requires_approval": False,
            })

    # 6. Constant / Zero-Variance Columns
    for col in df.columns:
        if df[col].nunique(dropna=False) <= 1:
            issues.append({
                "id": f"constant::{col}",
                "issue_type": "zero_variance",
                "title": f"Constant column '{col}' carries zero predictive variance",
                "affected_columns": [col],
                "affected_records": len(df),
                "affected_pct": 100.0,
                "impact": "Adds noise and wastes storage/feature space.",
                "recommended_solutions": ["drop_column"],
                "pros_cons": "Dropping simplifies schema; keep only if needed as a fixed tenant metadata tag.",
                "expected_info_loss": "0% analytical variance",
                "requires_approval": True,
            })

    # 7. Date Inconsistencies
    for col in df.select_dtypes(include=["datetime64[ns]", "datetime64[ns, UTC]"]).columns:
        null_dates = int(df[col].isna().sum())
        if null_dates > 0:
            pct = round(null_dates / n_rows * 100, 2)
            issues.append({
                "id": f"dates::{col}",
                "issue_type": "date_inconsistency",
                "title": f"Unparseable or missing timestamps in '{col}'",
                "affected_columns": [col],
                "affected_records": null_dates,
                "affected_pct": pct,
                "impact": "Breaks monthly cohort, trendline, and forecasting alignment.",
                "recommended_solutions": ["drop_missing_rows", "flag_date_anomalies"],
                "pros_cons": "Dropping invalid dates ensures clean time-series windows.",
                "expected_info_loss": f"{pct}% rows excluded from time-series",
                "requires_approval": pct > 5.0,
            })

    quality_score = round(max(0.0, min(100.0, 100.0 - penalty)), 1)
    return {
        "row_count": int(len(df)),
        "col_count": int(len(df.columns)),
        "quality_score": quality_score,
        "issue_count": len(issues),
        "approval_required_count": sum(1 for i in issues if i["requires_approval"]),
        "issues": issues,
    }
