"""Versioned, reversible Data Cleaning & Feature Transformation Engine (Module D & I)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from ..core.config import settings
from ..core.database import MetadataStore, new_id, utc_now
from .ingestion import infer_schema, sha256_file


def preview_cleaning_impact(df: pd.DataFrame, actions: list[dict[str, Any]]) -> dict[str, Any]:
    """Estimate row loss and approval requirements before mutating any data."""
    n_rows = max(len(df), 1)
    estimated_drop = 0
    destructive = False
    summaries: list[str] = []

    for act in actions:
        op = act.get("operation")
        cols = act.get("columns") or []
        if op == "drop_missing_rows":
            subset = cols if cols else list(df.columns)
            cnt = int(df[subset].isna().any(axis=1).sum())
            estimated_drop += cnt
            summaries.append(f"Drop up to {cnt} rows with nulls in {subset}")
        elif op == "deduplicate_exact":
            cnt = int(df.duplicated().sum())
            estimated_drop += cnt
            summaries.append(f"Remove {cnt} exact duplicate rows")
        elif op == "drop_column":
            destructive = True
            summaries.append(f"Drop columns: {cols}")
        else:
            summaries.append(f"Apply '{op}' on {cols or 'selected columns'}")

    drop_pct = round(min(100.0, estimated_drop / n_rows * 100), 2)
    requires_approval = destructive or drop_pct > settings.approval_row_drop_threshold_pct
    return {
        "estimated_rows_removed": estimated_drop,
        "estimated_rows_removed_pct": drop_pct,
        "requires_approval": requires_approval,
        "summaries": summaries,
    }


def apply_cleaning_actions(df: pd.DataFrame, actions: list[dict[str, Any]]) -> tuple[pd.DataFrame, list[str]]:
    """Apply deterministic, parameterized cleaning operations on a DataFrame copy."""
    out = df.copy()
    applied_log: list[str] = []

    for act in actions:
        op = act.get("operation")
        cols = [c for c in (act.get("columns") or []) if c in out.columns]
        params = act.get("params") or {}

        if op == "deduplicate_exact":
            before = len(out)
            out = out.drop_duplicates().reset_index(drop=True)
            applied_log.append(f"Removed {before - len(out)} exact duplicate rows.")
        elif op == "deduplicate_by_key" and cols:
            before = len(out)
            out = out.drop_duplicates(subset=cols, keep="first").reset_index(drop=True)
            applied_log.append(f"Deduplicated on key(s) {cols}: removed {before - len(out)} rows.")
        elif op == "drop_missing_rows":
            before = len(out)
            out = out.dropna(subset=cols if cols else None).reset_index(drop=True)
            applied_log.append(f"Dropped {before - len(out)} rows with missing values.")
        elif op == "drop_column" and cols:
            out = out.drop(columns=cols)
            applied_log.append(f"Dropped column(s): {cols}.")
        elif op in ("mean_imputation", "median_imputation"):
            targets = cols or list(out.select_dtypes(include=np.number).columns)
            for col in targets:
                if pd.api.types.is_numeric_dtype(out[col]) and out[col].isna().any():
                    fill = out[col].mean() if op == "mean_imputation" else out[col].median()
                    out[col] = out[col].fillna(fill)
                    applied_log.append(f"Imputed '{col}' nulls with {op.split('_')[0]} ({fill:.3f}).")
        elif op == "mode_imputation":
            targets = cols or list(out.columns)
            for col in targets:
                if out[col].isna().any():
                    mode = out[col].mode(dropna=True)
                    fill = mode.iloc[0] if not mode.empty else "Unknown"
                    out[col] = out[col].fillna(fill)
                    applied_log.append(f"Imputed '{col}' nulls with mode ('{fill}').")
        elif op == "group_imputation" and cols:
            target = cols[0]
            group_col = params.get("group_by")
            if group_col in out.columns and pd.api.types.is_numeric_dtype(out[target]):
                out[target] = out[target].fillna(out.groupby(group_col)[target].transform("median")).fillna(out[target].median())
                applied_log.append(f"Group-median imputed '{target}' by '{group_col}'.")
        elif op == "knn_imputation":
            num_cols = [c for c in (cols or list(out.select_dtypes(include=np.number).columns)) if pd.api.types.is_numeric_dtype(out[c])]
            if num_cols and out[num_cols].isna().any().any():
                imputer = KNNImputer(n_neighbors=min(5, max(1, len(out) - 1)))
                out[num_cols] = imputer.fit_transform(out[num_cols])
                applied_log.append(f"Applied KNN imputation across {num_cols}.")
        elif op == "missingness_indicator":
            targets = cols or [c for c in out.columns if out[c].isna().any()]
            for col in targets:
                out[f"{col}_was_missing"] = out[col].isna().astype(int)
            applied_log.append(f"Added binary missingness indicators for {targets}.")
        elif op == "iqr_cap_outliers":
            targets = cols or list(out.select_dtypes(include=np.number).columns)
            for col in targets:
                if pd.api.types.is_numeric_dtype(out[col]):
                    q1, q3 = out[col].quantile(0.25), out[col].quantile(0.75)
                    iqr = q3 - q1
                    if iqr > 0:
                        out[col] = out[col].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)
                        applied_log.append(f"Winsorized IQR outliers in '{col}'.")
        elif op == "cast_numeric" and cols:
            for col in cols:
                cleaned = out[col].astype(str).str.replace(r"[$,%\s,]", "", regex=True)
                out[col] = pd.to_numeric(cleaned, errors="coerce")
                applied_log.append(f"Converted '{col}' to numeric.")
        elif op in ("standard_scaling", "minmax_scaling", "robust_scaling"):
            targets = [c for c in (cols or list(out.select_dtypes(include=np.number).columns)) if pd.api.types.is_numeric_dtype(out[c]) and not out[c].isna().any()]
            if targets:
                scaler = {"standard_scaling": StandardScaler(), "minmax_scaling": MinMaxScaler(), "robust_scaling": RobustScaler()}[op]
                out[[f"{c}_scaled" for c in targets]] = scaler.fit_transform(out[targets])
                applied_log.append(f"Created {op} columns for {targets}.")

    return out, applied_log


def commit_cleaned_version(
    store: MetadataStore,
    dataset_id: str,
    actions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Execute cleaning, persist a new immutable Parquet version, and update quality score."""
    from .quality import profile_data_quality

    current = store.fetch_one(
        """SELECT dv.*, d.project_id FROM dataset_versions dv
           JOIN datasets d ON d.current_version_id = dv.id
           WHERE d.id = ?""",
        (dataset_id,),
    )
    if not current:
        raise ValueError(f"Dataset '{dataset_id}' not found.")

    df = pd.read_parquet(current["parquet_path"])
    cleaned_df, applied_log = apply_cleaning_actions(df, actions)
    new_ver_num = int(current["version_num"]) + 1
    new_ver_id = new_id()
    parquet_path = Path(current["parquet_path"]).parent / f"v{new_ver_num}.parquet"
    cleaned_df.to_parquet(parquet_path, index=False)

    profile = profile_data_quality(cleaned_df)
    schema = infer_schema(cleaned_df)
    digest = sha256_file(parquet_path)
    now = utc_now()

    with store.connect() as conn:
        conn.execute(
            """INSERT INTO dataset_versions
               (id, dataset_id, parent_version_id, version_num, parquet_path, raw_path, row_count, col_count, schema_json, quality_score, transform_spec_json, sha256, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                new_ver_id,
                dataset_id,
                current["id"],
                new_ver_num,
                str(parquet_path),
                current["raw_path"],
                int(len(cleaned_df)),
                int(len(cleaned_df.columns)),
                json.dumps(schema),
                profile["quality_score"],
                json.dumps({"actions": actions, "applied_log": applied_log}),
                digest,
                now,
            ),
        )
        conn.execute("UPDATE datasets SET current_version_id = ? WHERE id = ?", (new_ver_id, dataset_id))

    store.log_audit("commit_cleaning_version", "dataset_version", new_ver_id, details={"applied_log": applied_log})
    return {
        "dataset_id": dataset_id,
        "version_id": new_ver_id,
        "version_num": new_ver_num,
        "row_count": int(len(cleaned_df)),
        "col_count": int(len(cleaned_df.columns)),
        "quality_score": profile["quality_score"],
        "applied_log": applied_log,
        "sha256": digest,
    }


def rollback_dataset_version(store: MetadataStore, dataset_id: str, target_version_id: str) -> dict[str, Any]:
    """Restore a previous immutable dataset version cleanly."""
    ver = store.fetch_one(
        "SELECT * FROM dataset_versions WHERE id = ? AND dataset_id = ?",
        (target_version_id, dataset_id),
    )
    if not ver:
        raise ValueError("Target dataset version not found.")
    store.execute("UPDATE datasets SET current_version_id = ? WHERE id = ?", (target_version_id, dataset_id))
    store.log_audit("rollback_dataset_version", "dataset_version", target_version_id)
    return {
        "dataset_id": dataset_id,
        "restored_version_id": target_version_id,
        "version_num": ver["version_num"],
        "row_count": ver["row_count"],
        "sha256": ver["sha256"],
    }
