"""Versioned, reversible data cleaning & feature transformation engine."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

from ..config import PARQUET_DIR
from .ingestion import file_sha256, profile_schema
from .quality import analyze_data_quality


SUPPORTED_ACTIONS = {
    "impute_median_mode",
    "impute_knn",
    "drop_missing_rows",
    "drop_duplicates",
    "cast_numeric",
    "clip_outliers_iqr",
    "drop_constant_columns",
    "standardize_numeric",
}


def apply_cleaning_action(
    parquet_path: str,
    action_type: str,
    columns: list[str] | None = None,
) -> dict[str, Any]:
    if action_type not in SUPPORTED_ACTIONS:
        raise ValueError(f"Unsupported cleaning action '{action_type}'")

    df = pd.read_parquet(parquet_path)
    before_rows = len(df)
    target_cols = [c for c in (columns or []) if c in df.columns]

    if action_type == "impute_median_mode":
        cols = target_cols or list(df.columns)
        for col in cols:
            if not df[col].isna().any():
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                mode = df[col].mode(dropna=True)
                df[col] = df[col].fillna(mode.iloc[0] if not mode.empty else "Unknown")
        summary = "Imputed missing values with column median/mode"

    elif action_type == "impute_knn":
        num_cols = [c for c in (target_cols or list(df.select_dtypes(include=[np.number]).columns)) if pd.api.types.is_numeric_dtype(df[c])]
        if num_cols:
            imputer = KNNImputer(n_neighbors=min(5, max(1, len(df) - 1)))
            df[num_cols] = imputer.fit_transform(df[num_cols])
        for col in df.columns:
            if df[col].isna().any() and not pd.api.types.is_numeric_dtype(df[col]):
                mode = df[col].mode(dropna=True)
                df[col] = df[col].fillna(mode.iloc[0] if not mode.empty else "Unknown")
        summary = f"Applied KNN imputation across {len(num_cols)} numeric column(s)"

    elif action_type == "drop_missing_rows":
        df = df.dropna(subset=target_cols if target_cols else None).reset_index(drop=True)
        summary = f"Dropped {before_rows - len(df)} rows with missing values"

    elif action_type == "drop_duplicates":
        df = df.drop_duplicates().reset_index(drop=True)
        summary = f"Removed {before_rows - len(df)} exact duplicate rows"

    elif action_type == "cast_numeric":
        cols = target_cols or list(df.select_dtypes(include=["object", "string"]).columns)
        casted: list[str] = []
        for col in cols:
            cleaned = df[col].astype(str).str.replace(r"[,$% ]", "", regex=True)
            converted = pd.to_numeric(cleaned, errors="coerce")
            if converted.notna().sum() > 0:
                df[col] = converted
                casted.append(col)
        summary = f"Cast text-formatted numeric columns: {', '.join(casted) or 'none'}"

    elif action_type == "clip_outliers_iqr":
        num_cols = [c for c in (target_cols or list(df.select_dtypes(include=[np.number]).columns)) if pd.api.types.is_numeric_dtype(df[c])]
        clipped = 0
        for col in num_cols:
            s = df[col].dropna()
            if len(s) < 12:
                continue
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                df[col] = df[col].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)
                clipped += 1
        summary = f"Winsorized IQR outliers across {clipped} numeric column(s)"

    elif action_type == "drop_constant_columns":
        const_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
        df = df.drop(columns=const_cols)
        summary = f"Dropped constant columns: {', '.join(const_cols) or 'none'}"

    elif action_type == "standardize_numeric":
        num_cols = [c for c in (target_cols or list(df.select_dtypes(include=[np.number]).columns)) if pd.api.types.is_numeric_dtype(df[c])]
        for col in num_cols:
            std = df[col].std()
            if std and not np.isnan(std):
                df[f"{col}_zscore"] = ((df[col] - df[col].mean()) / std).round(4)
        summary = f"Added z-score standardized columns for {len(num_cols)} numeric feature(s)"

    out_path = PARQUET_DIR / f"{uuid.uuid4()}_cleaned.parquet"
    df.to_parquet(out_path, index=False, engine="pyarrow")
    quality = analyze_data_quality(df)
    return {
        "parquet_path": str(out_path),
        "row_count": int(len(df)),
        "col_count": int(len(df.columns)),
        "schema": profile_schema(df),
        "quality_score": quality["quality_score"],
        "quality": quality,
        "transform_summary": summary,
        "sha256": file_sha256(out_path),
    }
