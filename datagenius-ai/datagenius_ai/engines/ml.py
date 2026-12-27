"""Machine Learning, Forecasting, Anomaly Detection & Leakage Guard Engine (Module F)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor


def detect_leakage_candidates(df: pd.DataFrame, target_col: str) -> list[str]:
    """Identify IDs or target-derived columns that should not leak into features."""
    suspects: list[str] = []
    n = max(len(df), 1)
    for col in df.columns:
        if col == target_col:
            continue
        low = col.lower()
        if any(tok in low for tok in ("id", "uuid", "invoice_no", "order_id", "customer_id")) and df[col].nunique() > n * 0.5:
            suspects.append(col)
        elif df[col].nunique(dropna=True) <= 1:
            suspects.append(col)
    return suspects


def train_and_evaluate_ml(
    df: pd.DataFrame,
    target_col: str | None = None,
    task_type: str = "auto",
    model_output_path: Path | None = None,
) -> dict[str, Any]:
    """Train baseline + Scikit-learn + XGBoost models with CV, leakage prevention, and explainability."""
    if len(df) < 25:
        raise ValueError("At least 25 rows are required for reliable train/test validation.")

    # Auto-infer task and target when omitted
    if task_type == "clustering" or not target_col:
        num_cols = [c for c in df.select_dtypes(include=np.number).columns if "id" not in c.lower()]
        if not target_col and task_type == "auto" and num_cols:
            # Prefer Profit or Sales as supervised regression target if present
            for preferred in ("Profit", "profit", "Sales", "sales", "Salary", "price"):
                if preferred in df.columns and pd.api.types.is_numeric_dtype(df[preferred]):
                    target_col = preferred
                    break
            if not target_col:
                target_col = num_cols[0]

    if task_type == "clustering" or not target_col or target_col not in df.columns:
        return _run_segmentation(df)

    work = df.dropna(subset=[target_col]).copy()
    leakage_cols = detect_leakage_candidates(work, target_col)
    drop_cols = [target_col, *leakage_cols]
    # Also drop raw datetime columns (extract month/dayofweek first)
    for col in list(work.columns):
        if col != target_col and pd.api.types.is_datetime64_any_dtype(work[col]):
            work[f"{col}_month"] = work[col].dt.month
            work[f"{col}_dow"] = work[col].dt.dayofweek
            drop_cols.append(col)

    X = work.drop(columns=[c for c in drop_cols if c in work.columns])
    y = work[target_col]
    if X.shape[1] == 0:
        raise ValueError("No valid predictive features remain after leakage filtering.")

    inferred_task = task_type
    if inferred_task == "auto":
        if pd.api.types.is_numeric_dtype(y) and y.nunique() > 12:
            inferred_task = "regression"
        else:
            inferred_task = "classification"

    num_feats = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_feats = [c for c in X.columns if c not in num_feats and X[c].nunique() <= 30]
    X = X[num_feats + cat_feats]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_feats),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_feats),
        ]
    )

    if inferred_task == "regression":
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        candidates = {
            "BaselineDummy": DummyRegressor(strategy="median"),
            "Ridge": Ridge(alpha=1.0),
            "RandomForest": RandomForestRegressor(n_estimators=120, max_depth=10, random_state=42, n_jobs=-1),
            "XGBoost": XGBRegressor(n_estimators=120, max_depth=5, learning_rate=0.08, random_state=42, verbosity=0),
        }
        results = []
        best_pipe = None
        best_score = float("-inf")
        best_name = ""

        for name, estimator in candidates.items():
            pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
            cv_scores = cross_val_score(pipe, X_train, y_train, cv=min(5, max(2, len(X_train) // 10)), scoring="r2")
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)
            r2 = float(r2_score(y_test, preds))
            rmse = float(root_mean_squared_error(y_test, preds))
            mae = float(mean_absolute_error(y_test, preds))
            results.append({
                "model": name,
                "cv_r2_mean": round(float(np.mean(cv_scores)), 4),
                "test_r2": round(r2, 4),
                "test_rmse": round(rmse, 4),
                "test_mae": round(mae, 4),
            })
            if name != "BaselineDummy" and float(np.mean(cv_scores)) > best_score:
                best_score = float(np.mean(cv_scores))
                best_pipe = pipe
                best_name = name

        feature_importance = _extract_feature_importance(best_pipe)
    else:
        # Classification
        y_encoded, uniques = pd.factorize(y)
        stratify = y_encoded if pd.Series(y_encoded).value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=stratify)
        candidates = {
            "BaselineDummy": DummyClassifier(strategy="most_frequent"),
            "LogisticRegression": LogisticRegression(max_iter=500),
            "RandomForest": RandomForestClassifier(n_estimators=120, max_depth=10, random_state=42, n_jobs=-1),
            "XGBoost": XGBClassifier(n_estimators=120, max_depth=5, learning_rate=0.08, random_state=42, eval_metric="logloss"),
        }
        results = []
        best_pipe = None
        best_score = float("-inf")
        best_name = ""

        for name, estimator in candidates.items():
            pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
            cv_scores = cross_val_score(pipe, X_train, y_train, cv=min(5, max(2, len(X_train) // 15)), scoring="f1_weighted")
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)
            acc = float(accuracy_score(y_test, preds))
            f1 = float(f1_score(y_test, preds, average="weighted"))
            results.append({
                "model": name,
                "cv_f1_mean": round(float(np.mean(cv_scores)), 4),
                "test_accuracy": round(acc, 4),
                "test_f1_weighted": round(f1, 4),
            })
            if name != "BaselineDummy" and float(np.mean(cv_scores)) > best_score:
                best_score = float(np.mean(cv_scores))
                best_pipe = pipe
                best_name = name

        feature_importance = _extract_feature_importance(best_pipe)

    saved_path = None
    if best_pipe is not None and model_output_path is not None:
        model_output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipe, model_output_path)
        saved_path = str(model_output_path)

    # Anomaly detection pass on numeric features
    anomaly_summary = detect_anomalies(df)

    return {
        "task_type": inferred_task,
        "target_col": target_col,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "excluded_leakage_columns": leakage_cols,
        "best_model": best_name,
        "selection_criterion": "Highest cross-validation score with leakage guard and baseline comparison",
        "model_comparison": results,
        "feature_importance": feature_importance[:12],
        "anomaly_summary": anomaly_summary,
        "model_artifact_path": saved_path,
    }


def _extract_feature_importance(pipe: Pipeline | None) -> list[dict[str, Any]]:
    if pipe is None:
        return []
    try:
        prep = pipe.named_steps["prep"]
        model = pipe.named_steps["model"]
        names = list(prep.get_feature_names_out())
        if hasattr(model, "feature_importances_"):
            vals = model.feature_importances_
        elif hasattr(model, "coef_"):
            coef = np.asarray(model.coef_)
            vals = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
        else:
            return []
        pairs = sorted(zip(names, vals), key=lambda x: abs(float(x[1])), reverse=True)
        return [{"feature": n.replace("num__", "").replace("cat__", ""), "importance": round(float(v), 4)} for n, v in pairs]
    except Exception:
        return []


def _run_segmentation(df: pd.DataFrame) -> dict[str, Any]:
    num_cols = [c for c in df.select_dtypes(include=np.number).columns if "id" not in c.lower()]
    if len(num_cols) < 2:
        raise ValueError("Need at least 2 numeric columns for clustering.")
    clean = df[num_cols[:5]].dropna()
    scaled = StandardScaler().fit_transform(clean)
    k = min(4, max(2, len(clean) // 20))
    km = KMeans(n_clusters=k, n_init="auto", random_state=42)
    labels = km.fit_predict(scaled)
    sil = float(silhouette_score(scaled, labels)) if len(set(labels)) > 1 else 0.0
    summary = clean.assign(cluster=labels).groupby("cluster").mean().round(2).reset_index().to_dict(orient="records")
    return {
        "task_type": "clustering",
        "clusters": k,
        "silhouette_score": round(sil, 4),
        "cluster_profiles": summary,
    }


def detect_anomalies(df: pd.DataFrame) -> dict[str, Any]:
    """Identify multivariate numeric outliers via IsolationForest."""
    num_cols = [c for c in df.select_dtypes(include=np.number).columns if "id" not in c.lower()]
    if len(num_cols) < 2 or len(df) < 20:
        return {"available": False}
    clean = df[num_cols[:6]].dropna()
    if len(clean) < 20:
        return {"available": False}
    iso = IsolationForest(contamination=0.03, random_state=42)
    flags = iso.fit_predict(clean)
    outlier_count = int((flags == -1).sum())
    return {
        "available": True,
        "method": "IsolationForest (3% contamination cap)",
        "records_scanned": int(len(clean)),
        "anomalies_flagged": outlier_count,
        "anomaly_pct": round(outlier_count / len(clean) * 100, 2),
    }


def forecast_time_series(df: pd.DataFrame, date_col: str | None, value_col: str | None, horizon: int = 6) -> dict[str, Any]:
    """Generate monthly forecast with 95% residual prediction intervals."""
    if not date_col or not value_col or date_col not in df.columns or value_col not in df.columns:
        return {"available": False, "reason": "Requires valid datetime and numeric metric columns."}

    ts = df[[date_col, value_col]].dropna().copy()
    ts["period"] = pd.to_datetime(ts[date_col], errors="coerce").dt.to_period("M").dt.to_timestamp()
    monthly = ts.dropna(subset=["period"]).groupby("period")[value_col].sum().sort_index()
    if len(monthly) < 4:
        return {"available": False, "reason": "Need at least 4 monthly periods for trend forecasting."}

    y = monthly.values.astype(float)
    x = np.arange(len(y), dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    resid_std = float(np.std(y - fitted, ddof=2)) if len(y) > 2 else float(np.std(y))

    last_dt = monthly.index[-1]
    future_periods = pd.date_range(last_dt + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    forecast_rows = []
    for step, dt in enumerate(future_periods, start=1):
        idx = len(y) - 1 + step
        point = float(slope * idx + intercept)
        # Expanding interval width across horizon
        band = 1.96 * resid_std * np.sqrt(1 + (step / len(y)))
        forecast_rows.append({
            "period": dt.strftime("%Y-%m-%d"),
            "forecast": round(point, 2),
            "lower_95": round(point - band, 2),
            "upper_95": round(point + band, 2),
        })

    return {
        "available": True,
        "metric": value_col,
        "horizon_months": horizon,
        "model": "OLS Trend + Expanding Residual Prediction Interval",
        "slope_per_month": round(float(slope), 2),
        "history": [{"period": idx.strftime("%Y-%m-%d"), "actual": round(float(v), 2)} for idx, v in monthly.items()],
        "forecast": forecast_rows,
    }
