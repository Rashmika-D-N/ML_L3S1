"""Shared feature definitions, data loading, and evaluation metrics for all models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

FEAT_CSV = Path("data/processed/ugc_modeling_features.csv")
MODELS_DIR = Path("models")

CATEGORICAL_FEATURES = [
    "district",
    "province",
    "course_name",
    "university",
    "al_stream",
    "academic_field",
]

NUMERIC_FEATURES = [
    "exam_year",
    "is_all_island_merit",
    "has_aptitude_test",
    "lag_1_zscore",
    "lag_2_zscore",
    "lag_1_year_gap",
    "z_delta_1yr",
    "rolling_3yr_mean",
    "rolling_3yr_std",
    "prev_was_nqc",
    "nqc_rate_past",
    "years_offered",
    "course_uni_prev_mean",
    "course_uni_prev_median",
    "course_uni_prev_std",
    "course_uni_prev_nqc_rate",
    "course_uni_yoy_delta",
    "university_prev_mean",
    "field_prev_mean",
    "field_yoy_delta",
    "stream_prev_mean",
    "district_prev_mean",
    "island_prev_mean",
    "district_vs_island_prev",
    "hierarchical_prior_z",
]

ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COL = "z_score"


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load strictly time-split numeric target dataframes: (train, val, test)."""
    df = pd.read_csv(FEAT_CSV)
    df = df[df[TARGET_COL].notna()].copy()

    # Ensure boolean flags are int (0/1) for uniform model compatibility
    for col in ["is_all_island_merit", "has_aptitude_test", "prev_was_nqc"]:
        df[col] = df[col].astype(int)

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].fillna("Unknown").astype(str)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    return train_df, val_df, test_df


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    years_offered: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute regression metrics + practical Z-score tolerance bands + cold-start breakdown."""
    abs_err = np.abs(y_true - y_pred)
    metrics: dict[str, Any] = {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 5),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 5),
        "r2": round(float(r2_score(y_true, y_pred)), 5),
        "within_0_05_pct": round(float(100.0 * np.mean(abs_err <= 0.05)), 2),
        "within_0_10_pct": round(float(100.0 * np.mean(abs_err <= 0.10)), 2),
        "n_samples": int(len(y_true)),
    }

    if years_offered is not None:
        cold_mask = years_offered == 0
        est_mask = ~cold_mask
        if np.any(est_mask):
            metrics["established_mae"] = round(float(mean_absolute_error(y_true[est_mask], y_pred[est_mask])), 5)
            metrics["established_rmse"] = round(float(root_mean_squared_error(y_true[est_mask], y_pred[est_mask])), 5)
        if np.any(cold_mask):
            metrics["cold_start_mae"] = round(float(mean_absolute_error(y_true[cold_mask], y_pred[cold_mask])), 5)
            metrics["cold_start_rmse"] = round(float(root_mean_squared_error(y_true[cold_mask], y_pred[cold_mask])), 5)
            metrics["cold_start_n"] = int(np.sum(cold_mask))

    return metrics
