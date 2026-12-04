"""Train and evaluate baseline models on the UGC Z-score time-based splits.

Baselines evaluated (for fair comparison against complex ensemble models):
1. Naive Persistence (predicts hierarchical_prior_z / last year's cutoff)
2. Linear Regression (OLS with median imputation + One-Hot Encoding)
3. Ridge Regression (L2-regularized linear model)
4. Single Decision Tree Regressor (max_depth=10, min_samples_leaf=10)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.models.common import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    MODELS_DIR,
    NUMERIC_FEATURES,
    TARGET_COL,
    compute_metrics,
    load_splits,
)


def make_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )


def run_baselines() -> dict[str, dict[str, object]]:
    train_df, val_df, test_df = load_splits()
    X_train, y_train = train_df[ALL_FEATURES], train_df[TARGET_COL].to_numpy()
    X_val, y_val = val_df[ALL_FEATURES], val_df[TARGET_COL].to_numpy()
    X_test, y_test = test_df[ALL_FEATURES], test_df[TARGET_COL].to_numpy()

    val_years = val_df["years_offered"].to_numpy()
    test_years = test_df["years_offered"].to_numpy()

    results: dict[str, dict[str, object]] = {}

    # 1. Naive Persistence / Prior Benchmark
    train_median = float(np.median(y_train))
    val_naive = val_df["hierarchical_prior_z"].fillna(train_median).to_numpy()
    test_naive = test_df["hierarchical_prior_z"].fillna(train_median).to_numpy()
    results["Naive_LastYear_Prior"] = {
        "val": compute_metrics(y_val, val_naive, val_years),
        "test": compute_metrics(y_test, test_naive, test_years),
    }

    # 2–4. Sklearn lecture baseline models
    models = {
        "LinearRegression": Pipeline(
            [("prep", make_preprocessor(scale_numeric=True)), ("model", LinearRegression())]
        ),
        "RidgeRegression": Pipeline(
            [("prep", make_preprocessor(scale_numeric=True)), ("model", Ridge(alpha=10.0))]
        ),
        "DecisionTree": Pipeline(
            [
                ("prep", make_preprocessor(scale_numeric=False)),
                ("model", DecisionTreeRegressor(max_depth=10, min_samples_leaf=10, random_state=42)),
            ]
        ),
    }

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        val_pred = pipe.predict(X_val)
        test_pred = pipe.predict(X_test)
        results[name] = {
            "val": compute_metrics(y_val, val_pred, val_years),
            "test": compute_metrics(y_test, test_pred, test_years),
        }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODELS_DIR / "baseline_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Pretty summary table
    rows = []
    for name, m in results.items():
        t = m["test"]
        v = m["val"]
        rows.append(
            {
                "Model": name,
                "Val_MAE": v["mae"],
                "Test_MAE": t["mae"],
                "Test_RMSE": t["rmse"],
                "Test_R2": t["r2"],
                "Within_0.05(%)": t["within_0_05_pct"],
                "Within_0.10(%)": t["within_0_10_pct"],
                "Est_MAE": t.get("established_mae"),
                "ColdStart_MAE": t.get("cold_start_mae"),
            }
        )
    summary_df = pd.DataFrame(rows).sort_values("Test_MAE")
    print("\n=== BASELINE MODEL BENCHMARK (Time-Split: Train 2018-2022 | Val 2023 | Test 2024/2025) ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved baseline metrics to: {out_path}")
    return results


if __name__ == "__main__":
    run_baselines()
