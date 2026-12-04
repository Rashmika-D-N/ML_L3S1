"""Train, hyperparameter-tune, and stack LightGBM, CatBoost, and XGBoost ensembles.

Key modeling design:
- Residual (delta) learning: target = z_score - hierarchical_prior_z.
  This anchors predictions on the leak-free hierarchical prior (lag_1 for
  established courses; university/field/district prior for brand-new courses),
  prevents linear year-extrapolation drift, and lets the GBDT ensembles focus
  on non-linear demand shifts and district-course interactions.
- Hyperparameter tuning via Optuna strictly on the 2023 validation split.
- Stacking meta-learner (non-negative Ridge / convex blend) fit on 2023 val
  predictions, evaluated on the untouched 2024/2025 test split.
- Calibrated 80% prediction intervals stratified by course age (cold-start vs
  established) + SHAP explainability plots for the report.
- Final refit on all 2018-2024 data saved to models/ for FastAPI 2025/2026 inference.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
import shap
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
from scipy.optimize import minimize

from src.models.common import (
    CATEGORICAL_FEATURES,
    FEAT_CSV,
    MODELS_DIR,
    NUMERIC_FEATURES,
    TARGET_COL,
    compute_metrics,
    load_splits,
)

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

FIG_DIR = Path("docs/figures")

# Exclude raw exam_year & island_prev_mean (prevents memorizing 2019 syllabus regime shift)
ENSEMBLE_NUMERIC = [
    c for c in NUMERIC_FEATURES if c not in ("exam_year", "island_prev_mean")
] + ["lag1_minus_roll3", "lag1_minus_course_mean"]
ENSEMBLE_FEATURES = CATEGORICAL_FEATURES + ENSEMBLE_NUMERIC


def add_mean_reversion_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly past-only mean-reversion features from existing lag columns."""
    out = df.copy()
    out["lag1_minus_roll3"] = out["lag_1_zscore"] - out["rolling_3yr_mean"]
    out["lag1_minus_course_mean"] = out["lag_1_zscore"] - out["course_uni_prev_mean"]
    return out


def prepare_frames(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, list[str]]]:
    """Build aligned categorical-typed frames and residual targets."""
    train_df = add_mean_reversion_features(train_df)
    val_df = add_mean_reversion_features(val_df)
    test_df = add_mean_reversion_features(test_df)

    cat_categories: dict[str, list[str]] = {}
    all_cat_df = pd.concat([train_df[CATEGORICAL_FEATURES], val_df[CATEGORICAL_FEATURES], test_df[CATEGORICAL_FEATURES]], ignore_index=True)
    for col in CATEGORICAL_FEATURES:
        cats = sorted(all_cat_df[col].astype(str).unique().tolist())
        cat_categories[col] = cats

    train_median = float(train_df[TARGET_COL].median())

    frames: dict[str, pd.DataFrame] = {}
    priors: dict[str, np.ndarray] = {}
    targets: dict[str, np.ndarray] = {}

    for key, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        X = df[ENSEMBLE_FEATURES].copy()
        for col in CATEGORICAL_FEATURES:
            X[col] = pd.Categorical(X[col].astype(str), categories=cat_categories[col])
        prior = df["hierarchical_prior_z"].fillna(train_median).to_numpy(dtype=float)
        y = df[TARGET_COL].to_numpy(dtype=float)
        frames[key] = X
        priors[key] = prior
        targets[key] = y

    return frames, priors, targets, cat_categories


def tune_lightgbm(
    X_tr: pd.DataFrame,
    y_tr_res: np.ndarray,
    X_va: pd.DataFrame,
    y_va_res: np.ndarray,
    sample_weight: np.ndarray | None = None,
    n_trials: int = 25,
) -> tuple[dict[str, Any], lgb.LGBMRegressor]:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "regression_l1",
            "metric": "mae",
            "boosting_type": "gbdt",
            "n_estimators": 1500,
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 75),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 100),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 20.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
            "random_state": 42,
            "verbose": -1,
            "n_jobs": -1,
        }
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_tr,
            y_tr_res,
            sample_weight=sample_weight,
            eval_set=[(X_va, y_va_res)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        pred = model.predict(X_va)
        return float(np.mean(np.abs(y_va_res - pred)))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = {
        "objective": "regression_l1",
        "metric": "mae",
        "boosting_type": "gbdt",
        "n_estimators": 1500,
        "subsample_freq": 1,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": -1,
        **study.best_params,
    }
    best_model = lgb.LGBMRegressor(**best_params)
    best_model.fit(
        X_tr,
        y_tr_res,
        sample_weight=sample_weight,
        eval_set=[(X_va, y_va_res)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    best_params["best_iteration"] = int(best_model.best_iteration_ or 300)
    return best_params, best_model


def tune_xgboost(
    X_tr: pd.DataFrame,
    y_tr_res: np.ndarray,
    X_va: pd.DataFrame,
    y_va_res: np.ndarray,
    sample_weight: np.ndarray | None = None,
    n_trials: int = 20,
) -> tuple[dict[str, Any], xgb.XGBRegressor]:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "reg:absoluteerror",
            "eval_metric": "mae",
            "tree_method": "hist",
            "enable_categorical": True,
            "max_cat_to_onehot": 4,
            "n_estimators": 1500,
            "early_stopping_rounds": 50,
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_weight": trial.suggest_int("min_child_weight", 10, 60),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 20.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-1, 30.0, log=True),
            "random_state": 42,
            "n_jobs": -1,
        }
        model = xgb.XGBRegressor(**params)
        model.fit(X_tr, y_tr_res, sample_weight=sample_weight, eval_set=[(X_va, y_va_res)], verbose=False)
        pred = model.predict(X_va)
        return float(np.mean(np.abs(y_va_res - pred)))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = {
        "objective": "reg:absoluteerror",
        "eval_metric": "mae",
        "tree_method": "hist",
        "enable_categorical": True,
        "max_cat_to_onehot": 4,
        "n_estimators": 1500,
        "early_stopping_rounds": 50,
        "random_state": 42,
        "n_jobs": -1,
        **study.best_params,
    }
    best_model = xgb.XGBRegressor(**best_params)
    best_model.fit(X_tr, y_tr_res, sample_weight=sample_weight, eval_set=[(X_va, y_va_res)], verbose=False)
    best_params["best_iteration"] = int(best_model.best_iteration + 1)
    return best_params, best_model


def tune_catboost(
    X_tr: pd.DataFrame,
    y_tr_res: np.ndarray,
    X_va: pd.DataFrame,
    y_va_res: np.ndarray,
    sample_weight: np.ndarray | None = None,
    n_trials: int = 10,
) -> tuple[dict[str, Any], CatBoostRegressor]:
    X_tr_cb = X_tr.copy()
    X_va_cb = X_va.copy()
    for col in CATEGORICAL_FEATURES:
        X_tr_cb[col] = X_tr_cb[col].astype(str)
        X_va_cb[col] = X_va_cb[col].astype(str)

    tr_pool = Pool(X_tr_cb, y_tr_res, cat_features=CATEGORICAL_FEATURES, weight=sample_weight)
    va_pool = Pool(X_va_cb, y_va_res, cat_features=CATEGORICAL_FEATURES)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "loss_function": "MAE",
            "eval_metric": "MAE",
            "iterations": 1500,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
            "depth": trial.suggest_int("depth", 5, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.5, 3.0),
            "random_seed": 42,
            "verbose": False,
        }
        model = CatBoostRegressor(**params)
        model.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=60, verbose=False)
        pred = model.predict(va_pool)
        return float(np.mean(np.abs(y_va_res - pred)))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = {
        "loss_function": "MAE",
        "eval_metric": "MAE",
        "iterations": 1500,
        "random_seed": 42,
        "verbose": False,
        **study.best_params,
    }
    best_model = CatBoostRegressor(**best_params)
    best_model.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=60, verbose=False)
    best_params["best_iteration"] = int(best_model.get_best_iteration() or 400)
    return best_params, best_model


def optimize_blend_weights(val_preds: list[np.ndarray], y_val: np.ndarray) -> np.ndarray:
    """Find optimal non-negative convex ensemble weights minimizing validation MAE via simplex grid."""
    P = np.column_stack(val_preds)
    best_mae = float("inf")
    best_w = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])
    steps = 20
    for i in range(steps + 1):
        for j in range(steps + 1 - i):
            k = steps - i - j
            w = np.array([i, j, k], dtype=float) / steps
            mae = float(np.mean(np.abs(y_val - P @ w)))
            if mae < best_mae:
                best_mae = mae
                best_w = w
    return best_w


def calibrate_intervals(
    y_val: np.ndarray,
    pred_val: np.ndarray,
    years_offered_val: np.ndarray,
    alpha: float = 0.20,
) -> dict[str, float]:
    """Calibrate split-conformal 80% prediction interval half-widths by course maturity."""
    abs_err = np.abs(y_val - pred_val)
    q_all = float(np.quantile(abs_err, 1.0 - alpha))

    def _q(mask: np.ndarray) -> float:
        if np.sum(mask) >= 20:
            return round(float(np.quantile(abs_err[mask], 1.0 - alpha)), 4)
        return round(q_all, 4)

    return {
        "established_half_width": _q(years_offered_val >= 2),
        "new_1yr_half_width": _q(years_offered_val == 1),
        "cold_start_half_width": max(_q(years_offered_val == 0), round(q_all * 1.25, 4)),
        "overall_half_width": round(q_all, 4),
    }


def generate_evaluation_plots(
    all_metrics: dict[str, Any],
    y_test: np.ndarray,
    ens_test_pred: np.ndarray,
    lgb_model: lgb.LGBMRegressor,
    X_test: pd.DataFrame,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Model Comparison Bar Chart (MAE & R2 on 2024/2025 Test)
    rows = []
    for name, m in all_metrics.items():
        t = m["test"]
        rows.append({"Model": name, "Test_MAE": t["mae"], "Test_R2": t["r2"], "Within_0.05": t["within_0_05_pct"]})
    comp_df = pd.DataFrame(rows).sort_values("Test_MAE", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    colors = ["#2b6cb0" if any(k in m for k in ["LightGBM", "CatBoost", "XGBoost", "Stacking"]) else "#a0aec0" for m in comp_df["Model"]]
    axes[0].barh(comp_df["Model"], comp_df["Test_MAE"], color=colors)
    axes[0].set_title("Test MAE (2024/2025) — Lower is Better", fontweight="bold")
    axes[0].set_xlabel("Mean Absolute Error (Z-Score)")
    for i, v in enumerate(comp_df["Test_MAE"]):
        axes[0].text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=9)

    axes[1].barh(comp_df["Model"], comp_df["Test_R2"], color=colors)
    axes[1].set_title("Test R² (2024/2025) — Higher is Better", fontweight="bold")
    axes[1].set_xlabel("R² Score")
    axes[1].set_xlim(0.70, 0.95)
    for i, v in enumerate(comp_df["Test_R2"]):
        axes[1].text(v + 0.003, i, f"{v:.4f}", va="center", fontsize=9)

    fig.suptitle("Baseline Models vs. Tuned Gradient-Boosted Ensembles (Unseen 2024/2025 Cutoffs)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_model_comparison_mae_r2.png", dpi=180)
    plt.close()

    # 2. Actual vs Predicted & Residual Histogram (2024/2025 Test)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    axes[0].scatter(y_test, ens_test_pred, alpha=0.25, s=14, color="#2b6cb0")
    lims = [min(y_test.min(), ens_test_pred.min()) - 0.1, max(y_test.max(), ens_test_pred.max()) + 0.1]
    axes[0].plot(lims, lims, "r--", linewidth=1.8, label="Perfect Prediction")
    axes[0].set_title("Stacking Ensemble: Actual vs. Predicted (2024/2025)", fontweight="bold")
    axes[0].set_xlabel("Actual UGC Minimum Z-Score")
    axes[0].set_ylabel("Predicted UGC Minimum Z-Score")
    axes[0].legend()

    residuals = y_test - ens_test_pred
    sns.histplot(residuals, bins=60, kde=True, ax=axes[1], color="#3182ce")
    axes[1].axvline(0, color="red", linestyle="--", linewidth=1.5)
    axes[1].set_xlim(-0.6, 0.6)
    axes[1].set_title("Prediction Error Distribution (Actual − Predicted)", fontweight="bold")
    axes[1].set_xlabel("Z-Score Error")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_actual_vs_predicted_2024.png", dpi=180)
    plt.close()

    # 3. SHAP Feature Importance (LightGBM on sample of 2024 test set)
    sample_X = X_test.sample(n=min(1000, len(X_test)), random_state=42)
    explainer = shap.TreeExplainer(lgb_model)
    shap_values = explainer.shap_values(sample_X)
    mean_abs_shap = pd.Series(np.abs(shap_values).mean(axis=0), index=ENSEMBLE_FEATURES).sort_values(ascending=True).tail(15)

    plt.figure(figsize=(9.5, 6))
    mean_abs_shap.plot(kind="barh", color="#2c7a7b")
    plt.title("Top 15 Feature Drivers of Z-Score Cutoff Shifts (SHAP Mean |Impact|)", fontsize=12.5, fontweight="bold")
    plt.xlabel("Mean |SHAP Value| (Impact on Predicted Z-Score Shift)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_shap_feature_importance.png", dpi=180)
    plt.close()


def build_2025_inference_lookup(full_df: pd.DataFrame) -> dict[str, Any]:
    """Build compact JSON lookup with 2025/2026 feature inputs & historical series for FastAPI."""
    # Latest year in dataset is 2024 (Academic Year 2024/2025) -> target inference is 2025/2026
    latest_yr = int(full_df["exam_year"].max())
    prev_yr = latest_yr - 1

    # Yearly aggregates from 2024 (and 2023 for field YoY delta)
    df_latest = full_df[full_df["exam_year"] == latest_yr]
    df_prev = full_df[full_df["exam_year"] == prev_yr]

    uni_mean = df_latest.groupby("university")["z_score"].mean().to_dict()
    field_mean = df_latest.groupby("academic_field")["z_score"].mean().to_dict()
    field_mean_prev = df_prev.groupby("academic_field")["z_score"].mean().to_dict()
    stream_mean = df_latest.groupby("al_stream")["z_score"].mean().to_dict()
    dist_mean = df_latest.groupby("district")["z_score"].mean().to_dict()
    island_mean = float(df_latest["z_score"].mean())

    # Course-university island-wide stats from all years up to latest_yr
    cu_stats: dict[str, dict[str, Any]] = {}
    for (cname, uni), grp in full_df.groupby(["course_name", "university"]):
        yr_means = grp.groupby("exam_year")["z_score"].mean().dropna().sort_index()
        yr_meds = grp.groupby("exam_year")["z_score"].median().dropna().sort_index()
        yr_stds = grp.groupby("exam_year")["z_score"].std().dropna().sort_index()
        yr_nqc = grp.groupby("exam_year")["is_nqc"].mean().sort_index()
        last_yr_cu = int(grp["exam_year"].max())

        cu_yoy = float(yr_means.iloc[-1] - yr_means.iloc[-2]) if len(yr_means) >= 2 else None
        key = f"{cname}|||{uni}"
        cu_stats[key] = {
            "course_name": cname,
            "university": uni,
            "al_stream": str(grp["al_stream"].iloc[-1]),
            "academic_field": str(grp["academic_field"].iloc[-1]),
            "is_all_island_merit": int(grp["is_all_island_merit"].iloc[-1]),
            "has_aptitude_test": int(grp["has_aptitude_test"].iloc[-1]),
            "years_offered": int(grp["exam_year"].nunique()),
            "offered_in_latest": bool(last_yr_cu == latest_yr),
            "course_uni_prev_mean": float(yr_means.iloc[-1]) if len(yr_means) else None,
            "course_uni_prev_median": float(yr_meds.iloc[-1]) if len(yr_meds) else None,
            "course_uni_prev_std": float(yr_stds.iloc[-1]) if len(yr_stds) else None,
            "course_uni_prev_nqc_rate": float(yr_nqc.iloc[-1]) if len(yr_nqc) else 0.0,
            "course_uni_yoy_delta": cu_yoy,
        }

    # Per (course, university, district) historical series for 2025/2026 feature computation & UI chart
    # Keep courses offered in 2024/2025 (active courses)
    active_keys = {k for k, v in cu_stats.items() if v["offered_in_latest"]}
    pair_history: dict[str, dict[str, Any]] = {}

    for (cname, uni, dist), grp in full_df.groupby(["course_name", "university", "district"]):
        ckey = f"{cname}|||{uni}"
        if ckey not in active_keys:
            continue
        grp_s = grp.sort_values("exam_year")
        history = [
            {
                "exam_year": int(r.exam_year),
                "academic_year": str(r.academic_year),
                "z_score": None if pd.isna(r.z_score) else round(float(r.z_score), 4),
                "is_nqc": bool(r.is_nqc),
            }
            for r in grp_s.itertuples(index=False)
        ]
        pair_history[f"{cname}|||{uni}|||{dist}"] = {
            "province": str(grp_s["province"].iloc[-1]),
            "history": history,
        }

    return {
        "target_academic_year": f"{latest_yr + 1}/{latest_yr + 2}",
        "target_exam_year": latest_yr + 1,
        "latest_observed_year": latest_yr,
        "districts": sorted(full_df["district"].unique().tolist()),
        "streams": sorted(full_df["al_stream"].unique().tolist()),
        "universities": sorted(df_latest["university"].unique().tolist()),
        "island_prev_mean": island_mean,
        "university_prev_mean": {k: float(v) for k, v in uni_mean.items() if pd.notna(v)},
        "field_prev_mean": {k: float(v) for k, v in field_mean.items() if pd.notna(v)},
        "field_yoy_delta": {
            k: float(field_mean[k] - field_mean_prev[k])
            for k in field_mean
            if k in field_mean_prev and pd.notna(field_mean[k]) and pd.notna(field_mean_prev[k])
        },
        "stream_prev_mean": {k: float(v) for k, v in stream_mean.items() if pd.notna(v)},
        "district_prev_mean": {k: float(v) for k, v in dist_mean.items() if pd.notna(v)},
        "active_courses": {k: cu_stats[k] for k in sorted(active_keys)},
        "pair_history": pair_history,
    }


def run_ensemble_pipeline() -> None:
    train_df, val_df, test_df = load_splits()
    frames, priors, targets, cat_categories = prepare_frames(train_df, val_df, test_df)

    X_tr, X_va, X_te = frames["train"], frames["val"], frames["test"]

    # Year-center training residuals to remove unpredictable macro A/L exam-difficulty
    # shocks (e.g., 2020-2022 COVID-era negative shifts of -0.02 to -0.05/yr), so
    # the ensemble learns purely structural course/district/mean-reversion dynamics.
    raw_tr_res = targets["train"] - priors["train"]
    tr_yr_medians = pd.Series(raw_tr_res).groupby(train_df["exam_year"]).transform("median").to_numpy()
    y_tr_res = raw_tr_res - tr_yr_medians
    y_va_res = targets["val"] - priors["val"]

    val_years = val_df["years_offered"].to_numpy()
    test_years = test_df["years_offered"].to_numpy()

    print("1/4 Tuning LightGBM (Optuna, 25 trials on 2023 val)...")
    lgb_params, lgb_model = tune_lightgbm(X_tr, y_tr_res, X_va, y_va_res, sample_weight=None, n_trials=25)
    lgb_va_pred = priors["val"] + lgb_model.predict(X_va)
    lgb_te_pred = priors["test"] + lgb_model.predict(X_te)

    print("2/4 Tuning XGBoost (Optuna, 20 trials on 2023 val)...")
    xgb_params, xgb_model = tune_xgboost(X_tr, y_tr_res, X_va, y_va_res, sample_weight=None, n_trials=20)
    xgb_va_pred = priors["val"] + xgb_model.predict(X_va)
    xgb_te_pred = priors["test"] + xgb_model.predict(X_te)

    print("3/4 Tuning CatBoost (Optuna, 10 trials on 2023 val)...")
    cb_params, cb_model = tune_catboost(X_tr, y_tr_res, X_va, y_va_res, sample_weight=None, n_trials=10)
    X_va_cb = X_va.copy()
    X_te_cb = X_te.copy()
    for col in CATEGORICAL_FEATURES:
        X_va_cb[col] = X_va_cb[col].astype(str)
        X_te_cb[col] = X_te_cb[col].astype(str)
    cb_va_pred = priors["val"] + cb_model.predict(Pool(X_va_cb, cat_features=CATEGORICAL_FEATURES))
    cb_te_pred = priors["test"] + cb_model.predict(Pool(X_te_cb, cat_features=CATEGORICAL_FEATURES))

    print("4/4 Fitting Stacking Meta-Ensemble & Calibrating 80% Uncertainty Intervals...")
    weights = optimize_blend_weights([lgb_va_pred, xgb_va_pred, cb_va_pred], targets["val"])
    ens_va_pred = weights[0] * lgb_va_pred + weights[1] * xgb_va_pred + weights[2] * cb_va_pred
    ens_te_pred = weights[0] * lgb_te_pred + weights[1] * xgb_te_pred + weights[2] * cb_te_pred

    intervals = calibrate_intervals(targets["val"], ens_va_pred, val_years, alpha=0.20)
    # Check empirical coverage on 2024/2025 test set
    te_hw = np.where(
        test_years >= 2,
        intervals["established_half_width"],
        np.where(test_years == 1, intervals["new_1yr_half_width"], intervals["cold_start_half_width"]),
    )
    emp_coverage = round(float(100.0 * np.mean(np.abs(targets["test"] - ens_te_pred) <= te_hw)), 2)
    intervals["test_2024_empirical_coverage_pct"] = emp_coverage

    # Combine with saved baseline metrics
    with open(MODELS_DIR / "baseline_metrics.json", encoding="utf-8") as f:
        all_metrics = json.load(f)

    all_metrics["LightGBM_Tuned"] = {
        "val": compute_metrics(targets["val"], lgb_va_pred, val_years),
        "test": compute_metrics(targets["test"], lgb_te_pred, test_years),
    }
    all_metrics["XGBoost_Tuned"] = {
        "val": compute_metrics(targets["val"], xgb_va_pred, val_years),
        "test": compute_metrics(targets["test"], xgb_te_pred, test_years),
    }
    all_metrics["CatBoost_Tuned"] = {
        "val": compute_metrics(targets["val"], cb_va_pred, val_years),
        "test": compute_metrics(targets["test"], cb_te_pred, test_years),
    }
    all_metrics["Stacking_Ensemble"] = {
        "val": compute_metrics(targets["val"], ens_va_pred, val_years),
        "test": compute_metrics(targets["test"], ens_te_pred, test_years),
        "weights": {"lightgbm": round(float(weights[0]), 4), "xgboost": round(float(weights[1]), 4), "catboost": round(float(weights[2]), 4)},
        "uncertainty_80pct": intervals,
    }

    # Generate report-ready comparison & SHAP figures
    generate_evaluation_plots(all_metrics, targets["test"], ens_te_pred, lgb_model, X_te)

    # Save full comparison JSON
    comparison_payload = {
        "metrics": all_metrics,
        "best_hyperparameters": {
            "lightgbm": lgb_params,
            "xgboost": xgb_params,
            "catboost": cb_params,
        },
        "ensemble_weights": {
            "lightgbm": round(float(weights[0]), 4),
            "xgboost": round(float(weights[1]), 4),
            "catboost": round(float(weights[2]), 4),
        },
        "uncertainty_80pct": intervals,
    }
    with open(MODELS_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison_payload, f, indent=2)

    # Refit final production ensemble on ALL labeled splits (2018-2024) for 2025/2026 deployment
    print("\nRefitting production ensemble on full 2018-2024 data for 2025/2026 inference...")
    X_full = pd.concat([X_tr, X_va, X_te], ignore_index=True)
    raw_full_res = np.concatenate([targets["train"] - priors["train"], targets["val"] - priors["val"], targets["test"] - priors["test"]])
    full_years = pd.concat([train_df["exam_year"], val_df["exam_year"], test_df["exam_year"]], ignore_index=True)
    y_full_res = raw_full_res - pd.Series(raw_full_res).groupby(full_years).transform("median").to_numpy()

    lgb_prod_params = {k: v for k, v in lgb_params.items() if k != "best_iteration"}
    lgb_prod_params["n_estimators"] = max(100, int(lgb_params["best_iteration"] * 1.15))
    lgb_prod = lgb.LGBMRegressor(**lgb_prod_params).fit(X_full, y_full_res)

    xgb_prod_params = {k: v for k, v in xgb_params.items() if k not in ("best_iteration", "early_stopping_rounds")}
    xgb_prod_params["n_estimators"] = max(100, int(xgb_params["best_iteration"] * 1.15))
    xgb_prod = xgb.XGBRegressor(**xgb_prod_params).fit(X_full, y_full_res)

    X_full_cb = X_full.copy()
    for col in CATEGORICAL_FEATURES:
        X_full_cb[col] = X_full_cb[col].astype(str)
    cb_prod_params = {k: v for k, v in cb_params.items() if k != "best_iteration"}
    cb_prod_params["iterations"] = max(150, int(cb_params["best_iteration"] * 1.15))
    cb_prod = CatBoostRegressor(**cb_prod_params).fit(
        Pool(X_full_cb, y_full_res, cat_features=CATEGORICAL_FEATURES), verbose=False
    )

    bundle = {
        "lgb_model": lgb_prod,
        "xgb_model": xgb_prod,
        "cb_model": cb_prod,
        "weights": {"lightgbm": float(weights[0]), "xgboost": float(weights[1]), "catboost": float(weights[2])},
        "features": ENSEMBLE_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "cat_categories": cat_categories,
        "uncertainty_80pct": intervals,
        "fallback_median_z": float(np.median(np.concatenate([targets["train"], targets["val"], targets["test"]]))),
    }
    joblib.dump(bundle, MODELS_DIR / "ensemble_artifacts.joblib", compress=3)

    # Build inference lookup from full main-cohort table (including NQC rows for NQC rate & history)
    raw_feat_df = pd.read_csv(FEAT_CSV)
    lookup = build_2025_inference_lookup(raw_feat_df)
    with open(MODELS_DIR / "inference_lookup.json", "w", encoding="utf-8") as f:
        json.dump(lookup, f)

    # Print final leaderboard
    rows = []
    for name, m in all_metrics.items():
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
    print("\n=== FULL MODEL LEADERBOARD (Unseen 2024/2025 Test Split) ===")
    print(summary_df.to_string(index=False))
    print(f"\nEnsemble Weights : {comparison_payload['ensemble_weights']}")
    print(f"80% Uncertainty  : {intervals}")
    print(f"Saved artifacts  : {MODELS_DIR / 'ensemble_artifacts.joblib'} & {MODELS_DIR / 'inference_lookup.json'}")


if __name__ == "__main__":
    run_ensemble_pipeline()
