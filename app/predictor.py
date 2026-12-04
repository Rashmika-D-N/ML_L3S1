"""Inference engine for the Sri Lanka UGC Z-Score Cutoff Predictor FastAPI app."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import Pool

MODELS_DIR = Path("models")

DISTRICT_TO_PROVINCE = {
    "COLOMBO": "Western",
    "GAMPAHA": "Western",
    "KALUTARA": "Western",
    "KANDY": "Central",
    "MATALE": "Central",
    "NUWARA ELIYA": "Central",
    "GALLE": "Southern",
    "MATARA": "Southern",
    "HAMBANTOTA": "Southern",
    "JAFFNA": "Northern",
    "KILINOCHCHI": "Northern",
    "MANNAR": "Northern",
    "MULLAITIVU": "Northern",
    "VAVUNIYA": "Northern",
    "TRINCOMALEE": "Eastern",
    "BATTICALOA": "Eastern",
    "AMPARA": "Eastern",
    "KURUNEGALA": "North Western",
    "PUTTALAM": "North Western",
    "ANURADHAPURA": "North Central",
    "POLONNARUWA": "North Central",
    "BADULLA": "Uva",
    "MONARAGALA": "Uva",
    "RATNAPURA": "Sabaragamuwa",
    "KEGALLE": "Sabaragamuwa",
}


class UGCZScorePredictor:
    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self.bundle: dict[str, Any] = joblib.load(models_dir / "ensemble_artifacts.joblib")
        with open(models_dir / "inference_lookup.json", encoding="utf-8") as f:
            self.lookup: dict[str, Any] = json.load(f)
        with open(models_dir / "model_comparison.json", encoding="utf-8") as f:
            self.comparison: dict[str, Any] = json.load(f)

        self.lgb_model = self.bundle["lgb_model"]
        self.xgb_model = self.bundle["xgb_model"]
        self.cb_model = self.bundle["cb_model"]
        self.weights = self.bundle["weights"]
        self.features: list[str] = self.bundle["features"]
        self.cat_features: list[str] = self.bundle["categorical_features"]
        self.cat_categories: dict[str, list[str]] = self.bundle["cat_categories"]
        self.uncertainty: dict[str, float] = self.bundle["uncertainty_80pct"]
        self.fallback_median: float = float(self.bundle["fallback_median_z"])

    def get_metadata(self) -> dict[str, Any]:
        courses_list = []
        for meta in self.lookup["active_courses"].values():
            courses_list.append(
                {
                    "course_name": meta["course_name"],
                    "university": meta["university"],
                    "al_stream": meta["al_stream"],
                    "academic_field": meta["academic_field"],
                    "is_all_island_merit": bool(meta["is_all_island_merit"]),
                    "has_aptitude_test": bool(meta["has_aptitude_test"]),
                    "years_offered": int(meta["years_offered"]),
                }
            )
        return {
            "target_academic_year": self.lookup["target_academic_year"],
            "latest_observed_year": self.lookup["latest_observed_year"],
            "districts": self.lookup["districts"],
            "streams": self.lookup["streams"],
            "universities": self.lookup["universities"],
            "courses": courses_list,
            "uncertainty_80pct": self.uncertainty,
        }

    def _build_feature_row(
        self,
        district: str,
        course_name: str,
        university: str,
    ) -> tuple[dict[str, Any], float, list[dict[str, Any]], dict[str, Any]]:
        ckey = f"{course_name}|||{university}"
        if ckey not in self.lookup["active_courses"]:
            raise ValueError(f"Unknown active course/university combination: {course_name} ({university})")

        cmeta = self.lookup["active_courses"][ckey]
        pkey = f"{course_name}|||{university}|||{district}"
        pinfo = self.lookup["pair_history"].get(pkey, {})
        history: list[dict[str, Any]] = pinfo.get("history", [])

        target_yr = int(self.lookup["target_exam_year"])
        province = pinfo.get("province") or DISTRICT_TO_PROVINCE.get(district, "Unknown")

        numeric_hist = [(h["exam_year"], h["z_score"]) for h in history if h["z_score"] is not None]
        nqc_flags = [bool(h["is_nqc"]) for h in history]

        if numeric_hist:
            last_yr, last_z = numeric_hist[-1]
            lag1_z = float(last_z)
            lag1_gap = float(target_yr - last_yr)
            recent_vals = [z for _, z in numeric_hist[-3:]]
            roll3_mean = float(np.mean(recent_vals))
            roll3_std = float(np.std(recent_vals, ddof=0)) if len(recent_vals) >= 2 else 0.0
        else:
            lag1_z = np.nan
            lag1_gap = np.nan
            roll3_mean = np.nan
            roll3_std = np.nan

        if len(numeric_hist) >= 2:
            lag2_z = float(numeric_hist[-2][1])
            z_delta1 = float(numeric_hist[-1][1] - numeric_hist[-2][1])
        else:
            lag2_z = np.nan
            z_delta1 = np.nan

        prev_was_nqc = int(nqc_flags[-1]) if nqc_flags else 0
        nqc_rate_past = float(np.mean(nqc_flags)) if nqc_flags else np.nan

        uni_prev = self.lookup["university_prev_mean"].get(university, np.nan)
        field_prev = self.lookup["field_prev_mean"].get(cmeta["academic_field"], np.nan)
        field_delta = self.lookup["field_yoy_delta"].get(cmeta["academic_field"], np.nan)
        stream_prev = self.lookup["stream_prev_mean"].get(cmeta["al_stream"], np.nan)
        dist_prev = self.lookup["district_prev_mean"].get(district, np.nan)
        island_prev = float(self.lookup["island_prev_mean"])
        dist_vs_island = (dist_prev - island_prev) if pd.notna(dist_prev) else 0.0

        cu_prev_mean = cmeta["course_uni_prev_mean"]
        if pd.notna(lag1_z):
            prior_z = float(lag1_z)
        elif cu_prev_mean is not None:
            prior_z = float(cu_prev_mean) + float(dist_vs_island)
        elif pd.notna(field_prev) and pd.notna(uni_prev):
            prior_z = 0.5 * float(field_prev) + 0.5 * float(uni_prev)
        elif pd.notna(stream_prev):
            prior_z = float(stream_prev)
        else:
            prior_z = self.fallback_median

        row = {
            "district": district,
            "province": province,
            "course_name": course_name,
            "university": university,
            "al_stream": cmeta["al_stream"],
            "academic_field": cmeta["academic_field"],
            "is_all_island_merit": int(cmeta["is_all_island_merit"]),
            "has_aptitude_test": int(cmeta["has_aptitude_test"]),
            "lag_1_zscore": lag1_z,
            "lag_2_zscore": lag2_z,
            "lag_1_year_gap": lag1_gap,
            "z_delta_1yr": z_delta1,
            "rolling_3yr_mean": roll3_mean,
            "rolling_3yr_std": roll3_std,
            "prev_was_nqc": prev_was_nqc,
            "nqc_rate_past": nqc_rate_past,
            "years_offered": int(cmeta["years_offered"]),
            "course_uni_prev_mean": np.nan if cu_prev_mean is None else float(cu_prev_mean),
            "course_uni_prev_median": np.nan if cmeta["course_uni_prev_median"] is None else float(cmeta["course_uni_prev_median"]),
            "course_uni_prev_std": np.nan if cmeta["course_uni_prev_std"] is None else float(cmeta["course_uni_prev_std"]),
            "course_uni_prev_nqc_rate": float(cmeta["course_uni_prev_nqc_rate"]),
            "course_uni_yoy_delta": np.nan if cmeta["course_uni_yoy_delta"] is None else float(cmeta["course_uni_yoy_delta"]),
            "university_prev_mean": uni_prev,
            "field_prev_mean": field_prev,
            "field_yoy_delta": field_delta,
            "stream_prev_mean": stream_prev,
            "district_prev_mean": dist_prev,
            "island_prev_mean": island_prev,
            "district_vs_island_prev": dist_vs_island,
            "hierarchical_prior_z": prior_z,
            "lag1_minus_roll3": (lag1_z - roll3_mean) if pd.notna(lag1_z) and pd.notna(roll3_mean) else np.nan,
            "lag1_minus_course_mean": (lag1_z - float(cu_prev_mean)) if pd.notna(lag1_z) and cu_prev_mean is not None else np.nan,
        }
        return row, prior_z, history, cmeta

    def _predict_batch(self, rows: list[dict[str, Any]], priors: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X = pd.DataFrame(rows)[self.features]
        X_cb = X.copy()
        for col in self.cat_features:
            X[col] = pd.Categorical(X[col].astype(str), categories=self.cat_categories[col])
            X_cb[col] = X_cb[col].astype(str)

        lgb_pred = priors + self.lgb_model.predict(X)
        xgb_pred = priors + self.xgb_model.predict(X)
        cb_pred = priors + self.cb_model.predict(Pool(X_cb, cat_features=self.cat_features))

        w = self.weights
        ens_pred = w["lightgbm"] * lgb_pred + w["xgboost"] * xgb_pred + w["catboost"] * cb_pred
        return ens_pred, lgb_pred, xgb_pred, cb_pred

    def _half_width_for_maturity(self, years_offered: int, has_lag1: bool) -> tuple[float, str]:
        if years_offered >= 2 and has_lag1:
            return float(self.uncertainty["established_half_width"]), "Established"
        if years_offered >= 1 and has_lag1:
            return float(self.uncertainty["new_1yr_half_width"]), "Newer Program"
        return float(self.uncertainty["cold_start_half_width"]), "Limited History / NQC Fallback"

    def predict_cutoff(self, district: str, course_name: str, university: str) -> dict[str, Any]:
        district_u = district.strip().upper()
        if district_u not in self.lookup["districts"]:
            raise ValueError(f"Invalid Sri Lankan district: {district}")

        row, prior_z, history, cmeta = self._build_feature_row(district_u, course_name, university)
        ens_p, lgb_p, xgb_p, cb_p = self._predict_batch([row], np.array([prior_z], dtype=float))

        pred = float(ens_p[0])
        has_lag1 = pd.notna(row["lag_1_zscore"])
        hw, maturity = self._half_width_for_maturity(int(cmeta["years_offered"]), has_lag1)

        return {
            "target_academic_year": self.lookup["target_academic_year"],
            "district": district_u,
            "province": row["province"],
            "course_name": course_name,
            "university": university,
            "al_stream": cmeta["al_stream"],
            "academic_field": cmeta["academic_field"],
            "is_all_island_merit": bool(cmeta["is_all_island_merit"]),
            "has_aptitude_test": bool(cmeta["has_aptitude_test"]),
            "years_offered": int(cmeta["years_offered"]),
            "maturity_status": maturity,
            "predicted_z_score": round(pred, 4),
            "confidence_80_low": round(pred - hw, 4),
            "confidence_80_high": round(pred + hw, 4),
            "half_width": round(hw, 4),
            "last_observed_z_score": None if not has_lag1 else round(float(row["lag_1_zscore"]), 4),
            "nqc_rate_past_pct": round(float(row["nqc_rate_past"]) * 100.0, 1) if pd.notna(row["nqc_rate_past"]) else 0.0,
            "model_breakdown": {
                "stacking_ensemble": round(pred, 4),
                "lightgbm": round(float(lgb_p[0]), 4),
                "xgboost": round(float(xgb_p[0]), 4),
                "catboost": round(float(cb_p[0]), 4),
            },
            "history": history,
        }

    def find_eligible_courses(
        self,
        district: str,
        student_zscore: float,
        al_stream: str | None = None,
        university: str | None = None,
        include_aptitude: bool = True,
    ) -> dict[str, Any]:
        district_u = district.strip().upper()
        if district_u not in self.lookup["districts"]:
            raise ValueError(f"Invalid Sri Lankan district: {district}")

        rows: list[dict[str, Any]] = []
        priors: list[float] = []
        metas: list[dict[str, Any]] = []

        for meta in self.lookup["active_courses"].values():
            if al_stream and al_stream != "ALL" and meta["al_stream"] != al_stream:
                continue
            if university and university != "ALL" and meta["university"] != university:
                continue
            if not include_aptitude and meta["has_aptitude_test"]:
                continue

            row, prior_z, _, cmeta = self._build_feature_row(district_u, meta["course_name"], meta["university"])
            rows.append(row)
            priors.append(prior_z)
            metas.append(cmeta)

        if not rows:
            return {
                "target_academic_year": self.lookup["target_academic_year"],
                "district": district_u,
                "student_zscore": round(student_zscore, 4),
                "counts": {"safe": 0, "borderline": 0, "competitive": 0},
                "results": [],
            }

        ens_preds, _, _, _ = self._predict_batch(rows, np.array(priors, dtype=float))

        results = []
        counts = {"safe": 0, "borderline": 0, "competitive": 0}
        for i, pred_val in enumerate(ens_preds):
            pred = float(pred_val)
            row = rows[i]
            cmeta = metas[i]
            has_lag1 = pd.notna(row["lag_1_zscore"])
            hw, maturity = self._half_width_for_maturity(int(cmeta["years_offered"]), has_lag1)
            margin = float(student_zscore - pred)

            if margin >= hw * 0.55:
                tier = "Safe"
                counts["safe"] += 1
            elif margin >= -hw * 0.55:
                tier = "Borderline"
                counts["borderline"] += 1
            else:
                tier = "Competitive"
                counts["competitive"] += 1

            results.append(
                {
                    "course_name": cmeta["course_name"],
                    "university": cmeta["university"],
                    "al_stream": cmeta["al_stream"],
                    "academic_field": cmeta["academic_field"],
                    "predicted_z_score": round(pred, 4),
                    "confidence_80_low": round(pred - hw, 4),
                    "confidence_80_high": round(pred + hw, 4),
                    "margin": round(margin, 4),
                    "eligibility": tier,
                    "is_all_island_merit": bool(cmeta["is_all_island_merit"]),
                    "has_aptitude_test": bool(cmeta["has_aptitude_test"]),
                    "maturity_status": maturity,
                    "nqc_rate_past_pct": round(float(row["nqc_rate_past"]) * 100.0, 1) if pd.notna(row["nqc_rate_past"]) else 0.0,
                }
            )

        tier_rank = {"Safe": 0, "Borderline": 1, "Competitive": 2}
        results.sort(key=lambda r: (tier_rank[r["eligibility"]], -r["predicted_z_score"]))

        return {
            "target_academic_year": self.lookup["target_academic_year"],
            "district": district_u,
            "student_zscore": round(student_zscore, 4),
            "counts": counts,
            "results": results,
        }
