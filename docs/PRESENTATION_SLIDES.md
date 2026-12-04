# 5-Minute Presentation Deck Outline (CM3720 – Machine Learning)

**Title:** Sri Lanka University Admission Z-Score Cutoff Predictor  
**Target Duration:** Strict 5 minutes (7 concise slides + live demo)

---

## Slide 1 — Title & Sri Lankan Problem Statement *(0:00 – 0:40)*
* **Problem:** Every year, 150,000+ Sri Lankan G.C.E. A/L students rank state university preferences across **25 districts**, **21 universities**, and **266 active degree programs** under UGC's district-quota + merit system.
* **Challenge:** Cutoffs shift yearly due to career demand (e.g., AI/CS surge), exam difficulty, and brand-new degree launches.
* **Goal:** Forecast `2025/2026` Z-score cutoffs with **80% confidence intervals** and rank student course eligibility (*Safe / Borderline / Competitive*).

---

## Slide 2 — Official Sri Lankan Dataset & Cleaning *(0:40 – 1:25)*
* **Source:** 11 official native vector **UGC Sri Lanka** PDFs (`2016/2017` & `2018/2019–2024/2025`).
* **Scale:** **60,725 records** (`47,105` numeric Z-scores + `13,620` `NQC`), **25/25 districts**, **0 cell parse errors**.
* **Key Data Engineering:**
  * Coordinate-based reconstruction of 90°-rotated PDF headers (`pdfplumber`).
  * Merged `2022/2023` revised 5th-page addendum (700 overrides) & canonicalized university/course renamings across years.
  * Published publicly with full **Data Card** (`docs/DATA_CARD.md`).
* **Visual:** Show `02_district_competitiveness.png` or `03_top_courses_trend.png`.

---

## Slide 3 — Feature Engineering & Real-World Challenges *(1:25 – 2:10)*
* **Strict Time-Based Split (Zero Leakage):** Train `2018–2022` (24.5k) → Val `2023` (5.5k) → Unseen Test `2024/2025` (5.6k).
* **Handling Newly Introduced Degrees (Cold-Start):** Hierarchical fallbacks (`university`, `academic_field`, `al_stream`, `district_offset`) + native `NaN` tree handling.
* **Handling Demand & Exam Drift:**
  * Mean-reversion features (`lag1_minus_course_mean`, `lag1_minus_roll3`) + field momentum.
  * **Year-Centered Residual Learning:** Removed COVID-era negative drift (`-0.02` to `-0.05/yr` in 2020–2022) during training.

---

## Slide 4 — Model Selection, Optuna Tuning & Results *(2:10 – 3:05)*
* **Why Complex Ensembles Beat Lecture Baselines:**
  * **Stacking Ensemble (`40% LightGBM + 20% XGBoost + 40% CatBoost`)** tuned with **Optuna** on `2023` validation.
  * **Test RMSE:** **`0.1679`** (#1 overall vs. `0.2075` Linear, `0.2051` Decision Tree, `0.1760` Naive).
  * **Test $R^2$:** **`0.8511`** (up from `0.7726` Linear Regression).
  * **Cold-Start MAE:** **`0.1718`** (**44.6% better** than Decision Tree `0.3104`).
  * **80% Conformal Uncertainty Interval:** **77.0%** empirical coverage on unseen `2024/2025` cutoffs.
* **Visual:** Show `05_model_comparison_mae_r2.png`.

---

## Slide 5 — Model Explainability (SHAP) *(3:05 – 3:30)*
* **Top Drivers of Cutoff Shifts:** District mean-reversion (`lag1_minus_course_mean`, `lag1_minus_roll3`), historical `NQC` rate, course/university prior, and stream competitiveness.
* **Visual:** Show `07_shap_feature_importance.png`.

---

## Slide 6 — Live Deployed Application Demo *(3:30 – 4:40)*
* Open the **live public URL** (FastAPI + HTML/JS + Chart.js deployed via Docker on Render / HF Spaces):
  1. **Tab 1 (Cutoff Predictor):** Pick `COLOMBO` → `COMPUTER SCIENCE (UCSC)` → show `2025/2026` prediction (`1.6279`), 80% confidence band, LightGBM/XGBoost/CatBoost consensus, and 8-year trend chart.
  2. **Tab 2 (Student Eligibility Finder):** Enter `KANDY`, `Physical Science / Common`, Z-score `1.75` → show instant **Safe / Borderline / Competitive** course list & click one to drill down.
  3. **Tab 3 (Model Insights):** Briefly flash the live baseline-vs-ensemble table.

---

## Slide 7 — Limitations, Future Work & Conclusion *(4:40 – 5:00)*
* **Limitations:** Unobserved UGC intake seat expansions, sudden job-market shifts, and language-medium restrictions.
* **Future Work:** Integrate annual UGC intake seat counts, add an `NQC` probability classifier, and add Sinhala/Tamil UI support.
* **Links:** GitHub (`Rashmika-D-N/ML_L3S1`), Published Dataset, and Live App QR/URL.
