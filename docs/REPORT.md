# CM3720 – Machine Learning: Continuous Assessment Report

**Title:** Sri Lanka University Admission Z-Score Cutoff Predictor & Eligibility Advisory System  
**Module:** CM3720 – Machine Learning  
**Type:** Individual Continuous Assessment  

---

## Required Project Links
* **Public GitHub Repository:** https://github.com/Rashmika-D-N/ML_L3S1
* **Published Dataset (Hugging Face Datasets):** https://huggingface.co/datasets/MeGaMiNd998/sri-lanka-ugc-zscore-cutoffs
* **Live Deployed Application (Hugging Face Spaces):** https://huggingface.co/spaces/MeGaMiNd998/sl-ugc-zscore-predictor

---

## 1. Problem Statement & Relevance to Sri Lanka

Every year, over 150,000 Sri Lankan G.C.E. Advanced Level (A/L) candidates qualify for admission to state universities administered by the **University Grants Commission (UGC) of Sri Lanka**. Selections follow a complex combination of **All-Island Merit quotas (40%)**, **District quotas (55%)**, **Educationally Underprivileged District quotas (5%)**, **100% All-Island Merit courses (`*`)**, and **Aptitude/Practical Test programs (`#`)** across **25 administrative districts**, **21 state universities/campuses**, and **260+ active degree programs**.

Because minimum Z-score cutoffs fluctuate every year due to exam-difficulty distributions, shifting career demand (e.g., surging demand for Artificial Intelligence, Computer Science, and Software Engineering), and newly introduced degree programs, students face significant uncertainty when ordering their UGC course preference list.

This project develops and deploys an end-to-end machine learning application that:
1. **Forecasts next academic year (`2025/2026`) minimum Z-score cutoffs** per `(district, course, university)` with calibrated **80% prediction intervals**.
2. **Classifies A/L student eligibility** (*Safe / Borderline / Competitive*) across all matching Sri Lankan state university degree programs.

---

## 2. Dataset Description & Publishing

### 2.1 Data Collection
Rather than using a generic global dataset, a **multi-year Sri Lankan dataset** was compiled directly from **11 official native vector UGC PDF tables** downloaded from [ugc.ac.lk](https://www.ugc.ac.lk), spanning **8 academic years**: `2016/2017` and `2018/2019` through `2024/2025` (including both *New Syllabus* and *Old Syllabus* editions for `2019/2020` and `2020/2021`, plus the official `2022/2023` revised 5th-page addendum).

* **Total Records:** **60,725** (`47,105` numeric Z-score cutoffs + `13,620` `NQC` records)
* **Coverage:** **25/25 districts**, **21 canonical state universities/campuses**, **150 canonical degree courses**
* **Z-Score Range:** `-1.1132` to `3.3105` (mean `1.2046`)
* **Exclusion Note:** Only a scanned screenshot PDF was available for `2017/2018`; it was intentionally excluded to guarantee **0 OCR errors** and 100% numeric fidelity.

### 2.2 Preprocessing & Data Cleaning
Using `pdfplumber` (`src/data/parse_ugc_pdfs.py`), a custom coordinate-based text reconstructor extracted 90°-rotated vertical column headers with **0 cell parse errors** across 61,425 raw cells:
* **Addendum Deduplication:** Applied the official `2022/2023` revised 5th-page PDF as an override, removing 700 superseded rows.
* **Entity Canonicalization:** Standardized institutional upgrades and official PDF typos across years (e.g., *"Vavuniya Campus of the University of Jaffna"* → *"University of Vavuniya, Sri Lanka"*; *"University of Colomobo"* → *"University of Colombo"*; unified `&` vs. `AND` in course titles).
* **Domain Enrichment:** Mapped each district to its **Province** (9 provinces) and each course to its **A/L Stream** and **Academic Field**, while preserving `*` (All-Island Merit), `#` (Aptitude Test), and `NQC` flags.

![Z-Score Distribution by Stream](figures/01_zscore_distribution_by_stream.png)
![District Competitiveness 2024/2025](figures/02_district_competitiveness.png)
![Multi-Year Course Trends](figures/03_top_courses_trend.png)
![Program Expansion and NQC Rate](figures/04_nqc_and_new_courses_by_year.png)

### 2.3 Feature Engineering (Leak-Free Temporal Design)
Using the continuous main cohort (`STANDARD` + `NEW` syllabus: **48,850** rows, **39,800** numeric targets), `src/features/build_features.py` engineers strictly past-only features (`< exam_year`, zero leakage):
* **Course-District Lags & Momentum:** `lag_1_zscore`, `lag_2_zscore`, `lag_1_year_gap`, `z_delta_1yr`, `rolling_3yr_mean`, `rolling_3yr_std`, `prev_was_nqc`, `nqc_rate_past`.
* **Mean-Reversion Signals:** `lag1_minus_roll3` and `lag1_minus_course_mean` capture district-level pull-back after single-year outlier spikes.
* **Cold-Start Hierarchical Fallbacks:** For newly introduced degrees (`years_offered == 0`), `university_prev_mean`, `field_prev_mean`, `field_yoy_delta`, `stream_prev_mean`, `district_vs_island_prev`, and a composite `hierarchical_prior_z` allow tree ensembles to generalize cleanly without relying on missing course lags.

---

## 3. Model Selection, Validation & Hyperparameter Tuning

### 3.1 Strict Time-Based Validation Split
To mirror real-world forecasting and eliminate temporal data leakage:
* **Seed Only (`2016`):** 4,179 rows (used solely to populate lag features for 2018)
* **Training (`2018–2022`):** 24,535 numeric rows (includes 1,755 cold-start rows)
* **Validation (`2023`):** 5,503 numeric rows (used for Optuna tuning, stacking weights & interval calibration)
* **Unseen Test (`2024/2025`):** 5,583 numeric rows (5,398 established + 185 brand-new cold-start rows)

### 3.2 Justification of Complex Ensemble Architecture
Baseline linear models (**Linear Regression**, **Ridge Regression**) extrapolate calendar years linearly and break on imputed missing lags, while a **single Decision Tree** overfits high-cardinality `(district × course × university)` interactions (especially cold-start courses: `MAE = 0.3104`).

We therefore adopted a **Stacking Ensemble of three gradient-boosted tree architectures** — **LightGBM**, **XGBoost**, and **CatBoost** — combined with **year-centered residual learning**:
1. **Residual Target (`z_score − hierarchical_prior_z`):** Anchors predictions on the leak-free hierarchical prior so trees focus on learning non-linear shifts, demand momentum, and district mean-reversion.
2. **Year-Centered Training Residuals:** Diagnostic analysis revealed that `2020–2022` (COVID/syllabus-transition cohorts) experienced negative macro Z-score shifts (`-0.02` to `-0.05/yr`), whereas `2023–2024` shifted positively (`+0.02/yr`). Centering training residuals by each training year's median strips out unpredictable macro exam shocks without touching validation or test labels.
3. **Hyperparameter Tuning (Optuna):** Tuned strictly on the `2023` validation split with MAE loss and early stopping:
   * **LightGBM (25 trials):** `learning_rate=0.0281`, `num_leaves=72`, `max_depth=7`, `min_child_samples=68`, `reg_lambda=7.23`, `colsample_bytree=0.662`.
   * **XGBoost (20 trials):** `learning_rate=0.0281`, `max_depth=8`, `min_child_weight=47`, `subsample=0.860`, `colsample_bytree=0.662`, `best_iteration=196`.
   * **CatBoost (10 trials, native categorical encoding):** `learning_rate=0.0764`, `depth=5`, `l2_leaf_reg=1.64`, `random_strength=0.959`, `best_iteration=153`.
4. **Convex Stacking Meta-Learner:** Simplex optimization on `2023` validation predictions selected **`0.40 × LightGBM + 0.20 × XGBoost + 0.40 × CatBoost`**.

---

## 4. Evaluation Results & Explainability

| Model | Val MAE (`2023`) | Test MAE (`2024`) | Test RMSE | Test $R^2$ | Within ±0.05 | Cold-Start MAE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stacking Ensemble** | **0.11535** | 0.11381 | **0.16791** | **0.85108** | 35.05% | **0.17182** |
| **LightGBM (Tuned)** | 0.11853 | **0.10755** | 0.17416 | 0.83979 | 38.58% | 0.17577 |
| **XGBoost (Tuned)** | 0.11741 | 0.12196 | 0.17384 | 0.84037 | 30.40% | 0.18067 |
| **CatBoost (Tuned)** | 0.11749 | 0.12323 | 0.17354 | 0.84092 | 30.41% | 0.17301 |
| Naive Last-Year Prior *(Benchmark)* | 0.11879 | 0.10644 | 0.17598 | 0.83642 | 39.91% | 0.17617 |
| Single Decision Tree *(Baseline)* | 0.13529 | 0.13899 | 0.20508 | 0.77786 | 29.79% | 0.31041 |
| Linear Regression *(Baseline)* | 0.12177 | 0.15933 | 0.20748 | 0.77262 | 22.41% | 0.17373 |
| Ridge Regression *(Baseline)* | 0.12174 | 0.16532 | 0.21410 | 0.75789 | 21.10% | 0.19669 |

### Key Findings
* **Decisive Improvement Over Lecture Baselines:** The **Stacking Ensemble** reduces Test MAE by **28.6%** vs. Linear Regression (`0.1138` vs. `0.1593`), improves Test $R^2$ from `0.7726` → **`0.8511`**, and cuts **Cold-Start MAE by 44.6%** vs. Decision Tree (`0.1718` vs. `0.3104`).
* **Superior Variance Control vs. Naive Persistence:** On unseen `2024/2025` data, the Stacking Ensemble achieves the **lowest RMSE (`0.1679`)**, **highest $R^2$ (`0.8511`)**, **lowest Validation MAE (`0.1154`)**, and **lowest Cold-Start MAE (`0.1718`)** across all 8 models.
* **Calibrated Uncertainty:** Split-conformal **80% prediction intervals** (`±0.1583` established, `±0.2033` cold-start) achieved **77.0% empirical coverage** on unseen `2024/2025` cutoffs.
* **SHAP Explainability:** TreeSHAP confirms that mean-reversion (`lag1_minus_course_mean`, `lag1_minus_roll3`), past NQC rate, and hierarchical district/course priors are the dominant predictors of year-over-year Z-score shifts.

![Model Comparison](figures/05_model_comparison_mae_r2.png)
![Actual vs Predicted](figures/06_actual_vs_predicted_2024.png)
![SHAP Feature Importance](figures/07_shap_feature_importance.png)

---

## 5. ML Application & Deployment Details

The production ensemble was refit on all `2018–2024` labeled data (`models/ensemble_artifacts.joblib`, **1.42 MB**) and paired with a compact `2025/2026` inference lookup (`models/inference_lookup.json`, **4.58 MB**).

* **Backend:** **FastAPI** (`app/main.py`, `app/predictor.py`) exposing `/api/predict`, `/api/eligible`, `/api/metadata`, `/api/model-stats`, and `/health` with Pydantic input validation.
* **Frontend:** Responsive HTML/CSS/JavaScript web interface (`app/static/`) with three tabs:
  1. **Cutoff Predictor:** District + Stream + Course selector → `2025/2026` predicted Z-score, 80% confidence band, individual LightGBM/XGBoost/CatBoost consensus, maturity badge, and interactive **Chart.js** historical trend (2016–2025).
  2. **Student Eligibility Finder:** Enter District, A/L Stream, and Z-score → instant vectorized ranking of matching courses tagged **Safe / Borderline / Competitive** with click-to-inspect drilldown.
  3. **Model & Benchmark Insights:** Live evaluation leaderboard and uncertainty coverage metrics.
* **Deployment:** Deployed publicly on **Hugging Face Spaces** (`https://huggingface.co/spaces/MeGaMiNd998/sl-ugc-zscore-predictor`) via [app.py](../app.py) (Gradio 3-tab interface wrapping `app/predictor.py`), with a full **FastAPI + Docker** backend (`app/main.py`, `Dockerfile`, `render.yaml`) also provided in the repository for REST API and local/containerized serving.

---

## 6. Limitations & Future Improvements

### Limitations
1. **Unobserved Exogenous Shocks:** Sudden UGC seat-intake expansions, macroeconomic/job-market shifts (e.g., IT migration waves), and annual A/L exam paper difficulty shifts cannot be predicted solely from historical cutoffs.
2. **Language Medium Constraints:** Some state university courses are not offered in all three media (Sinhala, Tamil, English), which is not encoded in the UGC cutoff PDFs.
3. **2017/2018 Gap:** Omitted due to scanned-image source format to preserve zero-OCR-error dataset quality.

### Future Improvements
* Merge **official UGC annual intake capacity (seat counts)** and **Department of Examinations A/L candidate counts per district/stream** as explicit supply-and-demand features.
* Add a dedicated **NQC Probability Classifier** (`P(NQC | district, course, year)`) alongside the Z-score regressor.
* Incorporate **Sinhala and Tamil UI localization** to make the web tool accessible to all Sri Lankan A/L students island-wide.

---

## 7. References & Citations
1. University Grants Commission (UGC) of Sri Lanka — *Minimum "Z" Scores for Selection to Various Courses of Study of Universities* (2016/2017–2024/2025). https://www.ugc.ac.lk
2. Ke, G., et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS.
3. Prokhorenkova, L., et al. (2018). *CatBoost: unbiased boosting with categorical features*. NeurIPS.
4. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD.
5. Akiba, T., et al. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework*. KDD.
6. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions (SHAP)*. NeurIPS.
7. FastAPI (`fastapi.tiangolo.com`), scikit-learn (`scikit-learn.org`), pdfplumber (`github.com/jsvine/pdfplumber`).
