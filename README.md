# Sri Lanka University Admission Z-Score Cutoff Predictor

**CM3720 – Machine Learning Continuous Assessment**

This application uses official **University Grants Commission (UGC) of Sri Lanka** cutoff tables through **2024/2025** to forecast minimum Z-scores for the **2025/2026** admission intake. The forecast catalogue covers **25 districts** and **266 course–university combinations**. Students can explore forecast ranges and shortlist degrees by subject requirements and interests.

---

## Links

* **GitHub Repository:** https://github.com/Rashmika-D-N/ML_L3S1
* **Published Dataset (Hugging Face Datasets):** https://huggingface.co/datasets/MeGaMiNd998/sri-lanka-ugc-zscore-cutoffs
* **Live Deployed Application (Hugging Face Spaces):** https://huggingface.co/spaces/MeGaMiNd998/sl-ugc-zscore-predictor

---

## Application features

* **Course Cutoff Predictor** shows the predicted cutoff, 80% target prediction interval and historical trend for a district and degree.
* **Student Eligibility Finder** compares a student's Z-score with forecast cutoffs for courses matching their filters.
* **Find Degrees for Me** ranks options by field of interest, verified A/L requirements and predicted cutoff. Within equally matched options, the highest cutoff at or below the student's score comes first, followed by the closest stretch options. The app checks A/L requirements for 69 course–university combinations and flags the remaining combinations for verification.
* **Model & Benchmark Insights** shows the held-out results and empirical interval coverage.

Use the [UGC admissions handbook](https://www.ugc.ac.lk/downloads/admissions/Handbook_2025_26/student_handbook_english.pdf) to confirm official course requirements and any additional checks.

---

## Dataset Summary

* **Source:** Official UGC Sri Lanka annual Minimum "Z" Score Cutoff PDFs ([ugc.ac.lk](https://www.ugc.ac.lk))
* **Total Extracted Records:** **60,725** (`47,105` numeric Z-scores + `13,620` `NQC` rows) with **0 cell parse errors**
* **Coverage:** **8 academic years** (`2016/2017` and `2018/2019–2024/2025`, including New & Old Syllabus editions for 2019/2020 & 2020/2021), **25 districts**, **21 universities/campuses**, **150 canonical degree courses**
* Full schema, cleaning rules, and limitations are documented in [docs/DATA_CARD.md](docs/DATA_CARD.md).

---

## Model Evaluation (Strict Time-Based Split)

* **Train:** `2018–2022` (24,535 numeric rows; `2016` used strictly as lag seed)
* **Validation (Optuna Hyperparameter Tuning & Stacking):** `2023` (5,503 rows)
* **Unseen Test:** `2024/2025` (5,583 rows, including 185 brand-new cold-start degree rows)

| Model | Val MAE (2023) | Test MAE (2024) | Test RMSE | Test $R^2$ | Cold-Start MAE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Stacking Ensemble (40% LGBM + 20% XGB + 40% CatBoost)** | **0.11535** | 0.11381 | **0.16791** | **0.85108** | **0.17182** |
| **LightGBM (Optuna Tuned)** | 0.11853 | 0.10755 | 0.17416 | 0.83979 | 0.17577 |
| **XGBoost (Optuna Tuned)** | 0.11741 | 0.12196 | 0.17384 | 0.84037 | 0.18067 |
| **CatBoost (Optuna Tuned)** | 0.11749 | 0.12323 | 0.17354 | 0.84092 | 0.17301 |
| Historical cutoff prior *(Domain Benchmark)* | 0.11879 | **0.10644** | 0.17598 | 0.83642 | 0.17617 |
| Single Decision Tree *(Baseline)* | 0.13529 | 0.13899 | 0.20508 | 0.77786 | 0.31041 |
| Linear Regression *(Baseline)* | 0.12177 | 0.15933 | 0.20748 | 0.77262 | 0.17373 |
| Ridge Regression *(Baseline)* | 0.12174 | 0.16532 | 0.21410 | 0.75789 | 0.19669 |

### Key Modeling Innovations
* **Year-Centered Residual Learning:** Removes unpredictable year-wide macro A/L exam-difficulty shocks (such as 2020–2022 COVID-era negative drift of `-0.02` to `-0.05/yr`) during training so the ensemble learns generalizable course, district, and mean-reversion dynamics.
* **Cold-Start Handling:** Hierarchical fallbacks (`university`, `academic_field`, `al_stream`, `district`) + native `NaN` handling reduce Cold-Start MAE by **44.6%** vs. the Decision Tree baseline (`0.1718` vs `0.3104`).
* **Calibrated Uncertainty:** Split-conformal **80% prediction intervals** stratified by course maturity achieved **77.0%** empirical coverage on unseen `2024/2025` cutoffs.

---

## Project Structure

```text
├── app.py                 # Gradio interface for Hugging Face Spaces
├── app/                   # FastAPI backend & interactive HTML/CSS/JS frontend
│   ├── main.py            # REST API for forecasts, eligibility, recommendations and model statistics
│   ├── predictor.py       # Stacking ensemble inference engine
│   ├── recommendations.py # Interest-based ranking using forecast cutoffs
│   ├── handbook_rules.py  # Verified A/L requirements from the 2025/26 UGC handbook
│   └── static/            # Responsive web UI with Chart.js trend visualizations
├── data/
│   ├── raw/               # Official UGC PDFs (ignored in Git; parser reads from here)
│   └── processed/         # ugc_zscores_sri_lanka.csv & ugc_modeling_features.csv
├── docs/
│   ├── DATA_CARD.md       # Complete dataset documentation
│   └── figures/           # 7 EDA, model comparison, and SHAP explainability charts
├── models/                # Trained ensemble artifacts, inference lookup & metrics JSON
├── src/
│   ├── data/              # parse_ugc_pdfs.py & eda.py
│   ├── features/          # build_features.py (leak-free temporal & hierarchical features)
│   └── models/            # common.py, train_baselines.py & train_ensemble.py
├── Dockerfile             # Container image for Render / Hugging Face Spaces
├── render.yaml            # One-click Render Blueprint deployment config
├── requirements.txt       # Full training + EDA + app dependencies
├── requirements-app.txt   # Slim runtime dependencies for fast cloud deployment
├── requirements-hf.txt    # Runtime dependencies for the Gradio interface
└── README.md
```

---

## Setup & Run Locally

```bash
git clone https://github.com/Rashmika-D-N/ML_L3S1.git
cd ML_L3S1
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### Reproduce Pipeline (Optional — trained artifacts are already in `models/`)
```bash
python -m src.data.parse_ugc_pdfs     # Parse official UGC PDFs in data/raw/
python -m src.features.build_features # Build leak-free feature table
python -m src.data.eda                # Generate EDA figures in docs/figures/
python -m src.models.train_baselines  # Train & evaluate lecture baselines
python -m src.models.train_ensemble   # Tune LightGBM/XGBoost/CatBoost + Stacking + SHAP
```

### Run the Web Application Locally
```bash
uvicorn app.main:app --reload
```
Open `http://127.0.0.1:8000` (interactive API docs at `http://127.0.0.1:8000/docs`).

---

## Deploying Publicly (Render or Hugging Face Spaces)

### Option A: Render (Recommended — Free Tier via GitHub)
1. Go to [render.com](https://render.com) → **New +** → **Blueprint** (or **Web Service**).
2. Connect your GitHub repo `Rashmika-D-N/ML_L3S1`.
3. Render automatically detects `render.yaml` and `Dockerfile`, builds the slim container, and exposes your public HTTPS link!

### Option B: Hugging Face Spaces (Gradio)

The [public Space](https://huggingface.co/spaces/MeGaMiNd998/sl-ugc-zscore-predictor) runs `app.py` with the `app/` package and saved files in `models/`. The regular prediction and shortlist buttons run on CPU. The Space registers a separate ZeroGPU diagnostic callback when deployed on ZeroGPU hardware.
