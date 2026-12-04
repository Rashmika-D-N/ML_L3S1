# Sri Lanka University Admission Z-Score Cutoff Predictor

**CM3720 – Machine Learning Continuous Assessment**

An end-to-end machine learning application built on official **University Grants Commission (UGC) of Sri Lanka** multi-year Z-score cutoff tables (**2016/2017 – 2024/2025**). The system forecasts upcoming **2025/2026** minimum Z-score cutoffs across all **25 districts**, **21 state universities**, and **266 active degree programs**, and helps G.C.E. A/L students classify course eligibility (*Safe / Borderline / Competitive*) with calibrated 80% confidence intervals.

---

## Links

* **GitHub Repository:** https://github.com/Rashmika-D-N/ML_L3S1
* **Published Dataset:** *(Add your Kaggle / Hugging Face Datasets URL once uploaded — CSV & Data Card ready in `data/processed/ugc_zscores_sri_lanka.csv` and `docs/DATA_CARD.md`)*
* **Live Deployed Application:** *(Add your Render / Hugging Face Spaces live URL once deployed)*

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
| **LightGBM (Optuna Tuned)** | 0.11853 | **0.10755** | 0.17416 | 0.83979 | 0.17577 |
| **XGBoost (Optuna Tuned)** | 0.11741 | 0.12196 | 0.17384 | 0.84037 | 0.18067 |
| **CatBoost (Optuna Tuned)** | 0.11749 | 0.12323 | 0.17354 | 0.84092 | 0.17301 |
| Naive Last-Year Prior *(Domain Benchmark)* | 0.11879 | 0.10644 | 0.17598 | 0.83642 | 0.17617 |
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
├── app/                   # FastAPI backend & interactive HTML/CSS/JS frontend
│   ├── main.py            # REST API (/api/predict, /api/eligible, /api/metadata, /api/model-stats)
│   ├── predictor.py       # Stacking ensemble inference engine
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

### Option B: Hugging Face Spaces (Docker)
1. Create a new **Space** on [huggingface.co/spaces](https://huggingface.co/spaces) with SDK = **Docker**.
2. Push this repo (or link GitHub) — the `Dockerfile` already exposes port `7860` expected by HF Spaces.
