# Sri Lanka University Admission Z-Score Cutoff Predictor

**CM3720 – Machine Learning Continuous Assessment**

An end-to-end machine learning application built on official **University Grants Commission (UGC) of Sri Lanka** multi-year Z-score cutoff tables. The system predicts upcoming academic year minimum Z-score cutoffs per district, university, and degree program, and helps G.C.E. A/L students evaluate their admission eligibility (*Safe / Borderline / Competitive*) with uncertainty margins.

---

## Links

* **GitHub Repository:** https://github.com/Rashmika-D-N/ML_L3S1
* **Published Dataset:** *(To be added upon dataset publication on Kaggle / Hugging Face Datasets)*
* **Live Deployed Application:** *(To be added upon deployment)*

---

## Problem Statement & Sri Lankan Relevance

Every year, hundreds of thousands of Sri Lankan G.C.E. Advanced Level (A/L) students apply for state university admissions through the UGC district-quota and all-island merit system. Because cutoffs vary widely across **25 districts**, **15+ state universities**, and **250+ degree programs**—and shift each year due to applicant demand and newly introduced courses—students often struggle to rank their course preferences effectively.

This project uses multi-year official UGC Z-score records to:
1. **Predict next-year Z-score cutoffs** with expected confidence ranges (handling both established courses and newly introduced courses via hierarchical features).
2. **Recommend & classify university courses** for a student's district, stream, and Z-score.

---

## Project Structure

```text
├── app/                   # FastAPI backend & web frontend
│   └── static/            # HTML, CSS, JS frontend assets
├── data/
│   ├── raw/               # Official UGC Z-score cutoff PDFs (by academic year)
│   └── processed/         # Cleaned, merged multi-year CSV dataset
├── docs/                  # Data card & documentation
├── models/                # Trained model artifacts & metadata
├── notebooks/             # Exploratory Data Analysis (EDA)
├── src/
│   ├── data/              # PDF extraction & dataset compilation scripts
│   ├── features/          # Leak-free temporal & hierarchical feature engineering
│   └── models/            # Baselines, ensemble training, tuning & evaluation
├── requirements.txt
└── README.md
```

---

## Modeling Approach

* **Validation Strategy:** Strict time-based split (training on earlier academic years and evaluating on the latest unseen academic year to avoid temporal leakage).
* **Baselines:** Linear Regression, Ridge Regression, and single Decision Tree Regressor.
* **Complex Models:** CatBoost, LightGBM, and a Stacking Ensemble with hyperparameter tuning.
* **Cold-Start & Drift Mitigation:** Hierarchical aggregations (university, field, stream, district) with native missing-value handling for newly introduced courses, plus trend/momentum features and prediction intervals.

---

## Setup & Run Instructions

### 1. Clone the repository
```bash
git clone https://github.com/Rashmika-D-N/ML_L3S1.git
cd ML_L3S1
```

### 2. Create a virtual environment & install dependencies
```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Build dataset & train models *(coming in next commits)*
```bash
# Step 1: Parse official UGC PDFs in data/raw/
python -m src.data.parse_ugc_pdfs

# Step 2: Train baselines and ensemble models
python -m src.models.train
```

### 4. Run the FastAPI application locally
```bash
uvicorn app.main:app --reload
```
Then open `http://127.0.0.1:8000` in your browser.
