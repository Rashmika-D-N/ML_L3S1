"""Generate a clean 7-slide 16:9 PDF presentation deck for the 5-minute CM3720 presentation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

FIG_DIR = Path("docs/figures")
OUT_PDF = Path("docs/CM3720_Presentation_Slides.pdf")

BG = "#0f172a"
CARD = "#1e293b"
ACCENT = "#38bdf8"
GOLD = "#f59e0b"
TEXT = "#f1f5f9"
MUTED = "#94a3b8"


def new_slide(title: str, subtitle: str = "", page_num: int = 1) -> plt.Figure:
    fig = plt.figure(figsize=(13.33, 7.5), facecolor=BG)
    fig.text(0.05, 0.91, title, color=TEXT, fontsize=23, fontweight="bold", va="top")
    if subtitle:
        fig.text(0.05, 0.845, subtitle, color=ACCENT, fontsize=12.5, va="top")
    # Top accent bar & footer
    ax_line = fig.add_axes([0.05, 0.815, 0.90, 0.003], facecolor=ACCENT)
    ax_line.set_xticks([])
    ax_line.set_yticks([])
    for sp in ax_line.spines.values():
        sp.set_visible(False)
    fig.text(0.05, 0.03, "CM3720 – Machine Learning | Sri Lanka UGC Z-Score Cutoff Predictor", color=MUTED, fontsize=9.5)
    fig.text(0.95, 0.03, f"{page_num} / 7", color=MUTED, fontsize=9.5, ha="right")
    return fig


def add_bullets(fig: plt.Figure, items: list[str], x: float = 0.05, y_start: float = 0.76, step: float = 0.095, fontsize: float = 13.5) -> None:
    y = y_start
    for item in items:
        fig.text(x, y, f"•  {item}", color=TEXT, fontsize=fontsize, va="top", wrap=True)
        y -= step


def add_image(fig: plt.Figure, img_path: Path, rect: list[float]) -> None:
    if not img_path.exists():
        return
    ax = fig.add_axes(rect, facecolor="#ffffff")
    ax.imshow(mpimg.imread(img_path))
    ax.axis("off")


def build_pdf() -> None:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(OUT_PDF) as pdf:
        # Slide 1: Title & Problem Statement
        fig = plt.figure(figsize=(13.33, 7.5), facecolor=BG)
        fig.text(0.06, 0.82, "CM3720 – MACHINE LEARNING | CONTINUOUS ASSESSMENT", color=ACCENT, fontsize=12, fontweight="bold")
        fig.text(0.06, 0.73, "Sri Lanka University Admission\nZ-Score Cutoff Predictor", color=TEXT, fontsize=36, fontweight="bold", va="top")
        fig.text(
            0.06,
            0.47,
            "Forecasting 2025/2026 UGC Minimum Z-Score Cutoffs & Student Course Eligibility\n"
            "Across 25 Districts, 21 State Universities, and 266 Active Degree Programs",
            color="#cbd5e1",
            fontsize=15,
            va="top",
        )
        fig.text(
            0.06,
            0.30,
            "• Problem: 150,000+ Sri Lankan G.C.E. A/L qualifiers face shifting cutoffs every year due to\n"
            "   district quotas, career demand (e.g., AI/CS surge), and newly introduced degrees.\n"
            "• Solution: Stacking Ensemble (LightGBM + XGBoost + CatBoost) with calibrated 80% uncertainty\n"
            "   intervals, deployed publicly via FastAPI + Docker.",
            color=TEXT,
            fontsize=13,
            va="top",
            linespacing=1.6,
        )
        fig.text(
            0.06,
            0.13,
            "GitHub:  https://github.com/Rashmika-D-N/ML_L3S1\n"
            "Dataset: https://huggingface.co/datasets/MeGaMiNd998/sri-lanka-ugc-zscore-cutoffs\n"
            "Live App: https://huggingface.co/spaces/MeGaMiNd998/sl-ugc-zscore-predictor",
            color=GOLD,
            fontsize=11,
            fontweight="bold",
            linespacing=1.45,
        )
        fig.text(0.94, 0.07, "1 / 7", color=MUTED, fontsize=10, ha="right")
        pdf.savefig(fig, facecolor=BG)
        plt.close(fig)

        # Slide 2: Official Sri Lankan Dataset & Preprocessing
        fig = new_slide("Official Sri Lankan Dataset & Preprocessing", "Compiled directly from 11 official UGC PDFs (2016/2017 – 2024/2025)", 2)
        add_bullets(
            fig,
            [
                "Source: Official UGC Sri Lanka annual Minimum Z-Score tables\n   (8 academic years; New & Old Syllabus cohorts preserved).",
                "Scale: 60,725 records (47,105 numeric + 13,620 NQC),\n   25/25 districts, 21 universities, 150 canonical courses.",
                "Extraction: Coordinate-based 90°-rotated header parser\n   (pdfplumber) achieving 0 cell parse errors.",
                "Cleaning: Merged 2022/2023 revised 5th-page addendum,\n   standardized renamed campuses (e.g., Vavuniya) & typos.",
                "Published publicly with full Data Card (docs/DATA_CARD.md).",
            ],
            x=0.05,
            y_start=0.76,
            step=0.13,
            fontsize=12.2,
        )
        add_image(fig, FIG_DIR / "02_district_competitiveness.png", [0.51, 0.14, 0.45, 0.63])
        pdf.savefig(fig, facecolor=BG)
        plt.close(fig)

        # Slide 3: Feature Engineering, Cold-Start & Drift Handling
        fig = new_slide("Feature Engineering & Real-World Challenges", "Strict time-based validation (Train 2018–2022 | Val 2023 | Test 2024/2025)", 3)
        add_bullets(
            fig,
            [
                "Zero Temporal Leakage: Every lag, rolling mean/std, and\n   aggregate feature for year t uses strictly years < t.",
                "Cold-Start (Brand-New Degrees): Hierarchical priors\n   (university, academic field, A/L stream, district offset)\n   + native NaN handling in tree ensembles.",
                "Demand & Mean-Reversion Signals: lag1_minus_course_mean,\n   lag1_minus_roll3, field YoY shift, and past NQC rate.",
                "Year-Centered Residual Learning: Strips out COVID-era\n   macro Z-score shifts (-0.02 to -0.05/yr in 2020–2022)\n   so models learn generalizable structural patterns.",
            ],
            x=0.05,
            y_start=0.76,
            step=0.16,
            fontsize=12.2,
        )
        add_image(fig, FIG_DIR / "03_top_courses_trend.png", [0.52, 0.17, 0.44, 0.58])
        pdf.savefig(fig, facecolor=BG)
        plt.close(fig)

        # Slide 4: Model Tuning & Benchmark Results
        fig = new_slide("Complex Ensemble Tuning & Evaluation Results", "Optuna-tuned LightGBM + XGBoost + CatBoost vs. Lecture Baselines (2024/2025 Test)", 4)
        add_bullets(
            fig,
            [
                "Stacking Meta-Ensemble: 40% LightGBM + 20% XGBoost\n   + 40% CatBoost (tuned via Optuna on 2023 validation).",
                "Test RMSE: 0.1679 (#1 overall vs. 0.2075 Linear,\n   0.2051 Decision Tree, 0.1760 Naive Prior).",
                "Test R²: 0.8511 (up from 0.7726 Linear Regression).",
                "Cold-Start MAE: 0.1718 (44.6% better than Decision Tree).",
                "80% Conformal Uncertainty Intervals: 77.0% empirical\n   coverage on unseen 2024/2025 cutoffs.",
            ],
            x=0.05,
            y_start=0.76,
            step=0.13,
            fontsize=12.2,
        )
        add_image(fig, FIG_DIR / "05_model_comparison_mae_r2.png", [0.50, 0.18, 0.46, 0.56])
        pdf.savefig(fig, facecolor=BG)
        plt.close(fig)

        # Slide 5: Explainability (SHAP) & Residual Diagnostics
        fig = new_slide("Model Explainability (SHAP) & Error Analysis", "Understanding what drives Sri Lankan Z-score cutoff movements", 5)
        add_image(fig, FIG_DIR / "07_shap_feature_importance.png", [0.05, 0.14, 0.44, 0.62])
        add_image(fig, FIG_DIR / "06_actual_vs_predicted_2024.png", [0.51, 0.14, 0.45, 0.62])
        pdf.savefig(fig, facecolor=BG)
        plt.close(fig)

        # Slide 6: Live Deployed Application Demo
        fig = new_slide("Live Deployed ML Application (Hugging Face Spaces)", "Publicly deployed at huggingface.co/spaces/MeGaMiNd998/sl-ugc-zscore-predictor", 6)
        add_bullets(
            fig,
            [
                "Tab 1 — Course Cutoff Predictor:\n   Pick any of 25 districts + 266 active programs → instant 2025/2026 predicted Z-score,\n   80% expected range, LightGBM/XGBoost/CatBoost consensus, and Chart.js 8-year trend.",
                "Tab 2 — Student Eligibility Finder:\n   Enter District + A/L Stream + your Z-Score → vectorized ranking of matching courses\n   tagged Safe / Borderline / Competitive with click-to-inspect drilldown.",
                "Tab 3 — Model & Benchmark Insights:\n   Displays live evaluation metrics comparing baselines vs. the Stacking Ensemble.",
                "Live Demo Walkthrough: Colombo → CS (UCSC) & AI (Moratuwa), then Kandy (Z = 1.75).",
            ],
            x=0.06,
            y_start=0.75,
            step=0.165,
            fontsize=13,
        )
        pdf.savefig(fig, facecolor=BG)
        plt.close(fig)

        # Slide 7: Limitations, Future Work & Conclusion
        fig = new_slide("Limitations, Future Improvements & Conclusion", "Honest reflection & next steps for Sri Lankan higher education analytics", 7)
        add_bullets(
            fig,
            [
                "Limitations:\n   • Unobserved UGC seat-intake expansions & sudden job-market shifts.\n   • Language-medium availability (Sinhala/Tamil/English) not listed in UGC PDFs.",
                "Future Improvements:\n   • Merge annual UGC intake seat counts & A/L candidate counts per district/stream.\n   • Add a dedicated NQC probability classifier + Sinhala/Tamil UI localization.",
                "Conclusion:\n   • Built an end-to-end, leak-free Sri Lankan ML system (60,725 UGC records)\n   • Stacking Ensemble achieves R² = 0.8511 & lowest RMSE / Cold-Start MAE.\n   • Deployed publicly as an interactive FastAPI web tool for Sri Lankan A/L students.",
            ],
            x=0.06,
            y_start=0.75,
            step=0.21,
            fontsize=13,
        )
        pdf.savefig(fig, facecolor=BG)
        plt.close(fig)

    print(f"Generated 7-slide presentation PDF: {OUT_PDF}")


if __name__ == "__main__":
    build_pdf()
