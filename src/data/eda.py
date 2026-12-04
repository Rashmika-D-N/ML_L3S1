"""Generate Exploratory Data Analysis (EDA) summary figures for the report and presentation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

FEAT_CSV = Path("data/processed/ugc_modeling_features.csv")
FIG_DIR = Path("docs/figures")


def run_eda() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    df = pd.read_csv(FEAT_CSV)
    num_df = df[df["z_score"].notna()].copy()

    # 1. Z-Score Distribution by A/L Stream
    plt.figure(figsize=(10, 5.5))
    order = num_df.groupby("al_stream")["z_score"].median().sort_values(ascending=False).index
    sns.boxplot(data=num_df, x="al_stream", y="z_score", order=order, palette="viridis")
    plt.title("UGC Minimum Z-Score Cutoff Distribution by A/L Stream (2016–2024)", fontsize=13, fontweight="bold")
    plt.xlabel("A/L Stream")
    plt.ylabel("Minimum Z-Score Cutoff")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_zscore_distribution_by_stream.png", dpi=180)
    plt.close()

    # 2. District Competitiveness (Mean Z-score & NQC Rate in 2024/2025)
    df_24 = df[df["exam_year"] == 2024]
    dist_stats = (
        df_24.groupby("district")
        .agg(mean_z=("z_score", "mean"), nqc_pct=("is_nqc", lambda s: 100 * s.mean()))
        .sort_values("mean_z", ascending=True)
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharey=True)
    axes[0].barh(dist_stats.index, dist_stats["mean_z"], color="#2b6cb0")
    axes[0].set_title("Mean Z-Score Cutoff (2024/2025)", fontweight="bold")
    axes[0].set_xlabel("Mean Minimum Z-Score")

    axes[1].barh(dist_stats.index, dist_stats["nqc_pct"], color="#dd6b20")
    axes[1].set_title("NQC Rate (%) by District (2024/2025)", fontweight="bold")
    axes[1].set_xlabel("Percentage of Courses Marked NQC (%)")

    fig.suptitle("Sri Lanka District-Wise University Admission Competitiveness (2024/2025)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_district_competitiveness.png", dpi=180)
    plt.close()

    # 3. Multi-Year Trend of Iconic Sri Lankan Courses (Colombo District)
    iconic = [
        ("MEDICINE", "University of Colombo", "Medicine (Colombo)"),
        ("ENGINEERING", "University of Moratuwa", "Engineering (Moratuwa)"),
        ("COMPUTER SCIENCE", "University of Colombo School of Computing", "CS (UCSC)"),
        ("ARTIFICIAL INTELLIGENCE", "University of Moratuwa", "AI (Moratuwa)"),
        ("LAW", "University of Colombo", "Law (Colombo)"),
        ("MANAGEMENT", "University of Colombo", "Management (Colombo)"),
    ]
    plt.figure(figsize=(10.5, 5.5))
    colombo = num_df[num_df["district"] == "COLOMBO"]
    for cname, uni, label in iconic:
        sub = colombo[(colombo["course_name"] == cname) & (colombo["university"] == uni)].sort_values("exam_year")
        if not sub.empty:
            plt.plot(sub["exam_year"], sub["z_score"], marker="o", linewidth=2.2, label=label)
    plt.title("Multi-Year Minimum Z-Score Trends — Colombo District (2016–2024)", fontsize=13, fontweight="bold")
    plt.xlabel("G.C.E. A/L Examination Year")
    plt.ylabel("Minimum Z-Score Cutoff")
    plt.legend(loc="best", frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_top_courses_trend.png", dpi=180)
    plt.close()

    # 4. Growth in State University Course-University Offerings & NQC Rate Over Time
    yr_stats = (
        df.groupby("exam_year")
        .agg(
            course_uni_pairs=("course_name", lambda s: len(s) // 25),
            nqc_pct=("is_nqc", lambda s: 100 * s.mean()),
        )
        .reset_index()
    )
    fig, ax1 = plt.subplots(figsize=(9.5, 5))
    bars = ax1.bar(yr_stats["exam_year"].astype(str), yr_stats["course_uni_pairs"], color="#3182ce", alpha=0.85, label="Course-University Offerings")
    ax1.set_ylabel("Number of Course-University Programs", color="#2b6cb0", fontweight="bold")
    ax1.set_xlabel("G.C.E. A/L Examination Year")
    for b in bars:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, f"{int(b.get_height())}", ha="center", va="bottom", fontsize=9)

    ax2 = ax1.twinx()
    ax2.plot(yr_stats["exam_year"].astype(str), yr_stats["nqc_pct"], color="#e53e3e", marker="s", linewidth=2.2, label="NQC Rate (%)")
    ax2.set_ylabel("NQC Rate (%)", color="#e53e3e", fontweight="bold")
    ax2.set_ylim(0, 35)

    plt.title("Expansion of Sri Lankan State University Programs & NQC Rates (2016–2024)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    plt.savefig(FIG_DIR / "04_nqc_and_new_courses_by_year.png", dpi=180)
    plt.close()

    print(f"Saved 4 EDA figures to: {FIG_DIR}")


if __name__ == "__main__":
    run_eda()
