"""Build leak-free temporal and hierarchical features for Sri Lanka UGC Z-score prediction.

Design principles:
- Uses the continuous main cohort (`STANDARD` + `NEW` syllabus) so each
  (exam_year, district, course_name, university) is unique per year.
- Every historical / aggregate feature for year `t` is computed strictly from
  years `< t` to guarantee zero temporal leakage.
- Includes hierarchical fallback features (university, field, stream, district)
  and `years_offered` so tree ensembles handle newly introduced degrees
  (cold-start) and demand-trend shifts cleanly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

IN_CSV = Path("data/processed/ugc_zscores_sri_lanka.csv")
OUT_CSV = Path("data/processed/ugc_modeling_features.csv")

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


def infer_stream_and_field(course_name: str) -> tuple[str, str]:
    """Map UGC course name to (al_stream, academic_field)."""
    c = course_name.upper()

    # Technology stream
    if "ENGINEERING TECHNOLOGY" in c:
        return "Technology", "Engineering Technology"
    if "BIOSYSTEMS TECHNOLOGY" in c:
        return "Technology", "Biosystems Technology"
    if "INFORMATION COMMUNICATION TECHNOLOGY" in c and "PHYSICAL" not in c:
        return "Technology", "Computing & IT"

    # Medicine & Health Sciences (Biological Science)
    if any(k in c for k in ["MEDICINE", "DENTAL", "VETERINARY"]):
        if any(k in c for k in ["AYURVEDA", "UNANI", "SIDDHA", "INDIGENOUS"]):
            return "Biological Science", "Indigenous Medicine"
        return "Biological Science", "Medicine & Dental"
    if any(
        k in c
        for k in [
            "NURSING",
            "PHARMACY",
            "MEDICAL LABORATORY",
            "RADIOGRAPHY",
            "PHYSIOTHERAPY",
            "OPTOMETRY",
            "OCCUPATIONAL THERAPY",
            "SPEECH AND HEARING",
            "MEDICAL IMAGING",
            "HEALTH PROMOTION",
            "BIOMEDICAL",
            "YOGA AND PARAPSYCHOLOGY",
        ]
    ):
        return "Biological Science", "Allied Health Sciences"

    # Agriculture, Food & Bio Sciences
    if any(
        k in c
        for k in [
            "AGRICULTUR",
            "FOOD SCIENCE",
            "FOOD PRODUCTION",
            "ANIMAL SCIENCE",
            "ANIMAL PRODUCTION",
            "EXPORT AGRICULTURE",
            "PLANTATION",
            "AQUATIC",
            "FISHERIES",
            "MARINE",
            "GREEN TECHNOLOGY",
            "AGRI BUSINESS",
            "PALM & LATEX",
            "URBAN BIORESOURCES",
        ]
    ):
        return "Biological Science", "Agriculture & Food"
    if any(k in c for k in ["BIOLOGICAL SCIENCE", "BIOCHEMISTRY", "BIO.SC", "ENVIRONMENTAL CONSERVATION"]):
        return "Biological Science", "Biological Sciences"

    # Engineering & Built Environment (Physical Science)
    if "ENGINEERING" in c and "FINANCIAL ENGINEERING" not in c:
        return "Physical Science", "Engineering"
    if any(k in c for k in ["QUANTITY SURVEYING", "SURVEYING SCIENCE", "ARCHITECTURE", "TOWN & COUNTRY", "URBAN INFORMATICS", "FACILITIES MANAGEMENT"]):
        return "Physical Science", "Built Environment & Architecture"

    # Computing, AI, Data Science & IT
    if any(
        k in c
        for k in [
            "COMPUTER SCIENCE",
            "SOFTWARE ENGINEERING",
            "ARTIFICIAL INTELLIGENCE",
            "DATA SCIENCE",
            "INFORMATION SYSTEMS",
            "INFORMATION TECHNOLOGY",
            "ICT",
            "ELECTRONICS AND COMPUTER",
            "BUSINESS INFORMATION SYSTEMS",
        ]
    ):
        if "ARTS" in c:
            return "Arts", "Arts & Humanities"
        return "Physical Science / Common", "Computing & IT"

    # Physical & Applied Sciences
    if any(
        k in c
        for k in [
            "PHYSICAL SCIENCE",
            "PHY.SC",
            "STATISTICS",
            "MATHEMATICS",
            "CHEMISTRY",
            "POLYMER",
            "MINERAL RESOURCES",
            "SCIENCE AND TECHNOLOGY",
            "GEOGRAPHICAL INFORMATION",
        ]
    ):
        return "Physical Science", "Physical & Applied Sciences"

    # Commerce & Management
    if any(
        k in c
        for k in [
            "MANAGEMENT",
            "COMMERCE",
            "BUSINESS",
            "ACCOUNTING",
            "FINANCIAL",
            "BANKING",
            "ENTREPRENEURSHIP",
            "REAL ESTATE",
            "TOURISM",
            "HOSPITALITY",
            "HUMAN RESOURCE",
            "PROJECT MANAGEMENT",
            "SERVICE MANAGEMENT",
        ]
    ):
        return "Commerce", "Management & Commerce"

    # Law
    if "LAW" in c:
        return "Common / Arts", "Law"

    # Aesthetics & Design
    if any(k in c for k in ["MUSIC", "DANCE", "DRAMA", "VISUAL", "ART & DESIGN", "FASHION", "DESIGN", "FILM", "PERFORMING"]):
        return "Arts / Common", "Aesthetics & Design"

    # Sports & Physical Education
    if any(k in c for k in ["SPORTS", "PHYSICAL EDUCATION"]):
        return "Common", "Sports & Physical Education"

    # Arts, Languages, Education, Social Sciences
    if any(
        k in c
        for k in [
            "ARTS",
            "ENGLISH",
            "TESL",
            "TRANSLATION",
            "COMMUNICATION",
            "PEACE",
            "ISLAMIC",
            "ARABIC",
            "SOCIAL WORK",
            "SOCIAL STUDIES",
            "PRIMARY EDUCATION",
            "INDIGENOUS",
        ]
    ):
        return "Arts", "Arts & Humanities"

    return "Common", "Other"


def build_features() -> pd.DataFrame:
    df = pd.read_csv(IN_CSV)

    # Use main continuous cohort: STANDARD + NEW syllabus
    df = df[df["syllabus"].isin(["STANDARD", "NEW"])].copy()
    df["province"] = df["district"].map(DISTRICT_TO_PROVINCE).fillna("Unknown")

    stream_field = df["course_name"].apply(infer_stream_and_field)
    df["al_stream"] = [sf[0] for sf in stream_field]
    df["academic_field"] = [sf[1] for sf in stream_field]

    df = df.sort_values(
        by=["course_name", "university", "district", "exam_year"]
    ).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 1. Exact (course, university, district) strictly-past lag features
    # ------------------------------------------------------------------
    lag1_z, lag2_z, lag1_gap = [], [], []
    roll3_mean, roll3_std, z_delta1 = [], [], []
    prev_was_nqc, nqc_rate_past = [], []

    for _, grp in df.groupby(["course_name", "university", "district"], sort=False):
        past_numeric: list[tuple[int, float]] = []
        past_nqc_flags: list[bool] = []

        for row in grp.itertuples(index=False):
            yr = int(row.exam_year)

            # Strictly prior observations only
            if past_numeric:
                last_yr, last_z = past_numeric[-1]
                lag1_z.append(last_z)
                lag1_gap.append(yr - last_yr)
                recent_vals = [z for _, z in past_numeric[-3:]]
                roll3_mean.append(float(np.mean(recent_vals)))
                roll3_std.append(float(np.std(recent_vals, ddof=0)) if len(recent_vals) >= 2 else 0.0)
            else:
                lag1_z.append(np.nan)
                lag1_gap.append(np.nan)
                roll3_mean.append(np.nan)
                roll3_std.append(np.nan)

            if len(past_numeric) >= 2:
                lag2_z.append(past_numeric[-2][1])
                z_delta1.append(past_numeric[-1][1] - past_numeric[-2][1])
            else:
                lag2_z.append(np.nan)
                z_delta1.append(np.nan)

            if past_nqc_flags:
                prev_was_nqc.append(int(past_nqc_flags[-1]))
                nqc_rate_past.append(float(np.mean(past_nqc_flags)))
            else:
                prev_was_nqc.append(0)
                nqc_rate_past.append(np.nan)

            # Append current row AFTER computing features for current year
            if pd.notna(row.z_score):
                past_numeric.append((yr, float(row.z_score)))
            past_nqc_flags.append(bool(row.is_nqc))

    df["lag_1_zscore"] = lag1_z
    df["lag_2_zscore"] = lag2_z
    df["lag_1_year_gap"] = lag1_gap
    df["z_delta_1yr"] = z_delta1
    df["rolling_3yr_mean"] = roll3_mean
    df["rolling_3yr_std"] = roll3_std
    df["prev_was_nqc"] = prev_was_nqc
    df["nqc_rate_past"] = nqc_rate_past

    # ------------------------------------------------------------------
    # 2. Strictly-prior-year island-wide & hierarchical fallback stats
    # ------------------------------------------------------------------
    years_sorted = sorted(df["exam_year"].unique())

    # Precompute yearly summaries
    cu_yearly = (
        df.groupby(["exam_year", "course_name", "university"])
        .agg(
            cu_mean=("z_score", "mean"),
            cu_median=("z_score", "median"),
            cu_std=("z_score", "std"),
            cu_nqc_rate=("is_nqc", "mean"),
        )
        .reset_index()
    )
    uni_yearly = df.groupby(["exam_year", "university"])["z_score"].mean().rename("uni_mean").reset_index()
    field_yearly = df.groupby(["exam_year", "academic_field"])["z_score"].mean().rename("field_mean").reset_index()
    stream_yearly = df.groupby(["exam_year", "al_stream"])["z_score"].mean().rename("stream_mean").reset_index()
    dist_yearly = df.groupby(["exam_year", "district"])["z_score"].mean().rename("dist_mean").reset_index()
    island_yearly = df.groupby("exam_year")["z_score"].mean().to_dict()

    # Build lookup tables strictly from prior year(s) for each exam_year
    cu_prior_rows = []
    for yr in years_sorted:
        prior_cu = cu_yearly[cu_yearly["exam_year"] < yr]
        if prior_cu.empty:
            continue
        # Latest prior year per (course_name, university)
        prior_cu_sorted = prior_cu.sort_values("exam_year")
        latest = prior_cu_sorted.groupby(["course_name", "university"], as_index=False).last()
        counts = prior_cu_sorted.groupby(["course_name", "university"]).size().rename("years_offered").reset_index()
        # YoY delta from last 2 prior years
        def _cu_delta(g: pd.DataFrame) -> float:
            vals = g["cu_mean"].dropna().values
            return float(vals[-1] - vals[-2]) if len(vals) >= 2 else np.nan

        deltas = (
            prior_cu_sorted.groupby(["course_name", "university"])
            .apply(_cu_delta, include_groups=False)
            .rename("course_uni_yoy_delta")
            .reset_index()
        )
        merged = latest.merge(counts, on=["course_name", "university"], how="left").merge(
            deltas, on=["course_name", "university"], how="left"
        )
        merged["exam_year"] = yr
        merged = merged.rename(
            columns={
                "cu_mean": "course_uni_prev_mean",
                "cu_median": "course_uni_prev_median",
                "cu_std": "course_uni_prev_std",
                "cu_nqc_rate": "course_uni_prev_nqc_rate",
            }
        )
        cu_prior_rows.append(merged)

    cu_prior_df = pd.concat(cu_prior_rows, ignore_index=True)

    # Hierarchical fallbacks using immediately preceding available year
    prev_yr_map = {years_sorted[i]: years_sorted[i - 1] for i in range(1, len(years_sorted))}
    prev2_yr_map = {years_sorted[i]: years_sorted[i - 2] for i in range(2, len(years_sorted))}

    df["_prev_yr"] = df["exam_year"].map(prev_yr_map)
    df["_prev2_yr"] = df["exam_year"].map(prev2_yr_map)

    df = df.merge(
        cu_prior_df,
        on=["exam_year", "course_name", "university"],
        how="left",
    )
    df["years_offered"] = df["years_offered"].fillna(0).astype(int)

    df = df.merge(
        uni_yearly.rename(columns={"exam_year": "_prev_yr", "uni_mean": "university_prev_mean"}),
        on=["_prev_yr", "university"],
        how="left",
    )
    df = df.merge(
        field_yearly.rename(columns={"exam_year": "_prev_yr", "field_mean": "field_prev_mean"}),
        on=["_prev_yr", "academic_field"],
        how="left",
    )
    df = df.merge(
        field_yearly.rename(columns={"exam_year": "_prev2_yr", "field_mean": "_field_prev2_mean"}),
        on=["_prev2_yr", "academic_field"],
        how="left",
    )
    df["field_yoy_delta"] = df["field_prev_mean"] - df["_field_prev2_mean"]

    df = df.merge(
        stream_yearly.rename(columns={"exam_year": "_prev_yr", "stream_mean": "stream_prev_mean"}),
        on=["_prev_yr", "al_stream"],
        how="left",
    )
    df = df.merge(
        dist_yearly.rename(columns={"exam_year": "_prev_yr", "dist_mean": "district_prev_mean"}),
        on=["_prev_yr", "district"],
        how="left",
    )
    df["island_prev_mean"] = df["_prev_yr"].map(island_yearly)
    df["district_vs_island_prev"] = df["district_prev_mean"] - df["island_prev_mean"]

    # Smart hierarchical prior estimate (useful both as a feature & for cold-start courses)
    df["hierarchical_prior_z"] = (
        df["lag_1_zscore"]
        .fillna(df["course_uni_prev_mean"] + df["district_vs_island_prev"].fillna(0.0))
        .fillna(0.5 * df["field_prev_mean"] + 0.5 * df["university_prev_mean"])
        .fillna(df["stream_prev_mean"])
    )

    df = df.drop(columns=["_prev_yr", "_prev2_yr", "_field_prev2_mean"])

    # Assign clean time-based splits (2016 used only as lag seed; 2018-2022 train, 2023 val, 2024 test)
    def assign_split(yr: int) -> str:
        if yr <= 2016:
            return "seed_only"
        if yr <= 2022:
            return "train"
        if yr == 2023:
            return "val"
        return "test"

    df["split"] = df["exam_year"].apply(assign_split)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    num_df = df[df["z_score"].notna()]
    print(f"Saved modeling feature table to: {OUT_CSV}")
    print(f"Total rows (main cohort) : {len(df):,}")
    print(f"Numeric target rows      : {len(num_df):,}")
    print("\nNumeric rows by split & exam_year:")
    print(num_df.groupby(["split", "exam_year"]).agg(
        rows=("z_score", "size"),
        cold_start_rows=("years_offered", lambda s: (s == 0).sum()),
        lag1_available_pct=("lag_1_zscore", lambda s: round(100 * s.notna().mean(), 1)),
    ))
    print("\nCourse count by A/L stream:")
    print(df.groupby("al_stream")["course_name"].nunique().sort_values(ascending=False))
    return df


if __name__ == "__main__":
    build_features()
