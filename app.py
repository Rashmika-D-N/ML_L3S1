"""Gradio web application for Hugging Face Spaces (uses the same Stacking Ensemble engine as FastAPI)."""

from __future__ import annotations

import os

ON_ZEROGPU = os.getenv("SPACES_ZERO_GPU") == "1" or os.getenv("ACCELERATOR") == "zero"
if ON_ZEROGPU:
    import spaces

import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd
from pydantic import ValidationError

from app.predictor import UGCZScorePredictor
from app.recommendations import (
    STREAM_PRESETS, RecommendationRequest, recommend_degrees, recommendation_options,
)

predictor = UGCZScorePredictor()
meta = predictor.get_metadata()
stats = predictor.comparison

DISTRICTS = meta["districts"]
STREAMS = ["ALL"] + meta["streams"]
UNIVERSITIES = ["ALL"] + meta["universities"]
RECOMMENDATION_OPTIONS = recommendation_options(meta)
ALL_COURSES = sorted(
    meta["courses"],
    key=lambda c: (c["course_name"], c["university"]),
)


def course_choices_for_stream(stream_filter: str) -> list[str]:
    filtered = [
        c for c in ALL_COURSES if stream_filter == "ALL" or c["al_stream"] == stream_filter
    ]
    return [f"{c['course_name']} — {c['university']}" for c in filtered]


def parse_course_label(label: str) -> tuple[str, str]:
    course_name, university = label.split(" — ", 1)
    return course_name, university


def on_stream_change(stream_filter: str):
    choices = course_choices_for_stream(stream_filter)
    default_val = choices[0] if choices else None
    return gr.Dropdown(choices=choices, value=default_val)


def make_trend_figure(data: dict) -> plt.Figure:
    hist = data["history"]
    years = [h["academic_year"] for h in hist]
    actuals = [h["z_score"] for h in hist]
    pred_label = f"{data['target_academic_year']}\n(Pred)"

    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    xs = list(range(len(years)))
    valid_x = [i for i, v in enumerate(actuals) if v is not None]
    valid_y = [actuals[i] for i in valid_x]

    if valid_x:
        ax.plot(valid_x, valid_y, marker="o", linewidth=2.3, color="#38bdf8", label="Historical UGC Cutoff")

    pred_x = len(years)
    pred_y = data["predicted_z_score"]
    if valid_x:
        ax.plot(
            [valid_x[-1], pred_x],
            [valid_y[-1], pred_y],
            linestyle="--",
            linewidth=2.0,
            color="#f59e0b",
        )
    ax.errorbar(
        [pred_x],
        [pred_y],
        yerr=[[pred_y - data["confidence_80_low"]], [data["confidence_80_high"] - pred_y]],
        fmt="o",
        color="#f59e0b",
        ecolor="#fbbf24",
        elinewidth=2.5,
        capsize=6,
        markersize=8,
        label="2025/2026 Forecast (80% CI)",
    )

    ax.set_xticks(xs + [pred_x])
    ax.set_xticklabels(years + [pred_label], rotation=20, ha="right", color="#cbd5e1", fontsize=9)
    ax.tick_params(axis="y", colors="#cbd5e1")
    ax.set_ylabel("Minimum Z-Score Cutoff", color="#e2e8f0", fontweight="bold")
    ax.set_title(
        f"{data['course_name']} ({data['university']}) — {data['district']}",
        color="#f8fafc",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax.grid(color="#334155", linestyle="--", alpha=0.6)
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=9)
    fig.tight_layout()
    return fig


def run_cutoff_prediction(district: str, course_label: str):
    if not course_label:
        return "Please select a course.", None

    course_name, university = parse_course_label(course_label)
    data = predictor.predict_cutoff(district, course_name, university)

    flags = []
    if data["is_all_island_merit"]:
        flags.append("All-Island Merit (*)")
    else:
        flags.append("District Quota")
    if data["has_aptitude_test"]:
        flags.append("Aptitude Test Required (#)")

    last_z = f"`{data['last_observed_z_score']:.4f}`" if data["last_observed_z_score"] is not None else "`NQC / New`"

    summary_md = f"""
### {data['course_name']}
**{data['university']}** • **{data['district']}** ({data['province']} Province) • *{data['al_stream']}*

| Metric | Value |
| :--- | :--- |
| **Predicted {data['target_academic_year']} Cutoff** | **`{data['predicted_z_score']:.4f}`** |
| **80% Expected Range** | `{data['confidence_80_low']:.4f}` – `{data['confidence_80_high']:.4f}` (±{data['half_width']:.4f}) |
| **Last Observed Cutoff** | {last_z} |
| **Program Maturity** | {data['maturity_status']} ({data['years_offered']} yrs in dataset) |
| **Selection Basis** | {', '.join(flags)} |
| **Past NQC Rate ({data['district']})** | `{data['nqc_rate_past_pct']}%` |

**Ensemble Consensus:** LightGBM `{data['model_breakdown']['lightgbm']:.4f}` • XGBoost `{data['model_breakdown']['xgboost']:.4f}` • CatBoost `{data['model_breakdown']['catboost']:.4f}`
"""
    fig = make_trend_figure(data)
    return summary_md, fig


def run_eligibility_finder(
    district: str,
    al_stream: str,
    university: str,
    student_zscore: float,
    include_aptitude: bool,
):
    res = predictor.find_eligible_courses(
        district=district,
        student_zscore=float(student_zscore),
        al_stream=al_stream,
        university=university,
        include_aptitude=bool(include_aptitude),
    )
    c = res["counts"]
    summary = (
        f"### Results for **{res['district']}** (Z-Score: **`{res['student_zscore']:.4f}`**) — "
        f"🟢 Safe: **{c['safe']}** | 🟡 Borderline: **{c['borderline']}** | 🔴 Competitive: **{c['competitive']}**"
    )

    if not res["results"]:
        return summary, pd.DataFrame(columns=["Eligibility", "Course", "University", "Predicted Cutoff", "80% Range", "Margin", "Flags"])

    rows = []
    for r in res["results"]:
        badge = "🟢 Safe" if r["eligibility"] == "Safe" else ("🟡 Borderline" if r["eligibility"] == "Borderline" else "🔴 Competitive")
        flags = []
        if r["is_all_island_merit"]:
            flags.append("All-Island (*)")
        if r["has_aptitude_test"]:
            flags.append("Aptitude (#)")
        if r["maturity_status"] != "Established":
            flags.append(r["maturity_status"])
        rows.append(
            {
                "Eligibility": badge,
                "Course": r["course_name"],
                "University": r["university"],
                "Predicted Cutoff": round(r["predicted_z_score"], 4),
                "80% Range": f"{r['confidence_80_low']:.3f} – {r['confidence_80_high']:.3f}",
                "Margin": f"{'+' if r['margin'] >= 0 else ''}{r['margin']:.4f}",
                "Flags": ", ".join(flags) if flags else "District Quota",
            }
        )
    return summary, pd.DataFrame(rows)


def build_benchmark_df() -> pd.DataFrame:
    rows = []
    for name, m in stats["metrics"].items():
        rows.append(
            {
                "Model": name,
                "Val MAE (2023)": m["val"]["mae"],
                "Test MAE (2024)": m["test"]["mae"],
                "Test RMSE": m["test"]["rmse"],
                "Test R²": m["test"]["r2"],
                "Within ±0.05 (%)": m["test"]["within_0_05_pct"],
                "Within ±0.10 (%)": m["test"]["within_0_10_pct"],
                "Cold-Start MAE": m["test"].get("cold_start_mae"),
            }
        )
    return pd.DataFrame(rows).sort_values("Test RMSE").reset_index(drop=True)


def prefill_subjects(stream: str):
    subjects = STREAM_PRESETS.get(stream) or (None, None, None)
    return tuple(value for subject in subjects for value in (subject, None))


def run_degree_finder(district, z_score, stream, interests, subject1, grade1, subject2, grade2, subject3, grade3):
    try:
        profile = RecommendationRequest(
            district=district, student_zscore=z_score, al_stream=stream, interests=interests,
            subjects=[
                {"subject": subject or "", "grade": grade or ""}
                for subject, grade in ((subject1, grade1), (subject2, grade2), (subject3, grade3))
            ],
        )
        shortlist = recommend_degrees(predictor, profile)
    except ValidationError as exc:
        entry = exc.errors()[0]
        field = entry["loc"][0]
        messages = {
            "student_zscore": "Enter a Z-score between −3 and 4.",
            "al_stream": "Select an A/L stream.",
            "interests": "Select at least one field of interest.",
            "subjects": "Enter three different subjects and select a grade for each.",
        }
        raise gr.Error(messages.get(field, entry["msg"])) from exc
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc

    rows = []
    for rank, course in enumerate(shortlist["results"], start=1):
        checks = [course["al_requirements"], *course["additional_checks"]]
        if course["handbook_page"] is not None:
            checks.append(f"Handbook p. {course['handbook_page']}")
        rows.append([
            rank, course["course_name"], course["university"],
            ("Matches " if course["interest_match"] else "Other field: ") + course["academic_field"],
            ". ".join(checks), course["predicted_z_score"],
            f"{course['confidence_80_low']:.4f} to {course['confidence_80_high']:.4f}",
            f"{course['margin']:+.4f}", course["forecast_outlook"],
        ])
    summary = shortlist["message"] or (
        f"**{len(rows)} course options** for {shortlist['target_academic_year']}. "
        f"{shortlist['excluded_by_al']} did not match the verified A/L rules."
    )
    return summary, rows


DEFAULT_COURSES = course_choices_for_stream("ALL")
DEFAULT_COURSE = next(
    (c for c in DEFAULT_COURSES if "COMPUTER SCIENCE — University of Colombo School of Computing" == c),
    DEFAULT_COURSES[0],
)

with gr.Blocks(title="Sri Lanka UGC Z-Score Cutoff Predictor") as demo:
    gr.Markdown(
        """
# 🎓 Sri Lanka University Admission Z-Score Cutoff Predictor
**CM3720 Machine Learning** • Built on **60,725 official UGC Sri Lanka records (2016/2017 – 2024/2025)** across 25 districts, 21 state universities, and 266 active degree programs.
Powered by an Optuna-tuned **Stacking Ensemble (40% LightGBM + 20% XGBoost + 40% CatBoost)** with calibrated 80% prediction intervals.
"""
    )

    with gr.Tabs():
        with gr.Tab("📈 Course Cutoff Predictor"):
            with gr.Row():
                with gr.Column(scale=1):
                    pred_dist = gr.Dropdown(choices=DISTRICTS, value="COLOMBO", label="Administrative District (25 Districts)")
                    pred_stream = gr.Dropdown(choices=STREAMS, value="ALL", label="Filter by A/L Stream (Optional)")
                    pred_course = gr.Dropdown(choices=DEFAULT_COURSES, value=DEFAULT_COURSE, label="Course of Study & University")
                    pred_btn = gr.Button("Predict 2025/2026 Z-Score Cutoff", variant="primary")
                with gr.Column(scale=2):
                    pred_md = gr.Markdown()
                    pred_plot = gr.Plot(label="Historical UGC Cutoffs & 2025/2026 Forecast")

            pred_stream.change(on_stream_change, inputs=[pred_stream], outputs=[pred_course])
            pred_btn.click(run_cutoff_prediction, inputs=[pred_dist, pred_course], outputs=[pred_md, pred_plot])
            demo.load(run_cutoff_prediction, inputs=[pred_dist, pred_course], outputs=[pred_md, pred_plot])

        with gr.Tab("🎯 Student Eligibility Finder"):
            gr.Markdown("Compare your Z-score with predicted cutoffs across courses. Safe, Borderline and Competitive describe the forecast gap.")
            with gr.Row():
                elig_dist = gr.Dropdown(choices=DISTRICTS, value="COLOMBO", label="Your District")
                elig_stream = gr.Dropdown(choices=STREAMS, value="ALL", label="A/L Stream")
                elig_uni = gr.Dropdown(choices=UNIVERSITIES, value="ALL", label="University (Optional)")
                elig_z = gr.Number(value=1.6500, minimum=-3.0, maximum=4.0, step=0.01, label="Your Z-Score")
            with gr.Row():
                elig_apt = gr.Checkbox(value=True, label="Include Aptitude-Test Courses (#)")
                elig_btn = gr.Button("Find Matching Courses", variant="primary")
            elig_md = gr.Markdown()
            elig_df = gr.Dataframe(interactive=False, wrap=True)

            eligibility_inputs = [elig_dist, elig_stream, elig_uni, elig_z, elig_apt]
            eligibility_outputs = [elig_md, elig_df]
            elig_btn.click(
                run_eligibility_finder,
                inputs=eligibility_inputs,
                outputs=eligibility_outputs,
            )
            if ON_ZEROGPU:
                # Spaces requires a registered GPU event at startup. Normal predictions use the CPU button.
                with gr.Accordion("Deployment diagnostics", open=False):
                    gr.Button("Test finder through ZeroGPU").click(
                        spaces.GPU(duration=10)(run_eligibility_finder),
                        inputs=eligibility_inputs,
                        outputs=eligibility_outputs,
                        api_name="eligibility_zerogpu",
                    )

        with gr.Tab("Find Degrees for Me"):
            gr.Markdown("Rank degrees by your interests, A/L subjects and the predicted admission cutoff.")
            with gr.Row():
                degree_district = gr.Dropdown(choices=DISTRICTS, value="COLOMBO", label="District")
                degree_z = gr.Number(minimum=-3.0, maximum=4.0, step=0.0001, label="Your Z-score")
                degree_stream = gr.Dropdown(choices=list(STREAM_PRESETS), label="A/L stream")
            degree_subjects = []
            with gr.Row():
                for number in range(1, 4):
                    with gr.Column():
                        degree_subjects.extend([
                            gr.Dropdown(choices=RECOMMENDATION_OPTIONS["subjects"], allow_custom_value=True, label=f"A/L subject {number}"),
                            gr.Dropdown(choices=list(RECOMMENDATION_OPTIONS["grades"]), label=f"Grade {number}"),
                        ])
            degree_interests = gr.Dropdown(choices=RECOMMENDATION_OPTIONS["interests"], multiselect=True, label="Fields of interest")
            gr.Markdown("A/L rule checks use the [2025/26 UGC handbook](https://www.ugc.ac.lk/downloads/admissions/Handbook_2025_26/student_handbook_english.pdf). Check the listed O/L, aptitude and general admission requirements before applying.")
            degree_button = gr.Button("Find Degrees", variant="primary")
            degree_summary = gr.Markdown()
            degree_results = gr.Dataframe(
                headers=["Rank", "Degree", "University", "Interest match", "Requirements", "Forecast cutoff", "80% range", "Z-score gap", "Outlook"],
                datatype=["number", "str", "str", "str", "str", "number", "str", "str", "str"],
                interactive=False, wrap=True,
            )
            degree_stream.change(prefill_subjects, inputs=degree_stream, outputs=degree_subjects)
            degree_button.click(
                run_degree_finder,
                inputs=[degree_district, degree_z, degree_stream, degree_interests, *degree_subjects],
                outputs=[degree_summary, degree_results],
            )

        with gr.Tab("📊 Model & Benchmark Insights"):
            gr.Markdown(
                f"""
### Strict Time-Based Validation (`Train: 2018–2022` | `Val: 2023` | `Unseen Test: 2024/2025`)
* **Stacking Ensemble Weights:** `40% LightGBM + 20% XGBoost + 40% CatBoost`
* **Best Test RMSE:** **`0.16791`** | **Best Test R²:** **`0.85108`** | **Best Cold-Start MAE:** **`0.17182`** (44.6% lower than Decision Tree baseline)
* **80% Conformal Uncertainty Coverage on 2024/2025 Test:** **`{stats['uncertainty_80pct']['test_2024_empirical_coverage_pct']}%`**
"""
            )
            gr.Dataframe(value=build_benchmark_df(), interactive=False)

    gr.Markdown(
        "---\n*Data Source: University Grants Commission (UGC) of Sri Lanka. Predictions are statistical estimates and do not replace official UGC admission decisions.*"
    )


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="sky"))
