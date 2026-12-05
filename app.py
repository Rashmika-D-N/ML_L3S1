"""Gradio web application for Hugging Face Spaces (uses the same Stacking Ensemble engine as FastAPI)."""

from __future__ import annotations

import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd

try:
    import spaces
    gpu_decorator = spaces.GPU
except ImportError:
    def gpu_decorator(fn):
        return fn

from app.predictor import UGCZScorePredictor

predictor = UGCZScorePredictor()
meta = predictor.get_metadata()
stats = predictor.comparison

DISTRICTS = meta["districts"]
STREAMS = ["ALL"] + meta["streams"]
UNIVERSITIES = ["ALL"] + meta["universities"]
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


@gpu_decorator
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

            elig_btn.click(
                run_eligibility_finder,
                inputs=[elig_dist, elig_stream, elig_uni, elig_z, elig_apt],
                outputs=[elig_md, elig_df],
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
