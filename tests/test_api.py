"""Automated end-to-end verification of the FastAPI app, static assets, and edge cases."""

from __future__ import annotations

from pathlib import Path

from app import main
from app.predictor import UGCZScorePredictor
from app.recommendations import RecommendationRequest, STREAM_PRESETS


def run_tests() -> None:
    # 1. Verify static frontend files exist and are non-empty
    static_dir = Path("app/static")
    for fname in ["index.html", "styles.css", "app.js"]:
        fpath = static_dir / fname
        assert fpath.exists() and fpath.stat().st_size > 500, f"Missing/empty asset: {fpath}"
    print("[PASS] Static frontend assets verified (index.html, styles.css, app.js)")

    # 2. Load production ensemble bundle & verify health/metadata/stats
    main.predictor = UGCZScorePredictor()
    health = main.health()
    assert health == {"status": "ok", "model_loaded": True}

    meta = main.get_metadata()
    assert len(meta["districts"]) == 25, "Expected 25 Sri Lankan districts"
    assert len(meta["courses"]) >= 250, "Expected 250+ active courses"

    stats = main.get_model_stats()
    assert "Stacking_Ensemble" in stats["metrics"]
    print(f"[PASS] Health, Metadata ({len(meta['courses'])} active courses), and Model Stats OK")

    # 3. Established course prediction
    p1 = main.predict_cutoff(
        main.CutoffRequest(
            district="COLOMBO",
            course_name="COMPUTER SCIENCE",
            university="University of Colombo School of Computing",
        )
    )
    assert p1["confidence_80_low"] < p1["predicted_z_score"] < p1["confidence_80_high"]
    assert len(p1["history"]) >= 5
    print(f"[PASS] Established course (CS UCSC, Colombo): {p1['predicted_z_score']} [{p1['confidence_80_low']}, {p1['confidence_80_high']}]")

    # 4. Newer course in rural district (cold-start / sparse history check)
    p2 = main.predict_cutoff(
        main.CutoffRequest(
            district="MANNAR",
            course_name="DATA SCIENCE",
            university="Sabaragamuwa University of Sri Lanka",
        )
    )
    assert p2["predicted_z_score"] is not None
    print(f"[PASS] Newer/rural course (Data Science, Mannar): {p2['predicted_z_score']} ({p2['maturity_status']})")

    # 5. All-Island Merit (*) course
    p3 = main.predict_cutoff(
        main.CutoffRequest(
            district="JAFFNA",
            course_name="ARTS",
            university="University of Colombo",
        )
    )
    assert p3["is_all_island_merit"] is True
    print(f"[PASS] All-Island Merit course (Arts Colombo, Jaffna): {p3['predicted_z_score']}")

    # 6. Vectorized Student Eligibility Finder across all active courses
    elig = main.find_eligible(
        main.EligibilityRequest(
            district="GALLE",
            student_zscore=1.65,
            al_stream="ALL",
            university="ALL",
            include_aptitude=True,
        )
    )
    assert sum(elig["counts"].values()) == len(meta["courses"])
    print(f"[PASS] Eligibility Finder (Galle, Z=1.65, ALL): {elig['counts']}")

    # Verify both Physical Science presets, including programmes that share a catalogue stream.
    for stream, excluded, included in (
        ("Physical Science", "PHYSICAL SCIENCE - ICT", "ENGINEERING"),
        ("Physical Science / Common", "ENGINEERING", "PHYSICAL SCIENCE - ICT"),
    ):
        profile = RecommendationRequest(
            district="COLOMBO", student_zscore=1.60, al_stream=stream,
            subjects=[
                {"subject": subject, "grade": grade}
                for subject, grade in zip(STREAM_PRESETS[stream], ("C", "S", "S"))
            ],
            interests=["Computing & IT"],
        )
        result = main.find_degrees(profile)
        assert result["target_academic_year"] == result["handbook_academic_year"]
        assert result["results"][0]["interest_match"] is True
        rows = result["results"]
        program_names = {r["course_name"] for r in rows}
        assert excluded not in program_names and included in program_names
        ucsc = next(r for r in rows if r["course_name"] == "COMPUTER SCIENCE" and r["university"] == "University of Colombo School of Computing")
        assert ucsc["al_requirements"] == "A/L rules met" and ucsc["predicted_z_score"] == p1["predicted_z_score"]
        assert ucsc["handbook_page"] == 70
        assert any(r["al_requirements"] == "Check UGC requirements" for r in rows)

        matched_cutoffs = [
            r["predicted_z_score"] for r in rows
            if r["interest_match"] and r["handbook_page"] is not None
        ]
        reachable = [cutoff for cutoff in matched_cutoffs if cutoff <= profile.student_zscore]
        stretch = [cutoff for cutoff in matched_cutoffs if cutoff > profile.student_zscore]
        assert len(reachable) >= 2 and len(stretch) >= 2
        assert matched_cutoffs == sorted(reachable, reverse=True) + sorted(stretch)

    print("[PASS] Degree recommendations distinguish Chemistry and ICT combinations and retain UCSC in both")
    print("[PASS] Verified interest matches show highest reachable cutoffs first, then nearest stretch options")

    print("\nALL END-TO-END VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
