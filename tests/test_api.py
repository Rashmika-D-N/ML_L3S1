"""Automated end-to-end verification of the FastAPI app, static assets, and edge cases."""

from __future__ import annotations

from pathlib import Path

from app import main
from app.predictor import UGCZScorePredictor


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

    print("\nALL END-TO-END VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
