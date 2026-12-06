"""Build an interest-ranked shortlist using verified A/L rules and cutoff forecasts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.handbook_rules import (
    CHEMISTRY, COMBINED_MATHS, COURSE_RULES, GRADE_ORDER, HANDBOOK_YEAR, ICT, PHYSICS,
)
from app.predictor import UGCZScorePredictor


STREAM_PRESETS = {
    "Physical Science": (COMBINED_MATHS, PHYSICS, CHEMISTRY),
    "Physical Science / Common": (COMBINED_MATHS, PHYSICS, ICT),
    "Common": (),
    "Biological Science": (),
    "Commerce": (),
    "Arts": (),
    "Engineering Technology": (),
    "Biosystems Technology": (),
}

SUBJECTS = sorted({
    subject for rule in COURSE_RULES.values() for _, choices in rule.slots for subject in choices
} | {
    "Arabic", "Buddhist Civilization", "Business Statistics", "Chinese", "Christian Civilization",
    "French", "German", "Greek & Roman Civilization", "Hindi", "Hindu Civilization", "History",
    "Islamic Civilization", "Japanese", "Korean", "Logic & Scientific Method", "Pali",
    "Political Science", "Sanskrit", "Sinhala", "Tamil",
})

SUBJECT_NAMES = {subject.casefold(): subject for subject in SUBJECTS}
SUBJECT_NAMES.update({
    "accountancy": "Accounting",
    "combined maths": COMBINED_MATHS,
    "ict": ICT,
    "information and communication technology": ICT,
    "science for technology (sft)": "Science for Technology",
})


class SubjectGrade(BaseModel):
    subject: str = Field(min_length=1, max_length=100)
    grade: Literal["A", "B", "C", "S", "F"]

    @field_validator("subject", mode="before")
    @classmethod
    def normalize_subject(cls, value: str) -> str:
        if isinstance(value, str):
            normalized = " ".join(value.split())
            return SUBJECT_NAMES.get(normalized.casefold(), normalized)
        return value


class RecommendationRequest(BaseModel):
    district: str
    student_zscore: float = Field(ge=-3.0, le=4.0)
    al_stream: str
    subjects: list[SubjectGrade] = Field(min_length=3, max_length=3)
    interests: list[str] = Field(min_length=1, max_length=30)

    @field_validator("al_stream")
    @classmethod
    def validate_stream(cls, value: str) -> str:
        if value not in STREAM_PRESETS:
            raise ValueError("Select an A/L stream.")
        return value

    @field_validator("subjects")
    @classmethod
    def distinct_subjects(cls, value: list[SubjectGrade]) -> list[SubjectGrade]:
        if len({row.subject.casefold() for row in value}) != 3:
            raise ValueError("Enter three different A/L subjects.")
        return value


def recommendation_options(metadata: dict) -> dict:
    return {
        "presets": STREAM_PRESETS,
        "subjects": SUBJECTS,
        "grades": tuple(reversed(GRADE_ORDER)),
        "interests": sorted({course["academic_field"] for course in metadata["courses"]}),
    }


def _catalogue_stream_match(course_stream: str, student_stream: str) -> bool:
    # These existing catalogue labels are hints for unchecked rules.
    student_options = {student_stream}
    if student_stream == "Physical Science / Common":
        student_options.add("Physical Science")
    if student_stream in {"Engineering Technology", "Biosystems Technology"}:
        student_options.add("Technology")
    return bool(student_options.intersection(course_stream.split(" / "))) or course_stream == "Common"


def recommend_degrees(predictor: UGCZScorePredictor, profile: RecommendationRequest) -> dict:
    metadata = predictor.get_metadata()
    interests = set(profile.interests)
    if interests.difference(recommendation_options(metadata)["interests"]):
        raise ValueError("Choose interests from the available fields.")
    if profile.district.strip().upper() not in metadata["districts"]:
        raise ValueError("Select a Sri Lankan district.")

    grades = {row.subject: row.grade for row in profile.subjects}
    result = {
        "target_academic_year": metadata["target_academic_year"],
        "handbook_academic_year": HANDBOOK_YEAR,
        "results": [],
        "excluded_by_al": 0,
        "message": "",
    }
    if "F" in grades.values():
        result["message"] = "A/L passes in all three subjects are needed for this shortlist."
        return result

    forecasts = predictor.find_eligible_courses(profile.district, profile.student_zscore)
    score = profile.student_zscore
    matching_year = metadata["target_academic_year"] == HANDBOOK_YEAR
    for course in forecasts["results"]:
        rule = COURSE_RULES.get(course["course_name"]) if matching_year else None
        if rule and not rule.matches(grades):
            result["excluded_by_al"] += 1
            continue

        checks = []
        if rule and rule.additional_check:
            checks.append(rule.additional_check)
        if course["has_aptitude_test"]:
            checks.append("Aptitude test required")

        if score >= course["confidence_80_high"]:
            outlook = "At or above forecast range"
        elif score < course["confidence_80_low"]:
            outlook = "Below forecast range"
        else:
            outlook = "Within forecast range"

        result["results"].append({
            "course_name": course["course_name"],
            "university": course["university"],
            "academic_field": course["academic_field"],
            "interest_match": course["academic_field"] in interests,
            "catalogue_stream_match": _catalogue_stream_match(course["al_stream"], profile.al_stream),
            "al_requirements": "A/L rules met" if rule else "Check UGC requirements",
            "additional_checks": checks,
            "handbook_page": rule.page if rule else None,
            "handbook_url": rule.url if rule else None,
            "forecast_outlook": outlook,
            "predicted_z_score": course["predicted_z_score"],
            "confidence_80_low": course["confidence_80_low"],
            "confidence_80_high": course["confidence_80_high"],
            "margin": course["margin"],
        })

    def rank_key(row: dict) -> tuple:
        cutoff = row["predicted_z_score"]
        above_student_score = cutoff > score
        return (
            not row["interest_match"],
            row["handbook_page"] is None,
            row["handbook_page"] is None and not row["catalogue_stream_match"],
            above_student_score,
            cutoff if above_student_score else -cutoff,
            row["course_name"],
            row["university"],
        )

    result["results"].sort(key=rank_key)
    return result
