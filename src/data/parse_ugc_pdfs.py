"""Parse official UGC Sri Lanka multi-year Z-score cutoff PDFs into a tidy CSV dataset.

Handles:
- 90-degree CCW rotated vertical column headers across all UGC PDF formats (2016/2017 - 2024/2025)
- Multi-page cover notices (e.g., 2023/2024 pages 1-2)
- Revised addendum pages (e.g., 2022/2023 5th page override)
- New / Old syllabus editions (2019/2020 and 2020/2021)
- Unicode minus signs in negative Z-scores, NQC flags, All-Island Merit (*), and Aptitude Test (#) flags
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd
import pdfplumber

RAW_DIR = Path("data/raw")
OUT_CSV = Path("data/processed/ugc_zscores_sri_lanka.csv")

CANONICAL_DISTRICTS = {
    "COLOMBO",
    "GAMPAHA",
    "KALUTARA",
    "MATALE",
    "KANDY",
    "NUWARA ELIYA",
    "GALLE",
    "MATARA",
    "HAMBANTOTA",
    "JAFFNA",
    "KILINOCHCHI",
    "MANNAR",
    "MULLAITIVU",
    "VAVUNIYA",
    "TRINCOMALEE",
    "BATTICALOA",
    "AMPARA",
    "PUTTALAM",
    "KURUNEGALA",
    "ANURADHAPURA",
    "POLONNARUWA",
    "BADULLA",
    "MONARAGALA",
    "KEGALLE",
    "RATNAPURA",
}

DISTRICT_ALIASES = {
    "NUWARAELIYA": "NUWARA ELIYA",
    "NUWARA-ELIYA": "NUWARA ELIYA",
    "MONERAGALA": "MONARAGALA",
    "MULLATIVU": "MULLAITIVU",
    "KILINOCHCHCI": "KILINOCHCHI",
}

UNIVERSITY_ALIASES = {
    "University of Colomobo": "University of Colombo",
    "University of Jayewardenepura": "University of Sri Jayewardenepura",
    "University of Sri Jayawardenepura": "University of Sri Jayewardenepura",
    "University of Sabaragamuwa": "Sabaragamuwa University of Sri Lanka",
    "Eastern University -Trincomalee Campus": "Trincomalee Campus, Eastern University, Sri Lanka",
    "Eastern University - Trincomalee Campus": "Trincomalee Campus, Eastern University, Sri Lanka",
    "Eastern University, Sri Lanka - Trincomalee Campus": "Trincomalee Campus, Eastern University, Sri Lanka",
    "Vavuniya Campus of the University of Jaffna": "University of Vavuniya, Sri Lanka",
    "University of Jaffna - Vavuniya Campus": "University of Vavuniya, Sri Lanka",
    "University of Vavuniya": "University of Vavuniya, Sri Lanka",
    "Eastern University": "Eastern University, Sri Lanka",
    "South Eastern University": "South Eastern University of Sri Lanka",
    "Rajarata University": "Rajarata University of Sri Lanka",
    "Sabaragamuwa University": "Sabaragamuwa University of Sri Lanka",
    "Wayamba University": "Wayamba University of Sri Lanka",
    "Uva Wellassa University": "Uva Wellassa University of Sri Lanka",
    "University of the Visual and Performing Arts": "University of the Visual & Performing Arts",
    "Gampaha Wickramarachchi Ayurveda Institute": "Gampaha Wickramarachchi University of Indigenous Medicine, Sri Lanka",
    "Gampaha Wickramaarachchi Ayurveda Institute": "Gampaha Wickramarachchi University of Indigenous Medicine, Sri Lanka",
    "The Gampaha Wickramarachchi University of Indigenous Medicine, Sri Lanka": "Gampaha Wickramarachchi University of Indigenous Medicine, Sri Lanka",
    "Institute of Indigenous Medicine": "University of Colombo",
}

COURSE_ALIASES = {
    "SCIENCE & TECHNOLOGY": "SCIENCE AND TECHNOLOGY",
    "SPEECH & HEARING SCIENCES": "SPEECH AND HEARING SCIENCES",
    "MINERAL RESOURCES & TECHNOLOGY": "MINERAL RESOURCES AND TECHNOLOGY",
    "MANAGEMENT & INFORMATION TECHNOLOGY (SEUSL)": "MANAGEMENT AND INFORMATION TECHNOLOGY (SEUSL)",
    "MANAGEMENT & INFORMATION TECHNOLOGY": "MANAGEMENT AND INFORMATION TECHNOLOGY (MIT)",
    "INFORMATION TECHNOLOGY": "INFORMATION TECHNOLOGY (IT)",
    "TEACHING ENGLISH AS A SECOND LANGUAGE": "TEACHING ENGLISH AS A SECOND LANGUAGE (TESL)",
    "MANAGEMENT (PUBLIC) SPECIAL": "MANAGEMENT (PUBLIC) HONOURS",
    "MANAGEMENT (PUBLIC) (SPECIAL)": "MANAGEMENT (PUBLIC) HONOURS",
    "BUSINESS INFORMATION SYSTEMS (SPECIAL) (BIS)": "BUSINESS INFORMATION SYSTEMS (HONOURS) (BIS)",
    "MANAGEMENT STUDIES (TV) - B [All Streams]": "MANAGEMENT STUDIES (TV) - B [Any subject combination]",
    "AYURVEDA MEDICINE & SURGERY": "AYURVEDA MEDICINE AND SURGERY",
    "UNANI MEDICINE & SURGERY": "UNANI MEDICINE AND SURGERY",
    "SIDDHA MEDICINE": "SIDDHA MEDICINE AND SURGERY",
    "SIDDHA MEDICINE & SURGERY": "SIDDHA MEDICINE AND SURGERY",
}

# Ordered list: base files first, override/addendum files after
PDF_SPECS = [
    ("COP_2016_2017-ENGLISH.pdf", "2016/2017", 2016, "STANDARD", False),
    ("COP_2018_2019-ENGLISH.pdf", "2018/2019", 2018, "STANDARD", False),
    ("2019_2020-NEW_SYLLABUS_ENGLISH.pdf", "2019/2020", 2019, "NEW", False),
    ("2019_2020-OLD_SYLLABUS_ENGLISH.pdf", "2019/2020", 2019, "OLD", False),
    ("COP_2020_2021-ENGLISH_NEW_SYLLABUS.pdf", "2020/2021", 2020, "NEW", False),
    ("COP_2020_2021-ENGLISH_OLD_SYLLABUS.pdf", "2020/2021", 2020, "OLD", False),
    ("COP_2021_2022-ENGLISH.pdf", "2021/2022", 2021, "STANDARD", False),
    ("COP_2022_2023-ENGLISH_AR_A4.pdf", "2022/2023", 2022, "STANDARD", False),
    ("COP_2022_2023-ENGLISH_AR 5TH PAGE.pdf", "2022/2023", 2022, "STANDARD", True),
    ("COP_2023_2024-ENGLISH_AR_A4.pdf", "2023/2024", 2023, "STANDARD", False),
    ("COP_2024_2025-ENGLISH_Final.pdf", "2024/2025", 2024, "STANDARD", False),
]


def reconstruct_rotated_header(page: pdfplumber.page.Page, bbox: tuple[float, float, float, float]) -> str:
    """Reconstruct 90-degree CCW rotated vertical header text from character coordinates."""
    # Shrink bbox slightly to avoid picking up border characters from adjacent cells
    x0, top, x1, bottom = bbox
    pad = 0.5
    safe_bbox = (
        max(0.0, x0 + pad),
        max(0.0, top + pad),
        min(page.width, x1 - pad),
        min(page.height, bottom - pad),
    )
    if safe_bbox[2] <= safe_bbox[0] or safe_bbox[3] <= safe_bbox[1]:
        return ""

    cropped = page.crop(safe_bbox)
    chars = [c for c in cropped.chars if c.get("text", "").strip()]
    if not chars:
        return ""

    # Group characters into vertical text lines by horizontal center coordinate
    chars_sorted = sorted(chars, key=lambda c: (c["x0"] + c["x1"]) / 2.0)
    lines: list[dict[str, Any]] = []
    for ch in chars_sorted:
        cx = (ch["x0"] + ch["x1"]) / 2.0
        if not lines or abs(cx - lines[-1]["cx"]) > 4.5:
            lines.append({"cx": cx, "chars": [ch]})
        else:
            lines[-1]["chars"].append(ch)
            # Update running mean cx slightly
            lines[-1]["cx"] = sum((c["x0"] + c["x1"]) / 2.0 for c in lines[-1]["chars"]) / len(lines[-1]["chars"])

    out_lines: list[str] = []
    for ln in lines:
        # Bottom-to-top reading order (descending top coordinate)
        lchars = sorted(ln["chars"], key=lambda c: -c["top"])
        text = ""
        prev = None
        for ch in lchars:
            if prev is not None:
                gap = prev["top"] - ch["bottom"]
                if gap > 1.2:
                    text += " "
            text += ch["text"]
            prev = ch
        cleaned = " ".join(text.split())
        if cleaned:
            out_lines.append(cleaned)

    return " ".join(out_lines).strip()


def parse_header_metadata(raw_header: str) -> dict[str, Any]:
    """Split a UGC header string into course_name, university, and selection flags."""
    h = " ".join(raw_header.split())
    # Fix minor spacing around punctuation from PDF char gaps
    h = re.sub(r"\s+([,.)\]])", r"\1", h)
    h = re.sub(r"([(\[])\s+", r"\1", h)

    # Extract trailing university in parentheses: e.g., "MEDICINE (University of Colombo)"
    university = "Unknown"
    course_part = h
    m = re.search(r"\(([^()]+)\)\s*$", h)
    if m:
        university = m.group(1).strip()
        course_part = h[: m.start()].strip()

    university = UNIVERSITY_ALIASES.get(university, university)

    is_all_island_merit = "*" in course_part or "*" in raw_header
    has_aptitude_test = "#" in course_part or "#" in raw_header

    # Clean course name: remove trailing/inline * and # flags for canonical name
    course_clean = re.sub(r"[*#]", "", course_part)
    course_clean = re.sub(r"\s+", " ", course_clean).strip()
    course_clean = re.sub(r"\s*-\s*", " - ", course_clean)
    course_clean = re.sub(r"\s+", " ", course_clean).strip()
    course_clean = COURSE_ALIASES.get(course_clean, course_clean)

    return {
        "raw_header": h,
        "course_name": course_clean,
        "university": university,
        "is_all_island_merit": is_all_island_merit,
        "has_aptitude_test": has_aptitude_test,
    }


def normalize_district(val: str | None) -> str | None:
    if not val:
        return None
    d = " ".join(val.strip().upper().split())
    d = DISTRICT_ALIASES.get(d, d)
    return d if d in CANONICAL_DISTRICTS else None


def parse_zscore_cell(val: str | None) -> tuple[float | None, bool, bool]:
    """Return (z_score, is_nqc, is_valid)."""
    if val is None:
        return None, False, False
    s = " ".join(val.strip().split())
    if not s:
        return None, False, False
    if s.upper() == "NQC":
        return None, True, True
    # Normalize unicode dashes/minus signs
    s = s.replace("\u2010", "-").replace("\u2011", "-").replace("\u2012", "-").replace("\u2013", "-").replace("\u2212", "-")
    s = s.replace(" ", "")
    try:
        num = float(s)
        if -5.0 <= num <= 5.0:
            return num, False, True
    except ValueError:
        pass
    return None, False, False


def parse_single_pdf(
    pdf_path: Path,
    academic_year: str,
    exam_year: int,
    syllabus: str,
    is_override: bool,
) -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    parse_errors = 0

    with pdfplumber.open(pdf_path) as pdf:
        for page_idx, page in enumerate(pdf.pages, start=1):
            tables = page.find_tables()
            if not tables:
                continue

            for tbl in tables:
                raw_rows = tbl.extract()
                if not raw_rows or len(raw_rows) < 20:
                    continue

                # Locate which row is the header (row 0) and which rows are districts
                district_row_indices = []
                for r_idx, r in enumerate(raw_rows):
                    if r and normalize_district(r[0]):
                        district_row_indices.append(r_idx)

                if len(district_row_indices) < 20:
                    continue

                # Header row is immediately before the first district row (typically row 0)
                header_row_idx = district_row_indices[0] - 1
                if header_row_idx < 0:
                    continue

                header_cells = tbl.rows[header_row_idx].cells
                n_cols = len(header_cells)

                col_meta: dict[int, dict[str, Any]] = {}
                for ci in range(1, n_cols):
                    bbox = header_cells[ci]
                    if bbox is None:
                        continue
                    hdr_text = reconstruct_rotated_header(page, bbox)
                    if not hdr_text:
                        continue
                    col_meta[ci] = parse_header_metadata(hdr_text)

                for r_idx in district_row_indices:
                    row = raw_rows[r_idx]
                    district = normalize_district(row[0])
                    if not district:
                        continue
                    for ci, meta in col_meta.items():
                        if ci >= len(row):
                            continue
                        z_val, is_nqc, is_valid = parse_zscore_cell(row[ci])
                        if not is_valid:
                            parse_errors += 1
                            continue
                        records.append(
                            {
                                "academic_year": academic_year,
                                "exam_year": exam_year,
                                "syllabus": syllabus,
                                "district": district,
                                "course_name": meta["course_name"],
                                "university": meta["university"],
                                "is_all_island_merit": meta["is_all_island_merit"],
                                "has_aptitude_test": meta["has_aptitude_test"],
                                "z_score": z_val,
                                "is_nqc": is_nqc,
                                "source_file": pdf_path.name,
                                "source_page": page_idx,
                                "_is_override": is_override,
                            }
                        )

    return records, parse_errors


def build_dataset() -> pd.DataFrame:
    all_records: list[dict[str, Any]] = []
    total_errors = 0

    for filename, ac_year, ex_year, syllabus, is_override in PDF_SPECS:
        path = RAW_DIR / filename
        if not path.exists():
            print(f"[WARN] Missing expected file: {path}")
            continue
        recs, errs = parse_single_pdf(path, ac_year, ex_year, syllabus, is_override)
        total_errors += errs
        print(
            f"[OK] {filename:42s} | {ac_year} ({syllabus:8s}) | "
            f"rows={len(recs):5d} | errors={errs}"
        )
        all_records.extend(recs)

    df = pd.DataFrame(all_records)
    before_dedup = len(df)

    # Deduplicate keeping override files (e.g., 2022/2023 5th page) last
    df = df.sort_values(by=["_is_override"], kind="mergesort")
    key_cols = ["academic_year", "syllabus", "district", "course_name", "university"]
    df = df.drop_duplicates(subset=key_cols, keep="last").drop(columns=["_is_override"])

    df = df.sort_values(
        by=["exam_year", "syllabus", "course_name", "university", "district"]
    ).reset_index(drop=True)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    print("\n" + "=" * 72)
    print(f"Saved dataset to: {OUT_CSV}")
    print(f"Total rows before dedup : {before_dedup:,}")
    print(f"Total rows after dedup  : {len(df):,}")
    print(f"Numeric Z-score rows    : {df['z_score'].notna().sum():,}")
    print(f"NQC rows                : {df['is_nqc'].sum():,}")
    print(f"Cell parse errors       : {total_errors}")
    print(f"Unique districts        : {df['district'].nunique()} (expected 25)")
    print(f"Unique courses          : {df['course_name'].nunique()}")
    print(f"Unique universities     : {df['university'].nunique()}")
    print(f"Z-score min / mean / max: {df['z_score'].min():.4f} / {df['z_score'].mean():.4f} / {df['z_score'].max():.4f}")
    print("\nRows by academic_year & syllabus:")
    print(df.groupby(["academic_year", "syllabus"]).agg(
        total_rows=("district", "size"),
        numeric_rows=("z_score", lambda s: s.notna().sum()),
        nqc_rows=("is_nqc", "sum"),
        unique_courses=("course_name", "nunique"),
    ))
    return df


if __name__ == "__main__":
    build_dataset()
