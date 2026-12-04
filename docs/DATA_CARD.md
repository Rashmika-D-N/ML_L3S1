# Data Card: Sri Lanka UGC University Admission Z-Score Cutoffs

## Dataset Overview
* **Title:** Sri Lanka State University Admission Minimum Z-Score Cutoffs (Multi-Year)
* **Source:** University Grants Commission (UGC) of Sri Lanka ([ugc.ac.lk](https://www.ugc.ac.lk))
* **Geographic Scope:** All 25 administrative districts of Sri Lanka
* **Academic Years Covered:** *(To be updated after full PDF ingestion)*
* **Total Records:** *(To be updated after full PDF ingestion)*

## Schema / Column Descriptions

| Column | Type | Description |
| :--- | :--- | :--- |
| `academic_year` | string | Academic year of admission (e.g., `2024/2025`) |
| `exam_year` | int | G.C.E. A/L examination year (e.g., `2024`) |
| `district` | string | Sri Lankan administrative district (25 districts) |
| `course_code` | string | Official UGC course-university code (e.g., `001A`, `008G`, `117G`) |
| `course_name` | string | Name of the degree program / course of study |
| `university` | string | State university or institute offering the course |
| `is_all_island_merit` | bool | `True` if marked with `*` (100% All-Island Merit Basis, same cutoff across districts) |
| `has_aptitude_test` | bool | `True` if marked with `#` (Practical / Aptitude Test required) |
| `z_score` | float / null | Minimum Z-score required for selection (`NaN` when `is_nqc` is `True`) |
| `is_nqc` | bool | `True` if marked `NQC` (No Qualified Candidates) |

## Meaning of `NQC` (No Qualified Candidates)
Per UGC official notes, `NQC` occurs for one of three reasons:
1. The district quota for the course has already been filled by students from that district.
2. Places in that course/university were filled by higher Z-score students from other districts.
3. No candidates from that district met the minimum admission requirements.

## Known Limitations
* **Language Medium Restrictions:** Some courses are not conducted in all three languages (Sinhala, Tamil, English), so obtaining the minimum Z-score does not guarantee selection for every medium.
* **Policy & Intake Changes:** Annual UGC seat-intake expansions or new course introductions are not explicitly encoded in the raw cutoff tables.
* **Post-Rescrutiny vs. Pre-Rescrutiny:** Cutoffs reflect the official tables published by UGC for each respective academic year.
