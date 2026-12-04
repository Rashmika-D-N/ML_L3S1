# Data Card: Sri Lanka UGC University Admission Z-Score Cutoffs (2016/2017 – 2024/2025)

## Dataset Overview
* **Title:** Sri Lanka State University Admission Minimum Z-Score Cutoffs (Multi-Year)
* **Source:** University Grants Commission (UGC) of Sri Lanka ([ugc.ac.lk](https://www.ugc.ac.lk)) — official annual Minimum "Z" Score Cutoff Tables (English editions)
* **Geographic Scope:** All **25 administrative districts** of Sri Lanka
* **Academic Years Covered:** **8 academic years** (`2016/2017`, `2018/2019`, `2019/2020`, `2020/2021`, `2021/2022`, `2022/2023`, `2023/2024`, `2024/2025`), including both **New Syllabus** and **Old Syllabus** tables for `2019/2020` and `2020/2021`
* **Total Records:** **60,725** district-course-year records (**47,105** numeric Z-score cutoffs + **13,620** `NQC` records)
* **Coverage:** **21** state universities / campuses / institutes and **150** canonical degree programs
* **Z-Score Range:** `-1.1132` to `3.3105` (mean: `1.2046`)

## Records by Academic Year & Syllabus

| Academic Year | Syllabus | Total Rows | Numeric Cutoffs | `NQC` Rows |
| :--- | :--- | ---: | ---: | ---: |
| 2016/2017 | STANDARD | 5,325 | 4,179 | 1,146 |
| 2018/2019 | STANDARD | 5,550 | 4,382 | 1,168 |
| 2019/2020 | NEW | 5,700 | 4,270 | 1,430 |
| 2019/2020 | OLD | 5,700 | 4,006 | 1,694 |
| 2020/2021 | NEW | 6,175 | 5,006 | 1,169 |
| 2020/2021 | OLD | 6,175 | 3,299 | 2,876 |
| 2021/2022 | STANDARD | 6,375 | 5,368 | 1,007 |
| 2022/2023 | STANDARD | 6,525 | 5,509 | 1,016 |
| 2023/2024 | STANDARD | 6,550 | 5,503 | 1,047 |
| 2024/2025 | STANDARD | 6,650 | 5,583 | 1,067 |

## Schema / Column Descriptions

| Column | Type | Description |
| :--- | :--- | :--- |
| `academic_year` | string | Academic year of university admission (e.g., `2024/2025`) |
| `exam_year` | int | Corresponding G.C.E. A/L examination year (e.g., `2024`) |
| `syllabus` | string | `STANDARD`, `NEW`, or `OLD` (reflecting the 2019 & 2020 dual-syllabus A/L cohorts) |
| `district` | string | Sri Lankan administrative district (25 canonical uppercase names) |
| `course_name` | string | Canonical name of the degree program / course of study |
| `university` | string | Canonical state university, campus, or institute name |
| `is_all_island_merit` | bool | `True` if marked with `*` (100% All-Island Merit Basis — uniform cutoff across districts) |
| `has_aptitude_test` | bool | `True` if marked with `#` (Practical / Aptitude Test required) |
| `z_score` | float / null | Minimum Z-score required for selection (`NaN` when `is_nqc` is `True`) |
| `is_nqc` | bool | `True` if marked `NQC` (No Qualified Candidates) |
| `source_file` | string | Source UGC PDF filename |
| `source_page` | int | Page number in the source PDF |

## Data Collection & Cleaning Notes
* Extracted directly from official native vector UGC PDFs using `pdfplumber` with coordinate-based reconstruction of 90°-rotated column headers (**0 cell parse errors** across 61,425 parsed cells).
* Applied the official `2022/2023` revised 5th-page addendum as an override (removing 700 superseded rows).
* Canonicalized institutional renamings and minor PDF typos across years (e.g., *Vavuniya Campus of the University of Jaffna* → *University of Vavuniya, Sri Lanka*; *University of Colomobo* → *University of Colombo*; standardized `&` vs `AND` in course names).

## Meaning of `NQC` (No Qualified Candidates)
Per UGC official notes, `NQC` occurs for one of three reasons:
1. The district quota for the course has already been filled by students from that district.
2. Places in that course/university were filled by higher Z-score students from other districts.
3. No candidates from that district met the minimum admission requirements.

## Known Limitations
* **2017/2018 Academic Year Omitted:** Only a scanned screenshot PDF was available for `2017/2018`; to guarantee 100% numeric accuracy with zero OCR errors, it was excluded from the compiled dataset.
* **Language Medium Restrictions:** Certain courses are not conducted in all three languages (Sinhala, Tamil, English), so achieving the minimum Z-score does not guarantee admission for all language media.
* **Unobserved Exogenous Factors:** Annual UGC seat-intake expansions, new degree launches, and job-market demand shifts are not explicitly recorded in the raw cutoff tables.
