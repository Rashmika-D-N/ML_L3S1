"""Course requirements verified against section 2.2 of the 2025/26 UGC handbook."""

from dataclasses import dataclass
from itertools import permutations


HANDBOOK_YEAR = "2025/2026"
HANDBOOK_URL = "https://www.ugc.ac.lk/downloads/admissions/Handbook_2025_26/student_handbook_english.pdf"
GRADE_ORDER = ("F", "S", "C", "B", "A")
COMBINED_MATHS = "Combined Mathematics"
HIGHER_MATHS = "Higher Mathematics"
PHYSICS = "Physics"
CHEMISTRY = "Chemistry"
BIOLOGY = "Biology"
ICT = "Information & Communication Technology"
MATHEMATICS = "Mathematics"

# Each slot consumes a distinct A/L subject. An empty subject list accepts any subject.
Slot = tuple[str, tuple[str, ...]]


@dataclass(frozen=True)
class CourseRule:
    code: str
    page: int
    slots: tuple[Slot, Slot, Slot]
    additional_check: str = ""

    def matches(self, grades: dict[str, str]) -> bool:
        return any(
            all(
                (not choices or subject in choices)
                and GRADE_ORDER.index(grades[subject]) >= GRADE_ORDER.index(minimum)
                for subject, (minimum, choices) in zip(subjects, self.slots)
            )
            for subjects in permutations(grades)
        )

    @property
    def url(self) -> str:
        return f"{HANDBOOK_URL}#page={self.page + 7}"


CHEMISTRY_COMBINATION = (("S", (COMBINED_MATHS,)), ("S", (PHYSICS,)), ("S", (CHEMISTRY,)))
ICT_COMBINATION = (("S", (COMBINED_MATHS,)), ("S", (PHYSICS,)), ("S", (ICT,)))
COMPUTING_SUBJECTS = (COMBINED_MATHS, PHYSICS, HIGHER_MATHS, CHEMISTRY, ICT)
COMPUTING_GRADE = ("C", (COMBINED_MATHS, PHYSICS, HIGHER_MATHS))
COMPUTER_SCIENCE_SLOTS = (COMPUTING_GRADE, ("S", (*COMPUTING_SUBJECTS, MATHEMATICS)), ("S", (*COMPUTING_SUBJECTS, MATHEMATICS)))
MEDICINE_SUBJECTS = (BIOLOGY, CHEMISTRY, PHYSICS)
TECH_THIRD_SUBJECTS = (
    "Economics", "Geography", "Home Economics", "English", "Communication and Media Studies",
    ICT, "Art", "Business Studies", "Agricultural Science", "Accounting", MATHEMATICS,
)
STATS_SUBJECTS = (BIOLOGY, CHEMISTRY, PHYSICS, "Agricultural Science", MATHEMATICS, HIGHER_MATHS, ICT)
PHYSICAL_SCIENCE_SUBJECTS = ("Agricultural Science", COMBINED_MATHS, BIOLOGY, HIGHER_MATHS, CHEMISTRY, PHYSICS)

COURSE_RULES = {
    "MEDICINE": CourseRule("001", 50, (("C", MEDICINE_SUBJECTS), ("C", MEDICINE_SUBJECTS), ("S", MEDICINE_SUBJECTS))),
    "PHARMACY": CourseRule("051", 58, (("C", (CHEMISTRY,)), ("S", (PHYSICS,)), ("S", (BIOLOGY,))), "O/L English at S or above"),
    "ENGINEERING": CourseRule("008", 68, CHEMISTRY_COMBINATION),
    "ENGINEERING (EM)": CourseRule("009", 69, CHEMISTRY_COMBINATION),
    "ENGINEERING (TM)": CourseRule("010", 69, CHEMISTRY_COMBINATION),
    "TRANSPORT MANAGEMENT & LOGISTICS ENGINEERING (TMLE)": CourseRule("057", 69, CHEMISTRY_COMBINATION),
    "PHYSICAL SCIENCE": CourseRule("013", 70, (("S", (COMBINED_MATHS, HIGHER_MATHS)), ("S", (CHEMISTRY, PHYSICS)), ("S", PHYSICAL_SCIENCE_SUBJECTS))),
    "COMPUTER SCIENCE": CourseRule("012", 70, COMPUTER_SCIENCE_SLOTS),
    "INDUSTRIAL STATISTICS & MATHEMATICAL FINANCE": CourseRule("059", 72, (("S", (COMBINED_MATHS,)), ("S", (HIGHER_MATHS, PHYSICS, CHEMISTRY, ICT)), ("S", (HIGHER_MATHS, PHYSICS, CHEMISTRY, ICT)))),
    "STATISTICS & OPERATIONS RESEARCH": CourseRule("060", 73, (("S", (COMBINED_MATHS,)), ("S", STATS_SUBJECTS), ("S", STATS_SUBJECTS))),
    "PHYSICAL SCIENCE - ICT": CourseRule("108", 73, ICT_COMBINATION),
    "ARTIFICIAL INTELLIGENCE": CourseRule("117", 74, COMPUTER_SCIENCE_SLOTS),
    "DATA SCIENCE": CourseRule("136", 75, (COMPUTING_GRADE, ("S", COMPUTING_SUBJECTS), ("S", COMPUTING_SUBJECTS)), "O/L English at C or above"),
    "ENGINEERING TECHNOLOGY (ET)": CourseRule("102", 77, (("S", ("Engineering Technology",)), ("S", ("Science for Technology",)), ("S", TECH_THIRD_SUBJECTS))),
    "BIOSYSTEMS TECHNOLOGY (BST)": CourseRule("103", 79, (("S", ("Biosystems Technology",)), ("S", ("Science for Technology",)), ("S", TECH_THIRD_SUBJECTS))),
    "INFORMATION TECHNOLOGY (IT)": CourseRule("026", 83, (("C", (HIGHER_MATHS, COMBINED_MATHS, MATHEMATICS, PHYSICS)), ("S", ()), ("S", ()))),
    "SOFTWARE ENGINEERING": CourseRule("099", 103, (("S", (COMBINED_MATHS,)), ("S", (PHYSICS,)), ("S", (CHEMISTRY, HIGHER_MATHS, ICT)))),
}
