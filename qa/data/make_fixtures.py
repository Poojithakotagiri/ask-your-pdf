"""
Builds the PDFs the test suite uploads.

* kestrel_handbook.pdf - the "golden" document. It is about a made-up company,
  so the model cannot answer from what it already knows: a correct answer
  has to come from the PDF.
* Bad inputs (empty, corrupt, not-a-PDF, oversized) are generated into a temp
  folder at test time so the repo stays small.

Run directly to regenerate the golden PDF:  python data/make_fixtures.py
"""

from pathlib import Path

from fpdf import FPDF

DATA_DIR = Path(__file__).resolve().parent
GOLDEN_PDF = DATA_DIR / "kestrel_handbook.pdf"

# One entry per page. Every fact here is used by data/golden_set.json,
# so if you edit a fact, update the matching question too.
PAGES = [
    (
        "Kestrel Robotics - Employee Handbook 2026",
        [
            "1. About the company",
            "Kestrel Robotics Pvt Ltd was founded in 2014 in Pune by Meera Ranade "
            "and Tomas Albrecht. The head office is at 42 Riverside Avenue, Pune.",
            "As of March 2026 the company employs 318 people across three sites: "
            "Pune, Bengaluru and Rotterdam.",
            "Our flagship product is the Heron X2, an autonomous warehouse picking "
            "robot that can lift up to 25 kg per pick.",
            "Mission: make warehouse work safer by giving the heaviest, most "
            "repetitive tasks to robots.",
        ],
    ),
    (
        "Working hours and leave",
        [
            "2. Working hours",
            "Core hours are 10:00 to 16:00, Monday to Friday. Outside core hours "
            "employees may choose when they work.",
            "Employees may work remotely up to 2 days per week with their "
            "manager's approval.",
            "3. Leave",
            "Annual leave is 24 days per calendar year. Up to 6 unused days may be "
            "carried over into the next year; any further unused days are lost.",
            "Sick leave is 10 days per year. A medical certificate is required for "
            "absences longer than 3 consecutive days.",
            "Parental leave is 26 weeks for the primary caregiver and 4 weeks for "
            "the secondary caregiver, both fully paid.",
        ],
    ),
    (
        "Expenses, equipment and learning",
        [
            "4. Travel and expenses",
            "The meal allowance for domestic travel is INR 1,500 per day.",
            "Expense claims must be submitted within 30 days of the expense, "
            "through the FinTrack portal, with receipts attached.",
            "Flights longer than 6 hours may be booked in premium economy. All "
            "other flights are booked in economy.",
            "5. Equipment",
            "Laptops are replaced every 3 years. Lost or stolen equipment must be "
            "reported to IT within 24 hours.",
            "6. Learning",
            "Every employee has a learning budget of INR 40,000 per year for "
            "courses, books and conferences.",
        ],
    ),
    (
        "Security and safety",
        [
            "7. Information security",
            "Passwords must be at least 14 characters long. Multi-factor "
            "authentication is mandatory for all company accounts.",
            "Security incidents must be reported to security@kestrel-robotics.example "
            "within 1 hour of discovery.",
            "8. Robot test bays",
            "Safety glasses are mandatory in all robot test bays. A maximum of 4 "
            "people may be inside Bay C at any time.",
            "9. Emergencies",
            "The fire assembly point is Parking Lot B. The internal emergency "
            "number is extension 5555.",
        ],
    ),
]


def build_golden_pdf(path: Path = GOLDEN_PDF) -> Path:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    for title, paragraphs in PAGES:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.multi_cell(0, 10, title)
        pdf.ln(4)
        for para in paragraphs:
            is_heading = para[:2].rstrip(".").isdigit()
            pdf.set_font("Helvetica", "B" if is_heading else "", 13 if is_heading else 11)
            pdf.multi_cell(0, 6.5, para)
            pdf.ln(3)
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(path))
    return path


def build_bad_inputs(folder: Path, max_upload_mb: int) -> dict[str, Path]:
    """Files the app should reject, each with a clear message."""
    folder.mkdir(parents=True, exist_ok=True)

    empty = folder / "empty.pdf"
    empty.write_bytes(b"")

    corrupt = folder / "corrupt.pdf"
    corrupt.write_bytes(b"This is not really a PDF, it just has the extension.\n" * 20)

    not_pdf = folder / "notes.txt"
    not_pdf.write_text("Plain text file, should be refused before upload.")

    # A real PDF padded past the size limit. PDF readers ignore bytes after
    # %%EOF, so this is still a "valid" PDF, just too big.
    huge = folder / "huge.pdf"
    valid = GOLDEN_PDF.read_bytes() if GOLDEN_PDF.exists() else build_golden_pdf().read_bytes()
    target = (max_upload_mb + 1) * 1024 * 1024
    with huge.open("wb") as f:
        f.write(valid)
        f.write(b"\n%" + b"0" * (target - len(valid)) + b"\n")

    # A PDF with pages but no text at all (blank pages). OCR finds nothing.
    blank = folder / "blank.pdf"
    pdf = FPDF()
    pdf.add_page()
    pdf.add_page()
    pdf.output(str(blank))

    return {"empty": empty, "corrupt": corrupt, "not_pdf": not_pdf, "huge": huge, "blank": blank}


if __name__ == "__main__":
    print(f"Wrote {build_golden_pdf()}")
