"""pdf_utils.extract_text_from_pdf: native text, OCR fallback, mixed pages, errors."""

import io

import pytest
from fpdf import FPDF

import pdf_utils
from pdf_utils import extract_text_from_pdf


def make_pdf(pages: list[str]) -> bytes:
    """Build a PDF in memory; an empty string makes a page with no text."""
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 8, text)
    buf = io.BytesIO()
    pdf.output(buf)
    return buf.getvalue()


@pytest.fixture
def fake_ocr(monkeypatch):
    """Replace poppler + tesseract so OCR tests run anywhere, quickly."""
    calls = {"rasterized": 0, "ocr": []}

    def fake_convert(file_bytes, dpi):
        calls["rasterized"] += 1
        import pdfplumber
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            return [f"image-of-page-{i + 1}" for i in range(len(pdf.pages))]

    def fake_tesseract(image):
        calls["ocr"].append(image)
        return f"  OCR text from {image}  "

    monkeypatch.setattr(pdf_utils, "convert_from_bytes", fake_convert)
    monkeypatch.setattr(pdf_utils.pytesseract, "image_to_string", fake_tesseract)
    return calls


def test_native_text_is_extracted_per_page(golden_pdf_bytes, fake_ocr):
    result = extract_text_from_pdf(golden_pdf_bytes)
    assert result["page_count"] == 4
    assert result["ocr_pages_used"] == 0
    assert fake_ocr["rasterized"] == 0, "OCR must not run when every page has text"
    assert [p["method"] for p in result["pages"]] == ["native"] * 4
    assert [p["page_number"] for p in result["pages"]] == [1, 2, 3, 4]
    assert "founded in 2014" in result["pages"][0]["text"]


def test_full_text_has_page_markers_in_order(golden_pdf_bytes):
    full = extract_text_from_pdf(golden_pdf_bytes)["full_text"]
    positions = [full.index(f"[Page {n}]") for n in range(1, 5)]
    assert positions == sorted(positions)
    assert full.startswith("[Page 1]\n")


def test_blank_pages_fall_back_to_ocr(fake_ocr):
    result = extract_text_from_pdf(make_pdf(["", ""]))
    assert result["ocr_pages_used"] == 2
    assert [p["method"] for p in result["pages"]] == ["ocr", "ocr"]
    assert result["pages"][0]["text"] == "OCR text from image-of-page-1"  # stripped


def test_mixed_pdf_only_ocrs_pages_without_text(fake_ocr):
    native = "This page has plenty of real, selectable text on it."
    result = extract_text_from_pdf(make_pdf([native, "", native]))
    assert [p["method"] for p in result["pages"]] == ["native", "ocr", "native"]
    assert fake_ocr["ocr"] == ["image-of-page-2"], "only page 2 should be OCR'd"
    assert result["ocr_pages_used"] == 1


def test_short_native_text_is_not_trusted(fake_ocr):
    # Fewer than MIN_CHARS_TO_TRUST_NATIVE_TEXT characters -> treated as scanned.
    short = "x" * (pdf_utils.MIN_CHARS_TO_TRUST_NATIVE_TEXT - 5)
    result = extract_text_from_pdf(make_pdf([short]))
    assert result["pages"][0]["method"] == "ocr"


def test_pages_with_no_text_even_after_ocr_are_left_out_of_full_text(monkeypatch, fake_ocr):
    monkeypatch.setattr(pdf_utils.pytesseract, "image_to_string", lambda image: "   ")
    result = extract_text_from_pdf(make_pdf(["", ""]))
    assert result["full_text"] == ""
    assert result["page_count"] == 2


def test_corrupt_bytes_raise():
    with pytest.raises(Exception):
        extract_text_from_pdf(b"definitely not a pdf")
