"""
PDF text extraction.

Strategy per page:
1. Try native text extraction with pdfplumber (fast, exact — works for
   text-based PDFs).
2. If a page yields little/no text (a common sign of a scanned image page),
   fall back to OCR: rasterize the page with pdf2image and run pytesseract
   on it.

This means a single PDF can mix text-based and scanned pages and still be
handled correctly page-by-page.
"""

import io
import pdfplumber
from pdf2image import convert_from_bytes
import pytesseract

MIN_CHARS_TO_TRUST_NATIVE_TEXT = 20


def extract_text_from_pdf(file_bytes: bytes) -> dict:
    """
    Returns:
        {
          "pages": [ {"page_number": 1, "text": "...", "method": "native"|"ocr"}, ... ],
          "full_text": "...",
          "page_count": int,
          "ocr_pages_used": int,
        }
    """
    pages_out = []
    ocr_pages_used = 0

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        page_count = len(pdf.pages)
        native_texts = []
        for page in pdf.pages:
            text = page.extract_text() or ""
            native_texts.append(text.strip())

    # Pages that need OCR (native text too short / empty)
    needs_ocr_indices = [
        i for i, t in enumerate(native_texts) if len(t) < MIN_CHARS_TO_TRUST_NATIVE_TEXT
    ]

    ocr_results = {}
    if needs_ocr_indices:
        # Rasterize only the pages that need it, to keep this fast.
        images = convert_from_bytes(file_bytes, dpi=200)
        for i in needs_ocr_indices:
            if i < len(images):
                ocr_text = pytesseract.image_to_string(images[i])
                ocr_results[i] = ocr_text.strip()

    for i in range(page_count):
        if i in ocr_results:
            pages_out.append({
                "page_number": i + 1,
                "text": ocr_results[i],
                "method": "ocr",
            })
            ocr_pages_used += 1
        else:
            pages_out.append({
                "page_number": i + 1,
                "text": native_texts[i],
                "method": "native",
            })

    full_text = "\n\n".join(
        f"[Page {p['page_number']}]\n{p['text']}" for p in pages_out if p["text"]
    )

    return {
        "pages": pages_out,
        "full_text": full_text,
        "page_count": page_count,
        "ocr_pages_used": ocr_pages_used,
    }
