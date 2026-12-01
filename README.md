# Ask Your PDF

Upload a PDF (text-based or scanned), then ask questions about it. Answers are grounded in the document and cite the page.

**Stack:** FastAPI · pdfplumber + Tesseract OCR fallback · Google Gemini API · plain HTML/CSS/JS frontend

## How it works
1. `pdf_utils.py` extracts text page by page with `pdfplumber`; pages with little text are rasterized and OCR'd with `pytesseract`.
2. `llm.py` sends the extracted text plus your question to Gemini with a prompt that restricts answers to the document.
3. `main.py` exposes `/api/upload` and `/api/ask` and serves `static/index.html`.

Short documents go into the prompt whole. Documents over ~60k characters are split into chunks, embedded with Gemini embeddings, and only the most relevant chunks are retrieved for each question (RAG, `rag.py`). Documents are held in memory, so they are lost when the server restarts.

## Run locally
System dependencies (OCR only):
```bash
# Debian/Ubuntu
sudo apt-get install -y tesseract-ocr poppler-utils
# macOS
brew install tesseract poppler
# Windows: install Tesseract and Poppler, and add both to PATH
```

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # add your GEMINI_API_KEY
uvicorn main:app --reload
```
Open http://127.0.0.1:8000

## Docker
```bash
docker build -t ask-your-pdf .
docker run -p 8000:8000 --env-file .env ask-your-pdf
```

## Roadmap
- [x] Markdown answers, follow-up questions, rate limiting
- [x] RAG for large PDFs
- [ ] Page citations with highlights, streaming answers
- [ ] Persistent storage (vector DB), user accounts
