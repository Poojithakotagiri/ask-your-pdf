import json
import os
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException, Form, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

from pdf_utils import extract_text_from_pdf
from llm import answer_question, MAX_CONTEXT_CHARS
from rag import build_index, retrieve

load_dotenv()

app = FastAPI(title="PDF Q&A - Stage 1")

# In-memory store: doc_id -> {filename, full_text, page_count, ocr_pages_used}
# Fine for Stage 1 / local use. Swap for a real DB or vector store in later stages.
DOCUMENTS: dict[str, dict] = {}

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "10"))

# Simple in-memory rate limiter (per client IP, sliding 60s window).
# Behind a proxy/host like Render, request.client.host may be the proxy's IP;
# use a library such as slowapi for something sturdier.
RATE_LIMITS = {
    "upload": int(os.environ.get("UPLOADS_PER_MIN", "5")),
    "ask": int(os.environ.get("ASKS_PER_MIN", "20")),
}
_hits: dict[tuple[str, str], deque] = defaultdict(deque)
MAX_HISTORY_TURNS = 8


def check_rate_limit(request: Request, bucket: str) -> None:
    ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    q = _hits[(ip, bucket)]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE_LIMITS[bucket]:
        raise HTTPException(status_code=429, detail="Too many requests. Please wait a minute and try again.")
    q.append(now)


STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.post("/api/upload")
async def upload_pdf(request: Request, file: UploadFile = File(...)):
    check_rate_limit(request, "upload")
    if file.content_type != "application/pdf" and not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    file_bytes = await file.read()
    if len(file_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File too large (max {MAX_UPLOAD_MB} MB).")
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        result = extract_text_from_pdf(file_bytes)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not extract text: {e}")

    if not result["full_text"].strip():
        raise HTTPException(
            status_code=422,
            detail="No text could be extracted from this PDF (even with OCR).",
        )

    # Long documents: build a retrieval index instead of truncating.
    # If indexing fails (e.g. embedding quota), fall back to truncation.
    index = None
    if len(result["full_text"]) > MAX_CONTEXT_CHARS:
        try:
            index = build_index(result["pages"])
        except Exception:
            index = None

    doc_id = str(uuid.uuid4())
    DOCUMENTS[doc_id] = {
        "index": index,
        "filename": file.filename,
        "full_text": result["full_text"],
        "page_count": result["page_count"],
        "ocr_pages_used": result["ocr_pages_used"],
    }

    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "page_count": result["page_count"],
        "ocr_pages_used": result["ocr_pages_used"],
        "char_count": len(result["full_text"]),
        "indexed": index is not None,
        "truncated": index is None and len(result["full_text"]) > MAX_CONTEXT_CHARS,
        "preview": result["full_text"][:800],
    }


@app.post("/api/ask")
async def ask_question(
    request: Request,
    doc_id: str = Form(...),
    question: str = Form(...),
    history: str = Form("[]"),
):
    check_rate_limit(request, "ask")
    doc = DOCUMENTS.get(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found. Upload it again.")
    if not question.strip():
        raise HTTPException(status_code=400, detail="Question can't be empty.")

    try:
        turns = json.loads(history)
        if not isinstance(turns, list):
            turns = []
    except ValueError:
        turns = []
    turns = [t for t in turns if isinstance(t, dict)][-MAX_HISTORY_TURNS:]

    try:
        context = retrieve(doc["index"], question) if doc.get("index") else doc["full_text"]
        answer = answer_question(context, question, doc["filename"], turns)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {e}")

    return {"answer": answer}


@app.get("/api/documents")
async def list_documents():
    return [
        {"doc_id": k, "filename": v["filename"], "page_count": v["page_count"]}
        for k, v in DOCUMENTS.items()
    ]


# Serve the frontend
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def root():
    return FileResponse(str(STATIC_DIR / "index.html"))
