"""
main.py API tests with FastAPI's TestClient. The model is mocked; real PDF
parsing is used for valid files so the upload path is tested for real.
"""

import json

import pytest
from fastapi.testclient import TestClient

import main


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    main.DOCUMENTS.clear()
    main._hits.clear()
    monkeypatch.setitem(main.RATE_LIMITS, "upload", 1000)
    monkeypatch.setitem(main.RATE_LIMITS, "ask", 1000)
    yield
    main.DOCUMENTS.clear()
    main._hits.clear()


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def llm_calls(monkeypatch):
    calls = []

    def fake_answer(context, question, filename, history):
        calls.append({"context": context, "question": question, "filename": filename, "history": history})
        return f"answer to: {question}"

    monkeypatch.setattr(main, "answer_question", fake_answer)
    return calls


def upload(client, data: bytes, name="doc.pdf", ctype="application/pdf"):
    return client.post("/api/upload", files={"file": (name, data, ctype)})


@pytest.fixture
def doc_id(client, golden_pdf_bytes):
    r = upload(client, golden_pdf_bytes, "kestrel_handbook.pdf")
    assert r.status_code == 200, r.text
    return r.json()["doc_id"]


# ---------------------------------------------------------------- frontend
def test_root_serves_the_app(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "<title>Ask Your PDF</title>" in r.text


# ---------------------------------------------------------------- upload
def test_upload_valid_pdf(client, golden_pdf_bytes):
    r = upload(client, golden_pdf_bytes, "kestrel_handbook.pdf")
    assert r.status_code == 200
    body = r.json()
    assert body["filename"] == "kestrel_handbook.pdf"
    assert body["page_count"] == 4
    assert body["ocr_pages_used"] == 0
    assert body["indexed"] is False and body["truncated"] is False
    assert body["preview"].startswith("[Page 1]")
    assert len(body["preview"]) <= 800
    assert body["doc_id"] in main.DOCUMENTS


def test_upload_rejects_non_pdf(client):
    r = upload(client, b"hello", "notes.txt", "text/plain")
    assert r.status_code == 400
    assert r.json()["detail"] == "Please upload a PDF file."


def test_upload_accepts_pdf_extension_with_generic_content_type(client, golden_pdf_bytes):
    assert upload(client, golden_pdf_bytes, "doc.PDF", "application/octet-stream").status_code == 200


def test_upload_rejects_empty_file(client):
    r = upload(client, b"")
    assert r.status_code == 400
    assert r.json()["detail"] == "Uploaded file is empty."


def test_upload_rejects_oversized_file(client, monkeypatch, golden_pdf_bytes):
    monkeypatch.setattr(main, "MAX_UPLOAD_MB", 0)
    r = upload(client, golden_pdf_bytes)
    assert r.status_code == 413
    assert "File too large" in r.json()["detail"]


def test_upload_rejects_corrupt_pdf(client):
    r = upload(client, b"not a pdf at all" * 10)
    assert r.status_code == 422
    assert r.json()["detail"].startswith("Could not extract text")


def test_upload_rejects_pdf_with_no_text(client, monkeypatch):
    monkeypatch.setattr(main, "extract_text_from_pdf",
                        lambda b: {"pages": [], "full_text": "  ", "page_count": 1, "ocr_pages_used": 1})
    r = upload(client, b"%PDF-fake")
    assert r.status_code == 422
    assert "No text could be extracted" in r.json()["detail"]


def test_long_document_gets_a_retrieval_index(client, monkeypatch, golden_pdf_bytes):
    monkeypatch.setattr(main, "MAX_CONTEXT_CHARS", 100)
    monkeypatch.setattr(main, "build_index", lambda pages: {"chunks": ["c"], "vectors": "v"})
    body = upload(client, golden_pdf_bytes).json()
    assert body["indexed"] is True and body["truncated"] is False
    assert main.DOCUMENTS[body["doc_id"]]["index"] == {"chunks": ["c"], "vectors": "v"}


def test_index_failure_falls_back_to_truncation(client, monkeypatch, golden_pdf_bytes):
    def broken(pages):
        raise RuntimeError("embedding quota exceeded")

    monkeypatch.setattr(main, "MAX_CONTEXT_CHARS", 100)
    monkeypatch.setattr(main, "build_index", broken)
    r = upload(client, golden_pdf_bytes)
    assert r.status_code == 200
    assert r.json()["indexed"] is False and r.json()["truncated"] is True


def test_documents_endpoint_lists_uploads(client, doc_id):
    assert client.get("/api/documents").json() == [
        {"doc_id": doc_id, "filename": "kestrel_handbook.pdf", "page_count": 4}
    ]


# ---------------------------------------------------------------- ask
def ask(client, doc_id, question, history=None):
    data = {"doc_id": doc_id, "question": question}
    if history is not None:
        data["history"] = history if isinstance(history, str) else json.dumps(history)
    return client.post("/api/ask", data=data)


def test_ask_returns_answer_using_full_text(client, doc_id, llm_calls):
    r = ask(client, doc_id, "When was it founded?")
    assert r.status_code == 200
    assert r.json() == {"answer": "answer to: When was it founded?"}
    call = llm_calls[0]
    assert call["filename"] == "kestrel_handbook.pdf"
    assert "founded in 2014" in call["context"]
    assert call["history"] == []


def test_ask_unknown_document_is_404(client, llm_calls):
    r = ask(client, "missing-id", "q")
    assert r.status_code == 404
    assert llm_calls == []


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_ask_blank_question_is_400(client, doc_id, llm_calls, question):
    r = ask(client, doc_id, question)
    # FastAPI rejects a missing/empty form field with 422; whitespace hits the app's own 400.
    assert r.status_code in (400, 422)
    assert llm_calls == []


def test_ask_keeps_only_last_8_history_turns(client, doc_id, llm_calls):
    history = [{"role": "user" if i % 2 == 0 else "model", "text": f"turn {i}"} for i in range(12)]
    ask(client, doc_id, "q", history)
    sent = llm_calls[0]["history"]
    assert len(sent) == main.MAX_HISTORY_TURNS
    assert sent[0]["text"] == "turn 4" and sent[-1]["text"] == "turn 11"


@pytest.mark.parametrize("bad", ["not json", '{"role": "user"}', "42", '["a", 1, {"role": "user", "text": "ok"}]'])
def test_ask_ignores_malformed_history(client, doc_id, llm_calls, bad):
    r = ask(client, doc_id, "q", bad)
    assert r.status_code == 200
    assert all(isinstance(t, dict) for t in llm_calls[0]["history"])


def test_ask_uses_retrieval_when_document_is_indexed(client, doc_id, llm_calls, monkeypatch):
    main.DOCUMENTS[doc_id]["index"] = {"fake": True}
    monkeypatch.setattr(main, "retrieve", lambda index, q: f"retrieved for {q}")
    ask(client, doc_id, "parental leave?")
    assert llm_calls[0]["context"] == "retrieved for parental leave?"


def test_llm_failure_is_502(client, doc_id, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    monkeypatch.setattr(main, "answer_question", boom)
    r = ask(client, doc_id, "q")
    assert r.status_code == 502
    assert r.json()["detail"] == "LLM call failed: 429 RESOURCE_EXHAUSTED"


# ---------------------------------------------------------------- rate limiting
def test_ask_rate_limit_returns_429(client, doc_id, llm_calls, monkeypatch):
    monkeypatch.setitem(main.RATE_LIMITS, "ask", 3)
    codes = [ask(client, doc_id, f"q{i}").status_code for i in range(4)]
    assert codes == [200, 200, 200, 429]
    assert len(llm_calls) == 3


def test_upload_and_ask_limits_are_separate(client, golden_pdf_bytes, llm_calls, monkeypatch):
    monkeypatch.setitem(main.RATE_LIMITS, "upload", 1)
    first = upload(client, golden_pdf_bytes)
    assert first.status_code == 200
    assert upload(client, golden_pdf_bytes).status_code == 429
    assert ask(client, first.json()["doc_id"], "q").status_code == 200


def test_rate_limit_window_slides(client, doc_id, llm_calls, monkeypatch):
    monkeypatch.setitem(main.RATE_LIMITS, "ask", 1)
    now = [1000.0]
    monkeypatch.setattr(main.time, "monotonic", lambda: now[0])
    assert ask(client, doc_id, "a").status_code == 200
    assert ask(client, doc_id, "b").status_code == 429
    now[0] += 61
    assert ask(client, doc_id, "c").status_code == 200
