"""
Stage 2: retrieval (RAG) for long documents.

Pages are split into overlapping chunks, each chunk is embedded with Gemini's
embedding model, and at question time the most similar chunks are retrieved and
sent to the LLM instead of the whole document. Chunks keep their page number so
answers can still cite pages.
"""

import os
import numpy as np
from google import genai

EMBED_MODEL = os.environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-001")
CHUNK_CHARS = 1200
CHUNK_OVERLAP = 200
MAX_CHUNKS = 600          # safety cap so one huge PDF can't burn the free quota
EMBED_BATCH = 50
TOP_K = 6


def chunk_pages(pages: list[dict]) -> list[dict]:
    """pages: [{"page_number": int, "text": str}] -> [{"page": int, "text": str}]"""
    chunks = []
    step = CHUNK_CHARS - CHUNK_OVERLAP
    for p in pages:
        text = (p.get("text") or "").strip()
        for start in range(0, len(text), step):
            piece = text[start:start + CHUNK_CHARS].strip()
            if len(piece) > 30:
                chunks.append({"page": p["page_number"], "text": piece})
    return chunks[:MAX_CHUNKS]


def embed_texts(texts: list[str], task_type: str) -> np.ndarray:
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i:i + EMBED_BATCH]
        resp = client.models.embed_content(
            model=EMBED_MODEL, contents=batch, config={"task_type": task_type}
        )
        vectors.extend(e.values for e in resp.embeddings)
    arr = np.array(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(norms, 1e-9, None)


def build_index(pages: list[dict]) -> dict:
    chunks = chunk_pages(pages)
    if not chunks:
        raise ValueError("No text chunks to index.")
    vectors = embed_texts([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    return {"chunks": chunks, "vectors": vectors}


def retrieve(index: dict, question: str, k: int = TOP_K) -> str:
    """Return the top-k chunks, in page order, formatted with [Page N] markers."""
    q = embed_texts([question], "RETRIEVAL_QUERY")[0]
    scores = index["vectors"] @ q
    top = np.argsort(scores)[::-1][:k]
    picked = sorted((index["chunks"][i] for i in top), key=lambda c: c["page"])
    return "\n\n".join(f"[Page {c['page']}]\n{c['text']}" for c in picked)
