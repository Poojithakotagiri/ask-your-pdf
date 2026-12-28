"""rag.py: chunking, embedding (batched + normalised), indexing and retrieval."""

import numpy as np
import pytest

import rag
from rag import build_index, chunk_pages, embed_texts, retrieve


# ---------------------------------------------------------------- chunking
def test_short_page_is_one_chunk_with_its_page_number():
    chunks = chunk_pages([{"page_number": 7, "text": "A" * 100}])
    assert chunks == [{"page": 7, "text": "A" * 100}]


def test_long_page_is_split_with_overlap():
    text = "".join(chr(65 + i % 26) for i in range(3000))
    chunks = chunk_pages([{"page_number": 1, "text": text}])
    step = rag.CHUNK_CHARS - rag.CHUNK_OVERLAP
    assert len(chunks) == len(range(0, 3000, step))
    assert all(len(c["text"]) <= rag.CHUNK_CHARS for c in chunks)
    # The end of each chunk is repeated at the start of the next one.
    assert chunks[0]["text"][-rag.CHUNK_OVERLAP:] == chunks[1]["text"][:rag.CHUNK_OVERLAP]


def test_tiny_and_empty_pieces_are_dropped():
    chunks = chunk_pages([
        {"page_number": 1, "text": "too short"},
        {"page_number": 2, "text": ""},
        {"page_number": 3, "text": None},
        {"page_number": 4, "text": "long enough to keep, more than thirty characters"},
    ])
    assert [c["page"] for c in chunks] == [4]


def test_chunk_count_is_capped(monkeypatch):
    monkeypatch.setattr(rag, "MAX_CHUNKS", 3)
    pages = [{"page_number": i, "text": "x" * 500} for i in range(1, 10)]
    assert len(chunk_pages(pages)) == 3


# ---------------------------------------------------------------- embeddings
def test_embeddings_are_unit_length(fake_client):
    vecs = embed_texts(["short", "a much longer piece of text"], "RETRIEVAL_DOCUMENT")
    assert vecs.shape == (2, fake_client.embed_dim)
    assert vecs.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, rtol=1e-6)


def test_embeddings_are_sent_in_batches(fake_client, monkeypatch):
    monkeypatch.setattr(rag, "EMBED_BATCH", 2)
    embed_texts([f"text {i}" for i in range(5)], "RETRIEVAL_DOCUMENT")
    assert [len(c["contents"]) for c in fake_client.embed_calls] == [2, 2, 1]
    assert all(c["config"] == {"task_type": "RETRIEVAL_DOCUMENT"} for c in fake_client.embed_calls)
    assert all(c["model"] == rag.EMBED_MODEL for c in fake_client.embed_calls)


# ---------------------------------------------------------------- index + retrieve
def test_build_index_keeps_chunks_and_vectors_aligned(fake_client):
    pages = [{"page_number": n, "text": f"Page {n} text that is long enough to keep."} for n in (1, 2, 3)]
    index = build_index(pages)
    assert len(index["chunks"]) == len(index["vectors"]) == 3
    assert fake_client.embed_calls[0]["config"]["task_type"] == "RETRIEVAL_DOCUMENT"


def test_build_index_rejects_documents_without_usable_text(fake_client):
    with pytest.raises(ValueError):
        build_index([{"page_number": 1, "text": "tiny"}])


def _index(vectors, pages):
    chunks = [{"page": p, "text": f"chunk on page {p}"} for p in pages]
    v = np.array(vectors, dtype=np.float32)
    return {"chunks": chunks, "vectors": v / np.linalg.norm(v, axis=1, keepdims=True)}


def test_retrieve_returns_most_similar_chunks_in_page_order(monkeypatch):
    # Query points along axis 0; pages 9 and 2 are the closest matches.
    index = _index([[1, 0], [0, 1], [0.9, 0.1], [0.2, 0.8]], pages=[9, 5, 2, 7])
    monkeypatch.setattr(rag, "embed_texts", lambda texts, task: np.array([[1.0, 0.0]], dtype=np.float32))
    context = retrieve(index, "question", k=2)
    assert context == "[Page 2]\nchunk on page 2\n\n[Page 9]\nchunk on page 9"


def test_retrieve_uses_query_task_type(monkeypatch):
    seen = {}

    def fake_embed(texts, task):
        seen["task"] = task
        return np.array([[1.0, 0.0]], dtype=np.float32)

    monkeypatch.setattr(rag, "embed_texts", fake_embed)
    retrieve(_index([[1, 0]], pages=[1]), "q")
    assert seen["task"] == "RETRIEVAL_QUERY"


def test_retrieve_with_k_larger_than_index_returns_everything(monkeypatch):
    monkeypatch.setattr(rag, "embed_texts", lambda texts, task: np.array([[1.0, 0.0]], dtype=np.float32))
    context = retrieve(_index([[1, 0], [0, 1]], pages=[3, 1]), "q", k=10)
    assert context.count("[Page") == 2
    assert context.index("[Page 1]") < context.index("[Page 3]")
