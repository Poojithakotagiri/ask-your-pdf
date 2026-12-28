"""
Unit-test setup: makes the app modules (main, llm, rag, pdf_utils) importable
and provides fakes so no test touches the network or the real Gemini API.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

APP_DIR = Path(__file__).resolve().parents[3]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


class FakeGenaiClient:
    """Stands in for google.genai.Client; records every call it receives."""

    def __init__(self, answer="fake answer", embed_dim=4):
        self.answer = answer
        self.embed_dim = embed_dim
        self.generate_calls = []
        self.embed_calls = []
        self.models = SimpleNamespace(generate_content=self._generate, embed_content=self._embed)

    def _generate(self, **kwargs):
        self.generate_calls.append(kwargs)
        return SimpleNamespace(text=self.answer)

    def _embed(self, model, contents, config):
        self.embed_calls.append({"model": model, "contents": list(contents), "config": config})
        # Deterministic vectors: text length on axis 0, ones elsewhere.
        return SimpleNamespace(embeddings=[
            SimpleNamespace(values=[float(len(t))] + [1.0] * (self.embed_dim - 1)) for t in contents
        ])


@pytest.fixture
def fake_client(monkeypatch):
    """Patch genai.Client in llm.py and rag.py with one shared fake."""
    import llm
    import rag

    client = FakeGenaiClient()
    monkeypatch.setattr(llm.genai, "Client", lambda **_: client)
    monkeypatch.setattr(rag.genai, "Client", lambda **_: client)
    return client


@pytest.fixture
def golden_pdf_bytes() -> bytes:
    return (APP_DIR / "qa" / "data" / "kestrel_handbook.pdf").read_bytes()
