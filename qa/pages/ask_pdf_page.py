"""
Page Object for the Ask Your PDF UI.

Tests talk to this class ("upload this", "ask that") instead of raw selectors,
so if the HTML changes only this file needs updating.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

from playwright.sync_api import Page, expect

ANSWER_TIMEOUT_MS = int(os.environ.get("QA_ANSWER_TIMEOUT_MS", "90000"))
UPLOAD_TIMEOUT_MS = int(os.environ.get("QA_UPLOAD_TIMEOUT_MS", "60000"))

# Errors worth retrying: rate limits and temporary upstream failures.
# A wrong answer is never retried; that would hide real problems.
TRANSIENT_ERROR = re.compile(r"429|too many requests|quota|resource.exhausted|rate.?limit|503|unavailable|overloaded|timed? ?out", re.I)


@dataclass
class AskResult:
    question: str
    text: str
    latency_s: float
    is_error: bool
    attempts: int = 1


class AskPdfPage:
    def __init__(self, page: Page):
        self.page = page
        self.heading = page.get_by_role("heading", name="Ask Your PDF")
        self.dropzone = page.locator("#dropzone")
        self.file_input = page.locator("#fileInput")
        self.upload_status = page.locator("#uploadStatus")
        self.doc_items = page.locator("#docList .doc-item")
        self.empty_state = page.locator("#emptyState")
        self.question_input = page.locator("#questionInput")
        self.ask_button = page.locator("#askBtn")
        self.question_bubbles = page.locator("#chatLog .bubble.question")
        self.answer_bubbles = page.locator("#chatLog .bubble.answer")

    # ---- navigation -------------------------------------------------------
    def open(self) -> "AskPdfPage":
        self.page.goto("/")
        expect(self.heading).to_be_visible()
        return self

    # ---- upload -----------------------------------------------------------
    def choose_file(self, path: Path | str) -> None:
        """Pick a file without waiting for the server (for files the browser rejects)."""
        self.file_input.set_input_files(str(path))

    def upload(self, path: Path | str) -> int:
        """Pick a file and wait for the server's reply. Returns the HTTP status."""
        with self.page.expect_response("**/api/upload", timeout=UPLOAD_TIMEOUT_MS) as resp:
            self.file_input.set_input_files(str(path))
        return resp.value.status

    def upload_ok(self, path: Path | str) -> None:
        status = self.upload(path)
        assert status == 200, f"Upload failed with HTTP {status}: {self.upload_status.inner_text()}"
        expect(self.upload_status).to_contain_text("Loaded")
        expect(self.question_input).to_be_enabled()

    def expect_upload_error(self, message: str | re.Pattern) -> None:
        expect(self.upload_status).to_have_class(re.compile(r"\berror\b"))
        expect(self.upload_status).to_contain_text(message)

    # ---- asking -----------------------------------------------------------
    def ask(self, question: str, timeout_ms: int = ANSWER_TIMEOUT_MS) -> AskResult:
        n = self.answer_bubbles.count()
        self.question_input.fill(question)
        start = time.perf_counter()
        self.ask_button.click()
        bubble = self.answer_bubbles.nth(n)
        expect(bubble).to_be_visible()
        expect(bubble).not_to_have_class(re.compile(r"\bloading\b"), timeout=timeout_ms)
        latency = time.perf_counter() - start
        text = bubble.inner_text().strip()
        return AskResult(question, text, latency, is_error=text.startswith("\u26a0"))

    def ask_with_retry(self, question: str, retries: int = 2, backoff_s: float = 10) -> AskResult:
        """Retry only transient failures (rate limit, 5xx), with growing waits."""
        result = self.ask(question)
        attempt = 1
        while result.is_error and TRANSIENT_ERROR.search(result.text) and attempt <= retries:
            time.sleep(backoff_s * attempt)
            attempt += 1
            result = self.ask(question)
        result.attempts = attempt
        return result
