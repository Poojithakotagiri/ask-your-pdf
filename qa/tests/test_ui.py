"""
Ten end-to-end browser tests for the Ask Your PDF UI.

Tests 1-6 only exercise upload and the UI, so they run without an API key.
Tests 7-10 call the real model and are marked `llm`.
"""

import re

import pytest
from playwright.sync_api import expect

from scoring.scorer import is_refusal, normalize


# ---------------------------------------------------------------- no LLM needed
def test_01_home_page_loads_with_ask_disabled(app):
    expect(app.page).to_have_title("Ask Your PDF")
    expect(app.empty_state).to_contain_text("No document loaded yet")
    expect(app.question_input).to_be_disabled()
    expect(app.ask_button).to_be_disabled()


def test_02_upload_valid_pdf_shows_page_count(app, files):
    app.upload_ok(files["golden"])
    expect(app.upload_status).to_contain_text("kestrel_handbook.pdf")
    expect(app.upload_status).to_contain_text("4 page(s)")
    expect(app.doc_items).to_have_count(1)
    expect(app.doc_items.first).to_have_class(re.compile(r"\bactive\b"))
    expect(app.doc_items.first).to_contain_text("4p")


def test_03_non_pdf_is_rejected_in_browser(app, files):
    requests = []
    app.page.on("request", lambda r: requests.append(r.url) if "/api/upload" in r.url else None)
    app.choose_file(files["not_pdf"])
    app.expect_upload_error("Please choose a PDF file.")
    assert requests == [], "Non-PDF should be blocked before it reaches the server"
    expect(app.question_input).to_be_disabled()


def test_04_empty_pdf_is_rejected(app, files):
    status = app.upload(files["empty"])
    assert status == 400
    app.expect_upload_error("Uploaded file is empty.")
    expect(app.doc_items).to_have_count(0)


def test_05_oversized_pdf_is_rejected(app, files):
    status = app.upload(files["huge"])
    assert status == 413
    app.expect_upload_error(re.compile(r"File too large \(max \d+ MB\)"))
    expect(app.doc_items).to_have_count(0)


@pytest.mark.parametrize("kind, expected_status", [("corrupt", 422), ("blank", 422)])
def test_06_unreadable_pdf_shows_clear_error(app, files, kind, expected_status):
    status = app.upload(files[kind])
    assert status == expected_status
    app.expect_upload_error(re.compile(r"Could not extract text|No text could be extracted"))
    expect(app.doc_items).to_have_count(0)


# ---------------------------------------------------------------- real LLM
@pytest.mark.llm
def test_07_question_gets_grounded_answer(app_with_doc):
    result = app_with_doc.ask_with_retry("In which year was Kestrel Robotics founded?")
    assert not result.is_error, result.text
    assert "2014" in result.text
    expect(app_with_doc.question_bubbles).to_have_count(1)
    expect(app_with_doc.question_input).to_have_value("")
    expect(app_with_doc.ask_button).to_be_enabled()


@pytest.mark.llm
def test_08_unanswerable_question_is_refused(app_with_doc):
    result = app_with_doc.ask_with_retry("What is the company's stock price today?")
    assert not result.is_error, result.text
    assert is_refusal(result.text), f"Expected a 'not in the document' reply, got: {result.text}"


@pytest.mark.llm
def test_09_follow_up_uses_conversation_history(app_with_doc):
    first = app_with_doc.ask_with_retry("Who founded Kestrel Robotics?")
    assert not first.is_error, first.text
    follow_up = app_with_doc.ask_with_retry("In which city did they found it?")
    assert not follow_up.is_error, follow_up.text
    assert "pune" in normalize(follow_up.text), follow_up.text
    expect(app_with_doc.answer_bubbles).to_have_count(2)


@pytest.mark.llm
def test_10_blank_question_is_not_sent_and_chats_stay_per_document(app_with_doc, files):
    app = app_with_doc
    # Whitespace-only question: nothing should be sent.
    app.question_input.fill("   ")
    app.ask_button.click()
    expect(app.question_bubbles).to_have_count(0)

    # Ask on doc A, upload doc B (fresh chat), switch back to A (chat restored).
    app.ask_with_retry("What is the minimum password length?")
    app.upload_ok(files["golden"])
    expect(app.doc_items).to_have_count(2)
    expect(app.question_bubbles).to_have_count(0)
    app.doc_items.first.click()
    expect(app.question_bubbles).to_have_count(1)
    expect(app.question_bubbles.first).to_have_text("What is the minimum password length?")
