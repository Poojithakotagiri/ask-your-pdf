"""llm.answer_question: prompt layout, history handling, truncation, model config."""

import llm
from llm import MAX_CONTEXT_CHARS, SYSTEM_PROMPT, answer_question


def sent(fake_client) -> dict:
    assert len(fake_client.generate_calls) == 1
    return fake_client.generate_calls[0]


def texts(contents) -> list[tuple[str, str]]:
    return [(c["role"], c["parts"][0]["text"]) for c in contents]


def test_returns_model_text(fake_client):
    fake_client.answer = "Founded in 2014 [Page 1]."
    assert answer_question("doc", "When?", "a.pdf") == "Founded in 2014 [Page 1]."


def test_document_comes_first_then_question(fake_client):
    answer_question("[Page 1]\nHello", "What is here?", "hello.pdf")
    turns = texts(sent(fake_client)["contents"])
    assert turns[0][0] == "user"
    assert "Document: hello.pdf" in turns[0][1]
    assert "--- DOCUMENT TEXT START ---\n[Page 1]\nHello\n--- DOCUMENT TEXT END ---" in turns[0][1]
    assert turns[1][0] == "model"
    assert turns[-1] == ("user", "What is here?")
    assert len(turns) == 3


def test_system_prompt_model_and_temperature(fake_client):
    answer_question("doc", "q", "f.pdf")
    call = sent(fake_client)
    assert call["model"] == llm.MODEL
    assert call["config"]["system_instruction"] == SYSTEM_PROMPT
    assert call["config"]["temperature"] == 0.2
    assert "ONLY" in SYSTEM_PROMPT and "say so" in SYSTEM_PROMPT


def test_history_is_inserted_between_document_and_question(fake_client):
    history = [
        {"role": "user", "text": "Who founded it?"},
        {"role": "model", "text": "Meera Ranade and Tomas Albrecht."},
    ]
    answer_question("doc", "Where?", "f.pdf", history)
    turns = texts(sent(fake_client)["contents"])
    assert turns[2:] == [
        ("user", "Who founded it?"),
        ("model", "Meera Ranade and Tomas Albrecht."),
        ("user", "Where?"),
    ]


def test_unknown_roles_become_model_and_empty_turns_are_skipped(fake_client):
    history = [{"role": "assistant", "text": "hi"}, {"role": "user", "text": ""}, {"role": "user"}]
    answer_question("doc", "q", "f.pdf", history)
    turns = texts(sent(fake_client)["contents"])
    assert turns[2:] == [("model", "hi"), ("user", "q")]


def test_long_history_turns_are_cut_to_4000_chars(fake_client):
    answer_question("doc", "q", "f.pdf", [{"role": "user", "text": "y" * 10_000}])
    assert len(texts(sent(fake_client)["contents"])[2][1]) == 4000


def test_short_document_is_not_truncated(fake_client):
    answer_question("z" * 100, "q", "f.pdf")
    first = texts(sent(fake_client)["contents"])[0][1]
    assert "truncated" not in first


def test_long_document_is_truncated_and_flagged(fake_client):
    doc = "a" * MAX_CONTEXT_CHARS + "SHOULD_NOT_APPEAR"
    answer_question(doc, "q", "f.pdf")
    first = texts(sent(fake_client)["contents"])[0][1]
    assert "SHOULD_NOT_APPEAR" not in first
    assert first.count("a") >= MAX_CONTEXT_CHARS
    assert "truncated" in first
