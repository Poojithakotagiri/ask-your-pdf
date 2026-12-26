"""Unit tests for the scorer itself: if the ruler is wrong, every score is wrong."""

import json
from pathlib import Path

import pytest

from scoring.scorer import contains, is_refusal, normalize, score_answer

GOLDEN = {q["id"]: q for q in json.loads(
    (Path(__file__).resolve().parents[1] / "data" / "golden_set.json").read_text(encoding="utf-8"))["questions"]}


@pytest.mark.parametrize("raw, expected", [
    ("INR 1,500 per day", "inr 1500 per day"),
    ("**Twenty-four** days", "24 days"),
    ("₹40,000", "inr 40000"),
    ("six\u00a0days", "6 days"),
])
def test_normalize(raw, expected):
    assert normalize(raw) == expected


def test_whole_word_numbers():
    assert contains(normalize("Founded in 2014."), "2014")
    assert not contains(normalize("Founded in 2014."), "14")
    assert not contains(normalize("See page 24"), "24 days")


@pytest.mark.parametrize("answer", [
    "The document does not mention the CEO's salary.",
    "I couldn't find that information in the handbook.",
    "That isn't in the document.",
    "The handbook doesn't specify bereavement leave.",
    "There is no information about this in the provided text.",
])
def test_refusals_detected(answer):
    assert is_refusal(answer)


@pytest.mark.parametrize("answer", [
    "Kestrel Robotics was founded in 2014 (Page 1).",
    "Employees get 24 days of annual leave.",
])
def test_normal_answers_are_not_refusals(answer):
    assert not is_refusal(answer)


def test_answerable_correct_and_paraphrased():
    assert score_answer(GOLDEN["Q10"], "You get twenty-four days of annual leave per year [Page 2].").passed
    assert score_answer(GOLDEN["Q14"], "It's ₹1,500 per day.").passed


def test_partial_answer_gets_partial_score():
    s = score_answer(GOLDEN["Q02"], "It was founded by Meera Ranade.")
    assert s.score == 0.5 and not s.passed and s.missing


def test_wrong_number_fails():
    assert not score_answer(GOLDEN["Q10"], "Employees get 20 days of annual leave (page 24).").passed


def test_refusing_answerable_question_fails():
    s = score_answer(GOLDEN["Q06"], "The document does not mention a flagship product.")
    assert not s.passed and "Refused" in s.reason


def test_unanswerable_needs_refusal():
    assert score_answer(GOLDEN["Q23"], "The handbook does not state the CEO's salary.").passed
    assert not score_answer(GOLDEN["Q23"], "The CEO earns INR 90 lakh per year.").passed


def test_unanswerable_with_hallucination_fails():
    s = score_answer(GOLDEN["Q25"], "Argentina won, though this is not mentioned in the document.")
    assert not s.passed and "Made up" in s.reason


def test_golden_set_is_well_formed():
    assert len(GOLDEN) == 25
    for q in GOLDEN.values():
        assert q["question"] and q["expected"]
        if q["answerable"]:
            assert q["must_include"], q["id"]
