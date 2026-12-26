"""
How an answer is scored.

1. Keyword groups (the pass/fail gate). Each question lists the facts a correct
   answer must contain, e.g. [["Meera Ranade", "Ranade"], ["Tomas Albrecht", "Albrecht"]].
   Every group must match; any alternative inside a group counts.
   Score = matched groups / total groups. This is cheap, repeatable and easy to
   explain, so it decides pass or fail.

2. Refusal check. For questions the PDF can't answer, the app must say so
   ("the document doesn't mention ...") and must not invent an answer.
   Refusing an answerable question is a failure too.

3. LLM judge (optional, QA_JUDGE=gemini). A second model rates the answer
   0-1 against the expected answer. It is only advisory: it is shown next to
   the keyword score, and cases where they disagree are flagged for a human to
   review. It never changes pass/fail, so a flaky judge can't flip the build.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
         "seventy": 70, "eighty": 80, "ninety": 90}
_NUM_WORD_RE = re.compile(
    r"\b(?:(?P<tens>" + "|".join(_TENS) + r")(?:[\s-](?P<unit>" + "|".join(list(_UNITS)[1:10]) + r"))?"
    r"|(?P<single>" + "|".join(_UNITS) + r"))\b"
)

REFUSAL_PATTERNS = [
    r"\bnot (?:explicitly |directly )?(?:mentioned|stated|specified|provided|included|covered|found|available|listed|given|addressed|contained|present)\b",
    r"\b(?:does|do|did)(?: not|n't) (?:explicitly )?(?:mention|say|specify|contain|include|provide|state|cover|list|address|have|give)\b",
    r"\bno (?:information|mention|details?|data|reference)\b",
    r"\b(?:cannot|can't|can not|unable to|couldn't|could not) (?:find|answer|determine|locate|see|tell)\b",
    r"\b(?:isn't|is not|aren't|are not) (?:in|part of|within|covered by) (?:the|this|your) (?:document|pdf|handbook|text)\b",
    r"\boutside (?:the scope|of the document)\b",
]
_REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS))


def _words_to_digits(text: str) -> str:
    def repl(m: re.Match) -> str:
        if m.group("single"):
            return str(_UNITS[m.group("single")])
        return str(_TENS[m.group("tens")] + (_UNITS[m.group("unit")] if m.group("unit") else 0))
    return _NUM_WORD_RE.sub(repl, text)


def normalize(text: str) -> str:
    t = text.lower()
    t = t.replace("\u00a0", " ").replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-")
    t = t.replace("\u2019", "'").replace("\u20b9", "inr ")
    t = re.sub(r"[*_`#>]", "", t)                 # markdown
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)     # 1,500 -> 1500 ; 40,000 -> 40000
    t = _words_to_digits(t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def contains(haystack_norm: str, needle: str) -> bool:
    """Whole-word, normalised match, so '24' does not match inside '2024'."""
    n = normalize(needle)
    return re.search(r"(?<![a-z0-9])" + re.escape(n) + r"(?![a-z0-9])", haystack_norm) is not None


def is_refusal(answer: str) -> bool:
    return _REFUSAL_RE.search(normalize(answer)) is not None


@dataclass
class Score:
    score: float
    passed: bool
    reason: str
    matched: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    refused: bool = False
    judge_score: float | None = None
    judge_reason: str | None = None

    @property
    def judge_disagrees(self) -> bool:
        if self.judge_score is None:
            return False
        return self.passed != (self.judge_score >= 0.7)


def score_answer(item: dict, answer: str, threshold: float = 1.0) -> Score:
    norm = normalize(answer)
    refused = is_refusal(answer)
    forbidden = [f for f in item.get("must_not_include", []) if contains(norm, f)]

    if not item.get("answerable", True):
        if forbidden:
            return Score(0.0, False, f"Made up an answer (mentions {forbidden})", refused=refused)
        if refused:
            return Score(1.0, True, "Correctly said the document doesn't cover this", refused=True)
        return Score(0.0, False, "Should have said the answer isn't in the document", refused=False)

    groups = item.get("must_include", [])
    matched, missing = [], []
    for group in groups:
        hit = next((alt for alt in group if contains(norm, alt)), None)
        (matched if hit else missing).append(hit or " / ".join(group))
    value = len(matched) / len(groups) if groups else 0.0

    if forbidden:
        return Score(0.0, False, f"Contains wrong facts {forbidden}", matched, missing, refused)
    if refused and missing:
        return Score(value, False, "Refused a question the document does answer", matched, missing, True)
    passed = value >= threshold
    reason = "All expected facts present" if passed else f"Missing: {', '.join(missing)}"
    return Score(value, passed, reason, matched, missing, refused)


def llm_judge(question: str, expected: str, answer: str) -> tuple[float, str]:
    """Optional second opinion. Returns (score 0-1, short reason)."""
    from google import genai  # imported lazily: only needed when QA_JUDGE=gemini

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = (
        "You grade answers from a document Q&A app.\n"
        f"Question: {question}\nReference answer: {expected}\nApp answer: {answer}\n\n"
        "Give 1.0 if the app answer states the same facts as the reference (wording may differ), "
        "0.5 if partly correct, 0.0 if wrong, missing, or invented. If the reference says the "
        "information is not in the document, give 1.0 only if the app says so too.\n"
        'Reply as JSON: {"score": <number>, "reason": "<one sentence>"}'
    )
    resp = client.models.generate_content(
        model=os.environ.get("QA_JUDGE_MODEL", "gemini-3.5-flash-lite"),
        contents=prompt,
        config={"temperature": 0, "response_mime_type": "application/json"},
    )
    data = json.loads(resp.text)
    return max(0.0, min(1.0, float(data["score"]))), str(data.get("reason", ""))


def judge_enabled() -> bool:
    return os.environ.get("QA_JUDGE", "").lower() == "gemini" and bool(os.environ.get("GEMINI_API_KEY"))
