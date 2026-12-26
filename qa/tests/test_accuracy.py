"""
Golden-set accuracy: one test per question, each in a fresh browser page with
the handbook freshly uploaded, so earlier answers can't influence later ones.
Scores, latencies and answers are logged for the report.
"""

import json
import os
import time
from pathlib import Path

import pytest

from scoring.scorer import judge_enabled, llm_judge, score_answer

GOLDEN = json.loads((Path(__file__).resolve().parents[1] / "data" / "golden_set.json").read_text(encoding="utf-8"))
ASK_DELAY_S = float(os.environ.get("QA_ASK_DELAY", "0"))  # pace calls on free-tier quotas


@pytest.mark.llm
@pytest.mark.accuracy
@pytest.mark.parametrize("item", GOLDEN["questions"], ids=lambda q: q["id"])
def test_golden_question(app_with_doc, item, accuracy_log):
    if ASK_DELAY_S:
        time.sleep(ASK_DELAY_S)
    result = app_with_doc.ask_with_retry(item["question"])
    score = score_answer(item, result.text) if not result.is_error else None

    record = {
        "id": item["id"],
        "category": item["category"],
        "question": item["question"],
        "expected": item["expected"],
        "answer": result.text,
        "latency_s": round(result.latency_s, 2),
        "attempts": result.attempts,
        "error": result.is_error,
        "score": score.score if score else 0.0,
        "passed": bool(score and score.passed),
        "reason": score.reason if score else "App returned an error",
        "missing": score.missing if score else [],
    }
    if score and judge_enabled():
        try:
            record["judge_score"], record["judge_reason"] = llm_judge(item["question"], item["expected"], result.text)
            record["judge_disagrees"] = record["passed"] != (record["judge_score"] >= 0.7)
        except Exception as e:  # the judge is advisory; never fail the test because of it
            record["judge_reason"] = f"judge error: {e}"
    accuracy_log.append(record)

    assert not result.is_error, f"App error after {result.attempts} attempt(s): {result.text}"
    assert score.passed, (
        f"{item['id']} scored {score.score:.2f} - {score.reason}\n"
        f"Q: {item['question']}\nExpected: {item['expected']}\nGot: {result.text}"
    )
