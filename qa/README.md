# LLM QA for Ask Your PDF

An end-to-end quality checker for an AI chat app. Playwright drives the real UI in Chromium, uploads a PDF, asks 25 questions with known answers, scores every answer, tries bad inputs, and publishes a report on every push.

```
qa/
├── data/
│   ├── make_fixtures.py     # builds the golden PDF + bad inputs (empty, corrupt, blank, oversized, .txt)
│   ├── kestrel_handbook.pdf # made-up company handbook, so answers must come from the PDF
│   └── golden_set.json      # 25 questions: facts, numbers, lists, reasoning, unanswerable
├── pages/ask_pdf_page.py    # Page Object Model for the UI
├── scoring/scorer.py        # keyword-group scoring, refusal check, optional LLM judge
├── tests/
│   ├── test_ui.py           # 10 browser tests (6 without the LLM, 4 with it)
│   ├── test_accuracy.py     # 25 golden questions, one test each
│   ├── test_scorer.py       # unit tests for the scorer itself
│   └── unit/                # unit tests for the app: main.py (API), llm.py, rag.py, pdf_utils.py
├── report/build_report.py   # results -> static dashboard (GitHub Pages)
└── conftest.py              # starts the app, fixtures, writes results/*.json
```

## Run locally

```bash
# from the repo root, with the app's requirements already installed
pip install -r qa/requirements.txt
python -m playwright install chromium

cd qa
pytest                                   # everything (LLM tests skip if there is no GEMINI_API_KEY)
pytest -m "not llm"                      # fast checks, no API calls
pytest -m accuracy                       # only the 25 golden questions
pytest tests/unit --cov=.. --cov-config=.coveragerc --cov-report=term-missing   # app unit tests + coverage (no browser, no API key)
pytest --headed --slowmo 300 -k test_02  # watch one test in a real window
python report/build_report.py            # builds site/index.html
```

The suite starts the app itself on a free port with higher rate limits, using the key from `../.env` or the `GEMINI_API_KEY` env var. To test a deployed copy instead, set `BASE_URL=https://your-app.onrender.com` (the live app's 20 questions/minute limit applies, so also set `QA_ASK_DELAY=4`).

| Env var | Default | Purpose |
|---|---|---|
| `BASE_URL` | – | test a deployed app instead of starting one |
| `QA_ASK_DELAY` | `0` | seconds to wait before each golden question (free-tier quotas) |
| `QA_JUDGE` | – | set to `gemini` to add the advisory LLM judge |
| `QA_ANSWER_TIMEOUT_MS` | `90000` | max wait for one answer |

## CI

`.github/workflows/llm-qa.yml` runs on every push and PR:

1. Installs the app, Tesseract/Poppler, and Chromium.
2. Runs pytest, keeping a Playwright trace and screenshot for each failed test.
3. Builds the report, adds a summary to the Actions run page, and on `main` publishes it to GitHub Pages. The previous `history.json` is downloaded first, so the trend chart grows with every run.

One-time setup: add the repo secret **GEMINI_API_KEY**, and set **Settings → Pages → Source** to **GitHub Actions**. If your default branch is `master`, change `refs/heads/main` in the workflow.

## How an answer is scored

- **Keyword groups decide pass or fail.** Each question lists the facts a correct answer must contain, e.g. `[["Meera Ranade","Ranade"],["Tomas Albrecht","Albrecht"]]`. Every group must match; any alternative in a group counts. Text is normalised first (`1,500` → `1500`, `twenty-four` → `24`, markdown removed), and matches use whole words, so `24` doesn't match inside `2024`, and `24 days` doesn't match `page 24`.
- **Unanswerable questions** must get a clear "not in the document" reply and must not include made-up facts. Refusing a question the PDF does answer also fails.
- **The LLM judge is advisory.** It scores 0–1 against the reference answer and is shown next to the keyword score. Disagreements are flagged for a person to review, but the judge never changes pass or fail, so a flaky judge can't break the build.

## How flaky tests are handled

- No `sleep`-based waits: Playwright's `expect` waits for the answer bubble to stop loading.
- Each golden question runs in a fresh page with a fresh upload, so one answer can't affect the next.
- Only **transient** errors (429, quota, 503, timeouts) are retried, with growing waits, and the retry count appears in the report. Wrong answers are never retried, because that would hide real problems.
- The app uses temperature 0.2, so answers vary a little. Scoring checks facts, not exact wording.
- Every failure keeps a trace you can open at trace.playwright.dev to replay it step by step.

## Recording before/after numbers

1. Run the suite on the current app and note the accuracy, failures, and p95 latency (the baseline).
2. Fix what it finds (see the list below), then push. The trend chart shows the change.

Things this suite is designed to catch in the current app:
- The 20 asks/minute limit blocks a 25-question run against the live site.
- Only `.pdf` names are checked in the browser; size is checked only after the full upload.
- Refusal wording, and whether answers cite pages.
- Response time of the first answer after a cold start (Render free tier).
