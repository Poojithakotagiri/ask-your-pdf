"""
Shared fixtures.

* base_url   - starts the app with uvicorn on a free port (or uses BASE_URL
               if you point the suite at a deployed copy).
* files      - the golden PDF plus generated bad inputs.
* app        - a fresh browser page wrapped in the AskPdfPage page object.
* Results    - every test outcome and every golden-set score is written to
               results/*.json for the report builder.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pytest

from data.make_fixtures import GOLDEN_PDF, build_bad_inputs, build_golden_pdf
from pages.ask_pdf_page import AskPdfPage

QA_DIR = Path(__file__).resolve().parent
APP_DIR = QA_DIR.parent
RESULTS_DIR = QA_DIR / "results"
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "10"))

ACCURACY_RESULTS: list[dict] = []
TEST_OUTCOMES: dict[str, dict] = {}


# ---------------------------------------------------------------- LLM gating
def _llm_available() -> bool:
    if os.environ.get("BASE_URL") or os.environ.get("GEMINI_API_KEY"):
        return True
    env_file = APP_DIR / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "GEMINI_API_KEY" and value.strip() not in ("", "your_key_here"):
                return True
    return False


def pytest_collection_modifyitems(config, items):
    if _llm_available():
        return
    skip = pytest.mark.skip(reason="No GEMINI_API_KEY (env or ../.env), skipping tests that call the LLM")
    for item in items:
        if "llm" in item.keywords:
            item.add_marker(skip)


# ---------------------------------------------------------------- app server
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def base_url():
    external = os.environ.get("BASE_URL")
    if external:
        yield external.rstrip("/")
        return

    port = _free_port()
    env = os.environ.copy()
    # The app's default limits (20 asks / 5 uploads per minute) would block a
    # 25-question run, so the local test server raises them. These are forced,
    # not defaulted: importing main.py in the unit tests runs load_dotenv(),
    # which copies the app's .env limits into this process's environment.
    env["ASKS_PER_MIN"] = "1000"
    env["UPLOADS_PER_MIN"] = "1000"
    env["MAX_UPLOAD_MB"] = str(MAX_UPLOAD_MB)
    RESULTS_DIR.mkdir(exist_ok=True)
    log = (RESULTS_DIR / "server.log").open("w")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=APP_DIR, env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 30
    while True:
        try:
            urllib.request.urlopen(url, timeout=1)
            break
        except Exception:
            if proc.poll() is not None or time.time() > deadline:
                proc.kill()
                log.close()
                pytest.exit(f"App server failed to start, see {RESULTS_DIR / 'server.log'}", returncode=3)
            time.sleep(0.3)
    yield url
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
    log.close()


# ---------------------------------------------------------------- test data
@pytest.fixture(scope="session")
def files(tmp_path_factory) -> dict[str, Path]:
    if not GOLDEN_PDF.exists():
        build_golden_pdf()
    bad = build_bad_inputs(tmp_path_factory.mktemp("bad_inputs"), MAX_UPLOAD_MB)
    return {"golden": GOLDEN_PDF, **bad}


@pytest.fixture(scope="session")
def golden_set() -> dict:
    return json.loads((QA_DIR / "data" / "golden_set.json").read_text(encoding="utf-8"))


@pytest.fixture
def app(page) -> AskPdfPage:
    """A fresh page (pytest-playwright gives each test its own) with the app open."""
    page.set_default_timeout(15_000)
    return AskPdfPage(page).open()


@pytest.fixture
def app_with_doc(app, files) -> AskPdfPage:
    app.upload_ok(files["golden"])
    return app


@pytest.fixture
def accuracy_log() -> list[dict]:
    return ACCURACY_RESULTS


# ---------------------------------------------------------------- results
@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if report.when == "call" or report.outcome in ("failed", "skipped"):
        prev = TEST_OUTCOMES.get(item.nodeid)
        if prev is None or prev["outcome"] == "passed":
            TEST_OUTCOMES[item.nodeid] = {
                "nodeid": item.nodeid,
                "name": item.name,
                "file": item.location[0],
                "outcome": report.outcome,
                "duration_s": round(report.duration, 3),
                "markers": sorted(m.name for m in item.iter_markers()),
                "message": str(report.longrepr.reprcrash.message)[:500]
                if report.failed and hasattr(report.longrepr, "reprcrash") else "",
            }
    return report


def pytest_sessionfinish(session, exitstatus):
    RESULTS_DIR.mkdir(exist_ok=True)
    meta = {
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": os.environ.get("GITHUB_SHA", "")[:7] or "local",
        "ref": os.environ.get("GITHUB_REF_NAME", ""),
        "run_url": (
            f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
            if os.environ.get("GITHUB_RUN_ID") else ""
        ),
        "model": os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        "target": os.environ.get("BASE_URL", "local uvicorn"),
    }
    (RESULTS_DIR / "run.json").write_text(json.dumps(
        {"meta": meta, "tests": list(TEST_OUTCOMES.values())}, indent=2))
    (RESULTS_DIR / "accuracy.json").write_text(json.dumps(
        {"meta": meta, "results": sorted(ACCURACY_RESULTS, key=lambda r: r["id"])}, indent=2))
