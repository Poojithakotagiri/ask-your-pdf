"""
Turns results/*.json + Playwright artifacts into a static report site.

    python report/build_report.py --out site [--history previous-history.json] [--site-url https://you.github.io/repo]

Writes:
  site/index.html     dashboard: accuracy, pass rate, latency, per-question table, failures
  site/history.json   one summary per run (feeds the trend chart; the CI downloads
                      the previous copy from GitHub Pages before each build)
  site/artifacts/     traces and screenshots of failed tests
  site/summary.md     short markdown version for the GitHub Actions run page
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import statistics
from pathlib import Path

QA_DIR = Path(__file__).resolve().parents[1]


def load(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def pct(n: int, d: int) -> str:
    return f"{100 * n / d:.0f}%" if d else "n/a"


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = max(0, min(len(s) - 1, round(p / 100 * (len(s) - 1))))
    return s[k]


def summarize(run: dict, acc: dict, coverage: dict | None = None) -> dict:
    tests = run.get("tests", [])
    browser = [t for t in tests if "test_ui.py" in t["file"]]
    unit = [t for t in tests if "test_scorer.py" in t["file"] or "unit" in t["file"].replace("\\", "/").split("/")]
    results = acc.get("results", [])
    latencies = [r["latency_s"] for r in results if not r["error"]]
    by_cat: dict[str, list[int]] = {}
    for r in results:
        by_cat.setdefault(r["category"], [0, 0])
        by_cat[r["category"]][0] += r["passed"]
        by_cat[r["category"]][1] += 1

    def counts(ts):
        return {o: sum(t["outcome"] == o for t in ts) for o in ("passed", "failed", "skipped")}

    return {
        **run.get("meta", {}),
        "accuracy_passed": sum(r["passed"] for r in results),
        "accuracy_total": len(results),
        "accuracy_pct": round(100 * sum(r["passed"] for r in results) / len(results), 1) if results else None,
        "mean_score": round(statistics.mean(r["score"] for r in results), 3) if results else None,
        "by_category": by_cat,
        "browser": counts(browser),
        "unit": counts(unit),
        "coverage_pct": round(coverage["totals"]["percent_covered"], 1) if coverage else None,
        "latency_avg_s": round(statistics.mean(latencies), 2) if latencies else None,
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "retries": sum(r["attempts"] - 1 for r in results),
        "errors": sum(r["error"] for r in results),
        "judge_disagreements": sum(bool(r.get("judge_disagrees")) for r in results),
    }


def copy_artifacts(test_results: Path, out: Path) -> list[dict]:
    found = []
    if not test_results.exists():
        return found
    for folder in sorted(p for p in test_results.iterdir() if p.is_dir()):
        files = [f for f in folder.iterdir() if f.suffix in (".zip", ".png", ".webm")]
        if not files:
            continue
        dest = out / "artifacts" / folder.name
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(f, dest / f.name)
        found.append({"name": folder.name, "files": [f"artifacts/{folder.name}/{f.name}" for f in files]})
    return found


def sparkline(history: list[dict]) -> str:
    pts = [h["accuracy_pct"] for h in history if h.get("accuracy_pct") is not None][-30:]
    if len(pts) < 2:
        return "<p class='muted'>The trend chart appears after two runs with accuracy results.</p>"
    w, h = 600, 120
    step = w / (len(pts) - 1)
    coords = " ".join(f"{i * step:.1f},{h - (v / 100) * (h - 10) - 5:.1f}" for i, v in enumerate(pts))
    dots = "".join(
        f"<circle cx='{i * step:.1f}' cy='{h - (v / 100) * (h - 10) - 5:.1f}' r='3'><title>{v}%</title></circle>"
        for i, v in enumerate(pts))
    return (f"<svg viewBox='-5 0 {w + 10} {h}' class='spark' role='img' aria-label='Accuracy trend'>"
            f"<polyline points='{coords}' fill='none' stroke='currentColor' stroke-width='2'/>{dots}</svg>"
            f"<p class='muted'>Last {len(pts)} runs: {pts[0]}% → {pts[-1]}%</p>")


def trace_link(path: str, site_url: str | None) -> str:
    if path.endswith(".zip") and site_url:
        return f"https://trace.playwright.dev/?trace={site_url.rstrip('/')}/{path}"
    return path


def render(summary: dict, acc: dict, run: dict, artifacts: list[dict], history: list[dict], site_url: str | None, has_pdf: bool = False) -> str:
    e = html.escape
    s = summary

    def card(label, value, sub=""):
        return f"<div class='card'><div class='label'>{e(label)}</div><div class='value'>{e(str(value))}</div><div class='sub'>{e(sub)}</div></div>"

    def fmt_s(v):
        return f"{v:.1f}s" if v is not None else "n/a"

    b = s["browser"]
    u = s["unit"]
    cards = "".join([
        card("Answer accuracy", f"{s['accuracy_pct']}%" if s["accuracy_pct"] is not None else "n/a",
             f"{s['accuracy_passed']}/{s['accuracy_total']} golden questions"),
        card("Browser tests", pct(b["passed"], b["passed"] + b["failed"]),
             f"{b['passed']} passed, {b['failed']} failed, {b['skipped']} skipped"),
        card("Unit tests", pct(u["passed"], u["passed"] + u["failed"]),
             f"{u['passed']} passed, {u['failed']} failed"
             + (f" · {s['coverage_pct']}% code coverage" if s.get("coverage_pct") is not None else "")),
        card("Response time", fmt_s(s["latency_avg_s"]), f"p50 {fmt_s(s['latency_p50_s'])} · p95 {fmt_s(s['latency_p95_s'])}"),
        card("Retries / errors", f"{s['retries']} / {s['errors']}", "transient retries / app errors"),
    ])

    cats = "".join(f"<tr><td>{e(c)}</td><td>{p}/{t}</td><td>{pct(p, t)}</td></tr>"
                   for c, (p, t) in sorted(s["by_category"].items()))

    rows = []
    for r in acc.get("results", []):
        art = next((a for a in artifacts if f"-{r['id'].lower()}" in a["name"].lower() and "golden" in a["name"]), None)
        links = " ".join(f"<a href='{e(trace_link(f, site_url))}'>{'trace' if f.endswith('.zip') else 'screenshot'}</a>"
                         for f in (art["files"] if art else []))
        judge = f"{r['judge_score']:.1f}" if r.get("judge_score") is not None else "–"
        flag = " ⚑" if r.get("judge_disagrees") else ""
        rows.append(
            f"<tr class='{'pass' if r['passed'] else 'fail'}'><td>{e(r['id'])}</td><td>{e(r['category'])}</td>"
            f"<td>{'✅' if r['passed'] else '❌'} {r['score']:.2f}</td><td>{judge}{flag}</td><td>{r['latency_s']:.1f}s</td>"
            f"<td><details><summary>{e(r['question'])}</summary><p><b>Expected:</b> {e(r['expected'])}</p>"
            f"<p><b>Got:</b> {e(r['answer'])}</p><p class='muted'>{e(r['reason'])}"
            f"{' · attempts: ' + str(r['attempts']) if r['attempts'] > 1 else ''}</p></details></td><td>{links}</td></tr>")

    failed = [t for t in run.get("tests", []) if t["outcome"] == "failed" and "golden" not in t["name"]]
    fail_rows = []
    for t in failed:
        key = t["name"].lower().replace("[", "-").replace("]", "").replace("_", "-")
        art = next((a for a in artifacts if key[:40] in a["name"].lower().replace("_", "-")), None)
        links = " ".join(f"<a href='{e(trace_link(f, site_url))}'>{'trace' if f.endswith('.zip') else 'screenshot'}</a>"
                         for f in (art["files"] if art else []))
        fail_rows.append(f"<tr><td>{e(t['nodeid'])}</td><td><code>{e(t['message'])}</code></td><td>{links}</td></tr>")

    all_rows = "".join(
        f"<tr class='{t['outcome']}'><td>{e(t['nodeid'])}</td><td>{e(t['outcome'])}</td><td>{t['duration_s']:.1f}s</td></tr>"
        for t in run.get("tests", []))

    meta_bits = [f"commit <code>{e(s.get('commit', ''))}</code>", e(s.get("finished_at", "")),
                 f"model <code>{e(s.get('model', ''))}</code>", f"target {e(s.get('target', ''))}"]
    if s.get("run_url"):
        meta_bits.append(f"<a href='{e(s['run_url'])}'>CI run</a>")
    if has_pdf:
        meta_bits.append("<a href='report.pdf'>Download PDF</a>")

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ask Your PDF · LLM QA report</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:0;background:#FAF7F0;color:#21261F}}
main{{max-width:1100px;margin:0 auto;padding:28px 20px 60px}}
h1{{margin:0 0 4px;font-size:26px}} h2{{margin-top:36px;font-size:18px}}
.muted{{color:#5B6259;font-size:13px}} code{{font-size:12px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin-top:20px}}
.card{{background:#fff;border:1px solid #DCD5C4;border-radius:10px;padding:14px 16px}}
.label{{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:#2F5D53}}
.value{{font-size:30px;font-weight:700;margin:4px 0}} .sub{{font-size:13px;color:#5B6259}}
table{{width:100%;border-collapse:collapse;background:#fff;border:1px solid #DCD5C4;font-size:13.5px}}
th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid #EEE8DA;vertical-align:top}}
th{{background:#F2EEE3}} tr.fail td:first-child,tr.failed td:first-child{{border-left:3px solid #B3452C}}
tr.pass td:first-child,tr.passed td:first-child{{border-left:3px solid #2F5D53}}
details summary{{cursor:pointer}} details p{{margin:6px 0}}
.spark{{width:100%;max-width:600px;height:120px;color:#2F5D53;fill:#2F5D53;background:#fff;border:1px solid #DCD5C4;border-radius:10px}}
</style></head><body><main>
<h1>Ask Your PDF · LLM QA report</h1>
<p class="muted">{' · '.join(meta_bits)}</p>
<div class="cards">{cards}</div>

<h2>Accuracy trend</h2>{sparkline(history)}

<h2>Accuracy by question type</h2>
<table><tr><th>Category</th><th>Passed</th><th>Rate</th></tr>{cats or "<tr><td colspan=3 class='muted'>No accuracy results (LLM tests skipped?)</td></tr>"}</table>

<h2>Golden set: 25 questions</h2>
<p class="muted">Score = share of required facts found in the answer (pass needs all of them). Judge = optional LLM grader, advisory only; ⚑ marks disagreements to review by hand.</p>
<table><tr><th>ID</th><th>Type</th><th>Score</th><th>Judge</th><th>Time</th><th>Question / answer</th><th>Evidence</th></tr>
{''.join(rows) or "<tr><td colspan=7 class='muted'>No results</td></tr>"}</table>

<h2>Failed browser tests</h2>
<table><tr><th>Test</th><th>Error</th><th>Evidence</th></tr>{''.join(fail_rows) or "<tr><td colspan=3 class='muted'>None 🎉</td></tr>"}</table>

<h2>All tests</h2>
<p class="muted"><a href="pytest-report.html">Full pytest-html report</a> · <a href="history.json">history.json</a></p>
<table><tr><th>Test</th><th>Outcome</th><th>Duration</th></tr>{all_rows}</table>
</main></body></html>"""


def markdown_summary(s: dict) -> str:
    b = s["browser"]
    lines = [
        "## Ask Your PDF · LLM QA",
        "| Metric | Value |", "|---|---|",
        f"| Answer accuracy | **{s['accuracy_pct']}%** ({s['accuracy_passed']}/{s['accuracy_total']}) |"
        if s["accuracy_pct"] is not None else "| Answer accuracy | skipped (no API key) |",
        f"| Browser tests | {b['passed']} passed, {b['failed']} failed, {b['skipped']} skipped |",
        f"| Unit tests | {s['unit']['passed']} passed, {s['unit']['failed']} failed |",
        f"| Code coverage | {s['coverage_pct']}% |" if s.get("coverage_pct") is not None else "| Code coverage | n/a |",
        f"| Avg / p95 response | {s['latency_avg_s']}s / {s['latency_p95_s']}s |"
        if s["latency_avg_s"] is not None else "| Avg / p95 response | n/a |",
        f"| Retries / errors | {s['retries']} / {s['errors']} |",
    ]
    return "\n".join(lines) + "\n"


def write_pdf(html_path: Path, pdf_path: Path) -> None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(html_path.resolve().as_uri(), wait_until="networkidle")
        for summary in page.locator("tr.fail details summary").all():
            summary.click()
        page.pdf(
            path=str(pdf_path),
            format="A4",
            print_background=True,
            margin={"top": "12mm", "bottom": "12mm", "left": "10mm", "right": "10mm"},
        )
        browser.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(QA_DIR / "results"))
    ap.add_argument("--test-results", default=str(QA_DIR / "test-results"))
    ap.add_argument("--out", default=str(QA_DIR / "site"))
    ap.add_argument("--history", help="previous history.json to extend")
    ap.add_argument("--site-url", help="public URL of the site, enables online trace viewer links")
    ap.add_argument("--pdf", action="store_true", help="also render report.pdf via Playwright")
    args = ap.parse_args()

    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run = load(results / "run.json", {"tests": []})
    acc = load(results / "accuracy.json", {"results": []})

    summary = summarize(run, acc, load(results / "coverage.json", None))
    history = load(Path(args.history), []) if args.history else load(out / "history.json", [])
    history = [h for h in history if isinstance(h, dict)][-49:] + [summary]

    artifacts = copy_artifacts(Path(args.test_results), out)
    html_path = out / "index.html"
    html_path.write_text(render(summary, acc, run, artifacts, history, args.site_url, has_pdf=args.pdf), encoding="utf-8")
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(markdown_summary(summary), encoding="utf-8")
    shutil.copy2(results / "accuracy.json", out / "accuracy.json") if (results / "accuracy.json").exists() else None
    if args.pdf:
        write_pdf(html_path, out / "report.pdf")
        print(f"PDF written to {out / 'report.pdf'}")
    print(markdown_summary(summary))
    print(f"Report written to {html_path}")


if __name__ == "__main__":
    main()
