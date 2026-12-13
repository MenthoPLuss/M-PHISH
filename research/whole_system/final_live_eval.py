"""Final whole-system run (2026-12-13): every component the app now uses, on live sites.

Components, as configured in the app:
- the hostname CNN `cnn-v3wide-c13-ensemble3-t2`;
- live page collection by the local collector;
- domain age from RDAP (60-day rule).

Data:
- Phishing: every unique origin on an OpenPhish feed downloaded right before the run (pages
  disappear within hours).
- Legitimate: 300 seeded new-site hostnames from the Phase 11-final set, excluding the 400 used
  to measure the domain-age rule.

Start the collector first, then run from the M-PHISH root:

    python -m uvicorn backend.app.collector:app --host 127.0.0.1 --port 8001
    python research/whole_system/final_live_eval.py run --feed <openphish-feed.txt>
    python research/whole_system/final_live_eval.py summary

This connects to live phishing sites from this machine, as a real scan does. Results append
to ``runs/research/S3-final-live/results.jsonl`` (resumable).
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

os.environ.update(
    CRAWLER_URL="http://127.0.0.1:8001",
    ML_CNN_ARTIFACT_PATH=str(Path("runs/cnn-v3wide-c13-ensemble3-t2/url_cnn.json").resolve()),
    ML_CNN_ARTIFACT_SHA256="d60f27df440a9d9be200b0f518393ed2b08f078d0662ef2de7cfb0688859cc69",
    ML_CNN_ALLOW_UNGATED="true",
    APP_ENV="development",
    ML_ARTIFACT_PATH="",
    ML_ARTIFACT_SHA256="",
    DOMAIN_AGE_LOOKUP="true",
)
sys.path.insert(0, ".")
from backend.app.analysis import build_report  # noqa: E402
from backend.app.services.ml.offline import wilson  # noqa: E402

OUT = Path("runs/research/S3-final-live")
LOCKBOX = Path("data/feeds/lockbox")
# Page evidence that can raise a report to HIGH on its own (risk engine: HIGH/CRITICAL, >= 20).
PAGE_SEVERE = {
    "Sensitive form has an unrelated destination",
    "Authentication branding and destination mismatch",
    "Executable or script link observed",
    "Browser reports an unrelated sensitive destination",
}
AGE = "Recently registered domain"


def targets(feed: Path) -> list[tuple[str, str]]:
    found, seen = [], set()
    for line in feed.read_text(encoding="utf-8", errors="replace").splitlines():
        host = urlsplit(line.strip()).hostname
        if host and host not in seen:
            seen.add(host)
            found.append(("phishing", line.strip()))
    legit = (LOCKBOX / "final_legit_crux_202611.txt").read_text(encoding="utf-8").split()
    phishing = sorted(json.loads((LOCKBOX / "final_phishing.json").read_text()))
    rng = np.random.default_rng(2026)  # the domain-age measurement sample, recreated
    rng.choice(phishing, 400, replace=False)
    used = set(rng.choice(legit, 400, replace=False).tolist())
    pool = [h for h in legit if h not in used]
    for host in sorted(np.random.default_rng(7).choice(pool, 300, replace=False).tolist()):
        found.append(("legitimate", f"https://{host}/"))
    return found


def run_one(item):
    label, url = item
    started = time.time()
    try:
        r = build_report(url, remote=True)
        page, domain = r["page_analysis"], r["domain_analysis"]
        return {
            "label": label,
            "url": url,
            "classification": r["classification"],
            "risk_score": r["risk_score"],
            "cnn_warns": bool(r["url_cnn_prediction"]["is_phishing"]),
            "cnn_probability": r["url_cnn_prediction"]["calibrated_probability"],
            "page_availability": page.get("availability"),
            "page_reason": page.get("reason"),
            "age_days": domain.get("age_days"),
            "registration_reason": (domain.get("registration") or {}).get("reason"),
            "evidence": [e["title"] for e in r["evidence"]],
            "seconds": round(time.time() - started, 2),
        }
    except Exception as error:  # noqa: BLE001 -- one bad site must not stop the run
        return {"label": label, "url": url, "error": repr(error)[:300]}


def run(feed: Path):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "results.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(line)["url"] for line in path.read_text().splitlines()}
    todo = [t for t in targets(feed) if t[1] not in done]
    print(f"{len(todo)} to run", flush=True)
    with ThreadPoolExecutor(2) as pool, path.open("a", encoding="utf-8") as out:
        for i, row in enumerate(pool.map(run_one, todo), 1):
            out.write(json.dumps(row) + "\n")
            out.flush()
            if i % 50 == 0:
                print(f"{i}/{len(todo)}", flush=True)


def rates(y, flagged) -> dict:
    tp, fp = int((flagged & y).sum()), int((flagged & ~y).sum())
    return {
        "accuracy": float((flagged == y).mean()),
        "recall": tp / int(y.sum()),
        "recall_ci95": wilson(tp, int(y.sum())),
        "fpr": fp / int((~y).sum()),
        "fpr_ci95": wilson(fp, int((~y).sum())),
        "precision": tp / max(1, tp + fp),
    }


def summary() -> dict:
    rows = [json.loads(line) for line in (OUT / "results.jsonl").read_text().splitlines()]
    ok = [r for r in rows if "error" not in r]
    y = np.array([r["label"] == "phishing" for r in ok])
    cnn = np.array([r["cnn_warns"] for r in ok])
    page = np.array([bool(PAGE_SEVERE & set(r["evidence"])) for r in ok])
    age = np.array([AGE in r["evidence"] for r in ok])
    system = np.array([r["classification"] in ("HIGH", "CRITICAL") for r in ok])
    fetched = np.array([r["page_availability"] == "available" for r in ok])
    known = np.array([r["age_days"] is not None for r in ok])
    report = {
        "sites": {"phishing": int(y.sum()), "legitimate": int((~y).sum())},
        "errors": len(rows) - len(ok),
        "page_fetched": {
            "phishing": int((fetched & y).sum()),
            "legitimate": int((fetched & ~y).sum()),
        },
        "age_known": {"phishing": int((known & y).sum()), "legitimate": int((known & ~y).sum())},
        "cnn_alone": rates(y, cnn),
        "cnn_plus_page_checks": rates(y, cnn | page),
        "whole_system": rates(y, system),
        "added_by_domain_age": {
            "phishing": int((age & ~(cnn | page) & y).sum()),
            "legitimate": int((age & ~(cnn | page) & ~y).sum()),
        },
        "added_by_page_checks": {
            "phishing": int((page & ~cnn & y).sum()),
            "legitimate": int((page & ~cnn & ~y).sum()),
        },
    }
    (OUT / "summary.json").write_text(json.dumps(report, indent=1))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["run", "summary"])
    parser.add_argument("--feed", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        run(args.feed)
    print(json.dumps(summary(), indent=1))


if __name__ == "__main__":
    main()
