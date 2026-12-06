"""Whole-system evaluation with live page collection (run from the M-PHISH root).

Needs the collector running locally first (on Windows, SSL_CERT_FILE set to the certifi
bundle, because the Windows root store is filled lazily):

    python -m uvicorn backend.app.collector:app --host 127.0.0.1 --port 8001
    python research/whole_system/live_eval.py

This connects to live phishing sites from this machine, as a real scan does.

Phishing: every unique origin in today's OpenPhish feed. Legitimate: a seeded random sample
of the sealed legitimate bank. Each target goes through build_report(remote=True), exactly
like a scan from the dashboard or extension. Results append to results.jsonl (resumable).
"""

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
    ML_CNN_ARTIFACT_PATH=r"runs\cnn-v3wide-c13-ensemble3\url_cnn.json",
    ML_CNN_ARTIFACT_SHA256="6301ab4bf77bf881c117e59ba61981439890e0284bc355a8443c5e01aed10ca8",
    ML_CNN_ALLOW_UNGATED="true",
    APP_ENV="development",
    ML_ARTIFACT_PATH="",
    ML_ARTIFACT_SHA256="",
)
sys.path.insert(0, ".")
from backend.app.analysis import build_report  # noqa: E402

OUT = Path("runs/research/S1-live-system")
OUT.mkdir(parents=True, exist_ok=True)
FEED = Path("data/feeds/2026-12-06/raw/openphish-feed.txt")

targets, seen = [], set()
for line in FEED.read_text().splitlines():
    parts = urlsplit(line.strip())
    if parts.hostname and parts.hostname not in seen:
        seen.add(parts.hostname)
        targets.append(("phishing", line.strip()))
z = np.load("runs/research/P11-early/scores.npz")
bank = z["sealed_hosts"][z["sealed_y"] == 0]
for host in np.random.default_rng(0).choice(bank, 300, replace=False):
    targets.append(("legitimate", f"https://{host}/"))

results_path = OUT / "results.jsonl"
done = set()
if results_path.exists():
    done = {json.loads(line)["url"] for line in results_path.read_text().splitlines()}
todo = [t for t in targets if t[1] not in done]
print(f"{len(targets)} targets, {len(todo)} to run", flush=True)


def run(item):
    label, url = item
    started = time.time()
    try:
        r = build_report(url, remote=True)
        page = r["page_analysis"]
        return {
            "label": label,
            "url": url,
            "classification": r["classification"],
            "risk_score": r["risk_score"],
            "cnn_warns": bool(r["url_cnn_prediction"]["is_phishing"]),
            "cnn_probability": r["url_cnn_prediction"]["calibrated_probability"],
            "page_availability": page.get("availability"),
            "page_reason": page.get("reason"),
            "password_inputs": page.get("password_inputs"),
            "evidence": [e["title"] for e in r["evidence"]],
            "seconds": round(time.time() - started, 2),
        }
    except Exception as error:  # noqa: BLE001 -- one bad site must not stop the run
        return {"label": label, "url": url, "error": repr(error)[:300]}


with ThreadPoolExecutor(2) as pool, results_path.open("a", encoding="utf-8") as out:
    for i, row in enumerate(pool.map(run, todo), 1):
        out.write(json.dumps(row) + "\n")
        out.flush()
        if i % 25 == 0:
            print(f"{i}/{len(todo)}", flush=True)
print("DONE", flush=True)
