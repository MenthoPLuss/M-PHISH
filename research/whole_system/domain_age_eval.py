"""Domain age (RDAP): choose the "recently registered" cut-off, then measure it on other data.

Pre-registered in ``research/RESEARCH_LOG.md`` (2026-12-13) before any lookup was made.

``design``
    The 2026-12-06 live set (``runs/research/S1-live-system/results.jsonl``: 272 OpenPhish
    sites, 300 sealed-bank sites, with the whole-system verdict already recorded). For each
    candidate cut-off N, a report warns if the system warned or the domain is younger than
    N days. N is the largest candidate whose extra false alarms stay at or below 1% of the
    legitimate sites; it maximises detection under that limit.

``evaluate``
    A seeded sample of the Phase 11-final sets (400 new phishing, 400 new legitimate sites),
    which no decision about domain age has used. The CNN at T2 alone is compared with CNN or
    young domain at the chosen N.

    python research/whole_system/domain_age_eval.py design
    python research/whole_system/domain_age_eval.py evaluate --days N

RDAP answers are cached in ``runs/research/S2-domain-age/rdap.json`` so a rerun does not
query again.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

os.environ["DOMAIN_AGE_LOOKUP"] = "true"
sys.path.insert(0, ".")
from backend.app.services.domain import rdap  # noqa: E402
from backend.app.services.ml.offline import wilson  # noqa: E402

OUT = Path("runs/research/S2-domain-age")
CACHE = OUT / "rdap.json"
CANDIDATES = [7, 14, 30, 60, 90, 180, 365]
EXTRA_FPR_LIMIT = 0.01
SAMPLE = 400
SEED = 2026


def ages(hosts: list[str]) -> dict[str, int | None]:
    """Host -> age in days of its registry domain (None if unavailable)."""
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    domains = sorted({d for d in map(rdap.registry_domain, hosts) if d} - set(cache))
    final = ("not_found", "no_registration_date")

    def patient(domain):
        # Registries and rdap.org rate-limit bursts: 4 workers, up to 4 tries with growing pauses.
        for attempt in range(4):
            result = rdap.lookup(domain)
            if result["availability"] == "available" or result["reason"] in final:
                return result
            time.sleep(5 * (attempt + 1))
        return result

    if domains:
        with ThreadPoolExecutor(4) as pool:
            for i, (domain, result) in enumerate(
                zip(domains, pool.map(patient, domains), strict=True), 1
            ):
                # Transient failures (rate limits, timeouts) are not cached, so a rerun retries.
                if result["availability"] == "available" or result["reason"] in final:
                    cache[domain] = result
                if i % 50 == 0:
                    print(f"RDAP {i}/{len(domains)}", flush=True)
                    CACHE.write_text(json.dumps(cache, indent=0, sort_keys=True))
        OUT.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache, indent=0, sort_keys=True))
    found = {}
    for host in hosts:
        result = cache.get(rdap.registry_domain(host) or "", {})
        found[host] = result.get("age_days") if result.get("availability") == "available" else None
    return found


def rates(y, flagged) -> dict:
    tp, fp = int((flagged & (y == 1)).sum()), int((flagged & (y == 0)).sum())
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    return {
        "accuracy": float((flagged == (y == 1)).mean()),
        "recall": tp / n_pos,
        "recall_ci95": wilson(tp, n_pos),
        "fpr": fp / n_neg,
        "fpr_ci95": wilson(fp, n_neg),
        "precision": tp / max(1, tp + fp),
    }


def design() -> dict:
    rows = [
        json.loads(line)
        for line in Path("runs/research/S1-live-system/results.jsonl").read_text().splitlines()
    ]
    hosts = [urlsplit(r["url"]).hostname for r in rows]
    age = ages(hosts)
    y = np.array([r["label"] == "phishing" for r in rows], dtype=int)
    system = np.array([r["classification"] in ("HIGH", "CRITICAL") for r in rows])
    known = np.array([age[h] is not None for h in hosts])
    days = np.array([age[h] if age[h] is not None else 10**9 for h in hosts])
    table, chosen = {}, None
    for n in CANDIDATES:
        flagged = system | (days < n)
        extra = int((flagged & ~system & (y == 0)).sum())
        table[n] = rates(y, flagged) | {"extra_false_alarms": extra}
        if extra <= EXTRA_FPR_LIMIT * int((y == 0).sum()):
            chosen = n
    report = {
        "set": "S1 live (2026-12-06)",
        "age_known": {"phishing": int(known[y == 1].sum()), "legitimate": int(known[y == 0].sum())},
        "hostnames": {"phishing": int((y == 1).sum()), "legitimate": int((y == 0).sum())},
        "baseline_system": rates(y, system),
        "candidates": table,
        "chosen_days": chosen,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "design.json").write_text(json.dumps(report, indent=1))
    return report


def evaluate(days: int) -> dict:
    os.environ.update(
        ML_CNN_ARTIFACT_PATH=str(Path("runs/cnn-v3wide-c13-ensemble3-t2/url_cnn.json").resolve()),
        ML_CNN_ARTIFACT_SHA256="d60f27df440a9d9be200b0f518393ed2b08f078d0662ef2de7cfb0688859cc69",
        ML_CNN_ALLOW_UNGATED="true",
    )
    from backend.app.services.ml.url_cnn import get_url_cnn

    lockbox = Path("data/feeds/lockbox")
    legit = (lockbox / "final_legit_crux_202611.txt").read_text(encoding="utf-8").split()
    phishing = sorted(json.loads((lockbox / "final_phishing.json").read_text()))
    rng = np.random.default_rng(SEED)
    hosts = sorted(rng.choice(phishing, SAMPLE, replace=False).tolist()) + sorted(
        rng.choice(legit, SAMPLE, replace=False).tolist()
    )
    y = np.r_[np.ones(SAMPLE), np.zeros(SAMPLE)].astype(int)
    model = get_url_cnn()
    cnn = np.array([bool(model.predict_hostname(h).is_phishing) for h in hosts])
    age = ages(hosts)
    young = np.array([age[h] is not None and age[h] < days for h in hosts])
    known = np.array([age[h] is not None for h in hosts])
    report = {
        "set": f"Phase 11-final sample ({SAMPLE} + {SAMPLE}, seed {SEED})",
        "days": days,
        "age_known": {"phishing": int(known[y == 1].sum()), "legitimate": int(known[y == 0].sum())},
        "cnn_t2": rates(y, cnn),
        "domain_age_alone": rates(y, young),
        "cnn_or_young_domain": rates(y, cnn | young),
    }
    (OUT / "evaluate.json").write_text(json.dumps(report, indent=1))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["design", "evaluate"])
    parser.add_argument("--days", type=int)
    args = parser.parse_args()
    report = design() if args.command == "design" else evaluate(args.days)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
