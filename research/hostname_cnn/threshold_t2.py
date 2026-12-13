"""T2: a stricter threshold for the final build, chosen on validation only.

The rule was pre-registered in ``RESEARCH_LOG.md`` (2026-12-07) before anything was computed.
T2 is the smallest threshold whose false-positive rate has a site-clustered 95% upper bound of
at most 1%. The bound comes from bootstrap draws that resample whole registered domains, so one
site with many user subdomains (``yupoo.com`` in H10) cannot hide inside the interval.

Nothing is retrained. The weights, the Platt calibration and every other field are copied from
the production export. Only ``threshold`` and ``model_version`` change, and a record of the
rule is added. The test split, the lockbox bank and the early holdout are not read.

    python -m research.hostname_cnn.threshold_t2

Writes ``runs/cnn-v3wide-c13-ensemble3-t2/``: ``url_cnn.json`` and ``threshold.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np

from backend.app.services.ml.offline import wilson
from backend.app.services.ml.url_cnn import UrlCnnModel, model_input
from backend.app.services.observations import registrable_domain

from .common import RESEARCH_RUNS, ROOT, git_state

BUILD = RESEARCH_RUNS / "F-c13-ensemble3"
SOURCE = ROOT / "runs" / "cnn-v3wide-c13-ensemble3" / "url_cnn.json"
SOURCE_SHA256 = "6301ab4bf77bf881c117e59ba61981439890e0284bc355a8443c5e01aed10ca8"
OUT = ROOT / "runs" / "cnn-v3wide-c13-ensemble3-t2"
LIMIT = 0.01
DRAWS = 2000
SEED = 2026


def platt(artifact: dict, z: np.ndarray) -> np.ndarray:
    s = artifact["calibration_slope"] * z + artifact["calibration_intercept"]
    return 1 / (1 + np.exp(-np.clip(s, -700, 700)))


def domain_draws(sites: np.ndarray, draws: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(domain index of every hostname, draws x domains resampling counts).

    Each draw resamples the registered domains with replacement; the count says how often each
    domain was picked. The same draws are reused for every threshold, so the bound is monotone.
    """
    domains, inverse = np.unique(sites, return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = np.zeros((draws, len(domains)), dtype=np.float32)
    for d in range(draws):
        counts[d] = np.bincount(rng.integers(0, len(domains), len(domains)), minlength=len(domains))
    return inverse, counts


def site_upper_fpr(flagged: np.ndarray, inverse: np.ndarray, counts: np.ndarray) -> float:
    """97.5th percentile of the FPR over domain-resampling draws (legitimate hostnames only)."""
    size = counts.shape[1]
    hits = np.bincount(inverse, weights=flagged.astype(float), minlength=size)
    total = np.bincount(inverse, minlength=size).astype(float)
    fpr = (counts @ hits) / np.maximum(counts @ total, 1)
    return float(np.percentile(fpr, 97.5))


def select_t2(y, p, sites, limit=LIMIT, draws=DRAWS, seed=SEED) -> dict:
    """The smallest threshold whose site-clustered FPR upper bound is at most ``limit``."""
    negative = y == 0
    inverse, counts = domain_draws(sites[negative], draws, seed)
    candidates = np.unique(np.append(p, 1.0))

    def upper(t):
        return site_upper_fpr(p[negative] >= t, inverse, counts)

    # The bound never rises as the threshold rises (same draws), so binary search is exact.
    lo, hi = 0, len(candidates) - 1
    if upper(candidates[hi]) > limit:
        raise ValueError("No threshold meets the limit")
    while lo < hi:
        mid = (lo + hi) // 2
        if upper(candidates[mid]) <= limit:
            hi = mid
        else:
            lo = mid + 1
    t = float(candidates[lo])
    return {"threshold": t, "site_upper_fpr": upper(t)}


def operating(y, p, sites, t) -> dict:
    flagged = p >= t
    neg, pos = y == 0, y == 1
    fp, tp = int(flagged[neg].sum()), int(flagged[pos].sum())
    top = sites[neg][flagged[neg]]
    names, hits = np.unique(top, return_counts=True) if len(top) else ([], [])
    worst = sorted(zip(hits, names, strict=True), reverse=True)[:5]
    without = neg & (sites != (worst[0][1] if worst else ""))
    return {
        "threshold": t,
        "legitimate": int(neg.sum()),
        "phishing": int(pos.sum()),
        "fpr": fp / int(neg.sum()),
        "fpr_wilson_ci95": wilson(fp, int(neg.sum())),
        "recall": tp / int(pos.sum()),
        "recall_wilson_ci95": wilson(tp, int(pos.sum())),
        "top_false_alarm_domains": [{"domain": str(n), "false_alarms": int(h)} for h, n in worst],
        "fpr_without_top_domain": float(flagged[without].mean()) if without.any() else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    started = time.time()
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f"{OUT} exists; T2 is chosen once")
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise SystemExit("The source is not the pre-registered artifact")
    artifact = json.loads(raw)
    scores = np.load(BUILD / "scores.npz")
    split = {}
    for name in ("validation", "calibration"):
        hosts = [str(h) for h in scores[f"{name}_hosts"]]
        y = scores[f"{name}_y"].astype(int)
        p = platt(artifact, scores[f"{name}_logit"])
        sites = np.array([registrable_domain(model_input(h)) or h for h in hosts])
        split[name] = (y, p, sites)

    y, p, sites = split["validation"]
    chosen = select_t2(y, p, sites)
    t2, old = chosen["threshold"], float(artifact["threshold"])
    inverse, counts = domain_draws(sites[y == 0], DRAWS, SEED)
    report = {
        "kind": "threshold selection (T2, validation only)",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git": git_state(),
        "rule": "smallest t with site-clustered 97.5th-percentile FPR <= 1% "
        f"({DRAWS} registered-domain draws, seed {SEED})",
        "source_artifact_sha256": SOURCE_SHA256,
        "legitimate_registered_domains": int(len(np.unique(sites[y == 0]))),
        "t2": chosen,
        "previous_threshold": {
            "threshold": old,
            "site_upper_fpr": site_upper_fpr(p[y == 0] >= old, inverse, counts),
        },
        "validation": {"t2": operating(y, p, sites, t2), "previous": operating(y, p, sites, old)},
        "calibration_split_reporting_only": {
            "t2": operating(*split["calibration"], t2),
            "previous": operating(*split["calibration"], old),
        },
        "test_split_scored": False,
        "lockbox_opened": False,
    }

    exported = artifact | {
        "threshold": t2,
        "model_version": "cnn-v3wide-c13-ensemble3-t2",
        "threshold_rule": report["rule"],
        "source_artifact_sha256": SOURCE_SHA256,
    }
    body = json.dumps(exported, sort_keys=True, allow_nan=False).encode()
    sha = hashlib.sha256(body).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "url_cnn.json"
    path.write_bytes(body)

    # The app's loader must accept the file and decide exactly by the new threshold.
    model = UrlCnnModel(str(path), sha, allow_ungated=True)
    if model.artifact is None:
        path.unlink()
        raise SystemExit(f"The app's loader refuses the export: {model.reason}")
    sample = np.random.default_rng(SEED).choice(len(y), 500, replace=False)
    hosts = scores["validation_hosts"]
    mismatched = 0
    for i in sample:
        prediction = model.predict_hostname(str(hosts[i]))
        mismatched += prediction.is_phishing != bool(p[i] >= t2)
        mismatched += abs(prediction.calibrated_probability - p[i]) > 1e-6
    if mismatched:
        path.unlink()
        raise SystemExit(f"The app disagrees with the validation scores on {mismatched} checks")
    report |= {
        "artifact": str(path.relative_to(ROOT)),
        "artifact_sha256": sha,
        "app_check": f"{len(sample)} validation hostnames: same probability and decision",
        "wall_minutes": (time.time() - started) / 60,
    }
    (OUT / "threshold.json").write_text(json.dumps(report, indent=1, default=float))
    v, prev = report["validation"]["t2"], report["validation"]["previous"]
    print(
        f"T2 = {t2:.4f} (was {old:.4f}); site-clustered FPR upper bound "
        f"{chosen['site_upper_fpr'] * 100:.2f}% (was "
        f"{report['previous_threshold']['site_upper_fpr'] * 100:.2f}%)\n"
        f"validation: FPR {prev['fpr'] * 100:.2f}% -> {v['fpr'] * 100:.2f}%, "
        f"recall {prev['recall'] * 100:.1f}% -> {v['recall'] * 100:.1f}%\n"
        f"{path.relative_to(ROOT)} sha256 {sha}"
    )
    return report


if __name__ == "__main__":
    main()
