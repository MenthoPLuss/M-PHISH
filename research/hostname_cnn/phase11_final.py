"""Phase 11-final: confirm the stricter threshold (T2) once, on data newer than every decision.

The plan and the pass criteria were pre-registered in ``RESEARCH_LOG.md`` (2026-12-07), before
T2 was computed and before any of this data existed. Two commands, run in this order:

``build``  (on or after 2026-12-08, once CrUX 2026-11 is published)
    Downloads CrUX 2026-11 and today's OpenPhish and Phishing Army feeds into
    ``data/feeds/<today>/raw/``, and builds:

    * new legitimate sites: CrUX 2026-11 hostnames absent from CrUX 2026-10;
    * new phishing: today's feed hostnames absent from every earlier phishing list.

    Both exclude registered domains and name stems of the h1-v2 dataset and registered domains
    of the lockbox bank; see the plan for the full list. Checksums go to the lockbox manifest.
    Nothing is scored.

``score``  (needs ``M_PHISH_LOCKBOX_UNLOCK=phase-11``; runs once)
    Scores the deployed ``cnn-v3-fresh`` and the candidate with the app's own loader. The
    candidate is evaluated at T2 (decides) and at its previous threshold (reported only).

    python -m research.hostname_cnn.phase11_final build
    M_PHISH_LOCKBOX_UNLOCK=phase-11 python -m research.hostname_cnn.phase11_final score
"""

from __future__ import annotations

import argparse
import datetime
import json
import time
import urllib.error

import numpy as np

from backend.app.services.ml import hostname_feeds as feeds

from . import lockbox
from .common import FEED, RESEARCH_RUNS, ROOT, describe, git_state, load_dataset, sha256_file
from .metrics import paired_difference, ranking
from .phase11_early import HOLDOUT as EARLY_HOLDOUT
from .phase11_early import logits, operating
from .threshold_t2 import domain_draws

EARLIEST = datetime.date(2026, 12, 8)
CRUX_OLD, CRUX_NEW = "202610", "202611"
FEED_URLS = {
    "openphish": "https://openphish.com/feed.txt",
    "phishing-army": "https://phishing.army/download/phishing_army_blocklist.txt",
}
EARLIER_FEEDS = [
    ROOT / "data" / "feeds" / "2026-11-27" / "raw" / "openphish-feed.txt",
    ROOT / "data" / "feeds" / "2026-11-27" / "raw" / "phishing-army-blocklist.txt",
    ROOT / "data" / "feeds" / "2026-12-06" / "raw" / "openphish-feed.txt",
]
H1 = ROOT / "data" / "feeds" / "research" / "h1-v2"
LEGIT = lockbox.LOCKBOX / f"final_legit_crux_{CRUX_NEW}.txt"
PHISHING = lockbox.LOCKBOX / "final_phishing.json"
OUT = RESEARCH_RUNS / "P11-final"
TEST_DOMAINS = {"amiprotected.it"}
MAX_LEGIT = 200_000
SEED = 2026
MIN_PHISHING = 300
BOOTSTRAP = 1000
DEPLOYED = ROOT / "runs" / "cnn-v3-fresh" / "url_cnn.json"
CANDIDATE = ROOT / "runs" / "cnn-v3wide-c13-ensemble3-t2" / "url_cnn.json"
CANDIDATE_SHA256 = "d60f27df440a9d9be200b0f518393ed2b08f078d0662ef2de7cfb0688859cc69"
PREVIOUS_THRESHOLD = 0.8465743900430913


def select_new(new: dict, earlier: set, blocked_registrable: set, blocked_stems: set) -> tuple:
    """Hostnames of ``new`` absent from ``earlier`` and clear of the blocked domains and stems."""
    counts, kept = {"listed": len(new)}, []
    for host in sorted(new):
        registrable, stem = lockbox.keys(host)
        if registrable in TEST_DOMAINS:
            reason = "feed test domain"
        elif host in earlier:
            reason = "listed earlier"
        elif registrable in blocked_registrable:
            reason = "blocked registered domain"
        elif stem in blocked_stems:
            reason = "name stem in the h1-v2 dataset"
        else:
            kept.append(host)
            continue
        counts[reason] = counts.get(reason, 0) + 1
    counts["kept"] = len(kept)
    return kept, counts


def build(today: datetime.date | None = None) -> dict:
    today = today or datetime.date.today()
    if today < EARLIEST:
        raise SystemExit(f"Phase 11-final is built on or after {EARLIEST}; today is {today}")
    if LEGIT.exists() or PHISHING.exists():
        raise SystemExit("The Phase 11-final sets exist; they are built once")
    if sha256_file(CANDIDATE) != CANDIDATE_SHA256:
        raise SystemExit("The candidate is not the pre-registered T2 artifact")
    raw = ROOT / "data" / "feeds" / today.isoformat() / "raw"
    crux_path = raw / f"crux-{CRUX_NEW}.csv.gz"
    try:
        feeds.download(feeds.CRUX["url"].format(month=CRUX_NEW), crux_path)
    except urllib.error.HTTPError as error:
        raise SystemExit(
            f"CrUX {CRUX_NEW} is not published yet ({error.code}); retry later"
        ) from error
    feed_paths = {n: feeds.download(u, raw / f"{n}-feed.txt") for n, u in FEED_URLS.items()}

    h1 = load_dataset(H1 / "combined.csv", H1 / "splits.json")
    pairs = [lockbox.keys(h) for h in h1.hosts]
    h1_registrable, h1_stems = {r for r, _ in pairs}, {s for _, s in pairs}
    bank_registrable = lockbox.reserved()["registrable"]
    old_phishing = set(feeds.phishing_hostnames(FEED / "raw" / "phishing-domains-ACTIVE.txt"))
    old_phishing |= set(json.loads(EARLY_HOLDOUT.read_text()))
    for path in EARLIER_FEEDS:
        old_phishing |= set(feeds.phishing_hostnames(path))
    found: dict[str, set[str]] = {}
    for name, path in feed_paths.items():
        for host in feeds.phishing_hostnames(path):
            found.setdefault(host, set()).add(name)
    all_phishing_registrable = {lockbox.keys(h)[0] for h in old_phishing | set(found)}

    crux_old = set(feeds.crux_hostnames(FEED / "raw" / f"crux-{CRUX_OLD}.csv.gz"))
    crux_new = feeds.crux_hostnames(crux_path)
    legit, legit_counts = select_new(
        crux_new,
        crux_old,
        h1_registrable | bank_registrable | all_phishing_registrable,
        h1_stems,
    )
    if len(legit) > MAX_LEGIT:
        rng = np.random.default_rng(SEED)
        legit = sorted(rng.choice(legit, MAX_LEGIT, replace=False).tolist())
    legit_registrable = {lockbox.keys(h)[0] for h in legit}
    phishing, phishing_counts = select_new(
        found,
        old_phishing,
        h1_registrable | bank_registrable | legit_registrable,
        h1_stems,
    )
    LEGIT.write_text("\n".join(legit) + "\n", encoding="utf-8")
    PHISHING.write_text(json.dumps({h: sorted(found[h]) for h in phishing}, indent=0))
    entry = {
        "built": time.strftime("%Y-%m-%d %H:%M:%S"),
        "legitimate": {
            "file": LEGIT.name,
            "sha256": sha256_file(LEGIT),
            "hostnames": len(legit),
            "filtering": legit_counts,
        },
        "phishing": {
            "file": PHISHING.name,
            "sha256": sha256_file(PHISHING),
            "hostnames": len(phishing),
            "by_feed": {n: sum(n in found[h] for h in phishing) for n in FEED_URLS},
            "filtering": phishing_counts,
        },
        "downloads": {
            p.name: sha256_file(p) for p in [crux_path, *feed_paths.values()] if p.exists()
        },
    }
    manifest = json.loads(lockbox.MANIFEST.read_text())
    manifest["phase11_final"] = entry
    lockbox.MANIFEST.write_text(json.dumps(manifest, indent=1))
    return entry


def site_interval(y, flagged, sites, draws=2000, seed=SEED) -> list[float]:
    """95% FPR interval resampling registered domains (reported; B decides on Wilson)."""
    negative = y == 0
    inverse, counts = domain_draws(sites[negative], draws, seed)
    size = counts.shape[1]
    hits = np.bincount(inverse, weights=flagged[negative].astype(float), minlength=size)
    total = np.bincount(inverse, minlength=size).astype(float)
    fpr = (counts @ hits) / np.maximum(counts @ total, 1)
    return [float(np.percentile(fpr, 2.5)), float(np.percentile(fpr, 97.5))]


def summarize(artifacts, y, z, groups, sites, bootstrap) -> tuple[dict, dict]:
    """Metrics and the pre-registered verdict (see RESEARCH_LOG.md, 2026-12-07)."""
    results = {}
    for name, artifact in artifacts.items():
        scores = z["deployed" if name == "deployed" else "candidate"]
        results[name] = ranking(y, scores) | {"operating": operating(artifact, y, scores, groups)}
        s = artifact["calibration_slope"] * scores + artifact["calibration_intercept"]
        flagged = 1 / (1 + np.exp(-np.clip(s, -700, 700))) >= artifact["threshold"]
        results[name]["operating"]["all"]["fpr_site_ci95"] = site_interval(y, flagged, sites)
    results["candidate_minus_deployed"] = paired_difference(
        y, z["deployed"], z["candidate"], bootstrap=bootstrap, seed=11
    )
    a = results["candidate_minus_deployed"]["recall_at_0.01_fpr"]["ci95"][0]
    b = results["candidate_t2"]["operating"]["all"]["fpr_ci95"][1]
    enough = int((y == 1).sum()) >= MIN_PHISHING
    verdict = {
        "A_detection": ("pass" if a > -0.005 else "fail") if enough else "inconclusive",
        "A_lower_bound": a,
        "B_false_alarms": "pass" if b <= 0.01 else "fail",
        "B_upper_bound": b,
    }
    verdict["deploy"] = verdict["A_detection"] == "pass" and verdict["B_false_alarms"] == "pass"
    return results, verdict


def score(processes: int) -> dict:
    if (OUT / "results.json").exists():
        raise SystemExit(f"{OUT} has results; Phase 11-final is scored once")
    started = time.time()
    lockbox.open_lockbox()  # refuses without the Phase 11 unlock
    entry = json.loads(lockbox.MANIFEST.read_text())["phase11_final"]
    for part, path in (("legitimate", LEGIT), ("phishing", PHISHING)):
        if sha256_file(path) != entry[part]["sha256"]:
            raise SystemExit(f"The {part} set does not match its manifest checksum")
    if sha256_file(CANDIDATE) != CANDIDATE_SHA256:
        raise SystemExit("The candidate is not the pre-registered T2 artifact")
    legit = LEGIT.read_text(encoding="utf-8").split()
    holdout = json.loads(PHISHING.read_text())
    phishing = sorted(holdout)
    hosts = legit + phishing
    y = np.r_[np.zeros(len(legit)), np.ones(len(phishing))].astype(int)

    saved = OUT / "scores.npz"
    if saved.exists():
        npz = np.load(saved)
        if npz["hosts"].tolist() != hosts:
            raise SystemExit("Saved scores cover different hostnames")
        z = {"deployed": npz["deployed_logit"], "candidate": npz["candidate_logit"]}
    else:
        z = {
            "deployed": logits(DEPLOYED, hosts, processes),
            "candidate": logits(CANDIDATE, hosts, processes),
        }
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            saved, hosts=np.array(hosts), y=y,
            deployed_logit=z["deployed"], candidate_logit=z["candidate"],
        )  # fmt: skip

    candidate = json.loads(CANDIDATE.read_bytes())
    artifacts = {
        "deployed": json.loads(DEPLOYED.read_bytes()),
        "candidate_t2": candidate,
        "candidate_previous_threshold": candidate | {"threshold": PREVIOUS_THRESHOLD},
    }
    platform = np.array([describe(h)["platform"] == "hosting platform" for h in hosts])
    feed_masks = {
        f"feed {n}": np.array([n in holdout.get(h, ()) for h in hosts]) for n in FEED_URLS
    }
    groups = {"hosting platform": platform, "ICANN suffix": ~platform} | feed_masks
    sites = np.array([lockbox.keys(h)[0] for h in hosts])
    results, verdict = summarize(artifacts, y, z, groups, sites, BOOTSTRAP)
    record = {
        "experiment_id": OUT.name,
        "kind": "final test (T2 confirmation)",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git": git_state(),
        "models": {
            "deployed": {"path": str(DEPLOYED.relative_to(ROOT)), "sha256": sha256_file(DEPLOYED)},
            "candidate_t2": {"path": str(CANDIDATE.relative_to(ROOT)), "sha256": CANDIDATE_SHA256},
        },
        "sets": entry,
        "bootstrap": BOOTSTRAP,
        "results": results,
        "verdict": verdict,
        "wall_minutes": (time.time() - started) / 60,
    }
    (OUT / "results.json").write_text(json.dumps(record, indent=1, default=float))
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["build", "score"])
    parser.add_argument("--processes", type=int, default=6)
    args = parser.parse_args(argv)
    if args.command == "build":
        print(json.dumps(build(), indent=1))
        return
    record = score(args.processes)
    for name in ("deployed", "candidate_t2", "candidate_previous_threshold"):
        r = record["results"][name]
        op = r["operating"]["all"]
        print(
            f"{name:29} R@1% {r['recall_at_0.01_fpr'] * 100:.1f}% | at threshold: "
            f"FPR {op['fpr'] * 100:.2f}% (Wilson {op['fpr_ci95'][1] * 100:.2f}% upper), "
            f"recall {op['recall'] * 100:.1f}%"
        )
    print(json.dumps(record["verdict"], indent=1))


if __name__ == "__main__":
    main()
