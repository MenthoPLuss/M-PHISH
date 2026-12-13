"""Whole-system evaluation without live pages (run from the M-PHISH root).

Runs build_report(remote=False) on seeded random samples of the P11-early test split and
sealed set, and compares the report's verdict (HIGH or CRITICAL) with the CNN's own verdict.

    python research/whole_system/offline_eval.py

2026-12-06 result (3,000 per set, candidate cnn-v3wide-c13-ensemble3): system accuracy
85.70% (test) and 72.53% (sealed), identical to the CNN alone on all 6,000 hostnames; the
multimodal model is unconfigured, the domain collector is a stub and the URL rules cannot
reach the warning score on their own.
"""

import os
import sys
import time

import numpy as np

os.environ.update(
    ML_CNN_ARTIFACT_PATH=r"runs\cnn-v3wide-c13-ensemble3\url_cnn.json",
    ML_CNN_ARTIFACT_SHA256="6301ab4bf77bf881c117e59ba61981439890e0284bc355a8443c5e01aed10ca8",
    ML_CNN_ALLOW_UNGATED="true",
    APP_ENV="development",
    ML_ARTIFACT_PATH="",
    ML_ARTIFACT_SHA256="",
)
sys.path.insert(0, ".")
from backend.app.analysis import build_report  # noqa: E402

SAMPLE = 3000


def main():
    scores = np.load("runs/research/P11-early/scores.npz")
    rng = np.random.default_rng(0)
    for split in ("test", "sealed"):
        hosts, y = scores[f"{split}_hosts"], scores[f"{split}_y"]
        idx = rng.choice(len(y), SAMPLE, replace=False)
        started = time.time()
        system, cnn, levels = [], [], {}
        for k in idx:
            report = build_report(f"https://{hosts[k]}/", remote=False)
            system.append(report["classification"] in ("HIGH", "CRITICAL"))
            cnn.append(bool(report["url_cnn_prediction"]["is_phishing"]))
            levels[report["classification"]] = levels.get(report["classification"], 0) + 1
        system, cnn, truth = np.array(system), np.array(cnn), y[idx] == 1
        print(
            f"{split}: n={SAMPLE} system accuracy {(system == truth).mean():.2%}, "
            f"CNN alone {(cnn == truth).mean():.2%}, verdicts differ on "
            f"{(system != cnn).sum()}, levels {levels}, "
            f"{(time.time() - started) / SAMPLE * 1000:.1f} ms/report"
        )


if __name__ == "__main__":
    main()
