# Hostname CNN research

Research toward the next version of M-PHISH's hostname model. The app never imports anything
in this folder. Since 2026-12-13 the local `.env` serves the candidate at T2
(`cnn-v3wide-c13-ensemble3-t2`) in place of `cnn-v3-fresh`, by the user's decision.

## Status (2026-12-13)

- **Phase 1 audit:** done. See `phase1/`.
- **Wave 1 (one seed per idea):** finished.
  - Promoted:
    - More legitimate training data (H1).
    - Stacking the CNN with a character n-gram model (H4). Superseded by H12.
  - Not confirmed on 3 seeds: suffix dropout (H5b).
  - Rejected: schedule and SWA (H3), checkpoint selection (H2a), focal loss (H2c), and
    structure inputs (H5a).
- **Wave 2:** finished.
  - **Wide & Deep CNN (H12): confirmed on 3 seeds.** It adds a linear path over hashed
    character n-grams to the v3 CNN.
    - Recall at 1% false-positive rate: +3.9 points.
    - One model beats the deployed 3-member ensemble.
- **Waves 3–4:** finished.
  - **Wide & Deep on the H1 data:**
    - Confirmed: false alarms on legitimate hosting-platform sites fall from about 37% to 14%.
    - The cost: about 0.6 points of recall on the original validation set. That marginally
      misses H1's pre-registered limit of 0.5, so adopting it is a product decision.
    - Weighting the added data at one half does not change this trade-off.
  - **Suffix dropout:** rejected on Wide & Deep too.
- **Calibration (H10, 2026-11-26):** Platt calibration stays.
  - One website with many user subdomains (`yupoo.com`) causes a quarter of validation
    false alarms. Measured by site, the realistic false-alarm rate at the threshold is
    0.6-1.4%.
- **Final build (2026-11-26):** `F-c13-ensemble3`, the 3-seed ensemble of Wide & Deep on the
  H1 data.
  - Recall at 1% false-positive rate: +2.3 points over the deployed model (validation only).
  - 18 MB; 2.9 ms per hostname.
- **Backend loader (2026-11-27):** the app can now run the final build, but does not by
  default.
  - New format `m-phish-charcnn-v3-wide`: the v3 network plus one n-gram table per member.
  - `export_production.py` writes `runs/cnn-v3wide-c13-ensemble3/url_cnn.json`. The app's
    logits are identical to the build's on all 152,476 calibration and validation
    hostnames.
  - The app still serves `cnn-v3-fresh`. To switch, see `docs/URL_CNN_V3.md`.
- **Early final test (Phase 11-early, 2026-11-27): do not deploy (2 of 3 criteria pass).**
  - Phishing.Database stopped updating on 2026-10-02, so the new-phishing holdout (137,887
    hostnames) comes from the live OpenPhish and Phishing Army feeds.
  - Passed: recall at 1% FPR is +3.5 points over the deployed model on unseen data, and test-split
    pAUC is +0.040.
  - Failed: the candidate's false-alarm rate on the 200,000-site legitimate bank is 1.05% (upper
    bound 1.09%) against a 1.0% limit. The deployed model's is higher, at 1.59%.
  - The app is unchanged. The next step is a product decision or a stricter threshold; see the
    last entry in `RESEARCH_LOG.md`.

- **Stricter threshold T2 (2026-12-07):** chosen on validation only, by a rule pre-registered
  before computing.
  - Threshold 0.8847 (was 0.8466). Site-clustered FPR upper bound 0.99% (was 1.43%).
  - Validation recall 56.3% (was 59.3%). Same weights.
  - Export: `runs/cnn-v3wide-c13-ensemble3-t2/`.
- **Phase 11-final (2026-12-13): A passes, B fails.**
  - Data: 124,028 new legitimate sites (CrUX 2026-11) and 16,874 new phishing hostnames.
  - Passed (A): recall at 1% FPR is +5.61 points [+4.84, +6.30] over `cnn-v3-fresh`.
  - Failed (B): the candidate's FPR at T2 on new sites is 1.20% [1.14, 1.27] against a 1.0%
    limit. `cnn-v3-fresh` is at 3.25%, and on hosting platforms 61.4% against 11.7%.
  - The user had connected the candidate before the test, and that decision stands. It is
    still `release_gate: failed`.
- **Domain age (RDAP, 2026-12-13): context only.**
  - The 60-day rule was chosen on the 2026-12-06 set.
  - On held-out new sites it adds 20% false alarms, against a 1% limit.
  - The app shows a "Recently registered domain" note that never changes the verdict.
- **Whole system on 568 live sites (S3, 2026-12-13):**
  - Accuracy 76.1%, recall 52.2%, FPR 2.67%, precision 94.6%.
  - The CNN alone: 76.6%, 52.2%, 1.67%, 96.6%.
  - Page checks caught no extra phishing.

Every decision, with its evidence, is in [`RESEARCH_LOG.md`](RESEARCH_LOG.md).

## Layout

| Path | Contents |
| --- | --- |
| `RESEARCH_LOG.md` | Dated decision log: results, confidence intervals, failures and fixes |
| `phase1/` | Audit reports, the audit script and its output |
| `hostname_cnn/train.py` | Trainer; its defaults reproduce the production recipe |
| `hostname_cnn/models.py`, `numpy_v4.py` | Candidate networks (v3, v4, Wide & Deep) and their NumPy runtime |
| `hostname_cnn/compare.py`, `metrics.py` | Paired bootstrap comparisons, fixed-recall read-outs, ensembles and stacking |
| `hostname_cnn/datasets.py`, `ngram.py`, `lockbox.py` | Dataset variants, the n-gram baseline, and the sealed test set |
| `hostname_cnn/calibration.py` | H10: calibrator comparison, threshold stability, false alarms by site |
| `hostname_cnn/final_build.py` | Merges finished runs into one ensemble artifact and checks it on every hostname |
| `hostname_cnn/phase11_early.py` | The early final test: builds the new-phishing holdout and scores both models once |
| `hostname_cnn/threshold_t2.py`, `phase11_final.py` | The stricter threshold (T2) and its one-time confirmation on data published after 2026-12-08 |
| `hostname_cnn/export_production.py` | Converts a final build to the app's `m-phish-charcnn-v3-wide` format and checks the app's loader on every hostname |
| `hostname_cnn/tests/` | Tests for parity, invariances, metrics and safeguards |
| `whole_system/` | Whole-app measurements: domain age (`domain_age_eval.py`) and the final live run (`final_live_eval.py`) |

## Running

From the repository root:

```
python -m pytest research -q
python -m research.hostname_cnn.train --exp-id <id> --hypothesis <H> [options]
python -m research.hostname_cnn.compare diff --control <run> --candidates <run> ...
python -m research.hostname_cnn.calibration --name <name> --runs <run> ...
python -m research.hostname_cnn.final_build --name <name> --runs <run> ...
python -m research.hostname_cnn.export_production --build F-<name>
python -m research.hostname_cnn.phase11_early build|score   # score needs the Phase 11 unlock
python -m research.hostname_cnn.threshold_t2
python -m research.hostname_cnn.phase11_final build|score   # from 2026-12-08
python research/whole_system/domain_age_eval.py design|evaluate --days 60
python research/whole_system/final_live_eval.py run --feed <feed.txt>   # collector on :8001
python research/whole_system/final_live_eval.py summary
```

Runs are written to `runs/research/<id>/`. That folder and the datasets under `data/feeds/`
are not in git: they are built locally from public sources.

## Rules the code enforces

- **Test split:** never scored. Screening reads the validation split only.
- **Sealed set:** the final test set opens only with `M_PHISH_LOCKBOX_UNLOCK=phase-11`.
- **Provenance:** each run records:
  - the git commit and a hash of its exact source files, with a copy of those files;
  - the dataset and split hashes;
  - its full configuration.
- **Parity:** every exported model must match its NumPy runtime within 1e-3 (target 1e-5).
