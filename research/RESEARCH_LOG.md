# Hostname CNN v4 research log

Newest entries last. Each entry records what was decided and why, and points to the run or
file that holds the evidence. Numbers come from `runs/research/*/experiment.json`.

## 2026-11-24

### Phase 1 approved (user: "approve with your recommendations")

- **Order:** data and objective (H1, H2, H3) before architecture (H5, H6), then pretraining.
- **Release gate:** unchanged in the app. Research adds a separate, informational score on
  attacker-registered hostnames.
- **n-gram member (H4):** a candidate. It must earn its place by the same promotion rule.
- **Code:** branch `cnn-v4-research`, new package `research/hostname_cnn/`, no edits to
  `backend/`. Backend lint and the 92 backend tests still pass. Nothing is committed yet;
  each run stores a copy of its source files and their SHA-256 (`code_sha256`).
- **Locked test:** wait for snapshots taken on or after 2026-12-08.

### P0 prerequisites done

| Item | Result |
| --- | --- |
| Harness | `common`, `metrics`, `train`, `compare`, `score`, `datasets`, `ngram`, `tags`, `lockbox`, `models`, `numpy_v4`; 8 research tests pass |
| Provenance | every run records git commit, branch, dirty flag, code hash, dataset and splits SHA-256, full config, history, chosen epoch |
| Lockbox part 1 | 200,000 CrUX 2026-10 legitimate hostnames (49,127 with subdomains, 2,013 on hosting platforms) sharing no hostname, registered domain or stem with training data; SHA-256 `b6f49803…3c557d`; readable only with `M_PHISH_LOCKBOX_UNLOCK=phase-11` |
| Lockbox parts 2–3 | reference snapshots recorded (Phishing.Database `70c6c2e2…`, CrUX 202610 `410165bb…`); build after 2026-12-08 |
| Control | `P0.5-control-random-s42` reproduces production epoch 1 exactly (train 0.5101, validation 0.4044 vs 0.4043) |

### Decisions made while preparing wave 1

1. **Length-bucketed batching under test.** Epochs take 163 s vs 287 s (1.8x). A seed-matched
   pair of controls (random vs bucketed) decides whether it is accuracy-neutral. All wave-1
   screens use bucketing and are compared only with the bucketed control, so their
   comparisons are valid either way.
2. **Multi-scale linear stem dropped from H6.** Parallel linear convolutions with kernels
   3/5/7, summed or fused by a 1x1, are exactly one kernel-7 convolution. They add no
   capacity. Multi-scale remains only where a nonlinearity follows (kernel-7 depthwise blocks).
3. **Parameter matching.** Default v4 had 131,266 parameters vs 89,442 because component
   pools widen the head input. H5a uses hidden 64 (about 94,000 parameters) and H6 uses
   C = 48 (about 92,000), so any gain is not just "more parameters".
4. **H8 training run dropped.** The first rule (popular *registered domain*) wrongly tagged
   attacker-chosen subdomains on free hosting and dynamic DNS, such as `*.work.gd` and
   `*.liveblog365.com`. The narrowed rule (the hostname itself is a CrUX site or Tranco domain,
   or has an institutional suffix) tags 884 training phishing rows (0.9%). That is too few for
   down-weighting to produce a measurable effect. The tags stay as an evaluation lens.
5. **H1 dataset `h1-v2`.**
   - Added 90,120 legitimate hostnames: 5,101 hosting-platform, 16,173 longer than 30
     characters, 68,846 with 4+ labels.
   - Removed 3,292 linked to the phishing list and 16,580 touching the lockbox.
   - New registered domains are split by a hash of the domain (55/15/15/15).
   - All 419,036 earlier hostnames keep their split.

### Wave 1 queue (seed 42, bucketed, 7 threads, validation only)

| Lane | Experiment | Hypothesis | Change |
| --- | --- | --- | --- |
| A | E3a-cosine20-last-s42 | H3 | cosine over 20 epochs to 1%, keep last epoch |
| A | E5b-suffixdrop0.2-s42 | H5 | suffix dropout 0.2 (v3) |
| A | E1-h1v2-s42 | H1 | dataset h1-v2 |
| A | E2b-pauc0.25-s42 | H2 | + one-way pAUC hinge |
| B | E5a-v4-structure-components-s42 | H5 | label/position embeddings + component pools |
| B | E6-v4-convnext-s42 | H6 | ConvNeXt-1D blocks |
| B | E3b-cosine20-swa5-s42 | H3 | SWA of last 5 epochs |
| B | E2c-focal1-s42 | H2 | focal loss, gamma 1 |
| — | E4-ngram-markers | H4 | done: validation ROC-AUC 0.9162, pAUC 0.764, recall at 0.5% FPR 55.1%, at 1% FPR 61.0% |
| — | E2a | H2 | computed from the controls' saved per-epoch logits (no training) |

### 19:20 — control (bucketed) and H2a

- `P0.5-control-bucketed-s42`: best epoch 19 of 24; validation ROC-AUC 0.9020, pAUC 0.741,
  recall at 0.5% FPR 53.4%, at 1% FPR 59.4%; NumPy parity 5.0e-6; 66 min. The production
  member with the same seed scored ROC-AUC 0.9024 and recall at 1% FPR 59.4% on the same
  hostnames, so the bucketed control reproduces production.
- **H2a rejected.** Every epoch was rescored on the calibration split and an epoch chosen
  there; the choice was judged on validation (`comparisons/E2a__P0.5-control-bucketed-s42.json`).

  | Rule | Epoch | Validation recall at 1% FPR | vs production rule (95% CI) |
  | --- | ---: | ---: | --- |
  | production (validation BCE) | 19 | 59.4% | — |
  | calibration BCE | 24 | 59.5% | +0.03 pts [−0.44, +0.50] |
  | calibration pAUC / recall at 0.5% FPR | 17 | 58.7% | −0.70 pts [−1.22, −0.36] |

  Epoch-to-epoch swings in low-FPR metrics are noise that does not transfer between splits.
  The production selection rule stays. H2 continues only through the loss (E2b, E2c).

### 20:15 — faithful control; training noise; bucketing verdict

`P0.5-control-random-s42` (faithful): best epoch 19 of 24, validation ROC-AUC 0.9034,
pAUC 0.747, recall at 0.5% FPR 52.7%, at 1% FPR 59.0%; 116 min.

**Training noise measured.** Four runs of the identical recipe with random batches: the
three production members (seeds 42–44, 14 threads) and the research control (seed 42,
7 threads). All are scored on the same 62,045 validation hostnames.

| Metric | Mean of 4 | SD | Bucketed control |
| --- | ---: | ---: | ---: |
| ROC-AUC | 0.9031 | 0.0006 | 0.9020 |
| pAUC (FPR <= 1%) | 0.7495 | 0.0035 | 0.7413 |
| Recall at 0.1% FPR | 36.8% | 3.1 pts | 28.5% |
| Recall at 0.25% FPR | 47.3% | 1.3 pts | 45.2% |
| Recall at 0.5% FPR | 53.7% | 0.6 pts | 53.3% |
| Recall at 1% FPR | 59.3% | 0.6 pts | 59.4% |

- The paired bootstrap over validation hostnames ignores this training noise, which dominates
  at the tail. **Decision rule updated:** a screen is promoted only if its difference from
  the seed-matched control exceeds 2 training SDs *and* the paired-bootstrap 95% interval
  excludes 0. Recall at 0.1% FPR is reported but never decides on one seed.
- **Bucketing is not proven neutral.** At 0.5–1% FPR it matches; at 0.1% FPR, pAUC and
  ROC-AUC it sits below all four random-batch runs (about 2–3 SD). Wave 1 keeps it for cheap
  *screening*, compared only with the bucketed control. Every promoted candidate is confirmed
  with random batches over 3 seeds against random-batch controls.

### 23:45 — wave 1 screens read; three failures diagnosed and fixed

All screens: seed 42, bucketed batches, paired bootstrap (500) against `P0.5-control-bucketed-s42`
on the 62,045 shared validation hostnames (`runs/research/comparisons/diff__*.json`).

| Screen | Hyp. | ROC-AUC | pAUC | Recall at 0.5% FPR | Recall at 1% FPR | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| E5b suffix dropout 0.2 | H5 | +0.0030 [+0.0017, +0.0045] | +0.0137 [+0.0079, +0.0197] | +1.77 [+0.50, +2.88] | +1.17 [+0.26, +1.96] | **promoted** to 3-seed confirmation |
| E1 dataset h1-v2 | H1 | −0.0059 [−0.0075, −0.0044] | +0.0139 [+0.0068, +0.0214] | +1.07 [−0.26, +2.54] | +0.12 [−0.47, +1.26] | **promoted** on its pre-registered metric (below) |
| E6 ConvNeXt-1D | H6 | +0.0027 [+0.0013, +0.0041] | +0.0131 [+0.0068, +0.0195] | +0.44 [−0.65, +1.54] | −0.30 [−1.00, +0.65] | not promoted: ranking gain, no operating-point gain |
| E5a v4 structure + component pools | H5 | +0.0012 [−0.0002, +0.0027] | +0.0031 [−0.0040, +0.0112] | +0.03 [−1.34, +1.36] | +0.07 [−0.77, +0.84] | null; not promoted |
| E3b cosine 20 + SWA 5 | H3 | −0.0012 [−0.0025, +0.0000] | +0.0034 [−0.0028, +0.0095] | −0.97 [−2.35, +0.22] | −1.26 [−1.87, −0.50] | rejected |
| E3a cosine 20, last epoch | H3 | −0.0013 [−0.0027, −0.0001] | +0.0027 [−0.0035, +0.0085] | −1.31 [−2.52, +0.24] | −1.25 [−1.95, −0.53] | rejected |
| E2b pAUC hinge 0.25 | H2 | — | — | — | — | invalid run (collapsed); corrected rerun queued |

Recall columns are percentage points.

- **The bucketed control is an unlucky draw at the tail.** Every screen beats it on recall at
  0.1% FPR (+6.5 to +10.8 pts, including the rejected E3b) and most on pAUC. It sat 2.3 SD
  below the four random-batch runs there. Screens are therefore decided on ROC-AUC and recall
  at 0.5% and 1% FPR, where it matched the random runs; tail metrics wait for the 3-seed
  confirmation against random-batch controls.
- **E5b mechanism matches H5.** Gains concentrate where evidence lies outside the suffix:
  recall at 1% FPR within subdomain hostnames +8.4 pts, hosting platform +6.1 pts (ROC-AUC
  +0.024), longer than 50 characters +13.8 pts; bare `.com` +0.9 pts. No subgroup loses more
  than 0.9 pts. Against the mean of the four random-batch runs it is still +3.2 SD
  (ROC-AUC), +2.3 SD (recall at 0.5%) and +2.2 SD (recall at 1%).
- **E1 (H1), pre-registered metric: FPR at fixed recall on platform, long and deep
  legitimate hostnames.** Thresholds give 59% recall on the shared validation phishing
  (about today's 1% FPR point). The control was scored on the 13,916 added validation
  hostnames with `score --only-new` (`comparisons/fixed_recall__*.json`).

  | Group | Control | E1 | Difference [95% CI] |
  | --- | ---: | ---: | --- |
  | Legitimate, hosting platform (already in validation, n=137) | 43.8% FPR | 16.1% | −27.7 pts [−35.0, −20.4] |
  | Legitimate, hosting platform (added, n=774) | 43.0% | 18.9% | −24.2 pts [−27.7, −21.1] |
  | Legitimate, longer than 30 (already in validation, n=438) | 13.0% | 3.7% | −9.4 pts [−12.1, −6.4] |
  | Legitimate, 4+ labels (added, n=11,979) | 3.7% | 1.5% | −2.2 pts [−2.5, −1.8] |
  | Other legitimate (n=35,308) | 0.95% | 0.90% | −0.05 pts [−0.16, +0.06] |
  | Phishing, hosting platform (n=8,799) | 98.5% recall | 94.4% | −4.1 pts [−4.7, −3.6] |
  | Phishing, longer than 30 (n=6,575) | 94.5% recall | 90.8% | −3.6 pts [−4.3, −2.9] |

  The overall primary metric stays within the pre-registered −0.5 pts (recall at 0.5% FPR
  +1.07, at 1% +0.12). The platform-phishing recall loss is the trade H1 named in advance. The
  ROC-AUC drop on the original validation is expected: that split carries the same
  source–label confound (8,799 platform phishing vs 137 platform legitimate), so it rewards the
  shortcut H1 removes.
- **E5b on the same added hostnames** cuts platform-legitimate FPR only from 43.0% to 37.7%
  (−5.3 pts [−7.5, −3.0]) at almost no recall cost. H1 changes the learned prior; H5 changes
  what evidence the model uses. They look complementary, so **E1 + E5b is the next combined
  candidate**.
- **H3 rejected.** E3a crashed at epoch 8 (disk full). Its trajectory equals E3b's exactly
  through epoch 7 (SWA only averages passively; deterministic training), so E3a's result is
  E3b's epoch-20 checkpoint (`compare diff ... E3b-cosine20-swa5-s42@20`); no rerun. Finishing
  the anneal costs 1.25 pts of recall at 1% FPR: the risk the proposal named (the train/
  validation gap widens at a low learning rate).
- **E2b collapsed in epoch 1.** Every hidden ReLU of the dense head was negative for every
  input, so the output was a constant bias with zero gradient. The hinge spreads its gradient
  over the k ≈ 7 hardest negatives per batch (≈ 2w/k each against ≈ 0.5/128 per sample from
  BCE), so at w = 0.25 the hardest negatives got about 18x the BCE gradient from step 0. This is
  an optimisation failure, not evidence about H2. **Deviation from the pre-registered range
  (0.1–0.5):** the rerun E2b2 uses w = 0.05 (≈ 3.7x BCE on those negatives), off for the 3
  warm-up epochs, then ramped in over 2. The trainer now stops a run whose validation output
  is constant.
- **H4, n-gram (E4).** Alone it matches the deployed 3-member CNN ensemble at the operating
  point and beats it on ROC-AUC. Stacking (logistic regression fitted on the calibration
  split) adds to both. Its logit correlation with a CNN member is 0.93, against 0.965 between
  CNN seeds.

  | Model (validation) | ROC-AUC | pAUC | Recall at 0.5% FPR | Recall at 1% FPR |
  | --- | ---: | ---: | ---: | ---: |
  | Deployed ensemble (mean of 3 members) | 0.9098 | 0.7636 | 55.4% | 61.1% |
  | n-gram E4 | 0.9162 | 0.7638 | 55.1% | 61.0% |
  | Stack: ensemble + n-gram (n-gram weight 0.63) | 0.9190 | 0.7723 | 56.9% | 62.9% |

  A paired interval for the stack vs the ensemble is pending.

**Infrastructure fixes.**
- **Disk.** C: is full: 200 of 201 GB, about 930 MB free. It is not this work: runs total
  228 MB and the session's scratchpad 22 MB. This is reported to the user, and nothing
  outside the work was deleted.
- **Queue scripts.** They logged `$?` after `$(date)`, so every run showed exit 0. Fixed in
  wave 1b with `rc=$?`.
- **E1 crash.** E1 crashed while writing its record (a relative dataset path in
  `provenance`). Fixed with `repo_relative`. The new `train --finalize` rebuilds the record
  from the saved per-epoch validation logits (the log must agree) and records the
  training-time code hash from the run's code snapshot. Re-finalizing with the original 7
  threads gives a byte-identical artifact (`542262f4…`); 5 threads changed the last digits of
  the Platt fit.
- **Production members.** `production_members.py` exposes the three deployed members
  (seeds 42–44) as read-only runs `P0-production-member-s*`. These are the seed-matched
  random-batch controls for confirmation. They reproduce the earlier numbers.
- **Tests.** Two new research tests: the pAUC schedule and the recovery consistency check.
  10 pass.

**Queued (wave 1b, 7 threads per lane).**
- Lane A2: `C5b-suffixdrop0.2-random-s42`, then `-s43`.
- Lane B2, after E2c: `E2b2-pauc0.05-start3-ramp2-s42`, then `C5b-suffixdrop0.2-random-s44`.

### 00:00 — H2c rejected; H4 promoted; new hypothesis H12 (Wide & Deep)

- **E2c focal γ = 1 rejected.** ROC-AUC −0.0028 [−0.0041, −0.0013], beyond the pre-registered
  limit of −0.002. Recall at 0.5% FPR +0.18 [−1.05, +1.40], at 1% −0.69 [−1.47, +0.14]. Its
  pAUC gain (+0.012) is in the range every screen shows against the unlucky control.
- **E2b2 delayed start verified.** Epoch 1 of `E2b2-pauc0.05-start3-ramp2-s42` equals the
  control's to every printed digit (train 0.5285, validation 0.4050, pAUC 0.6968). The pAUC
  term is therefore the only difference after epoch 3.
- **H4 promoted.** Combinations are now saved as runs (`compare combine --save` writes
  `X-<name>`), so they get the same paired bootstrap as single models. Stacking the deployed
  ensemble with E4 vs the deployed ensemble (`diff__X-prod-ensemble-mean__*.json`):

  | Metric | Difference [95% CI] |
  | --- | --- |
  | ROC-AUC | +0.0092 [+0.0082, +0.0100] |
  | pAUC | +0.0088 [+0.0060, +0.0117] |
  | Recall at 0.5% FPR | +1.53 pts [+0.44, +2.40] |
  | Recall at 1% FPR | +1.80 pts [+1.09, +2.35] |

  The ensemble's training noise is smaller than one member's (about SD/√3), so +1.80 is
  about 5 SD.
- **Memorisation check (`comparisons/H4_stem_seen_unseen.json`).** 57,076 of 62,045
  validation hostnames have a stem never seen in training.

  | Subset | n-gram alone vs ensemble, recall at 1% | Stack vs ensemble, recall at 1% |
  | --- | --- | --- |
  | Stem seen (4,969) | +3.18 [+0.67, +5.21] | +1.16 [+0.33, +3.27] |
  | Stem unseen (57,076) | −0.82 [−1.72, +0.19] | +1.56 [+0.99, +2.33] |

  The n-gram's standalone strength at the operating point is memorised stems. The stack's
  gain is not: it holds on unseen stems, so the two models carry complementary evidence.
- **Caveat: E4's C was chosen on the calibration split, which also fits the stack.** The stack
  weights are mildly optimistic in-sample. Validation, where everything is judged, is
  untouched.

**H12 — Wide & Deep hostname CNN (new; follows from H4).**

- **Limitation:** the CNN's 89k parameters must both compose patterns and memorise lexical
  items (brand tokens, platform and TLD strings). A linear model with about 10^6 n-gram weights
  ties the 3-member ensemble at the operating point, and stacking adds 1.8 pts, including
  1.56 on unseen stems. The CNN is missing information it could use. Post-hoc stacking learns
  only one weight per model, and a second model breaks the single-artifact inference
  contract.
- **Why it should help:** f(x) = g_deep(x) + w·φ(x), where φ(x) is the hashed, role-tagged
  character 1–5-gram indicator vector divided by √(number of n-grams). That approximates E4's
  L2-normalised TF-IDF row. Training both jointly fits the CNN to what the linear path does not
  already explain, so each part can specialise: memorisation in w, composition in g. Post-hoc
  stacking is a restricted case (w trained alone, then one mixing weight), so the joint
  optimum's training loss is at least as low. The table starts at zero and is created without
  drawing random numbers, so step 0 is exactly the seed-42 control: the same parameters, the
  same random-number state, the same dropout masks (`test_v3wide_starts_as_exactly_the_v3_control`).
- **Evidence:** the H4 stack (above). Logit correlation n-gram vs CNN is 0.93, against 0.965
  between CNN seeds.
- **Experiment:** `E12-v3wide-s42`.
  - Setup: 2^20 buckets; 1,138,018 parameters (89,442 deep); bucketed screen against
    `P0.5-control-bucketed-s42`.
  - Also compared with the post-hoc stack of that control and E4, to test whether joint
    training beats stacking.
  - Implementation: `models.with_wide`, `models.wide_term` / `ngram_buckets` (the same
    integer hash in int64 for PyTorch and NumPy), and the v4 runtime (v3 equals v4 with
    structure and component pools off).
  - Parity is 4.0e-7 on a smoke run. NumPy latency is 2.2 ms per hostname. The artifact is
    about 6 MB (v3: 0.48 MB).
  - Checkpoints are about 4 MB each, so the trainer now keeps only the one the val_bce rule
    selects for wide networks (`--prune-checkpoints`, tested).
- **Could go wrong:**
  1. The wide path memorises training stems. Read the stem-unseen subset now, and the
     temporal lockbox later.
  2. The wide path learns faster and the CNN under-trains. Check by ablating the trained
     model's wide path.
  3. Hash collisions, from millions of distinct n-grams in 2^20 buckets.
  4. Deployment needs a new artifact format and loader: a later decision for the user, since
     the app is out of scope here.
- **Metric:** primary metrics vs the seed-matched control, recall at 1% FPR on stem-unseen
  hostnames, and the same metrics vs the post-hoc stack (control + E4).

**Lane B2 (relaunched before it started).** E2b2, then `E12-v3wide-s42`, then
`C5b-suffixdrop0.2-random-s44`. Research tests: 14 pass. No file under `backend/`,
`frontend/` or `extension/` is modified.

### 00:15 — E2b2 not evaluable under the production stopping rule; E12 early epochs

- **E2b2.** Once the pAUC term turned on (epoch 4), validation pAUC rose faster than the
  control's: 0.7508 at epoch 8, against the control's best of 0.7413 at epoch 19. Validation
  BCE also rose, from 0.385 to 0.410, because the hinge changes the logit scale. The proposal
  anticipated this ("calibration may degrade; Platt refitting covers it"). The val-BCE early
  stop ended the run at epoch 8 and chose epoch 3, before the term was active, so the record
  says nothing about H2b. **Next:** rerun with a fixed schedule (`--patience 0 --select
  last`), so the stopping rule does not penalise the logit scale the objective changes.
- **E12 (Wide & Deep).** Validation BCE at epoch 5 is 0.3514, already below the control's best
  over all epochs (0.3610 at epoch 19; at epoch 5 the control had 0.3775). This is not yet a
  verdict.
- **Leftover queue process.** The first lane-B2 shell, stopped before relaunch, outlived
  TaskStop. It re-read the rewritten script after its wait loop, hit a syntax error and
  exited without running anything. The run-id guard would have refused duplicates anyway.

## 2026-11-25

### 01:10 — H12 Wide & Deep: largest gain so far; C5b seed 42 weak; work moved to E:

**E12-v3wide-s42** (screen, bucketed, seed 42). Early stop at epoch 18; epoch 13 chosen. NumPy
parity is 1.1e-6. Paired bootstrap on the 62,045 validation hostnames; recall in percentage points.

| E12 vs | ROC-AUC | pAUC | Recall at 0.5% FPR | Recall at 1% FPR |
| --- | --- | --- | --- | --- |
| Seed-matched control (identical at step 0) | +0.0140 [+0.0122, +0.0153] | +0.0324 [+0.0263, +0.0385] | +4.23 [+3.25, +5.44] | +2.98 [+2.26, +3.90] |
| Deployed 3-member ensemble | +0.0062 [+0.0047, +0.0074] | +0.0101 [+0.0060, +0.0139] | +2.19 [+1.40, +3.14] | +1.33 [+0.59, +2.14] |
| Post-hoc stack (control + E4 n-gram) | −0.0026 [−0.0035, −0.0017] | +0.0049 [+0.0014, +0.0084] | +1.60 [+0.69, +2.74] | +0.10 [−0.62, +0.92] |

- **Size of the gain.** Against the control it is 5–7 training SDs at the operating point, far
  beyond the bucketed control's tail luck. One Wide & Deep model beats the 3-member ensemble.
- **Joint training vs stacking.** Joint training matches or beats post-hoc stacking at the
  operating point with one artifact, so the single-artifact inference contract holds.
- **Memorisation check passed (`comparisons/H12_memorisation_and_ablation.json`).** On the
  57,076 stem-unseen hostnames, E12 vs the ensemble gives recall +2.17 pts [+0.99, +3.04] at
  0.5% FPR and +1.04 [+0.27, +1.98] at 1% FPR. Vs the control it gives +4.04 and +3.14. The
  wide path memorises seen stems (vs the control, recall at 0.5% FPR +32 pts on stem-seen),
  but the gain on unseen stems stands on its own.
- **Ablation.** The two paths specialised; the deep path is not lazy.

  | Path | ROC-AUC | Recall at 1% FPR |
  | --- | ---: | ---: |
  | Deep path alone | 0.873 | 54.0% |
  | Wide path alone | 0.894 | 52.9% |
  | Control CNN | 0.902 | 59.4% |
  | Both paths | 0.916 | 62.4% |

  Logit correlation between the paths is 0.70. **Risk:** the deep path now relies on the wide
  path's lexical memory. If phishing vocabulary drifts, both could degrade together. The
  temporal lockbox (≥ 2026-12-08) is the test.
- **Platform false alarms barely change.** At 59% recall: shared legitimate FPR 0.95% → 0.63%
  (−0.32 [−0.42, −0.24]); platform-legitimate (added, n=774) 43.0% → 38.8%; long-legitimate
  11.4% → 7.4%. H1's data fix brought platform-legitimate to 18.9%, so the two address
  different failures. **Next: E13 = Wide & Deep on h1-v2 (forward selection).**

**C5b-suffixdrop0.2-random-s42** (confirmation, random batches). The screen's gain mostly
does not reproduce.

| vs | ROC-AUC | pAUC | Recall at 0.5% FPR | Recall at 1% FPR |
| --- | --- | --- | --- | --- |
| P0.5-control-random-s42 | −0.0020 [−0.0031, −0.0006] | +0.0048 [−0.0008, +0.0108] | +0.45 [−0.83, +1.68] | +1.06 [+0.07, +1.72] |
| P0-production-member-s42 | −0.0010 [−0.0022, +0.0002] | +0.0057 [−0.0002, +0.0112] | −0.62 [−2.05, +1.00] | +0.71 [−0.16, +1.39] |

This is the inflation the 23:45 caveat warned about: E5b was judged against the unlucky
bucketed control. **H5b is downgraded to "not confirmed; at most a small effect at 1% FPR".**
Its seeds 43 and 44 move behind the Wide & Deep work. Suffix dropout can still be tried as an
add-on to Wide & Deep in forward selection.

**Wave 2 (from E:, both runs record git d7bf21c, clean):**
- Lane A: `C12-v3wide-random-s42`, then `-s43`.
- Lane B: `E13-v3wide-h1v2-s42` (screen vs E12, both bucketed seed 42), then
  `C12-v3wide-random-s44`.

**Housekeeping.**
- The workspace moved to `E:\M-PHISH-vscode (1)`; C: was full.
- The final sync copied the runs: 30 files, 0 failed. E: holds everything; it also keeps 217
  completed-run checkpoints that were removed from C: as verified duplicates.
- This log moved into the repository (`research/RESEARCH_LOG.md`).
- Commit `d7bf21c` pushed as `mine/cnn-v4-research`; CI "Verify and package" passed.

### 05:05 — H12 confirmed on 3 seeds; E13 (H12 + H1) fixes platform false alarms

All four wave-2 runs exited 0 and record git `d7bf21c` with clean code. NumPy parity is
1.0–1.7e-6. Paired bootstrap (500) on the 62,045 validation hostnames; recall in points.

**H12 Wide & Deep is confirmed (random batches, seeds 42–44).**

| Seed | Chosen epoch | ROC-AUC | pAUC | Recall at 0.5% FPR | Recall at 1% FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 16 | 0.9170 | 0.7793 | 58.8% | 63.8% |
| 43 | 15 | 0.9179 | 0.7771 | 58.1% | 63.2% |
| 44 | 14 | 0.9162 | 0.7773 | 58.1% | 62.4% |
| Mean (SD) | | 0.9170 (0.0009) | 0.7779 (0.0012) | 58.3% (0.4) | 63.2% (0.7) |
| Random-batch controls, mean of 4 (SD) | | 0.9031 (0.0006) | 0.7495 (0.0035) | 53.7% (0.6) | 59.3% (0.6) |

Against each seed-matched control (`diff__P0-production-member-s*__C12-*.json`):

| Seed | ROC-AUC | pAUC | Recall at 0.5% FPR | Recall at 1% FPR |
| --- | --- | --- | --- | --- |
| 42 vs production member | +0.0146 [+0.0129, +0.0161] | +0.0331 [+0.0265, +0.0399] | +5.00 [+3.53, +6.46] | +4.45 [+3.69, +5.36] |
| 42 vs research control | +0.0137 [+0.0120, +0.0151] | +0.0323 [+0.0259, +0.0388] | +6.07 [+4.72, +7.24] | +4.79 [+3.95, +5.60] |
| 43 vs production member | +0.0141 [+0.0124, +0.0157] | +0.0257 [+0.0202, +0.0324] | +3.90 [+2.78, +5.25] | +2.99 [+2.40, +3.88] |
| 44 vs production member | +0.0134 [+0.0117, +0.0149] | +0.0240 [+0.0194, +0.0285] | +4.14 [+3.19, +4.98] | +3.76 [+3.06, +4.61] |

- **Verdict: promoted; Wide & Deep becomes the base for forward selection.** All 3 seeds clear
  the rule on every primary metric. The mean gains are +0.0139 ROC-AUC (about 23 training SDs),
  +4.6 pts at 0.5% FPR (about 8 SDs) and +3.9 pts at 1% FPR (about 6 SDs). The bucketed screen
  (E12: +4.23 and +2.98) was not inflated.
- **Ensembles (`combine__c12-ensemble-mean.json`).**

  | Comparison | ROC-AUC | Recall at 0.5% FPR | Recall at 1% FPR |
  | --- | --- | --- | --- |
  | One Wide & Deep model (s42) vs deployed 3-member ensemble | +0.0072 [+0.0056, +0.0084] | +3.44 [+2.40, +4.46] | +2.75 [+2.03, +3.63] |
  | 3-member Wide & Deep ensemble vs deployed 3-member ensemble | +0.0086 [+0.0070, +0.0098] | +2.69 [+1.99, +4.11] | +2.73 [+1.99, +3.53] |
  | 3-member Wide & Deep ensemble vs deployed ensemble + n-gram stack | −0.0006 [−0.0015, +0.0003] | +1.15 [+0.37, +2.63] | +0.94 [+0.34, +1.74] |

  Seed-ensembling Wide & Deep adds almost nothing: ROC-AUC 0.9184 vs best single 0.9179, and
  recall at 1% FPR 63.8% vs 63.8%. The members agree too closely: pairwise logit correlation is
  0.990, against 0.963–0.968 for the deployed members. A likely reason: for a fixed deep path
  the linear path's loss is convex and starts at zero for every seed, so it ends in nearly the
  same place. The seeds then differ mainly through the deep path. This is not tested.
  **Consequence:** one Wide & Deep artifact (about 6 MB) does the work of a 3-member ensemble.
  That is relevant to the final ensemble phase and to deployment, which stays the user's
  decision.

**E13-v3wide-h1v2-s42 (screen: Wide & Deep on h1-v2, vs E12, both bucketed seed 42).**

- **Shared hostnames: neutral.** ROC-AUC −0.0012 [−0.0019, −0.0006]; pAUC −0.0002
  [−0.0039, +0.0038]; recall at 0.5% FPR −0.20 [−1.53, +0.76]; at 1% FPR +0.10 [−0.63, +0.75].
  The AUC cost is about 2 training SDs. On the v3 CNN the same data cost −0.0059 (E1), so Wide &
  Deep absorbs most of H1's ranking cost. E13's own validation ROC-AUC (0.9274) includes the
  added legitimate hostnames and is not comparable.
- **Fixed recall 59% on the shared phishing (`fixed_recall__E12-v3wide-s42__E13-v3wide-h1v2-s42.json`).**

  | False positive rate | Bucketed control | E1 (v3 + h1-v2) | E12 (Wide & Deep) | E13 (both) | E13 − E12 [95% CI] |
  | --- | ---: | ---: | ---: | ---: | --- |
  | Shared legitimate (35,308) | 0.95% | 0.90% | 0.63% | 0.62% | −0.01 [−0.08, +0.07] |
  | Added legitimate, hosting platform (774) | 43.0% | 18.9% | 38.8% | **16.4%** | −22.35 [−25.19, −19.44] |
  | Shared legitimate, hosting platform (137) | 43.8% | 16.1% | 35.8% | 11.7% | −24.09 [−31.39, −16.79] |
  | Added legitimate, longer than 30 (2,484) | 11.4% | 4.9% | 7.4% | 2.6% | −4.79 [−5.72, −3.90] |
  | Added legitimate, 4+ labels (11,979) | — | — | 2.4% | 1.2% | −1.19 [−1.38, −0.97] |

  At 50% recall: platform-legitimate (added) 19.9% → 6.5%.
- **The cost is where expected.** Recall is fixed overall, so it moves between groups.
  - Phishing on hosting platforms (8,799, a third of the shared phishing): 98.7% → 95.4%
    (−3.26 [−3.63, −2.81]). E1 paid the same (98.5% → 94.4%).
  - Long phishing (6,575): 94.1% → 92.2%.
  - 4+ label phishing (4,461): 91.0% → 87.8%.

  Before, being on a hosting platform was almost enough to be flagged. Now the subdomain itself
  has to look like phishing.
- **Verdict: promoted to 3-seed confirmation.** H1's pre-registered target is met: platform
  false alarms fall by more than half with recall held. E13 also beats E1 on that target, and
  keeps E12's operating-point gains on the shared hostnames.

**Wave 3 (from E:, git `d7bf21c`, clean code; started 05:05):**
- Lane A: `C13-v3wide-h1v2-random-s42`, then `-s43`.
- Lane B: `C13-v3wide-h1v2-random-s44`, then the next forward-selection screen,
  `E14-v3wide-h1v2-suffixdrop0.2-s42` (E13 + suffix dropout 0.2; bucketed, vs E13). Its
  rationale: the audit found that the TLD alone swings decisions (.xyz +0.60). Suffix dropout
  hides the suffix characters from both paths for 20% of hostnames. On v3 it was not confirmed
  (C5b).
- C13 seed *N* is judged against C12 seed *N*: the same recipe and seed, only the data differs.
  C12 has been scored on the hostnames h1-v2 adds (`score --only-new`), so the fixed-recall
  read-out is paired per seed.

### 08:45 — C13 breaches H1's recall guardrail on 2 of 3 seeds; E14 suffix dropout recovers it in the screen

All runs exited 0, git `d7bf21c`, clean code, parity ≤ 1.5e-6. Seed 43 of C13 is still running.

**C13 seed *N* vs C12 seed *N*** (random batches; only the dataset differs). Primary metrics on
the 62,045 original validation hostnames (`diff__C12-*__C13-*.json`):

| Seed | ROC-AUC | pAUC | Recall at 0.5% FPR | Recall at 1% FPR |
| --- | --- | --- | --- | --- |
| 42 | −0.0023 [−0.0031, −0.0016] | −0.0039 [−0.0074, −0.0000] | −1.13 [−2.09, +0.08] | −1.24 [−1.81, −0.55] |
| 44 | −0.0028 [−0.0035, −0.0020] | −0.0064 [−0.0106, −0.0022] | −1.62 [−2.35, −0.42] | −0.43 [−1.30, +0.17] |

Fixed recall 59% on the shared phishing (`fixed_recall__C12-*__C13-*.json`):

| Seed | Shared legitimate FPR | Platform legitimate (added, 774) | Long legitimate (added, 2,484) | Platform phishing recall |
| --- | --- | --- | --- | --- |
| 42 | 0.51% → 0.61% (+0.09 [+0.02, +0.17]) | 35.0% → 14.2% (−20.8) | 6.9% → 2.3% | 98.4% → 95.1% |
| 44 | 0.58% → 0.69% (+0.11 [+0.03, +0.19]) | 38.6% → 16.2% (−22.5) | 7.0% → 2.8% | 98.6% → 95.6% |

- **The platform fix replicates exactly.** False alarms on legitimate hosting-platform sites
  fall by about 21 pts on both seeds.
- **H1's pre-registered guardrail is breached on both seeds.** The rule: recall at the
  operating point may fall by at most 0.5 pts on the original validation. Seed 42 is at −1.13
  and −1.24; seed 44 is at −1.62 at 0.5% FPR. The bucketed screen (E13 vs E12) had shown no
  cost, so random batches reveal one the screen hid.
- **Caveat, not an excuse.** The original validation has only 137 legitimate platform sites
  among 35,308. Its FPR therefore barely counts the population H1 fixes. At 59% recall, the
  seed-42 trade breaks even if just 0.5% of legitimate traffic is on hosting platforms:
  0.10 pts more shared FPR against 20.8 pts less platform FPR. Real browsing likely exceeds
  that, but no traffic data here measures it. The guardrail stands as registered: H1 on Wide &
  Deep is **not promoted alone**. Accepting the trade would be a product decision for the user.
- Verdict after seed 43.

**E14-v3wide-h1v2-suffixdrop0.2-s42 vs E13** (screen, both bucketed seed 42, both trained on
h1-v2; scratch analysis `e14_vs_e13.py` with the added hostnames read as in `fixed-recall`;
`diff__E13-*__E14-*__original-hosts.json`, `fixed_recall__E13-*__E14-*.json`).

| Metric (original 62,045 hostnames) | E14 − E13 [95% CI] |
| --- | --- |
| ROC-AUC | −0.0014 [−0.0019, −0.0007] |
| pAUC | +0.0049 [+0.0020, +0.0077] |
| Recall at 0.5% FPR | +1.55 [+0.49, +2.51] |
| Recall at 1% FPR | +0.61 [+0.02, +1.21] |

| At 59% recall | E13 | E14 | Difference [95% CI] |
| --- | ---: | ---: | --- |
| Shared legitimate FPR | 0.62% | 0.52% | −0.10 [−0.16, −0.03] |
| Platform legitimate (added) | 16.4% | 13.2% | −3.23 [−4.78, −1.16] |
| 4+ labels legitimate (added) | 1.19% | 0.42% | −0.78 [−0.94, −0.60] |
| Platform phishing recall | 95.4% | 94.9% | −0.50 [−0.85, −0.23] |

- On the rule, recall at 0.5% FPR passes (+1.55 > 2 SD, CI excludes 0); at 1% it does not
  (+0.61). ROC-AUC dips by about 2 SD, like C5b's (−0.0020). This is the same pattern as E5b,
  whose screen did not survive confirmation. So it is not promoted on the screen alone.
- **Why it is confirmed now anyway.** It works against exactly what breaches H1's guardrail.
  The shared-legitimate FPR that h1-v2 raised by 0.1 pts falls by 0.1 pts. Hiding the suffix
  for 20% of hostnames is meant to stop the model leaning on the TLD. Whether that is the
  mechanism behind h1-v2's cost is a hypothesis, not tested.
- The scratch analysis is saved next to its output as
  `runs/research/comparisons/e14_vs_e13.py`. It becomes a `compare` option once no run is
  in flight, since a code change now would mark the queued run as dirty.

**09:25: C13 seed 43, and the 3-seed verdict on H1 over Wide & Deep.** Seed 43 vs C12 seed 43:
ROC-AUC −0.0025 [−0.0033, −0.0017]; recall at 0.5% FPR +0.93 [−0.83, +1.74]; at 1% FPR +0.08
[−0.77, +0.77]. At 59% recall: shared legitimate FPR 0.54% → 0.50%; platform legitimate
36.6% → 12.9%; platform phishing recall 98.5% → 94.8%.

| C13 − C12, original validation | Seed 42 | Seed 43 | Seed 44 | Mean (SE) |
| --- | ---: | ---: | ---: | ---: |
| ROC-AUC | −0.0023 | −0.0025 | −0.0028 | −0.0025 (0.0001) |
| Recall at 0.5% FPR | −1.13 | +0.93 | −1.62 | −0.61 (0.78) |
| Recall at 1% FPR | −1.24 | +0.08 | −0.43 | −0.53 (0.38) |
| Shared legitimate FPR at 59% recall | +0.09 | −0.04 | +0.11 | +0.05 (0.05) |
| Platform legitimate FPR at 59% recall | −20.8 | −23.6 | −22.5 | −22.3 (0.8) |
| Platform phishing recall at 59% recall | −3.27 | −3.74 | −2.97 | −3.33 (0.22) |

- **Verdict: H1 over Wide & Deep is a marginal fail of its guardrail, not promoted alone.** The
  3-seed mean is past the −0.5 pts limit at both operating points (−0.61, −0.53), but within
  its own uncertainty. The platform fix is large and stable (−22 pts, SE 0.8). The ROC-AUC
  cost is small but certain. The decision moves to C14 (with suffix dropout).

**Wave 4 (started 08:45; git `d7bf21c`, clean code):** confirm E14 with random batches.
- Lane B: `C14-v3wide-h1v2-suffixdrop0.2-random-s42`, then `-s44`.
- Lane A: after C13 seed 43, `C14-...-s43`.
- Each C14 seed *N* is judged against C12 seed *N*, to test whether the full combination
  passes H1's guardrail against the confirmed base. It is also judged against C13 seed *N*, to
  isolate suffix dropout.

### 11:25 — C14 seed 43: suffix dropout hurts; H1 at half weight queued

`C14-v3wide-h1v2-suffixdrop0.2-random-s43` (chosen epoch 13; parity 2.2e-6).

| C14 seed 43 vs | ROC-AUC | pAUC | Recall at 0.5% FPR | Recall at 1% FPR | Shared legitimate FPR at 59% recall |
| --- | --- | --- | --- | --- | --- |
| C12 seed 43 (guardrail) | −0.0033 [−0.0042, −0.0025] | −0.0036 [−0.0078, +0.0002] | −0.73 [−2.06, +0.27] | −1.38 [−2.16, −0.75] | 0.54% → 0.63% |
| C13 seed 43 (suffix dropout alone) | −0.0008 [−0.0014, −0.0002] | −0.0045 [−0.0077, −0.0014] | −1.66 [−2.26, −0.45] | −1.46 [−2.10, −0.85] | 0.50% → 0.63% |

- Against C13, suffix dropout moves every primary metric the wrong way, beyond 2 SD at both
  operating points. It also undoes part of the platform fix: 12.9% → 15.5%. The E14 screen's
  +1.55 does not reproduce, the same as E5b → C5b on v3. Seeds 42 and 44 are still running,
  so the verdict waits. If they agree, this is the second time a suffix-dropout screen has
  failed to replicate. Bucketed screens are not reliable for this kind of regulariser.

**12:15: C14 seed 42** (chosen epoch 21; parity 1.6e-6).
- Against C12 seed 42, it breaches the guardrail: ROC-AUC −0.0033 [−0.0042, −0.0025]; recall
  at 0.5% FPR −0.77 [−2.15, +0.37]; at 1% FPR −1.62 [−2.41, −0.92]. Platform legitimate FPR is
  35.0% → 12.1%.
- Against C13 seed 42 (suffix dropout alone) it is neutral: ROC-AUC −0.0010 [−0.0016, −0.0004];
  recall at 0.5% FPR +0.36 [−0.71, +1.05]; at 1% FPR −0.37 [−1.08, +0.23]. Platform FPR is
  14.2% → 12.1%.
- With seed 43 negative and seed 42 neutral, suffix dropout cannot reach a 3-seed gain.
  Seed 44 is finishing for completeness.

**E15-v3wide-h1v2-w0.5-random-s42 (lane A, 11:25; git `d7bf21c`, clean code).**
- **Limitation:** H1 brings a cost. Phishing recall falls in exactly the groups the added
  legitimate rows resemble:
  - 4+ labels: −2.3 to −4.4 pts.
  - Long: −2.0 to −2.5 pts.
  - Platform: −3.0 to −3.7 pts.

  Most of the 49,360 added training rows are 4+-label or long legitimate hostnames under ICANN
  suffixes (46,573). Only 2,787 are on hosting platforms. The platform fix needs the
  platform rows; the volume of the others may be what moves the boundary for deep and long
  phishing.
- **Why weighting should help:** halving the loss weight of the added rows halves their pull on
  the decision boundary. Their evidence still points the same way. Weights are normalised to
  mean 1: original rows 1.19, added 0.60. The training step size is unchanged, and the weights
  enter the loss only, so the random-number stream is identical to C13 seed 42.
- **Experiment:** C13 seed 42 with `--sample-weights data/feeds/research/h1-v2/added-train-weights-0.5.json`.
  It is judged against C12 seed 42 for the guardrail (C13 there: −1.13 and −1.24) and C13
  seed 42 for the platform fix (14.2%).
- **Could go wrong:** the platform fix shrinks along with the cost. Weighting is also a knob
  tuned on validation. If it is adopted, the weight must be fixed before the lockbox and not
  re-tuned on it.
- **Metric:** recall at 0.5% and 1% FPR vs C12 seed 42 (limit −0.5 pts), and platform-legitimate
  FPR at 59% recall vs C12 seed 42 (H1's target: halve it, so at most about 17.5%).

### 13:45 — wave 4 verdicts: suffix dropout rejected on Wide & Deep; H1 weighting does not help

All runs exited 0, git `d7bf21c`, clean code, parity ≤ 2.2e-6. No run is in flight.

**H5b suffix dropout on Wide & Deep + h1-v2: rejected.** C14 seed 44 (chosen epoch 14):
- vs C12 seed 44: ROC-AUC −0.0027; recall at 0.5% FPR −1.23 [−1.99, −0.06]; at 1% −0.25.
- vs C13 seed 44: ROC-AUC +0.0001; recall at 0.5% FPR +0.39 [−0.32, +1.20]; at 1% +0.17.
  Platform FPR unchanged (16.2%).

| C14 − C13 (suffix dropout alone) | Seed 42 | Seed 43 | Seed 44 | Mean |
| --- | ---: | ---: | ---: | ---: |
| ROC-AUC | −0.0010 | −0.0008 | +0.0001 | −0.0006 |
| Recall at 0.5% FPR | +0.36 | −1.66 | +0.39 | −0.30 |
| Recall at 1% FPR | −0.37 | −1.46 | +0.17 | −0.55 |
| Platform legitimate FPR at 59% recall | −2.1 | +2.6 | 0.0 | +0.2 |

There is no gain on any seed beyond noise, and one seed is clearly worse. Against the guardrail
base C12, C14 averages −0.91 and −1.08: worse than C13. The E14 screen's +1.55 was the second
suffix-dropout screen to fail to replicate. **Lesson recorded:** bucketed one-seed screens
over-state regularisers. For future regulariser ideas, screen with random batches against
an existing seed-matched random run, as E15 does.

**E15 (H1 at half weight, seed 42, chosen epoch 16): not useful.**

| E15 vs | ROC-AUC | Recall at 0.5% FPR | Recall at 1% FPR | Platform legitimate FPR at 59% recall | Platform phishing recall |
| --- | --- | --- | --- | --- | --- |
| C12 seed 42 (no h1-v2) | −0.0022 [−0.0028, −0.0015] | −0.41 [−1.35, +0.70] | −1.23 [−1.88, −0.73] | 35.0% → 19.4% | 98.4% → 96.4% |
| C13 seed 42 (full weight) | +0.0002 [−0.0003, +0.0007] | +0.71 [−0.02, +1.36] | +0.01 [−0.58, +0.35] | 14.2% → 19.4% | 95.1% → 96.4% |

- Half weight gives back a quarter of the platform fix: 19.4% misses H1's "halve it" target
  of 17.5%.
- The recall cost at 1% FPR stays the same (−1.23 vs −1.24).
- 4+-label phishing recall recovers (−0.45 vs −2.31 at full weight), as the hypothesis
  predicted. That does not reach the primary metric.
- **Not pursued.** The cost at the operating point does not scale with the added rows' weight,
  so it is not simply their volume. Weighting only moves along the same trade-off.

**State of the candidates (validation only; the lockbox is still sealed).**

| Recipe | Status | vs deployed members, recall at 1% FPR | Platform legitimate FPR at 59% recall |
| --- | --- | ---: | ---: |
| C12: Wide & Deep, original data | **Confirmed** (3 seeds) | +3.9 pts | ≈ 37% |
| C13: Wide & Deep + h1-v2 | Platform fix confirmed (−22 pts); marginally fails H1's recall guardrail (−0.61 / −0.53) | ≈ +3.3 pts | ≈ 14% |

Whether the platform fix is worth about 0.6 pts of recall on the original validation, a set
with 137 legitimate platform sites among 35,308, is a product decision. **It is put to the
user.** The guardrail is not quietly relaxed.

**Decision (user, 13:50): recipe C13 (Wide & Deep + h1-v2) goes forward to the final stage.**
- The user accepted the trade over H1's pre-registered limit of −0.5 pts: the 3-seed mean is
  −0.61 at 0.5% FPR and −0.53 at 1% FPR.
- Reason: fewer false alarms on legitimate hosting-platform sites people actually visit.
- This was decided before the lockbox is opened. The lockbox is not used to choose between C12
  and C13.
- No more training today. Next: calibration (H10) and the final build on C13. Then the pAUC
  objective (H2b, with `--patience 0 --select last` and a matching control), if wanted.

## 2026-11-26

### Plan — H10 calibration on C13 (post-hoc, no training), written before any result

- **Scorers:** each C13 seed (42, 43, 44) and their 3-seed mean of logits. Scores come from
  each run's saved `scores.npz`. Nothing is retrained.
- **Calibrators:** none (σ(z)), temperature (σ(z/T)), Platt (σ(az+b), the format the app
  already reads), and isotonic. Each is fitted on the calibration split (76,515 hostnames)
  and judged on validation (75,961).
- **Metrics:** validation log loss (primary), Brier score, ECE with 15 equal-width bins and
  with 15 equal-count bins. Also per structural group: predicted vs observed phishing rate,
  and ECE.
- **Decision rule:** keep Platt unless another calibrator lowers validation log loss on all
  three seeds, with the paired 95% interval excluding zero, and also lowers ECE. Isotonic
  would also need a new artifact field, so its gain must justify a format change.
- **Threshold under shift:** the production threshold rule is unchanged. Report:
  - the 95% bootstrap interval of the threshold, re-selected on 1,000 resamples;
  - the out-of-bag FPR and recall of those re-selected thresholds;
  - the FPR at the chosen threshold on the calibration split. That split played no part in
    choosing the threshold, so this is an independent check.
  These are informational: they say how precisely an FPR can be promised. They are not a
  gate.
- **Ensemble:** the same read-out says whether the 3-seed mean is worth three times the size
  (about 18 MB) for the final build. For C12, seed-ensembling added almost nothing.

### H10 results — Platt kept; one website drives much of the operating-point noise

Code: `research/hostname_cnn/calibration.py` (4 new tests, 18 pass). Report:
`comparisons/H10_calibration__c13.json`. Run time 1.5 min, no training.

**Calibrators (validation log loss; paired 95% interval vs Platt).**

| Scorer | None | Temperature | Platt | Isotonic | Platt ECE → isotonic ECE |
| --- | ---: | ---: | ---: | ---: | --- |
| Seed 42 | 0.3078 | 0.3061 | **0.3053** | 0.3066 (+0.0014 [+0.0008, +0.0019]) | 0.010 → 0.008 |
| Seed 43 | 0.3031 | 0.3013 | 0.3006 | **0.3001** (−0.0006 [−0.0012, +0.0000]) | 0.013 → 0.007 |
| Seed 44 | 0.3086 | 0.3069 | **0.3053** | 0.3058 (+0.0005 [−0.0001, +0.0011]) | 0.009 → 0.008 |
| Mean of 3 | 0.3034 | 0.3012 | **0.2999** | 0.3002 (+0.0003 [−0.0003, +0.0008]) | 0.011 → 0.008 |

- **Verdict: Platt kept, by the pre-registered rule.** Isotonic does not lower log loss on all
  three seeds, and it is worse on seed 42. Its lower ECE does not justify a format change.
- Temperature is worse than Platt on every scorer: the fitted intercept matters. The Platt
  slope is about 1.2, so the raw model is slightly under-confident.
- **Caveat for the app:** these probabilities are calibrated to the dataset's mix, which is
  35% phishing. Real browsing has far less phishing, so a score of 0.85 is not an 85% chance
  that a site is phishing. The threshold is what the app relies on, and it is not affected.

**Threshold (Platt, mean of 3; the production rule).**
- The threshold is 0.847. Validation FPR is 0.91% and recall 59.3%.
- Re-selected on 1,000 resamples, the threshold stays in [0.834, 0.859]. The out-of-bag FPR of
  the re-selected thresholds averages 0.92% [0.75, 1.12]; it is above 1% in 17% of resamples.
- **Hostname resampling understates the uncertainty.** At the same threshold, the calibration
  split gives an FPR of **0.59%** against 0.91% on validation. A hostname-level 95% interval
  of [0.83, 0.99] cannot explain that gap.
- **Cause: one website.** `yupoo.com`, a photo-hosting site with a subdomain per user, has
  262 legitimate validation hostnames (0.5% of validation negatives). Splits go by registered
  domain, so all of them are in validation; the calibration split has one yupoo hostname.
  - Yupoo hostnames are **113 of 448 false alarms** for the mean of 3, and 191 of 448 for
    seed 42.
  - Without yupoo, validation FPR is 0.68%. The calibration split has no comparable cluster:
    its 10 largest domains give 13 of 286 false alarms.
  - Resampling registered domains instead of hostnames gives an FPR interval of
    **[0.62, 1.40]**.
- **What can be promised:** on held-out sites like these, the threshold gives an FPR of about
  0.6–0.9%. A single site with many user subdomains can push it past 1%. The threshold rule
  stays as pre-registered. It is conservative here, because it was tuned on the yupoo-heavy
  validation.

**Yupoo and the earlier decisions.**
- Seed differences at fixed FPR are partly a yupoo effect. Seed 42 puts 204 of 262 yupoo
  hostnames above its 1%-FPR cut; seed 43 puts 77. Without yupoo, seed 42's recall at 1% FPR
  is 61.6% instead of 57.6%.
- **The C13 decision is unaffected.** On the original validation hostnames (25 of them yupoo),
  the 3-seed C13 − C12 means change little without yupoo: from −0.61 to −0.58 at 0.5% FPR,
  and from −0.53 to −0.47 at 1% FPR.
- **Lesson:** report fixed-FPR results with a by-site check. A single site can move them by
  several points.

**Ensemble vs single model (`diff__X-c13-ensemble-mean__...json`).** Each seed vs the 3-seed
mean of logits, recall at 1% FPR:

| Seed vs ensemble | All validation | Without yupoo |
| --- | ---: | ---: |
| Seed 42 | −2.45 [−3.19, −1.86] | −0.43 [−0.83, −0.01] |
| Seed 43 | +0.84 [+0.44, +1.35] | −0.08 [−0.48, +0.41] |
| Seed 44 | −1.29 [−1.63, −0.55] | −1.57 [−1.94, −1.04] |

- The ensemble has the best ROC-AUC and log loss of all four scorers. Without yupoo, it
  matches or beats every seed.
- Seed 43's lead over the ensemble is a yupoo effect. Choosing it would select on validation
  luck.
- Unlike C12, ensembling C13 helps. Against a typical seed, the gain is about 0.7 pts of
  recall at 1% FPR without yupoo, and it is steadier across sites.
- **Cost:** three times the size (about 18 MB vs 6 MB) and the scoring time (about 6.6 ms vs
  2.2 ms per hostname). The model is loaded by the backend only.
- **Put to the user:** single model or 3-seed ensemble for the final build.

**Decision (user, 2026-11-26): the final build is the 3-seed ensemble** (C13 seeds 42, 43
and 44, mean of logits), with Platt calibration and the production threshold rule. It was
chosen before the lockbox is opened.

### Final build: `F-c13-ensemble3` (validation only; the lockbox is still sealed)

Built by `final_build.py` at git `c49568a` (clean code) in 2.3 min. Nothing was retrained.
The members are copied unchanged from the C13 runs (chosen epochs 14, 17 and 15).

| Item | Value |
| --- | --- |
| Members | C13 seeds 42, 43, 44; mean of logits |
| Calibration | Platt on the calibration split: slope and intercept in `experiment.json` |
| Threshold | 0.8466 (production rule on validation) |
| Validation at threshold | FPR 0.91%, recall 59.3% |
| Calibration split at threshold | FPR 0.59%, recall 62.4% |
| FPR 95% interval, resampling sites | [0.62, 1.40]; 0.68% without yupoo.com |
| Hosting-platform legitimate FPR at threshold | 13.8% (ICANN suffixes: 0.67%) |
| NumPy parity | 1.8e-6 on all 76,515 calibration and 75,961 validation hostnames |
| Scoring time | 2.9 ms per hostname (one process) |
| Artifact | 18.2 MB, format `m-phish-charcnn-v4-research` (the app refuses it by design) |

**Against the deployed `cnn-v3-fresh` ensemble** (`diff__X-prod-ensemble-mean__F-c13-ensemble3.json`,
62,045 shared validation hostnames):

| Metric | Difference |
| --- | --- |
| ROC-AUC | +0.0064 [+0.0049, +0.0078] |
| pAUC (FPR ≤ 1%) | +0.0154 [+0.0100, +0.0210] |
| Recall at 0.1% FPR | +3.19 pts [+0.77, +6.19] |
| Recall at 0.5% FPR | +2.89 pts [+1.77, +4.19] |
| Recall at 1% FPR | +2.32 pts [+1.22, +3.24] |

**Still to do:**
1. The sealed final test (Phase 11), on snapshots taken on or after 2026-12-08: score
   `F-c13-ensemble3` once, with no changes after.
2. A production format and loader in the backend, if the user wants to deploy it. The app is
   out of scope for this research.
3. Optional: the pAUC objective (H2b), with a matching control.

## 2026-11-27

### Backend loader for `F-c13-ensemble3` (user: build the loader now; deploy after the sealed test)

The user chose to build the production loader before the sealed test. This accepts the H1
trade-off (recall about 0.6 points below the original validation set, just past the 0.5
limit) in exchange for the drop in false alarms on hosting platforms. The app's default model is
unchanged: `.env` still points at `cnn-v3-fresh`.

- **Format:** `m-phish-charcnn-v3-wide`, feature version `hostname-chars-roles-masked-ngram-v1`.
  It is the deployed v3 layout plus `wide_buckets`, `wide_max_n` and one `wide` tensor per
  member. The loader limits `wide_max_n` to 6, where the hash is still exact in int64, and
  `wide_buckets` to 2^24.
- **One hash definition:** `ngram_buckets` and its constants moved to
  `backend/app/services/ml/url_cnn.py`; `research/hostname_cnn/models.py` imports them. The
  PyTorch `wide_term` stays in research.
- **Export:** `export_production.py` copies the tensors byte for byte and keeps the build's
  calibration and threshold. It refuses builds that are not v3wide, builds from uncommitted
  code, and build records that report the test split or lockbox as used.
- **Check:** the app's own `UrlCnnModel` rescored all 76,515 calibration and 75,961 validation
  hostnames. The maximum logit difference from the build's NumPy logits was 0.0, with 0 changed
  decisions. It takes 3.1 ms per hostname, including calibration.
- **Artifact:** `runs/cnn-v3wide-c13-ensemble3/url_cnn.json`, 18.2 MB, SHA-256
  `6301ab4bf77bf881c117e59ba61981439890e0284bc355a8443c5e01aed10ca8`. It keeps
  `release_gate: "failed"`, like `cnn-v3-fresh`.
- **Tests:** these cover the new loader against naive reference loops; a zero wide table
  reproducing plain v3 exactly; validation of the new fields; agreement of the export with
  PyTorch and the research runtime; and refusal of unconvertible builds. 119 backend and
  research tests pass.

**Still to do:** the sealed final test on or after 2026-12-08. If it passes, point
`ML_CNN_ARTIFACT_PATH` at the new file.

### Plan — early final test (Phase 11-early), written before any lockbox data is read or scored

The user asked not to wait for 2026-12-08. Phase 1 named this fallback (proposal §6, item 6):
test with what exists now and state a weaker claim. It is strengthened with the one temporal
part that can be built today.

**Decisions taken before opening:**
- **H2b dropped.** It is optional, would take several CPU hours, and model selection must end
  before the lockbox opens. The candidate is fixed: `cnn-v3wide-c13-ensemble3`, SHA-256
  `6301ab4b…10ca8`, threshold 0.8466. The control is the deployed `cnn-v3-fresh`.
- **Both models are scored by the app's own loader** (`UrlCnnModel`), so the results are what
  the app would compute.

**Test material:**
1. **Legitimate bank** (part 1, built 2026-11-24, sealed): 200,000 CrUX 2026-10 hostnames.
2. **Early temporal phishing holdout** (part 2, early): hostnames on today's Phishing.Database
   ACTIVE list that were absent on 2026-11-24. Any hostname whose registered domain or name stem
   is in the h1-v2 dataset (any split), or whose registered domain is in the bank, is excluded.
   This is 3 days of new phishing instead of the planned 2+ weeks.
3. **Reported test split** of h1-v2 (75,889 hostnames), scored once, for both models.
4. **Left out:** part 3, new sites in CrUX 2026-11, which is not published until about
   2026-12-08.

**Pass criteria for deploying the candidate (all must hold):**
- **A. Detection:** on bank + early phishing holdout, the paired bootstrap 95% lower bound of
  recall at 1% FPR (candidate − deployed) is above −0.5 points. This is non-inferiority with
  the H1 margin.
- **B. False alarms:** the candidate's FPR on the bank at its own threshold has a Wilson 95%
  upper bound of 1.0% or less.
- **C. No regression on the test split:** the paired bootstrap 95% lower bound of pAUC
  (FPR ≤ 1%) is above −0.005.

If the holdout has fewer than 300 phishing hostnames, criterion A is reported as
inconclusive. The deployed model then stays, pending the full parts 2–3 after 2026-12-08.

**What the claim will be:** a pass supports deploying on a temporal holdout only 3 days old,
plus a static legitimate bank. It is not the planned final claim. Parts 2–3 built after
2026-12-08 stay unseen and remain a clean confirmation: they are new data that no decision
here used.

**Amendment, before anything was built or scored: the phishing source changes.**
Today's Phishing.Database ACTIVE list is byte-identical to the 2026-11-24 snapshot (SHA-256
`70c6c2e2…`), and the project's last feed commit was 2026-10-02. That source produces no new
phishing, now or on 2026-12-08. Part 2 (early) therefore uses two live public feeds,
downloaded 2026-11-27 into `data/feeds/2026-11-27/raw/`:
- **OpenPhish community feed** (`openphish-feed.txt`, 300 URLs, SHA-256 `78d939f0…1e38`).
- **Phishing Army blocklist** (`phishing-army-blocklist.txt`, generated 2026-11-26T20:01Z,
  146,590 domains, SHA-256 `d57f8f5f…a5a4`). It aggregates PhishTank, OpenPhish, CERT.PL,
  Phishunt, urlscan.io, PhishStats, StalkPhish, URLAbuse and AntiPhish.org, and it states that
  it does not list shared-hosting platforms wholesale. Its terms are free for personal and
  individual use; the files stay local and out of git.

The exclusions are unchanged, plus: hostnames on the 2026-11-24 Phishing.Database list, and the
list's own harmless test domains (`amiprotected.it`). This is now a *cross-source* temporal
holdout. It is harder than the planned same-source one, because neither model saw these feeds,
and it affects both models equally. Recall is also reported per feed. The pass criteria do not
change.

**Holdout built (01:43):** 137,887 phishing hostnames (239 from OpenPhish, 137,884 from
Phishing Army). Of the 144,825 listed hostnames, 4,796 were excluded because their registered
domain is in h1-v2, 1,207 because their stem is, 897 because they are on the 2026-11-24 list,
37 because their domain is in the bank, and 1 test domain. SHA-256 `13bbc54d…8d29`, recorded in
the lockbox manifest. A 25-hostname random sample looked like phishing (brand lookalikes such as
`allegrolokalnie.*.cyou` and `aldiuk.*.shop`, crypto scams, throwaway pages on hosting
platforms).

**First scoring attempt crashed before any metric existed (01:43–01:51).** Both models scored
every hostname, then `operating()` raised `TypeError` (`dict | dict_items`) before any metric
was computed. Nothing was written or printed, so no result was seen and nothing can have been
tuned to it. Fixes: the logits are now saved before metrics are computed, a rerun reuses them,
and the metric and verdict code (`summarize`) is tested on synthetic data. The rerun uses the
same pre-registered criteria, models and holdout.

### Phase 11-early results (02:16; `runs/research/P11-early/results.json`, git `3362746`, clean)

The sealed set is 200,000 bank hostnames plus 137,887 early phishing hostnames. The test split
has 75,889 hostnames, including the deployed model's original 62,489. Both models were scored by
the app's loader, with 1,000 paired bootstrap draws. The wall time was 20.9 minutes.

**Verdict: do not deploy.** A passes and C passes; B fails narrowly.

| Criterion | Result | Rule |
| --- | --- | --- |
| A. Recall at 1% FPR, sealed set (candidate − deployed) | +3.47 pts [+3.04, +3.84] → **pass** | lower bound > −0.5 |
| B. Candidate FPR on the bank at its threshold | 1.05%, Wilson [1.00, 1.09] → **fail** | upper bound ≤ 1.0% |
| C. pAUC on the test split (candidate − deployed) | +0.040 [+0.034, +0.045] → **pass** | lower bound > −0.005 |

**Sealed set (bank + early phishing):**

| Metric | Deployed `cnn-v3-fresh` | Candidate | Difference [95% CI] |
| --- | --- | --- | --- |
| ROC-AUC | 0.8533 | 0.8521 | −0.0012 [−0.0022, −0.0003] |
| pAUC (FPR ≤ 1%) | 0.5976 | 0.6142 | +0.0166 [+0.0148, +0.0183] |
| Recall at 0.1% FPR | 11.95% | 16.13% | +4.18 pts [+3.56, +4.88] |
| Recall at 1% FPR | 26.18% | 29.65% | +3.47 pts [+3.04, +3.84] |
| Bank FPR at own threshold | **1.59%** [1.54, 1.65] | **1.05%** [1.00, 1.09] | |
| Bank FPR, hosting platforms (2,013) | 46.2% | 15.2% | |
| Bank FPR, ICANN suffixes (197,987) | 1.14% | 0.90% | |
| Recall at own threshold, all | 31.0% | 30.1% | |
| Recall at own threshold, OpenPhish (239) | 87.0% | 79.9% | |

**Test split (h1-v2, 75,889):**

| Metric | Deployed | Candidate | Difference [95% CI] |
| --- | --- | --- | --- |
| ROC-AUC | 0.9127 | 0.9284 | +0.0157 [+0.0143, +0.0170] |
| pAUC (FPR ≤ 1%) | 0.7319 | 0.7714 | +0.0395 [+0.0344, +0.0449] |
| Recall at 1% FPR | 56.59% | 62.95% | +6.36 pts [+5.63, +7.10] |
| FPR at own threshold (original 62,489 subset) | 2.17% (0.92%) | 0.73% (0.63%) | |
| Recall at own threshold | 62.8% | 60.6% | |

**Reading:**
- **Ranking:** the candidate ranks phishing above legitimate hostnames better than the deployed
  model wherever it matters (low FPR), on unseen data from feeds neither model was trained on.
  Whole-curve ROC-AUC on the sealed set is 0.001 lower, outside the operating region.
- **Why B fails:** the candidate's validation-chosen threshold gives 1.05% false alarms on the
  CrUX bank. The upper bound misses the 1.0% limit by 0.09 points. The **deployed** model would
  fail B by more: 1.59%. B is an absolute rule, so the outcome is still "do not deploy". The rule
  is not reinterpreted after the fact.
- **Hosting platforms:** the benefit of H1 holds on unseen data. False alarms on legitimate
  hosting-platform sites fall from 46% to 15%.
- **Recall on Phishing Army is low for both** (about 30% at threshold). That feed is mostly
  attacker-registered throwaway domains with no brand in the name, which a hostname-only model
  sees least clearly. On OpenPhish both catch about 80–87%.
- **Both models are miscalibrated on new data:** their thresholds, set on validation, give more
  false alarms on the bank than on validation (0.91% → 1.05% for the candidate). The site
  clustering found in H10 predicted this. The validation interval of [0.62, 1.40] contains 1.05.

**State:** `.env` stays on `cnn-v3-fresh`. Nothing in the app changed.

**What would settle it (not done; each needs the user):**
1. **Product decision:** deploy anyway. The candidate beats the deployed model on every
   criterion, including false alarms (1.05% vs 1.59%). Only the absolute 1.0% bound fails, and
   the deployed model fails it too. Switching is two `.env` lines (`docs/URL_CNN_V3.md`).
2. **Stricter threshold, confirmed on clean data:** pre-register a threshold rule on
   validation only (for example, site-clustered upper bound ≤ 1%, per H10). Then test criterion B
   on CrUX 2026-11 sites new since 2026-10 (part 3, about 2026-12-08). That data is still unseen.
   The bank and the early holdout are now spent and cannot choose a threshold.

## 2026-12-06

### Whole-system evaluation (user: "measure the whole M-PHISH system")

The question: does the rest of M-PHISH add accuracy on top of the hostname CNN? The CNN was the
candidate `cnn-v3wide-c13-ensemble3` throughout; the multimodal model stayed unconfigured, as in
the project's `.env`. Scripts: `research/whole_system/`.

**Offline (`offline_eval.py`, `build_report(remote=False)`).** 3,000 random hostnames each from
the P11-early test split and sealed set. Accuracy 85.70% (test) and 72.53% (sealed), and the
report's verdict equals the CNN's on all 6,000. Without pages nothing else can raise a warning:
- the multimodal model is unconfigured;
- `services/domain/analyzer.py` is a stub ("collector_not_run");
- the URL rules sum to at most 24 of the 50 points a HIGH needs.

**Collector bugs found and fixed first (commit `54df4d1`).** `CRAWLER_URL` was unset and the
collector is not in `docker-compose.yml`, so no report had fetched a page. Started locally, it
returned "unavailable" for every page:
- `fetch` called `settimeout` on the socket after `http.client` had closed it at the end of the
  body.
- On Windows the subprocess printed non-cp1252 pages to a cp1252 pipe and crashed.

Both are fixed, with tests (the socket test fails before the fix). Windows also needs
`SSL_CERT_FILE` set to the certifi bundle, because its root store fills lazily.

**Live (`live_eval.py`, `build_report(remote=True)`).** Every unique origin on the 2026-12-06
OpenPhish feed (272; feed sha256 `4f8dce28…a56e`) and 300 seeded random sites from the sealed
legitimate bank. No errors. Results are in `runs/research/S1-live-system/results.jsonl` (sha256
`70418deb…634b`).

| | Phishing (272) | Legitimate (300) |
| --- | ---: | ---: |
| Page fetched | 211 (78%) | 238 (79%) |
| Flagged by the system (HIGH/CRITICAL) | 161 (59.2%) | 5 (1.67%) |
| Flagged by the CNN alone | 159 (58.5%) | 2 (0.67%) |
| Added by page evidence | 2 | 3 |
| Home page has a password field | 17 | 33 |

- **System accuracy 79.72% vs 79.90% for the CNN alone.** The page checks add 2 detections and
  3 false alarms (2 for "executable or script link", 1 for an unrelated form destination).
- **Why the page checks rarely fire:**
  - Reports inspect only the origin (`redact_url` drops the path; 110 of the 300 feed URLs had
    one), while phishing kits usually sit on a path.
  - The collector executes no JavaScript, and platform-hosted kits (`pages.dev`, `workers.dev`,
    `vercel.app`: 99 of 272) usually render their forms with it.
  - 37 phishing origins failed TLS verification.
- **Verdict.** Today the CNN carries almost all of the system's detection. The largest
  whole-system gains are in collection: inspect the reported path (behind the existing privacy
  rule), add sandboxed rendering, and implement the domain-age collector. They are not in the
  CNN.

## 2026-12-07

### Plan — stricter threshold (T2) and the final confirmation (Phase 11-final), written before any number is computed

The user asked to take the CNN to the next step. The logged next step is option 2 of the
Phase 11-early entry: a stricter threshold chosen on validation only, then confirmed once on
data no decision has used.

**Fixed before computing:**
- **Weights unchanged.** The candidate stays `cnn-v3wide-c13-ensemble3` (SHA-256 `6301ab4b…10ca8`,
  the same Platt slope and intercept). Only the threshold changes. Nothing is retrained.
- **Rule T2 (validation split of `F-c13-ensemble3`, the 75,961 hostnames in its `scores.npz`):**
  - Compute Platt probabilities with the build's own calibration.
  - Group legitimate hostnames by registered domain (`registrable_domain`).
  - For a threshold t, the FPR uncertainty comes from 2,000 bootstrap draws that resample whole
    registered domains (seed 2026, the same draws for every t). The upper bound is the 97.5th
    percentile of the FPR over the draws.
  - **T2 = the smallest t whose upper bound is ≤ 1.0%.** It is the highest-recall threshold
    whose false-alarm rate stays under 1%, even when one site with many user subdomains
    (`yupoo.com`) happens to land in the test data.
- **No other data informs T2.** The test split, the bank and the early holdout are spent and are
  not read.
- **Export:** `runs/cnn-v3wide-c13-ensemble3-t2/url_cnn.json` has the same tensors and a new
  threshold and `model_version`. `release_gate` stays `failed`. Its SHA-256 is recorded here
  before the final test is built.

**Phase 11-final, built only from snapshots published on or after 2026-12-08:**
1. **New legitimate sites:**
   - Hostnames of CrUX 2026-11 origins absent from CrUX 2026-10.
   - Excluded:
     - a registered domain or name stem in the h1-v2 dataset;
     - a registered domain in the lockbox bank;
     - a hostname or registered domain on the 2026-11-24 Phishing.Database list, the early
       holdout or any phishing feed used here;
     - invalid hostnames.
   - At most 200,000 kept (seeded sample, seed 2026).
2. **New phishing:**
   - Hostnames on the OpenPhish community feed and the Phishing Army blocklist downloaded on
     the build day, absent from:
     - the 2026-11-24 Phishing.Database list;
     - the 2026-11-27 feeds (so phishing newer than the early holdout);
     - the 2026-12-06 OpenPhish feed.
   - The same exclusions as part 1, plus feed test domains and registered domains in the new
     legitimate set.
3. **Models:** the deployed `cnn-v3-fresh` at its threshold, and the candidate at T2. Both are
   scored by the app's own loader. The candidate at its old threshold (0.8466) is reported for
   reference only; it cannot pass, because B decides on T2.

**Pass criteria for deploying the candidate at T2 (both must hold):**
- **A. Detection:** the paired bootstrap 95% lower bound (1,000 draws) of recall at 1% FPR
  (candidate − deployed) on new legitimate + new phishing is above −0.5 points. Fewer than 300
  phishing hostnames makes A inconclusive.
- **B. False alarms:** the candidate's FPR at T2 on the new legitimate sites has a Wilson 95%
  upper bound of 1.0% or less. The site-clustered interval is reported, not decided on.

**After the test:**
- **Pass:** the switch is proposed to the user. The user said on 2026-11-27 "deploy after the
  sealed test"; it is still confirmed with them before `.env` changes.
- **Fail:** the deployed model stays. This data is then spent and cannot choose another
  threshold.

### T2 chosen (validation only; `runs/cnn-v3wide-c13-ensemble3-t2/threshold.json`, git `d0ce33c`, clean)

`threshold_t2.py` ran in under a minute. It used 38,206 legitimate registered domains and
2,000 domain-resampling draws.

| | Previous threshold | **T2** |
| --- | ---: | ---: |
| Threshold | 0.8466 | **0.8847** |
| Site-clustered FPR upper bound (validation) | 1.43% | **0.99%** |
| Validation FPR (Wilson 95%) | 0.91% [0.83, 1.00] | **0.64%** [0.57, 0.71] |
| Validation FPR without `yupoo.com` | 0.68% | 0.48% |
| Validation recall | 59.3% | **56.3%** |
| Calibration split FPR / recall (reporting only) | 0.59% / 62.4% | 0.38% / 59.6% |

- **The price is 3 points of recall at the threshold**, to protect the 1% false-alarm limit
  against site clustering. Ranking, and therefore recall at any fixed FPR, is unchanged:
  the weights are identical.
- `yupoo.com` is still the largest single source of validation false alarms: 76 hostnames.
- **Export:** `runs/cnn-v3wide-c13-ensemble3-t2/url_cnn.json`, SHA-256
  `d60f27df440a9d9be200b0f518393ed2b08f078d0662ef2de7cfb0688859cc69`. The tensors and
  calibration are byte-for-byte those of `6301ab4b…10ca8`. The app's loader accepted it and
  matched the validation probability and decision on 500 sampled hostnames.
- **Phase 11-final is ready** (`phase11_final.py`, 3 new tests, 28 research tests pass).
  - `build` refuses to run before 2026-12-08, or before CrUX 2026-11 is published.
  - `score` needs the unlock and runs once.
  - The pinned candidate is the T2 SHA-256 above.
- **The app is unchanged:** `.env` still serves `cnn-v3-fresh`.

## 2026-12-13

### Phase 11-final sets built (20:21), before any scoring

CrUX 2026-11 is published (`crux-202611.csv.gz`, SHA-256 `68ea8076…2d66`). `phase11_final.py build`
ran with the pre-registered rules. The checksums are in the lockbox manifest (`phase11_final`).

| Set | Hostnames | Filtering |
| --- | ---: | --- |
| New legitimate (CrUX 2026-11 hostnames absent from 2026-10) | **124,028** | 986,752 listed: 831,739 listed earlier, 23,410 on a blocked registered domain, 7,575 sharing an h1-v2 name stem |
| New phishing (OpenPhish + Phishing Army, 2026-12-13) | **16,874** | 147,955 listed: 129,569 listed earlier, 876 on a blocked domain, 635 sharing a stem, 1 feed test domain |

- **The legitimate set has fewer than the 200,000 cap**, so no sampling was needed.
- **The phishing set by feed:** 219 hostnames come from OpenPhish and 16,872 from Phishing Army
  (217 are on both).
- **Procedural note.** The first build attempt was killed (exit 137) while downloading the
  Phishing Army list, before anything was written. The same URL was then fetched with curl
  (14:01Z edition, SHA-256 `ca4d45f8…0f54`) and placed in `data/feeds/2026-12-13/raw/`, and
  the build reused it. No set was built twice.

### Plan — domain age (RDAP) as a whole-system signal, written before any lookup

Goal: raise whole-system detection with the strongest cheap signal missing from M-PHISH. The
domain collector is a stub and `age_days` reaches only the unconfigured multimodal model.

**Component (`backend/app/services/domain/rdap.py`):**
- Looks up the registry-level domain on `rdap.org`.
- Off unless `DOMAIN_AGE_LOOKUP=true`, and only when the report fetches remotely.
- The target site is never contacted.

**Rule in the report:** if the domain is younger than N days, add DOMAIN evidence "Recently
registered domain" (HIGH, weight 25). That alone raises the report to HIGH, the same floor a
CNN warning gives.

**Choosing N (`research/whole_system/domain_age_eval.py design`):**
- Data: the 2026-12-06 live set (S1: 272 OpenPhish sites and 300 bank sites, with the recorded
  system verdict).
- Candidates: 7, 14, 30, 60, 90, 180 and 365 days.
- N is the largest candidate whose extra false alarms (legitimate sites flagged only by age) are
  at most 1% of the legitimate sites.

**Measuring it (`evaluate --days N`):**
- Data: a seeded sample of the Phase 11-final sets (400 new phishing and 400 new legitimate
  sites, seed 2026), read only after Phase 11-final is scored. No domain-age decision uses it.
- Reported: CNN at T2 alone, age alone, and CNN or young domain.
- **Adopt in the app** only if, on this sample, "CNN or young domain" has higher accuracy than
  the CNN alone, and its extra false alarms are at most 1% of the legitimate sites.

### Phase 11-final results (`runs/research/P11-final/results.json`, git `9f27fca`, clean, 6.2 min)

124,028 new legitimate sites (CrUX 2026-11) and 16,874 new phishing hostnames (2026-12-13
feeds). Both models were scored once by the app's loader, with 1,000 paired bootstrap draws.

**Verdict: A passes, B fails. By the pre-registered rule, the candidate at T2 is not
deployed.**

| Criterion | Result | Rule |
| --- | --- | --- |
| A. Recall at 1% FPR (candidate − deployed) | +5.61 pts [+4.84, +6.30] → **pass** | lower bound > −0.5 |
| B. Candidate FPR at T2 on new sites | 1.20%, Wilson [1.14, 1.27] → **fail** | upper bound ≤ 1.0% |

| Metric | Deployed `cnn-v3-fresh` | Candidate (same weights at either threshold) |
| --- | ---: | ---: |
| ROC-AUC | 0.8601 | 0.8673 (+0.0072 [+0.0053, +0.0090]) |
| pAUC (FPR ≤ 1%) | 0.5717 | 0.6009 (+0.0292 [+0.0262, +0.0321]) |
| Recall at 0.1% / 1% FPR | 7.1% / 21.5% | 13.8% / 27.2% |
| **FPR at own threshold, all new sites** | **3.25%** [3.15, 3.35] | **1.20%** [1.14, 1.27] at T2; 1.78% at 0.8466 |
| FPR, ICANN suffixes (121,271) | 1.93% | **0.97%** at T2 |
| FPR, hosting platforms (2,757) | 61.4% | **11.7%** at T2 |
| Recall at own threshold | 36.8% | 28.9% at T2 (33.4% at 0.8466) |
| Recall at threshold, OpenPhish (219) | 83.6% | 54.3% at T2 |

**Reading:**
- **Ranking.** On data newer than every decision, the candidate ranks better than the deployed
  model at every low-FPR point. The Phase 11-early ranking result replicates.
- **Brand-new websites get more false alarms from both models.** The deployed model's FPR is
  3.25% against 1.59% on the older bank. T2 roughly halves the gap between the candidate's
  validation FPR and its FPR on new sites (1.78% → 1.20%), but does not close it. On
  ICANN-suffix sites T2 is at 0.97%; platform sites, 2% of the set, add the rest.
- **Strictness costs recall.** At T2 the candidate catches fewer phishing hostnames at its own
  threshold than the deployed model at its looser one (28.9% vs 36.8%). The deployed model buys
  that with almost three times the false alarms.
- **The rule is not reinterpreted.** B fails, so this does not count as a passed deployment
  test. This data is now spent and cannot choose another threshold.

**State of the app (a product decision, recorded as such).** On 2026-12-13, before this test,
the user asked to connect the candidate. `.env` serves `cnn-v3wide-c13-ensemble3-t2`, with
`cnn-v3-fresh` kept as comments. The test does not reverse that: on every measure here the
connected model has fewer false alarms (1.20% vs 3.25%) and better ranking than the model it
replaced. It remains `release_gate: failed` and runs only with `ML_CNN_ALLOW_UNGATED=true` in
development.

### Domain age: N chosen on the design set (S1, 2026-12-06): **60 days**

`domain_age_eval.py design` → `runs/research/S2-domain-age/design.json`.

- **A first attempt is set aside.** It ran 6 parallel lookups, which `rdap.org` rate-limited, so
  only 44 of the 572 sites got an age; that attempt chose 90 days. Its output is kept as
  `design.incomplete-lookups.json` and is not used.
- **The rerun.** It used 2 workers with retries. 373 registry domains were resolved: 282 dated,
  88 not found (mostly deleted phishing domains, or ccTLDs without RDAP) and 3 without a date.
  Ages are known for 64 of 272 phishing sites and 228 of 300 legitimate sites.

| Cut-off N | Accuracy | Recall | FPR | Extra false alarms |
| --- | ---: | ---: | ---: | ---: |
| none (system) | 79.72% | 59.19% | 1.67% | — |
| 7 | 79.72% | 59.19% | 1.67% | 0 |
| 14 | 80.77% | 61.40% | 1.67% | 0 |
| 30 | 81.12% | 62.13% | 1.67% | 0 |
| **60** | **81.12%** | **62.50%** | 2.00% | **1** |
| 90 | 80.07% | 63.97% | 5.33% | 11 |
| 180 | 77.27% | 64.71% | 11.33% | 29 |
| 365 | 73.60% | 66.91% | 20.33% | 56 |

The rule picks the largest N with at most 3 extra false alarms (1% of 300), which gives **N = 60**.
Beyond 60 days, legitimate sites that are a few months old start to dominate.

### Domain age measured on held-out data: **fails the adoption rule; kept as context only**

`domain_age_eval.py evaluate --days 60` → `runs/research/S2-domain-age/evaluate.json`.

**Data:** 400 new phishing and 400 new legitimate sites, sampled from the Phase 11-final sets
with seed 2026. Ages are known for 368 of the phishing and 322 of the legitimate sites.

**Lookups:** the first run was stopped at about 150 of 776 lookups because `rdap.org`
rate-limited. `rdap.py` now queries each TLD's registry directly, from IANA's bootstrap file,
and falls back to `rdap.org`. The run used 4 workers and resumed from the cache. No result had
been computed before the restart.

| Sample (800) | Accuracy | Recall [95%] | FPR [95%] | Precision |
| --- | ---: | --- | --- | ---: |
| CNN at T2 alone | 64.50% | 29.75% [25.5, 34.4] | 0.75% [0.26, 2.18] | 97.5% |
| Domain younger than 60 days, alone | 72.75% | 64.75% [59.9, 69.3] | 19.25% [15.7, 23.4] | 77.1% |
| CNN or young domain | **76.62%** | **73.25%** [68.7, 77.4] | **20.00%** [16.4, 24.2] | 78.6% |

**Verdict: not adopted as a warning.** Accuracy rises by 12.1 points, but the extra false
alarms are 19.25% of the legitimate sites, far above the pre-registered 1%.
- **Why the design set did not show this.** Its legitimate sites came from the CrUX 2026-10
  bank: established sites, of which 1 in 300 was younger than 60 days. Here they are sites new
  to CrUX in 2026-11, and about one in five has a domain registered within 60 days.
- **What follows.** Domain age separates phishing from established sites, but not from new
  legitimate ones. A user who opens a brand-new shop or startup would be warned every time.

**What the app does (decided after this result; no detection claim depends on it):**
- With `DOMAIN_AGE_LOOKUP=true`, the report records the registration date and age.
- A domain under 60 days old gets a CONTEXT note, "Recently registered domain", with weight 0.
  The risk engine ignores CONTEXT, exactly as for the CNN's note, so the verdict is unchanged.
- Enabled in the local `.env` together with `CRAWLER_URL`.

### Final whole-system run on live sites (S3): the CNN does the detecting; page checks add nothing

`final_live_eval.py` was committed in `aa718e6` (21:24) before the run started (21:25). It sets
no pass/fail rule: it measures the app as configured. Outputs are in
`runs/research/S3-final-live/` (`results.jsonl`, `summary.json`).

**Setup:**
- The app pipeline: the `cnn-v3wide-c13-ensemble3-t2` CNN, the local collector (origin page, no
  JavaScript) and RDAP domain age.
- A site counts as warned when the report level is HIGH or CRITICAL.

**Data (568 sites, 0 errors):**
- **Phishing.** 268 unique origins on the OpenPhish feed downloaded just before the run
  (SHA-256 `a1a2b051…c64a`, the same file as the 20:14 download).
- **Legitimate.** 300 new-site hostnames from the Phase 11-final set (seed 7), excluding the
  400 used for domain age.

| 568 live sites | Accuracy | Recall [95%] | FPR [95%] | Precision |
| --- | ---: | --- | --- | ---: |
| CNN at T2 alone | 76.58% | 52.24% [46.3, 58.1] | 1.67% [0.71, 3.84] | 96.6% |
| Whole system (CNN + page checks; domain age is context) | 76.06% | 52.24% [46.3, 58.1] | 2.67% [1.36, 5.17] | 94.6% |

**Reading:**
- **Pages.** Fetched for 201 of 268 phishing sites and 224 of 300 legitimate ones. Of the 67
  phishing failures, 41 were TLS errors, 12 timeouts and 11 DNS failures: many feed sites are
  already down or broken within hours.
- **Page checks caught no phishing site the CNN missed, and added 3 legitimate false alarms.**
  The origin page alone, without JavaScript or following the phishing path, rarely shows the
  credential form.
- **Domain age, as a warning, would have added 19 phishing and 68 legitimate warnings.** That
  repeats the S2 result; it stays context only.
- **The CNN agrees with the larger test.** CNN false alarms here, 1.67% [0.71, 3.84], fit the
  Phase 11-final 1.20% on 124,028 sites. Recall on today's OpenPhish (52.2%) fits the 54.3% on
  OpenPhish in Phase 11-final.
- **Levels.** Phishing: CRITICAL 1, HIGH 139, LOW 99, UNKNOWN 29. Legitimate: CRITICAL 2, HIGH
  6, LOW 217, UNKNOWN 75. UNKNOWN means no page was collected and nothing was flagged; it is
  not a warning.

**What to say about the finished system:** on live sites it warns on about half of fresh
phishing hostnames, and about 95% of its warnings are correct. About 1 legitimate site in 40–60
is flagged. The hostname CNN carries the detection.
