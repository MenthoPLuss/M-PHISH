# M-PHISH hostname CNN: the complete explanation

This document explains the whole CNN part of M-PHISH: what it does, how every piece of code
works, why each design choice was made, how it was tested and what the results mean. It is
written so it can be read from top to bottom and then explained to someone else.

---

## 0. The short version

> M-PHISH checks websites for phishing. One of its checks is a **character-level
> convolutional neural network (CNN)** that reads only the website's **hostname** (for example
> `secure-paypa1-login.xyz`) and estimates how phishing-like that name is.
>
> We trained it with PyTorch on about **420,000 labelled hostnames** from public phishing and
> legitimate-site lists. We export the trained weights to a checksum-protected JSON file, and
> the backend runs the model with **NumPy only**, in about 3 ms per hostname.
>
> The current best model is a **Wide & Deep CNN ensemble** (`cnn-v3wide-c13-ensemble3`):
> 3 CNNs plus a linear model over character n-grams.
>
> | On held-back test data | Value |
> | --- | --- |
> | Accuracy | about 85% |
> | Precision (right when it warns) | about 98% |
> | False alarms on real sites | 0.73% |
> | ROC-AUC | 0.93 |
>
> On brand-new phishing from a later date it catches fewer: about 30% at a 1% false-alarm
> rate. A hostname alone cannot reveal every phishing site, so the CNN is one signal in the
> larger M-PHISH system, never the only one.

---

## 1. The problem and why a CNN

### What phishing hostnames look like
Phishers register or create names that imitate trusted brands or look "official":

```
paypa1-secure-login.com      (digit 1 instead of letter l)
appleid.verify-account.info  (brand in the subdomain, real domain is verify-account.info)
xk2j9q-amazon-support.top    (random string + brand + cheap TLD)
```

The giveaways are **small character patterns**: `paypa1`, `-verify`, `secure-login`, random
letter-digit runs, unusual endings like `.top` or `.xyz`, and a brand appearing in the wrong
part of the name.

### Why a character-level CNN fits
- A **convolution** slides a small window (for example 5 characters) along the text and learns
  which window patterns matter. It works like a learned "n-gram detector".
- It finds a pattern **anywhere** in the name (position-independent), so `paypa1` is caught at
  the start or in the middle.
- It reads raw characters, so it needs **no hand-made features** and handles misspellings it
  has never seen, such as `paypall` or `pay-pal`.
- It is **small and fast** (about 90,000 parameters per network), so it runs on a normal
  server CPU in milliseconds.

### Why only the hostname
- The hostname is always available, even before the page loads, and it costs nothing to
  check.
- M-PHISH deliberately drops the URL path and query for privacy (they can contain tokens or
  e-mail addresses).
- The page content is checked by other parts of M-PHISH (form destinations, brand
  impersonation and so on).

---

## 2. Where the CNN sits in M-PHISH

```
User scans a link (web dashboard or browser extension)
        │
        ▼
Backend API  ──►  analysis.build_report(url)
                    ├── URL rules (IP address, login words, http)
                    ├── page collector (fetches the page, if configured)
                    ├── identity / privacy / download checks on the page
                    ├── multimodal ML model (if configured)
                    └── hostname CNN  ◄── get_url_cnn().predict_hostname(hostname)
                    │
                    ▼
               risk engine (assess)  ──►  report: LOW / MEDIUM / HIGH / CRITICAL
        │
        ▼
Dashboard shows the report, including a "Domain-name CNN" panel;
the extension shows the warning.
```

**Rules for how the CNN may influence the verdict** (in `analysis.py` and
`services/risk/engine.py`):
- If the CNN's probability is at or above its threshold, the report is raised to **at least
  HIGH** (score 50). This is called a **warning floor**.
- The CNN **never lowers** a score and **never says "safe"**. A low CNN score only means "the
  name does not look suspicious", not "the site is safe".
- If the separate multimodal model is configured and already warns, that model takes
  priority (`select_warning_model`).

The web dashboard and the extension have **no CNN code**. They only display what the backend
returns in `url_cnn_prediction`. Changing the model therefore changes the whole project at
once.

---

## 3. The data

### Sources
| Source | Label | What it is |
| --- | --- | --- |
| **PhiUSIIL** (UCI dataset, CC BY 4.0) | both | A published research dataset of phishing and legitimate URLs (about 219,000 unique hostnames) |
| **Phishing.Database** (MIT licence) | phishing | A community list of currently active phishing hostnames |
| **Chrome UX Report (CrUX) top 1M** (CC BY 4.0, Google) | legitimate | Websites that real Chrome users actually visit |
| **Tranco top 1M** | evaluation only | A popularity ranking used only as an extra test set, because it includes CDN and DNS infrastructure names |

The combined training dataset (`data/feeds/2026-11-24/combined.csv`) has **419,036
hostnames**. The research version `h1-v2` adds more legitimate hosting-platform and long
hostnames (explained in section 11).

### Cleaning (in `train_url_cnn.load_csv` and `hostname_feeds.build`)
1. **Extract the hostname** from each URL and normalise it (section 4).
2. **Remove duplicates.** Each hostname appears once.
3. **Drop conflicts.** A hostname labelled phishing in one row and legitimate in another is
   removed, because we cannot know the truth.
4. **Label-direction check** (`check_label_direction`). If famous sites such as google.com and
   wikipedia.org are labelled phishing, training stops: it means the label column was read
   the wrong way round.
5. **Feed rules.** Accept only valid DNS names, drop a hostname that appears in both a phishing
   and a legitimate list, and drop bare phishing domains that also serve a real CrUX website
   (usually a hacked legitimate site).
6. **Shortcut audit** (`shortcut_audit`). Checks whether one trivial feature (length, number of
   dots, `.com` or not) almost separates the classes by itself. If so, the dataset is leaking
   the answer and the result cannot be trusted.

### The four splits (in `offline.split_indices`)
| Split | Share | Used for |
| --- | --- | --- |
| **train** | 55% | Learning the weights |
| **validation** | 15% | Choosing the best epoch, the threshold and which ideas are better |
| **calibration** | 15% | Fitting the probability calibration (Platt scaling) |
| **test** | 15% | Measured once at the end; never used for any decision |

**Grouped by registered domain.** `login.evil.com` and `pay.evil.com` belong to the same
"family" (`evil.com`), so they always land in the same split. Otherwise the model could
memorise `evil.com` from training and look brilliant on test for the wrong reason. The code
uses scikit-learn's `GroupShuffleSplit`.

**Reusing splits** (`reuse_splits`). When new data is added, every old hostname keeps its old
split, so results from different dates stay comparable.

### The sealed final test ("lockbox", `research/hostname_cnn/lockbox.py`)
- A bank of **200,000 legitimate CrUX sites** was set aside **before** any research started.
  None of them shares a hostname, registered domain or name stem with the training data.
- Later, **137,887 brand-new phishing hostnames** from live feeds (OpenPhish and Phishing Army,
  collected 2026-11-27) were added.
- The code refuses to read these files unless `M_PHISH_LOCKBOX_UNLOCK=phase-11` is set. That
  prevents anyone, including us, from accidentally tuning on the final test.

---

## 4. Turning a hostname into numbers

A neural network only understands numbers. These functions are in
`backend/app/services/ml/url_cnn.py` and are **shared by training and the app**, so both see
exactly the same input.

### `model_input(hostname)`: normalise
```
"WWW.Example.COM."  →  "example.com"
```
- Strips spaces and a trailing dot, and converts to lowercase.
- Converts international names to punycode (`bücher.de` → `xn--bcher-kva.de`), so only ASCII
  remains.
- Removes one leading `www.`. It carries no phishing signal, and in PhiUSIIL the legitimate
  samples often start with `www.`, which would teach the model a false shortcut.

### `encode(text, max_length)`: characters to numbers
- Alphabet: `abcdefghijklmnopqrstuvwxyz0123456789-._` (39 symbols).
- Index 0 means padding and index 1 means unknown character, so there are **41 symbols** in
  total (`VOCAB_SIZE`).
- **Right-aligned.** If a name is longer than the maximum (253), the **end** is kept, because the
  end holds the registered domain and TLD, the most important part.

```
"pay.com" → [p=17, a=2, y=26, .=39, c=4, o=16, m=14]
```

### `char_roles(text)`: which part each character belongs to
Each character is tagged as **subdomain (1)**, **name (2)** or **public suffix (3)**, using the
Public Suffix List (`host_parts`):

```
login . example . co.uk
SSSSSS  NNNNNNN   XXXXXX     (S = subdomain, N = name, X = suffix)
```

**Why:** `paypal.evil.com` and `evil-paypal.com` contain similar letters, but in the first one
"paypal" is only a subdomain the attacker chose freely. The roles let the network know
**where** in the structure a pattern appears.

---

## 5. The CNN architecture (v3), layer by layer

Defined twice with identical maths: in PyTorch for training (`train_url_cnn.build_model_v3`)
and in NumPy for the app (`UrlCnnModel._member_logit_v3`).

```
hostname
  → character embedding (41 × 32)  +  role embedding (4 × 32)
  → stem convolution (kernel 5, 64 channels) → LayerNorm → ReLU → mask
  → 5 residual blocks with dilation 1, 2, 4, 8, 16:
        depthwise conv (kernel 5) → LayerNorm → ReLU → mask
        → gated linear unit (GLU) → dropout → × learned scale → add to input → mask
  → 4 poolings concatenated: max, mean, attention, mean over the "name" part (4 × 64 = 256)
  → Dense 128 + ReLU + dropout → Dense 1 → logit (raw score)
```

The final settings: embedding 32, channels 64, kernel 5, hidden 128, dropout 0.3, **89,442
parameters per network**.

| Layer | What it does | Why it is there |
| --- | --- | --- |
| **Character embedding** | Each character index becomes a learned vector of 32 numbers | Lets the network learn that, for example, `1` and `l` or `0` and `o` behave similarly |
| **Role embedding** | Adds a learned vector for subdomain, name or suffix to each character | Tells the network the position in the domain structure (section 4) |
| **Mask** | Multiplies padding positions by 0 after every step | Padding is not real text. Without the mask, the prediction would change with the amount of padding (a bug found in v2) |
| **Stem convolution** | 64 filters, each looking at 5 characters at a time | The first pattern detectors (short n-grams such as `pay`, `-log`, `.xy`) |
| **LayerNorm** | Normalises the 64 values at each character position | Stable training; unlike BatchNorm it never mixes in padding or other hostnames in the batch |
| **ReLU** | Keeps positive values, sets negatives to 0 | Standard non-linearity, so the network can learn complex patterns |
| **Depthwise convolution** | Each channel gets its own 5-tap filter | Much cheaper than a full convolution, so the network can be deeper for the same cost |
| **Dilation 1, 2, 4, 8, 16** | The filter taps are spaced 1, 2, 4… characters apart | The view grows exponentially: after 5 blocks the network sees **129 characters** at once, enough to connect a brand at the start with the TLD at the end |
| **GLU (gated linear unit)** | Splits into a "value" and a "gate"; output = value × sigmoid(gate) | The network learns to switch features on or off depending on context |
| **Residual connection + learned scale** | Output = input + 0.1-scaled branch | Deep networks train reliably; each block only adds a correction |
| **Dropout 0.3** | Randomly zeroes 30% of values during training | Prevents memorising the training set |
| **Max pooling** | Strongest value of each channel over the whole name | "Did this pattern appear anywhere?" |
| **Mean pooling** | Average of each channel | "How much of the name looks suspicious overall?" |
| **Attention pooling** | A learned score per position and a softmax-weighted average | The network chooses which characters matter most |
| **Name-part mean pooling** | Average over only the registered-name characters | Keeps the registered name separate from the subdomain the attacker controls |
| **Dense 128 → Dense 1** | Combines all evidence into one number, the **logit** | A high logit means phishing-like |

**Masking makes the model padding-invariant.** The app computes only over the real
characters, while training can pad batches. Tests check that the prediction is identical for
every amount of padding.

---

## 6. The "Wide & Deep" addition (the newest improvement)

### The idea
- The CNN (**deep** part) is good at **composing** patterns, but with only 89,000 weights it
  cannot also **memorise** thousands of specific tokens: brand names, hosting platforms, TLDs.
- A **linear model over character n-grams** (**wide** part) is excellent at memorising.
- The research found the two make **different mistakes**, so combining them helps. This is the
  "Wide & Deep" design Google published for recommendation systems.

### How it works (`ngram_buckets` in the app, `wide_term` in training)
1. Take every character n-gram of length 1 to 5 in the hostname, together with its role. For
   example `pay` in the name part and `pay` in a subdomain are different features.
2. **Hash** each n-gram into one of **1,048,576 (2^20) buckets**:
   ```
   key    = ((role·64 + c0)·64 + c1 ...)·8 + n
   bucket = key · 48271 mod (2^31 − 1) mod 1,048,576
   ```
   Hashing means no vocabulary list is needed: any n-gram, even an unseen one, gets a bucket.
3. Each bucket has one learned weight. Wide score = **sum of the weights ÷ √(number of
   n-grams)**. Dividing by the square root keeps long and short hostnames on a similar scale.
4. **Final logit = CNN logit + wide score.**

The wide table starts at all zeros, so at the start of training the model is exactly the
plain CNN. The table then learns only what the CNN misses.

**Cost:** 1M weights per network make the model file 18 MB (versus about 1 MB). Scoring takes
about 3 ms per hostname instead of about 1.5 ms.

---

## 7. The ensemble

Three networks are trained with **different random seeds (42, 43, 44)**, and their logits are
**averaged**.
- Each seed starts from different random weights and sees the data in a different order, so
  each makes slightly different mistakes. Averaging cancels part of the noise.
- On validation, going from 1 to 3 networks was the single largest gain in v3 (ROC-AUC 0.914
  → 0.919).

---

## 8. Training (`train_url_cnn.train_deep`, reproduced by `research/hostname_cnn/train.py`)

| Setting | Value | Why |
| --- | --- | --- |
| Loss | Binary cross-entropy on the logit (`BCEWithLogitsLoss`) | The standard loss for a yes/no classifier; numerically stable |
| Optimiser | **AdamW**, weight decay on the weight matrices only | Adam adapts the step size per weight; decoupled weight decay prevents weights growing too large |
| Learning rate | 10% linear **warm-up**, then **cosine decay** to 5% of the peak | Small steps at the start avoid instability; slowly shrinking steps at the end settle into a good minimum |
| Batch size | 128 | A balance between speed and gradient noise |
| Gradient clipping | Norm 1.0 | Prevents a single bad batch from making a huge update |
| **Character dropout** | 10% of real characters replaced with UNKNOWN in each batch | Forces the model to recognise patterns, not exact spellings; better on new misspellings |
| **Label smoothing** | Targets 0.025 and 0.975 instead of 0 and 1 | Public datasets contain wrong labels (PhiUSIIL even labels `google.com` as phishing); smoothing stops the model being over-confident on them |
| **EMA of weights** | Exponential moving average, decay 0.999 | The averaged weights are smoother and generalise better; the average is what gets validated and exported |
| Early stopping | Up to 30 epochs; stops after 5 epochs without validation improvement; keeps the best epoch | Stops before overfitting |
| Determinism | Fixed seeds and deterministic operations | A run can be repeated and checked |

Each member trains in about 45 to 90 minutes on a 14-thread CPU. No GPU is needed.

---

## 9. From logit to decision: calibration, threshold and release gate

### Platt calibration (`calibrate`)
- A raw logit is not a probability: a logit of 2.0 does not mean an 80% chance of phishing.
- **Platt scaling** fits a tiny logistic regression on the **calibration split**:
  ```
  probability = sigmoid(slope × logit + intercept)
  ```
  For the final model: slope 1.224, intercept 0.257.
- It is fitted on a split the network never trained on, so the probabilities are honest.

### Threshold (`select_threshold`)
- The model warns when the probability ≥ threshold. The final model's threshold is **0.8466**.
- The threshold is chosen on the **validation split**: the highest recall whose false-alarm
  rate stays ≤ 1%, using **Wilson 95% confidence bounds** (a statistically safe version of the
  rate, not just the raw value).
- **Why a 1% false-alarm limit:** a security tool that cries wolf on real sites is quickly
  ignored or uninstalled.

### Release gate
The project's own quality bar before a model may be used in production. On the test split,
with 95% confidence bounds:
- precision ≥ 95%;
- recall ≥ 90%;
- false-alarm rate ≤ 1%;
- plus real labelled data, no shortcut detected, and a successful parity check.

Every model so far meets the precision and false-alarm targets but **fails on recall** (about
60–70% against 90%). The reason is not a bug: **the hostname alone does not contain enough
information** to catch 90% of phishing (section 13).

Models that fail the gate are marked `release_gate: "failed"`. The app refuses to load them
unless `ML_CNN_ALLOW_UNGATED=true` is set, and **never** loads them with
`APP_ENV=production`.

---

## 10. Exporting and running the model in the app

### Why not load the PyTorch file directly?
- PyTorch's `.pt` files use **pickle**, which can execute arbitrary code when loaded. That is
  a security risk for a security product.
- PyTorch is about 200 MB; the API should stay small.

### The JSON artifact (`url_cnn.json`)
- Every weight tensor is stored as **base64-encoded little-endian float32**, together with
  the architecture settings, calibration, threshold, gate status and model version.
- The `.env` file must give the **SHA-256 checksum** of the file (`ML_CNN_ARTIFACT_SHA256`).
  If even one byte changed, the app refuses it.

### Loading (`UrlCnnModel.__init__`, `_load_v3`)
The loader checks, in order:
1. The file is smaller than 64 MB.
2. The SHA-256 matches.
3. The format, alphabet and feature version are known.
4. The release gate rules (section 9).
5. Every dimension is in a safe range (for example channels 2–512, at most 8 members).
6. Every tensor has exactly the expected shape and contains only finite numbers (no NaN or
   infinity).

If any check fails, the CNN reports itself "unavailable" with the reason, and the rest of
M-PHISH keeps working.

### Inference (`logit`, `_member_logit_v3`, `predict_hostname`)
- A pure NumPy re-implementation of the PyTorch network, about 3 ms per hostname.
- `conv_same` implements convolution as one matrix multiplication over sliding windows.
- `predict_hostname` returns a `Prediction` with the calibrated probability, raw probability,
  threshold, `is_phishing`, model version and a note if the model is ungated.

### Parity check
After each export, the NumPy logits are compared with PyTorch's (or the research build's) on
every calibration and validation hostname.
- The export is refused if any difference exceeds 1e-5 or if any warn/no-warn decision would
  change.
- For the final model, all **152,476 hostnames matched** with zero decision changes.

### Supported formats
`m-phish-charcnn-v1`, `-v2`, `-v3` and `-v3-wide` all still load, so older models keep
working.

---

## 11. The history: how we got here

| Version | What changed | Key result |
| --- | --- | --- |
| **v1** | Simple CNN: last 64 characters, 4 parallel convolutions (kernels 2–5), max pooling, about 47,000 parameters, PhiUSIIL only | Test ROC-AUC 0.914, recall 71.9%, false alarms 2.5% at threshold 0.5 |
| **v2** | Deeper residual CNN with role embeddings and ensembles | Revealed padding bugs (padding counted in convolutions and BatchNorm) |
| **v3** | Masking everywhere, LayerNorm, depthwise dilated gated blocks, attention plus name pooling, full 253 characters, training recipe (character dropout, label smoothing, EMA), 3-member ensemble | Test ROC-AUC 0.9225, recall 70.8% at 1% false alarms |
| **v3-fresh** (2026-11-24) | Same network, retrained on PhiUSIIL **plus** Phishing.Database and CrUX | False alarms on real subdomain sites fell from **73% to 3%**; new-data ROC-AUC rose from 0.82 to 0.92. **This is the model the app runs today.** |
| **Research programme** (2026-11-24 to 27) | Systematic testing of 12 improvement ideas | See below |
| **cnn-v3wide-c13-ensemble3** (2026-11-27) | Wide & Deep on the extended dataset, 3 seeds | The best model; loader built and verified; not the default yet |

**Why v3-fresh was needed.** PhiUSIIL's legitimate sites are 97% bare domains like
`example.com`. The v1–v3 models therefore learned "has a subdomain → phishing" and flagged
**73% of real websites that have subdomains**. Adding real CrUX websites fixed that shortcut.

### The research programme (`research/`)

**Phase 1 audit** (`research/phase1/`) examined the deployed model on validation only. It
found:
1. A simple n-gram logistic model matched the CNN, so the CNN was mainly acting as an n-gram
   detector.
2. The data source leaked into labels (every Phishing.Database name is phishing and every
   CrUX name is legitimate).
3. Real sites on hosting platforms (`github.io`, `web.app`, `workers.dev`…) were flagged about
   half the time.
4. The TLD alone swung decisions: moving a real domain to `.xyz` raised its flag rate from
   0.5% to 24.5%.
5. Many "missed phishing" hostnames are actually hacked government or university sites, which
   no hostname model should flag.
6. The 3 ensemble members made nearly the same mistakes.

**The 12 hypotheses tested (H1–H12):**
| Idea | Verdict |
| --- | --- |
| H1: more legitimate hosting-platform and long hostnames in training | **Adopted.** False alarms on real platform sites fell from about 37% to 14% |
| H2: checkpoint selection, focal loss and pAUC loss aimed at low false alarms | Rejected (no reliable gain) |
| H3: longer schedule and weight averaging (SWA) | Rejected |
| H4: stack the CNN with an n-gram model | Helped; replaced by the cleaner H12 |
| H5: structure embeddings and per-component pooling; suffix dropout | Rejected or not confirmed |
| H6: ConvNeXt-style blocks | Rejected |
| H10: other calibration methods | Platt kept; found that one site (`yupoo.com`, with thousands of user subdomains) causes a quarter of validation false alarms |
| **H12: Wide & Deep** | **Adopted.** +3.9 points recall at 1% false alarms, confirmed on 3 seeds |

**How results were judged, so they can be trusted:**
- Ideas were judged on the **validation split only**; the test split and lockbox stayed
  closed.
- Each idea was compared with a **control** model trained with the same seed.
- **Paired bootstrap 95% confidence intervals:** resample the hostnames 500–1,000 times and
  check whether the improvement stays above zero.
- **Training-noise rule:** a gain must exceed 2 standard deviations of seed-to-seed noise
  **and** have a confidence interval that excludes zero.
- **3-seed confirmation** before adoption.
- **Pre-registration:** pass criteria were written in `RESEARCH_LOG.md` **before** looking at
  results.
- **Provenance:** each run records its git commit, a hash of the code, the dataset hashes and
  its full configuration.

---

## 12. The final test (Phase 11-early, 2026-11-27)

Both the app's current model and the new candidate were scored **once** on the sealed
lockbox: 200,000 unseen legitimate sites and 137,887 brand-new phishing hostnames.

| Measure | Current (`cnn-v3-fresh`) | New (`cnn-v3wide-c13-ensemble3`) |
| --- | --- | --- |
| Phishing caught at 1% false alarms | 26.2% | **29.6%** (+3.5, CI [+3.0, +3.8]) |
| False alarms at its own threshold | 1.59% | **1.05%** |
| False alarms on hosting-platform sites | 46.2% | **15.2%** |
| Test-split pAUC difference | | **+0.040** [+0.034, +0.045] |

The pre-registered criteria A (recall gain) and C (pAUC) passed. Criterion B (false alarms
≤ 1.0%) narrowly failed: 1.05%, upper bound 1.09%.
- So, by our own rule, the new model was **not switched on automatically**, even though it
  beats the current one on every measure.
- Switching is a product decision: change two lines in `.env` and restart the API and worker.

### Accuracy figures (computed 2026-12-06 at the model's real threshold)
| | Test split (75,889) | New phishing (337,887) |
| --- | --- | --- |
| Accuracy | **85.4%** | 70.8% |
| Precision | **97.9%** | 95.2% |
| Recall | 60.6% | 30.1% |
| False alarms | **0.73%** | 1.05% |
| ROC-AUC | **0.928** | 0.852 |

Even with the threshold set for maximum accuracy, the best possible is 87.8% on the test split
(but with 4% false alarms). Reaching 90% needs more information than the hostname (section
13).

---

## 13. Honest limitations (and why they are not bugs)

1. **Hostname only.** Phishing on hacked real websites, or on platform names like
   `docs-share.vercel.app`, looks normal from the name. The page checks exist for this.
2. **Drift over time.** Phishers change naming patterns, so performance drops on newer data
   (85% → 71% accuracy). Retraining every 1–3 months on fresh feeds is the remedy.
3. **Label noise.** Public lists contain mistakes, and some "phishing" entries are hacked
   legitimate domains.
4. **Accuracy depends on the class mix.** With 36% phishing in the test set, "always say safe"
   already scores 64%. That is why we report precision, false-alarm rate and recall at a
   fixed false-alarm rate.
5. **Release gate not met** (recall < 90%). The models run only in development with
   `ML_CNN_ALLOW_UNGATED=true`.

---

## 14. Whole-system check and two bugs found (2026-12-06)

- **Offline check** (`research/whole_system/offline_eval.py`): the full `build_report` was run
  on 6,000 hostnames. The system's verdict equalled the CNN's on **all 6,000**. Why:
  - the multimodal model is not configured;
  - the domain collector is a placeholder;
  - the URL rules alone cannot reach a warning.
- **Page collector bugs fixed** (`backend/app/collector.py`, with tests):
  1. After reading a page, the code touched a connection that Python had already closed, so
     **every live page came back "unavailable"**.
  2. On Windows, pages containing non-English characters crashed the collector.
- **Live test** (`research/whole_system/live_eval.py`): the full pipeline with real page
  fetching on 272 phishing sites (every unique site on the 2026-12-06 OpenPhish feed) and 300
  random real sites. About 78% of pages could be fetched.

  | | Whole system | CNN alone |
  | --- | --- | --- |
  | Accuracy | 79.7% | 79.9% |
  | Phishing caught | 59.2% | 58.5% |
  | False alarms on real sites | 1.67% | 0.67% |

  The page checks caught 2 extra phishing sites but added 3 false alarms, so today they add
  almost nothing. Two reasons:
  1. M-PHISH inspects only the site's home page (`/`), for privacy, but most phishing kits live
     on a deeper path.
  2. The collector runs no JavaScript, and many modern phishing pages (`workers.dev`,
     `pages.dev`) build their login form with JavaScript.

  Only 17 of the phishing home pages showed a password field. Improving the page checks
  (inspecting the reported path, or rendering in a sandboxed browser) is therefore the next
  step for the whole system. Accuracy here is lower than on the test split because this set
  is 48% phishing and the phishing is brand new.

---

## 15. File-by-file guide

### App (runs inside M-PHISH)
| File | Purpose | Key parts |
| --- | --- | --- |
| `backend/app/services/ml/url_cnn.py` | **Loads and runs the CNN in the app.** NumPy only | `model_input`, `encode`, `char_roles`, `encode_roles`: input preparation. `ngram_buckets`: wide-part hashing. `_packed`: decodes and checks tensors. `conv_same`: convolution. `UrlCnnModel`: safe loading and the forward pass. `predict_hostname`: probability and decision. `get_url_cnn`: one shared model instance |
| `backend/app/analysis.py` | Builds each report | Calls the CNN, applies the warning floor (`select_warning_model`), and puts `url_cnn_prediction` in the report |
| `backend/app/services/risk/engine.py` | Turns evidence and model output into LOW/MEDIUM/HIGH/CRITICAL | A model warning sets the score floor at 50 (HIGH) |
| `backend/app/services/ml/model.py` | The `Prediction` data class shared by both ML models | |
| `backend/app/collector.py` | Fetches live pages safely for the page checks | Blocks private IPs and checks redirects; runs no JavaScript |
| `web/components/report.tsx` | Dashboard | `DomainCnnPanel` shows the CNN result |

### Training (offline, never imported by the app)
| File | Purpose |
| --- | --- |
| `backend/app/services/ml/train_url_cnn.py` | The production trainer: loads and cleans data, makes grouped splits, builds v1/v2/v3, trains (`train_deep`), calibrates, selects the threshold, checks the release gate, exports JSON, runs the parity check, and writes all records (`results.json`, `history.json`, `manifest.json`, `splits.json`, `checksums.txt`) |
| `backend/app/services/ml/hostname_feeds.py` | Downloads Phishing.Database and CrUX and merges them with PhiUSIIL into `combined.csv`, applying the cleaning rules |
| `backend/app/services/ml/offline.py` | Shared helpers, including `split_indices` (the grouped 55/15/15/15 split) |
| `backend/requirements-cnn.txt` | PyTorch (CPU) for training only |

### Research harness (`research/hostname_cnn/`)
| File | Purpose |
| --- | --- |
| `train.py` | Research trainer: one seeded network per run, validation only, full provenance; options switch on each hypothesis |
| `models.py` | Model registry: v3, the configurable v4 family, and **Wide & Deep** (`wide_term`, `with_wide`) |
| `numpy_v4.py` | NumPy runtime for research models (parity checks) |
| `common.py` | Dataset loading, splits, git and code hashing for provenance |
| `datasets.py` | Builds the `h1-v2` dataset (extra legitimate platform and long hostnames) |
| `metrics.py` | Recall at fixed false-alarm rate, partial AUC, calibration error, bootstrap intervals, subgroup tables |
| `compare.py` | Paired comparisons between runs, ensembles (mean of logits) and stacking |
| `ngram.py` | The character n-gram logistic regression baseline (H4) |
| `calibration.py` | H10: compares calibration methods, threshold stability and false alarms per site |
| `checkpoint_select.py` | H2a: choosing the epoch by a low-false-alarm metric |
| `tags.py` | H8: tags phishing labels that probably sit on legitimate domains |
| `score.py` | Scores a run on another dataset's validation split |
| `production_members.py` | Exposes each member of the deployed model as a read-only control |
| `lockbox.py` | Builds and guards the sealed final test |
| `final_build.py` | Merges 3 finished runs into one ensemble, calibrates, sets the threshold and checks parity on every hostname |
| `export_production.py` | Converts the research build to the app format `m-phish-charcnn-v3-wide` and verifies the app's loader on all 152,476 hostnames |
| `phase11_early.py` | Builds the new-phishing holdout and scores both models once, with the pre-registered verdict |
| `tests/test_research.py` | Tests for parity, padding invariance, metrics, export refusals and safeguards |

### Documentation and records
| File | Contents |
| --- | --- |
| `docs/URL_CNN.md`, `docs/URL_CNN_V3.md` | Architecture, training commands, results, how to switch models |
| `research/README.md` | Research status and layout |
| `research/RESEARCH_LOG.md` | Dated decision log with every result, confidence interval, failure and fix |
| `research/phase1/*.md` | Phase 1 audit, failure analysis, architecture analysis and research proposal |
| `research/whole_system/` | Whole-system evaluation scripts |

### Tests
- `backend/tests/test_url_cnn.py`: loader safety (checksum, shapes, NaN), NumPy versus
  reference maths, Wide & Deep, padding invariance.
- `backend/tests/test_url_cnn_training.py`: the training pipeline on small synthetic data.
- All backend and research tests pass (99 backend tests; 120 including research).

---

## 16. Commands

```powershell
# Train (production trainer, 3-member ensemble on the fresh dataset)
.\.venv\Scripts\python.exe -m backend.app.services.ml.hostname_feeds --phiusiil data\phiusiil\PhiUSIIL_Phishing_URL_Dataset.csv --output data\feeds\2026-11-24
.\.venv\Scripts\python.exe -m backend.app.services.ml.train_url_cnn --ensemble 3 --csv data\feeds\2026-11-24\combined.csv --reuse-splits runs\cnn-v3-ens3\splits.json --output runs\cnn-v3-fresh

# Research: build the final model and export it for the app
python -m research.hostname_cnn.final_build --name c13-ensemble3 --runs C13-v3wide-h1v2-random-s42 C13-v3wide-h1v2-random-s43 C13-v3wide-h1v2-random-s44
python -m research.hostname_cnn.export_production --build F-c13-ensemble3

# Tests
python -m pytest backend/tests research -q
```

**Switching the app to the new model** (in `.env`, then restart the API and worker):
```
ML_CNN_ARTIFACT_PATH=E:\M-PHISH-vscode (1)\M-PHISH\runs\cnn-v3wide-c13-ensemble3\url_cnn.json
ML_CNN_ARTIFACT_SHA256=6301ab4bf77bf881c117e59ba61981439890e0284bc355a8443c5e01aed10ca8
ML_CNN_ALLOW_UNGATED=true
```

---

## 17. Questions a guide is likely to ask

**Why a CNN and not an LSTM or a Transformer?**
Hostnames are short (median 17 characters), and the signal is local character patterns. A CNN
finds them in parallel, is fast on a CPU and needs little data. Dilated convolutions still
see 129 characters, and attention pooling adds global weighting. Phase 1 also showed that even
a linear n-gram model comes close, so a much bigger model would add cost with little gain.

**Why not just use accuracy?**
It depends on the mix of phishing and legitimate sites in the test set, and it hides false
alarms. We report precision, false-alarm rate, recall at a fixed false-alarm rate, ROC-AUC
and pAUC.

**How do you know the results are not inflated?**
- Splits grouped by registered domain.
- A test split never used for any decision.
- A sealed lockbox opened once.
- Pre-registered criteria.
- Paired bootstrap confidence intervals.
- 3-seed confirmation.
- Recorded code and data hashes for every run.

**Why does recall drop on new phishing?**
Phishers keep changing their naming patterns (concept drift), and many new phishing sites are
on platform names or hacked domains that look normal. The cure is regular retraining and the
non-hostname checks.

**Why is the model stored as JSON?**
PyTorch pickle files can execute code when loaded. JSON with a checksum cannot. It also keeps
PyTorch out of the server.

**What does "calibrated probability" mean?**
After Platt scaling, a probability of 0.9 means that, among hostnames scored 0.9, about 90%
were phishing on held-out data.

**What would improve it further?**
- Feed the full URL path to the model.
- Add domain age (newly registered domains are a strong signal).
- Connect the multimodal model.
- Use the live page checks.
- Retrain monthly.

---

## 18. Glossary

| Term | Meaning |
| --- | --- |
| **Hostname** | The site name part of a URL, for example `login.example.com` |
| **Registered domain** | The part someone buys, for example `example.com` (or `example.co.uk`) |
| **Public suffix / TLD** | The ending under which people register names: `.com`, `.co.uk`, `github.io` |
| **Embedding** | A learned vector that represents a symbol |
| **Convolution** | A sliding window that detects a pattern |
| **Dilation** | Spacing between filter taps, to see further without more cost |
| **Residual connection** | Adding the block's input to its output, so deep networks train well |
| **Pooling** | Summarising a variable-length sequence into a fixed-size vector |
| **Logit** | The raw model score before converting to a probability |
| **Sigmoid** | Converts a logit into a value between 0 and 1 |
| **Ensemble** | Averaging several models |
| **Platt scaling** | A logistic regression that converts logits into calibrated probabilities |
| **Threshold** | The probability above which the model warns |
| **Precision** | Of the sites flagged, the share that really are phishing |
| **Recall** | Of the phishing sites, the share that were caught |
| **False-alarm rate (FPR)** | Of the real sites, the share wrongly flagged |
| **ROC-AUC** | The probability that a random phishing site scores higher than a random real site (1.0 = perfect, 0.5 = chance) |
| **pAUC** | ROC-AUC restricted to the low false-alarm region (FPR ≤ 1%), the region that matters in practice |
| **Bootstrap CI** | A confidence interval found by resampling the data many times |
| **Wilson interval** | A reliable confidence interval for a rate (used for precision, recall and FPR) |
| **Lockbox** | A sealed test set opened only once, for the final test |
| **Parity check** | Confirms that the app's NumPy model gives exactly the same output as the trained model |
| **Release gate** | The quality bar a model must pass before production use |
