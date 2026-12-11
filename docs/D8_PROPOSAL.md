# D8 proposal: break the channel shortcut (DRAFT for owner review, 2026-12-10)

**Status:** proposal only. No data built, no code changed, no training.

## Why
- **D6:** adding CV English made "CV channel → English". The model passes new CV English speakers (96.8 % Latin) but fails Svarah (20.1 %).
- **D9 (confirmed):** D6 writes **CV Hindi** in Latin letters (93.6 %) and does not listen (reversal −0.12).
- **Conclusion:** every source that carries only one language becomes a language detector.
- **Remedy:** make the recording channel *uninformative* about language.

## Design: two steps, one change each (to keep cause and effect clear)

### D8a: same channel in both languages (DATA change only; no code change)
- **D8a = D6 set with CV Hindi added in place of part of the Hindi:**
  - English: unchanged from D6 (NPTEL 1.97 h + CV English 1.83 h).
  - Hindi: Kathbath and Shrutilipi each halved (per speaker or series, seeded). That removes 1.83 h, replaced by **1.83 h of CV Hindi** from a **training speaker group**.
  - Hinglish (MUCS 1.71 h): unchanged.
- **Totals and per-language hours: unchanged** (9.50 h; en 3.80 / hi 3.99 / hi-en 1.71).
- **CV Hindi split by speaker** (352 speakers, 3.80 h, from the D9 download; no new download):
  - **train ≈ 1.83 h**;
  - **CV-Hindi TEST ≈ 1.97 h**: disjoint speakers, never trained on or used for selection.
  - The D9 probe set is retired as a test of *D8*, because half of it becomes training data. Its D6/D4 results stay valid.
- **Config:** a copy of D6 with only `train` and `out_dir` changed. lr 1e-4, 120-min cap, everything else identical.
- **Known side effect:** Kathbath training hours halve, and the Hindi gate is measured on Kathbath (`v1_val_clean`). Hindi gate results will therefore be compared to **both D4 and D6**.

### D8b: + channel augmentation (CODE change; only after D8a is read)
- Same data as D8a, plus random channel effects on every training clip:
  - phone band-limit (300–3400 Hz);
  - synthetic room reverb;
  - MUSAN background noise at 5–25 dB SNR (MUSAN is already on D: but needs extracting: 3.5 GB archive, D: has ~5 GB free, so this is a **disk issue**);
  - gain ±6 dB;
  - µ-law / low-bit quantisation.
- This needs **new code in `src/training/train.py`**, which is a change to training settings. It would be presented separately, as a code diff with tests, for approval.
- **Why not first:** with both changes at once we could not tell which one worked. D8a costs no code and no download.

## Success criteria (pre-registered; decision at u3000, D8 vs D4 and D6 at the same updates)

| # | Test | Required | D6 (reference) |
|---|---|---|---|
| 1 | **Svarah** (unseen channel): hypotheses mostly Latin | ≥ 80 % | 20.1 % |
| 1b | Svarah: speech-frame Latin share | ≥ 80 % (kept as agreed) | 4.3 % |
| 2 | **CV-Hindi TEST** (unseen speakers): hypotheses mostly Latin | **≤ 10 %** (written in Devanagari) | 93.6 %* |
| 3 | **CV-English dev** (unseen speakers): hypotheses mostly Latin | **≥ 80 %** (English still written as English) | 96.8 % |
| 4 | **Hindi gate** (`v1_val_clean`, 675 clips) | unchanged from D6 (≥ 75 %, rev ≥ 0.5, CER ≤ D4 + 0.02, Devanagari ≥ 90 %) | PASS |

\* D6 measured on the full D9 set; D8 is measured on the held-out half.

**Reading (fixed in advance):**
- **D8 SUCCESS = 1 + 2 + 3 + 4.**
- **"Shortcut broken within CV" = 2 + 3 pass.** The model then tells the language from the speech when the channel is the same. That is diagnostic even if Svarah (1) still fails. In that case → D8b (augmentation) addresses unseen channels.
- If **2 fails** (CV Hindi still written in Latin): the model is using something other than the channel, e.g. read-prompt style or accent → rethink the approach.
- Also reported: reversal penalties on CV-Hindi test / CV-English dev / Svarah, CER and accuracy on all sets, the Hinglish comparison, and the u1000/u2000/u3000 trajectory.

## Cost
- **D8a:**
  - no download; ~130 MB of new index and audio on D: (CV Hindi is already packed);
  - ~40 min training;
  - ~2.5–3 h evaluation. Svarah dominates; it could be limited to u3000 to save ~2/3 of that, if you prefer.
- **D8b:** code change + MUSAN extraction (disk), then the same run cost.

## Decisions requested
1. Approve the **D8a design** (data change, CV Hindi speaker split, criteria above), so I can prepare its manifest, config diff and verification for review. Nothing will be trained before a separate go-ahead.
2. Evaluation scope: all three updates (as D6), or u3000 only?
3. Note for later: D8b needs disk space for MUSAN and a code change.

---
## D8a prepared artifacts (owner chose D8a alone, 2026-12-10). NOT published, NOT trained

**Data dry run** (`scripts/d8a_prepare.py`, output `data/d8a/summary.json`; seed 20261210):

| | Value |
|---|---|
| Hindi removed | 1,073 clips / 1.770 h (Kathbath 0.957 h, Shrutilipi 0.813 h), ~46 % from each of the 73 speaker/series groups; all 73 groups kept |
| CV Hindi → train | 1,288 clips / 1.778 h / 174 speakers |
| CV Hindi → test (`v1_cv27_hi_test`) | 1,396 clips / 2.026 h / 178 speakers |
| CV Hindi train/test checks | 0 shared speakers; 1 test clip whose sentence also occurs in train was dropped, giving 0 shared sentences |
| Hours en / hi / hi-en: D6 → D8a | 3.802 / 3.991 / 1.711 → **3.802 / 3.999 / 1.711** |
| D8a by source | NPTEL 1.971, CV-en 1.831, **CV-hi 1.778**, Kathbath 1.255, Shrutilipi 0.966, MUCS 1.711 (9.511 h, 6,005 items) |
| English and Hinglish items | identical to D6 |
| Svarah items, duplicate ids | 0, 0 |
| Trainer CTC-feasibility drops | 6, the same as D6 (4 NPTEL, 2 MUCS) → **9.507 h trained** |

- CV Hindi audio is already packed (`v1_cv27_hi_probe`, soxr HQ, D9). `--publish` only writes the index files `v1_d8a_train` and `v1_cv27_hi_test`. No new audio is written, and nothing is downloaded.
- Gender caveat: CV Hindi is mostly male or unknown (female 0.10 h in train).

**Config** `configs/rc_d8a_cvhi.yaml`: diff vs D6 = `out_dir`, `train` only.

**Evaluation** `scripts/rc_d8a_eval.py`:
- Read-only; same metric code as D6.
- Scores D8a, D6 and D4 on Svarah, CV-Hindi test, CV-English dev and `v1_val_clean`.
- Applies the pre-registered criteria 1, 1b, 2, 3 and 4.

**Hashes:**

| File | sha256 |
|---|---|
| `configs/rc_d8a_cvhi.yaml` | 7aeeff9b613acc9577ced59f7234525384e6e5a4feb4996551d36447ea34836f |
| `data/d8a/d8a_train_manifest.jsonl` | 45309b744f40c124a90a60573e82290e4ef6f72ab48099a5ac964f32972aa782 |
| `data/d8a/cv_hi_test.jsonl` | eb14f58d3d141cdb42f6b9210ffff1e76bd22b2a1e80ae9a324a3c8747953720 |
| `scripts/rc_d8a_eval.py` | 4f72b8c1fcdfcbf2c128a57b9ba3304ded194b4896d696ec23f80319e511fdee |
| `scripts/d8a_prepare.py` | 8aaf29e4b18c858075c0fc52526eefd4229d95a6f6ae073c442338ae2ddaaebd |
