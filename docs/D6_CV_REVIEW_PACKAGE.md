# D6-CV review package: packing proposal, config diff, Svarah evaluation (2026-12-09)

**Approved so far (owner):** the D6 data selection and transcript handling in `docs/D6_CV_MANIFEST_PROPOSAL.md`.

**Not approved:** packing, the config, and training. Nothing below has been run beyond a dry run, a read-only verification, and a 15-clip smoke test that did not touch Svarah.

## 1. Packed-audio proposal (`scripts/d6_cv_pack.py`, NOT executed)

The dry run (`data/d6_cv/pack_plan.json`) decoded all 1,949 clips and wrote **nothing** to `packed/`; the directory listing before and after is identical.

**Clips and size:**
- 1,549 training clips + 400 monitoring clips.
- 2.300 h; **265 MB** of PCM. D: has 6.0 GB free.
- All sources are 48 kHz MP3s.
- **0 length mismatches** vs the proposal manifest.

**Files `--execute` would create** (new only; it refuses to overwrite):

| File | Contents |
|---|---|
| `v1_cv27_india_v2.pcm/.jsonl/.meta.json` | The Common Voice audio: 16 kHz int16 mono |
| `v1_d6_cv_train.jsonl/.meta.json` | Index-only D6 training set: the 4,241 D4 items **unchanged** (they still point at `v1_e2_train_clean.pcm`, same offsets) + 1,549 Common Voice items |
| `v1_cv27_india_dev.jsonl/.meta.json` | Index-only Common Voice monitoring set |

**Safety:** the sha256 of `v1_e2_train_clean.pcm/.jsonl` is recorded before and verified after.

**Audio conversion:** identical to the existing packing pipeline (`phase3_pack_audio.py`): decode, average to mono, **soxr HQ** resample, int16.
- **Open item:** `soxr` is not installed in the local venvs.
- Option (a), recommended: approve `pip install soxr` (a small download), so the conversion matches how the other sources were packed.
- Option (b): approve `--resampler torchaudio`, a different resampler from the other sources.

**Approval needed:** packing, and the resampler choice (a) or (b).

## 2. D6 configuration (`configs/rc_d6_cv_english.yaml`)

Created by copying `configs/rc_d4_lr1e-4.yaml` and changing two lines:

```diff
-out_dir: experiments/rootcause/d4_lr1e-4
-train: v1_e2_train_clean
+out_dir: experiments/rootcause/d6_cv_english
+train: v1_d6_cv_train
```

- **Unchanged:** architecture, learning rate, warmup, schedule, epochs, batch, augmentation, AMP, seed, validation sets, eval cadence, milestones and caps.
- The Common Voice monitoring set is **not** added to the config. That keeps run-time evaluation identical to D4; the set is scored afterwards, read-only.
- The config cannot start early, because `v1_d6_cv_train` does not exist until packing.

## 3. Verification that the only change is the English source (`scripts/d6_verify_diff.py`)

Result in `data/d6_cv/verify_diff.json`: **VERDICT = ONLY INTENDED CHANGE**.

| Check | Result |
|---|---|
| Config keys differing (parsed YAML) | only `train`, `out_dir` |
| D4 items kept in D6 that differ in any field | 0 of 4,241 |
| Items removed | 862, all NPTEL, exactly `removed_nptel.jsonl` |
| Items added | 1,549, all `en` / `en_cv27_india` |
| Hours by language D4 → D6 | en 3.802 → 3.802, hi 3.991 → 3.991, hi-en 1.711 → 1.711 |
| Transcript changes beyond plain tn-v1 | 12, all documented: 1 owner correction (#4 "anyone" → "anybody"), 11 curly apostrophes ("haven’t" → "haven't") |

After packing, `--packed` re-runs the same checks on the real `v1_d6_cv_train`.

## 4. Read-only Svarah evaluation (`scripts/rc_d6_svarah_eval.py`)

**Scope:** the complete `v1_test_svarah` (no sampling), D6 vs D4 at the **same fixed update (u3000)**.

**Secondary sets:**
- `v1_val_clean`: NPTEL en, hi and hi-en. Checks that English doesn't regress and that listening is unchanged per language.
- `v1_cv27_india_dev`: Common Voice monitoring only.

**Read-only guarantees:**
- Audio is opened read-only (memmap mode r).
- sha256 of every Svarah file is recorded before and verified after.
- The models run under `no_grad`; no optimizer and no checkpoint writes.
- It refuses any checkpoint whose config trains on Svarah.
- It refuses to overwrite earlier results.
- The checkpoint is fixed in advance; Svarah is never used to choose it.

**Metrics** (as in D7): CER, WER, % hypotheses mostly Latin, Latin share on speech/non-speech frames, own-vs-other win rate, reversal penalty.

**Pre-registered criteria:**
- **PRIMARY PASS:** D6 on Svarah has speech-frame Latin share ≥ 80 % **and** hypotheses mostly Latin ≥ 80 %. D4 reference: 4.1 % / 2.0 %.
- **Secondary:**
  - Svarah own > other ≥ 60 % and reversal penalty ≥ 0.2;
  - Svarah CER vs D4;
  - NPTEL en CER ≤ D4 + 0.02;
  - hi and hi-en: own > other within 5 points and reversal within 0.1 of D4.

**Smoke test:** D4, `v1_val_clean`, 5 clips per language, `--limit` mode, output tagged `_SMOKE`. It ran correctly and **did not read Svarah**.

## Decisions requested

1. Approve packing, with resampler (a) soxr (recommended; requires `pip install soxr`) or (b) torchaudio.
2. Approve the config `configs/rc_d6_cv_english.yaml`.
3. Approve the evaluation script and criteria.
4. Training: separately, after 1–3.

---
## Revision 2 (owner request 2026-12-09): resampler identification, complete diff, Svarah-free dry run

### R1. What resampler did D4's audio use? **None.**

| D4 source | Packed by | Source sample rate (manifest `sr`) | Resampled? |
|---|---|---|---|
| en_nptel (1,769 clips, via `v1_en_nptel_3h`) | `scripts/v1_nptel_more.py` | 16 kHz (113,347 of 113,348 rows; 1 row without `sr`) | no |
| hi_kathbath (1,425, via `v1_train`) | `scripts/phase3_pack_audio.py` | 16 kHz (all 46,161) | no |
| hi_shrutilipi_v1 (963, via `v1_train`) | same | 16 kHz (all 18,744) | no |
| hien_mucs_v1 (946, via `v1_train`) | same | 16 kHz (all 52,825) | no |

- Both packing scripts call `soxr.resample(..., quality="HQ")` **only if** `sr != 16000`. `phase3_pack_audio.py` states: "all current sources are already 16 kHz".
- So **no D4 training clip was ever resampled**. The soxr branch has never run on D4 data.
- Common Voice is 48 kHz MP3, so **any** choice adds a resampling step that D4 never had. No option can "match D4" exactly.
- **Options:**
  - **(a) soxr HQ:** the method the project's packing code specifies for non-16 kHz audio. Needs `pip install soxr` (approval).
  - **(b) torchaudio:** already installed; this is what the Common Voice quality scores and the review WAVs used.
- Either way, the decoded audio is mean-to-mono and clip(round(x·32767)) to int16, exactly like D4.
- Recommendation: (a), for consistency with the documented pipeline. It is a small one-off install.
- The packing proposal itself (§1) is unchanged.

### R2. Complete D4-vs-D6 configuration diff

Full key-by-key table: `data/d6_cv/config_diff_full.md`.
- Both configs have 35 keys; **2 differ**: `out_dir`, `train`.
- Every other key is identical: model_family/preset, val, extra_eval_sets, tokenizer, rnnt/ctc weights, lr, weight_decay, epochs, schedule_epochs, sortagrad, batch_seconds, grad_accum, warmup, speed_perturb, spec_augment, max_train_seconds, eval/diag/milestone settings, threads, cuda, amp, max_minutes, seed.

**Implicit factors (not config keys):**

| Factor | D4 | D6 |
|---|---|---|
| Code, model and tokenizer files changed since the D4 run | – | **none** (no file under `src/`, `configs/model*.yaml`, `configs/data.yaml`, `tokenizers/cp_test4_v1.json` is newer than D4's first checkpoint) |
| Model preset (from D4 `run_meta.json`) | d256, 4 heads, ff1024, 12 layers, chunk 8/8, 19,633,866 params | same preset, same seed → same initial weights |
| Items in the training set | 5,103 | 5,790 |
| Removed by the trainer's CTC-feasibility filter (`src/training/train.py:172-177`) | 11 (9 NPTEL, 2 MUCS) | 6 (4 NPTEL, 2 MUCS) |
| **Clips actually trained** | **5,092 / 9.497 h** (matches D4 `run_meta.json`) | **5,784 / 9.500 h** |
| Removed by the 0.5–20 s length filter | 0 | 0 |

- D6 has 687 more clips at the same hours, because Common Voice clips are short (median 3.9 s).
- Batches are formed by audio seconds (`batch_seconds 144`), so updates per pass are about the same. The batch order necessarily differs because the data differs.

### R3. Evaluation script dry run (Svarah not opened, read or evaluated)

`python scripts/rc_d6_svarah_eval.py --dry_run` → `data/d6_cv/svarah_eval_dry_run.json`

**What the dry run does:**
- Svarah files are only `stat()`-ed (size and modification time), before and after. They are **never opened**.
- The complete scoring path runs on a stand-in: `v1_val_clean`, 3 clips per language, with the D4 u3000 checkpoint.
- The stand-in files' sha256 is verified unchanged.

**Result:**
- Svarah `.jsonl/.pcm/.meta.json` stat identical before and after → **svarah_untouched: true**.
- Stand-in sha256 unchanged: true.
- D4 u3000 checkpoint present. The D6 checkpoint is not present (expected, since there is no training).
- The Common Voice monitoring set is not packed yet (expected).
- All metrics were computed on the stand-in: CER, WER, Latin shares, own-vs-other, reversal.

**Pass rule (unchanged, pre-registered):** see §4.
- PRIMARY: D6 on the full Svarah set at u3000 has speech-frame Latin share ≥ 80 % **and** hypotheses mostly Latin ≥ 80 %.
- Secondary checks as listed in §4.

### Approvals requested (nothing executed)

1. Resampler: (a) install soxr, or (b) torchaudio. Then packing.
2. Config `configs/rc_d6_cv_english.yaml`.
3. Evaluation script and pass rule.
4. D6 training: separately.

---
## Final artifacts after approved packing (2026-12-09). TRAINING NOT STARTED

**Approved and done:**
- soxr 1.2.0 installed in `.venv310gpu`.
- Packed with soxr HQ (`data/d6_cv/pack_done.json`).

**Packing report:**
- 1,949 Common Voice clips: 1,549 train + 400 monitoring.
- 2.2999 h; 264,953,856 B PCM; 0 length mismatches.
- D4 source `v1_e2_train_clean.pcm/.jsonl` sha256 is identical before and after packing.
- The `.jsonl` hash also equals the D4 pre-run record.

**Post-pack verification:**
- `d6_verify_diff.py --packed`: VERDICT **ONLY INTENDED CHANGE**.
- 25 random Common Voice clips per set re-decoded: **bit-exact**.
- 25 random base clips: audio identical to D4.

**Sets:**
- `v1_d6_cv_train`: 5,790 items, 9.504 h.
- `v1_cv27_india_dev`: 400 items, 0.469 h.

**Evaluation script:**
- Character and word accuracy added, reported D6 vs D4 for every set (not a pass condition).
- Dry run repeated: Svarah untouched, stand-in sha256 unchanged.

**Key hashes** (full list: `experiments/rootcause/d6_provenance/sha256_pre_run.txt`):

| Artifact | sha256 |
|---|---|
| `configs/rc_d6_cv_english.yaml` | 42e616056af07b541140c62da4edfcc9f97c456e5eda88082b37146a748a5648 |
| `packed/v1_d6_cv_train.jsonl` (manifest) | 8e36ef8d34d5c4f686bc4d8061091ec55173469d16a973a57e415a416a521ef8 |
| `packed/v1_cv27_india_v2.pcm` (audio) | 6cf3d9219973815654be8a1f9d0cb2f6e26f435e38acbd30dcc41a775decba31 |
| `scripts/rc_d6_svarah_eval.py` | 6c9e63d8ee0671a0e46c12eacd0d52652aa55ded567a54ef62ff89a61fcdc56a |
| `src/training/train.py` | d7f15046…77dd, identical to the D4 pre-run record |
| `tokenizers/cp_test4_v1.json` | 31b9e2af…38c7, identical to the D4 pre-run record |

---
## Revision 3: Hindi retention gate + trajectory (owner-approved 2026-12-09; NO training)

**Evaluation script v2** (`scripts/rc_d6_svarah_eval.py`, sha256 `43b610368f92e5524602acefa98185f891026de92a756cf1483408b3618e2d9b`):
- The v1 script, hash 6c9e63d8…, is kept at `experiments/rootcause/d6_provenance/rc_d6_svarah_eval_v1_6c9e63d8.py`.
- D6 and D4 are scored at **u1000, u2000 and u3000**, fixed in advance. The decision point is u3000.
- **Hindi gate** (all 675 Kathbath clips of `v1_val_clean`, D6 vs D4 at the same update) — all must hold:
  - own>other ≥ 75 % and ≥ D4 − 5;
  - reversal penalty ≥ 0.5 and ≥ D4 − 0.1;
  - CER ≤ D4 + 0.02 (character and word accuracy reported);
  - Devanagari share on speech frames ≥ 90 %.
- Hinglish: same comparisons, reported only.
- **HINDI_RETAINED_AT_DECISION** = gate PASS at u3000.
- **HINDI_PRESERVED_THROUGHOUT** = retained at u3000, **and** the D4-relative checks pass at every update, **and** D6 Hindi never drops between consecutive updates (by > 5 pts own>other or > 0.1 reversal).
- **D6 SUCCESS** = Svarah PRIMARY PASS at u3000 **and** HINDI_RETAINED_AT_DECISION.
- Dry run (Svarah only stat()-ed): Svarah untouched, stand-in unchanged, gate self-test (D4 vs itself) relative-PASS.

**Calibration check (D4 baseline, full `v1_val_clean` Hindi, 675 clips; validation data, not Svarah):**

| D4 | own>other | reversal | CER | char acc | Devanagari (speech) |
|---|---|---|---|---|---|
| u1000 | 56.3 % | 0.18 | 1.000 | 0.0 % | 96.1 % |
| u2000 | 63.7 % | 0.50 | 0.749 | 25.1 % | 96.4 % |
| u3000 | **86.5 %** | **0.78** | **0.712** | **28.8 %** | **94.9 %** |

- D4 passes every absolute threshold at u3000, so the gate is calibrated.
- The 89.3 % Devanagari seen in the dry run came from only 3 clips.
- D4 Hindi is still **rising** at u3000; it learns Hindi between u2000 and u3000. The trajectory therefore shows whether D6 follows the same learning curve. It cannot show preservation beyond u3000, because D4 and D6 both stop at about 3,000 updates.

Baseline files: `experiments/rootcause/d6_svarah_eval_u{1000,2000,3000}_D4_BASELINE_valclean.json`.
