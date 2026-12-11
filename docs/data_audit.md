# Data Audit: Reduced Pilot (Hindi, English, Hinglish)

**Date:** 2026-12-03 · **Split version:** v2 · **Frozen test checksum:** `eacb191aaa5712b10249a931a470b509838d7f2da9c19e3ff5c969903ba23c61`
**Status:** ready for Phase 4 baseline training, pending owner approval.

Every number below was produced by the scripts named in §9 from the files on disk. Raw downloads are never modified.

---

## 1. Summary

| | Train | Validation | Test |
|---|---|---|---|
| **English** | 5.53 h · 3,691 clips · 7 shows | 1.27 h · 769 clips · 5 shows | 1.34 h · 800 clips · 7 shows |
| **Hindi** | 1.26 h · 687 clips · 1 news file | 1.00 h · 511 clips · 1 news file | 2.00 h · 1,059 clips · 1 news file |
| **Hinglish** | 2.76 h · 1,547 clips · 17 speakers | 1.07 h · 652 clips · 6 speakers | 5.65 h · 3,133 clips · 30 speakers (official test) |
| **Total** | **9.55 h** | **3.34 h** | **8.99 h** |

- **Leakage:** 0 shared speakers / shows / files, 0 shared audio, and 0 shared long sentences between training and any held-out set (§5).
- **Audio:** 14,311 clips downloaded, **0 broken**. All 16 kHz mono 16-bit.
- **Main limitation:** very little training data (9.6 h against about 60 h originally planned), because of the slow network. Hindi has only 1.3 h.

---

## 2. Sources and licences

| Language | Dataset | Version (commit) | Licence | Files used |
|---|---|---|---|---|
| English | MLCommons People's Speech, `clean` | `f10597c5` | CC-BY (per source CC-BY 2.0–4.0) | train ← official `test-00001` (full); val ← `validation-00003` (8 of 38 blocks); test ← `test-00008` (15 of 39 blocks) |
| Hindi | AI4Bharat Shrutilipi, `hindi` (gated) | `f4beb2f2` | CC-BY-4.0 | train ← `train-00001` (7 blocks); val ← `train-00029` (7 blocks); test ← `train-00112` (13 blocks) |
| Hinglish | MUCS 2021 (`dianavdavidson/MUCS-Hinglish`) | `3c66ee12` | CC-BY-4.0 | train/val ← `train-00000` (full); test ← official `test-00000/00001` (full) |

- **Attribution is required** for all three datasets.
- Full files were verified against Hugging Face SHA-256.
- **Partial files ("blocks") were taken evenly across each file.** The exact blocks and original row numbers are recorded in `<file>.SUBSET.json` next to each file.

### Owner decisions that shaped this split (2026-12-02)
1. **Reduced pilot.** About 2 h test and 1 h validation per language, and about 1 h of Hindi training. Reason: the network was at about 25–40 KB/s.
2. **English training uses the official test file `test-00001`.** Our English test comes from a different file (`test-00008`).
3. **English validation and test use only shows that never occur in English training** (split v2). In v1, 2.4 h of English training was lost to show-level leakage removal.
4. **Rejected: splitting the Hindi test file into train and test.** It is one radio-news file (same newsreaders, repeated headlines), so it would leak.
5. **v1 split (checksum `6c688275…`) was replaced before any evaluation on it.** It is kept in `experiments/phase2_logs/`.

---

## 3. How the split was made

| Language | Unit kept together | Rule |
|---|---|---|
| English | **show / series** (e.g. both "Healthy Pets" episodes = one show, same host) | val/test only from shows absent from training; at most 20 min per show in test |
| Hindi | **file (shard)** | test, val and train from three different files; no speaker IDs exist |
| Hinglish | **speaker** | test = official MUCS test (30 speakers); val = whole training speakers; test speakers never in train |

### Filters
- **All sets:** undecodable audio, empty text, clips under 0.5 s, near-silent audio (below −55 dBFS).
- **Training only:** clips over 20 s (validation/test allow up to 60 s), and a speaking rate outside 0.3–6 words/s.

| Removed | English | Hindi | Hinglish |
|---|---|---|---|
| Near-silent | 7 (train) | 0 | 2 train + 3 test |
| Too long | 84 (train) | 5 (train) | 13 (train) |
| Too short | 0 | 1 (val) | 0 |
| Speaking rate (train only) | 96 (2 min) | 0 | 0 |
| Train clips repeating a held-out sentence | 0 | 8 | 83 |

---

## 4. Audio quality (all downloaded clips)

| | English | Hindi | Hinglish |
|---|---|---|---|
| Clips / hours | 6,178 / 9.89 h | 2,700 / 5.13 h | 5,433 / 9.70 h |
| Format | FLAC 16 kHz mono 16-bit | FLAC 16 kHz mono 16-bit | WAV 16 kHz mono 16-bit |
| Broken | 0 | 0 | 0 |
| Clip length (median, 95th %) | 4.3 s, 15.5 s | 6.4 s, 12.4 s | 5.6 s, 12.6 s |
| Loudness median | −30.8 dBFS | −17.7 dBFS | −18.5 dBFS |
| Quiet (below −40 dBFS) | **751 (12%)** | 0 | 5 |
| Clipping (>0.1% samples at full scale) | 0 | **370 (14%)** | 0 |
| Exact duplicate audio | 0 | 0 | 0 |

**What this means**
- **English is much quieter** and varies more (public-meeting and radio recordings), so loudness augmentation is planned for Phase 6.
- **14% of Hindi clips have some clipping** (loud All India Radio broadcasts). They are kept, because this is realistic broadcast audio. Per-clip error analysis in Phase 4 will show whether it hurts.

---

## 5. Leakage checks (final split, independent re-check)

| | Shared speakers / shows / files | Identical audio | Identical long sentences (25+ chars) |
|---|---|---|---|
| Train ↔ Validation | 0 | 0 | 0 |
| Train ↔ Test | 0 | 0 | 0 |
| Validation ↔ Test | 0 | 0 | 30 |

- The 30 validation/test sentences are course boilerplate spoken by **different speakers**, e.g. "spoken tutorial project talktoa teacher project का हिस्सा है". Neither set is trained on, so this is **not** training leakage. It may make validation slightly optimistic for Hinglish.
- **Hindi has no speaker IDs.** The same All India Radio newsreader could appear in different files. This **can't be measured** and is a known limitation, so Hindi test scores may be slightly optimistic.

---

## 6. Transcript quality

| Check | Result | Action |
|---|---|---|
| Speaking-rate outliers (possible audio/text mismatch) | English train 6.3% outside 0.5–5 w/s, mostly ~1.5 s clips; Hindi 0%; Hinglish 0.5% | 96 English training clips outside 0.3–6 w/s removed (training only) |
| **English number style** | All three English files mostly **spell numbers out**: digits in only 1.3–2.9% of clips, number words in 13–18% | No conflict. The Phase 1 concern (train words vs test digits) does not affect this pilot |
| **Hinglish script mixing** | 26% of Hinglish words are in Latin script. The same English word appears in both scripts: "click" 673× vs "क्लिक" 310×, "file" 213× vs "फाइल" 134× (14–39% in Devanagari) | Scores will count correct-but-other-script words as errors. **A transliteration-tolerant score is needed** (Phase 4 harness) |
| Mixed script inside one word | 164 Hinglish words, e.g. "popअप", "लिएbrowse" | Kept (label noise, small) |
| Broken Devanagari | Hindi: 6 words, e.g. "उत्सााहित" (double vowel sign), "ँके" (starts with a mark); typo "नटवर्क" 0× in this split | Negligible, kept |
| Code symbols removed by cleanup | 5.4% of Hinglish clips contain `* + _ @ $ / = #`, e.g. "c + +", "while _ loop" | Symbols are removed in scoring and training text; noted for code-heavy speech |
| Characters in val/test never seen in training | English 0, Hindi 0, Hinglish 19 of 227,644 (ऍ, ऱ) | Negligible |
| Training character inventory | 99 distinct characters (single-character mode) | Tokenizer built from training text only |

**Not done:** no human listening review. Automatic checks can't hear a wrong label. **Recommendation:** a native speaker listens to 20 random clips per language per set (about 1 hour of work).

---

## 7. Risks and limitations

| Risk | Effect | Mitigation |
|---|---|---|
| **Very little training data** (Hindi 1.3 h, Hinglish 2.8 h, English 5.5 h) | Low accuracy in the pilot, especially Hindi | Add training files when the network allows; test set stays frozen |
| Hindi from one radio-news domain, no speaker IDs | Optimistic Hindi scores; weak on conversation | Document; add other Hindi sources in Stage B |
| Hindi split by file only | Possible newsreader overlap across files | Documented; can't be measured |
| English test is small (1.34 h, 7 shows) | Wider confidence intervals | Report intervals; enlarge when data is added |
| Hinglish script mixing | Raw WER overstates errors | Transliteration-tolerant score |
| Domains: tutorials, radio news, US public meetings | Weak on everyday Indian conversation and Indian-accented English | Add conversational data in later stages |

---

## 8. Approval needed before Phase 4
1. Approve this split (v2, test checksum `eacb191a…`) as the frozen pilot test set.
2. Optional: arrange the 20-clips-per-language listening review.
3. Optional: about 1 hour of faster network, for GPU PyTorch and more training data.

---

## 9. Reproduce
```
.venv/Scripts/python scripts/phase2_fetch_subset.py <source> <file> <hours>   # downloads (see configs/data.yaml pilot.subsets)
.venv/Scripts/python scripts/phase2_build_manifest.py <source>               # per-clip measurements
.venv/Scripts/python scripts/phase2_make_splits.py                           # split, filters, leakage, freeze
.venv/Scripts/python scripts/phase2_audit_stats.py                           # statistics
```
- Detailed outputs: `data/splits/split_summary.json`, `experiments/phase2_audit/audit_stats.json`, `experiments/phase2_audit/quality_checks_v2.txt`.
- Seed 1234 throughout.
