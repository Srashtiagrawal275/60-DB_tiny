# D7 results: English on other recording sources (read-only, 2026-12-09)

**Question:** is the model's English tied to the NPTEL recording source? In E2, D4, E5 and E6, every English training clip is an NPTEL lecture.

**Answer: yes, strongly.** On English from the two recording sources the models never trained on, all three models stop writing English and write Devanagari babble instead. The models do not recognise English as English; they recognise **NPTEL audio** and then emit English letters.

## Method

- **Script:** `scripts/rc_d7_english_sources.py` (no training, no selection). Output: `experiments/rootcause/d7_english_sources.json`.
- **Clips:** 400 English clips of 2–15 s per source, fixed seed:

  | Source | From | Status |
  |---|---|---|
  | NPTEL | v1_val_clean, held-out courses | trained source |
  | People's Speech | v1_val | never trained on |
  | Svarah | fixed 400-clip sample of the frozen test set v1_test_svarah | diagnostic only |

- **Checkpoints:**
  - D4 u3000 (9.5 h, lr 1e-4)
  - E2 u3000 (9.5 h, lr 2.5e-4)
  - E6 u7000 (293 h pool with 132 h of NPTEL English, lr 2.5e-4)
- **Rule, written into the script before running:**
  - **Source shortcut SUPPORTED** if the Latin share on speech frames is ≥ 80 % on NPTEL and ≤ 50 % on **both** unseen sources.
  - **REFUTED** if it is ≥ 80 % on both unseen sources.
  - **MIXED** otherwise.

## Results

| Model | Source | Latin share, speech frames | Hypotheses mostly Latin | CER | Own > other | Reversal penalty |
|---|---|---|---|---|---|---|
| D4 u3000 | NPTEL | **90.7 %** | 100 % | 0.707 | 53.7 % | 0.01 |
| | People's Speech | **7.4 %** | 0.2 % | 0.880 | (47.5 %)* | * |
| | Svarah | **4.1 %** | 2.0 % | 0.862 | 58.2 % | 0.21 |
| E2 u3000 | NPTEL | 70.8 % | 99.5 % | 0.726 | 52.1 % | 0.01 |
| | People's Speech | 1.9 % | 0.5 % | 0.888 | (52.0 %)* | * |
| | Svarah | 5.8 % | 17.8 % | 0.860 | 52.0 % | 0.15 |
| E6 u7000 | NPTEL | 77.0 % | 94.5 % | 0.745 | 52.4 % | 0.02 |
| | People's Speech | 3.9 % | 0.0 % | 0.889 | (50.5 %)* | * |
| | Svarah | 5.0 % | 0.8 % | 0.891 | 55.5 % | −0.03 |

\* Some People's Speech transcripts are CTC-infeasible for their audio, so their loss is infinite. That makes the People's Speech loss averages and reversal penalties unusable, and own > other is only approximate. The script-decision columns are not affected.

**Examples (D4 u3000):**

| Source | Reference | Model output |
|---|---|---|
| NPTEL | "hello everyone welcome to the course on computer aided drug design" | `so e ae  o ee  en i e` |
| People's Speech | "there's only one place in my work where i function as an agent of the …" | `उ क के का  का का क काका का कके का …` |
| Svarah | "there is a gradual shift in the mentality" | `s क का  कसे से क क का काे की` |

**Verdict under the rule:**
- **D4: SUPPORTED.**
- **E2 and E6: MIXED**, only because their NPTEL Latin share (70.8 % and 77.0 %) falls below the 80 % NPTEL threshold.

The unseen-source half of the rule is met by a wide margin in all three models: 1.9–7.4 % Latin on unseen English speech. That includes the 293 h model (E6), which saw 132 h of NPTEL English.

## What this establishes

1. The models' "English" is a **recording-source detector** (NPTEL → English letter prior), not English recognition. English speech from any other microphone or channel is treated as Hindi.
2. **More data of the same kind does not fix it.** E6 (293 h) behaves the same as the 9.5 h models.
3. The **361 h full-training pool** (`v1_clean_pool_hi143_v2`) also has English only from NPTEL (132 h). Training on it as it stands would very likely carry the same shortcut into the full model.
4. Together with D4 Q2: within NPTEL, the models also do not track word content (own > other is at chance, reversal penalty about 0). So English currently has **neither** source-independent language recognition **nor** content recognition.

## What remains unknown

- Whether adding a second English source (D6) makes the model actually learn English sounds, or only weakens the source shortcut. Spelling difficulty (explanation b) and NPTEL-specific difficulty (explanation c) are still possible contributors.
- Hindi's two sources (Kathbath, Shrutilipi) and its D4 listening result suggest that source diversity matters, but this is not proven.

## Next: D6 (needs approval and a data decision)

D6 needs a second, non-NPTEL English **training** source. The available options each have a constraint:

| Option | Constraint |
|---|---|
| Svarah | The frozen English test set; training on it would contaminate the benchmark |
| People's Speech | You rated it noisy/poor earlier, and some of its transcripts are infeasible for their audio |
| A new download | e.g. another Indian-accented English corpus; needs your choice and download time |

No training has been started.
