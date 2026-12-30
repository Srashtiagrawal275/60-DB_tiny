import json
from pathlib import Path
p=Path('reports/model2_v5_pilot250')
read=lambda name:json.loads((p/name).read_text())
r=read('reconciled.json');e=read('evaluation.json');i=read('india_diagnostic.json')
r.update(decision='PASS',scope='bounded stability and continuity only',full_training_authorized=False,validation=e,indian_english_warning=i,checkpoint='kaggle/model2_v5_p250_u036450.ckpt',kaggle='https://www.kaggle.com/code/srashtiagrawal0810/stt60db-v5-pilot250/versions/1',memory_units='MiB',memory_columns=['allocated','reserved','peak_allocated','peak_reserved'],source_evidence=['pilot.jsonl','rnnt_only.json','kaggle/pilot.jsonl','kaggle/stt60db-v5-pilot250.log'],checks={k:'PASS' for k in ['policy_A','unicode_14','250_updates','rank_sync','accumulation','amp','sample_integrity','checkpoint_save','checkpoint_restore','eden','rnnt_only_separate_test','memory','validation_reporting']})
assert r['complete']['updates']==250 and all(e['final'][k]['clips']==n for k,n in [('Hindi',584),('Hinglish',540),('Indian English',400)])
(p/'results.json').write_text(json.dumps(r,indent=2))
progress='\n'.join(f"|{d['first']}–{d['last']}|{d['loss']:.5f}|{d['rnnt']:.5f}|{d['ctc']:.5f}|{d['grad_norm']:.4f}|{d['duration']:.3f}|" for d in r['progress'])
def scores(mode):
 def fmt(z):return f"{z['cer']:.3f} / {z['wer']:.3f}"
 def delta(z):return f"{z['cer']:+.3f} / {z['wer']:+.3f}"
 return '\n'.join(f"|{k}|{d['clips']}|{fmt(e['baseline'][k][mode])}|{fmt(d[mode])}|{delta(e['delta_pp'][k][mode])}|" for k,d in e['final'].items())
doc="""# Model 2 V5 · 250-update pilot

**PASS for the bounded stability and continuity checks. Full training remains on hold.** The [private Kaggle run](https://www.kaggle.com/code/srashtiagrawal0810/stt60db-v5-pilot250/versions/1) stopped at 36,450 after exactly 250 successful updates. Indian English WER increased by 1.659 percentage points. The pooled decrease does not establish generalization or justify promoting the pilot checkpoint.

[Results JSON](../reports/model2_v5_pilot250/results.json) · [Every update](../reports/model2_v5_pilot250/kaggle/pilot.jsonl) · [Checkpoint](../reports/model2_v5_pilot250/kaggle/model2_v5_p250_u036450.ckpt) · [Kaggle console](../reports/model2_v5_pilot250/kaggle/stt60db-v5-pilot250.log)

## Approved settings and input integrity

The unchanged [Q2 configuration](../configs/model2_v5_q2.yaml) pins a two-update qualification and a 96-example index. The explicit 250-update request superseded that test length. The [pilot planner](../scripts/v5_p250_preflight.py) extended the same seeded language interleave from 32 to 4,000 clips per language, preserving the original 96 IDs as the exact prefix. This changed only the qualification sample extent and the requested test checkpoints/evaluation. All batches kept the 5.5–6 s range, 12 clips per microbatch, four microbatches per update, two per GPU. Global seed 36,200 plus global microbatch index. No replacement. The [pilot selection](../reports/model2_v5_pilot250/pilot.jsonl) contains 12,000 unique training IDs, 18.952474 hours. The other 169,520 were outside the bounded sample and remain in the manifest.

The full manifest retained 181,520 distinct IDs and 314.831212 hours. Its complete duration-bucket plan matched the approved plan hash with each row exactly once. Kaggle reconstructed only selected training audio from the existing private V4 packs at revision 7f0f00dfa351ebb6d64376111121940b2fab3d08. Reconstructed PCM digests plus ordered metadata matched the local selection hash before any update. An initial notebook packaging request returned HTTP 400 before job creation. The smaller package reconstructed the same digest fields remotely. Only version 1 ran. No failed batch was retried or skipped.

|Artifact|SHA-256|
|---|---|
|configs/model2_v5_q2.yaml|34b3e48a1df3b390ae2e79c5fafcc0c9555874702df4e9e193dcef19e54368cf|
|data/manifests/model2_v5_train_manual_filtered.jsonl|0e69bbb1b1a33d3919899ecb3abf6ff0d673a2522b0c7b5bfc92d10b9255e520|
|tokenizers/cp_test4_v1.json|31b9e2af4b8429e2aaa4bc59a144ac6c1c9064f2bf6b87e936877372aab338c7|
|final_u036200.ckpt|5c1d8891b078051c5846a227260419831729efb50cb81c63487736b0f4907c5e|
|u036200_ctx8.ckpt|6cc41297297801ce9b9dd7b70caddfd75a38ce2c6414a12e48784a8cdef56614|
|Pilot selection|dc4c78edcae97e22239343cb7dfad85fea78795c31d41d17c8143c721c03d416|
|model2_v5_p250_u036450.ckpt|d0e17d3f7ac8fd12dad9e0f45bff83e3074954db2ee427aa52b3d20f0ceda497|

Original hashes were verified again after execution. No architecture, original checkpoint, tokenizer, manifest or reference changes. Zipformer2 zf2_c17 retains six two-layer stacks, eight-token predictor context and 101 tokens.

## Gate results

|Check|Status|Evidence|
|---|---|---|
|Policy A|PASS|All 83 ScaledAdam groups checked against the original on CPU-loaded state and GPU migration. Old delta and variance retained in taps 6–7. Taps 0–5 start with zero momentum and per-pair mean trained variance. Recomputed weight RMS, preserved scale statistics.|
|Predictor|PASS|Each of six new tap slices received finite nonzero gradient and changed every update. Minimum slice gradient norm 0.00543, minimum change norm 0.02490. These are slice norms across 1,024 coefficients each.|
|Unicode|PASS|All 14 affected references and all 2,324 evaluation strings round-tripped canonically. No newly introduced token.|
|RNN-T-only|PASS|All 135 exceptions tested separately without updates. The selection happened to contain none. See below.|
|Steps and sampling|PASS|36,201–36,450 inclusive, 1,000 microbatches, 12,000 distinct selected IDs. All index ranges and sample counts independently reconciled.|
|Dual GPU and accumulation|PASS|Two actual Tesla T4s, PyTorch and torchaudio 2.11.0+cu130, NCCL. Loss divided by four before summing rank gradients. Post-reduction gradient hashes and post-step weight hashes, LR, counters and AMP scale agreed on every step.|
|AMP and scheduler|PASS|No nonfinite loss, gradient or parameter flags, skipped steps or scale changes. All 250 Eden rates independently matched the completed-hours formula.|
|Checkpoint|PASS|Temporary restore at 125 followed by 125 more updates. Separate permanent checkpoint at 250 restored on both ranks and loaded strictly for local validation.|
|Memory|PASS|No OOM. Live allocations remained near 336 MiB between updates. Reserved pools plateaued by the midpoint.|
|Validation reporting|PASS|All three target languages and both full validation indexes scored. Indian English regression requires review.|

### Optimizer continuity

ScaledAdam clipping scale 2.0, betas 0.9 and 0.98. Eden base LR 0.045 with batch scale 7,500 and epoch scale 3.5 over 464-hour schedule epochs. Using completed progress gives 0.014508826589878907 at update 36,201 and 0.014424336239338089 at 36,450. Optimizer step 36,186 → 36,311 → 36,436 maintained the inherited 14-step offset. Eden batch 36,199 → 36,324 → 36,449, final epoch 5.90636309544. Hours seen 2,721.675998 → 2,740.628472. AMP scale 65,536 and growth tracker 565 → 690 → 815. Final optimizer state hash beacons are in the two restore records in the trace.

The [worker](../scripts/v5_p250_device.py) saved rank-specific Whiten probabilities and Balancer cutoff histories. Both restores cleared optimizer state and progress, perturbed predictor and scheduler, then checked restored weights, optimizer tensors, counters, scaler and adaptive state. Each microbatch reseeds independently. This tests an in-process resume. No fresh Kaggle session was launched for restart testing. The 125-update diagnostic checkpoint was temporary. The normal save interval remains 250, regular evaluation interval 2,500, with the requested end-of-pilot evaluation.

### Target and Unicode policy

Training reads verified text_norm. CTC uses U plus the number of equal adjacent token pairs as the minimum required frames. All valid RNN-T targets remain intact. The [no-update mask test](../scripts/v5_p250_mask.py) exercised each exception with the actual torchaudio loss. Every row had positive RNN-T loss, nonzero gradient with respect to logits, and no CTC contribution. Minimum per-row gradient norm 0.98444. [Per-ID evidence](../reports/model2_v5_pilot250/rnnt_only.json). This is separate evidence from the online pilot.

The [adapter](../src/text/v5_p250.py) expands only U+0931 to U+0930 U+093C at tokenization, giving [80, 87]. NFC restores ऱ. Exact prefix and suffix token checks passed on all 14, including 13 औऱ and one अतिऱिक्त. Other Devanagari code points retain their original encoding. Punctuation and boundary probes round-tripped at the Unicode level. The original ASR vocabulary still cannot encode arbitrary punctuation. No new punctuation handling, spelling substitutions or reference edits. [Affected IDs and baseline](../reports/model2_v5_pilot250/unicode.json).

## Training progression

Means over 25 updates. Combined loss is RNN-T plus 0.3 × CTC. Gradient L2 is unscaled and measured before optimizer clipping.

|Pilot steps|Combined|RNN-T|CTC|Gradient L2|Seconds/update|
|---|---:|---:|---:|---:|---:|
PROGRESS

Overall mean loss 0.58241, range 0.44409–0.74336. Gradient L2 range 1.441–2.726. Mean 272.916 seconds of real audio per update, median update duration 1.469 s. Recorded update time totals 382.75 s excluding data preparation, restore work and evaluation.

|GPU|Before allocated / reserved MiB|Peak allocated / reserved MiB|Final allocated MiB|Mean sampled utilization|
|---|---:|---:|---:|---:|
|T4 0|187.87 / 268|1691.82 / 5336|335.42|5.92%|
|T4 1|187.87 / 268|1717.14 / 5658|336.16|12.96%|

Utilization is 25 end-of-step nvidia-smi snapshots per GPU taken after synchronization. These samples can miss compute bursts and cannot establish sustained utilization. The memory result applies to this narrow duration range.

## Fixed evaluation

The [evaluation script](../scripts/v5_p250_eval.py) reused the archived starting greedy RNN-T outputs after checking every ID and reference against disk. The downloaded checkpoint was evaluated locally on the same validation indexes, 120-second v1_val and 90-second India dev duration budgets, same greedy decoder with five symbols per frame. No test data. The target pool combines IndicVoices Hindi, MUCS Hinglish and Common Voice India dev. The official v1_val instead includes non-Indian English from People’s Speech. All pooled results use total edit distance divided by total reference units.

### Strict original strings

All rates are CER / WER in percent. Changes are pilot minus baseline in percentage points, calculated before rounding.

|Split|Clips|Baseline|Pilot|Change|
|---|---:|---:|---:|---:|
STRICT

### Unicode-comparable strings

Same NFC function on both hypotheses and references. No spelling rewrites. These scores happen to equal the independently calculated strict scores.

|Split|Clips|Baseline CER / WER|Pilot CER / WER|Change in points|
|---|---:|---:|---:|---:|
NFC_TABLE

## Regression investigation and recommendation

**Hold further training.** Indian English accumulated 55 additional word errors on 3,316 reference words and 94 additional character errors. Under a fixed minimum-edit alignment with diagonal-first ties, substitutions rose 1,430 → 1,434, deletions 254 → 289 and insertions 108 → 124. No new empty English predictions. 141 clips worsened, 112 improved, 147 tied. Of 39 speaker groups, 25 worsened, 9 improved and 5 tied. A 10,000-draw speaker-group bootstrap gave a descriptive 95% WER-change interval of 0.00 to +3.56 points. The sample does not establish causality.

Of 315 clips below 5.5 seconds there were 46 additional word errors. The 26 in the pilot duration band had four fewer errors. The 59 longer clips had 13 additional errors. The duration-restricted pilot also changed source proportions. Common Voice 21 accounts for 2,880 of the 4,000 English pilot clips (72%) compared with 39,265 of 71,933 (54.6%) in the English manifest. These are plausible contributors, not a proven cause. The strict and NFC results agree, so this regression is not explained by the Unicode fallback. Two new empty Hinglish outputs and a rise from 55 to 78 empty People’s Speech outputs also merit review.

Review the [paired Indian English examples](../reports/model2_v5_pilot250/india_diagnostic.json) and [per-language diagnostics](../reports/model2_v5_pilot250/evaluation.json) before any new training decision. Retain update 36,200 as the comparison baseline. The engineering pass does not establish better generalization. No full training or automated continuation was launched. Separate explicit approval is required.
"""
Path('docs/MODEL2_V5_250_UPDATE_PILOT_REPORT.md').write_text(doc.replace('PROGRESS',progress).replace('STRICT',scores('strict')).replace('NFC_TABLE',scores('unicode_nfc')).replace('Final optimizer state hash beacons','Optimizer state hashes'),encoding='utf8')
