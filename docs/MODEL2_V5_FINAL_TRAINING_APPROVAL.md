# Model 2 V5 final training approval · Q2

**B. READY AFTER SPECIFIC USER APPROVAL.** Kaggle two-T4 qualification passed under matched regularization. Approve migration A and the canonical reference adapter before a separate launch decision. Full training remains disabled.

## Scope and frozen settings

The approved data path retains all 181,520 rows, trains on verified text_norm and applies RNN-T alone to 135 CTC-infeasible rows. The approved architecture and vocabulary are unchanged. The [Q2 configuration](../configs/model2_v5_q2.yaml) fixes checkpoint and input hashes, schedule, state migration, sampling, AMP, batch geometry, seed, evaluation policy and cadence. Its SHA-256 is 34b3e48a1df3b390ae2e79c5fafcc0c9555874702df4e9e193dcef19e54368cf. It authorizes only two device-qualification updates per arm. The proposed later save interval of 250 and evaluation/retention interval of 2,500 are recorded separately and disabled.

## Matched optimizer experiment

**Recommend A, subject to final approval.** [Comparison script](../scripts/v5_q2_ab.py) and [per-step results, validation IDs and outputs](../reports/v5_q2_ab.json). Each arm loaded the same hash-checked initializer and V4 state independently. Only six new second-moment slices differed. Both started with zero new momentum. A used each trained tap pair’s mean variance, B zero. The original moments and shared optimizer step 36,186 were retained. Neither arm saved weights.

Six synchronized-seed local AMP updates per arm used 36 distinct clips, two per language in each batch of six. The seed was 36,200 plus the zero-based step. Eden rates were identical from 0.014508826589878907 to 0.014507772975601940. This is a warm-start sensitivity test, separate from the 48-example device equivalence test. Validation used the same 24 fixed examples, eight each from IndicVoices Hindi, MUCS Hinglish and Common Voice India dev. No test examples were selected.

|Measurement|A · trained-pair variance|B · zero variance|
|---|---:|---:|
|Initial evaluation logits SHA-256 and greedy tokens|Identical|Identical|
|Initial strict CER / WER|30.309% / 55.708%|30.309% / 55.708%|
|First loss|0.499004|0.499004|
|First global gradient L2|5.400606|5.400606|
|First new-tap gradient L2|0.043686|0.043686|
|First new-tap update L2|0.097855|0.425130|
|Mean global gradient L2|5.607566|5.608361|
|Mean new-tap gradient L2|0.052014|0.052876|
|Mean global update L2|10.734411|10.738634|
|Mean new-tap update L2|0.169183|0.485320|
|Final new-tap weight L2|0.845626|2.602785|
|Final maximum absolute new weight|0.047302|0.080736|
|Mean training loss|0.672940|0.673476|
|Final strict CER / WER|28.531% / 52.055%|27.970% / 50.685%|
|Nonfinite losses, gradients, updates or AMP skips|0|0|

Gradients are unscaled before optimizer clipping. B had lower validation errors on this sample. Only four of 24 final transcripts differed between arms. This cannot establish a durable accuracy advantage. B took a 4.34× larger first new-tap step and ended with 3.08× the new-weight norm. A kept the initial perturbation smaller with near-identical global movement and slightly lower mean training loss. Neither diverged.

## Fourteen validation references

**No tokenizer extension needed. No stored reference or prediction changed.** The existing project normalizer uses NFC, which composes U+0930 and U+093C as U+0931. It does not authorize deleting the nukta. Direct encoding of ऱ returns unknown ID 1. Its canonical decomposition र + ़ uses existing IDs [80, 87]. This preserves the distinction without guessing the intended word. Thirteen occurrences are औऱ and one is अतिऱिक्त. A global substitution with plain र is unsafe.

**Proposal awaiting approval.** Apply a representation fallback only at the reference-to-token boundary for U+0931, after the approved normalizer. Recompose with NFC when returning to Unicode for strict comparison. Leave the original scoring strings, decoded predictions, 101-token mapping, checkpoint and training manifest untouched. This is a proposed adapter, not an added spelling rule. It increases target length by one token per occurrence if used for token-based validation. The original strict metric remains authoritative. No training rows need this fallback. A new vocabulary entry would need an embedding row, CTC and joiner output rows and biases, optimizer migration and new export metadata, with no training examples for that new class. There is no need to incur that cost.

[Scoring script](../scripts/v5_q2_references.py) · [Detailed scores](../reports/v5_q2_reference_scores.json) · [Exact clip IDs and affected words](../reports/v5_q2_reference_ids.csv). Original frozen greedy hypotheses from the readiness run were reused. All 1,924 references, both strict and approved-normalized, round-tripped canonically using the proposed representation.

|Reference view · CER / WER|Fixed validation|Hinglish|Affected 14|
|---|---:|---:|---:|
|Original strict|46.06974 / 65.53570|26.82406 / 35.70796|17.41742 / 30.88235|
|Representable pair, recomposed before scoring|46.06974 / 65.53570|26.82406 / 35.70796|17.41742 / 30.88235|
|Pair scored directly as two code points|46.06679 / 65.53570|26.81893 / 35.70796|17.37414 / 30.88235|
|Original representable subset only|46.26068 / 65.76946|27.10725 / 35.85766|—|

All values are percentages. Full sets contain 1,924 and 540 clips. The subset diagnostic uses 1,910 and 526, excludes the 14 only in memory and changes the population. Direct pair scoring changes character denominators. Neither should replace the historical baseline.

## Device qualification

[Private notebook build script](../kaggle/build_v5_q2_v3.py) · [Device worker](../scripts/v5_q2_device_v3.py) · [Frozen input builder](../scripts/v5_q2_inputs.py) · [Local single-GPU log](../reports/v5_q2_local.log) · [Sampler ledger](../reports/v5_q2_sampler.json).

The private input bundle contains two source checkpoints and 96 unique packed slices and targets, 32 per language. No full training corpus or credentials are bundled. The worker is bounded to two updates on each topology, with a temporary checkpoint after the first. Each global update consumes four microbatches of 12 clips. One GPU accumulates four, two GPUs accumulate two each. Microbatch seeds follow global indices. Gradients are divided by four before the rank sum. Exact rank hashes, IDs, scale, LR and sample totals are checked. Before remote results, tolerances were set at 0.005 absolute loss, 5% relative gradient L2 and 1% relative cumulative update L2 to allow AMP reduction-order effects.

**Local single GPU PASS.** The RTX 3050 ran 273.4733125 and 273.8916875 seconds, losses 0.638181 and 0.661256, LRs 0.014508826589878907 and 0.014508485131336785. AMP scale 65,536. Peak allocated 1,608.81 MiB and reserved 3,250 MiB. Only an actual T4 reference can establish same-hardware equivalence.

**Sampler dry run PASS.** The complete manifest yielded 16,731 microbatches under the 72-second padded budget, assigned 91,382 and 90,138 unique IDs to ranks 0 and 1. No overlap or omissions. Three trailing microbatches must carry into the next epoch without padding or dropping rows. This dry run verifies the plan, not a full distributed epoch.

## Actual Kaggle results · 21 December 2026

**PASS under matched conditions.** [Private Kaggle notebook, version 3](https://www.kaggle.com/code/srashtiagrawal0810/stt60db-v5-q2/versions/3) completed with two Tesla T4s, PyTorch and torchaudio 2.11.0+cu130. [Worker log](../reports/v5_q2_kaggle_v3/stt60db-v5-q2.log) · [single T4](../reports/v5_q2_kaggle_v3/result1.json) · [dual T4](../reports/v5_q2_kaggle_v3/result2.json) · [memory observations](../reports/v5_q2_kaggle_v3/telemetry.json). Notebook SHA-256 58a6afa5e629b824a2796a00ff5568225621fc2e063a40463e4b640d3a5d02ee.

|Update|Global clips|Real seconds|LR|Mean loss on both|Gradient L2 on both|Cumulative update L2 on both|
|---|---:|---:|---:|---:|---:|---:|
|36,201|48|273.4733125|0.014508826589878907|0.68007936|1.91516471|7.71093559|
|36,202|48|273.8916875|0.014508485131336785|0.66661365|1.82249641|14.97732830|

- **PASS** NCCL initialized, model tensors broadcast, initial parameter hashes identical. Both ranks saw identical gradient hashes after reduction and parameter hashes after each step. The scaler stayed at 65,536. Finite losses, synchronized gradients and weights. Actual learning rates, counters, batch IDs and sample totals matched the single-T4 reference.
- **PASS** Two microbatches per rank, four globally. All 96 distinct IDs appeared exactly once per topology, 547.365 real seconds. No padding charged as audio. Assertions covered every index and synchronized step.
- **PASS** GPU 0 peaked at 1,646.93 MiB allocated and 3,250 MiB reserved. GPU 1 peaked at 1,559.12 MiB allocated and 3,364 MiB reserved. Measurements cover only the selected length range.
- **PASS** Each rank saved a temporary checkpoint, cleared optimizer and progress, changed the scheduler and zeroed the predictor, then reloaded and verified all parameters, 83 optimizer groups and scheduler batch before update two. The test is an in-process restore. A cold Kaggle session restart with a persistent full sampler was outside this qualification.

### Why the comparison needed three versions

[Version 1](../reports/v5_q2_kaggle_v1/result2.json) failed the second-step limits, with relative gradient difference 14.93% and cumulative update difference 3.89%. Both ranks agreed. The ordinary sequential single-GPU execution differs from two ranks because adaptive regularizers have different histories. [Version 2](../reports/v5_q2_kaggle_v2/result2.json) mirrored rank summation order and retained Whiten.prob independently per logical rank. Step one matched exactly, but step two differed by 19.56% in gradients and 4.94% in cumulative updates.

Version 3 also persisted the per-rank Balancer cutoff estimators. These depend on live allocator usage. Each real rank used its own native readings. The single T4 replayed only those scalar readings (175 per microbatch) to apply the same regularization decisions. No model output, gradient or weight from the dual run was injected into the reference. With that control, absolute loss difference and relative gradient and update differences were **zero on both steps**. The dual-run losses and gradient norms were the same in all three runs. No threshold changed. The comparison demonstrates correct distributed arithmetic under matched regularization. An independent single-GPU run with its own memory history is not expected to be bit-identical.

### Exact reference IDs

- `hien_mucs_v1:data/train-00012-of-00023.parquet:1332` — औऱ
- `hien_mucs_v1:data/train-00012-of-00023.parquet:1359` — औऱ
- `hien_mucs_v1:data/train-00012-of-00023.parquet:1360` — औऱ
- `hien_mucs_v1:data/train-00012-of-00023.parquet:1364` — औऱ
- `hien_mucs_v1:data/train-00012-of-00023.parquet:1403` — औऱ
- `hien_mucs_v1:data/train-00016-of-00023.parquet:1882` — औऱ
- `hien_mucs_v1:data/train-00016-of-00023.parquet:1909` — औऱ
- `hien_mucs_v1:data/train-00016-of-00023.parquet:1916` — औऱ
- `hien_mucs_v1:data/train-00016-of-00023.parquet:1935` — औऱ
- `hien_mucs_v1:data/train-00016-of-00023.parquet:1942` — औऱ
- `hien_mucs_v1:data/train-00016-of-00023.parquet:1951` — औऱ
- `hien_mucs_v1:data/train-00016-of-00023.parquet:1954` — औऱ
- `hien_mucs_v1:data/train-00016-of-00023.parquet:1970` — औऱ
- `hien_mucs_v1:data/train-00020-of-00023.parquet:658` — अतिऱिक्त

## Approval boundary

1. Confirm A for the eventual continuation. The comparison favors smaller early changes, with no established long-term accuracy winner.
2. Approve the representation-only fallback with NFC round-trip for the 14 references. Retain strict Unicode scoring and the original 101-token mapping. No reference or tokenizer change has been made.
3. Require a separate explicit launch instruction. Carry the version 3 rank-local adaptive state and the epoch remainder into the eventual production runner. Do not use the qualification notebook for full training.

The private Kaggle input dataset remains in the account for reproducibility. It contains the model initializer, source continuation checkpoint and 96 selected examples. No original checkpoint, manifest, tokenizer, evaluation reference or prior configuration was overwritten. All remote jobs were bounded qualification attempts and have stopped.

**B. READY AFTER SPECIFIC USER APPROVAL.**
