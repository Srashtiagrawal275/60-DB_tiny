"""Recreate the short E05 decision and complete comparison tables from verified outputs."""
import csv,json
from pathlib import Path
p=Path('reports/E05')
data={(r['model'],r['reference'],r['language'],r['condition']):r for r in csv.DictReader((p/'paired.csv').open())}
names={'avg':'V5 beam','repeat':'A 192','repeat_fixed':'A 256','diverse':'B 256'}
labels={'original':'Original','fast':'Natural fast','speech':'Competing speech','cafe':'Café','traffic':'Traffic','office':'Office','kitchen':'Kitchen','fast_cafe':'1.25× café','noise_pool':'Five-noise pool'}
languages={'all':'All languages','en':'Indian English','hi':'Hindi','hi-en':'Hinglish'}
def scores(name,l,c):
    r=data[name,'avg',l,c]
    return f"{float(r['WER']):.2f} / {float(r['CER']):.2f}"
def delta(a,b,l,c):
    r=data[a,b,l,c]
    return f"{float(r['WER_delta']):+.2f} [{float(r['WER_low']):+.2f}, {float(r['WER_high']):+.2f}]"
lines=['# E05 · Does recording diversity help?',
'**Keep V5.** Diversity reduced errors against a competing voice, but failed the original English, fast English and pooled-noise acceptance gates. Keep B 256 for analysis. Do not deploy either arm.',
'## Matched result',
'At 256 updates, B saved 57 word errors over A across 17,830 reference-word exposures. The competing-speech condition accounted for 55. The remaining four conditions together changed by −0.014 percentage points (95% interval −0.310 to +0.271, exploratory). The data support a narrow benefit. They do not establish that more hours would improve every language.',
'Both runs started at the hash-verified V5 average and kept all four checkpoints. The original-text and pack-index checks covered 3,072 unique target recordings. Training used 384 repeated recordings in A, 3,072 distinct recordings in B. Changes to evaluation were limited to independent CPU workers, waveform hashes, timing and paired summaries. Model settings and selection stayed fixed.',
'The 36-clip validation set selected A 192 and B 256. A 192 tied A 256 and won by the existing earliest-tie rule. B 256 validation WER was 27.79% original and 41.58% competing, compared with 29.54% and 43.76% for V5. These figures cannot substitute for the reserved panel.',
'## Reserved panel',
'The 240 targets span 171 group IDs, with 80 clips per language. Each language uses one source (CV27 India, Lahaja, VAANI), so language differences are confounded by source. No group overlap with the pinned training manifest or current validation panel. Older development work may have used VAANI audio as background. All 6,720 streams used identical audio by case across models. Original means no added noise. Competing speech used Hindi background audio at nominal 10 dB, as specified. WER can exceed 100% when extra words are emitted.',
'Fast means the highest 20 words-per-second recordings per language. Just 2 English, 3 Hindi and 14 Hinglish targets exceeded or met 3.5 words/s. The speed comparison therefore has limited power. Accelerated café uses atempo 1.25 and is separate. The noise pool combines competing speech, café, traffic, office and kitchen.',
'Cells show **WER / CER** in percent. Final column is B 256 minus A 256 WER in percentage points with 95% intervals from 5,000 paired group resamples. Negative is better for B. Intervals are nominal, with no multiplicity correction. See [full paired scores](paired.csv) for substitution, deletion and insertion rates, CER intervals, individual V5 contrasts and validation-selected comparisons.']
for l,title in languages.items():
    t=['| '+title+' | V5 beam | A 192 | A 256 | B 256 | B − A at 256 |','|---|---:|---:|---:|---:|---:|']
    for c,k in labels.items():
        t.append('| '+' | '.join([k]+[scores(n,l,c) for n in names]+[delta('diverse','repeat_fixed',l,c)])+' |')
    lines.append('\n'.join(t))
lines+=['## Decision gates',
'B improved pooled noise WER by 0.80 points versus V5, below the 1-point minimum. Original English worsened by 2.10 points (95% interval +0.15 to +4.42) and fast English by 1.72, above the 0.5 and 1.0 point limits. A 192 also failed those gates. Against competing speech B reduced substitutions and insertions, but deletions increased from 5.08% to 9.09%. Accelerated café CER increased by 2.38 points [1.43, 3.47].',
'## Streaming',
'Single-worker CPU replay used 20 ms packets for one fixed clip per language per condition, 21 per model. Times exclude model loading. First partial measures audio consumed before a nonempty hypothesis, not wall time or word-boundary latency. Offline parity uses identical weights and width-four beam.']
stats=json.loads((p/'stream_summary.json').read_text())
t=['| Model | Token matches | RTF | Median first input (s) | Median flush (ms) | P95 flush (ms) |','|---|---:|---:|---:|---:|---:|']
for name,v in stats.items():
    t.append(f"| {names[name]} | {v['parity']}/{v['n']} | {v['rtf']:.3f} | {v['median_audio_s']:.2f} | {v['flush_ms']:.1f} | {v['p95_flush_ms']:.1f} |")
lines.append('\n'.join(t))
lines+=['## Next decision','Do not buy or ingest more hours on this result alone. The next controlled test should isolate the cost of noise augmentation. Replay B with its identical order, original labels, trainable layers, optimizer, learning-rate schedule and 256 updates, removing only the injected noise. Compare with B 256 and V5 beam. Both current arms changed the noise exposure relative to V5. E05 cannot attribute the English regression to augmentation alone. Secure a separate fast-speech confirmation set before making a product claim.','[Learning curves](learning.csv) · [Checkpoint hashes](hashes.json) · [Coverage](coverage.json) · [Original design](PLAN.md)']
(p/'RESULTS.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')
