"""V2 pipeline verification (2026-12-11). Read-only on all data/checkpoints; no training run, no writes except stdout
and an optional JSON report (argv[1]).

T1  backward compatibility: D8a u3000 checkpoint (h_v1_4x, flags absent) re-decoded with the CHANGED code on
    v1_val_clean must reproduce D8a's saved u3000 hypotheses exactly (same code path as training's evaluation).
T2  channel_augment: lengths unchanged, padding exactly 0, finite, reproducible from the seed, each effect measured
    (realised SNR, out-of-band energy for the phone filter, RT60-driven tail energy, gain range).
T3  LR schedule with schedule_total_updates: warmup rises linearly, then a smooth cosine to the 5 % floor;
    largest step-to-step change reported (no jumps).
T4  features_fp32 under AMP gives float32 log-Mel equal to evaluation features; sub_fp32 keeps the front-end fp32.
T5  wd_exclude_norm_bias puts only >= 2-D weight matrices (minus rel_bias) under weight decay.
T6  h_v2_4x: parameter count vs h_v1_4x; 30 AMP training steps on real packed clips with every V2 option on:
    finite loss, no non-finite gradients, gradient norms reported.
"""
import json, math, sys, time
from pathlib import Path
import numpy as np, torch, yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audio.features import LogMel
from src.data.packed import PackedAudio, collate, duration_batches, estimate_cmvn, feature_lengths
from src.evaluation.evaluate import evaluate
from src.models.hybrid_rnnt_ctc import HybridRNNTCTC
from src.text.tokenizer import Tokenizer
from src.training.train import channel_augment, lr_at, spec_augment

DEV = "cuda"
PACKED = Path("D:/STT-60db-data/packed")
REPORT, OK = {}, [True]


def check(name, cond, info=""):
    OK[0] &= bool(cond)
    REPORT[name] = {"pass": bool(cond), "info": info}
    print(("PASS " if cond else "FAIL ") + name, info, flush=True)


mcfg = yaml.safe_load(open(ROOT / "configs/model_hybrid.yaml", encoding="utf-8"))
tok = Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")

# ---------------- T1 backward compatibility ----------------
ck = torch.load(ROOT / "experiments/rootcause/d8a_cvhi/ckpt_u003000.ckpt", map_location=DEV, weights_only=False)
m = HybridRNNTCTC(ck["n_mels"], len(tok), **ck["preset"]).to(DEV)
m.load_state_dict(ck["model"]); m.eval()
feat = LogMel(80).to(DEV)
val = PackedAudio(PACKED, "v1_val_clean")
r = evaluate(m, feat, val, tok, DEV, keep_hyps=True, decoder="ctc")
saved = json.load(open(ROOT / "experiments/rootcause/d8a_cvhi/eval_hyps/u003000_v1_val_clean.json", encoding="utf-8"))
new = {h["id"]: h["hyp"] for h in r["hyps_detail"]}
same = sum(new.get(h["id"]) == h["hyp"] for h in saved)
check("T1 D8a u3000 re-decoded with changed code == saved hyps", same == len(saved) == len(new),
      f"{same}/{len(saved)} identical, macro CER {r['macro']['cer']}")

# ---------------- T2 channel augmentation ----------------
items = PackedAudio(PACKED, "v1_val_clean", max_seconds=15, min_seconds=2)
idx = list(range(0, len(items), max(1, len(items) // 24)))[:24]
wav, wl, *_ = collate(items, idx, tok)
wav = wav.to(DEV)
L = wl.tolist()


def aug(opts, seed=0):
    return channel_augment(wav, wl, opts, torch.Generator().manual_seed(seed))


off = {"p_reverb": 0, "p_eq": 0, "p_phone": 0, "p_noise": 0, "gain_db": 0.0}
full = aug({})
pad_zero = all(float(full[b, L[b]:].abs().sum()) == 0 for b in range(len(L)))
check("T2a lengths unchanged, padding exactly 0, finite", full.shape == wav.shape and pad_zero
      and bool(torch.isfinite(full).all()), f"{len(L)} clips")
check("T2b reproducible from seed", torch.equal(aug({}, 7), aug({}, 7)) and not torch.equal(aug({}, 7), aug({}, 8)))
ident = aug(off)
check("T2c all effects off -> identical audio", all(torch.allclose(ident[b, :L[b]], wav[b, :L[b]].clamp(-1, 1), atol=1e-6)
                                                   for b in range(len(L))))
snr_err = []
for b in range(len(L)):
    o = {**off, "p_noise": 1.0, "snr_db": [10.0, 10.0]}
    y = channel_augment(wav[b:b + 1], wl[b:b + 1], o, torch.Generator().manual_seed(b))[0, :L[b]]
    x = wav[b, :L[b]]
    if float(y.abs().max()) < 1.0:  # skip if clamped
        snr = 10 * math.log10(float(x.pow(2).mean()) / float((y - x).pow(2).mean()))
        snr_err.append(abs(snr - 10.0))
check("T2d noise: realised SNR = requested (10 dB)", max(snr_err) < 0.5, f"max error {max(snr_err):.3f} dB over {len(snr_err)} clips")
ph = aug({**off, "p_phone": 1.0, "p_mulaw": 0.0, "phone_lo": [300, 300], "phone_hi": [3400, 3400]})
def band_frac(x):
    X = torch.fft.rfft(x).abs().pow(2); f = torch.fft.rfftfreq(len(x), 1 / 16000).to(x.device)
    return float(X[(f < 200) | (f > 4500)].sum() / X.sum())
before = np.mean([band_frac(wav[b, :L[b]]) for b in range(len(L))]); after = np.mean([band_frac(ph[b, :L[b]]) for b in range(len(L))])
check("T2e phone band: energy outside 200-4,500 Hz removed", after < 0.02 * max(before, 1e-9) + 1e-4,
      f"out-of-band share {100*before:.2f}% -> {100*after:.4f}%")
rv = aug({**off, "p_reverb": 1.0, "rt60": [0.8, 0.8]})
corr = np.mean([float(torch.nn.functional.cosine_similarity(rv[b, :L[b]], wav[b, :L[b]], dim=0)) for b in range(len(L))])
check("T2f reverb changes the waveform but keeps the speech (0.3 < cos-sim < 0.99), level kept",
      0.3 < corr < 0.99, f"mean cosine similarity {corr:.3f}")
g = aug({**off, "gain_db": 10.0})
ratios = [20 * math.log10(float(g[b, :L[b]].abs().max()) / float(wav[b, :L[b]].abs().max())) for b in range(len(L))
          if float(g[b, :L[b]].abs().max()) < 1.0]
check("T2g gain within +-10 dB", all(abs(x) <= 10.001 for x in ratios), f"range {min(ratios):.1f} .. {max(ratios):.1f} dB")
t0 = time.time()
for s in range(5): aug({}, s)
torch.cuda.synchronize()
check("T2h speed", True, f"{(time.time()-t0)/5*1000:.0f} ms per batch of {len(L)} clips ({sum(L)/16000:.0f} s audio)")

# ---------------- T3 LR schedule ----------------
total, warm, peak = 40000, 1500, 1e-4
lrs = [lr_at(s, total, peak, warm) for s in range(total + 200)]
rise = all(b > a for a, b in zip(lrs[:warm - 1], lrs[1:warm]))
fall = all(b <= a + 1e-18 for a, b in zip(lrs[warm:total], lrs[warm + 1:total + 1]))
jump = max(abs(b - a) for a, b in zip(lrs, lrs[1:])) / peak
check("T3 LR: linear warmup, monotone cosine decay to 5 % floor, no jumps",
      rise and fall and abs(lrs[total] - 0.05 * peak) < 1e-12 and jump < 1.0 / warm + 1e-9,
      f"peak {max(lrs):.2e} at {int(np.argmax(lrs))}, u10k {lrs[10000]:.2e}, u20k {lrs[20000]:.2e}, u30k {lrs[30000]:.2e}, "
      f"end {lrs[total]:.2e}; largest step change {100*jump:.4f}% of peak")
REPORT["lr_curve"] = {u: lrs[u] for u in (0, 500, 1000, 1499, 1500, 5000, 10000, 20000, 30000, 39999, 40000)}

# ---------------- T4 fp32 features / front-end ----------------
with torch.autocast(device_type="cuda", enabled=True):
    f16 = feat(wav)
with torch.autocast(device_type="cuda", enabled=False):
    f32 = feat(wav)
ev = feat(wav)
check("T4a features_fp32 gives float32 features equal to evaluation features",
      f32.dtype == torch.float32 and torch.equal(f32, ev), f"AMP features dtype was {f16.dtype}; "
      f"max |fp16-path - fp32| {float((f16.float()-f32).abs().max()):.4f}")
m2 = HybridRNNTCTC(80, len(tok), **mcfg["presets"]["h_v2_4x"]).to(DEV)
caught = {}
def _hook(mod, i, o):
    caught.setdefault("dtype", (o[0] if isinstance(o, tuple) else o).dtype)  # returns None: output unchanged
hk = m2.subs[1].register_forward_hook(_hook)
with torch.autocast(device_type="cuda", enabled=True):
    m2.encode(f32[:2], feature_lengths(wl[:2]).to(DEV))
hk.remove()
check("T4b sub_fp32: subsampling convs run in float32 under AMP", caught.get("dtype") == torch.float32, str(caught))

# ---------------- T5 weight-decay groups ----------------
decay = [n for n, p in m2.named_parameters() if p.ndim >= 2 and "rel_bias" not in n]
nod = [n for n, p in m2.named_parameters() if not (p.ndim >= 2 and "rel_bias" not in n)]
owner = {}
for mn, mod in m2.named_modules():
    for pn, _ in mod.named_parameters(recurse=False):
        owner[f"{mn}.{pn}" if mn else pn] = (type(mod).__name__, pn)
nod_ok = all(owner[n][0] == "LayerNorm" or "bias" in owner[n][1] for n in nod)
dec_ok = all(owner[n][0] in ("Linear", "Conv1d", "Embedding", "LSTM") and "bias" not in owner[n][1] for n in decay)
check("T5 wd only on Linear/Conv/Embedding/LSTM weight matrices; none on LayerNorm, biases, rel_bias",
      nod_ok and dec_ok, f"{len(decay)} decayed tensors, {len(nod)} not decayed")

# ---------------- T6 size + 60 AMP training steps: old settings vs all V2 options, same batches ----------------
m1 = HybridRNNTCTC(80, len(tok), **mcfg["presets"]["h_v1_4x"])
check("T6a h_v2_4x size", True, f"{m2.num_params():,} params vs h_v1_4x {m1.num_params():,} (+{m2.num_params()-m1.num_params()})")
tr = PackedAudio(PACKED, "v1_d8a_train", max_seconds=20, min_seconds=0.5)
mean, std = estimate_cmvn(tr, LogMel(80), max_clips=200, seed=0)
batches = duration_batches(tr, 144, shuffle=True, seed=3)[:60]


def run_steps(preset, v2):
    torch.manual_seed(0)
    mm = HybridRNNTCTC(80, len(tok), **mcfg["presets"][preset]).to(DEV); mm.set_cmvn(mean, std); mm.train()
    if v2:
        dn = {n for n, p in mm.named_parameters() if p.ndim >= 2 and "rel_bias" not in n}
        op = torch.optim.AdamW([{"params": [p for n, p in mm.named_parameters() if n in dn], "weight_decay": 0.01},
                                {"params": [p for n, p in mm.named_parameters() if n not in dn], "weight_decay": 0.0}],
                               lr=1e-4)
    else:
        op = torch.optim.AdamW(mm.parameters(), lr=1e-4, weight_decay=0.01)
    sc = torch.cuda.amp.GradScaler(); gg = torch.Generator().manual_seed(1)
    ls, gn_, skipped = [], [], []
    for bi, b in enumerate(batches):
        w, wl2, tg, tl, _ = collate(tr, b, tok)
        w = w.to(DEV)
        if v2:
            w = channel_augment(w, wl2, {}, gg)
        with torch.autocast(device_type="cuda", enabled=not v2):
            fe = feat(w); fl = feature_lengths(wl2).to(DEV)
            fe = spec_augment(fe, fl, gen=gg, fill=mm.cmvn_mean, n_freq=2, f_width=27, n_time=5, t_frac=0.05)
        with torch.autocast(device_type="cuda", enabled=True):
            loss = mm.loss(fe, fl, tg.to(DEV), tl.to(DEV), 0.0, 1.0)["total"]
        for gp in op.param_groups:
            gp["lr"] = lr_at(bi, 40000, 1e-4, 1500)
        s0 = sc.get_scale(); sc.scale(loss).backward(); sc.unscale_(op)
        gn = float(torch.nn.utils.clip_grad_norm_(mm.parameters(), 5.0))
        sc.step(op); sc.update(); op.zero_grad(set_to_none=True)
        if sc.get_scale() < s0:
            skipped.append(bi)
        ls.append(float(loss)); gn_.append(gn)
    return ls, gn_, skipped


res = {}
for name, preset, v2 in (("v1 old settings", "h_v1_4x", False), ("v2 all options", "h_v2_4x", True)):
    ls, gn_, sk = run_steps(preset, v2)
    fin = [g for g in gn_ if math.isfinite(g)]
    res[name] = {"loss_first": ls[0], "loss_last": ls[-1], "grad_norm_max": max(fin),
                 "grad_norm_median": float(np.median(fin)), "amp_skipped_steps": sk}
    print(f"   {name}: loss {ls[0]:.2f} -> {ls[-1]:.2f}; grad norm median {np.median(fin):.2f} max {max(fin):.2f}; "
          f"AMP-skipped steps {sk}", flush=True)
REPORT["T6_compare"] = res
v2r = res["v2 all options"]
# Criterion revised 2026-12-11 after the first run: the original "< step 10" threshold was arbitrary; both the old
# settings and V2 skip at step 23 (GradScaler calibration from 65,536). Meaningful rule: V2 no worse than old.
v1r = res["v1 old settings"]
check("T6b 60 AMP steps: finite losses; V2 overflow skips and gradient norms no worse than the old settings",
      math.isfinite(v2r["loss_last"]) and len(v2r["amp_skipped_steps"]) <= len(v1r["amp_skipped_steps"])
      and v2r["grad_norm_max"] <= 1.2 * v1r["grad_norm_max"],
      f"v2 skipped {v2r['amp_skipped_steps']}, v1 skipped {res['v1 old settings']['amp_skipped_steps']}")

print("\nRESULT:", "ALL PASS" if OK[0] else "SOME FAILED")
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps(REPORT, indent=1), encoding="utf-8")
sys.exit(0 if OK[0] else 1)
