"""Training loop for all model families: DS-CNN+GRU+CTC, Conformer+CTC, hybrid RNN-T+CTC (spec 9.2).

Features: AdamW; linear warmup + cosine decay; gradient clipping; gradient accumulation;
mixed precision only on CUDA and only if enabled; optional SpecAugment (training only);
checkpoint every evaluation + automatic resume; early stopping on validation macro CER;
best-checkpoint selection; per-language metrics; seeds; JSONL logs + run metadata.
The tokenizer and CMVN statistics are built from TRAINING data only.

Usage: python -m src.training.train <config.yaml>
"""
import hashlib
import json
import math
import platform
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.audio.features import PREPROCESSING_VERSION, LogMel
from src.data.packed import PackedAudio, bucket_batches, collate, duration_batches, estimate_cmvn, feature_lengths
from src.evaluation.evaluate import evaluate
from src.evaluation.representation import layer_stats
from src.models.conformer_ctc import ConformerCTC
from src.models.dscnn_gru import DSCNNGRUCTC
from src.models.hybrid_rnnt_ctc import HybridRNNTCTC
from src.text.normalize import NORMALIZATION_VERSION
from src.text.tokenizer import SPTokenizer, Tokenizer

ROOT = Path(__file__).resolve().parents[2]


def spec_augment(feats, feat_lens, n_freq=2, f_width=15, n_time=2, t_frac=0.05, gen=None, fill=None):
    """In-place-free SpecAugment: mask random frequency bands and time spans (training only).

    Masked values are 0.0 by default. Features here are raw log-Mel (CMVN happens inside the
    model), so 0.0 is not a neutral value; pass fill = the per-mel CMVN mean (F,) so masked
    regions become exactly 0 after normalization."""
    x = feats.clone()
    B, T, F = x.shape
    fv = None if fill is None else fill.to(x.device, x.dtype)
    for b in range(B):
        L = int(feat_lens[b])
        for _ in range(n_freq):
            w = int(torch.randint(0, f_width + 1, (1,), generator=gen))
            f0 = int(torch.randint(0, max(1, F - w), (1,), generator=gen))
            x[b, :, f0:f0 + w] = 0.0 if fv is None else fv[f0:f0 + w]
        tw_max = max(1, int(L * t_frac))
        for _ in range(n_time):
            w = int(torch.randint(0, tw_max + 1, (1,), generator=gen))
            t0 = int(torch.randint(0, max(1, L - w), (1,), generator=gen))
            x[b, t0:t0 + w, :] = 0.0 if fv is None else fv
    return x


def speed_perturb(wav, wav_lens, factor):
    """Kaldi-style speed perturbation (tempo and pitch change together): resample the waveform
    by `factor` (1.1 = 10% faster/shorter) with a band-limited resampler. Training only."""
    if factor == 1.0:
        return wav, wav_lens
    import torchaudio.functional as AF
    sr = 16000
    y = AF.resample(wav, int(round(sr * factor)), sr)
    lens = torch.clamp(torch.round(wav_lens.double() / factor).long(), max=y.size(1))
    return y, lens


CHANNEL_AUG_DEFAULTS = {"p_reverb": 0.3, "rt60": [0.2, 0.8], "p_eq": 0.4, "eq_db": 6.0, "eq_bands": [1, 3],
                        "p_phone": 0.25, "phone_lo": [200.0, 400.0], "phone_hi": [3000.0, 3800.0], "p_mulaw": 0.5,
                        "p_noise": 0.5, "snr_db": [5.0, 25.0], "gain_db": 10.0}


def channel_augment(wav, wav_lens, opts, gen, sr=16000):
    """V2 (2026-12-11) channel augmentation, training only, applied the same way to every source and language so
    that no recording channel stays unique to one language (the shortcut found in D7/D9).

    Per clip, independently, with config probabilities: synthetic room reverb (exponential-decay noise impulse
    response, RT60 range), random EQ (1-3 smooth bumps of +-eq_db on a log-frequency axis), telephone band-limit
    (smooth 300-3,400 Hz-style band, optional 8-bit mu-law), additive white/pink/brown noise at a random SNR, and a
    random gain. Only samples [0, len) change; padding stays exactly 0 and lengths are unchanged. All random
    numbers come from `gen` (CPU), so runs are reproducible. wav (B, N) float32 on any device."""
    o = {**CHANNEL_AUG_DEFAULTS, **(opts if isinstance(opts, dict) else {})}
    dev = wav.device
    rnd = lambda: float(torch.rand((), generator=gen))  # noqa: E731
    uni = lambda a, b: a + (b - a) * rnd()  # noqa: E731
    out = torch.zeros_like(wav)
    for b in range(wav.size(0)):
        L = int(wav_lens[b])
        x = wav[b, :L].float()
        if L < 400:
            out[b, :L] = x
            continue
        rms0 = x.pow(2).mean().sqrt().clamp_min(1e-5)
        if rnd() < o["p_reverb"]:
            rt60 = uni(*o["rt60"])
            n = max(2, int(rt60 * sr))
            t = torch.arange(n, dtype=torch.float32) / sr
            rir = torch.randn(n, generator=gen) * torch.exp(-6.908 * t / rt60)
            rir[0] = 0.0
            rir = rir / rir.norm().clamp_min(1e-8) * uni(0.3, 1.0)  # reverberant energy relative to direct path
            rir[0] = 1.0
            nfft = 1 << (L + n - 1).bit_length()
            y = torch.fft.irfft(torch.fft.rfft(x, nfft) * torch.fft.rfft(rir.to(dev), nfft), nfft)[:L]
            x = y * (rms0 / y.pow(2).mean().sqrt().clamp_min(1e-8))
        # Power-of-two FFT size for every filter (fix 2026-12-11): arbitrary clip lengths made cuFFT build one plan per
        # length and crashed with CUFFT_INTERNAL_ERROR after ~60 updates of the gate run. Zero-padding to NF also makes
        # the EQ / phone filtering linear (no wrap-around) instead of circular.
        NF = 1 << (L - 1).bit_length()
        f = torch.fft.rfftfreq(NF, 1.0 / sr).to(dev)
        H = torch.ones_like(f)
        if rnd() < o["p_eq"]:
            lf = torch.log2(f.clamp_min(20.0))
            k = int(torch.randint(o["eq_bands"][0], o["eq_bands"][1] + 1, (1,), generator=gen))
            for _ in range(k):
                fc, g_db, width = math.log2(math.exp(uni(math.log(100.0), math.log(7000.0)))), uni(-o["eq_db"], o["eq_db"]), uni(0.5, 2.0)
                H = H * 10 ** (g_db / 20.0 * torch.exp(-0.5 * ((lf - fc) / width) ** 2))
        phone = rnd() < o["p_phone"]
        if phone:
            lo, hi = uni(*o["phone_lo"]), uni(*o["phone_hi"])
            H = H * torch.sigmoid((f - lo) / 40.0) * torch.sigmoid((hi - f) / 120.0)
        if phone or not torch.all(H == 1):
            x = torch.fft.irfft(torch.fft.rfft(x, NF) * H, NF)[:L]
        if phone and rnd() < o["p_mulaw"]:
            peak = x.abs().max().clamp_min(1e-6)
            y = x / peak
            q = torch.round(torch.sign(y) * torch.log1p(255 * y.abs()) / math.log(256.0) * 127) / 127
            x = torch.sign(q) * (256.0 ** q.abs() - 1) / 255 * peak
        if rnd() < o["p_noise"]:
            alpha = [0.0, 1.0, 2.0][int(torch.randint(0, 3, (1,), generator=gen))]  # white, pink, brown
            nz = torch.randn(NF, generator=gen).to(dev)
            if alpha:
                nz = torch.fft.irfft(torch.fft.rfft(nz) / f.clamp_min(20.0) ** (alpha / 2), NF)
            nz = nz[:L]
            snr = uni(*o["snr_db"])
            ps = x.pow(2).mean().clamp_min(1e-10)
            nz = nz * torch.sqrt(ps / nz.pow(2).mean().clamp_min(1e-10) / 10 ** (snr / 10))
            x = x + nz
        x = x * 10 ** (uni(-o["gain_db"], o["gain_db"]) / 20)
        out[b, :L] = x.clamp(-1.0, 1.0).to(wav.dtype)
    return out


def param_group(name):
    """Diagnostic grouping of parameter names (gradient / update logging only)."""
    if name.startswith("blocks."):
        return f"block_{int(name.split('.')[1]) + 1:02d}"
    if name.startswith(("subs.", "sub_norm.", "sub_norms.", "inp.", "sub1.", "sub2.", "in_conv.", "in_norm.", "sub2.")):
        return "subsampling"
    if name.startswith("out."):
        return "ctc_head"
    if name.startswith(("embed.", "pred.", "joint_")):
        return "rnnt_head"
    return "other"


def group_norms(named_tensors):
    """{group: L2 norm} over (name, tensor) pairs; tensors that are None are skipped. Read-only."""
    sq = {}
    for name, t in named_tensors:
        if t is None:
            continue
        g = param_group(name)
        sq[g] = sq.get(g, 0.0) + float(t.detach().float().pow(2).sum())
    return {g: round(math.sqrt(v), 6) for g, v in sorted(sq.items())}


def balanced_indices(ds, n):
    """First n // n_languages clips of each language, in file order (deterministic, no RNG)."""
    langs = sorted({it["language"] for it in ds.items})
    k = max(1, n // max(len(langs), 1))
    out = []
    for lang in langs:
        out += [i for i, it in enumerate(ds.items) if it["language"] == lang][:k]
    return sorted(out)


def lr_at(step, total, peak, warmup, floor_frac=0.05):
    if step < warmup:
        return peak * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (floor_frac + (1 - floor_frac) * 0.5 * (1 + math.cos(math.pi * p)))


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    # model family: "dscnn_gru" (baseline, configs/model.yaml) or "conformer" (configs/model_conformer.yaml)
    # or "hybrid" (RNN-T + CTC, configs/model_hybrid.yaml)
    family = cfg.get("model_family", "dscnn_gru")
    mfile = {"dscnn_gru": "configs/model.yaml", "conformer": "configs/model_conformer.yaml",
             "hybrid": "configs/model_hybrid.yaml"}[family]
    mcfg = yaml.safe_load(open(ROOT / mfile, encoding="utf-8"))
    dcfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    out = ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg.get("seed", dcfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cfg.get("threads", 6))
    device = "cuda" if torch.cuda.is_available() and cfg.get("use_cuda", True) else "cpu"
    use_amp = device == "cuda" and cfg.get("amp", False)

    packed = Path(dcfg["data_root"]) / "packed"
    train = PackedAudio(packed, cfg["train"], max_seconds=cfg.get("max_train_seconds", 20.0),
                        min_seconds=cfg.get("min_seconds", 0.5))
    val = PackedAudio(packed, cfg["val"])
    feat = LogMel(mcfg["features"]["n_mels"]).to(device)

    tok_path = out / "tokenizer.json"
    init_from = cfg.get("init_from")  # stage 2: continue from another run's checkpoint (our own weights)
    if init_from and not tok_path.exists():  # the model's output ids must keep the same meaning
        Tokenizer.load(ROOT / Path(init_from).parent / "tokenizer.json").save(tok_path)
    tok_mode = cfg.get("tokenizer_mode", mcfg["tokenizer"]["mode"])
    if cfg.get("tokenizer_artifact"):  # fixed, versioned tokenizer file; never rebuilt from text
        art_path = ROOT / cfg["tokenizer_artifact"]
        art = Tokenizer.load(art_path)
        fp = lambda t: t.record().get("sha256_itos") or t.record().get("sha256_model")  # noqa: E731
        if tok_path.exists():  # resuming: the run's tokenizer must be exactly the artifact
            if fp(Tokenizer.load(tok_path)) != fp(art):
                raise SystemExit(f"{tok_path} differs from {art_path}; refusing to change token ids")
        elif isinstance(art, SPTokenizer):
            art.save(tok_path)  # copies the .model file next to the run's tokenizer.json
        else:
            shutil.copyfile(art_path, tok_path)
    if tok_path.exists():
        tok = Tokenizer.load(tok_path)
    elif tok_mode == "spm":
        tok = SPTokenizer.build([it["text"] for it in train.items], out / "tokenizer.model",
                                vocab_size=cfg.get("vocab_size", mcfg["tokenizer"].get("vocab_size", 2048)))
        tok.save(tok_path)
    else:
        tok = Tokenizer.build([it["text"] for it in train.items],
                              mode=cfg.get("tokenizer_mode", mcfg["tokenizer"]["mode"]),
                              min_count=cfg.get("token_min_count", 1))
        tok.save(tok_path)
    preset = dict(mcfg["presets"][cfg["preset"]])
    if "dropout" in cfg:
        preset["dropout"] = cfg["dropout"]
    model_cls = {"dscnn_gru": DSCNNGRUCTC, "conformer": ConformerCTC, "hybrid": HybridRNNTCTC}[family]
    model = model_cls(mcfg["features"]["n_mels"], len(tok), **preset).to(device)

    # CTC feasibility: drop training clips whose transcript is longer than the model output
    flen = feature_lengths(torch.tensor([it["n"] for it in train.items]))
    olen = model.output_lengths(flen)
    tl = torch.tensor([len(tok.encode(it["text"])) for it in train.items])
    bad = int((tl > olen).sum()) + int((tl == 0).sum())
    train.items = [it for it, o, t in zip(train.items, olen.tolist(), tl.tolist()) if 0 < t <= o]

    wd = cfg.get("weight_decay", 0.01)
    if cfg.get("wd_exclude_norm_bias"):  # V2 opt-in: no weight decay on LayerNorm weights, biases, rel_bias
        decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and "rel_bias" not in n]
        no_decay = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and "rel_bias" not in n)]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
                                lr=cfg["lr"])
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=wd)
    # torch >= 2.3 has torch.amp.GradScaler; the laptop's GPU build is torch 2.0.1
    scaler = (torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=use_amp))
    ctc = torch.nn.CTCLoss(blank=tok.blank_id, zero_infinity=True)
    accum = cfg.get("grad_accum", 1)
    n_batches = len(duration_batches(train, cfg["batch_seconds"], shuffle=False))
    # LR schedule length; set schedule_epochs larger than the expected run so the LR stays high
    # through the initial CTC plateau (a too-short cosine decayed the LR just as learning began).
    total_updates = max(1, cfg.get("schedule_epochs", cfg["epochs"]) * n_batches // accum)
    if cfg.get("schedule_total_updates"):  # V2: explicit schedule length = the planned run, so the cosine decays
        total_updates = int(cfg["schedule_total_updates"])
    warmup = cfg.get("warmup_updates", max(1, int(0.05 * total_updates)))

    state = {"epoch": 0, "batch_in_epoch": 0, "update": 0, "best": None, "bad_evals": 0}
    last = out / "last.ckpt"
    if last.exists():  # resume
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        torch.set_rng_state(ck["torch_rng"].cpu())  # map_location=cuda moves it to the GPU; must be a CPU ByteTensor
        print(f"resumed from update {state['update']} (epoch {state['epoch']})", flush=True)
    elif init_from:  # weights + CMVN from the earlier stage; new parts (e.g. RNN-T head) stay random
        ck = torch.load(ROOT / init_from, map_location=device, weights_only=False)
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        assert not unexpected, f"init_from has weights this model does not: {unexpected}"
        print(f"initialized from {init_from}; newly initialized: {sorted({k.split('.')[0] for k in missing})}",
              flush=True)
    else:
        mean, std = estimate_cmvn(train, feat.cpu(), max_clips=cfg.get("cmvn_clips", 500), seed=seed)
        feat.to(device)
        model.set_cmvn(mean, std)

    meta = {"config": cfg, "model_family": family, "preset": preset, "params": model.num_params(),
            "size_mb_fp32": round(model.num_params() * 4 / 2**20, 2), "vocab": len(tok),
            "train_clips": len(train), "train_hours": round(train.hours(), 3),
            "train_dropped_ctc_infeasible_or_empty": bad, "val_clips": len(val),
            "val_hours": round(val.hours(), 3), "device": device, "amp": use_amp,
            "batches_per_epoch": n_batches, "total_updates": total_updates, "warmup": warmup,
            "torch": torch.__version__, "python": platform.python_version(),
            "preprocessing": PREPROCESSING_VERSION, "text_normalization": NORMALIZATION_VERSION,
            "random_init": not init_from, "init_from": init_from, "pretrained_weights": None}
    if family == "hybrid":
        meta["param_breakdown"] = model.param_breakdown()
        meta["loss_weights"] = {"rnnt": cfg.get("rnnt_weight", 0.7), "ctc": cfg.get("ctc_weight", 0.3)}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("params", "size_mb_fp32", "vocab", "train_clips", "train_hours",
                                           "val_clips", "val_hours", "device", "batches_per_epoch",
                                           "total_updates")}), flush=True)

    log = open(out / "train_log.jsonl", "a", encoding="utf-8")
    t_start = time.time()
    max_minutes = cfg.get("max_minutes")
    gen = torch.Generator().manual_seed(seed)
    eval_every = cfg.get("eval_every_updates", max(1, n_batches // accum))
    rnnt_w, ctc_w = cfg.get("rnnt_weight", 0.7), cfg.get("ctc_weight", 0.3)
    # validation decoders; the first one picks the best checkpoint
    decoders = cfg.get("eval_decoders", ["rnnt", "ctc"] if family == "hybrid" and rnnt_w > 0 else ["ctc"])
    parts_sum = {}
    stop = False

    tok_record = tok.record()  # full vocabulary / SentencePiece model, stored in every checkpoint

    def save(path):
        # Extra keys (config, model_config, tokenizer_record, rng) are for provenance; resume reads only
        # the original keys, so resuming behaves exactly as before.
        rng = {"python": random.getstate(), "numpy": np.random.get_state(), "aug_gen": gen.get_state()}
        if device == "cuda":
            rng["cuda"] = torch.cuda.get_rng_state_all()
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "state": state, "torch_rng": torch.get_rng_state(), "tokenizer": str(tok_path),
                    "model_family": family, "preset": preset, "n_mels": mcfg["features"]["n_mels"],
                    "config": cfg, "tokenizer_record": tok_record, "rng": rng,
                    "model_config": {"family": family, "preset_name": cfg["preset"], "preset": preset,
                                     "n_mels": mcfg["features"]["n_mels"], "vocab_size": len(tok)}}, path)

    # ---- optional diagnostics (read-only; no random numbers, no parameter/optimizer changes) ----------
    milestones = set(cfg.get("milestone_updates", []))
    milestone_every = cfg.get("milestone_every")
    grad_every = cfg.get("grad_log_every")
    diag_every = cfg.get("diag_every")
    diag_ds = PackedAudio(packed, cfg["diag_set"]) if cfg.get("diag_set") else None
    diag_idx = balanced_indices(diag_ds, cfg.get("diag_clips", 40)) if diag_ds else None
    extra_sets = {n: PackedAudio(packed, n) for n in cfg.get("extra_eval_sets", [])}
    diag_log = open(out / "diag_log.jsonl", "a", encoding="utf-8") if (grad_every or diag_ds) else None

    def write_diag(rec):
        diag_log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        diag_log.flush()

    last_diag = {}

    def run_diag():
        if diag_ds is not None:
            rec = {"kind": "representation", "update": state["update"], "set": cfg["diag_set"],
                   **layer_stats(model, feat, diag_ds, diag_idx, device, tok.blank_id)}
            write_diag(rec)
            last_diag.clear()
            last_diag.update(rec)

    # ---- E5 (2026-12-08) opt-in sampler + read-only batch statistics + collapse stop --------------------
    batch_stats = bool(cfg.get("batch_stats"))
    win = {"lang": {}, "src": {}}                    # audio seconds per language / source in the log window
    audio_sec = {"total": 0.0}                       # audio seconds processed (not stored in checkpoints)
    cstop = cfg.get("collapse_stop")
    cstreak = {"n": 0}

    def epoch_batches(epoch):
        sorta = cfg.get("sortagrad", False) and epoch == 0
        if cfg.get("sampler", "window") == "bucket" and not sorta:
            return bucket_batches(train, cfg["batch_seconds"], cfg.get("bucket_clips", 2048), seed=seed + epoch)
        return duration_batches(train, cfg["batch_seconds"], shuffle=not sorta, seed=seed + epoch)

    def sampler_stats(batches, epoch):
        """Per-epoch sampling statistics + the exact batch order (indices into train.items)."""
        n = [it["n"] for it in train.items]
        lang = [it["language"] for it in train.items]
        real = sum(n[i] for b in batches for i in b)
        padded = sum(max(n[i] for i in b) * len(b) for b in batches)
        maj = []
        pure = 0
        for b in batches:
            c = {}
            for i in b:
                c[lang[i]] = c.get(lang[i], 0) + 1
            m = max(c, key=c.get)
            maj.append(m)
            pure += c[m] / len(b) >= 0.9
        run, longest = 1, 1
        for a, b in zip(maj, maj[1:]):
            run = run + 1 if a == b else 1
            longest = max(longest, run)
        write_diag({"kind": "sampler", "epoch": epoch, "sampler": cfg.get("sampler", "window"),
                    "sortagrad_pass": bool(cfg.get("sortagrad", False) and epoch == 0),
                    "batches": len(batches), "padding_pct": round(100 * (padded - real) / padded, 2),
                    "batches_ge90pct_one_language_pct": round(100 * pure / len(batches), 2),
                    "longest_same_majority_language_run": longest})
        d = out / "batch_order"
        d.mkdir(exist_ok=True)
        (d / f"epoch{epoch:03d}.json").write_text(json.dumps(
            {"epoch": epoch, "train_ids_sha256": hashlib.sha256("\n".join(it["id"] for it in train.items)
                                                                .encode()).hexdigest(),
             "batches": batches}), encoding="utf-8")

    def collapse_check(rec):
        """True -> stop. Indicators on cstop['set'] (default: the validation set) + the latest diagnostics."""
        if not cstop or state["update"] < cstop.get("from_update", 2000):
            return False
        sname = cstop.get("set")
        div = (rec.get("extra_eval", {}).get(sname, {}) if sname else rec).get("diversity", {}).get("overall", {})
        ind = {"distinct_pct": div.get("unique_pct", 100.0) < cstop.get("distinct_pct_below", 5.0),
               "blank_pct": last_diag.get("ctc", {}).get("blank_pct", 0.0) > cstop.get("blank_pct_above", 97.0),
               "timevar12": (last_diag.get("layers") or [{}])[-1].get("time_var_ratio", 1.0)
               < cstop.get("timevar_below", 0.25)}
        hit = sum(ind.values()) >= cstop.get("min_indicators", 2)
        cstreak["n"] = cstreak["n"] + 1 if hit else 0
        write_diag({"kind": "collapse_check", "update": state["update"], "indicators": ind, "hit": hit,
                    "streak": cstreak["n"], "diag_update": last_diag.get("update")})
        if cstreak["n"] >= cstop.get("consecutive", 2):
            save(out / f"collapse_u{state['update']:06d}.ckpt")
            print(f"collapse stop at update {state['update']}: {ind}", flush=True)
            return True
        return False

    def eval_extra():
        res = {}
        for n, ds in extra_sets.items():
            r = evaluate(model, feat, ds, tok, device, keep_hyps=True, decoder=decoders[0])
            res[n] = {k: r[k] for k in ("per_language", "macro", "micro", "diversity")}
            if cfg.get("word_emergence"):
                res[n]["word_emergence"] = word_emergence(r["hyps_detail"])
            if cfg.get("save_eval_hyps"):
                save_hyps(r, n)
        return res

    def word_emergence(hd):
        """E6 (2026-12-08, read-only): share of hypothesis words that occur in the set's references, overall and
        for words of >= 4 characters (single letters match trivially), per language too."""
        out_ = {}
        for lang in [None] + sorted({h["lang"] for h in hd}):
            hs = [h for h in hd if lang is None or h["lang"] == lang]
            vocab = {w for h in hd for w in h["ref"].split()}          # whole-set reference vocabulary
            words = [w for h in hs for w in h["hyp"].split()]
            long_ = [w for w in words if len(w) >= 4]
            out_[lang or "overall"] = {
                "hyp_words": len(words), "real_pct": round(100 * sum(w in vocab for w in words) / max(1, len(words)), 2),
                "hyp_words_4plus": len(long_),
                "real_4plus_pct": round(100 * sum(w in vocab for w in long_) / max(1, len(long_)), 2)}
        return out_

    def word_gate(rec):
        """True -> stop. Owner gate: at update `at_update`, CER on `set` must be < max_cer and the real share of
        >= 4-char hypothesis words >= min_real_4plus_pct."""
        g = cfg.get("word_gate")
        if not g or state["update"] != g["at_update"]:
            return False
        r = rec.get("extra_eval", {}).get(g["set"], {})
        cer_ = r.get("macro", {}).get("cer", 1.0)
        real = r.get("word_emergence", {}).get("overall", {}).get("real_4plus_pct", 0.0)
        ok = cer_ < g["max_cer"] and real >= g["min_real_4plus_pct"]
        write_diag({"kind": "word_gate", "update": state["update"], "cer": cer_, "real_4plus_pct": real, "pass": ok,
                    "rule": g})
        print(f"word gate at {state['update']}: cer {cer_} real_4plus {real}% -> {'PASS' if ok else 'FAIL, stopping'}",
              flush=True)
        return not ok

    def save_hyps(r, name):
        d = out / "eval_hyps"
        d.mkdir(exist_ok=True)
        (d / f"u{state['update']:06d}_{name}.json").write_text(
            json.dumps(r["hyps_detail"], ensure_ascii=False, indent=0), encoding="utf-8")

    def milestone_due(u):
        return u in milestones or bool(milestone_every and u > 0 and u % milestone_every == 0)

    if state["update"] == 0 and state["batch_in_epoch"] == 0 and state["epoch"] == 0:
        if milestone_due(0):
            save(out / "ckpt_u000000.ckpt")
        if diag_every:
            run_diag()
        if cfg.get("eval_at_start"):  # log only: does not touch best / patience
            r = evaluate(model, feat, val, tok, device, keep_hyps=True, decoder=decoders[0])
            if cfg.get("save_eval_hyps"):
                save_hyps(r, "val")
            rec = {"eval_update": 0, "epoch": 0, "per_language": r["per_language"], "macro": r["macro"],
                   "micro": r["micro"], "diversity": r["diversity"], "decoder": decoders[0], "start": True}
            if extra_sets:
                rec["extra_eval"] = eval_extra()
            print(rec, flush=True)
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log.flush()

    while state["epoch"] < cfg["epochs"] and not stop:
        # SortaGrad (DeepSpeech 2): first epoch shortest-to-longest helps CTC leave the blank plateau
        sorta = cfg.get("sortagrad", False) and state["epoch"] == 0
        batches = epoch_batches(state["epoch"])
        if batch_stats and state["batch_in_epoch"] == 0:
            sampler_stats(batches, state["epoch"])
        run_loss, run_n, t0 = 0.0, 0, time.time()
        parts_sum = {}
        for bi in range(state["batch_in_epoch"], len(batches)):
            model.train()
            wav, wav_lens, tg, tg_lens, _ = collate(train, batches[bi], tok)
            if batch_stats:  # read-only bookkeeping on the item list
                for i in batches[bi]:
                    it = train.items[i]
                    sec = it["n"] / 16000
                    win["lang"][it["language"]] = win["lang"].get(it["language"], 0.0) + sec
                    win["src"][it["source"]] = win["src"].get(it["source"], 0.0) + sec
                    audio_sec["total"] += sec
            wav = wav.to(device)
            if cfg.get("speed_perturb"):  # e.g. [0.9, 1.0, 1.1]: one factor per batch
                sp = cfg["speed_perturb"]
                factor = float(sp[int(torch.randint(0, len(sp), (1,), generator=gen))])
                wav, wav_lens = speed_perturb(wav, wav_lens.to(device), factor)
                wav_lens = wav_lens.cpu()
            if cfg.get("channel_augment") not in (None, False):  # V2: same for every source / language ({} = defaults)
                wav = channel_augment(wav, wav_lens, cfg["channel_augment"], gen)
            # V2 opt-in `features_fp32`: log-Mel + SpecAugment in float32 (evaluation already uses float32)
            with torch.autocast(device_type="cuda", enabled=use_amp and not cfg.get("features_fp32", False)):
                feats = feat(wav)
                fl = feature_lengths(wav_lens).to(device)
                sa = cfg.get("spec_augment")
                if sa is True:            # original behaviour (zero fill, default mask sizes)
                    feats = spec_augment(feats, fl, gen=gen)
                elif isinstance(sa, dict):  # configurable masks, CMVN-mean fill
                    feats = spec_augment(feats, fl, gen=gen, fill=model.cmvn_mean, **sa)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                if family == "hybrid":
                    parts = model.loss(feats, fl, tg.to(device), tg_lens.to(device), rnnt_w, ctc_w)
                else:
                    logits, ol = model(feats, fl)
            if family == "hybrid":
                loss = parts.pop("total")
                for k, v in parts.items():
                    parts_sum[k] = parts_sum.get(k, 0.0) + v.item()
            else:
                loss = ctc(logits.float().log_softmax(-1).transpose(0, 1), tg.to(device), ol, tg_lens.to(device))
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss at update {state['update']}, batch {bi}")
            scaler.scale(loss / accum).backward()
            run_loss += loss.item()
            run_n += 1
            state["batch_in_epoch"] = bi + 1
            if (bi + 1) % accum:
                continue
            for g in opt.param_groups:
                g["lr"] = lr_at(state["update"], total_updates, cfg["lr"], warmup)
            scaler.unscale_(opt)
            log_grads = bool(grad_every) and (state["update"] + 1) % grad_every == 0
            if log_grads:  # read-only: norms of the unscaled, not-yet-clipped gradients + a weight snapshot
                g_pre = group_norms((n, p.grad) for n, p in model.named_parameters())
                finite = all(math.isfinite(v) for v in g_pre.values())
                w_before = {n: p.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
                scale_before = scaler.get_scale()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("clip", 5.0))
            scaler.step(opt)
            scaler.update()
            if log_grads:
                with torch.no_grad():
                    dw = group_norms((n, p - w_before[n]) for n, p in model.named_parameters() if n in w_before)
                    wn = group_norms((n, w_before[n]) for n in w_before)
                write_diag({"kind": "grad", "update": state["update"] + 1, "lr": opt.param_groups[0]["lr"],
                            "grad_norm_total_preclip": round(float(gn), 6),
                            "clipped": bool(float(gn) > cfg.get("clip", 5.0)), "grads_finite": finite,
                            "amp_scale": scale_before,
                            "step_skipped": bool(use_amp and scaler.get_scale() < scale_before),
                            "grad_norm": g_pre,
                            "rel_update": {g: round(dw[g] / max(wn[g], 1e-12), 8) for g in dw}})
                del w_before
            opt.zero_grad(set_to_none=True)
            state["update"] += 1
            if milestone_due(state["update"]):
                save(out / f"ckpt_u{state['update']:06d}.ckpt")
            if diag_every and state["update"] % diag_every == 0:
                run_diag()
            if state["update"] % cfg.get("log_every", 20) == 0:
                rec = {"update": state["update"], "epoch": state["epoch"], "loss": round(run_loss / run_n, 4),
                       "lr": round(opt.param_groups[0]["lr"], 6), "grad_norm": round(float(gn), 3),
                       "sec_per_update": round((time.time() - t0) / run_n * accum, 3),
                       "elapsed_min": round((time.time() - t_start) / 60, 1)}
                rec.update({f"loss_{k}": round(v / run_n, 4) for k, v in parts_sum.items()})
                parts_sum = {}
                if batch_stats:
                    tot = sum(win["lang"].values()) or 1.0
                    rec["audio_hours_session"] = round(audio_sec["total"] / 3600, 3)
                    rec["lang_share"] = {k: round(v / tot, 3) for k, v in sorted(win["lang"].items())}
                    rec["source_share"] = {k: round(v / tot, 3) for k, v in sorted(win["src"].items())}
                    win["lang"].clear()
                    win["src"].clear()
                print(rec, flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                run_loss, run_n, t0 = 0.0, 0, time.time()
            timeout = max_minutes and (time.time() - t_start) / 60 >= max_minutes
            if state["update"] % eval_every == 0 or timeout:
                res = evaluate(model, feat, val, tok, device, keep_hyps=True, decoder=decoders[0])
                extra = {d: evaluate(model, feat, val, tok, device, keep_hyps=False, decoder=d)
                         for d in decoders[1:]}
                score = res["macro"]["cer"]
                improved = state["best"] is None or score < state["best"]["macro_cer"]
                if improved:
                    state["best"] = {"macro_cer": score, "update": state["update"]}
                    state["bad_evals"] = 0
                    save(out / "best.ckpt")
                    (out / "best_val_hyps.json").write_text(json.dumps(res["hyps"][:300], ensure_ascii=False,
                                                                       indent=0), encoding="utf-8")
                elif state["update"] >= cfg.get("min_updates", 0):
                    # CTC models from scratch sit on a "blank" plateau first; patience only
                    # counts after min_updates so early stopping can't fire during it.
                    state["bad_evals"] += 1
                rec = {"eval_update": state["update"], "epoch": state["epoch"],
                       "per_language": res["per_language"], "macro": res["macro"], "micro": res["micro"],
                       "best": state["best"], "decoder": decoders[0], "diversity": res["diversity"]}
                for d, r in extra.items():
                    rec[f"{d}_decoder"] = {"per_language": r["per_language"], "macro": r["macro"]}
                if cfg.get("save_eval_hyps"):
                    save_hyps(res, "val")
                if extra_sets:
                    rec["extra_eval"] = eval_extra()
                print(rec, flush=True)
                log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                log.flush()
                save(last)
                if collapse_check(rec):
                    stop = True
                if word_gate(rec):
                    stop = True
                if cfg.get("stop_after_updates") and state["update"] >= cfg["stop_after_updates"]:
                    print(f"stop_after_updates {cfg['stop_after_updates']} reached", flush=True)
                    stop = True
                if state["bad_evals"] >= cfg.get("patience", 5):
                    print("early stopping", flush=True)
                    stop = True
                if timeout:
                    print(f"time budget of {max_minutes} min reached", flush=True)
                    stop = True
                if stop:
                    break
        if not stop:
            state["epoch"] += 1
            state["batch_in_epoch"] = 0
    save(last)
    print(json.dumps({"done": True, "best": state["best"], "updates": state["update"],
                      "minutes": round((time.time() - t_start) / 60, 1)}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
