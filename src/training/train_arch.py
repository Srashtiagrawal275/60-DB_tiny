"""Trainer for the architecture-redesign experiments (new file; src/training/train.py is unchanged).

Runs the compact Zipformer2 transducer (src/models/zipformer2/) with icefall's ScaledAdam + Eden,
or AdamW for an ablation. Uses the existing data, feature and evaluation code unchanged.
Every run records: full config, seed, sha256 of every manifest it reads, sha256 of the training
transcripts actually used, tokenizer hash, git commit, library versions and the parameter count
(meta.json in the run directory and inside every checkpoint).

Augmentation is OFF unless the config turns it on (spec_augment / speed_perturb / channel_augment
use the existing implementations in src/training/train.py).

    python -m src.training.train_arch configs/arch_<name>.yaml

Multi-GPU (2026-12-16, opt-in, same results as one GPU):
    torchrun --standalone --nproc_per_node 2 src/training/train_arch.py <config>      (grad_accum % GPUs == 0)
Process r trains micro-batches r, r+W, ... of every update; gradients are summed before the step, so an update is the
single-GPU update computed in parallel. Only process 0 logs, evaluates and saves. Verified on CPU/gloo
(experiments/v4/ddp_test): with randomness off (env STT_TEST_NO_RANDOM=1) 1-process and 2-process losses match to
4 decimals and weights to ~1e-6; resume and the time limit stop all processes at the same update.
Test hooks (env): STT_PARAM_CHECKSUM=1 prints a weight checksum per process at the end.
"""
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.audio.features import LogMel  # noqa: E402
from src.data.packed import PackedAudio, collate, duration_batches, estimate_cmvn, feature_lengths  # noqa: E402
from src.evaluation.evaluate import evaluate  # noqa: E402
from src.models.zipformer2.asr_model import Zipformer2Transducer  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402
from src.training.train import channel_augment, spec_augment, speed_perturb  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return {"commit": out.stdout.strip(), "uncommitted_files": len(dirty.stdout.splitlines())}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def build_model(cfg, vocab):
    mcfg = yaml.safe_load(open(ROOT / "configs" / "model_zipformer2.yaml", encoding="utf-8"))
    preset = dict(mcfg["presets"][cfg["preset"]])
    preset.update(cfg.get("model_overrides", {}))
    return Zipformer2Transducer(mcfg["features"]["n_mels"], vocab, **preset), preset, mcfg


def _sync_grads(model, dist):
    """Multi-GPU (2026-12-16): SUM the gradients of all processes (each process already divided its loss by the
    global grad_accum, so the sum equals the single-GPU accumulated gradient). Parameters with no gradient on any
    process keep grad None, exactly as on one GPU."""
    params = [p for p in model.parameters() if p.requires_grad]
    has = torch.tensor([float(p.grad is not None) for p in params], device=params[0].device)
    dist.all_reduce(has)
    live = [p for p, h in zip(params, has.tolist()) if h > 0]
    for p in live:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    grads = [p.grad for p in live]
    flat = torch._utils._flatten_dense_tensors(grads)
    dist.all_reduce(flat)
    for g, s in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
        g.copy_(s)


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    # Multi-GPU data parallel (2026-12-16, opt-in): active only when launched with torchrun and WORLD_SIZE > 1.
    # Every update still uses grad_accum micro-batches of batch_seconds; process r trains micro-batches
    # r, r + W, r + 2W, ... of each update and the gradients are summed before the optimizer step, so the update
    # is the single-GPU update computed in parallel. Only process 0 writes logs / checkpoints and evaluates.
    world, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    ddp = world > 1
    dist = None
    if ddp:
        import datetime
        import torch.distributed as dist
        local = int(os.environ.get("LOCAL_RANK", "0"))
        on_gpu = torch.cuda.is_available() and cfg.get("use_cuda", True)
        if on_gpu:
            torch.cuda.set_device(local)
        dist.init_process_group("nccl" if on_gpu else "gloo", timeout=datetime.timedelta(minutes=120))
        assert cfg.get("grad_accum", 1) % world == 0, "grad_accum must be a multiple of the number of GPUs"
    main0 = rank == 0
    out = ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1000 * rank)  # rank 0 = the single-GPU stream; others differ
    torch.set_num_threads(cfg.get("threads", 6))
    device = "cuda" if torch.cuda.is_available() and cfg.get("use_cuda", True) else "cpu"
    if ddp and device == "cuda":
        device = f"cuda:{local}"
    use_amp = device.startswith("cuda") and cfg.get("amp", True)

    dcfg = yaml.safe_load(open(ROOT / "configs" / "data.yaml", encoding="utf-8"))
    packed = Path(dcfg["data_root"]) / "packed"
    train = PackedAudio(packed, cfg["train"], max_seconds=cfg.get("max_train_seconds", 20.0),
                        min_seconds=cfg.get("min_seconds", 0.5))
    if cfg.get("train_max_clips"):  # deterministic subset (fit test); taken AFTER the length filter
        rng = random.Random(seed)
        keep = sorted(rng.sample(range(len(train.items)), min(cfg["train_max_clips"], len(train.items))))
        train.items = [train.items[i] for i in keep]
    eval_names = [cfg["val"]] + list(cfg.get("extra_eval_sets", []))
    evals = {n: PackedAudio(packed, n) for n in eval_names if n != "__train__"}
    if "__train__" in eval_names:  # fit test: evaluate on exactly the training clips, no augmentation
        evals["__train__"] = train

    tok_art = ROOT / cfg["tokenizer_artifact"]
    tok = Tokenizer.load(tok_art)
    tok_rec = tok.record()
    tok_hash = tok_rec.get("sha256_itos") or tok_rec.get("sha256_model")
    tok_path = out / "tokenizer.json"
    if tok_path.exists():
        r = Tokenizer.load(tok_path).record()
        if (r.get("sha256_itos") or r.get("sha256_model")) != tok_hash:
            raise SystemExit(f"{tok_path} differs from {tok_art}; refusing to change token ids")
    elif main0:
        tok.save(tok_path) if hasattr(tok, "sp") else tok_path.write_bytes(tok_art.read_bytes())
    assert tok.blank_id == 0

    model, preset, mcfg = build_model(cfg, len(tok))
    model.to(device)
    feat = LogMel(mcfg["features"]["n_mels"]).to(device)

    # drop clips whose token count exceeds the encoder frames (aux CTC needs T >= U) or that are empty
    flen = feature_lengths(torch.tensor([it["n"] for it in train.items]))
    olen = model.output_lengths(flen)
    tl = torch.tensor([len(tok.encode(it["text"])) for it in train.items])
    n_bad = int(((tl > olen) | (tl == 0)).sum())
    train.items = [it for it, o, t in zip(train.items, olen.tolist(), tl.tolist()) if 0 < t <= o]
    text_hash = hashlib.sha256("\n".join(it["id"] + "\t" + it["text"] for it in train.items).encode()).hexdigest()

    opt_name = cfg.get("optimizer", "scaled_adam")
    if opt_name == "scaled_adam":
        from src.models.zipformer2.optim import Eden, ScaledAdam
        opt = ScaledAdam(model.named_parameters(), lr=cfg["base_lr"], clipping_scale=cfg.get("clipping_scale", 2.0))
        sched = Eden(opt, cfg.get("lr_batches", 5000), cfg.get("lr_epochs", 1e9),
                     warmup_batches=cfg.get("warmup_batches", 500))
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["base_lr"], weight_decay=cfg.get("weight_decay", 0.01))
        sched = None
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    accum = cfg.get("grad_accum", 1)
    rnnt_w, ctc_w = cfg.get("rnnt_weight", 1.0), cfg.get("ctc_weight", 0.3)
    decoders = cfg.get("eval_decoders", ["rnnt", "ctc"])
    # icefall scales its batch counter by (batch duration / 600 s) for the ScheduledFloat schedules
    bc_scale = cfg["batch_seconds"] * accum / cfg.get("ref_duration", 600.0)

    state = {"epoch": 0, "batch_in_epoch": 0, "update": 0, "hours_seen": 0.0, "best": None}
    last = out / "last.ckpt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)  # own checkpoint (torch>=2.6 default is True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        if sched is not None:
            sched.load_state_dict(ck["sched"])
        state = ck["state"]
        del ck
        # Batch size changed on resume (2026-12-15, m2_v3_r1: 72 s x 4 -> 36 s x 8 to stop GPU memory spilling into
        # system RAM). batch_in_epoch indexes the epoch's batch list, which depends on batch_seconds, so it is
        # rescaled to the same FRACTION of the epoch (rounded down to a whole update). Applied only when the
        # checkpoint's batch size differs from the config's (checkpoints without the field: resume_from_batch_seconds).
        old_bs = state.get("batch_seconds", cfg.get("resume_from_batch_seconds", cfg["batch_seconds"]))
        if old_bs != cfg["batch_seconds"] and state["batch_in_epoch"]:
            n_old = len(duration_batches(train, old_bs, shuffle=True, seed=seed + state["epoch"]))
            n_new = len(duration_batches(train, cfg["batch_seconds"], shuffle=True, seed=seed + state["epoch"]))
            bi_new = (state["batch_in_epoch"] * n_new // n_old) // accum * accum
            print(f"batch size {old_bs} s -> {cfg['batch_seconds']} s: batch_in_epoch {state['batch_in_epoch']}/{n_old}"
                  f" -> {bi_new}/{n_new}", flush=True)
            state["batch_in_epoch"] = bi_new
        print(f"resumed at update {state['update']}", flush=True)
    elif cfg.get("init_from"):
        # Warm start (2026-12-16, V4 full run from Model 2 u4000): weights, CMVN, optimizer moments and AMP scale
        # from another run; the LR SCHEDULE is this config's (Eden's saved state would bring back the source run's
        # lr_batches / lr_epochs), only its counters continue (update, audio hours). New data order: epoch 0.
        src = ROOT / cfg["init_from"]
        ck = torch.load(src, map_location=device, weights_only=False)
        r = ck["tokenizer"]
        assert (r.get("sha256_itos") or r.get("sha256_model")) == tok_hash, "init_from: different tokenizer"
        assert ck["meta"]["preset"] == preset, "init_from: different model preset"
        model.load_state_dict(ck["model"])
        if cfg.get("init_weights_only"):
            # V5 (2026-12-18): the source has no usable optimizer state (e.g. predictor widened by
            # scripts/v5_widen_predictor.py: ScaledAdam batches its moments by tensor shape) -> fresh optimizer +
            # AMP scale; the config's warm-up protects the first updates.
            print("init_from: weights only, fresh optimizer state", flush=True)
        else:
            opt.load_state_dict(ck["opt"])
            scaler.load_state_dict(ck["scaler"])
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] = cfg["base_lr"]
        if sched is not None:
            sched.base_lrs = [cfg["base_lr"] for _ in opt.param_groups]
        state["update"] = ck["state"]["update"]
        state["hours_seen"] = ck["state"]["hours_seen"]
        state["init_from"] = {"path": cfg["init_from"], "update": ck["state"]["update"],
                              "hours_seen": ck["state"]["hours_seen"], "sha256": sha256_file(src)}
        if sched is not None:
            sched.step_batch(state["update"])
            sched.step_epoch(state["hours_seen"] / cfg.get("lr_epoch_hours", 1e9))
        del ck
        print(f"warm start from {cfg['init_from']} at update {state['update']}, lr {opt.param_groups[0]['lr']:.5f}",
              flush=True)
    else:
        mean, std = estimate_cmvn(train, feat.cpu(), max_clips=cfg.get("cmvn_clips", 500), seed=seed)
        feat.to(device)
        model.set_cmvn(mean, std)
    state["batch_seconds"] = cfg["batch_seconds"]
    if ddp:  # identical weights, CMVN and buffers on every process (rank 0's copy)
        for t in list(model.parameters()) + list(model.buffers()):
            dist.broadcast(t.data, 0)

    meta = {"config": cfg, "config_path": str(cfg_path), "seed": seed, "model_family": "zipformer2",
            "preset": preset, "params": model.num_params(), "param_breakdown": model.param_breakdown(),
            "vocab": len(tok), "tokenizer_artifact": cfg["tokenizer_artifact"], "tokenizer_sha256": tok_hash,
            "manifests_sha256": {n: sha256_file(packed / f"{n}.jsonl") for n in [cfg["train"]] + list(evals)
                                 if n != "__train__"},
            "train_clips": len(train), "train_hours": round(train.hours(), 4),
            "train_dropped_infeasible_or_empty": n_bad, "train_ids_text_sha256": text_hash,
            "device": device, "amp": use_amp, "optimizer": opt_name, "git": git_commit(),
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None}}
    meta["world_size"] = world
    if not last.exists() and main0:
        (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    if main0:
        print(json.dumps({k: meta[k] for k in ("params", "vocab", "train_clips", "train_hours",
                                               "train_dropped_infeasible_or_empty", "world_size")}), flush=True)

    def save(path):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "sched": sched.state_dict() if sched is not None else None, "state": state, "meta": meta,
                    "tokenizer": tok_rec, "torch_rng": torch.get_rng_state()}, str(path) + ".tmp")
        os.replace(str(path) + ".tmp", path)  # atomic: a backup that copies the file never sees half a checkpoint

    log = open(out / "log.jsonl", "a", encoding="utf-8") if main0 else None

    def write(rec):
        if not main0:
            return
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log.flush()

    def run_eval(tag):
        res = {}
        for n, ds in evals.items():
            res[n] = {}
            for d in decoders:
                r = evaluate(model, feat, ds, tok, device, keep_hyps=True, decoder=d,
                             max_batch_seconds=cfg.get("eval_batch_seconds", 120.0))
                res[n][d] = {"per_language": r["per_language"], "macro": r["macro"], "micro": r["micro"]}
                if cfg.get("save_eval_hyps", True):
                    hp = out / "hyps" / f"{tag}_{n}_{d}.jsonl"
                    hp.parent.mkdir(exist_ok=True)
                    with open(hp, "w", encoding="utf-8") as f:
                        for h in r["hyps_detail"]:
                            f.write(json.dumps(h, ensure_ascii=False) + "\n")
        return res

    t_start = time.time()
    max_updates = cfg.get("max_updates")
    max_minutes = cfg.get("max_minutes")
    if os.environ.get("STT_MAX_MINUTES"):  # set by the Kaggle notebook from the time left in the 12 h session
        max_minutes = float(os.environ["STT_MAX_MINUTES"])
    stop_file = os.environ.get("STT_STOP_FILE")  # if this file appears: evaluate, save and stop (emergency stop)
    save_every = cfg.get("save_every")  # extra last.ckpt saves between evaluations (resume point)
    eval_every = cfg.get("eval_every", 500)
    if state["update"] == 0 and cfg.get("eval_at_start", False):
        if main0:
            write({"eval_update": 0, "eval": run_eval("u000000")})
        if ddp:
            dist.barrier()

    def train_micro(batch):
        """Forward + backward of one micro-batch on this process; returns (loss, parts, audio hours)."""
        # test hook STT_TEST_NO_RANDOM: train in eval mode (no dropout / random layer skipping) so that the
        # single-GPU and multi-GPU updates can be compared exactly
        model.eval() if os.environ.get("STT_TEST_NO_RANDOM") else model.train()
        model.set_batch_count(state["update"] * bc_scale if cfg.get("schedules", True) else None)
        wav, wav_lens, tg, tg_lens, _ = collate(train, batch, tok)
        wav = wav.to(device)
        if cfg.get("speed_perturb"):
            sp = cfg["speed_perturb"]
            factor = float(sp[int(torch.randint(0, len(sp), (1,), generator=gen))])
            wav, wav_lens = speed_perturb(wav, wav_lens.to(device), factor)
            wav_lens = wav_lens.cpu()
        if cfg.get("channel_augment") not in (None, False):
            wav = channel_augment(wav, wav_lens, cfg["channel_augment"], gen)
        feats = feat(wav)
        fl = feature_lengths(wav_lens).to(device)
        if isinstance(cfg.get("spec_augment"), dict):
            feats = spec_augment(feats, fl, gen=gen, fill=model.cmvn_mean, **cfg["spec_augment"])
        with torch.autocast(device_type="cuda", enabled=use_amp):
            parts = model.loss(feats, fl, tg.to(device), tg_lens.to(device), rnnt_w, ctc_w)
        loss = parts.pop("total")
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at update {state['update']} (process {rank})")
        scaler.scale(loss / accum).backward()
        return loss.item(), {k: v.item() for k, v in parts.items()}, float(wav_lens.sum()) / 16000 / 3600

    stop = False
    hours_d = 0.0  # audio hours trained by THIS process since the last optimizer step
    while not stop:
        batches = duration_batches(train, cfg["batch_seconds"], shuffle=True, seed=seed + state["epoch"])
        random.Random(seed + state["epoch"]).shuffle(batches)
        run, parts_sum, t0 = 0.0, {}, time.time()
        for bi in range(state["batch_in_epoch"], len(batches)):
            if not ddp or bi % world == rank:  # multi-GPU: process r trains micro-batches r, r+W, ...
                l_, p_, h_ = train_micro(batches[bi])
                run += l_
                for k, v in p_.items():
                    parts_sum[k] = parts_sum.get(k, 0.0) + v
                hours_d += h_
            state["batch_in_epoch"] = bi + 1
            if (bi + 1) % accum:
                continue
            run_g, parts_g = run, dict(parts_sum)
            if ddp:
                _sync_grads(model, dist)
                keys = sorted(parts_sum)
                v = torch.tensor([hours_d, run] + [parts_sum[k] for k in keys], device=device, dtype=torch.float64)
                dist.all_reduce(v)
                hours_d, run_g = float(v[0]), float(v[1])
                parts_g = {k: float(x) for k, x in zip(keys, v[2:].tolist())}
            state["hours_seen"] += hours_d
            hours_d = 0.0
            if sched is not None:
                sched.step_batch(state["update"])
                sched.step_epoch(state["hours_seen"] / cfg.get("lr_epoch_hours", 1e9))
            gn = None
            if opt_name != "scaled_adam":  # ScaledAdam clips internally (clipping_scale)
                scaler.unscale_(opt)
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("clip", 5.0)))
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            state["update"] += 1
            u = state["update"]
            if u % cfg.get("log_every", 20) == 0:
                n = cfg.get("log_every", 20) * accum
                write({"update": u, "epoch": state["epoch"], "loss": round(run_g / n, 4),
                       **{f"loss_{k}": round(v / n, 4) for k, v in parts_g.items()},
                       "lr": round(opt.param_groups[0]["lr"], 6), "grad_norm": gn, "amp_scale": scaler.get_scale(),
                       "hours_seen": round(state["hours_seen"], 3),
                       "sec_per_update": round((time.time() - t0) / cfg.get("log_every", 20), 3),
                       "elapsed_min": round((time.time() - t_start) / 60, 1)})
                run, parts_sum, t0 = 0.0, {}, time.time()
            timeout = bool(max_minutes and (time.time() - t_start) / 60 >= max_minutes) or \
                bool(stop_file and os.path.exists(stop_file))
            if ddp:  # all processes must stop at the same update: process 0's clock decides
                f = torch.tensor([int(timeout)], device=device)
                dist.broadcast(f, 0)
                timeout = bool(f.item())
            done = (max_updates and u >= max_updates) or timeout
            # planned stop (STT_SKIP_EVAL_ON_STOP, Kaggle segments): save only (after the loop), no evaluation
            skip_eval = timeout and not (max_updates and u >= max_updates) and bool(os.environ.get("STT_SKIP_EVAL_ON_STOP"))
            if u % eval_every == 0 or (done and not skip_eval):
                if main0:
                    ev = run_eval(f"u{u:06d}")
                    key = ev[cfg["val"]][decoders[0]]["macro"]["cer"]
                    if state["best"] is None or key < state["best"]["cer"]:
                        state["best"] = {"update": u, "cer": key}
                        save(out / "best.ckpt")
                    write({"eval_update": u, "eval": ev, "best": state["best"]})
                    save(last)
                    if u % cfg.get("keep_every", 10**9) == 0:
                        save(out / f"ckpt_u{u:06d}.ckpt")
                if ddp:
                    dist.barrier()
            elif save_every and u % save_every == 0 and main0:
                save(last)
            if done:
                stop = True
                break
        else:
            state["epoch"] += 1
            state["batch_in_epoch"] = 0
            if cfg.get("max_epochs") and state["epoch"] >= cfg["max_epochs"]:
                stop = True
    if main0:
        save(last)
    write({"done": True, "updates": state["update"], "best": state["best"],
           "minutes": round((time.time() - t_start) / 60, 1)})
    if os.environ.get("STT_PARAM_CHECKSUM"):  # test hook: every process prints a checksum of its weights
        cs = sum(float(t.double().abs().sum()) for t in model.parameters())
        print(f"PARAM_CHECKSUM rank {rank} update {state['update']} {cs:.10f}", flush=True)
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1])
