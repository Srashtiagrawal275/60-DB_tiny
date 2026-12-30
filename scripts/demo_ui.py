"""Small local web UI for the Model 2 (Zipformer2) update-4000 checkpoint (owner 2026-12-16: "make a small ui interface
for 4000 runs"). Local only (http://127.0.0.1:7860), nothing is shared or uploaded.

Tabs: Try it (microphone / file -> RNN-T + CTC transcripts), Test examples (real held-out clips: audio, reference,
the u4000 output saved by the run's own evaluation), Results (CER/WER per evaluation update).

    .venv310gpu/Scripts/python scripts/demo_ui.py [--ckpt path] [--cpu]
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio.functional as AF
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audio.features import LogMel  # noqa: E402
from src.data.packed import PackedAudio, feature_lengths  # noqa: E402
from src.decoding.ctc import greedy_ids  # noqa: E402
from src.evaluation.metrics import cer as cer_fn  # noqa: E402
from src.models.zipformer2.asr_model import Zipformer2Transducer  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

RUN = ROOT / "experiments/v3_zf2/m2_v3_r1_20261215/run"
SETS = {"Vaani (new speakers)": "v3_eval_vaani", "NISP (new speakers, read speech)": "v3_eval_nisp",
        "v1 (hardest, other sources)": "v1_val"}
LANGS = {"Hindi": "hi", "Hinglish": "hi-en", "English": "en"}


def load(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu")
    cfg = ck["meta"]["config"]
    mcfg = yaml.safe_load(open(ROOT / "configs/model_zipformer2.yaml", encoding="utf-8"))
    preset = dict(mcfg["presets"][cfg["preset"]]); preset.update(cfg.get("model_overrides", {}))
    tok = Tokenizer.load(ROOT / cfg["tokenizer_artifact"])
    model = Zipformer2Transducer(mcfg["features"]["n_mels"], len(tok), **preset)
    model.load_state_dict(ck["model"]); model.to(device).eval()
    feat = LogMel(mcfg["features"]["n_mels"]).to(device)
    return model, feat, tok, ck["state"]["update"]


@torch.no_grad()
def transcribe(model, feat, tok, wav16k, device):
    wav = torch.from_numpy(wav16k).float().unsqueeze(0).to(device)
    lens = torch.tensor([wav.shape[1]])
    feats = feat(wav); fl = feature_lengths(lens).to(device)
    rnnt = tok.decode(model.greedy_rnnt(feats, fl)[0])
    logits, ol = model(feats, fl)
    ctc = tok.decode(greedy_ids(logits, ol, tok.blank_id)[0])
    return rnnt, ctc


def to16k(sr, x):
    x = np.asarray(x)
    x = x.astype(np.float32) / (32768.0 if x.dtype == np.int16 else 2147483648.0 if x.dtype == np.int32 else 1.0)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != 16000:
        x = AF.resample(torch.from_numpy(x), sr, 16000).numpy()
    return x


def results_table():
    rows = []
    for line in open(RUN / "log.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if "eval_update" not in d:
            continue
        e = d["eval"]
        row = [d["eval_update"]]
        for s in ("v3_eval_vaani", "v3_eval_nisp", "v1_val"):
            pl = e[s]["rnnt"]["per_language"]
            for L in ("hi", "hi-en", "en"):
                row.append(f"{pl[L]['cer']:.2f} / {pl[L]['wer']:.2f}" if L in pl and pl[L]["clips"] else "-")
        rows.append(row)
    head = ["update"] + [f"{s} {L}" for s in ("Vaani", "NISP", "v1") for L in ("hi", "hi-en", "en")]
    return head, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(RUN / "ckpt_u004000.ckpt"))
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    import gradio as gr
    device = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
    model, feat, tok, upd = load(a.ckpt, device)
    packed = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    ds = {n: PackedAudio(packed, n) for n in SETS.values()}
    hyps = {}
    for n in SETS.values():
        f = RUN / "hyps" / f"u{upd:06d}_{n}_rnnt.jsonl"
        hyps[n] = {json.loads(l)["id"]: json.loads(l)["hyp"] for l in open(f, encoding="utf-8")} if f.exists() else {}

    def on_audio(audio):
        if audio is None:
            return "", "", "Record or upload audio first."
        sr, x = audio
        w = to16k(sr, x)
        if len(w) < 1600:
            return "", "", "Audio too short (need at least 0.1 s)."
        t0 = time.time()
        r, c = transcribe(model, feat, tok, w, device)
        dt = time.time() - t0
        return r, c, f"{len(w) / 16000:.1f} s of audio, decoded in {dt * 1000:.0f} ms on {device}"

    def on_example(set_label, lang_label):
        name, L = SETS[set_label], LANGS[lang_label]
        d = ds[name]
        idx = [i for i, it in enumerate(d.items) if it["language"] == L and 1.5 <= it["n"] / 16000 <= 12]
        if not idx:
            return None, f"No {lang_label} clips in this test set.", "", "", ""
        i = random.choice(idx)
        it = d.items[i]
        w = d.wav(i)
        live, _ = transcribe(model, feat, tok, w, device)
        c = cer_fn([it["text"]], [live])
        return (16000, (w * 32767).astype(np.int16)), it["text"], live, f"{c:.2f}", it["id"]

    head, rows = results_table()
    with gr.Blocks(title=f"STT Model 2 - update {upd}") as app:
        gr.Markdown(f"## Hindi / English / Hinglish speech-to-text: Model 2, update {upd}\n"
                    f"Zipformer2, 16.3 M parameters, trained on 42.7 h (V3 data). Running on **{device}**, local only.")
        with gr.Tab("Try it"):
            inp = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Speak or upload (any sample rate)")
            btn = gr.Button("Transcribe", variant="primary")
            out_r = gr.Textbox(label="Transcript (RNN-T, main output)")
            out_c = gr.Textbox(label="Transcript (CTC, second head)")
            info = gr.Markdown()
            btn.click(on_audio, inp, [out_r, out_c, info])
        with gr.Tab("Test examples"):
            gr.Markdown("A random held-out clip (speakers never seen in training). Press the button again for another.")
            with gr.Row():
                sset = gr.Dropdown(list(SETS), value=list(SETS)[0], label="Test set")
                slang = gr.Dropdown(list(LANGS), value="Hindi", label="Language")
            ebtn = gr.Button("Random clip", variant="primary")
            eaud = gr.Audio(label="Clip", type="numpy", interactive=False)
            eref = gr.Textbox(label="What was said (reference)")
            ehyp = gr.Textbox(label="Model output (RNN-T)")
            with gr.Row():
                ecer = gr.Textbox(label="Character error rate for this clip")
                eid = gr.Textbox(label="Clip id")
            ebtn.click(on_example, [sset, slang], [eaud, eref, ehyp, ecer, eid])
        with gr.Tab("Results"):
            gr.Markdown("CER / WER (lower is better), main RNN-T output, at every evaluation of the run.")
            gr.Dataframe(headers=head, value=rows, interactive=False)
    app.launch(server_name="127.0.0.1", server_port=a.port, share=False, inbrowser=False)


if __name__ == "__main__":
    main()
